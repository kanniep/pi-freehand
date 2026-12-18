/**
 * sawtooth bench — CADOC-style fixed-history replay benchmark (bun).
 *
 * Replays each recorded session transcript through counterfactual compaction
 * policies on the identical message stream and computes aggregate input cost
 * under the prefix-cache cost model (Eq. 1, w_r = 0.1):
 *
 *   cost_per_call = 0.1 * cached_prefix_tokens + 1.0 * uncached_suffix_tokens
 *
 * Policies:
 *   full      — never compact (Full Context baseline)
 *   actual    — pi-sawtooth as it actually ran (patches applied at next call after staging)
 *   immediate — apply each patch as soon as its replaced range is complete (earliest eligibility)
 *   threshold — apply pending patches only when active context exceeds 64k tokens
 *   planner   — never trust the model's timing: at each call where context >= 15% budget,
 *               run the actual two-regime planner (planSurgicalCuration) and apply its
 *               suggested fold. Measures the planner itself, not model behavior.
 *
 * Diagnostics:
 *   - top expensive calls (actual policy): the calls with the largest uncached
 *     rebuild — these are the cache-bust events worth investigating.
 *   - simU/realU: simulator uncached total vs sum of real meter u.
 *
 *   bun scripts/bench.ts            # all sessions
 *   bun scripts/bench.ts <sid8>     # one session
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { METER_RE, parseTok, readState } from "./report.ts";
import { planSurgicalCuration } from "../extensions/index.ts";
import type { ActiveEntry } from "../extensions/transcript.ts";

const AGENT_DIR = join(homedir(), ".pi", "agent");
const STORES = [
	join(AGENT_DIR, "pi-sawtooth", "sessions"),
	join(AGENT_DIR, "freehand-memory", "sessions"),
];
const CACHE_READ_WEIGHT = 0.1;
const SYSTEM_PROMPT_TOKENS = 2_000;
const THRESHOLD_TOKENS = 64_000;
const SOFT_BUDGET_RATIO = 0.15;
const PLANNER_SUMMARY_TOKENS = 400;

type Policy = "full" | "actual" | "immediate" | "threshold" | "planner" | "eager";

interface MsgRecord {
	kind: "message";
	id: number;
	role: string;
	tokens: number;
	content: string;
}
interface PatchRecord {
	kind: "patch";
	id: number;
	replaces: [number, number];
	tokens: number;
}
type Rec = MsgRecord | PatchRecord;

export function parseTranscript(path: string): Rec[] {
	const recs: Rec[] = [];
	for (const line of readFileSync(path, "utf8").split("\n")) {
		if (!line.trim()) continue;
		let obj: Record<string, unknown>;
		try {
			obj = JSON.parse(line) as Record<string, unknown>;
		} catch {
			continue;
		}
		const content = JSON.stringify(obj.content ?? "");
		const tokens = Math.max(1, Math.round(content.length / 4));
		if (Array.isArray(obj.replaces) && obj.replaces.length === 2) {
			recs.push({
				kind: "patch",
				id: Number(obj.id ?? 0),
				replaces: [Number(obj.replaces[0]), Number(obj.replaces[1])],
				tokens: obj.content == null ? 0 : tokens,
			});
		} else if (typeof obj.id === "number" && typeof obj.role === "string") {
			recs.push({ kind: "message", id: obj.id, role: obj.role, tokens, content });
		}
	}
	return recs;
}

export interface Item {
	key: string;
	tokens: number;
	role: string;
	content: string;
}

interface ExpensiveCall {
	call: number;
	uncached: number;
	activeAfter: number;
	note: string;
}

interface SimResult {
	calls: number;
	aggCost: number;
	uncachedTotal: number;
	peak: number;
	expensive: ExpensiveCall[];
}

/** Build ActiveEntry-shaped fakes so the real planner runs on replayed history. */
export function fakeEntries(items: Item[]): ActiveEntry[] {
	return items
		.filter((it) => it.key.startsWith("m"))
		.map((it) => {
			const id = Number(it.key.slice(1));
			const record = { kind: "message" as const, id, role: it.role, content: it.content };
			return { id, message: { role: it.role } as never, record } as unknown as ActiveEntry;
		});
}

export function simulate(
	recs: Rec[],
	policy: Policy,
	windowTokens: number,
	overheadTokens = 0,
	opts?: { headSnapshot?: boolean },
): SimResult {
	const headSnapshot = Boolean(opts?.headSnapshot);
	const active: Item[] = [{ key: "sys", tokens: SYSTEM_PROMPT_TOKENS, role: "system", content: "" }];
	let prev: string[] | null = null;
	let pending: PatchRecord[] = [];
	let maxSeenId = 0;
	let aggCost = 0;
	let uncachedTotal = 0;
	let peak = 0;
	let calls = 0;
	const expensive: ExpensiveCall[] = [];
	let fakePatchId = 1;

	const applyPatch = (p: PatchRecord, summaryContent = "[Condensed] folded span"): void => {
		const first = active.findIndex((it) => it.key === "m" + String(p.replaces[0]));
		if (first === -1) return; // already folded by an earlier patch
		const kept = active.filter((it) => {
			if (!it.key.startsWith("m")) return true;
			const id = Number(it.key.slice(1));
			return id < p.replaces[0] || id > p.replaces[1];
		});
		if (p.tokens > 0) {
			const insertAt = Math.min(first, kept.length);
			kept.splice(insertAt, 0, { key: "p" + String(p.id), tokens: p.tokens, role: "user", content: summaryContent });
		}
		active.length = 0;
		active.push(...kept);
	};

	const totalTokens = () => active.reduce((s, it) => s + it.tokens, 0);

	// Backslash-free span parsing (transport-proof): find every 'replaces:[a, b]'.
	const applyPlanSpans = (plan: { suggestedCallArg: string }): void => {
		const spans: Array<[number, number]> = [];
		let rest = plan.suggestedCallArg;
		for (;;) {
			const i = rest.indexOf('replaces:[');
			if (i === -1) break;
			const j = rest.indexOf(']', i);
			if (j === -1) break;
			const pair = rest
				.slice(i + 'replaces:['.length, j)
				.split(',')
				.map((x) => Number(x.trim()));
			if (pair.length === 2 && Number.isFinite(pair[0]) && Number.isFinite(pair[1])) {
				spans.push([pair[0]!, pair[1]!]);
			}
			rest = rest.slice(j + 1);
		}
		for (const [a, b] of spans) {
			applyPatch({ kind: "patch", id: -fakePatchId++, replaces: [a, b], tokens: PLANNER_SUMMARY_TOKENS });
		}
	};

	// planner: compact only at the 15% gate. eager: additionally fold bulky outputs
	// opportunistically below the gate (>=7.5% of window, >=12k bulky tok — mirrors
	// the extension's buildOpportunisticNote nudge).
	const runPlanner = (eager: boolean): void => {
		const budget = windowTokens * SOFT_BUDGET_RATIO;
		const ctx = totalTokens();
		const planFor = () =>
			planSurgicalCuration(fakeEntries(active), Math.max(4_000, ctx - windowTokens * 0.11), {
				headSnapshotCache: headSnapshot,
			});
		if (ctx >= budget) {
			applyPlanSpans(planFor());
			return;
		}
		if (!eager || ctx < budget * 0.5) return;
		const surgicalProbe = planSurgicalCuration(fakeEntries(active), 6_000, { headSnapshotCache: false });
		const plan = surgicalProbe.regime === "tail-surgical" ? surgicalProbe : planFor();
		const bulkyTotal = plan.outputs.reduce((s, o) => s + o.estTokens, 0);
		if (bulkyTotal >= 12_000) applyPlanSpans(plan);
	};

	for (const rec of recs) {
		if (rec.kind === "message") {
			maxSeenId = Math.max(maxSeenId, rec.id);
			if (rec.role === "assistant") {
				// LLM call boundary: apply policy, then price the prompt.
				if (policy === "actual") {
					for (const p of pending) applyPatch(p);
					pending = [];
				} else if (policy === "immediate") {
					const ready = pending.filter((p) => p.replaces[1] <= maxSeenId);
					for (const p of ready) applyPatch(p);
					pending = pending.filter((p) => !ready.includes(p));
				} else if (policy === "threshold" && totalTokens() > THRESHOLD_TOKENS) {
					for (const p of pending) applyPatch(p);
					pending = [];
				} else if (policy === "planner") {
					runPlanner(false);
				} else if (policy === "eager") {
					runPlanner(true);
				}
				const keys = active.map((it) => it.key);
				const sizes = new Map(keys.map((k, i) => [k, active[i]!.tokens]));
				let cached = 0;
				if (prev) {
					if (headSnapshot) {
						const isPureAppend = keys.length >= prev.length && prev.every((k, idx) => keys[idx] === k);
						cached = isPureAppend
							? prev.reduce((s, k) => s + (sizes.get(k) ?? 0), 0)
							: SYSTEM_PROMPT_TOKENS;
					} else {
						for (const k of prev) {
							const sz = sizes.get(k);
							if (sz === undefined) break;
							cached += sz;
						}
					}
				}
				const prompt = totalTokens() + overheadTokens;
				const uncached = Math.max(0, prompt - cached);
				aggCost += CACHE_READ_WEIGHT * cached + uncached;
				uncachedTotal += uncached;
				peak = Math.max(peak, prompt);
				if (policy === "actual" && uncached > 8_000) {
					expensive.push({ call: calls, uncached, activeAfter: prompt, note: "" });
				}
				prev = keys;
				calls += 1;
			} else {
				active.push({ key: "m" + String(rec.id), tokens: rec.tokens, role: rec.role, content: rec.content });
			}
		} else {
			pending.push(rec);
		}
	}
	expensive.sort((a, b) => b.uncached - a.uncached);
	return { calls, aggCost, uncachedTotal, peak, expensive: expensive.slice(0, 5) };
}

/** Real uncached-input total from decontaminated meter samples (for simulator sanity check). */
function realUncachedTotal(path: string): number {
	let total = 0;
	let lastTurn: number | null = null;
	for (const line of readFileSync(path, "utf8").split("\n")) {
		if (!(line.includes('"role":"user"') || line.includes('"role":"toolResult"'))) continue;
		const m = METER_RE.exec(line);
		if (!m) continue;
		const turn = Number(m[1]);
		const ok = lastTurn === null || (turn > lastTurn && turn <= lastTurn + 2);
		if (!ok) continue;
		lastTurn = turn;
		total += m[10] ? parseTok(m[10]) : 0;
	}
	return total;
}

export function main(): void {
	const headSnapshot = process.argv.includes("--head-snapshot");
	const sidFilter = process.argv.slice(2).find((a) => !a.startsWith("--"));
	const sessions: Array<{ id: string; recs: Rec[]; realU: number; window: number }> = [];
	for (const base of STORES) {
		if (!existsSync(base)) continue;
		for (const name of readdirSync(base)) {
			if (sidFilter && !name.startsWith(sidFilter)) continue;
			const dir = join(base, name);
			const path = join(dir, "transcript.jsonl");
			if (!existsSync(path)) continue;
			const st = readState(dir);
			sessions.push({
				id: name,
				recs: parseTranscript(path),
				realU: realUncachedTotal(path),
				window: st.contextWindow ?? 1_000_000,
			});
		}
	}

	console.log(
		"Cache model (" + (headSnapshot ? "head-snapshot" : "LCP") + "): cost = " +
		String(CACHE_READ_WEIGHT) + " * cached + 1.0 * uncached (per LLM call)\n",
	);
	const header = ["session", "calls", "full", "actual", "vs full", "planner", "vs full", "eager", "vs full", "immediate", "threshold", "peak full/act", "simU/realU"];
	const rows: string[][] = [];
	let totFull = 0;
	let totActual = 0;
	let totPlanner = 0;
	let totEager = 0;
	let totImmediate = 0;
	let totThreshold = 0;
	const expensiveBySession = new Map<string, ExpensiveCall[]>();
	const residuals: Array<{ id: string; perCall: number; overhead: number }> = [];

	for (const s of sessions) {
		// Per-session overhead calibration: real meter u minus the zero-overhead simulation,
		// spread across calls (clamped >= 0). Cross-policy comparisons stay fair because the
		// same calibrated overhead prices every policy. BENCH_OVERHEAD_TOK forces a flat value.
		const flat = process.env.BENCH_OVERHEAD_TOK ? Number(process.env.BENCH_OVERHEAD_TOK) : null;
		const simOpts = { headSnapshot };
		const base = simulate(s.recs, "actual", s.window, 0, simOpts);
		const overhead =
			flat !== null && Number.isFinite(flat)
				? flat
				: Math.min(5_000, Math.max(0, Math.round((s.realU - base.uncachedTotal) / Math.max(1, base.calls))));
		const full = simulate(s.recs, "full", s.window, overhead, simOpts);
		const actual = simulate(s.recs, "actual", s.window, overhead, simOpts);
		const planner = simulate(s.recs, "planner", s.window, overhead, simOpts);
		const eager = simulate(s.recs, "eager", s.window, overhead, simOpts);
		const immediate = simulate(s.recs, "immediate", s.window, overhead, simOpts);
		const threshold = simulate(s.recs, "threshold", s.window, overhead, simOpts);
		totFull += full.aggCost;
		totActual += actual.aggCost;
		totPlanner += planner.aggCost;
		totEager += eager.aggCost;
		totImmediate += immediate.aggCost;
		totThreshold += threshold.aggCost;
		if (actual.expensive.length > 0) expensiveBySession.set(s.id, actual.expensive);
		residuals.push({
			id: s.id,
			perCall: (s.realU - actual.uncachedTotal) / Math.max(1, actual.calls),
			overhead,
		});
		const pct = (x: number) => (full.aggCost > 0 ? String(Math.round(((x - full.aggCost) / full.aggCost) * 100)) + "%" : "-");
		rows.push([
			s.id.slice(0, 8),
			String(actual.calls),
			(full.aggCost / 1e6).toFixed(1) + "M",
			(actual.aggCost / 1e6).toFixed(1) + "M",
			pct(actual.aggCost),
			(planner.aggCost / 1e6).toFixed(1) + "M",
			pct(planner.aggCost),
			(eager.aggCost / 1e6).toFixed(1) + "M",
			pct(eager.aggCost),
			(immediate.aggCost / 1e6).toFixed(1) + "M",
			(threshold.aggCost / 1e6).toFixed(1) + "M",
			Math.round(full.peak / 1000) + "k/" + Math.round(actual.peak / 1000) + "k",
			(actual.uncachedTotal / 1e6).toFixed(1) + "M/" + (s.realU / 1e6).toFixed(1) + "M",
		]);
	}
	const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i]!.length)));
	const line = (cells: string[]) => cells.map((c, i) => c.padEnd(widths[i]!)).join(" | ");
	console.log(line(header));
	console.log(widths.map((w) => "-".repeat(w)).join("-|-"));
	for (const r of rows) console.log(line(r));
	const pctT = (x: number) => (totFull > 0 ? String(Math.round(((x - totFull) / totFull) * 100)) + "%" : "-");
	console.log(
		"\nTOTALS: full " + (totFull / 1e6).toFixed(1) + "M | actual " + (totActual / 1e6).toFixed(1) + "M (" + pctT(totActual) +
		") | planner " + (totPlanner / 1e6).toFixed(1) + "M (" + pctT(totPlanner) +
		") | eager " + (totEager / 1e6).toFixed(1) + "M (" + pctT(totEager) +
		") | immediate " + (totImmediate / 1e6).toFixed(1) + "M (" + pctT(totImmediate) +
		") | threshold " + (totThreshold / 1e6).toFixed(1) + "M (" + pctT(totThreshold) + ")",
	);
	console.log("(negative % = savings vs Full Context; token-equivalent cost units; planner summaries modeled at " + String(PLANNER_SUMMARY_TOKENS) + " tok)");

	console.log(
		"overhead/call (auto-calibrated from real meter u; BENCH_OVERHEAD_TOK to force) + simU/realU residual: " +
			residuals
				.map(
					(r) =>
						r.id.slice(0, 8) + " " + Math.round(r.overhead / 100) / 10 + "k [" +
						(r.perCall >= 0 ? "+" : "") + Math.round(r.perCall) + "tok]",
				)
				.join(", "),
	);

	if (expensiveBySession.size > 0) {
		console.log("\nTop cache-bust calls (actual policy, uncached > 8k):");
		for (const [sid, calls] of expensiveBySession) {
			console.log("  " + sid.slice(0, 8) + ":");
			for (const c of calls) {
				console.log("    call #" + String(c.call) + ": u=" + Math.round(c.uncached / 1000) + "k, ctx after=" + Math.round(c.activeAfter / 1000) + "k");
			}
		}
	}
}

if (process.argv[1] && process.argv[1].endsWith("bench.ts")) main();
