/**
 * sawtooth bench — CADOC-style fixed-history replay benchmark.
 *
 * Replays each recorded session transcript through counterfactual compaction
 * policies on the identical message stream and computes aggregate input cost
 * under the prefix-cache cost model (Eq. 1, w_r = 0.1):
 *
 *   cost_per_call = 0.1 * cached_prefix_tokens + 1.0 * uncached_suffix_tokens
 *
 * Policies:
 *   full       — never compact (Full Context baseline)
 *   actual     — pi-sawtooth as it actually ran (patches applied at next call after staging)
 *   immediate  — apply each patch as soon as its replaced range is complete (earliest eligibility)
 *   threshold  — apply pending patches only when active context exceeds 64k tokens
 *
 *   npm run bench            # all sessions
 *   npm run bench -- <sid8>  # one session (first 8 chars of session id)
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { METER_RE, parseTok } from "./report.ts";

const AGENT_DIR = join(homedir(), ".pi", "agent");
const STORES = [
	join(AGENT_DIR, "pi-sawtooth", "sessions"),
	join(AGENT_DIR, "freehand-memory", "sessions"),
];
const CACHE_READ_WEIGHT = 0.1;
const SYSTEM_PROMPT_TOKENS = 2_000;
const THRESHOLD_TOKENS = 64_000;

type Policy = "full" | "actual" | "immediate" | "threshold";

interface MsgRecord {
	kind: "message";
	id: number;
	role: string;
	tokens: number;
}
interface PatchRecord {
	kind: "patch";
	id: number;
	replaces: [number, number];
	tokens: number; // summary size (0 = drop)
}
type Rec = MsgRecord | PatchRecord;

function parseTranscript(path: string): Rec[] {
	const recs: Rec[] = [];
	for (const line of readFileSync(path, "utf8").split("\n")) {
		if (!line.trim()) continue;
		let obj: Record<string, unknown>;
		try {
			obj = JSON.parse(line) as Record<string, unknown>;
		} catch {
			continue;
		}
		const tokens = Math.max(1, Math.round(JSON.stringify(obj.content ?? "").length / 4));
		if (Array.isArray(obj.replaces) && obj.replaces.length === 2) {
			recs.push({
				kind: "patch",
				id: Number(obj.id ?? 0),
				replaces: [Number(obj.replaces[0]), Number(obj.replaces[1])],
				tokens: obj.content == null ? 0 : tokens,
			});
		} else if (typeof obj.id === "number" && typeof obj.role === "string") {
			recs.push({ kind: "message", id: obj.id, role: obj.role, tokens });
		}
	}
	return recs;
}

interface SimResult {
	calls: number;
	aggCost: number;
	uncachedTotal: number;
	peak: number;
}

function simulate(recs: Rec[], policy: Policy): SimResult {
	const active: Array<{ key: string; tokens: number }> = [{ key: "sys", tokens: SYSTEM_PROMPT_TOKENS }];
	let prev: string[] | null = null;
	let pending: PatchRecord[] = [];
	let maxSeenId = 0;
	let aggCost = 0;
	let uncachedTotal = 0;
	let peak = 0;
	let calls = 0;

	const applyPatch = (p: PatchRecord): void => {
		const first = active.findIndex((it) => it.key === "m" + String(p.replaces[0]));
		if (first === -1) return; // already folded by an earlier patch
		const kept = active.filter((it) => {
			if (!it.key.startsWith("m")) return true;
			const id = Number(it.key.slice(1));
			return id < p.replaces[0] || id > p.replaces[1];
		});
		if (p.tokens > 0) {
			const insertAt = Math.min(first, kept.length);
			kept.splice(insertAt, 0, { key: "p" + String(p.id), tokens: p.tokens });
		}
		active.length = 0;
		active.push(...kept);
	};

	const totalTokens = () => active.reduce((s, it) => s + it.tokens, 0);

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
				}
				const keys = active.map((it) => it.key);
				const sizes = new Map(keys.map((k, i) => [k, active[i]!.tokens]));
				let cached = 0;
				if (prev) {
					for (const k of prev) {
						const sz = sizes.get(k);
						if (sz === undefined) break;
						cached += sz;
					}
				}
				const prompt = totalTokens();
				const uncached = Math.max(0, prompt - cached);
				aggCost += CACHE_READ_WEIGHT * cached + uncached;
				uncachedTotal += uncached;
				peak = Math.max(peak, prompt);
				prev = keys;
				calls += 1;
			} else {
				active.push({ key: "m" + String(rec.id), tokens: rec.tokens });
			}
		} else {
			pending.push(rec);
		}
	}
	return { calls, aggCost, uncachedTotal, peak };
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

function main(): void {
	const sidFilter = process.argv.slice(2).find((a) => !a.startsWith("--"));
	const sessions: Array<{ id: string; recs: Rec[]; realU: number }> = [];
	for (const base of STORES) {
		if (!existsSync(base)) continue;
		for (const name of readdirSync(base)) {
			if (sidFilter && !name.startsWith(sidFilter)) continue;
			const path = join(base, name, "transcript.jsonl");
			if (!existsSync(path)) continue;
			sessions.push({ id: name, recs: parseTranscript(path), realU: realUncachedTotal(path) });
		}
	}

	console.log("Cache model: cost = " + String(CACHE_READ_WEIGHT) + " * cached + 1.0 * uncached (per LLM call)\n");
	const header = ["session", "calls", "full", "actual", "vs full", "immediate", "vs full", "threshold", "vs full", "peak full/act", "simU/realU"];
	const rows: string[][] = [];
	let totFull = 0;
	let totActual = 0;
	let totImmediate = 0;
	let totThreshold = 0;

	for (const s of sessions) {
		const full = simulate(s.recs, "full");
		const actual = simulate(s.recs, "actual");
		const immediate = simulate(s.recs, "immediate");
		const threshold = simulate(s.recs, "threshold");
		totFull += full.aggCost;
		totActual += actual.aggCost;
		totImmediate += immediate.aggCost;
		totThreshold += threshold.aggCost;
		const pct = (x: number) => (full.aggCost > 0 ? String(Math.round(((x - full.aggCost) / full.aggCost) * 100)) + "%" : "-");
		rows.push([
			s.id.slice(0, 8),
			String(actual.calls),
			(full.aggCost / 1e6).toFixed(1) + "M",
			(actual.aggCost / 1e6).toFixed(1) + "M",
			pct(actual.aggCost),
			(immediate.aggCost / 1e6).toFixed(1) + "M",
			pct(immediate.aggCost),
			(threshold.aggCost / 1e6).toFixed(1) + "M",
			pct(threshold.aggCost),
			Math.round(full.peak / 1000) + "k/" + Math.round(actual.peak / 1000) + "k",
			(actual.uncachedTotal / 1e6).toFixed(1) + "M/" + (s.realU / 1e6).toFixed(1) + "M",
		]);
	}
	const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i]!.length)));
	const line = (cells: string[]) => cells.map((c, i) => c.padEnd(widths[i]!)).join(" | ");
	console.log(line(header));
	console.log(widths.map((w) => "-".repeat(w)).join("-|-"));
	for (const r of rows) console.log(line(r));
	const pctT = (x: number) => String(Math.round(((x - totFull) / totFull) * 100)) + "%";
	console.log(
		"\nTOTALS: full " + (totFull / 1e6).toFixed(1) + "M | actual " + (totActual / 1e6).toFixed(1) + "M (" + pctT(totActual) +
		") | immediate " + (totImmediate / 1e6).toFixed(1) + "M (" + pctT(totImmediate) +
		") | threshold " + (totThreshold / 1e6).toFixed(1) + "M (" + pctT(totThreshold) + ")",
	);
	console.log("(negative % = savings vs Full Context; token-equivalent cost units)");
	console.log("(simU/realU: simulator uncached total vs sum of meter u; deviation shows real-prompt overhead beyond compact JSONL estimates)");
}

main();
