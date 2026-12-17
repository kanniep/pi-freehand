/**
 * sawtooth report — cross-session KPI extractor.
 *
 * Emits per-session health/performance indicators for every pi-sawtooth session
 * (plus the legacy freehand-memory store):
 *
 *   npm run report          # markdown table + per-session details
 *   npm run report -- --json
 *
 * Data sources, in priority order:
 * 1. .state/state.json — authoritative: turn, ctx, window, cumulative tokens/cost,
 *    edits/reverts, nextEntryId. Immune to content contamination.
 * 2. [m] meter lines (user/toolResult records only, consecutive-turn filtered) —
 *    only for peak context, % of window, and recent uncached-per-turn (u/t).
 * 3. [m] edit lines (deduped by span, bounded by nextEntryId) — fold count & est. saved.
 *
 * Decontamination rationale: assistant records may quote foreign session meters
 * (monitor/grep output) or embed extension source containing meter-like strings,
 * so they are never scanned for meters, edits, or gates.
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const AGENT_DIR = join(homedir(), ".pi", "agent");
const NATIVE_SESSIONS_DIR = join(AGENT_DIR, "sessions");
const STORES = [
	{ base: join(AGENT_DIR, "pi-sawtooth", "sessions"), tag: "sawtooth" },
	{ base: join(AGENT_DIR, "freehand-memory", "sessions"), tag: "legacy" },
];

/** Parse compact token counts: "994" | "21.8k" | "52.7M" | "~120k". */
export function parseTok(s: string): number {
	const t = s.replace(/[^0-9.kM]/g, "");
	if (t.endsWith("M")) return Math.round(parseFloat(t) * 1_000_000);
	if (t.endsWith("k")) return Math.round(parseFloat(t) * 1_000);
	return Math.round(parseFloat(t) || 0);
}

// Matches both new ("ctx 21.8k/150k-bud (2.2% of 1M) (r20k u1.8k) tot ...") and
// legacy ("ctx 30.2k/1.05M 2.9% (r26.6k u3.6k) tot ...") meter formats.
export const METER_RE =
	/\[m\] t(\d+)(?: #(\d+)\.\.(\d+))? ctx ([~\d.kM]+)\/([\d.kM]+)(?:-bud)?(?: ([\d.]+)%)?(?: \(([\d.]+)% of ([\d.kM]+)\))?(?: \(r([\d.kM]+)(?: w[\d.kM]+)? u([\d.kM]+)\))? tot ([\d.kM]+)\/([\d.kM]+)(?: \$(\d+(?:\.\d+)?))?/;
const EDIT_RE = /\[m\] edit \[(\d+)\.\.(\d+)\]: (\d+)->(\d+) \(~?([\d.kM]+)->~?([\d.kM]+)\)/;
const GATE_RE = /\"text\":\"\[m\] (?:CURATE GATE|Context hard gate|Context curation required)|\"content\":\"\[m\] (?:CURATE GATE|Context hard gate|Context curation required)/;
// Coaching notes ride user-role meter trailers (assistant prose may quote them — never scanned).
const NOTE_RE = /\[m\] (advisory|opportunistic|escalation)/g;
// Error taxonomy: syntax errors are pre-flight-able; ref/type, arg, timeout, notfound and
// the rest are runtime/tool failures inside scripts (measured: ~27% syntax across sessions).
const ERROR_KINDS: Array<[string, RegExp]> = [
	["syntax", /SyntaxError/],
	["ref/type", /ReferenceError|TypeError|Cannot read|is not a function/],
	["arg", /Invalid tool input|Unexpected token|Validation/],
	["timeout", /timed? ?out|Timeout/],
	["notfound", /ENOENT|no such file|not found/],
];

export interface MeterSample {
	turn: number;
	ctx: number;
	window: number;
	pct: number | null;
	u: number;
}

interface StateMeta {
	turn: number;
	transcriptEdits: number;
	transcriptReverts: number;
	inputTokens: number;
	cacheReadTokens: number;
	outputTokens: number;
	costUsd: number;
	lastContextTokens: number;
	contextWindow: number;
	nextEntryId: number;
}

interface SessionReport {
	id: string;
	store: string;
	turns: number;
	edits: number;
	reverts: number;
	ctxNow: number;
	budget: number;
	budgetUtilPct: number | null;
	pctOfWindowNow: number | null;
	peakCtx: number;
	pctOfWindowAtPeak: number | null;
	cacheHitPct: number | null;
	avgUTurnRecent: number | null;
	folds: number;
	charsSavedEst: number;
	totalCost: number | null;
	perTurnCost: number | null;
	gateHits: number;
	noteCounts: Record<string, number>;
	notesActed: number;
	errors: number;
	errorKinds: string;
	errorTools: string;
	recallCalls: number;
	anomalies: string[];
}

export function readState(dir: string): Partial<StateMeta> {
	const statePath = join(dir, ".state", "state.json");
	if (!existsSync(statePath)) return {};
	try {
		const st = JSON.parse(readFileSync(statePath, "utf8")) as { meta?: Record<string, unknown> };
		const m = (st.meta ?? st) as Record<string, unknown>;
		const num = (k: string): number | undefined => (typeof m[k] === "number" ? (m[k] as number) : undefined);
		return {
			turn: num("turn"),
			transcriptEdits: num("transcriptEdits"),
			transcriptReverts: num("transcriptReverts"),
			inputTokens: num("inputTokens"),
			cacheReadTokens: num("cacheReadTokens"),
			outputTokens: num("outputTokens"),
			costUsd: num("costUsd"),
			lastContextTokens: num("lastContextTokens"),
			contextWindow: num("contextWindow"),
			nextEntryId: num("nextEntryId"),
		};
	} catch {
		return {};
	}
}

function scanSession(dir: string, id: string, store: string): SessionReport | null {
	const transcript = join(dir, "transcript.jsonl");
	if (!existsSync(transcript)) return null;
	const raw = readFileSync(transcript, "utf8");
	const st = readState(dir);

	const meters: MeterSample[] = [];
	const foldSpans = new Map<string, [number, number]>();
	const noteEvents: Array<{ turn: number; type: string }> = [];
	const foldTurns: number[] = [];
	let lastMeterTurn = 0;
	let gateHits = 0;
	let errors = 0;
	let recallCalls = 0;
	const errorTools = new Map<string, number>();
	const errorKinds = new Map<string, number>();
	const nextEntryId = st.nextEntryId ?? Number.POSITIVE_INFINITY;

	for (const line of raw.split("\n")) {
		const isScannable = line.includes('"role":"user"') || line.includes('"role":"toolResult"');
		if (isScannable) {
			const m = METER_RE.exec(line);
			if (m) {
				const turn = Number(m[1]);
				const lastTurn = meters.length > 0 ? meters[meters.length - 1]!.turn : null;
				// Consecutive-turn filter: real meters advance by ~1 per turn; quoted
				// foreign meters jump ahead and stall the chain.
				const ok = lastTurn === null || (turn > lastTurn && turn <= lastTurn + 2);
				if (ok) {
					lastMeterTurn = turn;
					meters.push({
						turn,
						ctx: parseTok(m[4]!),
						window: parseTok(m[8] ?? m[5]!),
						pct: m[7] ? Number(m[7]) : m[6] ? Number(m[6]) : null,
						u: m[10] ? parseTok(m[10]) : 0,
					});
				}
				// Notes ride the statusLine (meter + note) on user records for text-only
				// turns and on toolResult records for tool-call turns — scan both, gated on
				// a real meter co-occurring on the same record (quoted source/output never
				// carries one, which keeps contamination out).
				for (const n of line.matchAll(NOTE_RE)) {
					// Real notes ride the statusLine after the meter; quoted note text in
					// tool output (e.g. a session grepping transcripts) precedes it.
					if (n.index > m.index) noteEvents.push({ turn, type: n[1]! });
				}
			}
			const e = EDIT_RE.exec(line);
			if (e) {
				const span = e[1] + ".." + e[2];
				if (Number(e[2]) < nextEntryId && !foldSpans.has(span)) {
					foldSpans.set(span, [parseTok(e[5]!), parseTok(e[6]!)]);
					foldTurns.push(lastMeterTurn + 1);
				}
			}
			if (GATE_RE.test(line)) gateHits += 1;
		}
		// Recall calls are direct compact_context calls or codemode tools.compact_context({recall:...}) sub-calls.
		if (
			(line.includes('"name":"compact_context"') && line.includes('"recall"')) ||
			(line.includes('"name":"codemode"') && /compact_context\s*\(\s*\{[^}]*recall/.test(line))
		) {
			recallCalls += 1;
		}
		if (line.includes('"isError":true')) {
			errors += 1;
			const tn = /"toolName":"([^"]+)"/.exec(line);
			if (tn) errorTools.set(tn[1]!, (errorTools.get(tn[1]!) ?? 0) + 1);
			for (const [kind, pat] of ERROR_KINDS) {
				if (pat.test(line)) {
					errorKinds.set(kind, (errorKinds.get(kind) ?? 0) + 1);
					break;
				}
			}
		}
	}

	const turns = st.turn ?? meters[meters.length - 1]?.turn ?? 0;
	const ctxNow = st.lastContextTokens ?? meters[meters.length - 1]?.ctx ?? 0;
	const window = st.contextWindow ?? meters.find((s) => s.window > 0)?.window ?? 0;
	const budget = Math.round(window * 0.15);
	const peak = meters.reduce((mx, s) => Math.max(mx, s.ctx), ctxNow);
	const peakWindow = meters.find((s) => s.ctx === peak && s.window > 0);
	const recent = meters.slice(-20);
	const avgU = recent.length > 0 ? Math.round(recent.reduce((s, x) => s + x.u, 0) / recent.length) : null;
	const cacheHitPct =
		st.inputTokens && st.inputTokens > 0 && st.cacheReadTokens != null
			? Math.round((st.cacheReadTokens / st.inputTokens) * 100)
			: null;
	const totalCost = st.costUsd ?? null;

	const noteCounts: Record<string, number> = {};
	for (const n of noteEvents) noteCounts[n.type] = (noteCounts[n.type] ?? 0) + 1;
	const notesActed = noteEvents.filter((n) => foldTurns.some((t) => t >= n.turn && t <= n.turn + 6)).length;

	const classified = Array.from(errorKinds.values()).reduce((s, x) => s + x, 0);
	const errorKindsStr =
		classified > 0 || errors > 0
			? Array.from(errorKinds.entries())
					.sort((a, b) => b[1] - a[1])
					.map(([k, c]) => k + " " + String(c))
					.join(", ") + (errors > classified ? (classified > 0 ? ", " : "") + "other " + String(errors - classified) : "")
			: "";

	const anomalies: string[] = [];
	if ((st.transcriptReverts ?? 0) > 0) anomalies.push("reverts=" + String(st.transcriptReverts));
	if (gateHits > 0) anomalies.push("gateHits=" + String(gateHits));
	if (peakWindow?.pct != null && peakWindow.pct > 20) anomalies.push("peak>" + Math.round(peakWindow.pct) + "%");
	if (errors > 3) anomalies.push("isError=" + String(errors));

	return {
		id,
		store,
		turns,
		edits: st.transcriptEdits ?? 0,
		reverts: st.transcriptReverts ?? 0,
		ctxNow,
		budget,
		budgetUtilPct: budget > 0 ? Math.round((ctxNow / budget) * 100) : null,
		pctOfWindowNow: window > 0 ? Math.round((ctxNow / window) * 1000) / 10 : null,
		peakCtx: peak,
		pctOfWindowAtPeak: peakWindow?.pct ?? null,
		cacheHitPct,
		avgUTurnRecent: avgU,
		folds: foldSpans.size,
		charsSavedEst: Array.from(foldSpans.values()).reduce((s, [a, b]) => s + Math.max(0, a - b), 0),
		totalCost,
		perTurnCost: totalCost != null && turns > 0 ? Math.round((totalCost / turns) * 1000) / 1000 : null,
		gateHits,
		noteCounts,
		notesActed,
		errors,
		errorKinds: errorKindsStr,
		errorTools: Array.from(errorTools.entries())
			.sort((a, b) => b[1] - a[1])
			.slice(0, 2)
			.map(([n, c]) => n + " " + String(c))
			.join(", "),
		recallCalls,
		anomalies,
	};
}

function fmt(n: number | null, suffix = ""): string {
	return n == null ? "-" : String(n) + suffix;
}

export function scanNativeV2File(filePath: string): SessionReport | null {
	const raw = readFileSync(filePath, "utf8");
	if (!raw.includes("pi-sawtooth:meter") && !raw.includes('"type":"context_edit"')) return null;
	if (!raw.includes("[m] t")) return null;

	let sessionId = "";
	let edits = 0;
	let inputTokens = 0;
	let cacheReadTokens = 0;
	let costUsd = 0;
	let lastProviderCtx = 0;
	const meters: MeterSample[] = [];
	const foldSpans = new Map<string, [number, number]>();
	const noteEvents: Array<{ turn: number; type: string }> = [];
	const foldTurns: number[] = [];
	let lastMeterTurn = 0;
	let gateHits = 0;
	let errors = 0;
	let recallCalls = 0;
	const errorTools = new Map<string, number>();
	const errorKinds = new Map<string, number>();

	for (const line of raw.split("\n")) {
		if (!line) continue;
		if (!sessionId && line.includes('"type":"session"')) {
			const mId = /"id":"([^"]+)"/.exec(line);
			if (mId) sessionId = mId[1]!;
		}
		if (line.includes('"customType":"sawtooth-edit"')) edits += 1;
		if (line.includes('"role":"assistant"') && line.includes('"usage":{')) {
			try {
				const rec = JSON.parse(line) as { message?: { usage?: { input?: number; cacheRead?: number; cacheWrite?: number; cost?: { total?: number } } } };
				const u = rec.message?.usage;
				if (u) {
					const callCtx = (u.input ?? 0) + (u.cacheRead ?? 0) + (u.cacheWrite ?? 0);
					if (callCtx > 0) lastProviderCtx = callCtx;
					inputTokens += callCtx;
					cacheReadTokens += u.cacheRead ?? 0;
					costUsd += u.cost?.total ?? 0;
				}
			} catch {
				// ignore malformed line
			}
		}
		const isMeterCarrier =
			line.includes('"type":"context_edit"') || line.includes('"customType":"pi-sawtooth:meter"');
		if (isMeterCarrier) {
			const allM = Array.from(line.matchAll(new RegExp(METER_RE.source, "g")));
			const m = allM.length > 0 ? allM[allM.length - 1]! : null;
			if (m) {
				const turn = Number(m[1]);
				const lastTurn = meters.length > 0 ? meters[meters.length - 1]!.turn : null;
				if (lastTurn === null || (turn > lastTurn && turn <= lastTurn + 2)) {
					lastMeterTurn = turn;
					meters.push({
						turn,
						ctx: parseTok(m[4]!),
						window: parseTok(m[8] ?? m[5]!),
						pct: m[7] ? Number(m[7]) : m[6] ? Number(m[6]) : null,
						u: m[10] ? parseTok(m[10]) : 0,
					});
				}
				for (const n of line.matchAll(NOTE_RE)) {
					if (n.index > m.index) noteEvents.push({ turn, type: n[1]! });
				}
			}
			const e = EDIT_RE.exec(line);
			if (e) {
				const span = e[1] + ".." + e[2];
				if (!foldSpans.has(span)) {
					foldSpans.set(span, [parseTok(e[5]!), parseTok(e[6]!)]);
					foldTurns.push(lastMeterTurn + 1);
				}
			}
		}
		if (line.includes('"role":"toolResult"') && GATE_RE.test(line)) gateHits += 1;
		if (
			(line.includes('"name":"compact_context"') && line.includes('"recall"')) ||
			(line.includes('"name":"codemode"') && /compact_context\s*\(\s*\{[^}]*recall/.test(line))
		) {
			recallCalls += 1;
		}
		if (line.includes('"isError":true')) {
			errors += 1;
			const tn = /"toolName":"([^"]+)"/.exec(line);
			if (tn) errorTools.set(tn[1]!, (errorTools.get(tn[1]!) ?? 0) + 1);
			for (const [kind, pat] of ERROR_KINDS) {
				if (pat.test(line)) {
					errorKinds.set(kind, (errorKinds.get(kind) ?? 0) + 1);
					break;
				}
			}
		}
	}
	if (meters.length === 0 || !sessionId) return null;
	const turns = meters[meters.length - 1]!.turn;
	const ctxNow = lastProviderCtx > 0 ? lastProviderCtx : meters[meters.length - 1]!.ctx;
	const window = meters.find((s) => s.window > 0)?.window ?? 0;
	const budget = Math.round(window * 0.15);
	const peak = meters.reduce((mx, s) => Math.max(mx, s.ctx), ctxNow);
	const peakWindow = meters.find((s) => s.ctx === peak && s.window > 0);
	const recent = meters.slice(-20);
	const avgU = recent.length > 0 ? Math.round(recent.reduce((s, x) => s + x.u, 0) / recent.length) : null;
	const cacheHitPct = inputTokens > 0 ? Math.round((cacheReadTokens / inputTokens) * 100) : null;
	const totalCost = Math.round(costUsd * 1000) / 1000;
	const noteCounts: Record<string, number> = {};
	for (const n of noteEvents) noteCounts[n.type] = (noteCounts[n.type] ?? 0) + 1;
	const notesActed = noteEvents.filter((n) => foldTurns.some((t) => t >= n.turn && t <= n.turn + 6)).length;
	const classified = Array.from(errorKinds.values()).reduce((s, x) => s + x, 0);
	const errorKindsStr =
		classified > 0 || errors > 0
			? Array.from(errorKinds.entries())
					.sort((a, b) => b[1] - a[1])
					.map(([k, c]) => k + " " + String(c))
					.join(", ") + (errors > classified ? (classified > 0 ? ", " : "") + "other " + String(errors - classified) : "")
			: "";
	const anomalies: string[] = [];
	if (gateHits > 0) anomalies.push("gateHits=" + String(gateHits));
	if (peakWindow?.pct != null && peakWindow.pct > 20) anomalies.push("peak>" + Math.round(peakWindow.pct) + "%");
	if (errors > 3) anomalies.push("isError=" + String(errors));
	return {
		id: sessionId,
		store: "native-v2",
		turns,
		edits: Math.max(edits, foldSpans.size),
		reverts: 0,
		ctxNow,
		budget,
		budgetUtilPct: budget > 0 ? Math.round((ctxNow / budget) * 100) : null,
		pctOfWindowNow: window > 0 ? Math.round((ctxNow / window) * 1000) / 10 : null,
		peakCtx: peak,
		pctOfWindowAtPeak: peakWindow?.pct ?? null,
		cacheHitPct,
		avgUTurnRecent: avgU,
		folds: foldSpans.size,
		charsSavedEst: Array.from(foldSpans.values()).reduce((s, [a, b]) => s + Math.max(0, a - b), 0),
		totalCost,
		perTurnCost: turns > 0 ? Math.round((totalCost / turns) * 1000) / 1000 : null,
		gateHits,
		noteCounts,
		notesActed,
		errors,
		errorKinds: errorKindsStr,
		errorTools: Array.from(errorTools.entries()).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([n, c]) => n + " " + String(c)).join(", "),
		recallCalls,
		anomalies,
	};
}

function main(): void {
	const asJson = process.argv.includes("--json");
	const byId = new Map<string, SessionReport>();
	for (const store of STORES) {
		if (!existsSync(store.base)) continue;
		for (const name of readdirSync(store.base)) {
			const r = scanSession(join(store.base, name), name, store.tag);
			if (r) byId.set(r.id, r);
		}
	}
	if (existsSync(NATIVE_SESSIONS_DIR)) {
		for (const sub of readdirSync(NATIVE_SESSIONS_DIR, { withFileTypes: true })) {
			if (!sub.isDirectory()) continue;
			const subDir = join(NATIVE_SESSIONS_DIR, sub.name);
			for (const f of readdirSync(subDir)) {
				if (!f.endsWith(".jsonl")) continue;
				const r = scanNativeV2File(join(subDir, f));
				if (!r) continue;
				const prev = byId.get(r.id);
				if (!prev) {
					byId.set(r.id, r);
				} else if (r.turns >= prev.turns) {
					byId.set(r.id, {
						...r,
						store: "v1->v2",
						folds: Math.max(r.folds, prev.folds + r.folds),
						charsSavedEst: prev.charsSavedEst + r.charsSavedEst,
						peakCtx: Math.max(prev.peakCtx, r.peakCtx),
						pctOfWindowAtPeak: Math.max(prev.pctOfWindowAtPeak ?? 0, r.pctOfWindowAtPeak ?? 0) || null,
					});
				}
			}
		}
	}
	const reports: SessionReport[] = Array.from(byId.values());
	reports.sort((a, b) => b.turns - a.turns);

	if (asJson) {
		console.log(JSON.stringify(reports, null, "\t"));
		return;
	}

	const head = ["session", "store", "turns", "edits", "rev", "ctx", "bud%", "win%", "peak", "hit%", "u/t", "folds", "saved", "$/t", "gates", "anomalies"];
	const rows = reports.map((r) => [
		r.id.slice(0, 8),
		r.store,
		String(r.turns),
		String(r.edits),
		String(r.reverts),
		Math.round(r.ctxNow / 1000) + "k",
		fmt(r.budgetUtilPct, "%"),
		fmt(r.pctOfWindowNow, "%"),
		Math.round(r.peakCtx / 1000) + "k" + (r.pctOfWindowAtPeak != null ? " (" + Math.round(r.pctOfWindowAtPeak) + "%)" : ""),
		fmt(r.cacheHitPct, "%"),
		r.avgUTurnRecent != null ? String(Math.round(r.avgUTurnRecent / 100) / 10) + "k" : "-",
		String(r.folds),
		Math.round(r.charsSavedEst / 1000) + "kc",
		r.perTurnCost != null ? "$" + String(r.perTurnCost) : "-",
		String(r.gateHits),
		r.anomalies.join(",") || "ok",
	]);
	const widths = head.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i]!.length)));
	const line = (cells: string[]) => cells.map((c, i) => c.padEnd(widths[i]!)).join(" | ");
	console.log(line(head));
	console.log(widths.map((w) => "-".repeat(w)).join("-|-"));
	for (const r of rows) console.log(line(r));
	console.log("");
	for (const r of reports) {
		const totalNotes = Object.values(r.noteCounts).reduce((s, x) => s + x, 0);
		const notesStr = totalNotes > 0
			? " notes=opp:" + String(r.noteCounts.opportunistic ?? 0) +
				"/adv:" + String(r.noteCounts.advisory ?? 0) +
				"/esc:" + String(r.noteCounts.escalation ?? 0) +
				" acted=" + String(r.notesActed) + " (" + Math.round((r.notesActed / totalNotes) * 100) + "% within 6t)"
			: "";
		console.log(
			r.id.slice(0, 8) +
				" [" + r.store + "]: recallCalls=" + String(r.recallCalls) +
				" isError=" + String(r.errors) + (r.errorTools ? " (" + r.errorTools + ": " + r.errorKinds + ")" : "") +
				notesStr +
				" total$=" + String(r.totalCost ?? "-"),
		);
	}
}

if (process.argv[1] && process.argv[1].endsWith("report.ts")) main();
