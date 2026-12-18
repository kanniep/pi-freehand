/**
 * A/B protocol core: shared types, strict-LF JSONL framing, pure event aggregation,
 * seeded RNG, and arm definitions. Offline-testable (no pi spawn, no API spend).
 *
 * Ground truth = actual provider billing captured from pi --mode json events:
 * assistant message_end.message.usage (authoritative) + compaction_end.result.usage.
 */

export interface Usage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
}

export type ArmName = "baseline-none" | "masking-only" | "summary-only" | "sawtooth";

export interface ArmDef {
	name: ArmName;
	/** Extension file loaded via -e, relative to repo root. null = no extension (native pi). */
	extensionRelPath: string | null;
	description: string;
}

export const ARMS: Record<ArmName, ArmDef> = {
	"baseline-none": { name: "baseline-none", extensionRelPath: null, description: "Native pi default compaction only; no working-memory extension." },
	"masking-only": { name: "masking-only", extensionRelPath: "scripts/ab/arms/masking-only.ts", description: "Tier-0 structural observation masking via context hook; never folds prose." },
	"summary-only": { name: "summary-only", extensionRelPath: "scripts/ab/arms/summary-only.ts", description: "Threshold prose compaction via ctx.compact(); no masking." },
	sawtooth: { name: "sawtooth", extensionRelPath: "extensions/index.ts", description: "Full pi-sawtooth opportunistic-v2 working memory (the shipped extension)." },
};

export const ARM_ORDER: ArmName[] = ["baseline-none", "masking-only", "summary-only", "sawtooth"];

export interface CallRec { idx: number; ts: number; usage: Usage }
export interface CompactionRec {
	reason: string; tokensBefore: number; estimatedTokensAfter: number;
	usage: Usage | null; aborted: boolean; willRetry: boolean;
}

export interface RunResult {
	taskId: string; seed: number; arm: ArmName; blockId: string; orderIdx: number;
	sessionId: string | null; sessionFile: string | null;
	startedAt: number; endedAt: number; wallMs: number;
	model: string; thinking: string;
	turns: number; toolCalls: number; toolErrors: number;
	calls: CallRec[];
	totalCostUsd: number; totalInput: number; totalOutput: number; totalCacheRead: number; totalCacheWrite: number;
	cacheHitPct: number; peakCtxTokens: number;
	compactions: CompactionRec[]; compactionCount: number; summarizerCostUsd: number;
	retries: number; aborted: boolean;
	success: boolean; successDetail: string;
	rawEventsFile: string | null;
	milestonesPassed?: number; milestonesTotal?: number;
	standingRulesPassed?: number; standingRulesTotal?: number;
	compactCalls?: number; recallCalls?: number; reReadCalls?: number;
}

export interface AggregateMeta {
	taskId: string; seed: number; arm: ArmName; blockId: string; orderIdx: number;
	model: string; thinking: string; startedAt: number; rawEventsFile: string | null;
	success: boolean; successDetail: string;
	milestonesPassed?: number; milestonesTotal?: number;
	standingRulesPassed?: number; standingRulesTotal?: number;
}

/** mulberry32 seeded PRNG (deterministic across arms/blocks). */
export function createRng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a |= 0; a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/** Fisher-Yates shuffle with seeded rng (randomize arm order within a block). */
export function shuffled<T>(arr: readonly T[], rng: () => number): T[] {
	const a = arr.slice();
	for (let i = a.length - 1; i > 0; i--) {
		const j = Math.floor(rng() * (i + 1));
		const tmp = a[i]!; a[i] = a[j]!; a[j] = tmp;
	}
	return a;
}

/**
 * Strict JSONL framing: split ONLY on LF (0x0A), strip an optional preceding CR.
 * Unicode line/paragraph separators (U+2028/U+2029) inside JSON strings are NOT
 * record boundaries (node readline would wrongly split them). Byte-oriented.
 */
export function createJsonlSplitter(): { push(chunk: Buffer | string): string[]; flush(): string[] } {
	let buf = Buffer.alloc(0);
	const drain = (final: boolean): string[] => {
		const out: string[] = [];
		let start = 0;
		for (;;) {
			const nl = buf.indexOf(0x0a, start);
			if (nl < 0) break;
			let end = nl;
			if (end > start && buf[end - 1] === 0x0d) end--;
			const line = buf.subarray(start, end).toString("utf8");
			if (line.length > 0) out.push(line);
			start = nl + 1;
		}
		buf = buf.subarray(start);
		if (final && buf.length > 0) {
			const line = buf.toString("utf8").replace(/\r$/, "");
			if (line.length > 0) out.push(line);
			buf = Buffer.alloc(0);
		}
		return out;
	};
	return {
		push(chunk) { buf = Buffer.concat([buf, Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, "utf8")]); return drain(false); },
		flush() { return drain(true); },
	};
}

const ZERO_USAGE: Usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };

function num(v: unknown): number { return typeof v === "number" && Number.isFinite(v) ? v : 0; }

function readUsage(u: any): Usage {
	if (!u || typeof u !== "object") return { ...ZERO_USAGE, cost: { ...ZERO_USAGE.cost } };
	const c = u.cost ?? {};
	return {
		input: num(u.input), output: num(u.output), cacheRead: num(u.cacheRead), cacheWrite: num(u.cacheWrite),
		totalTokens: num(u.totalTokens),
		cost: { input: num(c.input), output: num(c.output), cacheRead: num(c.cacheRead), cacheWrite: num(c.cacheWrite), total: num(c.total) },
	};
}

/** Prompt-side context tokens for a call (excludes generated output). */
export function promptTokens(u: Usage): number { return u.input + u.cacheRead + u.cacheWrite; }

/**
 * Pure aggregation of pi JSON session events into a RunResult.
 * Main-call cost = sum(assistant message_end usage.cost.total).
 * Summarizer cost = sum(compaction_end.result.usage.cost.total) (direct calls, not turns).
 */
export function aggregateEvents(events: readonly any[], meta: AggregateMeta): RunResult {
	const calls: CallRec[] = [];
	const compactions: CompactionRec[] = [];
	let sessionId: string | null = null;
	let sessionFile: string | null = null;
	let turns = 0, toolCalls = 0, toolErrors = 0, retries = 0, aborted = false;
	let compactCalls = 0, recallCalls = 0, reReadCalls = 0;
	const seenReads = new Set<string>();
	const pendingCompactById = new Map<string, "recall" | "compact">();
	const pendingCompactQueue: Array<"recall" | "compact"> = [];
	let endedAt = meta.startedAt;
	let pendingReason = "threshold";

	for (const ev of events) {
		if (!ev || typeof ev !== "object") continue;
		const t = ev.type;
		if (typeof ev.timestamp === "number") endedAt = Math.max(endedAt, ev.timestamp);
		switch (t) {
			case "session":
				sessionId = typeof ev.id === "string" ? ev.id : null;
				sessionFile = typeof ev.file === "string" ? ev.file : null;
				break;
			case "message_end": {
				const m = ev.message;
				if (m && m.role === "assistant" && m.usage) {
					const u = readUsage(m.usage);
					const ts = num(m.timestamp) || endedAt;
					calls.push({ idx: calls.length, ts, usage: u });
					endedAt = Math.max(endedAt, ts);
				}
				break;
			}
			case "turn_end": turns++; break;
			case "tool_execution_start": {
				if (ev.toolName === "compact_context") {
					const kind = Array.isArray(ev.args?.recall) ? "recall" : "compact";
					if (typeof ev.toolCallId === "string" && ev.toolCallId.length > 0) {
						pendingCompactById.set(ev.toolCallId, kind);
					} else {
						pendingCompactQueue.push(kind);
					}
				} else if (ev.toolName === "read" && typeof ev.args?.path === "string") {
					const norm = ev.args.path.replace(/^\.\//, "") + "#" + String(ev.args.offset ?? 1);
					if (seenReads.has(norm)) reReadCalls++;
					else seenReads.add(norm);
				}
				break;
			}
			case "tool_execution_end": {
				toolCalls++;
				if (ev.isError) toolErrors++;
				let kind: "recall" | "compact" | undefined;
				if (typeof ev.toolCallId === "string" && pendingCompactById.has(ev.toolCallId)) {
					kind = pendingCompactById.get(ev.toolCallId);
					pendingCompactById.delete(ev.toolCallId);
				} else if (ev.toolName === "compact_context") {
					kind = pendingCompactQueue.shift() ?? "compact";
				}
				if (kind && !ev.isError) {
					if (kind === "recall") recallCalls++;
					else compactCalls++;
				}
				break;
			}
			case "compaction_start": pendingReason = typeof ev.reason === "string" ? ev.reason : "threshold"; break;
			case "compaction_end": {
				const r = ev.result;
				compactions.push({
					reason: typeof ev.reason === "string" ? ev.reason : pendingReason,
					tokensBefore: num(r?.tokensBefore),
					estimatedTokensAfter: num(r?.estimatedTokensAfter),
					usage: r?.usage ? readUsage(r.usage) : null,
					aborted: ev.aborted === true,
					willRetry: ev.willRetry === true,
				});
				break;
			}
			case "auto_retry_start": retries++; break;
			case "agent_settled": aborted = ev.aborted === true; break;
			default: break;
		}
	}

	let totalInput = 0, totalOutput = 0, totalCacheRead = 0, totalCacheWrite = 0, mainCost = 0, peak = 0;
	for (const c of calls) {
		totalInput += c.usage.input; totalOutput += c.usage.output;
		totalCacheRead += c.usage.cacheRead; totalCacheWrite += c.usage.cacheWrite;
		mainCost += c.usage.cost.total; peak = Math.max(peak, promptTokens(c.usage));
	}
	let summarizerCostUsd = 0, compactionCount = 0;
	for (const c of compactions) { if (!c.aborted) compactionCount++; if (c.usage) summarizerCostUsd += c.usage.cost.total; }
	const denom = totalCacheRead + totalInput + totalCacheWrite;
	const cacheHitPct = denom > 0 ? Math.round((totalCacheRead / denom) * 1000) / 10 : 0;

	return {
		taskId: meta.taskId, seed: meta.seed, arm: meta.arm, blockId: meta.blockId, orderIdx: meta.orderIdx,
		sessionId, sessionFile, startedAt: meta.startedAt, endedAt, wallMs: Math.max(0, endedAt - meta.startedAt),
		model: meta.model, thinking: meta.thinking,
		turns, toolCalls, toolErrors, calls,
		totalCostUsd: Math.round((mainCost + summarizerCostUsd) * 1e6) / 1e6,
		totalInput, totalOutput, totalCacheRead, totalCacheWrite,
		cacheHitPct, peakCtxTokens: peak,
		compactions, compactionCount, summarizerCostUsd: Math.round(summarizerCostUsd * 1e6) / 1e6,
		retries, aborted, success: meta.success, successDetail: meta.successDetail, rawEventsFile: meta.rawEventsFile,
		milestonesPassed: meta.milestonesPassed, milestonesTotal: meta.milestonesTotal,
		standingRulesPassed: meta.standingRulesPassed, standingRulesTotal: meta.standingRulesTotal,
		compactCalls, recallCalls, reReadCalls,
	};
}
