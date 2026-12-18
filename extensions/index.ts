/**
 * pi-sawtooth — Cache-optimal self-managed working memory for standard Pi.
 *
 * Synthesizes findings from:
 * - FreeHand (Microsoft, arXiv:2612.02442): mutable append-only transcript + [m] meter
 *   with two optimal curation modes: tail-surgical pruning & sawtooth milestone folds.
 * - Context Language Models / CLM (Meta/MIT/UW, arXiv:2609.37725): visible turn IDs,
 *   budget-denominated meter, shrink gate, and prefix-cache suffix awareness.
 * - Context Has a Price (Yang et al., arXiv:2611.22238): prefix-cache break-even law
 *   R* = ((1 - c) * S_after) / (c * B_net) and 4 actionable summary anchors to stop
 *   1.5-3.0x file/command re-acquisition loops.
 * - CADOC (Yao et al., arXiv:2609.37012) & ACM (CMU/Meta, arXiv:2607.23809): batch
 *   pending replacements up to the protected Hot Tail once the cache frontier breaks,
 *   plus lossless on-demand recall of archived raw entries by ID.
 * - AgentFold (ICLR 2026, arXiv:2510.24699) & TokenPilot (arXiv:2606.17016):
 *   multi-scale summary consolidation and byte-identical prompt prefixes.
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import {
	type ExtensionAPI,
	type ExtensionContext,
	type TurnEndEvent,
	getAgentDir,
} from "@earendil-works/pi-coding-agent";

type ReadonlySessionManager = ExtensionContext["sessionManager"];
import { Type } from "typebox";
import {
	formatCompactTokens,
	formatFillPercent,
	formatFullMeterLine,
	formatStatusLine,
	type SawtoothMeta,
	getContextFillRatio,
	recordTurnUsage,
	type TranscriptEditEvent,
	type TranscriptRevertEvent,
} from "./meter.ts";
import {
	hasNativeBranchEdits,
	NATIVE_METER_CUSTOM_TYPE,
	NativeSessionBridge,
} from "./session-bridge.ts";
import {
	buildStructuralStub,
	STRUCTURAL_OUTLIER_CHARS,
	STRUCTURAL_STUB_MIN_CHARS,
} from "./structural-stub.ts";
import {
	type ActiveEntry,
	type CompactionPatchInput,
	hasLegacyShadowEdits,
	TranscriptManager,
} from "./transcript.ts";

export {
	buildStructuralStub,
	hasNativeBranchEdits,
	NativeSessionBridge,
	STRUCTURAL_OUTLIER_CHARS,
	STRUCTURAL_STUB_MIN_CHARS,
};

const EDIT_ENTRY_TYPE = "sawtooth-edit";
const REVERT_ENTRY_TYPE = "sawtooth-revert";

// Experiment override (PI_AB_SOFT_BUDGET): scales the soft budget AND the coupled
// post-prune / hard-gate ratios proportionally so fold logic stays consistent.
// Default (env unset) is identical to the shipped 0.15 / 0.11 / 0.20.
const SOFT_OVERRIDE = (() => { const v = Number(process.env.PI_AB_SOFT_BUDGET); return Number.isFinite(v) && v > 0 && v < 1 ? v : null; })();
export const SOFT_BUDGET_RATIO = SOFT_OVERRIDE ?? 0.15;
export const TARGET_POST_PRUNE_RATIO = SOFT_OVERRIDE != null ? SOFT_OVERRIDE * (0.11 / 0.15) : 0.11;
export const HARD_GATE_RATIO = SOFT_OVERRIDE != null ? SOFT_OVERRIDE * (0.20 / 0.15) : 0.20;
export const OVER_BUDGET_GRACE_TURNS = 3;

const PROTECTED_TAIL_CHARS = 96_000; // ~24k tokens Hot Tail (CADOC T_hot) kept raw & untouched
const MIN_PROTECTED_TAIL_ENTRIES = 6;
const MAX_PRESERVED_SUMMARY_TOKENS = 18_000; // AgentFold multi-scale rollup cap for stacked summaries
const CACHE_DISCOUNT_RATIO = 0.10; // Conservative c = cache_read / uncached price ratio (0.05-0.10 across frontier APIs)
const MAX_TAIL_SURGICAL_BREAKEVEN_TURNS = 15; // Yang et al. Eq. 2: R* <= 15 turns
const MAX_TAIL_SURGICAL_REBUILD_TOKENS = 38_000; // Max S_after for tail-surgical before sawtooth fold dominates
const POST_EDIT_GRACE_TURNS = 2;
const MAX_CONSECUTIVE_BLOCKED_TURNS = 2;

function getBranchMessages(ctx: ExtensionContext): AgentMessage[] {
	try {
		return ctx.sessionManager.buildSessionProjection().messages.filter((m) => m.role !== "system");
	} catch {
		return [];
	}
}

function getSessionDir(sessionId: string): string {
	const safe = sessionId.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 96) || "default";
	const dir = join(getAgentDir(), "pi-sawtooth", "sessions", safe);
	if (!existsSync(dir)) {
		// One-time migration from the legacy pi-freehand-memory data dir (atomic dir rename).
		const legacy = join(getAgentDir(), "freehand-memory", "sessions", safe);
		if (existsSync(legacy)) {
			mkdirSync(dirname(dir), { recursive: true });
			try {
				renameSync(legacy, dir);
			} catch {
				// concurrent migration or cross-device move; fall through to a fresh dir
			}
		}
	}
	return dir;
}

function entryTextPreview(entry: ActiveEntry): { text: string; chars: number } {
	const raw = entry.record.content;
	if (typeof raw === "string") return { text: raw, chars: raw.length };
	if (Array.isArray(raw)) {
		const joined = raw
			.map((b) =>
				typeof b === "string"
					? b
					: b && typeof b === "object" && "text" in b && typeof (b as { text?: unknown }).text === "string"
						? (b as { text: string }).text
						: "",
			)
			.filter(Boolean)
			.join(" ");
		return { text: joined, chars: JSON.stringify(raw).length };
	}
	const s = raw == null ? "" : JSON.stringify(raw);
	return { text: s, chars: s.length };
}

function estimateTokensFromChars(chars: number): number {
	return Math.max(1, Math.round(chars / 4));
}

function snapCutoffBackward(entries: ActiveEntry[], idx: number): number {
	let cutIdx = idx;
	while (cutIdx > 0 && entries[cutIdx]!.message.role === "toolResult") {
		cutIdx -= 1;
	}
	if (cutIdx > 0 && entries[cutIdx]!.message.role === "assistant") {
		const hasCall = (entries[cutIdx]!.message as AssistantMessage).content.some((b) => b.type === "toolCall");
		if (hasCall) cutIdx -= 1;
	}
	return cutIdx;
}

/**
 * Compute the highest index in entries eligible for curation, protecting
 * both >=MIN_PROTECTED_TAIL_ENTRIES recent entries and ~24k tokens of active
 * Hot Tail (capped at 45% of total chars so smaller contexts still expose a prefix).
 */
export function computeSafeCutoffIndex(entries: ActiveEntry[]): number {
	if (entries.length <= 3) return -1;
	const entryChars = entries.map((e) => entryTextPreview(e).chars);
	const totalChars = entryChars.reduce((a, b) => a + b, 0);
	const targetTailChars = Math.min(PROTECTED_TAIL_CHARS, Math.floor(totalChars * 0.45));

	const maxCutIdx = entries.length > 8 ? entries.length - (MIN_PROTECTED_TAIL_ENTRIES + 1) : entries.length - 3;
	let tailChars = 0;
	for (let i = entries.length - 1; i > maxCutIdx; i--) {
		tailChars += entryChars[i]!;
	}
	let cutIdx = maxCutIdx;
	while (cutIdx > 1 && tailChars < targetTailChars) {
		tailChars += entryChars[cutIdx]!;
		cutIdx -= 1;
	}
	return snapCutoffBackward(entries, cutIdx);
}

export function computeSafeCutoffId(entries: ActiveEntry[]): number | null {
	const idx = computeSafeCutoffIndex(entries);
	return idx >= 0 ? entries[idx]!.id : null;
}

export interface SurgicalSubtaskCandidate {
	startId: number;
	endId: number;
	startIdx: number;
	endIdx: number;
	entryCount: number;
	estTokens: number;
	label: string;
}

export interface SurgicalOutputCandidate {
	id: number;
	idx: number;
	estTokens: number;
}

export type CurationRegime = "tail-surgical" | "sawtooth-fold";

export interface SurgicalCurationPlan {
	regime: CurationRegime;
	estBreakEvenTurns: number | null;
	outputs: SurgicalOutputCandidate[];
	subtasks: SurgicalSubtaskCandidate[];
	protectedFromId: number | null;
	landmarks: string;
	/** Cache-optimal ready-to-paste argument literal for compact_context(...). */
	suggestedCallArg: string;
}

function isCondensedSummaryEntry(entry: ActiveEntry): boolean {
	if (entry.record.role !== "user") return false;
	const { text, chars } = entryTextPreview(entry);
	const trimmed = text.trimStart();
	if (
		chars < 28_000 &&
		(trimmed.startsWith("[Condensed") ||
			trimmed.startsWith("[Compacted") ||
			trimmed.startsWith("(Session") ||
			trimmed.startsWith("## Session") ||
			trimmed.includes("recall via compact_context"))
	) {
		return true;
	}
	return false;
}

function isAlreadyCondensedSingleSummary(chunk: ActiveEntry[]): boolean {
	return chunk.length === 1 && isCondensedSummaryEntry(chunk[0]!);
}

export interface ModelCostLike {
	provider?: string;
	api?: string;
	cost?: {
		input?: number;
		cacheRead?: number;
		cacheWrite?: number;
	};
}

/**
 * Head-snapshot implicit KV caches (Google Gemini / Vertex / Gemini CLI):
 * Live provider billing shows ANY mutation behind the previous call's prompt head
 * collapses `cacheRead` back to static `system + tools` (~2-3k tokens) rather than
 * partial-matching Longest-Common-Prefix (LCP) up to the edit offset. Every edit
 * therefore rebuilds the ENTIRE remaining dynamic transcript (`totalToks - netSaved`),
 * making single-entry `[id,id]` tail trims and warm below-budget nibbles net-negative.
 */
export function isHeadSnapshotCacheModel(model?: ModelCostLike | null): boolean {
	const p = (model?.provider ?? "").toLowerCase();
	const a = (model?.api ?? "").toLowerCase();
	return p.startsWith("google") || a.startsWith("google");
}

const DEFAULT_CACHE_PENALTY_FACTOR = (1 - CACHE_DISCOUNT_RATIO) / CACHE_DISCOUNT_RATIO; // 9x at c = 0.10

/**
 * Effective cache-read discount ratio c = w_read / w_bust from live model pricing
 * (e.g. Gemini 4 = 0.05, Qwen4-Max = 0.04 due to 1.25x cacheWrite, GLM-5.3 = 0.186).
 */
export function computeEffectiveCacheDiscount(model?: ModelCostLike | null): number {
	const cost = model?.cost;
	const input = cost?.input ?? 0;
	const cacheRead = cost?.cacheRead ?? 0;
	const cacheWrite = cost?.cacheWrite ?? 0;
	const wBust = cacheWrite > 0 ? cacheWrite : input;
	if (wBust <= 0 || cacheRead <= 0 || cacheRead >= wBust) return CACHE_DISCOUNT_RATIO;
	return Math.max(0.01, Math.min(0.9, cacheRead / wBust));
}

/**
 * Yang et al. Eq. 2 cache-bust penalty multiplier (w_bust - w_read) / w_read,
 * clamped to [1, 30] so extreme discounts (0.02x) still allow true zero-suffix tail trims.
 */
export function computeCachePenaltyFactor(model?: ModelCostLike | null): number {
	const cost = model?.cost;
	const input = cost?.input ?? 0;
	const cacheRead = cost?.cacheRead ?? 0;
	const cacheWrite = cost?.cacheWrite ?? 0;
	const wBust = cacheWrite > 0 ? cacheWrite : input;
	if (wBust <= 0 || cacheRead <= 0) return DEFAULT_CACHE_PENALTY_FACTOR;
	if (cacheRead >= wBust) return 1;
	const raw = (wBust - cacheRead) / cacheRead;
	return Math.round(Math.max(1, Math.min(30, raw)) * 100) / 100;
}

export function computeBreakEvenTurns(
	netSavedTokens: number,
	suffixRebuildTokens: number,
	penaltyFactor = DEFAULT_CACHE_PENALTY_FACTOR,
): number {
	if (netSavedTokens <= 0) return Number.POSITIVE_INFINITY;
	return Math.round(((penaltyFactor * Math.max(0, suffixRebuildTokens)) / netSavedTokens) * 10) / 10;
}

/**
 * Cache-optimal two-regime curation planner:
 *
 * 1. Regime 1 ("tail-surgical", FreeHand Fig. 7a/b + Yang et al. Eq. 2 + CADOC Eq. 14):
 *    When bulky stale toolResults or a recent completed subtask sit near the tail
 *    such that suffix rebuild S_after <= 38k tokens and break-even R* <= 15 turns,
 *    prune from that tail point (sweeping any later bulky toolResults into the same
 *    batch at zero extra cache break), keeping the entire earlier prefix 100% cached.
 *
 * 2. Regime 2 ("sawtooth-fold", FreeHand Fig. 6b + CADOC Eq. 14 + CLM + AgentFold):
 *    When bloat is distributed across the prefix so reaching back would invalidate
 *    >38k of suffix anyway (making an early-head single-subtask nibble a cache-bust
 *    trap!), fold the entire uncompacted prefix [foldStart..hotTailCutoff] in one
 *    sawtooth batch (R* ~ 1.5-2.5 turns), keeping leading summaries (<18k tok) cached
 *    and keeping the ~24k Hot Tail verbatim. If stacked leading summaries exceed 18k
 *    tokens across many cycles, roll them into the sawtooth fold (AgentFold).
 */
export function planSurgicalCuration(
	entries: ActiveEntry[],
	excessTokens = 25_000,
	opts?: { penaltyFactor?: number; headSnapshotCache?: boolean },
): SurgicalCurationPlan {
	const penaltyFactor = opts?.penaltyFactor ?? DEFAULT_CACHE_PENALTY_FACTOR;
	const headSnapshotCache = Boolean(opts?.headSnapshotCache);
	if (entries.length === 0) {
		return {
			regime: "sawtooth-fold",
			estBreakEvenTurns: null,
			outputs: [],
			subtasks: [],
			protectedFromId: null,
			landmarks: "",
			suggestedCallArg: '{replaces:[start, end], summary:"..."}',
		};
	}

	const entryToks = entries.map((e) => estimateTokensFromChars(entryTextPreview(e).chars));
	const totalToks = entryToks.reduce((a, b) => a + b, 0);
	const suffixToksFrom = (startIdx: number): number => {
		let sum = 0;
		for (let i = Math.max(0, startIdx); i < entryToks.length; i++) sum += entryToks[i]!;
		return sum;
	};

	const cutIdx = computeSafeCutoffIndex(entries);
	const curatable = cutIdx >= 0 ? entries.slice(0, cutIdx + 1) : [];
	const protectedFromId = cutIdx >= 0 && cutIdx + 1 < entries.length ? entries[cutIdx + 1]!.id : null;

	// Determine how many leading condensed summaries to preserve vs consolidate (AgentFold cap).
	let preservedPrefixIdx = 0;
	let preservedSummaryToks = 0;
	while (preservedPrefixIdx < curatable.length && isCondensedSummaryEntry(curatable[preservedPrefixIdx]!)) {
		preservedSummaryToks += entryToks[preservedPrefixIdx]!;
		preservedPrefixIdx += 1;
	}
	const foldStartIdx =
		headSnapshotCache || preservedSummaryToks > MAX_PRESERVED_SUMMARY_TOKENS
			? 0
			: Math.min(preservedPrefixIdx, Math.max(0, curatable.length - 1));

	// 1. Bulky outlier toolResults (>=3k tokens / 12k chars) from foldStartIdx up to entries.length - 4
	// (protects the latest 2 tool turns raw while allowing in-place [id,id] Tier 0 stubs near the tail
	// before 24k tokens pile on top of them and blow past R* <= 15t on 19x-24x cache-discount models!).
	const outlierScanLimit = Math.max(curatable.length, entries.length - 4);
	const allBulkyOutputs: SurgicalOutputCandidate[] = [];
	for (let i = foldStartIdx; i < outlierScanLimit; i++) {
		const e = entries[i]!;
		if (e.record.role !== "toolResult") continue;
		const chars = entryTextPreview(e).chars;
		if (chars >= 12_000) {
			allBulkyOutputs.push({ id: e.id, idx: i, estTokens: estimateTokensFromChars(chars) });
		}
	}
	const outputs = [...allBulkyOutputs].sort((a, b) => b.estTokens - a.estTokens).slice(0, 3);

	// 2. Partition curatable region from foldStartIdx into discrete user-turn / subtask chunks
	const rawChunks: Array<{ entries: ActiveEntry[]; startIdx: number; endIdx: number }> = [];
	let curEntries: ActiveEntry[] = [];
	let curStart = foldStartIdx;
	for (let i = foldStartIdx; i < curatable.length; i++) {
		const e = curatable[i]!;
		const preview = entryTextPreview(e);
		const isRealUserTurn = e.record.role === "user" && !preview.text.trimStart().startsWith("[m] ");
		if (isRealUserTurn && curEntries.length > 0) {
			rawChunks.push({ entries: curEntries, startIdx: curStart, endIdx: i - 1 });
			curEntries = [e];
			curStart = i;
		} else {
			if (curEntries.length === 0) curStart = i;
			curEntries.push(e);
		}
	}
	if (curEntries.length > 0) {
		rawChunks.push({ entries: curEntries, startIdx: curStart, endIdx: curatable.length - 1 });
	}

	const mergedChunks: Array<{ entries: ActiveEntry[]; startIdx: number; endIdx: number }> = [];
	const TARGET_SUBTASK_CHARS = 140_000;
	for (const ch of rawChunks) {
		if (isAlreadyCondensedSingleSummary(ch.entries)) {
			mergedChunks.push(ch);
			continue;
		}
		const chChars = ch.entries.reduce((s, e) => s + entryTextPreview(e).chars, 0);
		const prev = mergedChunks[mergedChunks.length - 1];
		if (prev && !isAlreadyCondensedSingleSummary(prev.entries)) {
			const prevChars = prev.entries.reduce((s, e) => s + entryTextPreview(e).chars, 0);
			if (prevChars < 24_000 && prevChars + chChars <= TARGET_SUBTASK_CHARS) {
				prev.entries.push(...ch.entries);
				prev.endIdx = ch.endIdx;
				continue;
			}
		}
		mergedChunks.push({ entries: [...ch.entries], startIdx: ch.startIdx, endIdx: ch.endIdx });
	}

	const subtasks: SurgicalSubtaskCandidate[] = [];
	for (const ch of mergedChunks) {
		if (isAlreadyCondensedSingleSummary(ch.entries)) continue;
		const endSnapOffset = snapCutoffBackward(ch.entries, ch.entries.length - 1);
		if (endSnapOffset < 0) continue;
		const validSlice = ch.entries.slice(0, endSnapOffset + 1);
		const chars = validSlice.reduce((s, e) => s + entryTextPreview(e).chars, 0);
		if (validSlice.length < 2 && chars < 2_400) continue;
		const firstUser = validSlice.find((e) => e.record.role === "user") ?? validSlice[0]!;
		const label = entryTextPreview(firstUser).text.replace(/\s+/g, " ").trim().slice(0, 22);
		subtasks.push({
			startId: validSlice[0]!.id,
			endId: validSlice[validSlice.length - 1]!.id,
			startIdx: ch.startIdx,
			endIdx: ch.startIdx + endSnapOffset,
			entryCount: validSlice.length,
			estTokens: estimateTokensFromChars(chars),
			label,
		});
	}

	// 3. Evaluate Regime 1 (Tail-Surgical) vs Regime 2 (Sawtooth Batch Fold up to Hot Tail)
	// Note: when stacked leading summaries exceed 18k tokens (AgentFold cap), skip Regime 1 so
	// Regime 2 consolidates the stacked summaries + completed prefix in one multi-scale rollup.
	const needsSummaryRollup = preservedSummaryToks > MAX_PRESERVED_SUMMARY_TOKENS;
	// Tail-surgical must clear >=80% of excessTokens in <=3 outlier outputs (or 1 tail subtask) while
	// keeping >=55% of context cached; otherwise a single Regime 2 sawtooth fold strictly dominates.
	const minSurgicalSave = Math.max(4_800, Math.round(excessTokens * 0.80));
	const minPreservedPrefixRatio = 0.55;

	interface CandidateBatch {
		callArg: string;
		netSaved: number;
		rebuildSuffix: number;
		breakEvenTurns: number;
		preservedPrefix: number;
	}

	const tailCandidates: CandidateBatch[] = [];

	if (!needsSummaryRollup && !headSnapshotCache) {
		// 3a. Tail-anchored outlier output batches (1-3 bulky dumps): keep >=55% of context cached
		for (const anchor of allBulkyOutputs) {
			const preservedPrefix = totalToks - suffixToksFrom(anchor.idx);
			if (preservedPrefix < totalToks * minPreservedPrefixRatio) continue;
			const swept = allBulkyOutputs
				.filter((o) => o.idx >= anchor.idx)
				.sort((a, b) => a.idx - b.idx)
				.slice(0, 3);
			const grossRemoved = swept.reduce((s, o) => s + o.estTokens, 0);
			const estSummary = swept.length * 120;
			const netSaved = Math.max(0, grossRemoved - estSummary);
			const rebuildSuffix = Math.max(0, suffixToksFrom(anchor.idx) - netSaved);
			const rStar = computeBreakEvenTurns(netSaved, rebuildSuffix, penaltyFactor);
			if (
				netSaved >= minSurgicalSave &&
				rebuildSuffix <= MAX_TAIL_SURGICAL_REBUILD_TOKENS &&
				rStar <= MAX_TAIL_SURGICAL_BREAKEVEN_TURNS
			) {
				const fmtOutlier = (o: SurgicalOutputCandidate): string =>
					o.estTokens * 4 >= STRUCTURAL_OUTLIER_CHARS
						? `{replaces:[${o.id}, ${o.id}]}`
						: `{replaces:[${o.id}, ${o.id}], summary:"..."}`;
				const callArg =
					swept.length === 1
						? fmtOutlier(swept[0]!)
						: `{edits:[${swept.map(fmtOutlier).join(", ")}]}`;
				tailCandidates.push({
					callArg,
					netSaved,
					rebuildSuffix,
					breakEvenTurns: rStar,
					preservedPrefix,
				});
			}
		}

		// 3b. Tail-most single exploratory subtask fold: when the latest completed subtask alone covers
		// >=75% of excessTokens while keeping >=55% of total context cached before it.
		// (If folding would reach back across multiple older subtasks, Regime 2 sawtooth-fold dominates
		// because moving startId earlier adds 0 uncached suffix tokens while freeing all older bloat.)
		const tailSub = subtasks.length >= 2 ? subtasks[subtasks.length - 1] : undefined;
		if (tailSub) {
			const preservedPrefix = totalToks - suffixToksFrom(tailSub.startIdx);
			const endEntry = curatable[curatable.length - 1]!;
			const grossRemoved = suffixToksFrom(tailSub.startIdx) - suffixToksFrom(cutIdx + 1);
			const estSummary = Math.min(1_800, Math.max(300, Math.round(grossRemoved * 0.08)));
			const netSaved = Math.max(0, grossRemoved - estSummary);
			const rebuildSuffix = Math.max(0, suffixToksFrom(cutIdx + 1) + estSummary);
			const rStar = computeBreakEvenTurns(netSaved, rebuildSuffix, penaltyFactor);
			if (
				preservedPrefix >= totalToks * minPreservedPrefixRatio &&
				netSaved >= minSurgicalSave &&
				rebuildSuffix <= MAX_TAIL_SURGICAL_REBUILD_TOKENS &&
				rStar <= MAX_TAIL_SURGICAL_BREAKEVEN_TURNS
			) {
				tailCandidates.push({
					callArg: `{replaces:[${tailSub.startId}, ${endEntry.id}], summary:"..."}`,
					netSaved,
					rebuildSuffix,
					breakEvenTurns: rStar,
					preservedPrefix,
				});
			}
		}
	}

	tailCandidates.sort((a, b) => a.breakEvenTurns - b.breakEvenTurns || b.netSaved - a.netSaved);
	const bestTail = tailCandidates[0];

	let regime: CurationRegime = "sawtooth-fold";
	let suggestedCallArg: string;
	let estBreakEvenTurns: number | null = null;

	if (bestTail) {
		regime = "tail-surgical";
		suggestedCallArg = bestTail.callArg;
		estBreakEvenTurns = bestTail.breakEvenTurns;
	} else if (curatable.length > foldStartIdx) {
		// Regime 2: Sawtooth fold [foldStart..cutIdx] keeping Hot Tail intact (never early-head nibble!)
		const startEntry = curatable[foldStartIdx]!;
		const endEntry = curatable[curatable.length - 1]!;
		const grossRemoved = suffixToksFrom(foldStartIdx) - suffixToksFrom(cutIdx + 1);
		const estSummary = Math.min(2_200, Math.max(400, Math.round(grossRemoved * 0.06)));
		const netSaved = Math.max(1, grossRemoved - estSummary);
		const rebuildSuffix = headSnapshotCache
			? Math.max(0, totalToks - netSaved)
			: suffixToksFrom(cutIdx + 1) + estSummary;
		estBreakEvenTurns = computeBreakEvenTurns(netSaved, rebuildSuffix, penaltyFactor);
		suggestedCallArg = `{replaces:[${startEntry.id}, ${endEntry.id}], summary:"..."}`;
	} else if (outputs.length > 0 && !headSnapshotCache) {
		regime = "tail-surgical";
		suggestedCallArg = `{replaces:[${outputs[0]!.id}, ${outputs[0]!.id}], summary:"..."}`;
	} else {
		suggestedCallArg = '{replaces:[start, end], summary:"..."}';
	}

	const parts: string[] = [`mode: ${regime}${estBreakEvenTurns !== null ? ` (break-even ~${estBreakEvenTurns}t)` : ""}`];
	if (outputs.length > 0) {
		parts.push(`outputs: ${outputs.map((o) => `#${o.id}(~${formatCompactTokens(o.estTokens)})`).join(", ")}`);
	}
	if (subtasks.length > 0) {
		parts.push(
			`subtasks: ${subtasks
				.slice(0, 3)
				.map((s) => `[#${s.startId}..#${s.endId} ~${formatCompactTokens(s.estTokens)} "${s.label}"]`)
				.join(", ")}`,
		);
	}
	if (protectedFromId !== null) {
		parts.push(`hot tail >=#${protectedFromId}`);
	}

	return {
		regime,
		estBreakEvenTurns,
		outputs,
		subtasks,
		protectedFromId,
		landmarks: parts.join(" | "),
		suggestedCallArg,
	};
}

export function buildCompactionLandmarks(entries: ActiveEntry[], excessTokens?: number): string {
	return planSurgicalCuration(entries, excessTokens).landmarks;
}

export interface StagedFoldFacts {
	earliestId: number;
	netSavedTokens: number;
	suffixRebuildTokens: number;
	breakEvenTurns: number;
}

/**
 * Break-even facts (Yang et al. Eq. 2) for a staged fold batch against the active entries:
 * the cache-bust cost is the suffix from the earliest edited entry onward, minus what the fold frees.
 */
export function computeStagedFoldFacts(
	entries: ActiveEntry[],
	earliestId: number,
	netSavedTokens: number,
	penaltyFactor = DEFAULT_CACHE_PENALTY_FACTOR,
	opts?: { headSnapshotCache?: boolean },
): StagedFoldFacts {
	const relevantTokens = (opts?.headSnapshotCache ? entries : entries.filter((e) => e.id >= earliestId))
		.reduce((s, e) => s + estimateTokensFromChars(entryTextPreview(e).chars), 0);
	const rebuild = Math.max(0, relevantTokens - netSavedTokens);
	return {
		earliestId,
		netSavedTokens,
		suffixRebuildTokens: rebuild,
		breakEvenTurns: computeBreakEvenTurns(netSavedTokens, rebuild, penaltyFactor),
	};
}

/**
 * Advisory for a below-gate staged fold that fails the tail-surgical break-even law
 * (R* > 15 turns): the fold is accepted, but the model is told a sawtooth fold to the
 * hot tail frees more at the same cache-bust cost. Never fires when the gate is active
 * (over 15%, any shave is acceptable) or when the fold already passes break-even.
 */
export function buildBreakEvenAdvisory(
	facts: StagedFoldFacts,
	alternative: SurgicalCurationPlan | null,
): string | null {
	if (!Number.isFinite(facts.breakEvenTurns)) return null;
	if (facts.breakEvenTurns <= MAX_TAIL_SURGICAL_BREAKEVEN_TURNS) return null;
	const alt =
		alternative && !alternative.suggestedCallArg.includes("start, end")
			? " A single sawtooth fold to the hot tail frees more at the same cache cost: compact_context(" +
				alternative.suggestedCallArg +
				")"
			: "";
	return (
		"[m] advisory: this fold frees ~" + formatCompactTokens(facts.netSavedTokens) +
		" but rebuilds ~" + formatCompactTokens(facts.suffixRebuildTokens) +
		" of cached suffix (break-even ~" + String(facts.breakEvenTurns) +
		"t > " + String(MAX_TAIL_SURGICAL_BREAKEVEN_TURNS) + "t)." + alt
	);
}

/**
 * Escalation when a gate recovery barely shaved and re-crossed the budget quickly:
 * minimal shaves re-cross within a few turns and each re-crossing fold busts suffix
 * cache — one sawtooth fold (the full suggested span) reaches ~11% and stays there.
 */
export function buildGateEscalationNote(
	lastRecovery: { turn: number; ratioAfter: number } | null,
	currentTurn: number,
): string | null {
	if (!lastRecovery) return null;
	const turnsSince = currentTurn - lastRecovery.turn;
	if (turnsSince < 0 || turnsSince > 6) return null;
	if (lastRecovery.ratioAfter < 0.12) return null;
	return (
		"[m] escalation: the last shave left context at " + Math.round(lastRecovery.ratioAfter * 100) +
		"% and re-crossed within " + String(turnsSince) + "t; each re-crossing fold busts suffix cache. " +
		"One sawtooth fold (the full suggested span) reaches ~11% and breaks even immediately."
	);
}

/**
 * Below-gate opportunistic nudge: folding bulky outputs is cheap even under budget
 * (cached tokens still cost 0.1x each), so offer the planner's tail-surgical batch.
 */
export interface OpportunisticNoteOptions {
	/** True when prefix cache just re-primed (<50% hit) or model switched (w_bust is sunk -> free fold). */
	coldCache?: boolean;
	/** Effective c = w_read / w_bust for human-readable display (default 0.10). */
	cacheDiscount?: number;
}

export function buildOpportunisticNote(
	plan: SurgicalCurationPlan,
	bulkyTotalTokens: number,
	noticeCount = 1,
	opts?: OpportunisticNoteOptions,
): string | null {
	if (plan.suggestedCallArg.includes("start, end")) return null;
	const coldCache = Boolean(opts?.coldCache);
	if (!coldCache && plan.estBreakEvenTurns !== null && plan.estBreakEvenTurns > MAX_TAIL_SURGICAL_BREAKEVEN_TURNS) {
		return null;
	}
	const minBulky = plan.regime === "tail-surgical" ? 6_000 : 12_000;
	if (!coldCache && bulkyTotalTokens < minBulky) return null;
	const discountLabel = (Math.round((opts?.cacheDiscount ?? CACHE_DISCOUNT_RATIO) * 100) / 100).toString() + "x";
	const nag = noticeCount >= 3
		? " (notice #" + String(noticeCount) + ": the CURATE GATE will force a fold at 15% regardless — folding the suggested batch now is cheaper than waiting)"
		: "";
	if (coldCache) {
		return (
			"[m] opportunistic (below gate, cold-cache free-fold window): prefix cache just re-primed/switched, so folding now adds ~0 extra cache-bust cost (" +
			plan.landmarks +
			"); optional compact_context(" + plan.suggestedCallArg + ")" + nag
		);
	}
	return (
		"[m] opportunistic (below gate): ~" + formatCompactTokens(bulkyTotalTokens) +
		" of bulky outputs can fold cheaply (" + plan.landmarks +
		") — cached tokens still cost " + discountLabel + "; optional compact_context(" + plan.suggestedCallArg + ")" + nag
	);
}

/**
 * Check whether a tool invocation performs mutating context curation (not a read-only recall).
 */
export function isCompactingToolCall(toolName: string, input: unknown): boolean {
	if (toolName === "ask_user_question") return true;
	if (!input || typeof input !== "object") return false;
	const rec = input as Record<string, unknown>;
	if (toolName === "compact_context") {
		const hasReplaces = Array.isArray(rec.replaces) && rec.replaces.length === 2;
		const hasEdits = Array.isArray(rec.edits) && rec.edits.length > 0;
		return hasReplaces || hasEdits;
	}
	if (toolName === "codemode" && typeof rec.code === "string") {
		if (rec.code.includes("transcript.jsonl")) return true;
		if (!/\bcompact_context\b/.test(rec.code)) return false;
		// Require mutating replaces/edits (a read-only recall-only script must not bypass an active gate)
		const hasMutatingField = /\b(replaces|edits)\s*:/.test(rec.code);
		const isRecallOnly = /\brecall\s*:/.test(rec.code) && !hasMutatingField;
		return !isRecallOnly;
	}
	if ((toolName === "bash" || toolName === "powershell") && typeof rec.command === "string") {
		return rec.command.includes("transcript.jsonl");
	}
	if ((toolName === "write" || toolName === "edit") && typeof rec.path === "string") {
		return rec.path.endsWith("transcript.jsonl");
	}
	return false;
}

/**
 * Deterministic, byte-identical prompt section (~105 tokens; TokenPilot cache-prefix stability).
 * Teaches prefix-cache geometry (tail-surgical vs sawtooth fold), the 4 summary anchors that
 * prevent 1.5-3x re-fetch loops, lossless recall:[start,end], and 0-turn codemode prepending.
 */
export function buildTranscriptSection(transcriptPath: string): string {
	return [
		"Working-memory budget: target <=15% of window (shown in [m] as ctx X/Y-bud). Transcript edits invalidate cached prefix state:",
		"- Sawtooth batch discipline: do NOT run warm below-budget [id,id] nibbles unless [m] explicitly recommends one; wait until >=15% (!) (or a cold-cache free-fold notice) and fold completed prefix work up to the hot tail in ONE batch following [m]'s suggested call.",
		"- Summaries must keep 4 anchors: file paths/symbols, decisions/findings, verified test/exit status, and next step (including any standing session rules). Raw entries stay archived on disk; recall losslessly anytime via compact_context({recall:[start,end], grep?}).",
		"- At ! (>=15%), prepend await tools.compact_context(...) in your next codemode call (0 extra turns); after 3 uncurated turns >=15% (or >=20% !!), non-curating calls pause.",
		`Backing log (JSONL, integer "id" per line): ${transcriptPath}`,
	].join("\n");
}

export interface FormatMeterOptions {
	idSpan?: [number, number] | null;
	landmarks?: string;
	suggestedCallArg?: string;
	suggestedSpan?: [number, number] | null;
	turnsOverSoftBudget?: number;
	nudge?: boolean;
	escalationNote?: string;
}

/**
 * Meter line denominated against the 15% soft working budget, showing exact excess,
 * cache-optimal curation candidate, and the 3-turn countdown ("!" grace, "!!" active gate).
 */
export function formatMeterWithFill(meta: SawtoothMeta, opts?: FormatMeterOptions | string): string {
	const resolved: FormatMeterOptions =
		typeof opts === "string" ? { nudge: true } : (opts ?? {});
	let line = formatStatusLine(meta);
	if (resolved.idSpan) {
		line = line.replace(/^(\[m\] t\d+)/, `$1 #${resolved.idSpan[0]}..${resolved.idSpan[1]}`);
	}
	const ratio = getContextFillRatio(meta);
	const pct = formatFillPercent(ratio);
	if (!pct || !meta.contextWindow || meta.contextWindow <= 0) return line;

	const ctxTok = meta.contextEstimate ?? meta.lastContextTokens;
	const budTok = Math.round(meta.contextWindow * SOFT_BUDGET_RATIO);
	const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
	const overHardCeiling = ratio !== null && ratio >= HARD_GATE_RATIO;
	const turnsOver = resolved.turnsOverSoftBudget ?? (overSoft ? 1 : 0);
	const gateActive = overHardCeiling || (overSoft && turnsOver >= OVER_BUDGET_GRACE_TURNS);
	const remainingGrace = Math.max(0, OVER_BUDGET_GRACE_TURNS - turnsOver);

	const budStr = formatCompactTokens(budTok);
	const winStr = formatCompactTokens(meta.contextWindow);
	const excessTok = Math.max(0, ctxTok - Math.round(meta.contextWindow * TARGET_POST_PRUNE_RATIO));
	const gateNote = gateActive
		? "; CURATE GATE"
		: overSoft
			? `; curate in ${remainingGrace}t`
			: "";
	const bang = gateActive ? "!!" : overSoft ? "!" : "";

	line = line.replace(
		/ctx ([~\d.kM]+)\/[\d.kM]+/,
		`ctx $1/${budStr}-bud (${pct} of ${winStr}${gateNote})${bang}`,
	);

	if (!overSoft || !resolved.nudge) return line;
	const callArg =
		resolved.suggestedCallArg ??
		(resolved.suggestedSpan
			? `{replaces:[${resolved.suggestedSpan[0]}, ${resolved.suggestedSpan[1]}], summary:"..."}`
			: '{replaces:[start, end], summary:"..."}');
	const suffix = resolved.landmarks ? ` (${resolved.landmarks})` : "";
	const shaveStr = formatCompactTokens(excessTok);
	const esc = resolved.escalationNote ? "\n" + resolved.escalationNote : "";
	if (gateActive) {
		return `${line}\n[m] CURATE GATE (target <15%, shave ~${shaveStr})${suffix}: NON-CURATING CALLS PAUSED — prepend await tools.compact_context(${callArg}) first${esc}`;
	}
	return `${line}\n[m] OVER 15% (shave ~${shaveStr}; gate in ${remainingGrace}t)${suffix}: prepend await tools.compact_context(${callArg}) in next call (0 extra turns)${esc}`;
}

const SingleEditSchema = Type.Object({
	replaces: Type.Array(Type.Integer({ minimum: 0 }), {
		minItems: 2,
		maxItems: 2,
		description: "Inclusive [startId, endId] span. Pass [id, id] to trim one bulky toolResult in-place.",
	}),
	summary: Type.Optional(
		Type.String({
			description: "Concise replacement summary retaining paths/symbols, decisions, verified status, next step. Omit on single [id,id] bulky toolResult for 0-token structural stub; omit on [start,end] span to drop.",
		}),
	),
});

const CompactContextParams = Type.Object({
	replaces: Type.Optional(
		Type.Array(Type.Integer({ minimum: 0 }), {
			minItems: 2,
			maxItems: 2,
			description:
				"Inclusive [startId, endId] span to condense or drop (pass [id, id] for one bulky toolResult, or [start, hotTailCutoff] for a sawtooth fold). Omit when using edits or recall.",
		}),
	),
	summary: Type.Optional(
		Type.String({
			description:
				"Actionable handoff summary (paths/symbols, findings/decisions, verified test/exit status, next step). Omit to drop.",
		}),
	),
	edits: Type.Optional(
		Type.Array(SingleEditSchema, {
			minItems: 1,
			maxItems: 12,
			description:
				"Batch multiple non-overlapping trims in one call (commits at one shared cache frontier).",
		}),
	),
	recall: Type.Optional(
		Type.Array(Type.Integer({ minimum: 0 }), {
			minItems: 2,
			maxItems: 2,
			description:
				"Read-only lossless recall: retrieve original raw archived entries [startId, endId] from transcript.jsonl without mutating context.",
		}),
	),
	grep: Type.Optional(
		Type.String({
			description: "Optional regex/substring filter when using recall:[startId, endId] (returns matching lines ±1 context line).",
		}),
	),
	maxChars: Type.Optional(
		Type.Integer({
			minimum: 500,
			maximum: 32_000,
			description: "Max characters returned by recall (default 8000, max 32000).",
		}),
	),
});

type SawtoothBackend = NativeSessionBridge | TranscriptManager;

function isNativeBridge(b: SawtoothBackend): b is NativeSessionBridge {
	return "isNativeV2" in b && b.isNativeV2 === true;
}

function supportsNativeSessionBridge(ctx: ExtensionContext, sessionDir: string): boolean {
	const sm = ctx.sessionManager as Partial<ReadonlySessionManager> | undefined;
	if (!sm || typeof sm.getEntry !== "function" || typeof sm.getLeafId !== "function" || typeof sm.buildSessionProjection !== "function") {
		return false;
	}
	const proj = sm.buildSessionProjection();
	if (!proj || !Array.isArray(proj.entries)) {
		return false;
	}
	if (hasLegacyShadowEdits(sessionDir) && !hasNativeBranchEdits(sm.getBranch?.() ?? [])) {
		return false;
	}
	return true;
}

export default function sawtoothExtension(pi: ExtensionAPI): void {
	let manager: SawtoothBackend | null = null;
	let stagedThisTurn = false;
	let turnsOverSoftBudget = 0;
	let graceUntilTurn: number | null = null;
	let consecutiveBlockedTurns = 0;
	let lastBlockedTurn: number | null = null;
	let lastGateRecovery: { turn: number; ratioAfter: number } | null = null;
	let lastCuratedTurn: number | null = null;
	let opportunisticNotices = 0;
	let pendingModelSwitchFreeFold = false;
	let observedHeadSnapshotCache = false;
	let stagedPreservedPrefixToks = 0;
	let checkPostEditCacheToks = 0;

	function useHeadSnapshotCache(model?: ModelCostLike | null): boolean {
		return observedHeadSnapshotCache || isHeadSnapshotCacheModel(model);
	}

	function resetGateState(): void {
		stagedThisTurn = false;
		turnsOverSoftBudget = 0;
		graceUntilTurn = null;
		consecutiveBlockedTurns = 0;
		lastBlockedTurn = null;
		lastGateRecovery = null;
		lastCuratedTurn = null;
		pendingModelSwitchFreeFold = false;
		observedHeadSnapshotCache = false;
		stagedPreservedPrefixToks = 0;
		checkPostEditCacheToks = 0;
	}

	function recordSuccessfulCuration(currentTurn: number): void {
		turnsOverSoftBudget = 0;
		consecutiveBlockedTurns = 0;
		lastBlockedTurn = null;
		lastCuratedTurn = currentTurn;
		graceUntilTurn = currentTurn + POST_EDIT_GRACE_TURNS;
	}

	function ensureManager(ctx: ExtensionContext, loadFromDisk = false): SawtoothBackend {
		const sessionDir = getSessionDir(ctx.sessionManager.getSessionId() || "ephemeral");
		const wantNative = supportsNativeSessionBridge(ctx, sessionDir);
		if (!manager || manager.sessionDir !== sessionDir || isNativeBridge(manager) !== wantNative) {
			if (wantNative) {
				manager = new NativeSessionBridge({
					sessionManager: ctx.sessionManager,
					sessionDir,
					cwd: ctx.cwd,
					contextWindow: ctx.model?.contextWindow ?? null,
				});
			} else {
				const tm = new TranscriptManager({
					sessionDir,
					cwd: ctx.cwd,
					contextWindow: ctx.model?.contextWindow ?? null,
				});
				if (!loadFromDisk || !tm.loadExistingState(ctx.model)) {
					tm.resetFromMessages(getBranchMessages(ctx));
				}
				manager = tm;
			}
		} else if (isNativeBridge(manager)) {
			manager.configure({
				sessionManager: ctx.sessionManager,
				cwd: ctx.cwd,
				contextWindow: ctx.model?.contextWindow ?? null,
			});
			manager.syncFromSession(ctx.sessionManager, ctx.model);
		} else {
			manager.configure({ cwd: ctx.cwd, contextWindow: ctx.model?.contextWindow ?? null });
		}
		return manager;
	}

	// ---- Native Curation + Lossless Recall Tool (works directly & inside codemode) ------ //

	pi.registerTool({
		name: "compact_context",
		label: "Compact or Recall Context",
		description:
			"Cache-aware working-memory curation and lossless recall: trim tail bulky outputs ([id,id]), fold completed prefix spans ([start,end]) or batch edits:[...], or pass recall:[start,end] (+ optional grep) to inspect archived raw entries from disk.",
		parameters: CompactContextParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const m = ensureManager(ctx);
			const inputs: CompactionPatchInput[] = [];
			if (Array.isArray(params.edits) && params.edits.length > 0) {
				for (const item of params.edits) {
					inputs.push({ start: item.replaces[0]!, end: item.replaces[1]!, summary: item.summary });
				}
			}
			if (Array.isArray(params.replaces) && params.replaces.length === 2) {
				inputs.push({ start: params.replaces[0]!, end: params.replaces[1]!, summary: params.summary });
			}

			// Pure read-only lossless recall mode
			if (inputs.length === 0 && Array.isArray(params.recall) && params.recall.length === 2) {
				const recalled = m.recallEntries(params.recall[0]!, params.recall[1]!, {
					grep: params.grep,
					maxChars: params.maxChars,
				});
				return {
					content: [{ type: "text", text: recalled.text }],
					details: recalled,
				};
			}

			if (inputs.length === 0) {
				const msg =
					"Pass replaces:[start,end], edits:[{replaces:[start,end], summary}], or recall:[start,end]";
				return {
					content: [{ type: "text", text: `compact_context rejected: ${msg}` }],
					details: { error: msg },
					isError: true,
				};
			}

			try {
				const entriesBeforeStage = m.getActiveEntries(ctx.model);
				const staged = m.stageCompactionPatches(inputs, ctx.model);
				const earliestStagedId = Math.min(...staged.edits.map((e) => e.appliedRange[0]!));
				stagedPreservedPrefixToks = entriesBeforeStage
					.filter((e) => e.id < earliestStagedId)
					.reduce((s, e) => s + estimateTokensFromChars(entryTextPreview(e).chars), 0);
				stagedThisTurn = true;
				recordSuccessfulCuration(m.meta.turn);
				const rangeDesc = staged.edits
					.map((e) => {
						const snapped =
							e.appliedRange[0] !== e.requestedRange[0] || e.appliedRange[1] !== e.requestedRange[1]
								? ` (auto-snapped from [${e.requestedRange[0]}..${e.requestedRange[1]}])`
								: "";
						return `[${e.appliedRange[0]}..${e.appliedRange[1]}]${snapped}`;
					})
					.join(", ");
				const deltaPct =
					staged.charsBefore > 0
						? ` (${Math.round(((staged.charsAfter - staged.charsBefore) / staged.charsBefore) * 100)}% chars, ~${formatCompactTokens(estimateTokensFromChars(Math.max(0, staged.charsBefore - staged.charsAfter)))} tok saved)`
						: "";
				let responseText = `Staged compaction ${rangeDesc}: ${staged.entriesBefore}->${staged.entriesAfter} entries${deltaPct}; applies next turn.`;
				// Access-frequency pinning (cf. TokenPilot): entries recalled >=2x must
				// survive the fold — tell the curator to preserve them verbatim.
				const pinned = m.pinnedEntryIds();
				if (pinned.length > 0) {
					const inFold = pinned.filter((id) =>
						staged.edits.some((e) => id >= e.appliedRange[0]! && id <= e.appliedRange[1]!),
					);
					if (inFold.length > 0) {
						responseText += `\n\u26a0 pinned (recalled >=2x): ${inFold.map((id) => `#${id}`).join(", ")} — preserve their content verbatim in the summary.`;
					}
				}
				// Below-gate break-even advisory: accept the fold, but flag nibbles that
				// fail Yang Eq. 2 (R* > 15t) and point at the sawtooth alternative.
				const ratioNow = getContextFillRatio(m.meta);
				if (ratioNow !== null && ratioNow < SOFT_BUDGET_RATIO) {
					const earliestId = Math.min(...staged.edits.map((e) => e.appliedRange[0]!));
					const netSavedTok = estimateTokensFromChars(Math.max(0, staged.charsBefore - staged.charsAfter));
					const penaltyFactor = computeCachePenaltyFactor(ctx.model);
					const headSnapshotCache = useHeadSnapshotCache(ctx.model);
					const facts = computeStagedFoldFacts(entriesBeforeStage, earliestId, netSavedTok, penaltyFactor, {
						headSnapshotCache,
					});
					const advisory = buildBreakEvenAdvisory(
						facts,
						planSurgicalCuration(
							entriesBeforeStage,
							Math.max(
								4_000,
								(m.meta.contextEstimate ?? m.meta.lastContextTokens) -
									Math.round((m.meta.contextWindow ?? 0) * TARGET_POST_PRUNE_RATIO),
							),
							{ penaltyFactor, headSnapshotCache },
						),
					);
					if (advisory) responseText += "\n" + advisory;
				}
				if (Array.isArray(params.recall) && params.recall.length === 2) {
					const recalled = m.recallEntries(params.recall[0]!, params.recall[1]!, {
						grep: params.grep,
						maxChars: params.maxChars,
					});
					responseText += `\n\n${recalled.text}`;
				}
				return {
					content: [{ type: "text", text: responseText }],
					details: staged,
				};
			} catch (err) {
				const msg = err instanceof Error ? err.message : String(err);
				return {
					content: [{ type: "text", text: `compact_context rejected: ${msg}` }],
					details: { error: msg },
					isError: true,
				};
			}
		},
	});

	// ---- Post-15% Curation Gate (3-turn grace past 15%, or >=20% ceiling) --------------- //

	pi.on("tool_call", (event, ctx) => {
		if ((event as { parentToolCallId?: string }).parentToolCallId) return;

		const m = ensureManager(ctx);
		const ratio = getContextFillRatio(m.meta);
		const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
		const overCeiling = ratio !== null && ratio >= HARD_GATE_RATIO;
		const stallTriggered = overSoft && turnsOverSoftBudget >= OVER_BUDGET_GRACE_TURNS;

		if (!overCeiling && !stallTriggered) {
			consecutiveBlockedTurns = 0;
			lastBlockedTurn = null;
			return;
		}

		if (stagedThisTurn || (graceUntilTurn !== null && m.meta.turn < graceUntilTurn)) {
			return;
		}

		if (isCompactingToolCall(event.toolName, event.input)) {
			return;
		}

		const branch = getBranchMessages(ctx);
		const lastMsg = branch[branch.length - 1];
		if (lastMsg?.role === "assistant") {
			const hasSiblingCompaction = (lastMsg as AssistantMessage).content.some(
				(b) => b.type === "toolCall" && isCompactingToolCall(b.name, b.arguments),
			);
			if (hasSiblingCompaction) return;
		}

		if (lastBlockedTurn !== m.meta.turn && consecutiveBlockedTurns >= MAX_CONSECUTIVE_BLOCKED_TURNS) {
			consecutiveBlockedTurns = 0;
			lastBlockedTurn = null;
			graceUntilTurn = m.meta.turn + 1;
			return;
		}

		if (lastBlockedTurn !== m.meta.turn) {
			consecutiveBlockedTurns += 1;
			lastBlockedTurn = m.meta.turn;
		}

		const entries = m.getActiveEntries(ctx.model);
		const ctxTok = m.meta.contextEstimate ?? m.meta.lastContextTokens;
		const winTok = m.meta.contextWindow ?? 0;
		const budTok = Math.round(winTok * SOFT_BUDGET_RATIO);
		const targetTok = Math.round(winTok * TARGET_POST_PRUNE_RATIO);
		const excessTok = Math.max(4_000, ctxTok - targetTok);
		const plan = planSurgicalCuration(entries, excessTok, {
			penaltyFactor: computeCachePenaltyFactor(ctx.model),
			headSnapshotCache: useHeadSnapshotCache(ctx.model),
		});
		const escalation = buildGateEscalationNote(lastGateRecovery, m.meta.turn);
		const pct = formatFillPercent(ratio) ?? ">=15%";
		const why = overCeiling
			? `${formatCompactTokens(ctxTok)} (${pct} of ${formatCompactTokens(winTok)}) reached the 20% ceiling (15% budget = ${formatCompactTokens(budTok)})`
			: `${formatCompactTokens(ctxTok)} (${pct} of ${formatCompactTokens(winTok)}) exceeded the 15% working budget (${formatCompactTokens(budTok)}) for ${turnsOverSoftBudget} turns without curation`;
		const action =
			event.toolName === "codemode"
				? `Prepend at the top of your codemode script (0 extra turns): await tools.compact_context(${plan.suggestedCallArg});`
				: `Call compact_context(${plan.suggestedCallArg}) before or alongside your next tool call.`;
		return {
			block: true,
			reason: `[m] Context curation required: ${why}. Cache-optimal plan (${plan.regime}): ${action}${plan.landmarks ? ` Landmarks — ${plan.landmarks}` : ""}${escalation ? " " + escalation : ""}`,
		};
	});

	// ---- Lifecycle ---------------------------------------------------------------------- //

	pi.on("session_start", (event, ctx) => {
		manager = null;
		resetGateState();
		// Always attempt the persisted-state load: a fresh process continuing a session
		// fires reason "startup" (not "resume"/"reload"), and skipping the disk load there
		// silently wiped folded transcripts and re-materialized the full raw history
		// (observed live: a folded ~8k-token state reset to 764k raw on restart, locking
		// the gate at 73% and paying a full uncached re-read). loadExistingState returns
		// false for genuinely new sessions (no state.json), so resetFromMessages remains
		// the correct fallback there.
		ensureManager(ctx, true);
	});

	pi.on("session_shutdown", () => {
		if (manager && !isNativeBridge(manager)) manager.saveState();
		manager = null;
		resetGateState();
	});

	pi.on("session_tree", (_event, ctx) => {
		resetGateState();
		const m = ensureManager(ctx);
		if (isNativeBridge(m)) {
			m.discardStaged();
			m.syncFromSession(ctx.sessionManager, ctx.model);
		} else {
			m.resetFromMessages(getBranchMessages(ctx));
		}
	});

	pi.on("model_select", (event) => {
		pendingModelSwitchFreeFold = true;
		// Grant 1 turn of grace on model downsize (e.g. 1M -> 200k) so the agent receives
		// an updated [m] meter & suggestedCallArg before CURATE GATE blocks tool calls.
		if (manager) {
			graceUntilTurn = Math.max(graceUntilTurn ?? 0, manager.meta.turn + 1);
		}
		manager?.configure({ contextWindow: event.model.contextWindow });
		if (manager && !isNativeBridge(manager)) manager.saveState();
	});

	pi.on("session_compact", (_event, ctx) => {
		if (!manager) return;
		resetGateState();
		if (isNativeBridge(manager)) {
			manager.discardStaged();
			manager.syncFromSession(ctx.sessionManager, ctx.model);
			manager.queueNote("[m] compacted; transcript resynced");
		} else {
			manager.resetFromMessages(getBranchMessages(ctx));
			manager.queueNote("[m] compacted; transcript resynced");
			manager.saveState();
		}
	});

	// ---- Prompt: append one byte-stable section; no prompt replacement ------------------ //

	pi.on("before_agent_start", (event, ctx) => {
		const m = ensureManager(ctx);
		event.systemPromptOptions.sections = {
			...(event.systemPromptOptions.sections ?? {}),
			transcript: buildTranscriptSection(m.transcriptPath),
		};
	});

	// ---- Adoption: apply the model's transcript edits before each LLM call -------------- //

	pi.on("context", (event, ctx) => {
		const m = ensureManager(ctx);
		if (isNativeBridge(m)) {
			// In v2 native mode, SessionManager.buildSessionProjection() already owns
			// all committed context_edit and compaction entries natively.
			m.syncFromSession(ctx.sessionManager, ctx.model);
			return;
		}
		const editCheck = m.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			recordSuccessfulCuration(m.meta.turn);
			const ratioAfter = getContextFillRatio(m.meta);
			lastGateRecovery = ratioAfter !== null ? { turn: m.meta.turn, ratioAfter } : null;
			opportunisticNotices = 0;
		}
		m.syncWithSourceMessages(event.messages);
		m.flushNotes();
		m.saveState();
		return { messages: m.getActiveMessages(ctx.model) };
	});

	pi.on("turn_end", (event, ctx) => {
		const hadStagedEdit = stagedThisTurn;
		stagedThisTurn = false;
		const currentManager = manager ?? ensureManager(ctx);
		if (event.message.role !== "assistant") return;
		const assistant = event.message as AssistantMessage;

		if (isNativeBridge(currentManager)) {
			const canEmitBoundary = Array.isArray((event as Partial<TurnEndEvent>).entries);
			if (assistant.stopReason === "error") {
				currentManager.discardStaged();
				if (canEmitBoundary) {
					const dropDrafts: Array<{ type: "context_edit"; targetId: string; replacement: null }> = [];
					if (event.messageEntryId) {
						dropDrafts.push({ type: "context_edit", targetId: event.messageEntryId, replacement: null });
					}
					for (const trId of event.toolResultEntryIds ?? []) {
						dropDrafts.push({ type: "context_edit", targetId: trId, replacement: null });
					}
					if (dropDrafts.length > 0) {
						return { entries: [...event.entries, ...dropDrafts] };
					}
				}
				return;
			}
			if (assistant.stopReason === "aborted") {
				currentManager.discardStaged();
				if (canEmitBoundary) {
					return {
						entries: [
							...event.entries,
							{
								type: "custom_message",
								customType: NATIVE_METER_CUSTOM_TYPE,
								content: "[m] turn interrupted by user",
								display: false,
							},
						],
					};
				}
				return;
			}

			recordTurnUsage(currentManager.meta, assistant.usage, ctx.model?.contextWindow ?? null);
			if (checkPostEditCacheToks >= 15_000) {
				if ((assistant.usage?.cacheRead ?? 0) < checkPostEditCacheToks * 0.25) {
					observedHeadSnapshotCache = true;
				}
				checkPostEditCacheToks = 0;
			}
			const { activeEntries, appliedEdit } = currentManager.prepareTurnEnd(ctx.model);
			if (appliedEdit) {
				checkPostEditCacheToks = stagedPreservedPrefixToks;
				stagedPreservedPrefixToks = 0;
				recordSuccessfulCuration(currentManager.meta.turn);
				const ratioAfter = getContextFillRatio(currentManager.meta);
				lastGateRecovery = ratioAfter !== null ? { turn: currentManager.meta.turn, ratioAfter } : null;
				opportunisticNotices = 0;
			}

			const ratio = getContextFillRatio(currentManager.meta);
			const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
			if (!overSoft) {
				turnsOverSoftBudget = 0;
			} else if (!appliedEdit && !hadStagedEdit) {
				turnsOverSoftBudget += 1;
			}

			const firstId = activeEntries[0]?.id ?? 0;
			const lastId = activeEntries[activeEntries.length - 1]?.id ?? firstId;
			const ctxTok = currentManager.meta.contextEstimate ?? currentManager.meta.lastContextTokens;
			const targetTok = Math.round((currentManager.meta.contextWindow ?? 0) * TARGET_POST_PRUNE_RATIO);
			const excessTok = Math.max(4_000, ctxTok - targetTok);
			const penaltyFactor = computeCachePenaltyFactor(ctx.model);
			const headSnapshotCache = useHeadSnapshotCache(ctx.model);
			const postEditCooldown = lastCuratedTurn !== null && currentManager.meta.turn - lastCuratedTurn <= 3;
			const promptToks = (assistant.usage?.input ?? 0) + (assistant.usage?.cacheRead ?? 0);
			const naturalColdCacheMiss =
				!appliedEdit &&
				!hadStagedEdit &&
				!postEditCooldown &&
				promptToks >= 40_000 &&
				(assistant.usage?.cacheRead ?? 0) < promptToks * 0.25;
			const coldCache = pendingModelSwitchFreeFold || naturalColdCacheMiss;
			pendingModelSwitchFreeFold = false;
			const inPostEditCooldown = !coldCache && postEditCooldown;
			const plan = overSoft
				? planSurgicalCuration(activeEntries, excessTok, { penaltyFactor, headSnapshotCache })
				: null;
			let statusLine = formatMeterWithFill(currentManager.meta, {
				idSpan: [firstId, lastId],
				nudge: overSoft,
				turnsOverSoftBudget,
				landmarks: plan?.landmarks,
				suggestedCallArg: plan?.suggestedCallArg,
				escalationNote: overSoft
					? (buildGateEscalationNote(lastGateRecovery, currentManager.meta.turn) ?? undefined)
					: undefined,
			});
			if (
				!overSoft &&
				!inPostEditCooldown &&
				(!headSnapshotCache || coldCache) &&
				ratio !== null &&
				ratio >= SOFT_BUDGET_RATIO * 0.5
			) {
				// Probe near-tail Tier 0 / tail-surgical outlier eviction first (sized to 6k single-outlier floor);
				// fall back to full excessTok sawtooth plan when no cheap tail outlier exists.
				const surgicalOppPlan = planSurgicalCuration(activeEntries, 6_000, {
					penaltyFactor,
					headSnapshotCache,
				});
				const oppPlan =
					!coldCache && surgicalOppPlan.regime === "tail-surgical"
						? surgicalOppPlan
						: planSurgicalCuration(activeEntries, excessTok, {
								penaltyFactor: coldCache ? 0 : penaltyFactor,
								headSnapshotCache,
							});
				const bulkyTotal = oppPlan.outputs.reduce((s, o) => s + o.estTokens, 0);
				const note = buildOpportunisticNote(oppPlan, bulkyTotal, opportunisticNotices + 1, {
					coldCache,
					cacheDiscount: computeEffectiveCacheDiscount(ctx.model),
				});
				if (note) {
					opportunisticNotices += 1;
					statusLine += "\n" + note;
				}
			} else if (overSoft || ratio === null || ratio < SOFT_BUDGET_RATIO * 0.5) {
				opportunisticNotices = 0;
			}

			const drafts = currentManager.finalizeTurnEnd(event, statusLine, appliedEdit);
			if (canEmitBoundary && drafts.length > 0) {
				return { entries: [...event.entries, ...drafts] };
			}
			return;
		}

		const legacy = currentManager;

		if (assistant.stopReason === "error") {
			legacy.markSourceMessageSkipped(assistant);
			for (const tr of event.toolResults) legacy.markSourceMessageSkipped(tr);
			if (legacy.meta.editedPending) {
				const reason = assistant.errorMessage ?? "provider rejected edited transcript";
				const reverted = legacy.revertToLastGood(reason, ctx.model);
				if (reverted) {
					pi.appendEntry<TranscriptRevertEvent>(REVERT_ENTRY_TYPE, reverted);
					if (ctx.hasUI) ctx.ui.notify(`pi-sawtooth reverted transcript: ${reason.slice(0, 120)}`, "warning");
				}
			}
			legacy.saveState();
			return;
		}

		if (assistant.stopReason === "aborted") {
			const editCheck = legacy.detectAndApplyEdits(ctx.model);
			if (editCheck.applied) {
				pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
				recordSuccessfulCuration(legacy.meta.turn);
			}
			legacy.markSourceMessageSkipped(assistant);
			for (const tr of event.toolResults) legacy.markSourceMessageSkipped(tr);
			legacy.queueNote("[m] turn interrupted by user");
			legacy.flushNotes();
			legacy.saveState();
			return;
		}

		recordTurnUsage(legacy.meta, assistant.usage, ctx.model?.contextWindow ?? null);
		legacy.markAccepted();

		const editCheck = legacy.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			recordSuccessfulCuration(legacy.meta.turn);
		}

		const ratio = getContextFillRatio(legacy.meta);
		const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
		if (!overSoft) {
			turnsOverSoftBudget = 0;
		} else if (!editCheck.applied && !hadStagedEdit) {
			turnsOverSoftBudget += 1;
		}

		const activeBeforeTurn = legacy.getActiveEntries(ctx.model);
		const firstId = activeBeforeTurn[0]?.id ?? legacy.meta.nextEntryId;
		const lastId = legacy.meta.nextEntryId + event.toolResults.length;
		const ctxTok = legacy.meta.contextEstimate ?? legacy.meta.lastContextTokens;
		const targetTok = Math.round((legacy.meta.contextWindow ?? 0) * TARGET_POST_PRUNE_RATIO);
		const excessTok = Math.max(4_000, ctxTok - targetTok);
		const penaltyFactor = computeCachePenaltyFactor(ctx.model);
		const headSnapshotCache = useHeadSnapshotCache(ctx.model);
		const postEditCooldown = lastCuratedTurn !== null && legacy.meta.turn - lastCuratedTurn <= 3;
		const promptToks = (assistant.usage?.input ?? 0) + (assistant.usage?.cacheRead ?? 0);
		const naturalColdCacheMiss =
			!editCheck.applied &&
			!hadStagedEdit &&
			!postEditCooldown &&
			promptToks >= 40_000 &&
			(assistant.usage?.cacheRead ?? 0) < promptToks * 0.25;
		const coldCache = pendingModelSwitchFreeFold || naturalColdCacheMiss;
		pendingModelSwitchFreeFold = false;
		const inPostEditCooldown = !coldCache && postEditCooldown;
		const plan = overSoft
			? planSurgicalCuration(activeBeforeTurn, excessTok, { penaltyFactor, headSnapshotCache })
			: null;
		let statusLine = formatMeterWithFill(legacy.meta, {
			idSpan: [firstId, lastId],
			nudge: overSoft,
			turnsOverSoftBudget,
			landmarks: plan?.landmarks,
			suggestedCallArg: plan?.suggestedCallArg,
			escalationNote: overSoft ? (buildGateEscalationNote(lastGateRecovery, legacy.meta.turn) ?? undefined) : undefined,
		});
		if (
			!overSoft &&
			!inPostEditCooldown &&
			(!headSnapshotCache || coldCache) &&
			ratio !== null &&
			ratio >= SOFT_BUDGET_RATIO * 0.5
		) {
			const surgicalOppPlan = planSurgicalCuration(activeBeforeTurn, 6_000, {
				penaltyFactor,
				headSnapshotCache,
			});
			const oppPlan =
				!coldCache && surgicalOppPlan.regime === "tail-surgical"
					? surgicalOppPlan
					: planSurgicalCuration(activeBeforeTurn, excessTok, {
							penaltyFactor: coldCache ? 0 : penaltyFactor,
							headSnapshotCache,
						});
			const bulkyTotal = oppPlan.outputs.reduce((s, o) => s + o.estTokens, 0);
			const note = buildOpportunisticNote(oppPlan, bulkyTotal, opportunisticNotices + 1, {
				coldCache,
				cacheDiscount: computeEffectiveCacheDiscount(ctx.model),
			});
			if (note) {
				opportunisticNotices += 1;
				statusLine += "\n" + note;
			}
		} else if (overSoft || ratio === null || ratio < SOFT_BUDGET_RATIO * 0.5) {
			opportunisticNotices = 0;
		}
		legacy.appendTurn(assistant, event.toolResults, statusLine);

		if (!legacy.meta.editedPending) legacy.markAccepted();
		legacy.saveState();
	});

	// ---- Command ------------------------------------------------------------------------ //

	pi.registerCommand("transcript", {
		description: "Editable context log (status|edit|revert|reset)",
		handler: async (args, ctx) => {
			const [rawSub] = args.trim().split(/\s+/);
			switch ((rawSub ?? "").toLowerCase()) {
				case "":
				case "status": {
					const m = manager ?? ensureManager(ctx);
					const active = m.getActiveEntries(ctx.model);
					const idSpan: [number, number] | null =
						active.length > 0 ? [active[0]!.id, active[active.length - 1]!.id] : null;
					const modeTag = isNativeBridge(m) ? "native-v2 (SessionManager DAG)" : "legacy-v1 (shadow JSONL)";
					ctx.ui.notify(
						[
							`Transcript [${modeTag}]: ${m.transcriptPath}`,
							`Entries: ${active.length} active (${m.getLogRecordCount()} lines) · edits: ${m.meta.transcriptEdits} · reverts: ${m.meta.transcriptReverts} · turns>=15%: ${turnsOverSoftBudget}/${OVER_BUDGET_GRACE_TURNS}`,
							`Telemetry: ${formatFullMeterLine(m.meta)}`,
							`Model meter: ${formatMeterWithFill(m.meta, { idSpan, turnsOverSoftBudget })}`,
						].join("\n"),
						"info",
					);
					return;
				}
				case "edit": {
					if (!ctx.hasUI) {
						ctx.ui.notify("/transcript edit requires an interactive UI.", "warning");
						return;
					}
					const m = manager ?? ensureManager(ctx);
					if (isNativeBridge(m)) {
						ctx.ui.notify("Native v2 stores context_edit nodes directly in the Pi session tree; use compact_context or /tree.", "info");
						return;
					}
					const current = existsSync(m.transcriptPath) ? readFileSync(m.transcriptPath, "utf8") : "";
					const edited = await ctx.ui.editor(`Edit ${m.transcriptPath}`, current);
					if (edited === undefined || edited === current) return;
					writeFileSync(m.transcriptPath, edited, "utf8");
					const res = m.detectAndApplyEdits(ctx.model);
					if (res.applied) {
						pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheckApplied(res.applied));
						recordSuccessfulCuration(m.meta.turn);
						m.saveState();
						ctx.ui.notify(`Applied edit (${res.applied.itemsBefore} → ${res.applied.itemsAfter} items).`, "info");
					} else if (res.errorNote) {
						ctx.ui.notify(res.errorNote, "error");
					}
					return;
				}
				case "revert": {
					const m = manager ?? ensureManager(ctx);
					if (isNativeBridge(m)) {
						ctx.ui.notify("Native v2 edits are tree nodes in SessionManager; use /tree to branch before an edit.", "info");
						return;
					}
					const reverted = m.revertToLastGood("manual /transcript revert", ctx.model);
					if (reverted) {
						pi.appendEntry<TranscriptRevertEvent>(REVERT_ENTRY_TYPE, reverted);
						ctx.ui.notify(`Reverted transcript (${reverted.itemsRestored} items).`, "info");
					} else {
						ctx.ui.notify("No last-good snapshot available.", "warning");
					}
					return;
				}
				case "reset": {
					const m = manager ?? ensureManager(ctx);
					if (isNativeBridge(m)) {
						m.discardStaged();
						m.syncFromSession(ctx.sessionManager, ctx.model);
						resetGateState();
						ctx.ui.notify(`Resynced native v2 projection (${m.getActiveEntries(ctx.model).length} active entries).`, "info");
						return;
					}
					const branch = getBranchMessages(ctx);
					m.resetFromMessages(branch);
					resetGateState();
					ctx.ui.notify(`Reset transcript.jsonl (${branch.length} messages).`, "info");
					return;
				}
				default:
					ctx.ui.notify("Usage: /transcript [status|edit|revert|reset]", "warning");
			}
		},
	});
}

function editCheckApplied(applied: TranscriptEditEvent): TranscriptEditEvent {
	return applied;
}
