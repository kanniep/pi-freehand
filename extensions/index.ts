/**
 * pi-freehand-memory — Incremental FreeHand + CLM + CTXAgent curation for standard Pi.
 *
 * Fork of xiyanzhou/pi-freehand (MIT), combining:
 * - Append-only editable transcript.jsonl + auto-snapped tool-pair boundaries.
 * - Native compact_context tool supporting single or batch surgical edits
 *   (replaces or edits:[...]) with CLM shrink-guard validation.
 * - Incremental working-set curation starting at 15% of window:
 *   * Surfaces surgical bulky-output trims ([id,id]) and single completed-subtask
 *     spans ([start,end]) while protecting the ~25-30k recent active tail and
 *     preserving cached prefixes (never nudging [0..end] full wipes).
 *   * Enforces a surgical prune if >=15% goes uncurated for 3 consecutive turns
 *     (or hits the 20% hard ceiling), with anti-deadlock grace bypasses.
 * - Revert-to-last-good when the provider rejects an edited transcript.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { type ExtensionAPI, type ExtensionContext, getAgentDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
	formatCompactTokens,
	formatFillPercent,
	formatFullMeterLine,
	formatStatusLine,
	type FreehandMeta,
	getContextFillRatio,
	recordTurnUsage,
	type TranscriptEditEvent,
	type TranscriptRevertEvent,
} from "./meter.ts";
import { type ActiveEntry, type CompactionPatchInput, TranscriptManager } from "./transcript.ts";

const EDIT_ENTRY_TYPE = "freehand-memory-edit";
const REVERT_ENTRY_TYPE = "freehand-memory-revert";

export const SOFT_BUDGET_RATIO = 0.15;
export const TARGET_POST_PRUNE_RATIO = 0.12;
export const HARD_GATE_RATIO = 0.20;
export const OVER_BUDGET_GRACE_TURNS = 3;

const PROTECTED_TAIL_CHARS = 100_000; // ~25-30k tokens of recent active work kept untouched
const MIN_PROTECTED_TAIL_ENTRIES = 6;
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
	return join(getAgentDir(), "freehand-memory", "sessions", safe);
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
 * both >=MIN_PROTECTED_TAIL_ENTRIES recent entries and ~25-30k tokens of active
 * tail (capped at 45% of total chars so smaller contexts still expose a prefix).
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
	entryCount: number;
	estTokens: number;
	label: string;
}

export interface SurgicalOutputCandidate {
	id: number;
	estTokens: number;
}

export interface SurgicalCurationPlan {
	outputs: SurgicalOutputCandidate[];
	subtasks: SurgicalSubtaskCandidate[];
	protectedFromId: number | null;
	landmarks: string;
	/** Ready-to-paste argument literal for compact_context(...) targeting surgical trims (never a blind [0..end] wipe). */
	suggestedCallArg: string;
}

function isAlreadyCondensedSingleSummary(chunk: ActiveEntry[]): boolean {
	if (chunk.length !== 1) return false;
	const only = chunk[0]!;
	if (only.record.role !== "user") return false;
	const { text, chars } = entryTextPreview(only);
	const trimmed = text.trimStart();
	if (chars < 6_000 && (trimmed.startsWith("[Condensed") || trimmed.startsWith("(Session") || trimmed.startsWith("## Session"))) {
		return true;
	}
	return chars < 1_600;
}

/**
 * Analyze curatable prefix (excluding the protected ~25-30k active tail) and identify
 * surgical targets: bulky stale toolResults ([id,id]) and individual completed subtask
 * spans ([start,end]), skipping already-compact single-entry summaries so cached
 * prefixes stay untouched.
 */
export function planSurgicalCuration(entries: ActiveEntry[], excessTokens = 25_000): SurgicalCurationPlan {
	if (entries.length === 0) {
		return {
			outputs: [],
			subtasks: [],
			protectedFromId: null,
			landmarks: "",
			suggestedCallArg: '{replaces:[start, end], summary:"..."}',
		};
	}

	const cutIdx = computeSafeCutoffIndex(entries);
	const curatable = cutIdx >= 0 ? entries.slice(0, cutIdx + 1) : [];
	const protectedFromId = cutIdx >= 0 && cutIdx + 1 < entries.length ? entries[cutIdx + 1]!.id : null;

	// 1. Bulky stale toolResults in curatable prefix
	const outputs: SurgicalOutputCandidate[] = curatable
		.filter((e) => e.record.role === "toolResult")
		.map((e) => ({ id: e.id, chars: entryTextPreview(e).chars }))
		.filter((x) => x.chars >= 2_000)
		.sort((a, b) => b.chars - a.chars)
		.slice(0, 3)
		.map((x) => ({ id: x.id, estTokens: estimateTokensFromChars(x.chars) }));

	// 2. Partition curatable prefix into discrete user-turn / subtask chunks
	const rawChunks: ActiveEntry[][] = [];
	let current: ActiveEntry[] = [];
	for (const e of curatable) {
		const preview = entryTextPreview(e);
		const isRealUserTurn = e.record.role === "user" && !preview.text.trimStart().startsWith("[m] ");
		if (isRealUserTurn && current.length > 0) {
			rawChunks.push(current);
			current = [e];
		} else {
			current.push(e);
		}
	}
	if (current.length > 0) rawChunks.push(current);

	// Group tiny adjacent conversational turns (<6k chars) into natural milestone subtasks (~6k-35k tokens)
	// while keeping already-condensed summary entries isolated so we skip re-wiping cached prefixes.
	const mergedChunks: ActiveEntry[][] = [];
	const TARGET_SUBTASK_CHARS = 140_000;
	for (const ch of rawChunks) {
		if (isAlreadyCondensedSingleSummary(ch)) {
			mergedChunks.push(ch);
			continue;
		}
		const chChars = ch.reduce((s, e) => s + entryTextPreview(e).chars, 0);
		const prev = mergedChunks[mergedChunks.length - 1];
		if (prev && !isAlreadyCondensedSingleSummary(prev)) {
			const prevChars = prev.reduce((s, e) => s + entryTextPreview(e).chars, 0);
			if (prevChars < 24_000 && prevChars + chChars <= TARGET_SUBTASK_CHARS) {
				prev.push(...ch);
				continue;
			}
		}
		mergedChunks.push([...ch]);
	}

	const subtasks: SurgicalSubtaskCandidate[] = [];
	for (const ch of mergedChunks) {
		if (isAlreadyCondensedSingleSummary(ch)) continue;
		const endSnapIdx = snapCutoffBackward(ch, ch.length - 1);
		if (endSnapIdx < 0) continue;
		const validSlice = ch.slice(0, endSnapIdx + 1);
		const chars = validSlice.reduce((s, e) => s + entryTextPreview(e).chars, 0);
		if (validSlice.length < 2 && chars < 2_400) continue;
		const firstUser = validSlice.find((e) => e.record.role === "user") ?? validSlice[0]!;
		const label = entryTextPreview(firstUser).text.replace(/\s+/g, " ").trim().slice(0, 22);
		subtasks.push({
			startId: validSlice[0]!.id,
			endId: validSlice[validSlice.length - 1]!.id,
			entryCount: validSlice.length,
			estTokens: estimateTokensFromChars(chars),
			label,
		});
	}

	// 3. Pick a surgical suggestedCallArg sized to ~excessTokens (prefer bulky outputs or ONE subtask)
	const targetShave = Math.max(4_000, excessTokens);
	const topTwoOutputsTok = outputs.slice(0, 2).reduce((s, o) => s + o.estTokens, 0);
	let suggestedCallArg: string;
	if (outputs.length >= 2 && topTwoOutputsTok >= Math.min(targetShave * 0.6, 8_000)) {
		suggestedCallArg = `{edits:[{replaces:[${outputs[0]!.id}, ${outputs[0]!.id}], summary:"..."}, {replaces:[${outputs[1]!.id}, ${outputs[1]!.id}], summary:"..."}]}`;
	} else if (outputs.length === 1 && (subtasks.length === 0 || outputs[0]!.estTokens >= Math.min(targetShave * 0.6, 6_000))) {
		suggestedCallArg = `{replaces:[${outputs[0]!.id}, ${outputs[0]!.id}], summary:"..."}`;
	} else if (subtasks.length > 0) {
		const pick = subtasks.find((s) => s.estTokens >= 3_000) ?? subtasks[0]!;
		const outOutside = outputs.find((o) => o.id < pick.startId || o.id > pick.endId);
		if (outOutside && pick.estTokens < targetShave * 0.8) {
			suggestedCallArg = `{edits:[{replaces:[${pick.startId}, ${pick.endId}], summary:"..."}, {replaces:[${outOutside.id}, ${outOutside.id}], summary:"..."}]}`;
		} else {
			suggestedCallArg = `{replaces:[${pick.startId}, ${pick.endId}], summary:"..."}`;
		}
	} else if (outputs.length > 0) {
		suggestedCallArg = `{replaces:[${outputs[0]!.id}, ${outputs[0]!.id}], summary:"..."}`;
	} else if (curatable.length > 0) {
		const halfIdx = Math.max(0, snapCutoffBackward(curatable, Math.floor((curatable.length - 1) / 2)));
		suggestedCallArg = `{replaces:[${curatable[0]!.id}, ${curatable[halfIdx]!.id}], summary:"..."}`;
	} else {
		suggestedCallArg = '{replaces:[start, end], summary:"..."}';
	}

	const parts: string[] = [];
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
		parts.push(`keep tail >=#${protectedFromId}`);
	}

	return {
		outputs,
		subtasks,
		protectedFromId,
		landmarks: parts.join(" | "),
		suggestedCallArg,
	};
}

export function buildCompactionLandmarks(entries: ActiveEntry[]): string {
	return planSurgicalCuration(entries).landmarks;
}

/**
 * Check whether a tool invocation performs context curation (directly, inside codemode,
 * via raw transcript.jsonl file operations, or user questionnaire).
 */
export function isCompactingToolCall(toolName: string, input: unknown): boolean {
	if (toolName === "compact_context" || toolName === "ask_user_question") return true;
	if (!input || typeof input !== "object") return false;
	const rec = input as Record<string, unknown>;
	if (toolName === "codemode" && typeof rec.code === "string") {
		return /\bcompact_context\b/.test(rec.code) || rec.code.includes("transcript.jsonl");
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
 * Compact model-facing prompt section (~95 tokens). Teaches incremental surgical
 * working-memory maintenance around the 15% soft budget (instead of full-history wipes).
 */
export function buildTranscriptSection(transcriptPath: string): string {
	return [
		"Working-memory budget: keep active context ~11-15% of window (shown in [m] as ctx X/Y-bud). Curate incrementally — do NOT wipe [0..end].",
		"When [m] flags ! (>=15%), shave the excess in your next codemode call (0 extra turns) by prepending await tools.compact_context(...) to trim stale bulky tool outputs ([id,id]) or fold ONE completed subtask ([start,end]) via replaces or edits:[...], keeping earlier cached prefix and the recent active tail intact. If >=15% goes uncurated for 3 turns (or hits 20% !!), non-curating calls pause until you prune.",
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
}

/**
 * Meter line denominated against the 15% soft working budget, showing exact excess
 * and the 3-turn curation countdown ("!" during grace turns, "!!" when gate is active).
 */
export function formatMeterWithFill(meta: FreehandMeta, opts?: FormatMeterOptions | string): string {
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
	if (gateActive) {
		return `${line}\n[m] CURATE GATE (shave ~${shaveStr}; do NOT wipe [0..end])${suffix}: NON-CURATING CALLS PAUSED — prepend await tools.compact_context(${callArg}) first`;
	}
	return `${line}\n[m] OVER 15% (shave ~${shaveStr} -> ~12%; gate in ${remainingGrace}t)${suffix}: prepend await tools.compact_context(${callArg}) in next call (0 extra turns)`;
}

const SingleEditSchema = Type.Object({
	replaces: Type.Array(Type.Integer({ minimum: 0 }), {
		minItems: 2,
		maxItems: 2,
		description: "Inclusive [startId, endId] span. Pass [id, id] to trim one bulky toolResult in-place.",
	}),
	summary: Type.Optional(
		Type.String({
			description: "Concise replacement note/summary. Omit to drop the span.",
		}),
	),
});

const CompactContextParams = Type.Object({
	replaces: Type.Optional(
		Type.Array(Type.Integer({ minimum: 0 }), {
			minItems: 2,
			maxItems: 2,
			description:
				"Single surgical [startId, endId] span (pass [id, id] for one bulky toolResult, or one completed subtask span). Omit when passing edits:[...].",
		}),
	),
	summary: Type.Optional(
		Type.String({
			description:
				"Concise replacement summary for replaces (decisions, files, verified result). Omit to drop.",
		}),
	),
	edits: Type.Optional(
		Type.Array(SingleEditSchema, {
			minItems: 1,
			maxItems: 12,
			description:
				"Batch multiple non-overlapping surgical trims in one call (e.g. trim 2 bulky toolResults [id,id] + fold 1 completed subtask [start,end]).",
		}),
	),
});

export default function freehandMemoryExtension(pi: ExtensionAPI): void {
	let manager: TranscriptManager | null = null;
	let stagedThisTurn = false;
	let turnsOverSoftBudget = 0;
	let graceUntilTurn: number | null = null;
	let consecutiveBlockedTurns = 0;
	let lastBlockedTurn: number | null = null;

	function resetGateState(): void {
		stagedThisTurn = false;
		turnsOverSoftBudget = 0;
		graceUntilTurn = null;
		consecutiveBlockedTurns = 0;
		lastBlockedTurn = null;
	}

	function recordSuccessfulCuration(currentTurn: number): void {
		turnsOverSoftBudget = 0;
		consecutiveBlockedTurns = 0;
		lastBlockedTurn = null;
		graceUntilTurn = currentTurn + POST_EDIT_GRACE_TURNS;
	}

	function ensureManager(ctx: ExtensionContext, loadFromDisk = false): TranscriptManager {
		const sessionDir = getSessionDir(ctx.sessionManager.getSessionId() || "ephemeral");
		if (!manager || manager.sessionDir !== sessionDir) {
			manager = new TranscriptManager({
				sessionDir,
				cwd: ctx.cwd,
				contextWindow: ctx.model?.contextWindow ?? null,
			});
			if (!loadFromDisk || !manager.loadExistingState(ctx.model)) {
				manager.resetFromMessages(getBranchMessages(ctx));
			}
		} else {
			manager.configure({ cwd: ctx.cwd, contextWindow: ctx.model?.contextWindow ?? null });
		}
		return manager;
	}

	// ---- Native Surgical Curation Tool (single or batch; works inside codemode) --------- //

	pi.registerTool({
		name: "compact_context",
		label: "Compact Context",
		description:
			"Surgically trim stale bulky tool outputs ([id,id]) or condense completed subtask spans ([start,end]) — single replaces or batch edits:[...]. Auto-snaps toolCall/toolResult pairs; applies next turn.",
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
			if (inputs.length === 0) {
				const msg = "Pass either replaces: [start, end] or edits: [{ replaces: [start, end], summary }, ...]";
				return {
					content: [{ type: "text", text: `compact_context rejected: ${msg}` }],
					details: { error: msg },
					isError: true,
				};
			}

			try {
				const staged = m.stageCompactionPatches(inputs, ctx.model);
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
				return {
					content: [
						{
							type: "text",
							text: `Staged compaction ${rangeDesc}: ${staged.entriesBefore}->${staged.entriesAfter} entries${deltaPct}; applies next turn.`,
						},
					],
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

	// ---- Post-15% Surgical Curation Gate (3-turn grace past 15%, or >=20% ceiling) ------ //

	pi.on("tool_call", (event, ctx) => {
		// Never block sub-calls dispatched from inside an already-admitted codemode script.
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
		const plan = planSurgicalCuration(entries, excessTok);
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
			reason: `[m] Incremental curation required: ${why}. Shave ~${formatCompactTokens(excessTok)} tokens by trimming stale bulky outputs ([id,id]) or folding ONE completed subtask — keep recent active tail and do NOT wipe [0..end]. ${action}${plan.landmarks ? ` Candidates — ${plan.landmarks}` : ""}`,
		};
	});

	// ---- Lifecycle ---------------------------------------------------------------------- //

	pi.on("session_start", (event, ctx) => {
		manager = null;
		resetGateState();
		ensureManager(ctx, event.reason === "resume" || event.reason === "reload");
	});

	pi.on("session_shutdown", () => {
		manager?.saveState();
		manager = null;
		resetGateState();
	});

	pi.on("session_tree", (_event, ctx) => {
		resetGateState();
		ensureManager(ctx).resetFromMessages(getBranchMessages(ctx));
	});

	pi.on("model_select", (event) => {
		manager?.configure({ contextWindow: event.model.contextWindow });
		manager?.saveState();
	});

	pi.on("session_compact", (_event, ctx) => {
		if (!manager) return;
		resetGateState();
		manager.resetFromMessages(getBranchMessages(ctx));
		manager.queueNote("[m] compacted; transcript resynced");
		manager.saveState();
	});

	// ---- Prompt: append one section; no prompt replacement ------------------------------ //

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
		const editCheck = m.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			recordSuccessfulCuration(m.meta.turn);
		}
		m.syncWithSourceMessages(event.messages);
		m.flushNotes();
		m.saveState();
		return { messages: m.getActiveMessages(ctx.model) };
	});

	pi.on("turn_end", (event, ctx) => {
		const hadStagedEdit = stagedThisTurn;
		stagedThisTurn = false;
		if (!manager || event.message.role !== "assistant") return;
		const assistant = event.message as AssistantMessage;

		if (assistant.stopReason === "error") {
			manager.markSourceMessageSkipped(assistant);
			for (const tr of event.toolResults) manager.markSourceMessageSkipped(tr);
			if (manager.meta.editedPending) {
				const reason = assistant.errorMessage ?? "provider rejected edited transcript";
				const reverted = manager.revertToLastGood(reason, ctx.model);
				if (reverted) {
					pi.appendEntry<TranscriptRevertEvent>(REVERT_ENTRY_TYPE, reverted);
					if (ctx.hasUI) ctx.ui.notify(`freehand-memory reverted transcript: ${reason.slice(0, 120)}`, "warning");
				}
			}
			manager.saveState();
			return;
		}

		if (assistant.stopReason === "aborted") {
			const editCheck = manager.detectAndApplyEdits(ctx.model);
			if (editCheck.applied) {
				pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
				recordSuccessfulCuration(manager.meta.turn);
			}
			manager.markSourceMessageSkipped(assistant);
			for (const tr of event.toolResults) manager.markSourceMessageSkipped(tr);
			manager.queueNote("[m] turn interrupted by user");
			manager.flushNotes();
			manager.saveState();
			return;
		}

		recordTurnUsage(manager.meta, assistant.usage, ctx.model?.contextWindow ?? null);
		manager.markAccepted();

		const editCheck = manager.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			recordSuccessfulCuration(manager.meta.turn);
		}

		const ratio = getContextFillRatio(manager.meta);
		const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
		if (!overSoft) {
			turnsOverSoftBudget = 0;
		} else if (!editCheck.applied && !hadStagedEdit) {
			turnsOverSoftBudget += 1;
		}

		const activeBeforeTurn = manager.getActiveEntries(ctx.model);
		const firstId = activeBeforeTurn[0]?.id ?? manager.meta.nextEntryId;
		const lastId = manager.meta.nextEntryId + event.toolResults.length;
		const ctxTok = manager.meta.contextEstimate ?? manager.meta.lastContextTokens;
		const targetTok = Math.round((manager.meta.contextWindow ?? 0) * TARGET_POST_PRUNE_RATIO);
		const excessTok = Math.max(4_000, ctxTok - targetTok);
		const plan = overSoft ? planSurgicalCuration(activeBeforeTurn, excessTok) : null;
		const statusLine = formatMeterWithFill(manager.meta, {
			idSpan: [firstId, lastId],
			nudge: overSoft,
			turnsOverSoftBudget,
			landmarks: plan?.landmarks,
			suggestedCallArg: plan?.suggestedCallArg,
		});
		manager.appendTurn(assistant, event.toolResults, statusLine);

		if (!manager.meta.editedPending) manager.markAccepted();
		manager.saveState();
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
					ctx.ui.notify(
						[
							`Transcript: ${m.transcriptPath}`,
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
					const current = existsSync(m.transcriptPath) ? readFileSync(m.transcriptPath, "utf8") : "";
					const edited = await ctx.ui.editor(`Edit ${m.transcriptPath}`, current);
					if (edited === undefined || edited === current) return;
					writeFileSync(m.transcriptPath, edited, "utf8");
					const res = m.detectAndApplyEdits(ctx.model);
					if (res.applied) {
						pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, res.applied);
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
