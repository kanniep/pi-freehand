/**
 * pi-freehand-memory — FreeHand + CLM + CTXAgent context curation for standard Pi.
 *
 * Fork of xiyanzhou/pi-freehand (MIT), combining:
 * - Append-only editable transcript.jsonl + auto-snapped tool-pair boundaries.
 * - Native `compact_context` tool (1-step compaction in codemode or direct calls)
 *   with CLM shrink-guard validation, backed by the same transcript.jsonl log.
 * - Budget-denominated [m] meter (18% soft working budget) + every-turn 0-turn
 *   codemode prepend hint above 18% + hard `tool_call` gate at >=25% with
 *   anti-deadlock grace bypasses.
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
import { type ActiveEntry, TranscriptManager } from "./transcript.ts";

const EDIT_ENTRY_TYPE = "freehand-memory-edit";
const REVERT_ENTRY_TYPE = "freehand-memory-revert";

export const SOFT_BUDGET_RATIO = 0.18;
export const HARD_GATE_RATIO = 0.25;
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

/**
 * Compute a turn-safe cutoff entry ID keeping ~last 6 entries untouched as working tail.
 */
export function computeSafeCutoffId(entries: ActiveEntry[]): number | null {
	let cutIdx = entries.length > 8 ? entries.length - 7 : entries.length > 3 ? entries.length - 3 : -1;
	while (cutIdx > 0 && entries[cutIdx]!.message.role === "toolResult") {
		cutIdx -= 1;
	}
	if (cutIdx > 0 && entries[cutIdx]!.message.role === "assistant") {
		const hasCall = (entries[cutIdx]!.message as AssistantMessage).content.some((b) => b.type === "toolCall");
		if (hasCall) cutIdx -= 1;
	}
	return cutIdx >= 0 ? entries[cutIdx]!.id : null;
}

/**
 * Build a compact 1-line landmark map of active entries so the model can pick
 * [start, end] in zero inspection turns when >=18% fill triggers compaction.
 */
export function buildCompactionLandmarks(entries: ActiveEntry[]): string {
	if (entries.length === 0) return "";
	const userAnchors: string[] = [];
	const userEntries = entries.filter((e) => {
		if (e.record.role !== "user") return false;
		const { text } = entryTextPreview(e);
		return !text.trimStart().startsWith("[m] ");
	});
	const pickedUsers =
		userEntries.length <= 4
			? userEntries
			: [
					userEntries[0]!,
					userEntries[Math.floor(userEntries.length / 3)]!,
					userEntries[Math.floor((2 * userEntries.length) / 3)]!,
					userEntries[userEntries.length - 1]!,
				];
	for (const u of pickedUsers) {
		const snippet = entryTextPreview(u).text.replace(/\s+/g, " ").trim().slice(0, 24);
		userAnchors.push(`#${u.id} "${snippet}"`);
	}

	const bigTools = entries
		.filter((e) => e.record.role === "toolResult")
		.map((e) => ({ id: e.id, chars: entryTextPreview(e).chars }))
		.filter((x) => x.chars >= 2_000)
		.sort((a, b) => b.chars - a.chars)
		.slice(0, 2)
		.map((x) => `#${x.id}(${formatCompactTokens(x.chars)}c)`);

	const safeEnd = computeSafeCutoffId(entries);

	const parts: string[] = [];
	if (userAnchors.length > 0) parts.push(`turns: ${userAnchors.join(", ")}`);
	if (bigTools.length > 0) parts.push(`big: ${bigTools.join(", ")}`);
	if (safeEnd !== null) parts.push(`safe end <=#${safeEnd}`);
	return parts.join(" | ");
}

/**
 * Check whether a tool invocation performs context compaction (directly, inside codemode,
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
 * Compact model-facing prompt section (~90 tokens). Denominates context against
 * the 18% soft working budget, teaches the 0-extra-turn codemode prepend pattern,
 * and documents the >=25% hard tool gate.
 */
export function buildTranscriptSection(transcriptPath: string): string {
	return [
		"Context budget: keep active context <=18% of window (shown in [m] as ctx X/Y-bud; hard gate at 25%).",
		"When [m] flags ! (>=18%), compact completed subtask turns or bulky tool outputs ([id,id]) via compact_context({replaces:[start,end], summary}) — prepend await tools.compact_context(...) inside your next codemode script for 0 extra turns. At >=25% (!!), non-compacting tool calls are blocked until compact_context runs. Boundaries auto-snap to valid toolCall/toolResult pairs.",
		`Backing log (JSONL, integer "id" per line, also editable via append): ${transcriptPath}`,
	].join("\n");
}

export interface FormatMeterOptions {
	idSpan?: [number, number] | null;
	landmarks?: string;
	suggestedSpan?: [number, number] | null;
	nudge?: boolean;
}

/**
 * Meter line denominated against the 18% soft working budget (killing the /1M
 * denominator illusion), with "!" at >=18% and "!!" at >=25% hard gate.
 * When `nudge` is true at >=18%, appends a 1-line zero-turn prepend hint (0 tokens <18%).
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

	const overSoft = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
	const overHard = ratio !== null && ratio >= HARD_GATE_RATIO;
	const budStr = formatCompactTokens(Math.round(meta.contextWindow * SOFT_BUDGET_RATIO));
	const winStr = formatCompactTokens(meta.contextWindow);
	const gateNote = overHard ? "; GATE >=25%" : overSoft ? "; gate 25%" : "";
	const bang = overHard ? "!!" : overSoft ? "!" : "";

	line = line.replace(
		/ctx ([~\d.kM]+)\/[\d.kM]+/,
		`ctx $1/${budStr}-bud (${pct} of ${winStr}${gateNote})${bang}`,
	);

	if (!overSoft || !resolved.nudge) return line;
	const spanStr = resolved.suggestedSpan
		? `[${resolved.suggestedSpan[0]}, ${resolved.suggestedSpan[1]}]`
		: "[start, end]";
	const suffix = resolved.landmarks ? ` (${resolved.landmarks})` : "";
	if (overHard) {
		return `${line}\n[m] HARD GATE >=25%${suffix}: NON-COMPACTING CALLS BLOCKED — prepend await tools.compact_context({replaces:${spanStr}, summary:"..."}) first`;
	}
	return `${line}\n[m] OVER 18% budget${suffix}: prepend await tools.compact_context({replaces:${spanStr}, summary:"..."}) in your next call (0 extra turns)`;
}

const CompactContextParams = Type.Object({
	replaces: Type.Array(Type.Integer({ minimum: 0 }), {
		minItems: 2,
		maxItems: 2,
		description:
			"Inclusive [startId, endId] entry ID span from [m] (#first..last or landmarks). Pass [id, id] to trim a single bulky toolResult.",
	}),
	summary: Type.Optional(
		Type.String({
			description:
				"Concise handoff summary (decisions, changed files, verified results, next step) replacing the span. Omit to drop the span.",
		}),
	),
});

export default function freehandMemoryExtension(pi: ExtensionAPI): void {
	let manager: TranscriptManager | null = null;
	let stagedThisTurn = false;
	let graceUntilTurn: number | null = null;
	let consecutiveBlockedTurns = 0;
	let lastBlockedTurn: number | null = null;

	function resetGateState(): void {
		stagedThisTurn = false;
		graceUntilTurn = null;
		consecutiveBlockedTurns = 0;
		lastBlockedTurn = null;
	}

	function grantPostEditGrace(currentTurn: number): void {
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

	// ---- Native Compaction Tool (works directly and inside codemode) -------------------- //

	pi.registerTool({
		name: "compact_context",
		label: "Compact Context",
		description:
			"Condense or drop completed subtask turns or bulky tool outputs in the active session context. Auto-snaps [start, end] to valid toolCall/toolResult boundaries; applies on the next turn.",
		parameters: CompactContextParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const m = ensureManager(ctx);
			const start = params.replaces[0]!;
			const end = params.replaces[1]!;
			try {
				const staged = m.stageCompactionPatch({ start, end, summary: params.summary }, ctx.model);
				stagedThisTurn = true;
				grantPostEditGrace(m.meta.turn);
				const snappedNote =
					staged.appliedRange[0] !== staged.requestedRange[0] || staged.appliedRange[1] !== staged.requestedRange[1]
						? ` (auto-snapped from [${staged.requestedRange[0]}..${staged.requestedRange[1]}])`
						: "";
				const deltaPct =
					staged.charsBefore > 0
						? ` (${Math.round(((staged.charsAfter - staged.charsBefore) / staged.charsBefore) * 100)}% chars)`
						: "";
				return {
					content: [
						{
							type: "text",
							text: `Staged compaction [${staged.appliedRange[0]}..${staged.appliedRange[1]}]${snappedNote}: ${staged.entriesBefore}->${staged.entriesAfter} entries${deltaPct}; applies next turn.`,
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

	// ---- Hard >=25% Context Budget Gate (top-level calls only; anti-deadlock safe) ------ //

	pi.on("tool_call", (event, ctx) => {
		// Never block sub-calls dispatched from inside an already-admitted codemode script.
		if ((event as { parentToolCallId?: string }).parentToolCallId) return;

		const m = ensureManager(ctx);
		const ratio = getContextFillRatio(m.meta);
		if (ratio === null || ratio < HARD_GATE_RATIO) {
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

		// Also permit sibling parallel tool calls when the same assistant turn invokes compact_context.
		const branch = getBranchMessages(ctx);
		const lastMsg = branch[branch.length - 1];
		if (lastMsg?.role === "assistant") {
			const hasSiblingCompaction = (lastMsg as AssistantMessage).content.some(
				(b) => b.type === "toolCall" && isCompactingToolCall(b.name, b.arguments),
			);
			if (hasSiblingCompaction) return;
		}

		// Escape hatch: if MAX_CONSECUTIVE_BLOCKED_TURNS separate turns were blocked without staging an edit,
		// allow 1 turn through so a session can never deadlock.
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
		const landmarks = buildCompactionLandmarks(entries);
		const safeEnd = computeSafeCutoffId(entries);
		const spanStr =
			safeEnd !== null && entries.length > 0
				? `[${entries[0]!.id}, ${safeEnd}]`
				: entries.length > 1
					? `[${entries[0]!.id}, ${entries[entries.length - 2]!.id}]`
					: "[0, 0]";
		const ctxTok = m.meta.contextEstimate ?? m.meta.lastContextTokens;
		const winTok = m.meta.contextWindow ?? 0;
		const budTok = Math.round(winTok * SOFT_BUDGET_RATIO);
		const pct = formatFillPercent(ratio) ?? ">=25%";
		const action =
			event.toolName === "codemode"
				? `Prepend at the top of your codemode script (0 extra turns): await tools.compact_context({ replaces: ${spanStr}, summary: "<completed work, files/decisions, verified state, next step>" });`
				: `Call compact_context({ replaces: ${spanStr}, summary: "<completed work, files/decisions, verified state, next step>" }) before or alongside your next tool call.`;
		return {
			block: true,
			reason: `[m] Context hard gate: ${formatCompactTokens(ctxTok)} (${pct} of ${formatCompactTokens(winTok)}) exceeds the 25% ceiling (18% target budget = ${formatCompactTokens(budTok)}). ${action}${landmarks ? ` Landmarks — ${landmarks}` : ""}`,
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

	// Built-in compaction stays enabled as the overflow safety net; resync after it runs.
	pi.on("session_compact", (_event, ctx) => {
		if (!manager) return;
		resetGateState();
		manager.resetFromMessages(getBranchMessages(ctx));
		manager.queueNote("[m] compacted; transcript resynced");
		manager.saveState();
	});

	// ---- Prompt: append one section; no prompt replacement -------------------------------- //

	pi.on("before_agent_start", (event, ctx) => {
		const m = ensureManager(ctx);
		event.systemPromptOptions.sections = {
			...(event.systemPromptOptions.sections ?? {}),
			transcript: buildTranscriptSection(m.transcriptPath),
		};
	});

	// ---- Adoption: apply the model's transcript edits before each LLM call ---------------- //

	pi.on("context", (event, ctx) => {
		const m = ensureManager(ctx);
		const editCheck = m.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			grantPostEditGrace(m.meta.turn);
		}
		m.syncWithSourceMessages(event.messages);
		m.flushNotes();
		m.saveState();
		return { messages: m.getActiveMessages(ctx.model) };
	});

	pi.on("turn_end", (event, ctx) => {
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
				grantPostEditGrace(manager.meta.turn);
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

		// Detect mid-turn edits (from compact_context or bash) before appending this turn.
		const editCheck = manager.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			grantPostEditGrace(manager.meta.turn);
		}

		const activeBeforeTurn = manager.getActiveEntries(ctx.model);
		const firstId = activeBeforeTurn[0]?.id ?? manager.meta.nextEntryId;
		const lastId = manager.meta.nextEntryId + event.toolResults.length;
		const ratio = getContextFillRatio(manager.meta);
		const nudge = ratio !== null && ratio >= SOFT_BUDGET_RATIO;
		const landmarks = nudge ? buildCompactionLandmarks(activeBeforeTurn) : undefined;
		const safeEnd = nudge ? computeSafeCutoffId(activeBeforeTurn) : null;
		const suggestedSpan: [number, number] | null =
			nudge && safeEnd !== null && activeBeforeTurn.length > 0 ? [activeBeforeTurn[0]!.id, safeEnd] : null;
		const statusLine = formatMeterWithFill(manager.meta, {
			idSpan: [firstId, lastId],
			nudge,
			landmarks,
			suggestedSpan,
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
							`Entries: ${active.length} active (${m.getLogRecordCount()} lines) · edits: ${m.meta.transcriptEdits} · reverts: ${m.meta.transcriptReverts}`,
							`Telemetry: ${formatFullMeterLine(m.meta)}`,
							`Model meter: ${formatMeterWithFill(m.meta, { idSpan })}`,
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
						grantPostEditGrace(m.meta.turn);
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
