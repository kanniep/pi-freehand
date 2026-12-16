/**
 * pi-freehand-memory — FreeHand's transcript-curation mechanism for standard Pi.
 *
 * Fork of xiyanzhou/pi-freehand (MIT), trimmed to the mechanism only:
 * - Append-only editable transcript.jsonl; the model curates its own context.
 * - Edit adoption before each LLM call (the `context` hook).
 * - Revert-to-last-good when the provider rejects an edited transcript.
 * - Compact cache-aware [m] meter on every turn.
 *
 * Removed from upstream: mode toggle, prompt swap, tool gating, footer bar.
 * All normal Pi tools, prompts, and built-in compaction stay untouched.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { type ExtensionAPI, type ExtensionContext, getAgentDir } from "@earendil-works/pi-coding-agent";
import {
	formatFullMeterLine,
	formatFillPercent,
	formatStatusLine,
	getContextFillRatio,
	type FreehandMeta,
	type TranscriptEditEvent,
	type TranscriptRevertEvent,
	recordTurnUsage,
} from "./meter.ts";
import { TranscriptManager } from "./transcript.ts";

const EDIT_ENTRY_TYPE = "freehand-memory-edit";
const REVERT_ENTRY_TYPE = "freehand-memory-revert";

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

const DIMINISHING_RETURN_RATIO = 0.18;
const NUDGE_TURN_INTERVAL = 5;
const NUDGE_RATIO_DELTA = 0.05;

/**
 * Compact model-facing prompt section (~95 tokens), grounded in Microsoft FreeHand's
 * prompt.md (ownership + why + protocol) plus an imperative trigger at >=18% fill
 * (diminishing-return knee; keep <=20%). Injected via systemPromptOptions.sections
 * so Pi diffs only this section and keeps the normal prompt and cache prefix intact.
 */
export function buildTranscriptSection(transcriptPath: string): string {
	return [
		"Context is yours to manage: removing or condensing stale entries reduces overhead and keeps quality sharp (diminishing returns start ~18% of window; keep <=20%).",
		"When [m] flags ! (>=18%), condense completed subtasks or stale tool outputs in transcript.jsonl before continuing.",
		`Editable context log (JSONL, integer "id" per line): ${transcriptPath}`,
		'Append {"replaces":[start,end],"role":"user","content":"..."} to replace or prune earlier entries (omit "content" to drop; for one toolResult [id,id], omit "role" to keep pairing). Edits apply next turn.',
	].join("\n");
}

/**
 * Meter line with window-fill percentage and a 1-char "!" marker at >=18% fill.
 * When `nudgePath` is provided and fill >=18%, appends a terse recency-edge cue
 * with the exact transcript path (0 extra tokens below 18%).
 */
export function formatMeterWithFill(meta: FreehandMeta, nudgePath?: string): string {
	const base = formatStatusLine(meta);
	const ratio = getContextFillRatio(meta);
	const pct = formatFillPercent(ratio);
	if (!pct) return base;
	const over = ratio !== null && ratio >= DIMINISHING_RETURN_RATIO;
	const line = base.replace(/^(.*?ctx [~\d.kM]+\/[\d.kM]+)/, "$1 " + pct + (over ? "!" : ""));
	if (!over || !nudgePath) return line;
	return `${line}\n[m] >=18% ctx: prune stale ranges in ${nudgePath} via {"replaces":[start,end],"role":"user","content":"..."}`;
}

export default function freehandMemoryExtension(pi: ExtensionAPI): void {
	let manager: TranscriptManager | null = null;
	let lastNudgeTurn: number | null = null;
	let lastNudgeRatio: number | null = null;

	function resetNudge(): void {
		lastNudgeTurn = null;
		lastNudgeRatio = null;
	}

	function shouldNudge(meta: FreehandMeta): boolean {
		const ratio = getContextFillRatio(meta);
		if (ratio === null || ratio < DIMINISHING_RETURN_RATIO) {
			resetNudge();
			return false;
		}
		if (
			lastNudgeTurn === null ||
			lastNudgeRatio === null ||
			meta.turn - lastNudgeTurn >= NUDGE_TURN_INTERVAL ||
			ratio - lastNudgeRatio >= NUDGE_RATIO_DELTA
		) {
			lastNudgeTurn = meta.turn;
			lastNudgeRatio = ratio;
			return true;
		}
		return false;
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

	// ---- Lifecycle ---------------------------------------------------------------------- //

	pi.on("session_start", (event, ctx) => {
		manager = null;
		resetNudge();
		ensureManager(ctx, event.reason === "resume" || event.reason === "reload");
	});

	pi.on("session_shutdown", () => {
		manager?.saveState();
		manager = null;
		resetNudge();
	});

	pi.on("session_tree", (_event, ctx) => {
		resetNudge();
		ensureManager(ctx).resetFromMessages(getBranchMessages(ctx));
	});

	pi.on("model_select", (event) => {
		manager?.configure({ contextWindow: event.model.contextWindow });
		manager?.saveState();
	});

	// Built-in compaction stays enabled as the overflow safety net; resync after it runs.
	pi.on("session_compact", (_event, ctx) => {
		if (!manager) return;
		resetNudge();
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
		if (editCheck.applied) pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
		m.syncWithSourceMessages(event.messages);
		m.flushNotes();
		m.saveState();
		return { messages: m.getActiveMessages(ctx.model) };
	});

	pi.on("turn_end", (event, ctx) => {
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
			if (editCheck.applied) pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			manager.markSourceMessageSkipped(assistant);
			for (const tr of event.toolResults) manager.markSourceMessageSkipped(tr);
			manager.queueNote("[m] turn interrupted by user");
			manager.flushNotes();
			manager.saveState();
			return;
		}

		recordTurnUsage(manager.meta, assistant.usage, ctx.model?.contextWindow ?? null);
		manager.markAccepted();

		// Detect mid-turn edits before appending this turn so the prefix hash still matches disk.
		const editCheck = manager.detectAndApplyEdits(ctx.model);
		if (editCheck.applied) {
			pi.appendEntry<TranscriptEditEvent>(EDIT_ENTRY_TYPE, editCheck.applied);
			resetNudge();
		}

		const nudgePath = shouldNudge(manager.meta) ? manager.transcriptPath : undefined;
		manager.appendTurn(assistant, event.toolResults, formatMeterWithFill(manager.meta, nudgePath));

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
					ctx.ui.notify(
						[
							`Transcript: ${m.transcriptPath}`,
							`Entries: ${m.getActiveEntries(ctx.model).length} active (${m.getLogRecordCount()} lines) · edits: ${m.meta.transcriptEdits} · reverts: ${m.meta.transcriptReverts}`,
							`Telemetry: ${formatFullMeterLine(m.meta)}`,
							`Model meter: ${formatMeterWithFill(m.meta)}`,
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
					ctx.ui.notify(`Reset transcript.jsonl (${branch.length} messages).`, "info");
					return;
				}
				default:
					ctx.ui.notify("Usage: /transcript [status|edit|revert|reset]", "warning");
			}
		},
	});
}
