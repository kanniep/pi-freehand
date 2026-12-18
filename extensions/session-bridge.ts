/**
 * Native Pi 1.10 SessionManager DAG Bridge (pi-sawtooth v2).
 *
 * Stores all observation masks and sawtooth prefix folds directly as first-class
 * Pi 1.10 SessionBoundaryDrafts (ContextEditEntryDraft + CompactionEntryDraft +
 * CustomEntryDraft) committed at turn_end:
 * - Preserves toolCallId / role / metadata in-place via SessionManager.projectContextEntry()
 * - Gives automatic /tree branch isolation & zero external state.json / shadow-log desync
 * - Keeps estimateProjectedContextTokens() synchronized with pi-sawtooth
 * - Provides lossless recall directly from SessionManager.getBranch() raw entries
 * - Persists TokenPilot recallCounts (>=2x pinning) as 0-token custom branch entries
 */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, Model, TextContent, ToolResultMessage } from "@earendil-works/pi-ai";
import type {
	CompactionEntryDraft,
	ContextEditEntryDraft,
	CustomEntryDraft,
	CustomMessageEntryDraft,
	ExtensionContext,
	SessionBoundaryDraft,
	SessionEntry,
	TurnEndEvent,
} from "@earendil-works/pi-coding-agent";
import {
	createInitialMeta,
	formatCompactTokens,
	recordTurnUsage,
	type SawtoothMeta,
	type TranscriptEditEvent,
} from "./meter.ts";

type ReadonlySessionManager = ExtensionContext["sessionManager"];

function estimateTokensFromChars(chars: number): number {
	return Math.max(0, Math.ceil(chars / 4));
}
import {
	buildStructuralStub,
	extractRawEntryText,
	STRUCTURAL_STUB_MIN_CHARS,
} from "./structural-stub.ts";
import {
	attachTrailerToToolResult,
	decomposeMessage,
	measureTextAndImages,
	resolveSnappedSpan,
	validateToolPairing,
	type ActiveEntry,
	type CompactionPatchInput,
	type RecallEntriesOptions,
	type RecallEntriesResult,
	type StageCompactionBatchResult,
	type TranscriptMessageRecord,
} from "./transcript.ts";

export const NATIVE_PINS_CUSTOM_TYPE = "pi-sawtooth:pins";
export const NATIVE_METER_CUSTOM_TYPE = "pi-sawtooth:meter";
export const NATIVE_EDIT_CUSTOM_TYPE = "sawtooth-edit";

export interface NativeActiveEntry extends ActiveEntry {
	sessionEntryId: string;
	editable: boolean;
}

interface RawIndexedEntry {
	id: number;
	sessionEntryId: string;
	entry: SessionEntry;
	record: TranscriptMessageRecord;
	editable: boolean;
}

interface PendingStageBatch {
	drafts: Array<ContextEditEntryDraft | CompactionEntryDraft>;
	ranges: Array<[number, number]>;
	charsBefore: number;
	charsAfter: number;
	entriesBefore: number;
	entriesAfter: number;
}

function isEditableSessionEntry(entry: SessionEntry): boolean {
	if (entry.type === "custom_message") return true;
	if (entry.type === "message") {
		const r = entry.message.role;
		return r === "user" || r === "assistant" || r === "toolResult";
	}
	return false;
}

function isRawIndexableEntry(entry: SessionEntry): boolean {
	if (isEditableSessionEntry(entry)) return true;
	if (entry.type === "branch_summary") return true;
	return false;
}

function rawEntryToMessage(entry: SessionEntry): AgentMessage | null {
	if (entry.type === "message") return entry.message as AgentMessage;
	if (entry.type === "custom_message") {
		return {
			role: "custom",
			customType: entry.customType,
			content: entry.content ?? [],
			display: entry.display,
			details: entry.details,
			timestamp: new Date(entry.timestamp).getTime(),
		} as unknown as AgentMessage;
	}
	if (entry.type === "branch_summary") {
		return {
			role: "branchSummary",
			summary: entry.summary ?? "",
			fromId: entry.fromId,
			timestamp: new Date(entry.timestamp).getTime(),
		} as unknown as AgentMessage;
	}
	return null;
}

/** Check whether a branch already contains native pi-sawtooth v2 boundary entries. */
export function hasNativeBranchEdits(branch: readonly SessionEntry[]): boolean {
	// Note: NATIVE_EDIT_CUSTOM_TYPE ("sawtooth-edit") was also appended by legacy v1,
	// so only match entry types exclusively emitted by native v2.
	return branch.some(
		(e) =>
			e.type === "context_edit" ||
			(e.type === "custom" && e.customType === NATIVE_PINS_CUSTOM_TYPE) ||
			(e.type === "custom_message" && e.customType === NATIVE_METER_CUSTOM_TYPE),
	);
}

export class NativeSessionBridge {
	public readonly isNativeV2 = true;
	public readonly sessionDir: string;
	public meta: SawtoothMeta;

	private sm: ReadonlySessionManager;
	private cwd: string;
	private rawEntries: RawIndexedEntry[] = [];
	private intIdBySessionId = new Map<string, number>();
	private syncedLeafId: string | null | undefined = undefined;
	private usageHydratedLeafId: string | null | undefined = undefined;
	private pendingBatches: PendingStageBatch[] = [];
	private pendingPinsDirty = false;
	private pendingNotes: string[] = [];

	public constructor(options: {
		sessionManager: ReadonlySessionManager;
		sessionDir: string;
		cwd: string;
		contextWindow?: number | null;
	}) {
		this.sm = options.sessionManager;
		this.sessionDir = options.sessionDir;
		this.cwd = options.cwd;
		this.meta = createInitialMeta(options.contextWindow ?? null);
		this.syncFromSession(options.sessionManager);
	}

	public observedHeadSnapshotCache = false;

	public markObservedHeadSnapshotCache(): void {
		if (!this.observedHeadSnapshotCache) {
			this.observedHeadSnapshotCache = true;
			this.pendingPinsDirty = true;
		}
	}

	public get transcriptPath(): string {
		return this.sm.getSessionFile?.() ?? `${this.sessionDir}/session.jsonl (in-memory)`;
	}

	public configure(options: {
		sessionManager?: ReadonlySessionManager;
		cwd?: string;
		contextWindow?: number | null;
	}): void {
		if (options.sessionManager) this.sm = options.sessionManager;
		if (options.cwd) this.cwd = options.cwd;
		if (options.contextWindow !== undefined) this.meta.contextWindow = options.contextWindow;
	}

	public getLogRecordCount(): number {
		return this.sm.getBranch().length;
	}

	public queueNote(note: string): void {
		if (note.trim()) this.pendingNotes.push(note.trim());
	}

	public discardStaged(): void {
		this.pendingBatches = [];
		this.pendingPinsDirty = false;
	}

	/**
	 * Rebuild deterministic #intId <-> SessionEntry.id mapping, recall pins,
	 * edit counts, and (on startup/branch switch) usage telemetry directly from
	 * SessionManager.getBranch().
	 */
	public syncFromSession(sm?: ReadonlySessionManager, _activeModel?: Model<any>): void {
		if (sm) this.sm = sm;
		const leafId = this.sm.getLeafId();
		const branch = this.sm.getBranch();

		const raw: RawIndexedEntry[] = [];
		const idMap = new Map<string, number>();
		let persistedPins: Record<string, number> | null = null;
		let persistedHeadSnapshot = false;
		let editCount = 0;

		for (const entry of branch) {
			if (isRawIndexableEntry(entry)) {
				const msg = rawEntryToMessage(entry);
				if (msg) {
					const intId = raw.length;
					const { record } = decomposeMessage(intId, msg);
					raw.push({
						id: intId,
						sessionEntryId: entry.id,
						entry,
						record,
						editable: isEditableSessionEntry(entry),
					});
					idMap.set(entry.id, intId);
				}
			} else if (entry.type === "custom" && entry.customType === NATIVE_PINS_CUSTOM_TYPE) {
				const data = entry.data as { recallCounts?: Record<string, number>; headSnapshotCache?: boolean } | undefined;
				if (data?.recallCounts && typeof data.recallCounts === "object") {
					persistedPins = { ...data.recallCounts };
				}
				if (data?.headSnapshotCache === true) {
					persistedHeadSnapshot = true;
				}
			} else if (entry.type === "custom" && entry.customType === NATIVE_EDIT_CUSTOM_TYPE) {
				editCount += 1;
			}
		}

		this.rawEntries = raw;
		this.intIdBySessionId = idMap;
		this.meta.nextEntryId = raw.length;

		if (leafId !== this.syncedLeafId) {
			if (!this.pendingPinsDirty) {
				this.meta.recallCounts = persistedPins ?? undefined;
			} else if (persistedPins) {
				const merged: Record<string, number> = { ...persistedPins };
				for (const [k, v] of Object.entries(this.meta.recallCounts ?? {})) {
					merged[k] = Math.max(merged[k] ?? 0, v);
				}
				this.meta.recallCounts = merged;
			}
			this.observedHeadSnapshotCache =
				persistedHeadSnapshot || (this.pendingPinsDirty && this.observedHeadSnapshotCache);
			this.meta.transcriptEdits = editCount;

			// Hydrate usage counters from branch history on startup, /reload, or /tree jump.
			if (this.usageHydratedLeafId === undefined || !this.isDescendantContinue(branch)) {
				this.rehydrateUsageFromBranch(branch);
			}
			this.syncedLeafId = leafId;
			this.usageHydratedLeafId = leafId;
		}

		if (this.meta.lastContextTokens === 0 || this.pendingBatches.length > 0) {
			const active = this.getActiveEntries();
			const measured = measureTextAndImages(active.map((e) => e.message));
			this.meta.contextEstimate = estimateTokensFromChars(measured.chars) + measured.images * 1_200;
		}
	}

	private isDescendantContinue(branch: readonly SessionEntry[]): boolean {
		if (!this.usageHydratedLeafId) return branch.length <= 2;
		return branch.some((e) => e.id === this.usageHydratedLeafId);
	}

	private rehydrateUsageFromBranch(branch: readonly SessionEntry[]): void {
		const win = this.meta.contextWindow;
		const pins = this.meta.recallCounts;
		const edits = this.meta.transcriptEdits;
		const nextId = this.meta.nextEntryId;
		const fresh = createInitialMeta(win);
		const firstTs = branch[0]?.timestamp ? Date.parse(branch[0].timestamp) : NaN;
		if (Number.isFinite(firstTs)) fresh.startedAt = firstTs;
		for (const entry of branch) {
			if (entry.type === "message" && entry.message.role === "assistant") {
				const a = entry.message as AssistantMessage;
				if (a.stopReason !== "error" && a.stopReason !== "aborted") {
					recordTurnUsage(fresh, a.usage, win);
				}
			}
		}
		fresh.recallCounts = pins;
		fresh.transcriptEdits = edits;
		fresh.nextEntryId = nextId;
		this.meta = fresh;
	}

	/**
	 * Build active model-visible entries from SessionManager.buildSessionProjection(),
	 * overlaid with any drafts staged earlier in the current turn.
	 */
	public getActiveEntries(_activeModel?: Model<any>): NativeActiveEntry[] {
		const projection = this.sm.buildSessionProjection();
		let entries: NativeActiveEntry[] = [];

		for (const pe of projection.entries) {
			if (!pe.messages || pe.messages.length === 0) continue;
			const src = pe.sourceEntry;
			let intId: number | undefined;
			if (src.type === "compaction") {
				let firstKeptIntId: number | undefined;
				for (const other of projection.entries) {
					if (other.sourceEntry.id === src.id || !other.messages || other.messages.length === 0) continue;
					const candidate = this.intIdBySessionId.get(other.sourceEntry.id);
					if (candidate !== undefined) {
						firstKeptIntId = candidate;
						break;
					}
				}
				intId =
					firstKeptIntId !== undefined
						? Math.max(0, firstKeptIntId - 1)
						: (this.intIdBySessionId.get(src.id) ?? 0);
			} else {
				intId = this.intIdBySessionId.get(src.id);
			}
			if (intId === undefined) continue;
			const msg = pe.messages[pe.messages.length - 1]!;
			if (msg.role === "custom" && (msg as unknown as { customType?: string }).customType === NATIVE_METER_CUSTOM_TYPE) {
				// Still include standalone meter messages so range folds [start..end] sweep them cleanly,
				// matching v1 TranscriptManager behavior.
			}
			const { record } = decomposeMessage(intId, msg);
			entries.push({
				id: intId,
				record,
				message: msg,
				sessionEntryId: src.id,
				editable: isEditableSessionEntry(src),
			});
		}

		// Overlay any uncommitted drafts staged earlier in the current turn so chained
		// compact_context calls and immediate break-even advisories see post-stage state.
		for (const batch of this.pendingBatches) {
			entries = this.applyDraftsToActive(entries, batch.drafts);
		}
		return entries;
	}

	private applyDraftsToActive(
		current: NativeActiveEntry[],
		drafts: ReadonlyArray<ContextEditEntryDraft | CompactionEntryDraft>,
	): NativeActiveEntry[] {
		let list = [...current];
		for (const draft of drafts) {
			if (draft.type === "compaction") {
				const keptIdx = draft.firstKeptEntryId
					? list.findIndex((e) => e.sessionEntryId === draft.firstKeptEntryId)
					: -1;
				const tail = keptIdx >= 0 ? list.slice(keptIdx) : [];
				const compMsg: AgentMessage = {
					role: "compactionSummary",
					summary: draft.summary,
					tokensBefore: 0,
					timestamp: Date.now(),
				} as unknown as AgentMessage;
				const compId = tail[0] !== undefined ? Math.max(0, tail[0].id - 1) : 0;
				const { record } = decomposeMessage(compId, compMsg);
				list = [
					{
						id: compId,
						record,
						message: compMsg,
						sessionEntryId: "__staged_compaction__",
						editable: false,
					},
					...tail,
				];
			} else if (draft.type === "context_edit") {
				const idx = list.findIndex((e) => e.sessionEntryId === draft.targetId);
				if (idx < 0) continue;
				if (draft.replacement === null) {
					list.splice(idx, 1);
				} else {
					const target = list[idx]!;
					const rawContent = draft.replacement.content;
					const normalizedContent =
						(target.message.role === "assistant" || target.message.role === "toolResult") &&
						typeof rawContent === "string"
							? ([{ type: "text", text: rawContent }] as TextContent[])
							: rawContent;
					const updatedMsg = { ...target.message, content: normalizedContent } as AgentMessage;
					const { record } = decomposeMessage(target.id, updatedMsg);
					list[idx] = { ...target, record, message: updatedMsg };
				}
			}
		}
		return list;
	}

	/**
	 * Stage one or more surgical observation masks ([id,id]) or sawtooth folds ([start,end])
	 * as native Pi 1.10 ContextEditEntryDraft / CompactionEntryDraft boundary entries.
	 */
	public stageCompactionPatches(
		inputs: CompactionPatchInput[],
		activeModel?: Model<any>,
	): StageCompactionBatchResult {
		if (inputs.length === 0) {
			throw new Error("compact_context requires replaces or a non-empty edits array");
		}
		this.syncFromSession(undefined, activeModel);
		const rawActive = this.getActiveEntries(activeModel);
		// Protect any trailing in-flight assistant message whose toolCalls have not yet
		// produced toolResults (AgentSession appends assistant before executing tools).
		let editableLen = rawActive.length;
		while (editableLen > 0) {
			const tail = rawActive[editableLen - 1]!;
			if (tail.record.role === "assistant" && Array.isArray(tail.record.content) && tail.record.content.some((b) => b.type === "toolCall")) {
				editableLen -= 1;
				continue;
			}
			break;
		}
		const active = rawActive.slice(0, editableLen);

		const resolved = inputs.map((input) => {
			let trimmed = input.summary?.trim();
			const singleIdx = input.start === input.end ? active.findIndex((e) => e.id === input.start) : -1;
			const singleEntry = singleIdx >= 0 ? active[singleIdx]! : null;

			// Tier 0 deterministic structural stub: when [id, id] targets a bulky toolResult
			// and summary is omitted or "auto", synthesize a <900-char structural handle (0 LLM tokens).
			let autoStubbed = false;
			if (singleEntry && singleEntry.record.role === "toolResult") {
				const rawText = extractRawEntryText(singleEntry.record.content);
				const wantsAuto =
					trimmed === "auto" || ((!trimmed || trimmed.length === 0) && rawText.length >= STRUCTURAL_STUB_MIN_CHARS);
				if (wantsAuto) {
					trimmed = buildStructuralStub(rawText, {
						id: singleEntry.id,
						toolName: singleEntry.record.toolName,
						isError: singleEntry.record.isError,
					});
					autoStubbed = true;
				}
			}

			const hasSummary = Boolean(trimmed && trimmed.length > 0);
			const inPlaceToolTrim =
				singleEntry !== null && singleEntry.record.role === "toolResult" && singleEntry.editable && hasSummary;
			const span = resolveSnappedSpan(active, input.start, input.end, { preserveExact: inPlaceToolTrim });
			if (!span) {
				throw new Error(`replaces [${input.start},${input.end}] matched no active entries`);
			}
			const replacedEntries = active.slice(span.firstIdx, span.lastIdx + 1);
			const charsBefore = measureTextAndImages(replacedEntries.map((e) => e.message)).chars;
			const charsAfter = hasSummary
				? measureTextAndImages([{ role: "user", content: trimmed!, timestamp: 0 }]).chars
				: 0;
			if (hasSummary && !autoStubbed && charsAfter > charsBefore && charsAfter - charsBefore > 200) {
				throw new Error(
					`compaction [${input.start},${input.end}] grew replaced span (${charsBefore} -> ${charsAfter} chars); pass a shorter summary or widen [start, end]`,
				);
			}
			return { input, trimmed, hasSummary, autoStubbed, inPlaceToolTrim, span, charsBefore, charsAfter };
		});

		const sortedAsc = [...resolved].sort((a, b) => a.span.firstIdx - b.span.firstIdx);
		for (let i = 1; i < sortedAsc.length; i++) {
			const prev = sortedAsc[i - 1]!;
			const curr = sortedAsc[i]!;
			if (prev.span.lastIdx >= curr.span.firstIdx) {
				throw new Error(
					`overlapping edit spans [${prev.span.snappedStart}..${prev.span.snappedEnd}] and [${curr.span.snappedStart}..${curr.span.snappedEnd}]; merge them into one edit`,
				);
			}
		}

		const drafts: Array<ContextEditEntryDraft | CompactionEntryDraft> = [];
		for (const item of sortedAsc) {
			const sStart = item.span.snappedStart;
			const sEnd = item.span.snappedEnd;
			const replaced = active.slice(item.span.firstIdx, item.span.lastIdx + 1);
			let taggedSummary = "";
			if (item.hasSummary) {
				const rawText = item.trimmed!;
				const alreadyAnchored = rawText.includes("recall:") || rawText.includes(`#${sStart}`);
				const archiveTag = alreadyAnchored
					? ""
					: sStart === sEnd
						? `\n[raw #${sStart} archived — recall via compact_context({recall:[${sStart},${sEnd}]})]`
						: `\n[raw #${sStart}..#${sEnd} archived — recall via compact_context({recall:[${sStart},${sEnd}]})]`;
				taggedSummary = `${rawText}${archiveTag}`;
			}

			if (item.inPlaceToolTrim) {
				const target = replaced[0]!;
				drafts.push({
					type: "context_edit",
					targetId: target.sessionEntryId,
					replacement: { content: [{ type: "text", text: taggedSummary }] },
				});
				continue;
			}

			const allEditable = replaced.every((e) => e.editable);
			if (allEditable) {
				if (item.hasSummary) {
					const userAnchor = replaced.find(
						(e) => e.message.role === "user" || e.message.role === "custom",
					);
					// If replaced contains only [assistant, toolResult, ...] turns with no user/custom
					// message, anchor the summary on the last assistant+toolResult pair instead of turning
					// replaced[0] into a bare assistant message (which would collide with a following assistant!).
					let lastToolAsstIdx = -1;
					if (!userAnchor) {
						for (let k = replaced.length - 2; k >= 0; k--) {
							if (replaced[k]!.message.role === "assistant" && replaced[k + 1]!.message.role === "toolResult") {
								lastToolAsstIdx = k;
								break;
							}
						}
					}
					if (!userAnchor && lastToolAsstIdx >= 0) {
						for (let k = 0; k < lastToolAsstIdx; k++) {
							drafts.push({
								type: "context_edit",
								targetId: replaced[k]!.sessionEntryId,
								replacement: null,
							});
						}
						// Keep replaced[lastToolAsstIdx] (assistant toolCall frame) intact and put summary on its toolResult(s)
						let placedPrimary = false;
						for (let k = lastToolAsstIdx + 1; k < replaced.length; k++) {
							const entry = replaced[k]!;
							if (entry.message.role === "toolResult") {
								const txt = !placedPrimary ? taggedSummary : "[omitted — see condensed summary above]";
								placedPrimary = true;
								drafts.push({
									type: "context_edit",
									targetId: entry.sessionEntryId,
									replacement: { content: [{ type: "text", text: txt }] },
								});
							} else {
								drafts.push({
									type: "context_edit",
									targetId: entry.sessionEntryId,
									replacement: null,
								});
							}
						}
					} else {
						const anchor = userAnchor ?? replaced[0]!;
						for (const entry of replaced) {
							if (entry.sessionEntryId === anchor.sessionEntryId) {
								const needsBlocks =
									entry.message.role === "assistant" || entry.message.role === "toolResult";
								drafts.push({
									type: "context_edit",
									targetId: entry.sessionEntryId,
									replacement: {
										content: needsBlocks ? [{ type: "text", text: taggedSummary }] : taggedSummary,
									},
								});
							} else {
								drafts.push({
									type: "context_edit",
									targetId: entry.sessionEntryId,
									replacement: null,
								});
							}
						}
					}
				} else {
					for (const entry of replaced) {
						drafts.push({
							type: "context_edit",
							targetId: entry.sessionEntryId,
							replacement: null,
						});
					}
				}
			} else {
				// Spans a non-editable compaction or branch_summary entry: roll prefix [0..lastIdx]
				// into a native CompactionEntryDraft up to firstKeptEntryId.
				const preservedPrefix =
					item.span.firstIdx > 0
						? active
								.slice(0, item.span.firstIdx)
								.map((e) => extractRawEntryText(e.record.content).trim())
								.filter(Boolean)
						: [];
				const mergedSummary = [...preservedPrefix, ...(taggedSummary ? [taggedSummary] : [])].join("\n\n");
				const nextKept = active[item.span.lastIdx + 1];
				drafts.push({
					type: "compaction",
					summary: mergedSummary || "[Compacted prefix]",
					firstKeptEntryId: nextKept?.sessionEntryId ?? null,
					details: { source: "pi-sawtooth", range: [0, sEnd] },
				});
			}
		}

		const simulatedAfter = this.applyDraftsToActive(active, drafts);
		const pairingErr = validateToolPairing(simulatedAfter);
		if (pairingErr) throw new Error(pairingErr);

		const totalBefore = sortedAsc.reduce((s, x) => s + x.charsBefore, 0);
		const totalAfter = sortedAsc.reduce((s, x) => s + x.charsAfter, 0);

		this.pendingBatches.push({
			drafts,
			ranges: sortedAsc.map((x) => [x.span.snappedStart, x.span.snappedEnd]),
			charsBefore: totalBefore,
			charsAfter: totalAfter,
			entriesBefore: active.length,
			entriesAfter: simulatedAfter.length,
		});

		return {
			edits: sortedAsc.map((x) => ({
				requestedRange: [x.input.start, x.input.end],
				appliedRange: [x.span.snappedStart, x.span.snappedEnd],
				inPlaceToolTrim: x.inPlaceToolTrim,
				charsBefore: x.charsBefore,
				charsAfter: x.charsAfter,
			})),
			entriesBefore: active.length,
			entriesAfter: simulatedAfter.length,
			charsBefore: totalBefore,
			charsAfter: totalAfter,
		};
	}

	private trackRecalls(ids: number[]): void {
		const counts = (this.meta.recallCounts ??= {});
		for (const id of ids) {
			const key = String(id);
			counts[key] = (counts[key] ?? 0) + 1;
		}
		const keys = Object.keys(counts);
		if (keys.length > 400) {
			for (const k of keys.sort((a, b) => (counts[a] ?? 0) - (counts[b] ?? 0)).slice(0, keys.length - 200)) {
				delete counts[k];
			}
		}
		this.pendingPinsDirty = true;
	}

	public pinnedEntryIds(minCount = 2): number[] {
		const counts = this.meta.recallCounts;
		if (!counts) return [];
		return Object.entries(counts)
			.filter(([, c]) => c >= minCount)
			.map(([k]) => Number(k))
			.sort((a, b) => a - b);
	}

	/**
	 * Losslessly recall original unedited messages directly from SessionManager.getBranch()
	 * by integer ID span [startId, endId], even after arbitrary context_edit masks or compactions.
	 */
	public recallEntries(
		startId: number,
		endId: number,
		opts?: RecallEntriesOptions,
	): RecallEntriesResult {
		this.syncFromSession();
		const lo = Math.min(startId, endId);
		const hi = Math.max(startId, endId);
		const maxChars = Math.min(32_000, Math.max(500, Math.round(opts?.maxChars ?? 8_000)));

		let matcher: ((line: string) => boolean) | null = null;
		const pattern = opts?.grep?.trim();
		if (pattern) {
			try {
				const re = new RegExp(pattern, "i");
				matcher = (line: string) => re.test(line);
			} catch {
				const needle = pattern.toLowerCase();
				matcher = (line: string) => line.toLowerCase().includes(needle);
			}
		}

		const matchedIds: number[] = [];
		const blocks: string[] = [];
		for (const item of this.rawEntries) {
			if (item.id < lo || item.id > hi) continue;
			const rec = item.record;
			const rawContent =
				typeof rec.content === "string"
					? rec.content
					: Array.isArray(rec.content)
						? rec.content
								.map((b) => {
									if (typeof b === "string") return b;
									if (typeof b === "object" && b !== null) {
										const obj = b as Record<string, unknown>;
										if (typeof obj.text === "string") return obj.text;
										if (obj.type === "toolCall") {
											return `[toolCall ${String(obj.name ?? "")}(${JSON.stringify(obj.arguments ?? obj.input ?? {}).slice(0, 400)})]`;
										}
									}
									return JSON.stringify(b);
								})
								.join("\n")
						: JSON.stringify(rec.content ?? "");

			if (lo !== hi && rec.role === "user" && rawContent.trimStart().startsWith("[m] t")) {
				continue;
			}

			let body = rawContent;
			if (matcher) {
				const lines = rawContent.split(/\r?\n/);
				const keep = new Set<number>();
				for (let i = 0; i < lines.length; i++) {
					if (matcher(lines[i]!)) {
						if (i > 0) keep.add(i - 1);
						keep.add(i);
						if (i + 1 < lines.length) keep.add(i + 1);
					}
				}
				if (keep.size === 0) continue;
				const sortedIdx = Array.from(keep).sort((a, b) => a - b);
				body = sortedIdx.map((idx) => `L${idx + 1}: ${lines[idx]}`).join("\n");
			}

			matchedIds.push(item.id);
			const roleTag = rec.toolName ? `${rec.role}:${rec.toolName}` : rec.role;
			blocks.push(`=== #${item.id} [${roleTag}] ===\n${body}`);
		}

		if (matchedIds.length > 0) this.trackRecalls(matchedIds);

		if (blocks.length === 0) {
			const note = pattern
				? `No raw entries in #${lo}..#${hi} matched grep "${pattern}".`
				: `No raw message entries found in #${lo}..#${hi}.`;
			return { range: [lo, hi], matchedIds: [], truncated: false, text: note };
		}

		const joined = blocks.join("\n\n");
		if (joined.length <= maxChars) {
			return { range: [lo, hi], matchedIds, truncated: false, text: joined };
		}
		return {
			range: [lo, hi],
			matchedIds,
			truncated: true,
			text: `${joined.slice(0, maxChars)}\n… [truncated at ${maxChars} chars; narrow [startId,endId] or pass grep:"pattern"]`,
		};
	}

	/**
	 * Prepare post-turn active entries and compute any staged edit summary before
	 * formatting the [m] meter line on turn_end.
	 */
	public prepareTurnEnd(
		activeModel?: Model<any>,
	): { activeEntries: NativeActiveEntry[]; appliedEdit: TranscriptEditEvent | null } {
		// Sync raw branch (which in Pi 1.10 already includes the persisted assistant & toolResults).
		const savedBatches = [...this.pendingBatches];
		const savedPinsDirty = this.pendingPinsDirty;
		const savedPins = this.meta.recallCounts ? { ...this.meta.recallCounts } : undefined;
		const savedHeadSnapshot = this.observedHeadSnapshotCache;
		this.syncFromSession(undefined, activeModel);
		this.pendingBatches = savedBatches;
		this.pendingPinsDirty = savedPinsDirty;
		if (savedPins) this.meta.recallCounts = savedPins;
		if (savedHeadSnapshot) this.observedHeadSnapshotCache = true;

		const activeAfter = this.getActiveEntries(activeModel);
		let appliedEdit: TranscriptEditEvent | null = null;

		if (this.pendingBatches.length > 0) {
			const beforeMeasured = this.sm.buildSessionProjection().messages;
			const beforeStats = measureTextAndImages(beforeMeasured);
			const afterStats = measureTextAndImages(activeAfter.map((e) => e.message));
			const estBefore = estimateTokensFromChars(beforeStats.chars) + beforeStats.images * 1_200;
			const estAfter = estimateTokensFromChars(afterStats.chars) + afterStats.images * 1_200;
			const itemsBefore = this.pendingBatches[0]!.entriesBefore;
			const itemsAfter = activeAfter.length;

			const calibratedBefore =
				this.meta.lastContextTokens > 0 ? this.meta.lastContextTokens : estBefore;
			const calibratedAfter =
				this.meta.lastContextTokens > 0 && estBefore > 0
					? Math.round(this.meta.lastContextTokens * (estAfter / estBefore))
					: estAfter;
			this.meta.transcriptEdits += 1;
			this.meta.contextEstimate = calibratedAfter;

			const ranges = this.pendingBatches.flatMap((b) => b.ranges);
			const spanTag =
				ranges.length > 0
					? ` [${ranges.map(([a, b]) => (a === b ? `${a}` : `${a}..${b}`)).join(",")}]`
					: "";
			this.queueNote(
				`[m] edit${spanTag}: ${itemsBefore}->${itemsAfter} (~${formatCompactTokens(calibratedBefore)}->~${formatCompactTokens(calibratedAfter)})`,
			);

			appliedEdit = {
				mode: "append",
				ranges,
				itemsBefore,
				itemsAfter,
				tokensBefore: calibratedBefore,
				tokensAfterEst: calibratedAfter,
				addedImages: Math.max(0, afterStats.images - beforeStats.images),
			};
		} else if (this.meta.lastContextTokens === 0) {
			// Only estimate from chars before the first provider usage arrives; once recordTurnUsage
			// has exact provider tokens, leave contextEstimate === null so chars/4 never inflates ctx.
			const afterStats = measureTextAndImages(activeAfter.map((e) => e.message));
			this.meta.contextEstimate = estimateTokensFromChars(afterStats.chars) + afterStats.images * 1_200;
		}

		return { activeEntries: activeAfter, appliedEdit };
	}

	/**
	 * Drain all staged compaction drafts, recall-pin updates, edit telemetry, and the
	 * [m] meter trailer into a single atomic SessionBoundaryDraft[] batch for turn_end.
	 */
	public finalizeTurnEnd(
		event: Pick<TurnEndEvent, "toolResults" | "toolResultEntryIds">,
		statusLine: string,
		appliedEdit: TranscriptEditEvent | null,
	): SessionBoundaryDraft[] {
		const drafts: SessionBoundaryDraft[] = [];

		for (const batch of this.pendingBatches) {
			drafts.push(...batch.drafts);
		}
		this.pendingBatches = [];

		if (appliedEdit) {
			const editMetaDraft: CustomEntryDraft = {
				type: "custom",
				customType: NATIVE_EDIT_CUSTOM_TYPE,
				data: appliedEdit,
			};
			drafts.push(editMetaDraft);
		}

		if (this.pendingPinsDirty && (this.meta.recallCounts || this.observedHeadSnapshotCache)) {
			const pinDraft: CustomEntryDraft = {
				type: "custom",
				customType: NATIVE_PINS_CUSTOM_TYPE,
				data: {
					...(this.meta.recallCounts ? { recallCounts: { ...this.meta.recallCounts } } : {}),
					...(this.observedHeadSnapshotCache ? { headSnapshotCache: true } : {}),
				},
			};
			drafts.push(pinDraft);
			this.pendingPinsDirty = false;
		}

		const trailerParts = [...this.pendingNotes];
		this.pendingNotes = [];
		if (statusLine.trim()) trailerParts.push(statusLine.trim());
		const trailer = trailerParts.join("\n");

		if (trailer) {
			const trIds = event.toolResultEntryIds ?? [];
			if (trIds.length > 0 && event.toolResults.length === trIds.length) {
				const lastTrId = trIds[trIds.length - 1]!;
				const lastTr = event.toolResults[event.toolResults.length - 1]!;
				// Check if an earlier draft in this same batch already edited lastTrId
				const existingIdx = drafts.findIndex(
					(d) => d.type === "context_edit" && d.targetId === lastTrId,
				);
				if (existingIdx >= 0) {
					const existing = drafts[existingIdx] as ContextEditEntryDraft;
					if (existing.replacement !== null) {
						const baseTr: ToolResultMessage = {
							...lastTr,
							content:
								typeof existing.replacement.content === "string"
									? [{ type: "text", text: existing.replacement.content }]
									: (existing.replacement.content as ToolResultMessage["content"]),
						};
						drafts[existingIdx] = {
							type: "context_edit",
							targetId: lastTrId,
							replacement: { content: attachTrailerToToolResult(baseTr, trailer).content },
						};
					}
				} else {
					drafts.push({
						type: "context_edit",
						targetId: lastTrId,
						replacement: { content: attachTrailerToToolResult(lastTr, trailer).content },
					});
				}
			} else {
				const meterMsg: CustomMessageEntryDraft = {
					type: "custom_message",
					customType: NATIVE_METER_CUSTOM_TYPE,
					content: trailer,
					display: false,
				};
				drafts.push(meterMsg);
			}
		}

		return drafts;
	}
}
