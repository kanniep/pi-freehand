/**
 * Append-only JSONL editable transcript manager for pi-sawtooth.
 */

import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, truncateSync, writeFileSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type {
	AssistantMessage,
	ImageContent,
	Model,
	TextContent,
	ThinkingContent,
	ToolCall,
	ToolResultMessage,
	Usage,
	UserMessage,
} from "@earendil-works/pi-ai";
import {
	createInitialMeta,
	formatCompactTokens,
	type SawtoothMeta,
	type TranscriptEditEvent,
	type TranscriptRevertEvent,
} from "./meter.ts";
import {
	buildStructuralStub,
	extractRawEntryText,
	STRUCTURAL_STUB_MIN_CHARS,
} from "./structural-stub.ts";

const IMAGE_TOKENS_EST = 1_500;
const IMAGE_MAX_BYTES = 4_000_000;

interface StoredSidecar {
	role: AgentMessage["role"];
	meta: Record<string, unknown>;
	signatures?: Record<number, Record<string, unknown>>;
}

interface MessageFields {
	role?: string;
	content: unknown;
	toolCallId?: string;
	toolName?: string;
	isError?: boolean;
}

export interface TranscriptMessageRecord extends MessageFields {
	kind: "message";
	id: number;
	role: string;
}

export interface TranscriptPatchRecord {
	kind: "patch";
	id: number;
	start: number;
	end: number;
	replacements: MessageFields[];
}

export type TranscriptLogRecord = TranscriptMessageRecord | TranscriptPatchRecord;

export interface ActiveEntry {
	id: number;
	record: TranscriptMessageRecord;
	message: AgentMessage;
}

export interface EditCheckResult {
	changed: boolean;
	applied?: TranscriptEditEvent;
	errorNote?: string;
}

export interface SnappedSpan {
	firstIdx: number;
	lastIdx: number;
	snappedStart: number;
	snappedEnd: number;
}

export interface CompactionPatchInput {
	start: number;
	end: number;
	summary?: string;
}

export interface StageCompactionResult {
	requestedRange: [number, number];
	appliedRange: [number, number];
	inPlaceToolTrim: boolean;
	entriesBefore: number;
	entriesAfter: number;
	charsBefore: number;
	charsAfter: number;
}

export interface StageCompactionBatchResult {
	edits: Array<{
		requestedRange: [number, number];
		appliedRange: [number, number];
		inPlaceToolTrim: boolean;
		charsBefore: number;
		charsAfter: number;
	}>;
	entriesBefore: number;
	entriesAfter: number;
	charsBefore: number;
	charsAfter: number;
}

export interface RecallEntriesOptions {
	grep?: string;
	maxChars?: number;
}

export interface RecallEntriesResult {
	range: [number, number];
	matchedIds: number[];
	truncated: boolean;
	text: string;
}

interface PersistedState {
	meta: SawtoothMeta;
	sidecars: Record<number, StoredSidecar>;
	absorbedKeys: string[];
	sourceFirstKey: string | null;
}

interface LastGoodSnapshot {
	records: TranscriptLogRecord[];
	sidecars: Record<number, StoredSidecar>;
	nextEntryId: number;
}

const EMPTY_USAGE: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

export function sha256(data: Buffer | string): string {
	return createHash("sha256").update(data).digest("hex");
}

function atomicWrite(filePath: string, content: string): void {
	const tmp = `${filePath}.${process.pid}.${Math.random().toString(16).slice(2, 8)}.tmp`;
	writeFileSync(tmp, content, "utf8");
	renameSync(tmp, filePath);
}

function isObj(v: unknown): v is Record<string, unknown> {
	return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

function isExcludedBash(msg: AgentMessage): boolean {
	return msg.role === "bashExecution" && Boolean((msg as { excludeFromContext?: boolean }).excludeFromContext);
}

export function getMessageIdentityKey(message: AgentMessage): string {
	const m = message as Record<string, unknown>;
	const ts = typeof m.timestamp === "number" ? m.timestamp : 0;
	if (message.role === "toolResult") return `toolResult:${(message as ToolResultMessage).toolCallId}:${ts}`;
	if (message.role === "assistant") {
		const am = message as AssistantMessage;
		return `assistant:${ts}:${am.responseId ?? ""}:${am.content.length}`;
	}
	const extra =
		message.role === "custom"
			? `${String(m.customType ?? "")}:${JSON.stringify(m.content ?? "")}`
			: message.role === "bashExecution"
				? String(m.command ?? "")
				: JSON.stringify(m.content ?? "");
	return `${message.role}:${ts}:${sha256(extra).slice(0, 12)}`;
}

export function detectImageMime(buf: Buffer): string | null {
	if (buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return "image/png";
	if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return "image/jpeg";
	if (buf.length >= 6 && /^GIF8[79]a/.test(buf.subarray(0, 6).toString("ascii"))) return "image/gif";
	if (buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP") {
		return "image/webp";
	}
	return null;
}

function parseDataUrl(url: string): { mimeType: string; data: string } | null {
	const match = /^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/s.exec(url.trim());
	return match ? { mimeType: match[1]!, data: match[2]!.replace(/\s+/g, "") } : null;
}

function normalizeImageBlock(part: Record<string, unknown>, cwd: string, maxBytes: number): ImageContent {
	if (typeof part.path === "string" && part.path.trim()) {
		const rawPath = part.path.trim().replace(/^@/, "");
		const fullPath = isAbsolute(rawPath) ? rawPath : resolve(cwd, rawPath);
		if (!existsSync(fullPath)) throw new Error(`image not found: ${fullPath}`);
		const buf = readFileSync(fullPath);
		if (buf.length > maxBytes) throw new Error(`image exceeds ${maxBytes} bytes: ${fullPath}`);
		const mimeType = detectImageMime(buf);
		if (!mimeType) throw new Error(`unsupported image format: ${fullPath}`);
		return { type: "image", mimeType, data: buf.toString("base64") };
	}

	const src = isObj(part.source) ? part.source : part;
	if (typeof src.data === "string" && src.data.length > 0) {
		const raw = src.data.trim();
		const fromUrl = raw.startsWith("data:") ? parseDataUrl(raw) : null;
		const data = fromUrl ? fromUrl.data : raw.replace(/\s+/g, "");
		const mimeType =
			(typeof src.mimeType === "string" && src.mimeType) ||
			(typeof src.mime_type === "string" && src.mime_type) ||
			(typeof src.media_type === "string" && src.media_type) ||
			fromUrl?.mimeType ||
			detectImageMime(Buffer.from(data.slice(0, 64), "base64")) ||
			"image/png";
		return { type: "image", mimeType, data };
	}

	const urlField = part.image_url;
	const urlStr = typeof urlField === "string" ? urlField : isObj(urlField) && typeof urlField.url === "string" ? urlField.url : null;
	const parsed = urlStr ? parseDataUrl(urlStr) : null;
	if (parsed) return { type: "image", ...parsed };

	throw new Error("invalid image block: provide path or base64 data");
}

function normalizeTextOrImage(raw: unknown, requireArray: boolean, cwd: string, maxBytes: number): string | Array<TextContent | ImageContent> {
	if (!Array.isArray(raw)) {
		const text = typeof raw === "string" ? raw : raw == null ? "" : String(raw);
		return requireArray ? [{ type: "text", text }] : text;
	}
	const blocks: Array<TextContent | ImageContent> = [];
	for (const item of raw) {
		if (typeof item === "string") {
			blocks.push({ type: "text", text: item });
		} else if (isObj(item)) {
			if (item.type === "image" || item.type === "input_image" || item.type === "image_url") {
				blocks.push(normalizeImageBlock(item, cwd, maxBytes));
			} else if (typeof item.text === "string" && (!item.type || item.type === "text" || item.type === "input_text" || item.type === "output_text")) {
				blocks.push({ type: "text", text: item.text, ...(typeof item.textSignature === "string" ? { textSignature: item.textSignature } : {}) });
			}
		}
	}
	return !requireArray && blocks.length === 1 && blocks[0]?.type === "text" && !blocks[0].textSignature ? blocks[0].text : blocks;
}

function normalizeAssistantContent(raw: unknown): Array<TextContent | ThinkingContent | ToolCall> {
	if (!Array.isArray(raw)) return [{ type: "text", text: typeof raw === "string" ? raw : raw == null ? "" : String(raw) }];
	const blocks: Array<TextContent | ThinkingContent | ToolCall> = [];
	for (const item of raw) {
		if (typeof item === "string") {
			blocks.push({ type: "text", text: item });
		} else if (isObj(item)) {
			if (item.type === "toolCall" && typeof item.id === "string" && typeof item.name === "string") {
				blocks.push({
					type: "toolCall",
					id: item.id,
					name: item.name,
					arguments: isObj(item.arguments) ? (item.arguments as ToolCall["arguments"]) : {},
					...(typeof item.thoughtSignature === "string" ? { thoughtSignature: item.thoughtSignature } : {}),
					...(typeof item.namespace === "string" ? { namespace: item.namespace } : {}),
				});
			} else if (item.type === "thinking" && typeof item.thinking === "string") {
				blocks.push({
					type: "thinking",
					thinking: item.thinking,
					...(typeof item.thinkingSignature === "string" ? { thinkingSignature: item.thinkingSignature } : {}),
					...(typeof item.redacted === "boolean" ? { redacted: item.redacted } : {}),
				});
			} else if (typeof item.text === "string" && (!item.type || item.type === "text" || item.type === "output_text")) {
				blocks.push({ type: "text", text: item.text, ...(typeof item.textSignature === "string" ? { textSignature: item.textSignature } : {}) });
			}
		}
	}
	return blocks;
}

function unwrapSingleText(content: unknown): unknown {
	return Array.isArray(content) && content.length === 1 && isObj(content[0]) && content[0].type === "text" && typeof content[0].text === "string" && !content[0].textSignature
		? content[0].text
		: content;
}

export function measureTextAndImages(messages: AgentMessage[]): { chars: number; images: number } {
	let images = 0;
	const stripped = messages.map((msg) => {
		const c = (msg as { content?: unknown }).content;
		if (!Array.isArray(c)) return msg;
		return {
			...msg,
			content: c.map((p) => (isObj(p) && p.type === "image" ? ((images += 1), { type: "image" }) : p)),
		};
	});
	return { chars: JSON.stringify(stripped).length, images };
}

export function coalesceConsecutiveUserMessages(messages: AgentMessage[]): AgentMessage[] {
	const out: AgentMessage[] = [];
	for (const msg of messages) {
		const prev = out[out.length - 1];
		if (prev?.role === "user" && msg.role === "user") {
			const a = prev as UserMessage;
			const b = msg as UserMessage;
			if (typeof a.content === "string" && typeof b.content === "string") {
				a.content = `${a.content}\n\n${b.content}`;
			} else {
				const left = typeof a.content === "string" ? [{ type: "text" as const, text: a.content }] : a.content;
				const right = typeof b.content === "string" ? [{ type: "text" as const, text: b.content }] : b.content;
				a.content = [...left, ...right];
			}
			a.timestamp = b.timestamp;
			continue;
		}
		out.push(msg);
	}
	return out;
}

/**
 * Resolve [start, end] entry IDs onto chronological indices in `active`, and
 * (unless `preserveExact` is set) expand boundaries so toolCall/toolResult groups
 * are never split across a patch boundary.
 */
export function resolveSnappedSpan(
	active: ActiveEntry[],
	start: number,
	end: number,
	opts?: { preserveExact?: boolean },
): SnappedSpan | null {
	let firstIdx = -1;
	let lastIdx = -1;
	const exactStart = active.findIndex((e) => e.id === start);
	const exactEnd = active.findIndex((e) => e.id === end);
	if (exactStart >= 0 && exactEnd >= 0) {
		firstIdx = Math.min(exactStart, exactEnd);
		lastIdx = Math.max(exactStart, exactEnd);
	} else {
		const lo = Math.min(start, end);
		const hi = Math.max(start, end);
		for (let i = 0; i < active.length; i++) {
			const id = active[i]!.id;
			if (id >= lo && id <= hi) {
				if (firstIdx === -1) firstIdx = i;
				lastIdx = i;
			}
		}
		if (exactStart >= 0) {
			firstIdx = firstIdx === -1 ? exactStart : Math.min(firstIdx, exactStart);
			lastIdx = Math.max(lastIdx, exactStart);
		} else if (lo === 0 && active.length > 0 && lastIdx >= 0) {
			// If #0 was replaced earlier by a higher-ID summary sitting at active[0], [0, end] still starts at index 0.
			firstIdx = 0;
		}
		if (exactEnd >= 0) {
			firstIdx = firstIdx === -1 ? exactEnd : Math.min(firstIdx, exactEnd);
			lastIdx = Math.max(lastIdx, exactEnd);
		}
	}
	if (firstIdx === -1 || lastIdx === -1) return null;

	if (!opts?.preserveExact) {
		while (firstIdx > 0 && active[firstIdx]!.message.role === "toolResult") {
			firstIdx -= 1;
		}
		const lastMsg = active[lastIdx]!.message;
		const lastHasToolCall =
			lastMsg.role === "assistant" &&
			(lastMsg as AssistantMessage).content.some((b) => b.type === "toolCall");
		if (lastHasToolCall || lastMsg.role === "toolResult") {
			while (lastIdx + 1 < active.length && active[lastIdx + 1]!.message.role === "toolResult") {
				lastIdx += 1;
			}
		}
	}

	return {
		firstIdx,
		lastIdx,
		snappedStart: active[firstIdx]!.id,
		snappedEnd: active[lastIdx]!.id,
	};
}

export function validateToolPairing(entries: ActiveEntry[]): string | null {
	const pending = new Map<string, number>();
	for (const entry of entries) {
		const msg = entry.message;
		if (msg.role === "toolResult") {
			const tr = msg as ToolResultMessage;
			if (!pending.has(tr.toolCallId)) return `orphaned toolResult ${tr.toolCallId} in id ${entry.id}`;
			pending.delete(tr.toolCallId);
			continue;
		}
		if (pending.size > 0) {
			const [callId, ownerId] = pending.entries().next().value as [string, number];
			return `unpaired toolCall ${callId} in id ${ownerId}`;
		}
		if (msg.role === "assistant") {
			for (const block of (msg as AssistantMessage).content) {
				if (block.type === "toolCall") pending.set(block.id, entry.id);
			}
		}
	}
	if (pending.size > 0) {
		const [callId, ownerId] = pending.entries().next().value as [string, number];
		return `unpaired toolCall ${callId} in id ${ownerId}`;
	}
	return null;
}

function serializeRecord(rec: TranscriptLogRecord): string {
	const pickFields = (f: MessageFields) => ({
		...(f.role !== undefined ? { role: f.role } : {}),
		...(f.toolCallId !== undefined ? { toolCallId: f.toolCallId } : {}),
		...(f.toolName !== undefined ? { toolName: f.toolName } : {}),
		content: f.content,
		...(f.isError ? { isError: true } : {}),
	});
	if (rec.kind === "message") return JSON.stringify({ id: rec.id, ...pickFields(rec) });
	const obj: Record<string, unknown> = { id: rec.id, replaces: [rec.start, rec.end] };
	if (rec.replacements.length === 1) Object.assign(obj, pickFields(rec.replacements[0]!));
	else if (rec.replacements.length > 1) obj.items = rec.replacements;
	return JSON.stringify(obj);
}

export function decomposeMessage(id: number, message: AgentMessage): { record: TranscriptMessageRecord; sidecar: StoredSidecar } {
	const raw = message as unknown as Record<string, unknown>;
	const ts = typeof raw.timestamp === "number" ? raw.timestamp : Date.now();

	if (message.role === "assistant") {
		const signatures: Record<number, Record<string, unknown>> = {};
		const compactContent = (message as AssistantMessage).content.map((block, i) => {
			if (block.type === "thinking") {
				if (block.thinkingSignature || block.redacted !== undefined) {
					signatures[i] = {
						...(block.thinkingSignature ? { thinkingSignature: block.thinkingSignature } : {}),
						...(block.redacted !== undefined ? { redacted: block.redacted } : {}),
					};
				}
				return { type: "thinking", thinking: block.thinking };
			}
			if (block.type === "toolCall") {
				if (block.thoughtSignature) signatures[i] = { thoughtSignature: block.thoughtSignature };
				return { type: "toolCall", id: block.id, name: block.name, arguments: block.arguments, ...(block.namespace ? { namespace: block.namespace } : {}) };
			}
			if (block.textSignature) signatures[i] = { textSignature: block.textSignature };
			return { type: "text", text: block.text };
		});
		const { role: _r, content: _c, ...meta } = raw;
		return {
			record: { kind: "message", id, role: "assistant", content: compactContent },
			sidecar: { role: "assistant", meta: { ...meta, timestamp: ts }, ...(Object.keys(signatures).length ? { signatures } : {}) },
		};
	}

	if (message.role === "toolResult") {
		const tr = message as ToolResultMessage;
		return {
			record: {
				kind: "message",
				id,
				role: "toolResult",
				toolCallId: tr.toolCallId,
				toolName: tr.toolName,
				content: unwrapSingleText(tr.content),
				...(tr.isError ? { isError: true } : {}),
			},
			sidecar: { role: "toolResult", meta: { timestamp: ts } },
		};
	}

	if (message.role === "bashExecution") {
		const bm = raw as { command?: string; output?: string; exitCode?: number };
		const text = `Ran \`${bm.command ?? ""}\`\n${bm.output ?? ""}${bm.exitCode !== undefined ? `\n[exit ${bm.exitCode}]` : ""}`;
		return { record: { kind: "message", id, role: "user", content: text }, sidecar: { role: "user", meta: { timestamp: ts } } };
	}

	if (message.role === "compactionSummary" || message.role === "branchSummary") {
		const { role: _r, summary, ...meta } = raw;
		return {
			record: { kind: "message", id, role: "user", content: typeof summary === "string" ? summary : "" },
			sidecar: { role: message.role, meta: { ...meta, timestamp: ts } },
		};
	}

	if (message.role === "custom") {
		const { role: _r, content, ...meta } = raw;
		return {
			record: { kind: "message", id, role: "user", content: unwrapSingleText(content) },
			sidecar: { role: "custom", meta: { ...meta, timestamp: ts } },
		};
	}

	return {
		record: { kind: "message", id, role: "user", content: "content" in raw ? unwrapSingleText(raw.content) : JSON.stringify(message) },
		sidecar: { role: "user", meta: { timestamp: ts } },
	};
}

function rehydrateMessage(
	record: TranscriptMessageRecord,
	sidecar: StoredSidecar | undefined,
	activeModel: Model<any> | undefined,
	cwd: string,
	maxBytes: number,
): AgentMessage {
	const ts = typeof sidecar?.meta.timestamp === "number" ? sidecar.meta.timestamp : Date.now();

	if (record.role === "user" && sidecar) {
		if (sidecar.role === "custom") {
			return { customType: "sawtooth-note", display: false, ...sidecar.meta, role: "custom", content: normalizeTextOrImage(record.content, false, cwd, maxBytes), timestamp: ts } as AgentMessage;
		}
		if ((sidecar.role === "compactionSummary" || sidecar.role === "branchSummary") && typeof record.content === "string") {
			return { ...sidecar.meta, role: sidecar.role, summary: record.content, timestamp: ts } as AgentMessage;
		}
	}

	if (record.role === "assistant") {
		const content = normalizeAssistantContent(record.content);
		for (const [idx, props] of Object.entries(sidecar?.signatures ?? {})) {
			const target = content[Number(idx)] as unknown as Record<string, unknown> | undefined;
			if (!target) continue;
			for (const [k, v] of Object.entries(props)) if (target[k] === undefined) target[k] = v;
		}
		return {
			api: activeModel?.api ?? "openai-responses",
			provider: activeModel?.provider ?? "openai",
			model: activeModel?.id ?? "unknown",
			usage: EMPTY_USAGE,
			stopReason: content.some((b) => b.type === "toolCall") ? "toolUse" : "stop",
			...sidecar?.meta,
			role: "assistant",
			content,
			timestamp: ts,
		} as AssistantMessage;
	}

	if (record.role === "toolResult" || record.role === "tool") {
		return {
			role: "toolResult",
			toolCallId: record.toolCallId ?? "",
			toolName: record.toolName ?? "bash",
			content: normalizeTextOrImage(record.content, true, cwd, maxBytes) as Array<TextContent | ImageContent>,
			isError: Boolean(record.isError),
			timestamp: ts,
		} as ToolResultMessage;
	}

	return { role: "user", content: normalizeTextOrImage(record.content, false, cwd, maxBytes), timestamp: ts } as UserMessage;
}

function extractMessageFields(obj: Record<string, unknown>, defaultRole?: string): MessageFields {
	return {
		...(typeof obj.role === "string" ? { role: obj.role } : defaultRole ? { role: defaultRole } : {}),
		content: obj.content ?? "",
		...(typeof obj.toolCallId === "string" ? { toolCallId: obj.toolCallId } : {}),
		...(typeof obj.toolName === "string" ? { toolName: obj.toolName } : {}),
		...(obj.isError === true ? { isError: true } : {}),
	};
}

function parseRawObject(raw: unknown, fallbackId: number): TranscriptLogRecord {
	if (!isObj(raw)) throw new Error("each entry must be a JSON object");
	const id = typeof raw.id === "number" && Number.isInteger(raw.id) && raw.id >= 0 ? raw.id : fallbackId;

	if (raw.replaces !== undefined) {
		const rep = raw.replaces;
		const validNum = (n: unknown): n is number => typeof n === "number" && Number.isInteger(n) && n >= 0;
		let start: number;
		let end: number;
		if (validNum(rep)) {
			start = end = rep;
		} else if (Array.isArray(rep) && rep.length === 2 && validNum(rep[0]) && validNum(rep[1])) {
			[start, end] = rep;
		} else {
			throw new Error("replaces must be [start, end] of non-negative integer entry IDs");
		}

		const replacements: MessageFields[] = [];
		const list = Array.isArray(raw.items) ? raw.items : Array.isArray(raw.messages) ? raw.messages : null;
		if (list) {
			for (const item of list) {
				if (!isObj(item)) throw new Error("each replacement in items must be a JSON object");
				replacements.push(extractMessageFields(item, "user"));
			}
		} else if (raw.drop !== true && raw.content !== undefined && raw.content !== null && raw.content !== "") {
			replacements.push(extractMessageFields(raw));
		}
		return { kind: "patch", id, start, end, replacements };
	}

	return { kind: "message", id, ...extractMessageFields(raw, "user"), role: typeof raw.role === "string" ? raw.role : "user" };
}

/** True when a legacy v1 session directory already has persisted shadow edits in .state/state.json. */
export function hasLegacyShadowEdits(sessionDir: string): boolean {
	const statePath = join(sessionDir, ".state", "state.json");
	if (!existsSync(statePath)) return false;
	try {
		const parsed = JSON.parse(readFileSync(statePath, "utf8")) as { meta?: { transcriptEdits?: number } };
		return typeof parsed.meta?.transcriptEdits === "number" && parsed.meta.transcriptEdits > 0;
	} catch {
		return false;
	}
}

export function attachTrailerToToolResult(tr: ToolResultMessage, trailer: string): ToolResultMessage {
	const blocks = [...tr.content];
	const last = blocks[blocks.length - 1];
	if (last?.type === "text" && !last.textSignature) {
		blocks[blocks.length - 1] = { type: "text", text: last.text ? `${last.text}\n${trailer}` : trailer };
	} else {
		blocks.push({ type: "text", text: trailer });
	}
	return { ...tr, content: blocks };
}

export class TranscriptManager {
	public readonly sessionDir: string;
	public readonly transcriptPath: string;
	public meta: SawtoothMeta;

	private readonly statePath: string;
	private readonly lastGoodPath: string;
	private cwd: string;
	private imageMaxBytes: number;
	private records: TranscriptLogRecord[] = [];
	private sidecars: Record<number, StoredSidecar> = {};
	private absorbedKeys = new Set<string>();
	private sourceFirstKey: string | null = null;
	private savedSize = 0;
	private savedPrefixSha = sha256("");
	private pendingNotes: string[] = [];

	constructor(options: { sessionDir: string; cwd: string; contextWindow?: number | null; imageMaxBytes?: number }) {
		this.sessionDir = options.sessionDir;
		this.transcriptPath = join(this.sessionDir, "transcript.jsonl");
		const stateDir = join(this.sessionDir, ".state");
		this.statePath = join(stateDir, "state.json");
		this.lastGoodPath = join(stateDir, "last_good.json");
		this.cwd = options.cwd;
		this.imageMaxBytes = options.imageMaxBytes ?? IMAGE_MAX_BYTES;
		this.meta = createInitialMeta(options.contextWindow ?? null);
		mkdirSync(stateDir, { recursive: true });
	}

	public configure(options: { cwd?: string; contextWindow?: number | null }): void {
		if (options.cwd) this.cwd = options.cwd;
		if (options.contextWindow && options.contextWindow > 0) this.meta.contextWindow = options.contextWindow;
	}

	public queueNote(note: string): void {
		if (note.trim()) this.pendingNotes.push(note);
	}

	public loadExistingState(activeModel?: Model<any>): boolean {
		if (!existsSync(this.statePath)) return false;
		try {
			const state = JSON.parse(readFileSync(this.statePath, "utf8")) as Partial<PersistedState>;
			if (state.meta) this.meta = { ...this.meta, ...state.meta };
			this.sidecars = state.sidecars ?? {};
			this.absorbedKeys = new Set(state.absorbedKeys ?? []);
			this.sourceFirstKey = state.sourceFirstKey ?? null;
		} catch {
			return false;
		}
		if (!existsSync(this.transcriptPath)) return true;
		const raw = readFileSync(this.transcriptPath);
		try {
			this.records = this.parseBuffer(raw);
			this.savedSize = raw.length;
			this.savedPrefixSha = sha256(raw);
			const maxId = this.records.reduce((a, r) => Math.max(a, r.id), -1);
			if (this.meta.nextEntryId <= maxId) this.meta.nextEntryId = maxId + 1;
			this.materialize(this.records, activeModel);
			return true;
		} catch {
			return this.revertToLastGood("corrupted transcript.jsonl on resume", activeModel) !== null;
		}
	}

	public saveState(): void {
		const state: PersistedState = {
			meta: this.meta,
			sidecars: this.sidecars,
			absorbedKeys: Array.from(this.absorbedKeys),
			sourceFirstKey: this.sourceFirstKey,
		};
		atomicWrite(this.statePath, `${JSON.stringify(state)}\n`);
	}

	public markAccepted(): void {
		this.meta.editedPending = false;
		const snap: LastGoodSnapshot = { records: this.records, sidecars: this.sidecars, nextEntryId: this.meta.nextEntryId };
		atomicWrite(this.lastGoodPath, `${JSON.stringify(snap)}\n`);
	}

	public appendMessages(messages: AgentMessage[], markAbsorbed = true): TranscriptMessageRecord[] {
		if (messages.length === 0) return [];
		const appended: TranscriptMessageRecord[] = [];
		const lines: string[] = [];
		for (const msg of messages) {
			if (markAbsorbed) this.absorbedKeys.add(getMessageIdentityKey(msg));
			const id = this.meta.nextEntryId++;
			const { record, sidecar } = decomposeMessage(id, msg);
			this.records.push(record);
			this.sidecars[id] = sidecar;
			appended.push(record);
			lines.push(serializeRecord(record));
		}
		this.appendLines(lines);
		return appended;
	}

	/** Append a completed turn, attaching queued notes + meter onto the last toolResult when present. */
	public appendTurn(assistant: AssistantMessage, toolResults: ToolResultMessage[], statusLine?: string): void {
		const trailer = this.drainNotes(statusLine);
		if (toolResults.length > 0) {
			const batch: AgentMessage[] = [assistant, ...toolResults];
			if (trailer) batch[batch.length - 1] = attachTrailerToToolResult(toolResults[toolResults.length - 1]!, trailer);
			this.appendMessages(batch, true);
			return;
		}
		this.appendMessages([assistant], true);
		if (trailer) this.appendMessages([{ role: "user", content: trailer, timestamp: Date.now() }], false);
	}

	public flushNotes(statusLine?: string): boolean {
		const trailer = this.drainNotes(statusLine);
		if (!trailer) return false;
		this.appendMessages([{ role: "user", content: trailer, timestamp: Date.now() }], false);
		return true;
	}

	public markSourceMessageSkipped(message: AgentMessage): void {
		this.absorbedKeys.add(getMessageIdentityKey(message));
	}

	public syncWithSourceMessages(sourceMessages: AgentMessage[]): { resynced: boolean; added: number } {
		const firstKey = sourceMessages.length > 0 ? getMessageIdentityKey(sourceMessages[0]!) : null;
		const branchChanged =
			this.meta.sourceWatermark > sourceMessages.length ||
			(this.sourceFirstKey !== null && firstKey !== null && firstKey !== this.sourceFirstKey) ||
			(this.meta.sourceWatermark > 0 && sourceMessages.length === 0);

		if (branchChanged) {
			this.resetFromMessages(sourceMessages);
			return { resynced: true, added: sourceMessages.length };
		}
		if (this.sourceFirstKey === null && firstKey !== null) this.sourceFirstKey = firstKey;

		const delta: AgentMessage[] = [];
		for (let i = this.meta.sourceWatermark; i < sourceMessages.length; i++) {
			const msg = sourceMessages[i]!;
			if (!isExcludedBash(msg) && !this.absorbedKeys.has(getMessageIdentityKey(msg))) delta.push(msg);
		}
		if (delta.length > 0) this.appendMessages(delta, true);
		this.meta.sourceWatermark = sourceMessages.length;
		if (!existsSync(this.transcriptPath)) this.rewriteDisk();
		return { resynced: false, added: delta.length };
	}

	public resetFromMessages(sourceMessages: AgentMessage[]): void {
		this.records = [];
		this.sidecars = {};
		this.absorbedKeys.clear();
		this.pendingNotes = [];
		this.meta.nextEntryId = 0;
		this.meta.editedPending = false;
		this.meta.contextEstimate = null;
		this.meta.lastEditDeltaPercent = null;
		this.sourceFirstKey = sourceMessages.length > 0 ? getMessageIdentityKey(sourceMessages[0]!) : null;

		for (const msg of sourceMessages) {
			this.absorbedKeys.add(getMessageIdentityKey(msg));
			if (isExcludedBash(msg)) continue;
			const id = this.meta.nextEntryId++;
			const { record, sidecar } = decomposeMessage(id, msg);
			this.records.push(record);
			this.sidecars[id] = sidecar;
		}
		this.meta.sourceWatermark = sourceMessages.length;
		this.rewriteDisk();
		this.markAccepted();
		this.saveState();
	}

	public detectAndApplyEdits(activeModel?: Model<any>): EditCheckResult {
		if (!existsSync(this.transcriptPath)) return { changed: false };
		const fileBuf = readFileSync(this.transcriptPath);
		if (fileBuf.length === this.savedSize && sha256(fileBuf) === this.savedPrefixSha) return { changed: false };

		const beforeActive = this.materialize(this.records, activeModel);
		const isAppendOnly = fileBuf.length > this.savedSize && sha256(fileBuf.subarray(0, this.savedSize)) === this.savedPrefixSha;

		try {
			let candidate: TranscriptLogRecord[];
			let appends: TranscriptLogRecord[] | null = null;
			let nextId = Math.max(this.meta.nextEntryId, this.records.reduce((a, r) => Math.max(a, r.id), -1) + 1);

			if (isAppendOnly) {
				const rawLines = fileBuf.subarray(this.savedSize).toString("utf8").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
				if (rawLines.length === 0) {
					this.savedSize = fileBuf.length;
					this.savedPrefixSha = sha256(fileBuf);
					return { changed: false };
				}
				appends = rawLines.map((line, i) => {
					const rec = parseRawObject(this.parseJsonLine(line, `appended line ${i + 1}`), nextId);
					if (rec.id < nextId || this.records.some((r) => r.id === rec.id)) rec.id = nextId;
					nextId = Math.max(nextId, rec.id + 1);
					return rec;
				});
				candidate = [...this.records, ...appends];
			} else {
				candidate = this.parseBuffer(fileBuf);
				nextId = Math.max(nextId, candidate.reduce((a, r) => Math.max(a, r.id), -1) + 1);
			}

			const afterActive = this.materialize(candidate, activeModel, true);
			const pairingErr = validateToolPairing(afterActive);
			if (pairingErr) throw new Error(pairingErr);

			this.records = candidate;
			this.meta.nextEntryId = nextId;
			this.meta.editedPending = true;
			this.meta.transcriptEdits += 1;

			if (appends) {
				truncateSync(this.transcriptPath, this.savedSize);
				this.appendLines(appends.map(serializeRecord));
			} else {
				this.savedSize = fileBuf.length;
				this.savedPrefixSha = sha256(fileBuf);
			}

			const b = measureTextAndImages(beforeActive.map((e) => e.message));
			const a = measureTextAndImages(afterActive.map((e) => e.message));
			const tokensBefore = this.meta.contextEstimate ?? (this.meta.lastContextTokens || null);
			const tokensAfterEst =
				tokensBefore && b.chars
					? Math.round((Math.max(tokensBefore - b.images * IMAGE_TOKENS_EST, 0) * a.chars) / b.chars + a.images * IMAGE_TOKENS_EST)
					: null;
			this.meta.contextEstimate = tokensAfterEst;
			this.meta.lastEditDeltaPercent =
				tokensBefore && tokensAfterEst !== null && tokensBefore > 0
					? Math.round(((tokensAfterEst - tokensBefore) / tokensBefore) * 100)
					: null;

			const ranges = (appends ?? candidate)
				.filter((r): r is TranscriptPatchRecord => r.kind === "patch")
				.map((p): [number, number] => [p.start, p.end]);
			const addedImages = Math.max(0, a.images - b.images);
			const rangeDesc = ranges.length ? ` [${ranges.map(([s, e]) => `${s}..${e}`).join(",")}]` : "";
			const tokDesc = tokensBefore && tokensAfterEst !== null ? ` (~${formatCompactTokens(tokensBefore)}->~${formatCompactTokens(tokensAfterEst)})` : "";
			this.queueNote(`[m] edit${rangeDesc}: ${beforeActive.length}->${afterActive.length}${tokDesc}${addedImages ? ` +${addedImages}img` : ""}`);

			return {
				changed: true,
				applied: { mode: appends ? "append" : "rewrite", ranges, itemsBefore: beforeActive.length, itemsAfter: afterActive.length, tokensBefore, tokensAfterEst, addedImages },
			};
		} catch (err) {
			const reason = err instanceof Error ? err.message : String(err);
			try {
				if (isAppendOnly) truncateSync(this.transcriptPath, this.savedSize);
				else this.rewriteDisk();
			} catch {
				this.rewriteDisk();
			}
			const errorNote = `[m] edit rejected (${reason}); kept previous`;
			this.queueNote(errorNote);
			return { changed: false, errorNote };
		}
	}

	public revertToLastGood(reason: string, activeModel?: Model<any>): TranscriptRevertEvent | null {
		if (!existsSync(this.lastGoodPath)) return null;
		try {
			const snap = JSON.parse(readFileSync(this.lastGoodPath, "utf8")) as LastGoodSnapshot;
			this.records = snap.records;
			this.sidecars = snap.sidecars ?? {};
			this.meta.nextEntryId = snap.nextEntryId;
			this.meta.editedPending = false;
			this.meta.contextEstimate = null;
			this.meta.lastEditDeltaPercent = null;
			this.meta.transcriptReverts += 1;
			this.rewriteDisk();
			const active = this.materialize(this.records, activeModel);
			this.queueNote(`[m] reverted (${active.length} items): ${reason.slice(0, 200)}`);
			this.saveState();
			return { reason, itemsRestored: active.length };
		} catch {
			return null;
		}
	}

	public getActiveEntries(activeModel?: Model<any>): ActiveEntry[] {
		return this.materialize(this.records, activeModel);
	}

	public getActiveMessages(activeModel?: Model<any>): AgentMessage[] {
		return coalesceConsecutiveUserMessages(this.materialize(this.records, activeModel).map((e) => structuredClone(e.message)));
	}

	public getLogRecordCount(): number {
		return this.records.length;
	}

	/**
	 * Validate one or more non-overlapping surgical compaction edits, auto-snap each
	 * to atomic tool-turn boundaries, check shrink budget, verify combined tool pairing,
	 * and atomically append the patch records to transcript.jsonl for next-turn adoption.
	 */
	public stageCompactionPatches(
		inputs: CompactionPatchInput[],
		activeModel?: Model<any>,
	): StageCompactionBatchResult {
		if (inputs.length === 0) {
			throw new Error("compact_context requires replaces or a non-empty edits array");
		}
		const currentRecords = existsSync(this.transcriptPath)
			? this.parseBuffer(readFileSync(this.transcriptPath))
			: [...this.records];
		const active = this.materialize(currentRecords, activeModel);

		const resolved = inputs.map((input) => {
			let trimmed = input.summary?.trim();
			const singleIdx = input.start === input.end ? active.findIndex((e) => e.id === input.start) : -1;
			const singleEntry = singleIdx >= 0 ? active[singleIdx]! : null;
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
			const inPlaceToolTrim = singleIdx >= 0 && active[singleIdx]!.record.role === "toolResult" && hasSummary;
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
			return { input, trimmed, hasSummary, inPlaceToolTrim, span, charsBefore, charsAfter };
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

		// Apply back-to-front so earlier active entry indices/IDs are undisturbed by later patches.
		let nextId = Math.max(
			this.meta.nextEntryId,
			currentRecords.reduce((a, r) => Math.max(a, r.id), -1) + 1,
		);
		const patchObjects: Array<Record<string, unknown>> = [];
		const candidatePatches: TranscriptLogRecord[] = [];
		for (const item of [...sortedAsc].reverse()) {
			const sStart = item.span.snappedStart;
			const sEnd = item.span.snappedEnd;
			const patchObj: Record<string, unknown> = {
				replaces: [sStart, sEnd],
			};
			if (item.hasSummary) {
				if (!item.inPlaceToolTrim) patchObj.role = "user";
				const rawText = item.trimmed!;
				const alreadyAnchored =
					rawText.includes("recall:") || rawText.includes(`#${sStart}`);
				const archiveTag = alreadyAnchored
					? ""
					: sStart === sEnd
						? `\n[raw #${sStart} archived — recall via compact_context({recall:[${sStart},${sEnd}]})]`
						: `\n[raw #${sStart}..#${sEnd} archived — recall via compact_context({recall:[${sStart},${sEnd}]})]`;
				patchObj.content = `${rawText}${archiveTag}`;
			}
			patchObjects.push(patchObj);
			candidatePatches.push(parseRawObject(patchObj, nextId++));
		}

		const afterActive = this.materialize([...currentRecords, ...candidatePatches], activeModel, true);
		const pairingErr = validateToolPairing(afterActive);
		if (pairingErr) throw new Error(pairingErr);

		const payload = `${patchObjects.map((p) => JSON.stringify(p)).join("\n")}\n`;
		if (existsSync(this.transcriptPath)) appendFileSync(this.transcriptPath, payload, "utf8");
		else writeFileSync(this.transcriptPath, payload, "utf8");

		const totalBefore = sortedAsc.reduce((s, x) => s + x.charsBefore, 0);
		const totalAfter = sortedAsc.reduce((s, x) => s + x.charsAfter, 0);

		return {
			edits: sortedAsc.map((x) => ({
				requestedRange: [x.input.start, x.input.end],
				appliedRange: [x.span.snappedStart, x.span.snappedEnd],
				inPlaceToolTrim: x.inPlaceToolTrim,
				charsBefore: x.charsBefore,
				charsAfter: x.charsAfter,
			})),
			entriesBefore: active.length,
			entriesAfter: afterActive.length,
			charsBefore: totalBefore,
			charsAfter: totalAfter,
		};
	}

	/**
	 * Track per-entry recall counts (access-frequency signal, cf. TokenPilot's
	 * ingestion gate: content recalled >=2x is "pinned" — folds must preserve it).
	 * Pruned to the top 200 counts once past 400 tracked entries.
	 */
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
	}

	/** Entry IDs recalled >= minCount times ("pinned": folds must preserve them). */
	public pinnedEntryIds(minCount = 2): number[] {
		const counts = this.meta.recallCounts;
		if (!counts) return [];
		return Object.entries(counts)
			.filter(([, c]) => c >= minCount)
			.map(([k]) => Number(k))
			.sort((a, b) => a - b);
	}

	/**
	 * Losslessly recall original raw message records from the append-only transcript.jsonl
	 * log by entry ID span [startId, endId], even after arbitrary rounds of compaction.
	 * Optional `grep` filters matching lines (±1 context line); `maxChars` bounds output.
	 */
	public recallEntries(
		startId: number,
		endId: number,
		opts?: RecallEntriesOptions,
	): RecallEntriesResult {
		const lo = Math.min(startId, endId);
		const hi = Math.max(startId, endId);
		const maxChars = Math.min(32_000, Math.max(500, Math.round(opts?.maxChars ?? 8_000)));
		const currentRecords = existsSync(this.transcriptPath)
			? this.parseBuffer(readFileSync(this.transcriptPath))
			: [...this.records];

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
		for (const rec of currentRecords) {
			if (rec.kind !== "message" || rec.id < lo || rec.id > hi) continue;
			const rawContent =
				typeof rec.content === "string"
					? rec.content
					: Array.isArray(rec.content)
						? rec.content
								.map((b) => {
									if (typeof b === "string") return b;
									if (isObj(b)) {
										if (typeof b.text === "string") return b.text;
										if (b.type === "toolCall") {
											return `[toolCall ${String(b.name ?? "")}(${JSON.stringify(b.arguments ?? b.input ?? {}).slice(0, 400)})]`;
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

			matchedIds.push(rec.id);
			const roleTag = rec.toolName ? `${rec.role}:${rec.toolName}` : rec.role;
			blocks.push(`=== #${rec.id} [${roleTag}] ===\n${body}`);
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
		const sliced = joined.slice(0, maxChars);
		return {
			range: [lo, hi],
			matchedIds,
			truncated: true,
			text: `${sliced}\n... [truncated at ${maxChars} of ${joined.length} chars across ${matchedIds.length} entries; narrow recall:[start,end] or pass grep:"..."]`,
		};
	}

	/**
	 * Single-span wrapper over stageCompactionPatches.
	 */
	public stageCompactionPatch(
		input: CompactionPatchInput,
		activeModel?: Model<any>,
	): StageCompactionResult {
		const res = this.stageCompactionPatches([input], activeModel);
		const only = res.edits[0]!;
		return {
			requestedRange: only.requestedRange,
			appliedRange: only.appliedRange,
			inPlaceToolTrim: only.inPlaceToolTrim,
			entriesBefore: res.entriesBefore,
			entriesAfter: res.entriesAfter,
			charsBefore: res.charsBefore,
			charsAfter: res.charsAfter,
		};
	}

	private drainNotes(statusLine?: string): string {
		const notes = [...this.pendingNotes];
		this.pendingNotes = [];
		if (statusLine?.trim()) notes.push(statusLine);
		return notes.join("\n");
	}

	private parseJsonLine(line: string, label: string): unknown {
		try {
			return JSON.parse(line);
		} catch (err) {
			throw new Error(`${label} invalid JSON (${err instanceof Error ? err.message : String(err)})`);
		}
	}

	private parseBuffer(buf: Buffer): TranscriptLogRecord[] {
		const text = buf.toString("utf8").trim();
		if (!text) return [];
		if (text.startsWith("[") || (text.startsWith("{") && text.includes("\n"))) {
			try {
				const whole = JSON.parse(text) as unknown;
				const list = Array.isArray(whole) ? whole : isObj(whole) && Array.isArray(whole.items) ? whole.items : null;
				if (list) return list.map((item, idx) => parseRawObject(item, idx));
			} catch {
				// Fall through to JSONL parsing.
			}
		}
		return text
			.split(/\r?\n/)
			.filter((l) => l.trim().length > 0)
			.map((line, i) => parseRawObject(this.parseJsonLine(line, `line ${i + 1}`), i));
	}

	private materialize(records: TranscriptLogRecord[], activeModel?: Model<any>, strictPatches = false): ActiveEntry[] {
		let active: ActiveEntry[] = [];
		for (const rec of records) {
			if (rec.kind === "message") {
				active.push({ id: rec.id, record: rec, message: rehydrateMessage(rec, this.sidecars[rec.id], activeModel, this.cwd, this.imageMaxBytes) });
				continue;
			}
			const exactSingleIdx = rec.start === rec.end ? active.findIndex((e) => e.id === rec.start) : -1;
			const rawSingle = exactSingleIdx >= 0 ? active[exactSingleIdx]! : null;
			const isSingleToolTrim =
				rawSingle !== null &&
				rawSingle.record.role === "toolResult" &&
				rec.replacements.length === 1 &&
				(!rec.replacements[0]!.role || rec.replacements[0]!.role === "toolResult");
			const isBareSingleDrop = rawSingle !== null && rec.replacements.length === 0;
			const hasExplicitToolItems = rec.replacements.some(
				(r) =>
					r.role === "toolResult" ||
					(r.role === "assistant" &&
						Array.isArray(r.content) &&
						r.content.some((b) => isObj(b) && b.type === "toolCall")),
			);
			const span = resolveSnappedSpan(active, rec.start, rec.end, {
				preserveExact: isSingleToolTrim || isBareSingleDrop || hasExplicitToolItems,
			});
			if (!span) {
				if (strictPatches) throw new Error(`replaces [${rec.start},${rec.end}] matched no active entries`);
				continue;
			}
			const single = span.firstIdx === span.lastIdx ? active[span.firstIdx]! : null;
			const inserted: ActiveEntry[] = rec.replacements.map((rep) => {
				const keepTool = !rep.role && single?.record.role === "toolResult";
				const msgRec: TranscriptMessageRecord = {
					kind: "message",
					id: rec.id,
					role: rep.role ?? (keepTool ? "toolResult" : "user"),
					content: rep.content,
					toolCallId: rep.toolCallId ?? (keepTool ? single.record.toolCallId : undefined),
					toolName: rep.toolName ?? (keepTool ? single.record.toolName : undefined),
					...(rep.isError ?? (keepTool ? single.record.isError : false) ? { isError: true } : {}),
				};
				return { id: rec.id, record: msgRec, message: rehydrateMessage(msgRec, undefined, activeModel, this.cwd, this.imageMaxBytes) };
			});
			active = [...active.slice(0, span.firstIdx), ...inserted, ...active.slice(span.lastIdx + 1)];
		}
		return active;
	}

	private appendLines(lines: string[]): void {
		if (lines.length === 0) return;
		const payload = `${lines.join("\n")}\n`;
		if (existsSync(this.transcriptPath)) appendFileSync(this.transcriptPath, payload, "utf8");
		else writeFileSync(this.transcriptPath, payload, "utf8");
		const buf = readFileSync(this.transcriptPath);
		this.savedSize = buf.length;
		this.savedPrefixSha = sha256(buf);
	}

	private rewriteDisk(): void {
		const content = this.records.length ? `${this.records.map(serializeRecord).join("\n")}\n` : "";
		atomicWrite(this.transcriptPath, content);
		const buf = Buffer.from(content, "utf8");
		this.savedSize = buf.length;
		this.savedPrefixSha = sha256(buf);
	}
}
