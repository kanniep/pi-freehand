/**
 * sawtooth sim — Full-Fidelity Pi 1.10 Digital Twin & Closed-Loop Telemetry Simulator (bun).
 *
 * Executes the REAL sawtoothExtension + REAL Pi 1.10 disk-backed SessionManager through
 * the exact AgentSession turn lifecycle:
 *   before_agent_start -> buildSessionProjection -> strict wire validator -> subword KV-cache
 *   physics engine -> appendMessage(assistant) -> tool_call gate -> tool execute (including
 *   0-turn codemode compact_context) -> appendMessage(toolResult) -> turn_end boundary commit.
 *
 * Unlike passive transcript math (bench.ts), simulated agents only observe the actual
 * <transcript> prompt and [m] meter/coaching lines emitted by sawtoothExtension, parse
 * suggestedCallArg directly from [m], and write real .jsonl session files audited by report.ts.
 *
 * Usage:
 *   bun scripts/sim.ts                 # run synthetic benchmark matrix + chaos + real-trace replay
 *   bun scripts/sim.ts --fast          # fast CI suite (<2s)
 *   bun scripts/sim.ts --real <sid8>   # replay a specific real session from ~/.pi/agent/sessions
 */

import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import { SessionManager, type SessionBoundaryDraft } from "@earendil-works/pi-coding-agent";
import sawtoothExtension from "../extensions/index.ts";
import { METER_RE, parseTok } from "./report.ts";

// ---- Realistic Model Catalog (matches real provider pricing & cache economics) ---- //

export interface SimModelSpec {
	id: string;
	provider: string;
	api: string;
	contextWindow: number;
	cost: {
		input: number; // $/1M tokens
		output: number; // $/1M tokens
		cacheRead: number; // $/1M tokens
		cacheWrite: number; // $/1M tokens (0 for implicit caching providers like Google/Qwen/GLM)
	};
}

export const SIM_MODELS: Record<string, SimModelSpec> = {
	"qwen4-max": {
		id: "qwen4-max",
		provider: "alibaba",
		api: "openai-completions",
		contextWindow: 1_000_000,
		cost: { input: 2.5, output: 10.0, cacheRead: 0.1, cacheWrite: 0 }, // 24x penalty
	},
	"gemini-4-carbon": {
		id: "gemini-4-carbon",
		provider: "google",
		api: "google-generative-ai",
		contextWindow: 1_048_576,
		cost: { input: 4.0, output: 20.0, cacheRead: 0.2, cacheWrite: 0 }, // 19x penalty
	},
	"glm-5.3": {
		id: "glm-5.3",
		provider: "zai",
		api: "openai-completions",
		contextWindow: 200_000,
		cost: { input: 0.8, output: 3.2, cacheRead: 0.1826, cacheWrite: 0 }, // 3.38x penalty
	},
	"claude-sonnet-4-6": {
		id: "claude-sonnet-4-6",
		provider: "anthropic",
		api: "anthropic-messages",
		contextWindow: 1_000_000,
		cost: { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 }, // 11.5x write/read penalty
	},
};

// ---- Subword Tokenizer & 128-Token Block KV-Prefix Cache Physics Engine ---- //

const BASE_SYSTEM_AND_TOOLS_TOKENS = 7_400;
const KV_CACHE_BLOCK_TOKENS = 128;

/**
 * Deliberately non-(chars/4) subword density estimator so any chars/4 assumption in
 * sawtoothExtension is tested against realistic BPE compression ratios:
 * - JSON / code: ~5.4 chars/token
 * - Unified diffs / logs: ~4.7 chars/token
 * - Prose / summaries: ~4.1 chars/token
 */
export function estimateRealisticSubwordTokens(text: string): number {
	if (!text) return 0;
	const trimmed = text.trimStart();
	let charsPerTok = 4.15;
	if (trimmed.startsWith("{") || trimmed.startsWith("[") || text.includes('":')) {
		charsPerTok = 5.45;
	} else if (trimmed.startsWith("diff --git") || text.includes("@@ -")) {
		charsPerTok = 4.75;
	} else if (text.includes("function ") || text.includes("const ") || text.includes("export ")) {
		charsPerTok = 5.15;
	}
	return Math.max(1, Math.ceil(text.length / charsPerTok));
}

interface SerializedBlock {
	fingerprint: string;
	tokens: number;
}

function serializeMessageForKvCache(msg: AgentMessage): SerializedBlock {
	const raw = JSON.stringify({
		role: msg.role,
		toolCallId: (msg as ToolResultMessage).toolCallId,
		content: (msg as { content?: unknown; summary?: unknown }).content ?? (msg as { summary?: unknown }).summary ?? "",
	});
	return {
		fingerprint: raw,
		tokens: estimateRealisticSubwordTokens(raw) + 6, // per-message framing overhead
	};
}

export class KvPrefixCacheSimulator {
	private cachedBlocks: SerializedBlock[] = [];
	private cachedModelId = "";
	private cachedSystemPrompt = "";

	public evaluateCall(
		model: SimModelSpec,
		systemPrompt: string,
		messages: readonly AgentMessage[],
		opts?: { ttlExpired?: boolean; outputTokens?: number },
	) {
		const sysTokens = BASE_SYSTEM_AND_TOOLS_TOKENS + estimateRealisticSubwordTokens(systemPrompt);
		const currBlocks: SerializedBlock[] = [
			{ fingerprint: `__SYS__:${model.id}:${systemPrompt}`, tokens: sysTokens },
			...messages.map(serializeMessageForKvCache),
		];

		const totalInputTokens = currBlocks.reduce((s, b) => s + b.tokens, 0);
		let matchedTokens = 0;

		const coldStart =
			opts?.ttlExpired === true ||
			this.cachedBlocks.length === 0 ||
			this.cachedModelId !== model.id ||
			this.cachedSystemPrompt !== systemPrompt;

		if (!coldStart) {
			const limit = Math.min(this.cachedBlocks.length, currBlocks.length);
			for (let i = 0; i < limit; i++) {
				const prev = this.cachedBlocks[i]!;
				const curr = currBlocks[i]!;
				if (prev.fingerprint === curr.fingerprint) {
					matchedTokens += curr.tokens;
				} else {
					// Partial string prefix match inside a mutated block (e.g. toolResult trailer added at tail)
					const minLen = Math.min(prev.fingerprint.length, curr.fingerprint.length);
					let commonChars = 0;
					while (commonChars < minLen && prev.fingerprint.charCodeAt(commonChars) === curr.fingerprint.charCodeAt(commonChars)) {
						commonChars++;
					}
					if (commonChars > 256) {
						matchedTokens += Math.floor((commonChars / curr.fingerprint.length) * curr.tokens);
					}
					break;
				}
			}
		}

		// Quantize cache hits to 128-token KV-cache pages (realistic vLLM / provider block alignment)
		const cacheRead = Math.min(
			totalInputTokens,
			Math.floor(matchedTokens / KV_CACHE_BLOCK_TOKENS) * KV_CACHE_BLOCK_TOKENS,
		);
		const uncached = Math.max(0, totalInputTokens - cacheRead);
		const hasExplicitWrite = model.cost.cacheWrite > 0;
		const cacheWrite = hasExplicitWrite ? uncached : 0;
		const input = hasExplicitWrite ? 0 : uncached;
		const output = opts?.outputTokens ?? 180;

		const costInput = (input / 1_000_000) * model.cost.input;
		const costRead = (cacheRead / 1_000_000) * model.cost.cacheRead;
		const costWrite = (cacheWrite / 1_000_000) * model.cost.cacheWrite;
		const costOutput = (output / 1_000_000) * model.cost.output;
		const totalCost = costInput + costRead + costWrite + costOutput;

		// Update provider KV cache state for next call
		this.cachedBlocks = currBlocks;
		this.cachedModelId = model.id;
		this.cachedSystemPrompt = systemPrompt;

		return {
			totalInputTokens,
			uncachedTokens: uncached,
			usage: {
				input,
				output,
				cacheRead,
				cacheWrite,
				totalTokens: totalInputTokens + output,
				cost: {
					input: costInput,
					output: costOutput,
					cacheRead: costRead,
					cacheWrite: costWrite,
					total: totalCost,
				},
			},
		};
	}
}

// ---- Strict LLM Provider Wire Validator ---- //

export interface WireValidationIssue {
	turn: number;
	kind: "unpaired_tool_call" | "orphaned_tool_result" | "empty_message" | "consecutive_assistant";
	detail: string;
}

export function validateProjectedWireMessages(
	turn: number,
	messages: readonly AgentMessage[],
): WireValidationIssue[] {
	const issues: WireValidationIssue[] = [];
	const seenToolCalls = new Set<string>();
	const pendingToolCalls = new Set<string>();

	let prevRole = "";
	for (let i = 0; i < messages.length; i++) {
		const m = messages[i]!;
		if (m.role === "assistant" && prevRole === "assistant") {
			issues.push({
				turn,
				kind: "consecutive_assistant",
				detail: `two consecutive assistant messages at idx ${i - 1} and ${i}`,
			});
		}
		prevRole = m.role;
		if (m.role === "assistant") {
			// Any toolCalls from an earlier assistant turn that never got toolResults before the next assistant turn are unpaired!
			if (pendingToolCalls.size > 0) {
				issues.push({
					turn,
					kind: "unpaired_tool_call",
					detail: `assistant at idx ${i} arrived while toolCalls [${Array.from(pendingToolCalls).join(",")}] lacked toolResults`,
				});
				pendingToolCalls.clear();
			}
			const blocks = Array.isArray(m.content) ? m.content : [];
			if (blocks.length === 0) {
				issues.push({ turn, kind: "empty_message", detail: `empty assistant message at idx ${i}` });
			}
			for (const b of blocks) {
				if (b && typeof b === "object" && (b as { type?: string }).type === "toolCall") {
					const id = (b as { id?: string }).id;
					if (id) {
						seenToolCalls.add(id);
						pendingToolCalls.add(id);
					}
				}
			}
		} else if (m.role === "toolResult") {
			const tcId = (m as ToolResultMessage).toolCallId;
			if (!seenToolCalls.has(tcId)) {
				issues.push({
					turn,
					kind: "orphaned_tool_result",
					detail: `toolResult at idx ${i} references unknown/dropped toolCallId="${tcId}"`,
				});
			}
			pendingToolCalls.delete(tcId);
		}
	}

	if (pendingToolCalls.size > 0) {
		issues.push({
			turn,
			kind: "unpaired_tool_call",
			detail: `end of projection still missing toolResults for [${Array.from(pendingToolCalls).join(",")}]`,
		});
	}
	return issues;
}

// ---- Simulated Agent Policies (Closed-Loop on [m] Trailers Only) ---- //

export type AgentPolicyName =
	| "baseline-none"
	| "reactive-15pct"
	| "opportunistic-v2"
	| "lazy-gate-hugger";

interface ParsedMeterSignal {
	overSoft: boolean;
	gateActive: boolean;
	opportunistic: boolean;
	coldCacheOpp: boolean;
	suggestedArgs: Record<string, unknown> | null;
	rawTail: string;
}

/**
 * Parse compact_context({...}) directly from the [m] text visible to the LLM!
 * If sawtoothExtension ever emits malformed suggestedCallArg syntax, JSON/JS parsing fails
 * and surfaces as a parseFailures metric in telemetry.
 */
function parseSuggestedCallFromMeter(text: string): {
	signal: ParsedMeterSignal;
	parseError?: string;
} {
	const idx = text.lastIndexOf("[m] t");
	const tail = idx >= 0 ? text.slice(idx) : text;
	const overSoft = tail.includes("[m] OVER 15%");
	const gateActive = tail.includes("[m] CURATE GATE");
	const opportunistic = tail.includes("[m] opportunistic");
	const coldCacheOpp = tail.includes("cold-cache free-fold window");

	const callIdx = tail.lastIndexOf("compact_context(");
	if (callIdx < 0) {
		return {
			signal: { overSoft, gateActive, opportunistic, coldCacheOpp, suggestedArgs: null, rawTail: tail },
		};
	}

	const startBrace = tail.indexOf("{", callIdx);
	if (startBrace < 0) {
		return {
			signal: { overSoft, gateActive, opportunistic, coldCacheOpp, suggestedArgs: null, rawTail: tail },
			parseError: `missing '{' in compact_context(...) suggestion: ${tail.slice(callIdx, callIdx + 120)}`,
		};
	}
	let depth = 0;
	let inStr = false;
	let esc = false;
	let endBrace = -1;
	for (let i = startBrace; i < tail.length; i++) {
		const ch = tail[i]!;
		if (esc) {
			esc = false;
			continue;
		}
		if (ch === "\\") {
			esc = true;
			continue;
		}
		if (ch === '"') {
			inStr = !inStr;
			continue;
		}
		if (!inStr) {
			if (ch === "{") depth++;
			else if (ch === "}") {
				depth--;
				if (depth === 0) {
					endBrace = i;
					break;
				}
			}
		}
	}
	if (endBrace < 0) {
		return {
			signal: { overSoft, gateActive, opportunistic, coldCacheOpp, suggestedArgs: null, rawTail: tail },
			parseError: `unbalanced braces in suggestedCallArg: ${tail.slice(startBrace, startBrace + 120)}`,
		};
	}

	const objLiteral = tail.slice(startBrace, endBrace + 1);
	// Convert JS object literal keys (replaces:, edits:, summary:) to valid JSON
	const jsonReady = objLiteral.replace(/([{,]\s*)(replaces|edits|summary|recall|grep|maxChars)\s*:/g, '$1"$2":');
	try {
		const parsed = JSON.parse(jsonReady) as Record<string, unknown>;
		return {
			signal: { overSoft, gateActive, opportunistic, coldCacheOpp, suggestedArgs: parsed, rawTail: tail },
		};
	} catch (err) {
		return {
			signal: { overSoft, gateActive, opportunistic, coldCacheOpp, suggestedArgs: null, rawTail: tail },
			parseError: `JSON parse failed on "${jsonReady}": ${String(err)}`,
		};
	}
}

function hydrateSummaryPlaceholders(args: Record<string, unknown>, turn: number): Record<string, unknown> {
	const clone = JSON.parse(JSON.stringify(args)) as Record<string, unknown>;
	const synthSummary = (span: unknown) =>
		`[Condensed ${JSON.stringify(span)} @ t${turn}] Paths: src/core.ts, src/api.ts. Decisions: validated schema & cache invariants. Status: tests green (exit 0). Next: continue implementation.`;
	if (clone.summary === "...") {
		clone.summary = synthSummary(clone.replaces);
	}
	if (Array.isArray(clone.edits)) {
		for (const item of clone.edits as Array<Record<string, unknown>>) {
			if (item.summary === "...") {
				item.summary = synthSummary(item.replaces);
			}
		}
	}
	return clone;
}

// ---- Workload Event Stream Definition ---- //

export interface WorkloadStep {
	userPrompt?: string;
	toolName: string;
	toolOutput: string;
	isError?: boolean;
	ttlExpired?: boolean;
	switchModelTo?: string;
	recallSpan?: [number, number];
	recallGrep?: string;
	injectUpstreamError?: boolean;
	injectReload?: boolean;
	injectRestart?: boolean;
}

export interface SimRunTelemetry {
	scenario: string;
	policy: AgentPolicyName;
	turns: number;
	totalInputTokens: number;
	totalCacheReadTokens: number;
	totalUncachedTokens: number;
	totalOutputTokens: number;
	cacheHitPct: number;
	totalCostUsd: number;
	costPerTurnUsd: number;
	peakRealCtx: number;
	finalRealCtx: number;
	peakMeterDriftPct: number;
	compactionsStaged: number;
	tier0ZeroTokStubs: number;
	sawtoothRangeFolds: number;
	recallCalls: number;
	gateBlocks: number;
	nativeEmergencyCompactions: number;
	systemPromptMutations: number;
	meterParseFailures: number;
	wireIssues: WireValidationIssue[];
	sessionFile: string;
}

function applyDraftsToSessionManager(sm: SessionManager, drafts: readonly SessionBoundaryDraft[], estTokensBefore: number): void {
	for (const draft of drafts) {
		switch (draft.type) {
			case "custom":
				sm.appendCustomEntry(draft.customType, draft.data);
				break;
			case "custom_message":
				sm.appendCustomMessageEntry(draft.customType, draft.content, draft.display, draft.details);
				break;
			case "context_edit":
				sm.appendContextEdit(draft.targetId, draft.replacement);
				break;
			case "compaction":
				sm.appendCompaction(draft.summary, draft.firstKeptEntryId, estTokensBefore, draft.details, true, draft.usage);
				break;
		}
	}
}

export async function runSimulation(opts: {
	scenario: string;
	policy: AgentPolicyName;
	steps: readonly WorkloadStep[];
	initialModel?: string;
	rootDir?: string;
	keepFiles?: boolean;
}): Promise<SimRunTelemetry> {
	const ownRoot = !opts.rootDir;
	const root = opts.rootDir ?? mkdtempSync(join(tmpdir(), "sawtooth-sim-"));
	const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
	process.env.PI_CODING_AGENT_DIR = join(root, "agent");

	const cwd = join(root, "workspace");
	const sessDir = join(root, "agent", "sessions", "--workspace--");
	let sm = SessionManager.create(cwd, sessDir);
	let currentModel: SimModelSpec = SIM_MODELS[opts.initialModel ?? "qwen4-max"]!;
	const kv = new KvPrefixCacheSimulator();

	let handlers = new Map<string, Array<(...args: any[]) => any>>();
	let toolsMap = new Map<string, any>();

	const ctx: any = {
		cwd,
		mode: "tui",
		hasUI: true,
		model: currentModel,
		sessionManager: sm,
		ui: { notify() {} },
	};

	function bindExtension() {
		handlers = new Map();
		toolsMap = new Map();
		const pi = {
			on(event: string, fn: (...args: any[]) => any) {
				const list = handlers.get(event) ?? [];
				list.push(fn);
				handlers.set(event, list);
				return () => {};
			},
			registerCommand() {},
			registerTool(def: any) {
				toolsMap.set(def.name, def);
			},
			appendEntry(customType: string, data?: unknown) {
				sm.appendCustomEntry(customType, data);
			},
		};
		sawtoothExtension(pi as any);
	}

	async function emit(event: string, payload: any) {
		const list = handlers.get(event) ?? [];
		let result: any;
		for (const fn of list) {
			const r = await fn(payload, ctx);
			if (r !== undefined) result = r;
		}
		return result;
	}

	bindExtension();
	await emit("session_start", { type: "session_start", reason: "startup" });

	let totalInputTokens = 0;
	let totalCacheReadTokens = 0;
	let totalUncachedTokens = 0;
	let totalOutputTokens = 0;
	let totalCostUsd = 0;
	let peakRealCtx = 0;
	let finalRealCtx = 0;
	let peakMeterDriftPct = 0;
	let compactionsStaged = 0;
	let tier0ZeroTokStubs = 0;
	let sawtoothRangeFolds = 0;
	let recallCalls = 0;
	let gateBlocks = 0;
	let nativeEmergencyCompactions = 0;
	let firstSystemPrompt: string | null = null;
	let systemPromptMutations = 0;
	let meterParseFailures = 0;
	const wireIssues: WireValidationIssue[] = [];

	// Native Pi emergency compaction ceiling (~268k on 1M window, or 85% on 200k window)
	const nativeEmergencyCeiling = (m: SimModelSpec) =>
		m.contextWindow >= 1_000_000 ? m.contextWindow - 780_000 : Math.round(m.contextWindow * 0.85);

	try {
		for (let i = 0; i < opts.steps.length; i++) {
			const step = opts.steps[i]!;
			const turnNum = i + 1;

			if (step.injectRestart) {
				const file = sm.getSessionFile()!;
				sm = SessionManager.open(file, sessDir);
				ctx.sessionManager = sm;
				bindExtension();
				await emit("session_start", { type: "session_start", reason: "startup" });
			} else if (step.injectReload) {
				bindExtension();
				await emit("session_start", { type: "session_start", reason: "reload" });
			}

			if (step.switchModelTo && SIM_MODELS[step.switchModelTo]) {
				const prevModel = currentModel;
				currentModel = SIM_MODELS[step.switchModelTo]!;
				ctx.model = currentModel;
				sm.appendModelChange(currentModel.provider, currentModel.id);
				await emit("model_select", {
					type: "model_select",
					model: currentModel,
					previousModel: prevModel,
					source: "set",
				});
			}

			if (step.userPrompt) {
				const uMsg: UserMessage = {
					role: "user",
					content: [{ type: "text", text: step.userPrompt }],
					timestamp: 1_700_000_000_000 + turnNum * 1_000,
				};
				sm.appendMessage(uMsg);
			}

			// 1. before_agent_start -> system prompt byte-stability check
			const beforeEvent: any = {
				type: "before_agent_start",
				prompt: step.userPrompt ?? "",
				systemPrompt: "Base Pi harness system prompt",
				systemPromptOptions: { sections: {} },
			};
			await emit("before_agent_start", beforeEvent);
			const transcriptPrompt = String(beforeEvent.systemPromptOptions?.sections?.transcript ?? "");
			if (firstSystemPrompt === null) {
				firstSystemPrompt = transcriptPrompt;
			} else if (transcriptPrompt !== firstSystemPrompt) {
				systemPromptMutations += 1;
			}

			// 2. Inspect projected context BEFORE LLM call (exact model view)
			const projection = sm.buildSessionProjection();
			const issues = validateProjectedWireMessages(turnNum, projection.messages);
			if (issues.length > 0) wireIssues.push(...issues);

			// Read last [m] trailer visible to the agent
			const lastVisibleText =
				projection.messages.length > 0 ? JSON.stringify(projection.messages[projection.messages.length - 1]) : "";
			// Unescape JSON stringified newlines so parser sees exact text block
			let lastRawBlockText = "";
			const lastMsg = projection.messages[projection.messages.length - 1];
			if (lastMsg) {
				if (typeof (lastMsg as { content?: unknown }).content === "string") {
					lastRawBlockText = (lastMsg as { content: string }).content;
				} else if (Array.isArray((lastMsg as { content?: unknown[] }).content)) {
					const blocks = (lastMsg as { content: Array<{ type?: string; text?: string }> }).content;
					lastRawBlockText = blocks.map((b) => b.text ?? "").join("\n");
				}
			}

			const { signal, parseError } = parseSuggestedCallFromMeter(lastRawBlockText || lastVisibleText);
			if (parseError && opts.policy !== "baseline-none") {
				meterParseFailures += 1;
			}

			// Decide whether the simulated agent prepends compact_context in codemode this turn
			let curateArgsToRun: Record<string, unknown> | null = null;
			if (opts.policy === "reactive-15pct") {
				if ((signal.overSoft || signal.gateActive) && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			} else if (opts.policy === "opportunistic-v2") {
				if ((signal.overSoft || signal.gateActive || signal.opportunistic) && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			} else if (opts.policy === "lazy-gate-hugger") {
				// Ignores soft 15% warnings until CURATE GATE actually fires!
				if (signal.gateActive && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			}

			// Output token cost: 0-token Tier 0 stubs cost ~15 output tokens vs ~260 output tokens for LLM prose summaries!
			let simOutputTokens = 160;
			if (curateArgsToRun) {
				const hasProseSummary =
					typeof curateArgsToRun.summary === "string" ||
					(Array.isArray(curateArgsToRun.edits) &&
						(curateArgsToRun.edits as Array<Record<string, unknown>>).some((e) => typeof e.summary === "string"));
				simOutputTokens += hasProseSummary ? 260 : 18;
			}

			// 3. Simulate LLM call & KV-Prefix Cache Physics
			const llmCall = kv.evaluateCall(currentModel, transcriptPrompt, projection.messages, {
				ttlExpired: step.ttlExpired,
				outputTokens: simOutputTokens,
			});

			// Check meter accuracy drift against previous turn's reported ctx (when not an edit estimate ~)
			const meterMatches = Array.from(lastRawBlockText.matchAll(new RegExp(METER_RE.source, "g")));
			const lastMeter = meterMatches.length > 0 ? meterMatches[meterMatches.length - 1]! : null;
			if (lastMeter && !lastMeter[4]!.startsWith("~") && finalRealCtx > 0) {
				const reportedCtx = parseTok(lastMeter[4]!);
				const drift = Math.abs(reportedCtx - finalRealCtx) / finalRealCtx;
				if (drift > peakMeterDriftPct) peakMeterDriftPct = drift;
			}

			totalInputTokens += llmCall.totalInputTokens;
			totalCacheReadTokens += llmCall.usage.cacheRead;
			totalUncachedTokens += llmCall.uncachedTokens;
			totalOutputTokens += llmCall.usage.output;
			totalCostUsd += llmCall.usage.cost.total;
			finalRealCtx = llmCall.totalInputTokens;
			if (finalRealCtx > peakRealCtx) peakRealCtx = finalRealCtx;

			// 4. Construct assistant message & append BEFORE tool execution (exact Pi 1.10 AgentSession ordering!)
			const callId = `call_${turnNum}`;
			const assistantStopReason = step.injectUpstreamError ? "error" : "toolUse";
			const assistantMsg: AssistantMessage = {
				role: "assistant",
				api: currentModel.api as any,
				provider: currentModel.provider,
				model: currentModel.id,
				content:
					assistantStopReason === "error"
						? [{ type: "text", text: "" }]
						: [
								{
									type: "toolCall",
									id: callId,
									name: "codemode",
									arguments: {
										code: [
											curateArgsToRun ? "await tools.compact_context(" + JSON.stringify(curateArgsToRun) + ");" : "",
											step.recallSpan && opts.policy !== "baseline-none"
												? "await tools.compact_context({ recall: [" + step.recallSpan[0] + ", " + step.recallSpan[1] + "] });"
												: "",
											"await tools." + step.toolName + "();",
										].filter(Boolean).join(" "),
									},
								},
							],
				stopReason: assistantStopReason as any,
				...(assistantStopReason === "error" ? { errorMessage: "upstream 503 overloaded" } : {}),
				usage: llmCall.usage,
				timestamp: 1_700_000_000_100 + turnNum * 1_000,
			};
			const aEntryId = sm.appendMessage(assistantMsg);

			if (assistantStopReason === "error") {
				const errBoundary = await emit("turn_end", {
					type: "turn_end",
					turnIndex: turnNum,
					message: assistantMsg,
					toolResults: [],
					messageEntryId: aEntryId,
					toolResultEntryIds: [],
					outcome: "error",
					entries: [] as SessionBoundaryDraft[],
					continue: false,
				});
				if (errBoundary?.entries?.length) {
					applyDraftsToSessionManager(sm, errBoundary.entries, finalRealCtx);
				}
				continue;
			}

			// 5. Fire tool_call hook (tests CURATE GATE enforcement!)
			const gateRes = await emit("tool_call", {
				type: "tool_call",
				toolCallId: callId,
				toolName: "codemode",
				input: (assistantMsg.content[0] as any).arguments,
			});

			let toolResultText = step.toolOutput;
			let toolIsError = Boolean(step.isError);

			if (gateRes?.block) {
				gateBlocks += 1;
				toolResultText = String(gateRes.reason ?? "Blocked by CURATE GATE");
				toolIsError = true;
			} else {
				const compactTool = toolsMap.get("compact_context");
				// Execute optional recall sub-call inside codemode
				if (step.recallSpan && opts.policy !== "baseline-none" && compactTool) {
					await compactTool.execute(
						`sub_recall_${turnNum}`,
						{ recall: step.recallSpan, ...(step.recallGrep ? { grep: step.recallGrep } : {}) },
						undefined,
						undefined,
						ctx,
					);
					recallCalls += 1;
				}
				// Execute prepended compact_context sub-call inside codemode (0 extra turns!)
				if (curateArgsToRun && compactTool) {
					const cRes = await compactTool.execute(`sub_compact_${turnNum}`, curateArgsToRun, undefined, undefined, ctx);
					if (!cRes?.isError) {
						compactionsStaged += 1;
						const rep = curateArgsToRun.replaces as [number, number] | undefined;
						if (rep && rep[0] === rep[1] && !curateArgsToRun.summary) {
							tier0ZeroTokStubs += 1;
						} else if (Array.isArray(curateArgsToRun.edits)) {
							const edits = curateArgsToRun.edits as Array<{ replaces?: [number, number]; summary?: string }>;
							const allStubs = edits.every((e) => e.replaces && e.replaces[0] === e.replaces[1] && !e.summary);
							if (allStubs) tier0ZeroTokStubs += 1;
							else sawtoothRangeFolds += 1;
						} else {
							sawtoothRangeFolds += 1;
						}
					}
				}
			}

			// 6. Append toolResult & run turn_end boundary commit
			const trMsg: ToolResultMessage = {
				role: "toolResult",
				toolCallId: callId,
				toolName: "codemode",
				content: [{ type: "text", text: toolResultText }],
				isError: toolIsError,
				timestamp: 1_700_000_000_200 + turnNum * 1_000,
			};
			const trEntryId = sm.appendMessage(trMsg);

			const boundaryRes = await emit("turn_end", {
				type: "turn_end",
				turnIndex: turnNum,
				message: assistantMsg,
				toolResults: [trMsg],
				messageEntryId: aEntryId,
				toolResultEntryIds: [trEntryId],
				outcome: "completed",
				entries: [] as SessionBoundaryDraft[],
				continue: false,
			});
			if (boundaryRes?.entries?.length) {
				applyDraftsToSessionManager(sm, boundaryRes.entries, finalRealCtx);
			}

			// 7. Native Pi emergency overflow compaction backstop (reserveTokens=780000, keepRecentTokens=28000)
			if (finalRealCtx >= nativeEmergencyCeiling(currentModel)) {
				const branch = sm.getBranch();
				// Keep roughly the last ~14 message entries (~28k tokens)
				const msgEntries = branch.filter((e) => e.type === "message");
				const keptEntry = msgEntries[Math.max(0, msgEntries.length - 14)];
				if (keptEntry) {
					sm.appendCompaction(
						`[Native Pi emergency compaction @ t${turnNum}: summarized prefix before ${keptEntry.id}]`,
						keptEntry.id,
						finalRealCtx,
					);
					nativeEmergencyCompactions += 1;
					await emit("session_compact", { type: "session_compact" });
				}
			}
		}

		// Final post-run wire validation check
		const finalIssues = validateProjectedWireMessages(opts.steps.length + 1, sm.buildSessionProjection().messages);
		if (finalIssues.length > 0) wireIssues.push(...finalIssues);

		const sessionFile = sm.getSessionFile() ?? "";
		return {
			scenario: opts.scenario,
			policy: opts.policy,
			turns: opts.steps.length,
			totalInputTokens,
			totalCacheReadTokens,
			totalUncachedTokens,
			totalOutputTokens,
			cacheHitPct: totalInputTokens > 0 ? Math.round((totalCacheReadTokens / totalInputTokens) * 1000) / 10 : 0,
			totalCostUsd: Math.round(totalCostUsd * 1000) / 1000,
			costPerTurnUsd: opts.steps.length > 0 ? Math.round((totalCostUsd / opts.steps.length) * 10000) / 10000 : 0,
			peakRealCtx,
			finalRealCtx,
			peakMeterDriftPct: Math.round(peakMeterDriftPct * 1000) / 10,
			compactionsStaged,
			tier0ZeroTokStubs,
			sawtoothRangeFolds,
			recallCalls,
			gateBlocks,
			nativeEmergencyCompactions,
			systemPromptMutations,
			meterParseFailures,
			wireIssues,
			sessionFile,
		};
	} finally {
		if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
		if (ownRoot && !opts.keepFiles) {
			rmSync(root, { recursive: true, force: true });
		}
	}
}

// ---- Realistic Synthetic Workload Generators ---- //

export function buildLongHorizonCodingWorkload(turns = 220): WorkloadStep[] {
	const steps: WorkloadStep[] = [];
	for (let t = 0; t < turns; t++) {
		const isNewSubtask = t % 28 === 0;
		const userPrompt = isNewSubtask
			? `Subtask #${Math.floor(t / 28) + 1}: implement & verify module_${Math.floor(t / 28) + 1}.ts with unit tests`
			: undefined;

		// 2.6% idle >5min TTL cache drops (calibrated to user's 134-session telemetry!)
		const ttlExpired = t > 0 && t % 43 === 0;

		let toolName = "edit";
		let toolOutput = "";

		if (t % 19 === 4) {
			// Bulky 42KB JSON API / schema payload (top 3.1% outlier class -> 49% of tool output bytes!)
			toolName = "bash";
			const items = Array.from({ length: 180 }, (_, idx) => ({
				id: `node_${t}_${idx}`,
				status: idx % 17 === 0 ? "degraded" : "healthy",
				latencyMs: 12 + (idx % 40),
				endpoint: `https://internal.cluster.local/v2/shards/${idx}/metrics`,
				tags: ["prod", "us-east", `rack-${idx % 8}`],
			}));
			toolOutput = JSON.stringify({ ok: true, count: 180, shardTurn: t, items }, null, 2);
		} else if (t % 23 === 11) {
			// Bulky 36KB unified git diff
			toolName = "bash";
			const files = Array.from({ length: 8 }, (_, f) =>
				[
					`diff --git a/src/mod_${f}.ts b/src/mod_${f}.ts`,
					`--- a/src/mod_${f}.ts`,
					`+++ b/src/mod_${f}.ts`,
					"@@ -10,12 +10,24 @@",
					...Array.from({ length: 45 }, (__, l) => `+  export const val_${t}_${f}_${l} = computeMetric(${l}, "active");`),
					...Array.from({ length: 12 }, (__, l) => `-  const legacy_${f}_${l} = null;`),
				].join("\n"),
			);
			toolOutput = files.join("\n");
		} else if (t % 31 === 15) {
			// Bulky 28KB test suite log with diagnostics + quoted foreign [m] meter line (contamination stress!)
			toolName = "bash";
			toolOutput = [
				"Running integration test matrix...",
				...Array.from({ length: 240 }, (_, l) => `  ✓ suite_${l % 12} :: case_${l} passed (4ms)`),
				'  quoted foreign monitor line: [m] t999 #0..9999 ctx 940k/150k-bud (94% of 1M) (r900k u40k) tot 99M/1M $99.99 999m',
				t % 62 === 15 ? "FAIL test/shard_sync.test.ts :: AssertionError: expected 200 to equal 202" : "All 240 tests passed (exit 0)",
			].join("\n");
		} else if (t % 7 === 2) {
			// Medium source file read (~7KB)
			toolName = "read";
			toolOutput = Array.from(
				{ length: 110 },
				(_, l) => `export function handler_${t}_${l}(req: RequestContext): ResponsePayload { return { ok: true, seq: ${l} }; }`,
			).join("\n");
		} else {
			// Typical concise edit / grep / test verification (~1.4KB)
			toolName = t % 2 === 0 ? "grep" : "edit";
			toolOutput = `Updated src/module_${Math.floor(t / 28) + 1}.ts (${t}): 4 blocks matched, tsc --noEmit clean, 18/18 tests pass.\n` + "  ok - verified invariant\n".repeat(32);
		}

		const recallSpan: [number, number] | undefined = t > 30 && t % 45 === 0 ? [4, 6] : undefined;

		steps.push({
			userPrompt,
			toolName,
			toolOutput,
			ttlExpired,
			recallSpan,
			recallGrep: recallSpan ? "healthy" : undefined,
			injectReload: t === 90,
			injectRestart: t === 155,
		});
	}
	return steps;
}

export function buildMultiModelChaosWorkload(turns = 110): WorkloadStep[] {
	const base = buildLongHorizonCodingWorkload(turns);
	return base.map((s, idx) => ({
		...s,
		switchModelTo:
			idx === 35 ? "glm-5.3" : idx === 65 ? "gemini-4-carbon" : idx === 90 ? "qwen4-max" : undefined,
		injectUpstreamError: idx === 52,
		injectReload: idx === 40,
		injectRestart: idx === 80,
	}));
}

// ---- Real Session Workload Extractor (~/.pi/agent/sessions/**/*.jsonl) ---- //

export function loadRealSessionWorkload(sidPrefix: string, maxTurns = 350): {
	sessionId: string;
	initialModel: string;
	steps: WorkloadStep[];
} | null {
	const sessRoot = join(homedir(), ".pi", "agent", "sessions");
	if (!existsSync(sessRoot)) return null;

	let targetFile = "";
	for (const sub of readdirSync(sessRoot, { withFileTypes: true })) {
		if (!sub.isDirectory()) continue;
		const dir = join(sessRoot, sub.name);
		for (const f of readdirSync(dir)) {
			if (f.endsWith(".jsonl") && f.includes(sidPrefix)) {
				targetFile = join(dir, f);
				break;
			}
		}
		if (targetFile) break;
	}
	if (!targetFile) return null;

	let sessionId = sidPrefix;
	let initialModel = "qwen4-max";
	let sawModel = false;
	const steps: WorkloadStep[] = [];
	let pendingUserPrompt: string | undefined;
	let pendingModelSwitch: string | undefined;
	let lastTs = 0;
	let currentModelId = "qwen4-max";

	for (const line of readFileSync(targetFile, "utf8").split("\n")) {
		if (!line.trim()) continue;
		let rec: any;
		try {
			rec = JSON.parse(line);
		} catch {
			continue;
		}
		if (rec.type === "session" && typeof rec.id === "string") {
			sessionId = rec.id;
			continue;
		}
		if (rec.type !== "message" || !rec.message) continue;
		const msg = rec.message;
		const ts = typeof msg.timestamp === "number" ? msg.timestamp : Date.parse(rec.timestamp ?? "") || 0;

		if (msg.role === "user") {
			const txt =
				typeof msg.content === "string"
					? msg.content
					: Array.isArray(msg.content)
						? msg.content.map((b: any) => b.text ?? "").join("\n")
						: "";
			// Strip any old [m] trailers from recorded user messages
			const cleaned = txt.replace(/\n?\[m\] [\s\S]*$/, "").trim();
			if (cleaned) {
				pendingUserPrompt = pendingUserPrompt ? `${pendingUserPrompt}\n${cleaned}` : cleaned;
			}
		} else if (msg.role === "assistant" && typeof msg.model === "string") {
			const mapped =
				msg.model.includes("gemini")
					? "gemini-4-carbon"
					: msg.model.includes("glm")
						? "glm-5.3"
						: msg.model.includes("claude")
							? "claude-sonnet-4-6"
							: "qwen4-max";
			if (!sawModel) {
				initialModel = mapped;
				currentModelId = mapped;
				sawModel = true;
			} else if (mapped !== currentModelId) {
				currentModelId = mapped;
				pendingModelSwitch = mapped;
			}
		} else if (msg.role === "toolResult") {
			const txt = Array.isArray(msg.content)
				? msg.content.map((b: any) => b.text ?? "").join("\n")
				: String(msg.content ?? "");
			// Strip old recorded [m] meter lines so sawtoothExtension generates fresh v2 meters
			const rawClean = txt.replace(/\n?\[m\] (?:t\d+|edit|compacted)[\s\S]*$/, "");
			const ttlExpired = lastTs > 0 && ts > lastTs && ts - lastTs > 5 * 60 * 1_000;
			if (ts > 0) lastTs = ts;

			steps.push({
				userPrompt: pendingUserPrompt,
				toolName: msg.toolName ?? "bash",
				toolOutput: rawClean,
				isError: Boolean(msg.isError),
				ttlExpired,
				switchModelTo: pendingModelSwitch,
			});
			pendingUserPrompt = undefined;
			pendingModelSwitch = undefined;
			if (steps.length >= maxTurns) break;
		}
	}

	return steps.length > 0 ? { sessionId, initialModel, steps } : null;
}

// ---- CLI Runner & Table Formatter ---- //

function printTable(title: string, rows: SimRunTelemetry[]): void {
	console.log(`\n=== ${title} ===`);
	const head = [
		"policy",
		"turns",
		"total$",
		"$/turn",
		"hit%",
		"inTok",
		"uTok",
		"peakCtx",
		"endCtx",
		"folds(T0/R2)",
		"gates",
		"emgComp",
		"drift%",
		"health",
	];
	const body = rows.map((r) => {
		const health: string[] = [];
		if (r.wireIssues.length > 0) health.push(`WIRE=${r.wireIssues.length}`);
		if (r.systemPromptMutations > 0) health.push(`SYS_MUT=${r.systemPromptMutations}`);
		if (r.meterParseFailures > 0) health.push(`PARSE_ERR=${r.meterParseFailures}`);
		return [
			r.policy,
			String(r.turns),
			`$${r.totalCostUsd.toFixed(2)}`,
			`$${r.costPerTurnUsd.toFixed(4)}`,
			`${r.cacheHitPct.toFixed(1)}%`,
			`${(r.totalInputTokens / 1_000_000).toFixed(2)}M`,
			`${Math.round(r.totalUncachedTokens / 1_000)}k`,
			`${Math.round(r.peakRealCtx / 1_000)}k`,
			`${Math.round(r.finalRealCtx / 1_000)}k`,
			`${r.compactionsStaged}(${r.tier0ZeroTokStubs}/${r.sawtoothRangeFolds})`,
			String(r.gateBlocks),
			String(r.nativeEmergencyCompactions),
			`${r.peakMeterDriftPct.toFixed(1)}%`,
			health.length === 0 ? "OK" : health.join(","),
		];
	});
	const widths = head.map((h, i) => Math.max(h.length, ...body.map((b) => b[i]!.length)));
	const fmt = (cells: string[]) => cells.map((c, i) => c.padEnd(widths[i]!)).join(" | ");
	console.log(fmt(head));
	console.log(widths.map((w) => "-".repeat(w)).join("-|-"));
	for (const b of body) console.log(fmt(b));
}

async function main(): Promise<void> {
	const fast = process.argv.includes("--fast");
	const realIdx = process.argv.indexOf("--real");
	const realSid = realIdx >= 0 ? process.argv[realIdx + 1] : undefined;

	const policies: AgentPolicyName[] = [
		"baseline-none",
		"reactive-15pct",
		"opportunistic-v2",
		"lazy-gate-hugger",
	];

	if (realSid) {
		const loaded = loadRealSessionWorkload(realSid, 500);
		if (!loaded) {
			console.error(`No real session found matching "${realSid}"`);
			process.exit(1);
		}
		const results: SimRunTelemetry[] = [];
		for (const policy of policies) {
			results.push(
				await runSimulation({
					scenario: `real:${loaded.sessionId.slice(0, 8)}`,
					policy,
					steps: loaded.steps,
					initialModel: loaded.initialModel,
				}),
			);
		}
		printTable(`Real Trace Digital Twin Replay: ${loaded.sessionId.slice(0, 8)} (${loaded.initialModel}, ${loaded.steps.length} tool turns)`, results);
		return;
	}

	// 1. Long-horizon coding workload (240 turns standard / 90 turns --fast)
	const codingSteps = buildLongHorizonCodingWorkload(fast ? 95 : 240);
	const codingResults: SimRunTelemetry[] = [];
	for (const policy of policies) {
		codingResults.push(
			await runSimulation({
				scenario: "long-horizon-coding",
				policy,
				steps: codingSteps,
				initialModel: "qwen4-max",
			}),
		);
	}
	printTable(`Scenario 1: Long-Horizon Coding + Restart/Reload + Quoted Foreign Meters (${codingSteps.length}t, qwen4-max 24x)`, codingResults);

	// 2. Multi-model switch + upstream error chaos workload
	const chaosSteps = buildMultiModelChaosWorkload(fast ? 75 : 130);
	const chaosResults: SimRunTelemetry[] = [];
	for (const policy of ["baseline-none", "reactive-15pct", "opportunistic-v2"] as AgentPolicyName[]) {
		chaosResults.push(
			await runSimulation({
				scenario: "multi-model-chaos",
				policy,
				steps: chaosSteps,
				initialModel: "gemini-4-carbon",
			}),
		);
	}
	printTable(`Scenario 2: Multi-Model Switch (gemini-4 -> glm-5.3 -> gemini-4 -> qwen4) + Upstream 503 Chaos (${chaosSteps.length}t)`, chaosResults);

	// 3. Automatic Real-Trace Replay if local flagship session exists
	if (!fast) {
		for (const sid of ["01a27a5f", "01a27c6b", "01a281c8"]) {
			const loaded = loadRealSessionWorkload(sid, 350);
			if (!loaded) continue;
			const realResults: SimRunTelemetry[] = [];
			for (const policy of ["baseline-none", "reactive-15pct", "opportunistic-v2"] as AgentPolicyName[]) {
				realResults.push(
					await runSimulation({
						scenario: `real:${sid}`,
						policy,
						steps: loaded.steps,
						initialModel: loaded.initialModel,
					}),
				);
			}
			printTable(`Real Session Trace Replay: ${sid} (${loaded.initialModel}, ${loaded.steps.length}t)`, realResults);
		}
	}
}

if (process.argv[1] && process.argv[1].endsWith("sim.ts")) {
	main().catch((err) => {
		console.error(err);
		process.exit(1);
	});
}
