/**
 * sawtooth sim — Calibrated Closed-Loop Digital Twin & Counterfactual Policy Simulator (bun).
 *
 * Scientific grounding (2025-2026 compaction literature + live-fleet calibration):
 * 1. Lindenbauer & Fraser (TUM/JetBrains, NeurIPS 2025 DL4C, arXiv:2508.21433v3, "The Complexity
 *    Trap"): observation masking ~= or beats LLM summarization on cost AND solve rate; summarization
 *    induces TRAJECTORY ELONGATION (+13-15% turns) and summarizer calls cost >7% of instance total.
 *    -> policy archetypes: baseline-none / masking-only / summary-only / reactive / opportunistic.
 * 2. arXiv:2606.00408 (Jun 2026): masking is a token-for-turn trade-off (delta-calls per query).
 *    -> closed-loop working-set model: stubbed artifacts need recall (70% inline / 30% +1 turn).
 * 3. Compact-Bench (arXiv:2610.31710v2) + arXiv:2610.31778 (ELLIS/MPI): deterministic artifact
 *    extractor A(T); prose-summary retention decays across generations; constraints dropped 1/3
 *    after first compaction. -> p_retain(d) = 0.78 * 0.72^(d-1); lost details force disk re-reads.
 * 4. Provider caching rules (Oct 2026) + 13,555-call fleet telemetry: min cacheable prefix
 *    (1024-2048 tok), implicit caching (Gemini/Qwen/GLM: cacheWrite=0 observed on ALL calls)
 *    vs explicit 1.25x breakpoints (Anthropic/Bedrock), >200k tiered pricing cliffs
 *    (gemini-3.1-pro-preview 2x), sliding 5-min TTL, seeded empirical spontaneous replica misses
 *    (qwen 0.28%, carbon 1.72%, pro 1.48%, glm 8.85%).
 * 5. Law & Kelton hindcast validation: Phase 0 replays REAL ~/.pi/agent/sessions traces against
 *    ACTUAL provider-billed invoices (ctx MAPE / hit% / cost$) BEFORE counterfactual claims.
 *
 * Executes the REAL sawtoothExtension + REAL disk-backed SessionManager through the exact
 * AgentSession lifecycle: before_agent_start -> buildSessionProjection -> wire validator ->
 * KV-cache physics -> appendMessage(assistant) -> tool_call gate -> compact_context/recall
 * sub-calls -> appendMessage(toolResult) -> turn_end boundary commit -> report.ts parity audit.
 *
 * Usage:
 *   bun scripts/sim.ts                # hindcast + 3-seed policy matrix (synthetic + real traces)
 *   bun scripts/sim.ts --fast         # single-seed CI suite
 *   bun scripts/sim.ts --seeds 5      # Monte Carlo with 95% CI
 *   bun scripts/sim.ts --real <sid8>  # replay one real session
 *   bun scripts/sim.ts --json         # machine-readable runs + hindcasts
 *   bun scripts/sim.ts --sensitivity  # sweep assumed info-loss params (cost/elongation envelope)
 */

import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import { SessionManager, type SessionBoundaryDraft } from "@earendil-works/pi-coding-agent";
import sawtoothExtension from "../extensions/index.ts";
import { METER_RE, parseTok } from "./report.ts";

// ---- Seeded PRNG (Mulberry32) for reproducible Monte Carlo trials ---- //

export function createRng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a |= 0;
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

// ---- Provider-Calibrated Model Catalog (verified against models.json + 13,555 billed calls) ---- //

export interface PricingTier {
	inputTokensAbove: number;
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
}

export interface SimModelSpec {
	id: string;
	provider: string;
	api: string;
	contextWindow: number;
	/** True ONLY for APIs billing explicit cache_control writes at 1.25x (Anthropic/Bedrock). */
	explicitCacheWrite: boolean;
	/** True for implicit head-snapshot caches (Gemini): any mid-prefix mutation resets cacheRead to static sysBlocks. */
	headSnapshotCache?: boolean;
	minPrefixTokens: number;
	ttlMs: number;
	/** Empirical warm-eligible spontaneous miss probability per call (replica/capacity eviction). */
	spontaneousMissProb: number;
	cost: {
		input: number;
		output: number;
		cacheRead: number;
		cacheWrite: number;
	};
	tiers?: PricingTier[];
}

export const SIM_MODELS: Record<string, SimModelSpec> = {
	"qwen4-max": {
		id: "qwen4-max",
		provider: "alibaba-maas",
		api: "openai-completions",
		contextWindow: 1_000_000,
		explicitCacheWrite: false, // cacheWrite=0 on all 2,088 observed calls; bust billed at 1.0x input (19x read)
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.0028,
		cost: { input: 1.5, output: 4.5, cacheRead: 0.075, cacheWrite: 1.875 },
	},
	"gemini-4-carbon": {
		id: "gemini-4-carbon",
		provider: "google",
		api: "google-generative-ai",
		contextWindow: 1_048_576,
		explicitCacheWrite: false,
		headSnapshotCache: true,
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.0172,
		cost: { input: 4.0, output: 20.0, cacheRead: 0.2, cacheWrite: 0 },
	},
	"gemini-4-neon": {
		id: "gemini-4-neon",
		provider: "google",
		api: "google-generative-ai",
		contextWindow: 1_048_576,
		explicitCacheWrite: false,
		headSnapshotCache: true,
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.0088,
		cost: { input: 3.0, output: 15.0, cacheRead: 0.15, cacheWrite: 0 },
	},
	"gemini-4-hydrogen": {
		id: "gemini-4-hydrogen",
		provider: "google",
		api: "google-generative-ai",
		contextWindow: 1_048_576,
		explicitCacheWrite: false,
		headSnapshotCache: true,
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.025,
		cost: { input: 1.5, output: 7.5, cacheRead: 0.075, cacheWrite: 0 },
	},
	"gemini-3.1-pro-preview": {
		id: "gemini-3.1-pro-preview",
		provider: "google",
		api: "google-generative-ai",
		contextWindow: 1_048_576,
		explicitCacheWrite: false,
		headSnapshotCache: true,
		minPrefixTokens: 2_048,
		ttlMs: 300_000,
		spontaneousMissProb: 0.0148,
		cost: { input: 2.0, output: 12.0, cacheRead: 0.2, cacheWrite: 0 },
		tiers: [{ inputTokensAbove: 200_000, input: 4.0, output: 18.0, cacheRead: 0.4, cacheWrite: 0 }],
	},
	"glm-5.3": {
		id: "glm-5.3",
		provider: "hwc-maas",
		api: "openai-completions",
		contextWindow: 1_048_576,
		explicitCacheWrite: false,
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.0885, // multi-replica routing eviction measured across 373 warm calls
		cost: { input: 1.4, output: 4.4, cacheRead: 0.26, cacheWrite: 0 },
	},
	"claude-sonnet-4-5": {
		id: "claude-sonnet-4-5",
		provider: "amazon-bedrock",
		api: "bedrock-converse-stream",
		contextWindow: 200_000,
		explicitCacheWrite: true, // explicit cache_control breakpoints billed at 1.25x input
		minPrefixTokens: 1_024,
		ttlMs: 300_000,
		spontaneousMissProb: 0.002,
		cost: { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 },
	},
};

export function resolveSimModel(rawModelId: string): SimModelSpec {
	if (SIM_MODELS[rawModelId]) return SIM_MODELS[rawModelId]!;
	const lower = rawModelId.toLowerCase();
	if (lower.includes("qwen4")) return SIM_MODELS["qwen4-max"]!;
	if (lower.includes("gemini-4-neon")) return SIM_MODELS["gemini-4-neon"]!;
	if (lower.includes("gemini-4-hydrogen") || lower.includes("flash")) return SIM_MODELS["gemini-4-hydrogen"]!;
	if (lower.includes("gemini-3.1-pro")) return SIM_MODELS["gemini-3.1-pro-preview"]!;
	if (lower.includes("gemini-4")) return SIM_MODELS["gemini-4-carbon"]!;
	if (lower.includes("glm-5")) return SIM_MODELS["glm-5.3"]!;
	if (lower.includes("claude")) return SIM_MODELS["claude-sonnet-4-5"]!;
	return SIM_MODELS["gemini-4-carbon"]!;
}

// ---- Calibrated Block-Hash Tokenizer & KV-Prefix Cache Physics ---- //

/** Empirical fleet average: JSON-serialized wire chars per provider-billed token ~3.5-4.0. */
export const DEFAULT_CHARS_PER_TOKEN = 3.75;
export const DEFAULT_SYS_OVERHEAD_TOKENS = 3_900;
const KV_CACHE_BLOCK_TOKENS = 128;

// ---- Working-set information-loss model (calibrated + bounded assumptions) ----
// Empirical anchor (106 real sessions, 13,638 assistant turns): compact_context recall
// invocations are STANDALONE turns 97.2% of the time (35/36), inline only 2.8%. Natural
// (non-meta) sessions rarely recall explicitly — agents re-read from disk instead. The
// inline fraction is calibrated to that observation; recall is predominantly a dedicated turn.
export const RECALL_INLINE_FRACTION = 0.05;
// Assumed conditional probabilities. NOT directly identifiable from native logs: real
// sessions fold far less aggressively than the counterfactual policies, and explicit recall
// is confounded by meta-task manual recalls. These are bounded via the --sensitivity sweep
// rather than claimed as measured. Provenance: Compact-Bench / Complexity-Trap literature priors.
export const STUB_RECALL_NEED_PROB = 0.28; // P(deep recall | artifact referenced & Tier-0 stubbed & verbatim probe absent)
export const PROSE_RETAIN_BASE = 0.78; // P(prose detail retained at fold depth 1)
export const PROSE_RETAIN_DECAY = 0.72; // multiplicative retention decay per extra fold generation

/**
 * Content-aware subword density estimator, calibrated so JSON-serialized messages average
 * ~3.75 chars/token (fleet hindcast), NOT the chars/4 naive assumption nor the old 5.45
 * JSON ratio which undercounted tokens by ~45%.
 */
export function estimateRealisticSubwordTokens(text: string, charsPerTokenOverride?: number): number {
	if (!text) return 0;
	const base = charsPerTokenOverride ?? DEFAULT_CHARS_PER_TOKEN;
	const trimmed = text.trimStart();
	let ratio = base;
	if (trimmed.startsWith("{") || trimmed.startsWith("[") || text.includes('":')) {
		ratio = base * 0.96; // JSON compresses slightly better than prose in BPE
	} else if (trimmed.startsWith("diff --git") || text.includes("@@ -")) {
		ratio = base * 1.04;
	} else if (text.includes("function ") || text.includes("const ") || text.includes("export ")) {
		ratio = base * 1.02;
	}
	return Math.max(1, Math.ceil(text.length / ratio));
}

/**
 * Chained block-hash prefix tokenizer: serializes the wire stream into blockSizeTokens-sized
 * character windows and chains SHA1 hashes so ANY mid-stream edit invalidates all downstream
 * blocks (exact provider prefix-cache semantics). Static system preamble is hashed separately
 * with a calibrated token overhead (AGENTS.md + tool schemas, ~3.8-6.6k empirically).
 */
export function buildChainedBlockHashes(
	systemPrompt: string,
	wireMessages: readonly unknown[],
	charsPerToken: number,
	staticSysOverheadTokens: number,
	checkPrefixMsgCount?: number,
): { hashes: string[]; sysBlocks: number; totalTokens: number; prefixDigest: string | null; fullDigest: string } {
	const blockChars = Math.max(64, Math.round(KV_CACHE_BLOCK_TOKENS * charsPerToken));
	const hashes: string[] = [];
	let prevHash = "SEED";

	const sysTokens = Math.max(staticSysOverheadTokens, Math.ceil(systemPrompt.length / charsPerToken));
	const sysBlocks = Math.floor(sysTokens / KV_CACHE_BLOCK_TOKENS);
	const sysTag = createHash("sha1").update(systemPrompt).digest("hex").slice(0, 12);
	for (let b = 0; b < sysBlocks; b++) {
		prevHash = createHash("sha1").update(prevHash + "|SYS|" + sysTag + "|" + String(b)).digest("hex").slice(0, 16);
		hashes.push(prevHash);
	}
	let carry = "S".repeat(Math.round((sysTokens - sysBlocks * KV_CACHE_BLOCK_TOKENS) * charsPerToken));
	let prefixDigest: string | null = checkPrefixMsgCount === 0
		? createHash("sha1").update(prevHash + "|TAIL|" + carry).digest("hex").slice(0, 16)
		: null;

	for (let idx = 0; idx < wireMessages.length; idx++) {
		const m = wireMessages[idx];
		const chunk = carry + "\n<<MSG>>" + JSON.stringify(m);
		let offset = 0;
		while (offset + blockChars <= chunk.length) {
			const slice = chunk.slice(offset, offset + blockChars);
			prevHash = createHash("sha1").update(prevHash + "|" + slice).digest("hex").slice(0, 16);
			hashes.push(prevHash);
			offset += blockChars;
		}
		carry = chunk.slice(offset);
		if (checkPrefixMsgCount !== undefined && idx === checkPrefixMsgCount - 1) {
			prefixDigest = createHash("sha1").update(prevHash + "|TAIL|" + carry).digest("hex").slice(0, 16);
		}
	}

	const fullDigest = createHash("sha1").update(prevHash + "|TAIL|" + carry).digest("hex").slice(0, 16);
	const tailTokens = Math.ceil(carry.length / charsPerToken);
	return { hashes, sysBlocks, totalTokens: hashes.length * KV_CACHE_BLOCK_TOKENS + tailTokens, prefixDigest, fullDigest };
}

interface CachedPrefix {
	hashes: string[];
	msgCount: number;
	fullDigest: string;
	lastAccessMs: number;
}

/**
 * Provider-realistic KV-prefix cache:
 * - min cacheable prefix (1024/2048 tok) gates BOTH reads and writes
 * - sliding TTL refreshed on hit; expired prefix = cold write
 * - seeded spontaneous replica/capacity misses at empirical per-model rates
 * - explicit 1.25x cacheWrite (Anthropic/Bedrock) vs implicit 1.0x input (Gemini/Qwen/GLM)
 * - >200k tiered pricing cliffs (gemini-3.1-pro-preview doubles input+cacheRead rates)
 */
export class KvPrefixCacheSimulator {
	private prefixes = new Map<string, CachedPrefix>();

	public evaluateCall(
		model: SimModelSpec,
		systemPrompt: string,
		messages: readonly unknown[],
		opts?: {
			outputTokens?: number;
			nowMs?: number;
			rng?: () => number;
			stochasticEviction?: boolean;
			ttlExpired?: boolean;
			charsPerTokenOverride?: number;
			staticSysOverheadTokens?: number;
		},
	) {
		const cpt = opts?.charsPerTokenOverride ?? DEFAULT_CHARS_PER_TOKEN;
		const sysTok = opts?.staticSysOverheadTokens ?? DEFAULT_SYS_OVERHEAD_TOKENS;
		const nowMs = opts?.nowMs ?? 1_700_000_000_000;
		const key = model.provider + ":" + model.id;
		const prev = this.prefixes.get(key);
		const { hashes, sysBlocks, totalTokens, prefixDigest, fullDigest } = buildChainedBlockHashes(
			systemPrompt,
			messages,
			cpt,
			sysTok,
			prev?.msgCount,
		);
		const totalInputTokens = totalTokens;
		// Explicit cache_control (Anthropic/Bedrock) has a real wall-clock TTL (~5 min).
		// Implicit KV caching (Gemini/Qwen/GLM) is best-effort and persists opportunistically:
		// fleet traces show >300s gaps still hit ~98% (median), so eviction is modeled via the
		// empirical spontaneous-miss rate + explicit ttlExpired events, NOT a hard wall-clock bust.
		let warm =
			prev !== undefined &&
			opts?.ttlExpired !== true &&
			(!model.explicitCacheWrite || nowMs - prev.lastAccessMs <= model.ttlMs);

		let spontaneousMiss = false;
		if (
			warm &&
			opts?.stochasticEviction !== false &&
			opts?.rng &&
			model.spontaneousMissProb > 0 &&
			opts.rng() < model.spontaneousMissProb
		) {
			spontaneousMiss = true;
			warm = false;
		}

		let matchedBlocks = 0;
		if (warm && prev) {
			const limit = Math.min(prev.hashes.length, hashes.length);
			while (matchedBlocks < limit && prev.hashes[matchedBlocks] === hashes[matchedBlocks]) {
				matchedBlocks++;
			}
			if (model.headSnapshotCache) {
				const isPureAppend = messages.length >= prev.msgCount && prefixDigest === prev.fullDigest;
				if (!isPureAppend) {
					matchedBlocks = Math.min(matchedBlocks, sysBlocks);
				}
			}
		}

		const candidateRead = matchedBlocks * KV_CACHE_BLOCK_TOKENS;
		const cacheRead =
			totalInputTokens >= model.minPrefixTokens && candidateRead >= model.minPrefixTokens
				? Math.min(candidateRead, totalInputTokens)
				: 0;
		const uncached = Math.max(0, totalInputTokens - cacheRead);

		// Tiered pricing cliff resolution (rates apply to the WHOLE call once crossed)
		let rates = model.cost;
		let crossedTierCliff = false;
		if (model.tiers) {
			for (const tier of model.tiers) {
				if (totalInputTokens > tier.inputTokensAbove) {
					rates = tier;
					crossedTierCliff = true;
				}
			}
		}

		let cacheWrite = 0;
		let input = uncached;
		if (model.explicitCacheWrite && rates.cacheWrite > 0 && totalInputTokens >= model.minPrefixTokens) {
			cacheWrite = uncached;
			input = 0;
		}
		const output = opts?.outputTokens ?? 180;

		const costInput = (input / 1_000_000) * rates.input;
		const costRead = (cacheRead / 1_000_000) * rates.cacheRead;
		const costWrite = (cacheWrite / 1_000_000) * rates.cacheWrite;
		const costOutput = (output / 1_000_000) * rates.output;

		if (totalInputTokens >= model.minPrefixTokens) {
			this.prefixes.set(key, { hashes, msgCount: messages.length, fullDigest, lastAccessMs: nowMs });
		}

		return {
			totalInputTokens,
			uncachedTokens: uncached,
			crossedTierCliff,
			spontaneousMiss,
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
					total: costInput + costRead + costWrite + costOutput,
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
				detail: "two consecutive assistant messages at idx " + (i - 1) + " and " + i,
			});
		}
		prevRole = m.role;
		if (m.role === "assistant") {
			if (pendingToolCalls.size > 0) {
				issues.push({
					turn,
					kind: "unpaired_tool_call",
					detail: "assistant at idx " + i + " arrived while toolCalls [" + Array.from(pendingToolCalls).join(",") + "] lacked toolResults",
				});
				pendingToolCalls.clear();
			}
			const blocks = Array.isArray(m.content) ? m.content : [];
			if (blocks.length === 0) {
				issues.push({ turn, kind: "empty_message", detail: "empty assistant message at idx " + i });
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
					detail: "toolResult at idx " + i + " references unknown/dropped toolCallId=" + tcId,
				});
			}
			pendingToolCalls.delete(tcId);
		}
	}

	if (pendingToolCalls.size > 0) {
		issues.push({
			turn,
			kind: "unpaired_tool_call",
			detail: "end of projection still missing toolResults for [" + Array.from(pendingToolCalls).join(",") + "]",
		});
	}
	return issues;
}

// ---- Compact-Bench Artifact Extractor A(T) ---- //

const ARTIFACT_PATH_RE = /(?:^|[\s"'(\[])([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)+\.(?:ts|tsx|js|py|rs|go|json|toml|md|yaml|yml))/g;
const ARTIFACT_SYM_RE = /\b(?:function|class|interface|struct|enum|fn|def)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b/g;

export function extractArtifacts(text: string, maxCount = 6): string[] {
	const found = new Set<string>();
	for (const m of text.matchAll(ARTIFACT_PATH_RE)) {
		const parts = m[1]!.split("/");
		found.add(parts[parts.length - 1]!);
		if (found.size >= maxCount) return [...found];
	}
	for (const m of text.matchAll(ARTIFACT_SYM_RE)) {
		found.add(m[1]!);
		if (found.size >= maxCount) return [...found];
	}
	return [...found];
}

// ---- Simulated Agent Policies (Closed-Loop on [m] Trailers Only) ---- //

export type AgentPolicyName =
	| "baseline-none" // unmanaged raw trajectory (native overflow backstop only)
	| "masking-only" // JetBrains observation-masking archetype: Tier 0 stubs, summarize only when forced
	| "summary-only" // standard self-summarization archetype: prose folds at threshold, never masks
	| "reactive-15pct" // pi-sawtooth reactive: two-regime curation at >=15% soft budget
	| "opportunistic-v2" // pi-sawtooth full: + below-gate Tier 0 / cold-cache free folds
	| "lazy-gate-hugger"; // ignores soft warnings until 20% CURATE GATE fires

interface ParsedMeterSignal {
	overSoft: boolean;
	gateActive: boolean;
	opportunistic: boolean;
	coldCacheOpp: boolean;
	suggestedArgs: Record<string, unknown> | null;
	hotTailStartId: number | null;
	bulkyOutlierIds: Array<{ id: number; tokEst: number }>;
	rawTail: string;
}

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

	const htMatch = /hot tail >=#(\d+)/.exec(tail);
	const hotTailStartId = htMatch ? Number(htMatch[1]) : null;
	const bulkyOutlierIds: Array<{ id: number; tokEst: number }> = [];
	for (const m of tail.matchAll(/#(\d+)\(~([\d.]+)k\)/g)) {
		bulkyOutlierIds.push({ id: Number(m[1]), tokEst: Math.round(parseFloat(m[2]!) * 1_000) });
	}

	const base: ParsedMeterSignal = {
		overSoft, gateActive, opportunistic, coldCacheOpp,
		suggestedArgs: null, hotTailStartId, bulkyOutlierIds, rawTail: tail,
	};

	const callIdx = tail.lastIndexOf("compact_context(");
	if (callIdx < 0) return { signal: base };

	const startBrace = tail.indexOf("{", callIdx);
	if (startBrace < 0) {
		return { signal: base, parseError: "missing '{' in compact_context(...) suggestion: " + tail.slice(callIdx, callIdx + 120) };
	}
	let depth = 0;
	let inStr = false;
	let esc = false;
	let endBrace = -1;
	for (let i = startBrace; i < tail.length; i++) {
		const ch = tail[i]!;
		if (esc) { esc = false; continue; }
		if (ch === "\\") { esc = true; continue; }
		if (ch === '"') { inStr = !inStr; continue; }
		if (!inStr) {
			if (ch === "{") depth++;
			else if (ch === "}") {
				depth--;
				if (depth === 0) { endBrace = i; break; }
			}
		}
	}
	if (endBrace < 0) {
		return { signal: base, parseError: "unbalanced braces in suggestedCallArg: " + tail.slice(startBrace, startBrace + 120) };
	}

	const objLiteral = tail.slice(startBrace, endBrace + 1);
	const jsonReady = objLiteral.replace(/([{,]\s*)(replaces|edits|summary|recall|grep|maxChars)\s*:/g, '$1"$2":');
	try {
		const parsed = JSON.parse(jsonReady) as Record<string, unknown>;
		return { signal: { ...base, suggestedArgs: parsed } };
	} catch (err) {
		return { signal: base, parseError: "JSON parse failed on '" + jsonReady + "': " + String(err) };
	}
}

function isPureStubArgs(args: Record<string, unknown>): boolean {
	const rep = args.replaces as [number, number] | undefined;
	if (rep && rep[0] === rep[1] && !args.summary) return true;
	if (Array.isArray(args.edits)) {
		const edits = args.edits as Array<{ replaces?: [number, number]; summary?: string }>;
		return edits.length > 0 && edits.every((e) => e.replaces && e.replaces[0] === e.replaces[1] && !e.summary);
	}
	return false;
}

function hydrateSummaryPlaceholders(args: Record<string, unknown>, turn: number): Record<string, unknown> {
	const clone = JSON.parse(JSON.stringify(args)) as Record<string, unknown>;
	const synthSummary = (span: unknown) =>
		"[Condensed " + JSON.stringify(span) + " @ t" + turn + "] Paths: src/core.ts, src/api.ts, extensions/session-bridge.ts. " +
		"Symbols: NativeSessionBridge, buildSessionProjection, validateWire. Decisions: validated schema & cache invariants; " +
		"Tier 0 stubs preserve toolCallId pairing. Verified: tsc --noEmit exit 0, 43/43 tests green. Next: continue implementation.";
	if (clone.summary === "...") clone.summary = synthSummary(clone.replaces);
	if (Array.isArray(clone.edits)) {
		for (const item of clone.edits as Array<Record<string, unknown>>) {
			if (item.summary === "...") item.summary = synthSummary(item.replaces);
		}
	}
	return clone;
}

// ---- Workload Event Stream & Telemetry ---- //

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
	gapMs?: number;
	outputTokens?: number;
	producedArtifacts?: string[];
	referencedArtifacts?: string[];
	isRecovery?: boolean;
}

export interface SimRunTelemetry {
	scenario: string;
	policy: AgentPolicyName;
	seed: number;
	turns: number; // original workload steps
	executedTurns: number; // including elongated recovery turns
	elongatedTurns: number;
	elongationPct: number;
	totalInputTokens: number;
	totalCacheReadTokens: number;
	totalUncachedTokens: number;
	totalOutputTokens: number;
	summaryGenOutputTokens: number;
	refetchInjectedTokens: number;
	cacheHitPct: number;
	totalCostUsd: number;
	costPerTurnUsd: number;
	costPerTaskStepUsd: number;
	peakRealCtx: number;
	finalRealCtx: number;
	peakMeterDriftPct: number;
	compactionsStaged: number;
	tier0ZeroTokStubs: number;
	sawtoothRangeFolds: number;
	recallCalls: number;
	gateBlocks: number;
	nativeEmergencyCompactions: number;
	tierCliffTurns: number;
	spontaneousMisses: number;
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

interface TrackedArtifact {
	key: string;
	snippet: string;
	entryId: number;
	turn: number;
	lastRefetch: number;
}

export async function runSimulation(opts: {
	scenario: string;
	policy: AgentPolicyName;
	steps: readonly WorkloadStep[];
	initialModel?: string;
	initialModelSpec?: SimModelSpec;
	extensionFactory?: (pi: any) => void;
	rootDir?: string;
	keepFiles?: boolean;
	seed?: number;
	stochasticEviction?: boolean;
	informationLoss?: boolean;
	sysOverheadTokens?: number;
	charsPerTokenOverride?: number;
	stubRecallNeedProb?: number;
	recallInlineFraction?: number;
	proseRetainBase?: number;
	proseRetainDecay?: number;
}): Promise<SimRunTelemetry> {
	const ownRoot = !opts.rootDir;
	const root = opts.rootDir ?? mkdtempSync(join(tmpdir(), "sawtooth-sim-"));
	const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
	process.env.PI_CODING_AGENT_DIR = join(root, "agent");

	const seed = opts.seed ?? 1337;
	const rng = createRng(seed);
	const infoLoss = opts.informationLoss !== false;
	const cpt = opts.charsPerTokenOverride ?? DEFAULT_CHARS_PER_TOKEN;
	const sysOverhead = opts.sysOverheadTokens ?? DEFAULT_SYS_OVERHEAD_TOKENS;

	const cwd = join(root, "workspace");
	const sessDir = join(root, "agent", "sessions", "--workspace--");
	let sm = SessionManager.create(cwd, sessDir);
	let currentModel: SimModelSpec = opts.initialModelSpec ?? resolveSimModel(opts.initialModel ?? "qwen4-max");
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
			registerTool(def: any) { toolsMap.set(def.name, def); },
			appendEntry(customType: string, data?: unknown) { sm.appendCustomEntry(customType, data); },
		};
		(opts.extensionFactory ?? sawtoothExtension)(pi as any);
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
	let summaryGenOutputTokens = 0;
	let refetchInjectedTokens = 0;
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
	let tierCliffTurns = 0;
	let spontaneousMisses = 0;
	let firstSystemPrompt: string | null = null;
	let systemPromptMutations = 0;
	let meterParseFailures = 0;
	let executedTurns = 0;
	let elongatedTurns = 0;
	let summaryDepth = 0;
	const wireIssues: WireValidationIssue[] = [];
	const artifacts = new Map<string, TrackedArtifact>();
	const stubbedEntryIds = new Set<number>();

	const nativeEmergencyCeiling = (m: SimModelSpec) =>
		m.contextWindow >= 1_000_000 ? m.contextWindow - 780_000 : Math.round(m.contextWindow * 0.85);

	// Dynamic queue: recovery turns (trajectory elongation) are unshifted ahead of the next workload step.
	const queue: WorkloadStep[] = opts.steps.map((s) => ({ ...s }));
	let clockMs = 1_775_000_000_000;
	let workloadIdx = 0;

	try {
		while (queue.length > 0) {
			const step = queue.shift()!;
			const turnNum = executedTurns + 1;
			if (!step.isRecovery) workloadIdx++;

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

			if (step.switchModelTo) {
				const prevModel = currentModel;
				currentModel = resolveSimModel(step.switchModelTo);
				ctx.model = currentModel;
				sm.appendModelChange(currentModel.provider, currentModel.id);
				await emit("model_select", {
					type: "model_select",
					model: currentModel,
					previousModel: prevModel,
					source: "set",
				});
			}

			clockMs += step.gapMs ?? 6_000;

			if (step.userPrompt) {
				const uMsg: UserMessage = {
					role: "user",
					content: [{ type: "text", text: step.userPrompt }],
					timestamp: clockMs,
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
			if (firstSystemPrompt === null) firstSystemPrompt = transcriptPrompt;
			else if (transcriptPrompt !== firstSystemPrompt) systemPromptMutations += 1;

			// 2. Inspect projected context BEFORE LLM call (exact model view)
			const projection = sm.buildSessionProjection();
			const issues = validateProjectedWireMessages(turnNum, projection.messages);
			if (issues.length > 0) wireIssues.push(...issues);

			// 2b. Closed-loop working-set information-loss check (Complexity Trap + Compact-Bench).
			// Referenced artifacts whose verbatim detail was masked/folded may require recall or disk re-read.
			if (infoLoss && !step.isRecovery && step.referencedArtifacts && step.referencedArtifacts.length > 0) {
				const projText = JSON.stringify(projection.messages);
				for (const artKey of step.referencedArtifacts) {
					const tracked = artifacts.get(artKey);
					if (!tracked || workloadIdx - tracked.lastRefetch <= 10) continue;
					const probe = tracked.snippet.slice(0, 80);
					if (probe.length >= 20 && projText.includes(probe)) continue; // still verbatim in context

					const stubVisible = projText.includes("recall:[") && (stubbedEntryIds.has(tracked.entryId) || projText.includes(artKey));
					tracked.lastRefetch = workloadIdx;
					if (stubVisible) {
						// Tier 0 structural stub: schema/signature survives; 28% of references need deep lines.
						if (rng() < (opts.stubRecallNeedProb ?? STUB_RECALL_NEED_PROB)) {
							if (rng() < (opts.recallInlineFraction ?? RECALL_INLINE_FRACTION)) {
								step.recallSpan = [tracked.entryId, tracked.entryId];
								step.recallGrep = artKey.slice(0, 24);
							} else {
								elongatedTurns++;
								queue.unshift({
									toolName: "codemode",
									toolOutput: "",
									isRecovery: true,
									recallSpan: [tracked.entryId, tracked.entryId],
									recallGrep: artKey.slice(0, 24),
									outputTokens: 65,
									gapMs: 2_500,
								});
							}
						}
					} else {
						// Prose-summary loss: retention decays p(d) = 0.78 * 0.72^(d-1) across fold generations.
						const pRetain = (opts.proseRetainBase ?? PROSE_RETAIN_BASE) * Math.pow(opts.proseRetainDecay ?? PROSE_RETAIN_DECAY, Math.max(1, summaryDepth) - 1);
						if (rng() > pRetain) {
							elongatedTurns++;
							queue.unshift({
								toolName: "read",
								toolOutput: tracked.snippet,
								isRecovery: true,
								outputTokens: 140,
								gapMs: 3_200,
							});
						}
					}
				}
			}

			// Read last [m] trailer visible to the agent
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
			const lastVisibleText = projection.messages.length > 0 ? JSON.stringify(projection.messages[projection.messages.length - 1]) : "";
			const { signal, parseError } = parseSuggestedCallFromMeter(lastRawBlockText || lastVisibleText);
			if (parseError && opts.policy !== "baseline-none") meterParseFailures += 1;

			// Policy decision engine (observes ONLY the [m] trailer, like a real LLM agent)
			let curateArgsToRun: Record<string, unknown> | null = null;
			const pol = opts.policy;
			if (pol === "reactive-15pct") {
				if ((signal.overSoft || signal.gateActive) && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			} else if (pol === "opportunistic-v2") {
				if ((signal.overSoft || signal.gateActive || signal.opportunistic || signal.coldCacheOpp) && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			} else if (pol === "lazy-gate-hugger") {
				if (signal.gateActive && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				}
			} else if (pol === "masking-only") {
				// Observation masking first-line defense: stub bulky outliers whenever cheap;
				// prose summary ONLY when the hard gate forces it.
				if (signal.gateActive && signal.suggestedArgs) {
					curateArgsToRun = hydrateSummaryPlaceholders(signal.suggestedArgs, turnNum);
				} else if (signal.suggestedArgs && isPureStubArgs(signal.suggestedArgs) && (signal.overSoft || signal.opportunistic || signal.coldCacheOpp)) {
					curateArgsToRun = signal.suggestedArgs;
				} else if ((signal.opportunistic || signal.overSoft) && signal.bulkyOutlierIds.length > 0) {
					const top = signal.bulkyOutlierIds[0]!;
					curateArgsToRun = { replaces: [top.id, top.id] };
				}
			} else if (pol === "summary-only") {
				// Standard self-summarization: never masks individual observations; folds the
				// whole prefix [0..hotTailCutoff] into prose once the soft budget is crossed.
				if (signal.overSoft || signal.gateActive) {
					const suggestedEnd = (signal.suggestedArgs?.replaces as [number, number] | undefined)?.[1];
					const end = signal.hotTailStartId !== null ? signal.hotTailStartId - 1 : (suggestedEnd ?? 0);
					if (end >= 1) {
						curateArgsToRun = hydrateSummaryPlaceholders({ replaces: [0, end], summary: "..." }, turnNum);
					}
				}
			}

			// Output token cost: prose summaries cost real generation tokens; Tier 0 stubs ~16 call-emission tokens.
			let simOutputTokens = step.outputTokens ?? 160;
			let proseSummaryLen = 0;
			if (curateArgsToRun) {
				if (typeof curateArgsToRun.summary === "string") proseSummaryLen = curateArgsToRun.summary.length;
				else if (Array.isArray(curateArgsToRun.edits)) {
					for (const e of curateArgsToRun.edits as Array<{ summary?: string }>) {
						if (typeof e.summary === "string") proseSummaryLen += e.summary.length;
					}
				}
				if (proseSummaryLen > 0) {
					const genTok = Math.ceil(proseSummaryLen / 3.8) + 25;
					simOutputTokens += genTok;
					summaryGenOutputTokens += genTok;
				} else {
					simOutputTokens += 16;
				}
			}

			// 3. Simulate LLM call & KV-Prefix Cache Physics
			const llmCall = kv.evaluateCall(currentModel, transcriptPrompt, projection.messages.map(cleanWire), {
				outputTokens: simOutputTokens,
				nowMs: clockMs,
				rng,
				stochasticEviction: opts.stochasticEviction,
				ttlExpired: step.ttlExpired,
				charsPerTokenOverride: cpt,
				staticSysOverheadTokens: sysOverhead,
			});
			if (llmCall.crossedTierCliff) tierCliffTurns++;
			if (llmCall.spontaneousMiss) spontaneousMisses++;

			// Meter accuracy drift vs previous turn's reported ctx (non-estimate meters only)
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
			executedTurns++;

			// 4. Assistant message appended BEFORE tool execution (exact Pi AgentSession ordering)
			const callId = "call_" + turnNum;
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
				timestamp: clockMs + 100,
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
				if (errBoundary?.entries?.length) applyDraftsToSessionManager(sm, errBoundary.entries, finalRealCtx);
				continue;
			}

			// 5. tool_call hook (CURATE GATE enforcement)
			const gateRes = await emit("tool_call", {
				type: "tool_call",
				toolCallId: callId,
				toolName: "codemode",
				input: (assistantMsg.content[0] as any).arguments,
			});

			let toolResultText = step.toolOutput;
			let toolIsError = Boolean(step.isError);

			if (gateRes?.block) {
				gateBlocks++;
				toolResultText = String(gateRes.reason ?? "Blocked by CURATE GATE");
				toolIsError = true;
			} else {
				const compactTool = toolsMap.get("compact_context");
				if (step.recallSpan && opts.policy !== "baseline-none" && compactTool) {
					const rRes = await compactTool.execute(
						"sub_recall_" + turnNum,
						{ recall: step.recallSpan, ...(step.recallGrep ? { grep: step.recallGrep } : {}) },
						undefined,
						undefined,
						ctx,
					);
					recallCalls++;
					const recalledTxt = String(rRes?.content?.[0]?.text ?? "").slice(0, 4_200);
					if (recalledTxt) {
						refetchInjectedTokens += Math.ceil(recalledTxt.length / cpt);
						toolResultText = recalledTxt + (toolResultText ? "\n" + toolResultText : "");
					}
				}
				if (curateArgsToRun && compactTool) {
					const cRes = await compactTool.execute("sub_compact_" + turnNum, curateArgsToRun, undefined, undefined, ctx);
					if (!cRes?.isError) {
						compactionsStaged++;
						const rep = curateArgsToRun.replaces as [number, number] | undefined;
						if (rep && rep[0] === rep[1] && !curateArgsToRun.summary) {
							tier0ZeroTokStubs++;
							stubbedEntryIds.add(rep[0]);
						} else if (Array.isArray(curateArgsToRun.edits)) {
							const edits = curateArgsToRun.edits as Array<{ replaces?: [number, number]; summary?: string }>;
							const allStubs = edits.every((e) => e.replaces && e.replaces[0] === e.replaces[1] && !e.summary);
							if (allStubs) {
								tier0ZeroTokStubs++;
								for (const e of edits) if (e.replaces) stubbedEntryIds.add(e.replaces[0]);
							} else {
								sawtoothRangeFolds++;
								summaryDepth++;
							}
						} else {
							sawtoothRangeFolds++;
							summaryDepth++;
						}
					}
				}
			}

			// 6. toolResult + turn_end boundary commit
			const trMsg: ToolResultMessage = {
				role: "toolResult",
				toolCallId: callId,
				toolName: "codemode",
				content: [{ type: "text", text: toolResultText }],
				isError: toolIsError,
				timestamp: clockMs + 200,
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
			if (boundaryRes?.entries?.length) applyDraftsToSessionManager(sm, boundaryRes.entries, finalRealCtx);

			// Register produced artifacts with their bridge int-id (max #id from fresh meter tail)
			if (!step.isRecovery && step.producedArtifacts && step.producedArtifacts.length > 0 && toolResultText.length >= 1_200 && !toolIsError) {
				const afterProj = sm.buildSessionProjection().messages;
				let maxIntId = 0;
				for (let mi = afterProj.length - 1; mi >= 0; mi--) {
					const txt = JSON.stringify(afterProj[mi]);
					const mm = /#0\.\.(\d+)/.exec(txt);
					if (mm) { maxIntId = Number(mm[1]); break; }
				}
				for (const art of step.producedArtifacts) {
					artifacts.set(art, {
						key: art,
						snippet: toolResultText.slice(0, 3_200),
						entryId: maxIntId,
						turn: workloadIdx,
						lastRefetch: workloadIdx,
					});
				}
			}

			// 7. Native Pi emergency overflow compaction backstop
			if (finalRealCtx >= nativeEmergencyCeiling(currentModel)) {
				const branch = sm.getBranch();
				const msgEntries = branch.filter((e) => e.type === "message");
				let keptIdx = Math.max(0, msgEntries.length - 14);
				// Never split a toolCall/toolResult pair: the kept span must not begin with an
				// orphaned toolResult, so back the boundary up to the preceding assistant/user.
				const roleOf = (e: any) => e.message?.role ?? e.role;
				while (keptIdx > 0 && roleOf(msgEntries[keptIdx]) === "toolResult") keptIdx--;
				const keptEntry = msgEntries[keptIdx];
				if (keptEntry) {
					sm.appendCompaction(
						"[Native Pi emergency compaction @ t" + turnNum + ": summarized prefix before " + keptEntry.id + "]",
						keptEntry.id,
						finalRealCtx,
					);
					nativeEmergencyCompactions++;
					summaryDepth += 2;
					await emit("session_compact", { type: "session_compact" });
				}
			}
		}

		const finalIssues = validateProjectedWireMessages(executedTurns + 1, sm.buildSessionProjection().messages);
		if (finalIssues.length > 0) wireIssues.push(...finalIssues);

		const sessionFile = sm.getSessionFile() ?? "";
		const origSteps = opts.steps.length;
		return {
			scenario: opts.scenario,
			policy: opts.policy,
			seed,
			turns: origSteps,
			executedTurns,
			elongatedTurns,
			elongationPct: origSteps > 0 ? Math.round((elongatedTurns / origSteps) * 1000) / 10 : 0,
			totalInputTokens,
			totalCacheReadTokens,
			totalUncachedTokens,
			totalOutputTokens,
			summaryGenOutputTokens,
			refetchInjectedTokens,
			cacheHitPct: totalInputTokens > 0 ? Math.round((totalCacheReadTokens / totalInputTokens) * 1000) / 10 : 0,
			totalCostUsd: Math.round(totalCostUsd * 1000) / 1000,
			costPerTurnUsd: executedTurns > 0 ? Math.round((totalCostUsd / executedTurns) * 10000) / 10000 : 0,
			costPerTaskStepUsd: origSteps > 0 ? Math.round((totalCostUsd / origSteps) * 10000) / 10000 : 0,
			peakRealCtx,
			finalRealCtx,
			peakMeterDriftPct: Math.round(peakMeterDriftPct * 1000) / 10,
			compactionsStaged,
			tier0ZeroTokStubs,
			sawtoothRangeFolds,
			recallCalls,
			gateBlocks,
			nativeEmergencyCompactions,
			tierCliffTurns,
			spontaneousMisses,
			systemPromptMutations,
			meterParseFailures,
			wireIssues,
			sessionFile,
		};
	} finally {
		if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
		if (ownRoot && !opts.keepFiles) rmSync(root, { recursive: true, force: true });
	}
}

// ---- Empirical Working-Set Locality Sampler (fleet n=14,263: p50=2t p75=7t p90=24t p95=51t) ---- //

function sampleLocalityReference(
	history: Array<{ turn: number; key: string }>,
	curTurn: number,
	rng: () => number,
): string[] {
	if (history.length === 0 || rng() > 0.55) return [];
	const u = rng();
	let lag: number;
	if (u < 0.50) lag = 1 + Math.floor(rng() * 3);
	else if (u < 0.75) lag = 4 + Math.floor(rng() * 5);
	else if (u < 0.90) lag = 9 + Math.floor(rng() * 17);
	else if (u < 0.96) lag = 26 + Math.floor(rng() * 28);
	else lag = 54 + Math.floor(rng() * 90);
	const desired = Math.max(0, curTurn - lag);
	let best = history[0]!;
	let bestDist = Math.abs(best.turn - desired);
	for (const item of history) {
		const d = Math.abs(item.turn - desired);
		if (d < bestDist) { best = item; bestDist = d; }
	}
	return [best.key];
}

// ---- Realistic Synthetic Workload Generators ---- //

export function buildLongHorizonCodingWorkload(turns = 220): WorkloadStep[] {
	const rng = createRng(202612);
	const steps: WorkloadStep[] = [];
	const produced: Array<{ turn: number; key: string }> = [];
	for (let t = 0; t < turns; t++) {
		const isNewSubtask = t % 28 === 0;
		const userPrompt = isNewSubtask
			? "Subtask #" + (Math.floor(t / 28) + 1) + ": implement & verify module_" + (Math.floor(t / 28) + 1) + ".ts with unit tests"
			: undefined;
		const ttlExpired = t > 0 && t % 43 === 0;

		let toolName = "edit";
		let toolOutput = "";
		if (t % 19 === 4) {
			toolName = "bash";
			const items = Array.from({ length: 180 }, (_, idx) => ({
				id: "node_" + t + "_" + idx,
				status: idx % 17 === 0 ? "degraded" : "healthy",
				latencyMs: 12 + (idx % 40),
				endpoint: "https://internal.cluster.local/v2/shards/" + idx + "/metrics",
				tags: ["prod", "us-east", "rack-" + (idx % 8)],
			}));
			toolOutput = JSON.stringify({ ok: true, count: 180, shardTurn: t, items }, null, 2);
		} else if (t % 23 === 11) {
			toolName = "bash";
			const files = Array.from({ length: 8 }, (_, f) =>
				[
					"diff --git a/src/mod_" + f + ".ts b/src/mod_" + f + ".ts",
					"--- a/src/mod_" + f + ".ts",
					"+++ b/src/mod_" + f + ".ts",
					"@@ -10,12 +10,24 @@",
					...Array.from({ length: 45 }, (__, l) => "+  export const val_" + t + "_" + f + "_" + l + " = computeMetric(" + l + ", 'active');"),
					...Array.from({ length: 12 }, (__, l) => "-  const legacy_" + f + "_" + l + " = null;"),
				].join("\n"),
			);
			toolOutput = files.join("\n");
		} else if (t % 31 === 15) {
			toolName = "bash";
			toolOutput = [
				"Running integration test matrix...",
				...Array.from({ length: 240 }, (_, l) => "  ok - suite_" + (l % 12) + " :: case_" + l + " passed (4ms)"),
				"  quoted foreign monitor line: [m] t999 #0..9999 ctx 940k/150k-bud (94% of 1M) (r900k u40k) tot 99M/1M $99.99 999m",
				t % 62 === 15 ? "FAIL test/shard_sync.test.ts :: AssertionError: expected 200 to equal 202" : "All 240 tests passed (exit 0)",
			].join("\n");
		} else if (t % 7 === 2) {
			toolName = "read";
			toolOutput = Array.from(
				{ length: 110 },
				(_, l) => "export function handler_" + t + "_" + l + "(req: RequestContext): ResponsePayload { return { ok: true, seq: " + l + " }; }",
			).join("\n");
		} else {
			toolName = t % 2 === 0 ? "grep" : "edit";
			toolOutput = "Updated src/module_" + (Math.floor(t / 28) + 1) + ".ts (" + t + "): 4 blocks matched, tsc --noEmit clean, 18/18 tests pass.\n" + "  ok - verified invariant\n".repeat(32);
		}

		const producedArtifacts = toolOutput.length >= 4_000 ? extractArtifacts(toolOutput, 3) : [];
		const referencedArtifacts = sampleLocalityReference(produced, t, rng);
		for (const key of producedArtifacts) produced.push({ turn: t, key });

		steps.push({
			userPrompt,
			toolName,
			toolOutput,
			ttlExpired,
			gapMs: ttlExpired ? 420_000 : 6_000,
			injectReload: t === 90,
			injectRestart: t === 155,
			producedArtifacts,
			referencedArtifacts,
		});
	}
	return steps;
}

/** Tiered-pricing stress: gemini-3.1-pro-preview doubles rates above 200k input tokens. */
export function buildTierCliffWorkload(turns = 170): WorkloadStep[] {
	const rng = createRng(99102);
	const steps: WorkloadStep[] = [];
	const produced: Array<{ turn: number; key: string }> = [];
	for (let t = 0; t < turns; t++) {
		const isOutlier = t % 14 === 0;
		let toolOutput: string;
		if (isOutlier) {
			const files = Array.from({ length: 7 }, (_, f) =>
				[
					"diff --git a/src/engine_" + f + ".rs b/src/engine_" + f + ".rs",
					"@@ -20,10 +20,18 @@",
					...Array.from({ length: 60 }, (__, l) => "+    pub fn stage_" + t + "_" + f + "_" + l + "(ctx: &mut Engine) -> Result<(), Fault> { Ok(()) }"),
				].join("\n"),
			);
			toolOutput = files.join("\n");
		} else if (t % 3 === 0) {
			toolOutput = Array.from({ length: 100 }, (_, l) => "pub fn kernel_" + t + "_" + l + "(state: &State) -> u64 { state.hash(" + l + ") }").join("\n");
		} else {
			toolOutput = "cargo check clean (" + t + "): 0 warnings.\n" + "  ok - invariant checked\n".repeat(40);
		}
		const producedArtifacts = toolOutput.length >= 4_000 ? extractArtifacts(toolOutput, 3) : [];
		const referencedArtifacts = sampleLocalityReference(produced, t, rng);
		for (const key of producedArtifacts) produced.push({ turn: t, key });
		steps.push({
			userPrompt: t === 0 || t % 35 === 0 ? "Phase " + (Math.floor(t / 35) + 1) + ": optimize engine pipeline" : undefined,
			toolName: "bash",
			toolOutput,
			gapMs: t === 90 ? 390_000 : 6_000,
			ttlExpired: t === 90,
			producedArtifacts,
			referencedArtifacts,
		});
	}
	return steps;
}

export function buildMultiModelChaosWorkload(turns = 110): WorkloadStep[] {
	const base = buildLongHorizonCodingWorkload(turns);
	return base.map((s, idx) => ({
		...s,
		switchModelTo:
			idx === 35 ? "glm-5.3" : idx === 65 ? "claude-sonnet-4-5" : idx === 90 ? "gemini-4-carbon" : undefined,
		injectUpstreamError: idx === 52 || idx === 78,
		injectReload: idx === 40,
		injectRestart: idx === 80,
	}));
}

// ---- Real Session Calibration & De-Folded Workload Extraction ---- //

interface SessionCalibration {
	charsPerToken: number;
	sysOverheadTokens: number;
}

/**
 * Calibrate chars/token from clean turn deltas + turn-1 static system overhead.
 * Uses CONTENT-ONLY serialized chars (matches provider wire payload, excludes usage/cost
 * metadata) — validated against fleet invoices (Law & Kelton hindcast methodology).
 */
function calibrateSessionRecords(recs: Array<Record<string, any>>): SessionCalibration {
	let firstCtx: number | null = null;
	let firstMsgChars = 0;
	let prevCtx: number | null = null;
	let pendingChars = 0;
	let sawEdit = false;
	let sumChars = 0;
	let sumToks = 0;

	for (const r of recs) {
		const rt = r.type;
		if (rt === "compaction" || rt === "context_edit" || (rt === "custom" && r.customType === "sawtooth-edit")) {
			sawEdit = true;
		}
		if (rt !== "message" || !r.message) continue;
		const msg = r.message;
		const cLen = JSON.stringify(msg.content ?? "").length;
		if (msg.role !== "assistant") {
			pendingChars += cLen;
			continue;
		}
		const u = msg.usage;
		const ctx = (u?.input ?? 0) + (u?.cacheRead ?? 0) + (u?.cacheWrite ?? 0);
		if (ctx > 0) {
			if (firstCtx === null) {
				firstCtx = ctx;
				firstMsgChars = pendingChars;
			} else if (prevCtx !== null && !sawEdit && ctx > prevCtx && pendingChars > 200) {
				const dTok = ctx - prevCtx;
				const ratio = dTok / pendingChars;
				if (ratio > 0.05 && ratio < 1.0) {
					sumChars += pendingChars;
					sumToks += dTok;
				}
			}
			prevCtx = ctx;
			sawEdit = false;
		}
		pendingChars = cLen;
	}

	const cpt = sumToks > 0 ? sumChars / sumToks : DEFAULT_CHARS_PER_TOKEN;
	const sysOverheadTokens = Math.max(
		1_500,
		firstCtx !== null ? Math.round(firstCtx - firstMsgChars / cpt) : DEFAULT_SYS_OVERHEAD_TOKENS,
	);
	return { charsPerToken: Math.round(cpt * 1000) / 1000, sysOverheadTokens };
}

function findSessionFile(sidPrefix: string): string | null {
	const sessRoot = join(homedir(), ".pi", "agent", "sessions");
	if (!existsSync(sessRoot)) return null;
	for (const sub of readdirSync(sessRoot, { withFileTypes: true })) {
		if (!sub.isDirectory()) continue;
		const dir = join(sessRoot, sub.name);
		for (const f of readdirSync(dir)) {
			if (f.endsWith(".jsonl") && f.includes(sidPrefix)) return join(dir, f);
		}
	}
	return null;
}

function readSessionRecords(file: string): Array<Record<string, any>> {
	const out: Array<Record<string, any>> = [];
	for (const line of readFileSync(file, "utf8").split("\n")) {
		if (!line.trim()) continue;
		try { out.push(JSON.parse(line)); } catch { /* skip malformed */ }
	}
	return out;
}

/** Strip provider-billing metadata (usage/cost/timestamps) — mirrors convertToLlm wire payload. */
function cleanWire(m: any): any {
	if (!m || typeof m !== "object") return m;
	if (m.role === "toolResult") {
		return { role: "toolResult", toolCallId: m.toolCallId, toolName: m.toolName, content: m.content, isError: m.isError };
	}
	return { role: m.role, content: m.content };
}

export interface HindcastResult {
	sessionId: string;
	calls: number;
	sysOverheadTokens: number;
	charsPerToken: number;
	actualHitPct: number;
	simHitPct: number;
	ctxMapePct: number;
	actualCostUsd: number;
	simCostUsd: number;
	costErrorPct: number;
	totalCalls: number;
	coveragePct: number;
}

/**
 * Phase 0: replay REAL session traces through the KV-cache physics engine and compare against
 * ACTUAL provider-billed usage invoices (ctx MAPE / hit% / cost$) BEFORE counterfactual claims.
 *
 * Unified shadow replay handles BOTH backends:
 * - native v2: context_edit masks (incl. null-drops) + compaction summary/firstKept projection
 * - legacy v1 / mixed migrations: sawtooth-edit custom folds are in-memory only (no native
 *   entries), so we re-anchor projected token mass to the recorded tokensAfterEst ground truth.
 */
export function runHindcastValidation(sessionPrefixes: string[]): HindcastResult[] {
	const results: HindcastResult[] = [];
	for (const prefix of sessionPrefixes) {
		const file = findSessionFile(prefix);
		if (!file) continue;
		const recs = readSessionRecords(file);
		const cal = calibrateSessionRecords(recs);
		const hasNativeEdits = recs.some((r) => r.type === "context_edit");
		// Native-v2 sessions: only score calls AFTER the first compaction, where the projection
		// is unambiguous (summary + kept branch). Pre-compaction v1-portion folds are approximated.
		const firstCompIdx = recs.findIndex((r) => r.type === "compaction");
		let passedFirstComp = firstCompIdx < 0;
		let recIdx = -1;

		const shadow: Array<{ key: string; msg: any }> = [];
		const edits = new Map<string, any>();
		let comp: { firstKept: string; summary: string } | null = null;

		const projectShadow = (): unknown[] => {
			let start = 0;
			const out: unknown[] = [];
			if (comp) {
				const idx = shadow.findIndex((s) => s.key === comp!.firstKept);
				if (idx >= 0) {
					start = idx;
					out.push({ role: "user", content: comp.summary });
				}
			}
			for (let i = start; i < shadow.length; i++) {
				const s = shadow[i]!;
				if (edits.has(s.key)) {
					const rep = edits.get(s.key);
					if (rep === null || rep === undefined) continue;
					out.push(cleanWire({ ...s.msg, content: rep.content ?? rep }));
				} else {
					out.push(cleanWire(s.msg));
				}
			}
			return out;
		};

		const estTokens = (wire: readonly unknown[]): number =>
			buildChainedBlockHashes("CALIBRATED_SYSTEM_PROMPT", wire, cal.charsPerToken, cal.sysOverheadTokens).totalTokens;

		const kv = new KvPrefixCacheSimulator();
		const rng = createRng(42);
		let calls = 0;
		let totalCalls = 0;
		let callIdx = 0;
		let lastAnchorCall = -1000;
		let v1HeadLimit = 50;
		let actualIn = 0, actualCr = 0, actualCost = 0;
		let simIn = 0, simCr = 0, simCost = 0, mapeSum = 0;
		let clockMs = 1_770_000_000_000;

		// Forward-fill the next observed billed ctx per record, to classify v1 fold semantics.
		const nextActualCtx: number[] = new Array(recs.length).fill(0);
		{
			let nxt = 0;
			for (let i = recs.length - 1; i >= 0; i--) {
				const rr = recs[i]!;
				if (rr.type === "message" && rr.message?.role === "assistant") {
					const uu = rr.message.usage;
					const a = (uu?.input ?? 0) + (uu?.cacheRead ?? 0) + (uu?.cacheWrite ?? 0);
					if (a > 0) nxt = a;
				}
				nextActualCtx[i] = nxt;
			}
		}

		for (const r of recs) {
			recIdx++;
			const rt = r.type;
			if (rt === "context_edit") {
				edits.set(r.targetId, r.replacement);
				continue;
			}
			if (rt === "compaction") {
				comp = { firstKept: r.firstKeptEntryId, summary: r.summary ?? "" };
				if (recIdx >= firstCompIdx) passedFirstComp = true;
				lastAnchorCall = callIdx;
				if (!hasNativeEdits) v1HeadLimit = Math.min(v1HeadLimit, callIdx);
				continue;
			}
			if (rt === "custom" && r.customType === "sawtooth-edit") {
				if (!hasNativeEdits) v1HeadLimit = Math.min(v1HeadLimit, callIdx);
				const d = r.data ?? {};
				// Legacy-v1 folds are in-memory only (no native entries) and their int-id spans
				// do not map 1:1 to native append order, so we do NOT splice. Instead we re-anchor
				// the projected token mass to the recorded tokensAfterEst ground truth at every
				// fold boundary; between folds, growth is governed by the calibrated chars/token.
				// Native-v2 folds are already represented by context_edit/compaction entries.
				const tokAfter = typeof d.tokensAfterEst === "number" ? d.tokensAfterEst : null;
				const nextAct = nextActualCtx[recIdx] ?? 0;
				// v1 tokensAfterEst is heterogeneous: full-context estimates vs per-edit deltas.
				// Only re-anchor (and score the following window) when it matches the next billed
				// ctx within 2x — otherwise the fold is a surgical delta we cannot reconstruct.
				const isFullCtxFold = tokAfter !== null && tokAfter > 0 && nextAct > 0 &&
					tokAfter >= nextAct * 0.5 && tokAfter <= nextAct * 2.0;
				if (isFullCtxFold) {
					lastAnchorCall = callIdx;
					const cur = estTokens(projectShadow());
					if (cur > tokAfter! * 1.10) {
						const targetChars = Math.max(400, Math.round((tokAfter - cal.sysOverheadTokens) * cal.charsPerToken));
						let start = 0;
						if (comp) {
							const idx = shadow.findIndex((s) => s.key === comp!.firstKept);
							if (idx >= 0) start = idx;
						}
						let curChars = projectShadow().reduce((s: number, m: any) => s + JSON.stringify(m.content ?? m).length, 0);
						const keepFrom = Math.max(start, shadow.length - 8);
						for (let k = start; k < keepFrom && curChars > targetChars * 1.02; k++) {
							const s = shadow[k]!;
							if (edits.has(s.key)) continue;
							const oldLen = JSON.stringify(s.msg.content ?? s.msg).length;
							if (oldLen > 600) {
								const newLen = Math.max(200, oldLen - (curChars - targetChars));
								shadow[k] = { key: s.key, msg: { ...s.msg, content: "S".repeat(newLen) } };
								curChars -= oldLen - newLen;
							}
						}
					}
				}
				continue;
			}
			if (rt === "custom_message") {
				if (r.display !== false) shadow.push({ key: r.id, msg: { role: "user", content: r.content ?? "" } });
				continue;
			}
			if (rt !== "message" || !r.message) continue;
			const msg = r.message;
			if (msg.role !== "assistant") {
				shadow.push({ key: r.id, msg });
				continue;
			}

			const u = msg.usage;
			const actualCtx = (u?.input ?? 0) + (u?.cacheRead ?? 0) + (u?.cacheWrite ?? 0);
			const ts = typeof msg.timestamp === "number" && msg.timestamp > 0 ? msg.timestamp : clockMs + 8_000;
			clockMs = ts;
			if (actualCtx > 0) totalCalls++;
			callIdx++;

			// Score reconstructible segments only:
			//  - native-v2: post-first-compaction (summary + kept branch is unambiguous)
			//  - legacy-v1: clean-growth head (first 50 calls). Between-fold v1 in-memory state
			//    is pruned by the TranscriptManager beyond what native logs record, so full
			//    trajectory replay is not identifiable; the head validates tokenizer + KV physics.
			const scorable = actualCtx > 0 && (
				hasNativeEdits ? passedFirstComp : callIdx < v1HeadLimit
			);
			if (scorable) {
				const spec = resolveSimModel(String(msg.model ?? "gemini-4-carbon"));
				const sim = kv.evaluateCall(spec, "CALIBRATED_SYSTEM_PROMPT", projectShadow(), {
					outputTokens: u?.output ?? 0,
					nowMs: ts,
					rng,
					// Hindcast reproduces the OBSERVED trajectory in expectation: spontaneous
					// misses use the empirical per-model bust rate (calibrated to fleet invoices);
					// wall-clock TTL no longer double-penalizes implicit providers.
					stochasticEviction: true,
					charsPerTokenOverride: cal.charsPerToken,
					staticSysOverheadTokens: cal.sysOverheadTokens,
				});
				calls++;
				actualIn += actualCtx;
				actualCr += u?.cacheRead ?? 0;
				actualCost += u?.cost?.total ?? 0;
				simIn += sim.totalInputTokens;
				simCr += sim.usage.cacheRead;
				simCost += sim.usage.cost.total;
				mapeSum += Math.abs(sim.totalInputTokens - actualCtx) / actualCtx;
			}

			if (msg.stopReason !== "error" && msg.stopReason !== "aborted") shadow.push({ key: r.id, msg });
		}

		if (calls > 0) {
			results.push({
				sessionId: prefix,
				calls,
				sysOverheadTokens: cal.sysOverheadTokens,
				charsPerToken: cal.charsPerToken,
				actualHitPct: Math.round((actualCr / Math.max(1, actualIn)) * 1000) / 10,
				simHitPct: Math.round((simCr / Math.max(1, simIn)) * 1000) / 10,
				ctxMapePct: Math.round((mapeSum / calls) * 1000) / 10,
				actualCostUsd: Math.round(actualCost * 100) / 100,
				simCostUsd: Math.round(simCost * 100) / 100,
				costErrorPct: Math.round(((simCost - actualCost) / Math.max(0.01, actualCost)) * 1000) / 10,
				totalCalls,
				coveragePct: Math.round((calls / Math.max(1, totalCalls)) * 1000) / 10,
			});
		}
	}
	return results;
}

/**
 * De-folded real-trace workload: preserves real models/switches/gaps/output sizes/raw payloads
 * and A(T) artifact references, but STRIPS historical compact_context turns so counterfactual
 * policies compete on the clean raw trajectory the agent actually experienced.
 */
export function loadRealSessionWorkload(sidPrefix: string, maxTurns = 350): {
	sessionId: string;
	initialModel: string;
	steps: WorkloadStep[];
	charsPerToken: number;
	sysOverheadTokens: number;
} | null {
	const file = findSessionFile(sidPrefix);
	if (!file) return null;
	const recs = readSessionRecords(file);
	const cal = calibrateSessionRecords(recs);

	let sessionId = sidPrefix;
	let initialModel = "";
	let activeModel = "";
	let pendingUser: string | undefined;
	let lastTs = 0;
	let pendingOutputTokens = 160;
	const steps: WorkloadStep[] = [];

	// Map toolCallId -> raw cleaned output; identify pure-compact assistant turns to de-fold.
	const toolOutputs = new Map<string, { text: string; isError: boolean; toolName: string }>();
	const compactOnlyCallIds = new Set<string>();
	for (const r of recs) {
		if (r.type === "session" && typeof r.id === "string") sessionId = r.id;
		if (r.type !== "message" || !r.message) continue;
		const msg = r.message;
		if (msg.role === "toolResult") {
			const txt = Array.isArray(msg.content)
				? msg.content.map((b: any) => b.text ?? "").join("\n")
				: String(msg.content ?? "");
			const rawClean = txt.replace(/\n?\[m\] (?:t\d+|edit|compacted)[\s\S]*$/, "");
			toolOutputs.set(String(msg.toolCallId ?? ""), { text: rawClean, isError: Boolean(msg.isError), toolName: msg.toolName ?? "bash" });
		} else if (msg.role === "assistant" && Array.isArray(msg.content)) {
			const calls = msg.content.filter((b: any) => b?.type === "toolCall");
			if (calls.length > 0 && calls.every((b: any) => b.name === "compact_context" || (b.name === "codemode" && String(b.arguments?.code ?? "").includes("compact_context") && String(b.arguments?.code ?? "").length < 450))) {
				for (const b of calls) compactOnlyCallIds.add(String(b.id ?? ""));
			}
		}
	}

	for (const r of recs) {
		if (r.type === "model_change" && r.modelId) {
			activeModel = String(r.modelId);
			if (!initialModel) initialModel = activeModel;
			continue;
		}
		if (r.type !== "message" || !r.message) continue;
		const msg = r.message;
		if (msg.role === "user") {
			const txt = typeof msg.content === "string"
				? msg.content
				: Array.isArray(msg.content) ? msg.content.map((b: any) => b.text ?? "").join("\n") : "";
			const cleaned = txt.replace(/\n?\[m\] [\s\S]*$/, "").trim();
			if (cleaned) pendingUser = pendingUser ? pendingUser + "\n" + cleaned : cleaned;
			continue;
		}
		if (msg.role !== "assistant") continue;
		if (msg.stopReason === "error" || msg.stopReason === "aborted") continue;

		const mId = String(msg.model ?? activeModel ?? "gemini-4-carbon");
		if (!initialModel) { initialModel = mId; activeModel = mId; }
		const switchModelTo = activeModel && mId !== activeModel ? mId : undefined;
		activeModel = mId;
		pendingOutputTokens = Math.max(40, Number(msg.usage?.output ?? 160));

		const ts = typeof msg.timestamp === "number" ? msg.timestamp : lastTs + 6_000;
		const gapMs = lastTs > 0 && ts > lastTs ? Math.min(3_600_000, ts - lastTs) : 6_000;
		if (ts > 0) lastTs = ts;

		const serializedAssistant = JSON.stringify(msg.content ?? []);
		const referencedArtifacts = extractArtifacts(serializedAssistant, 4);
		const calls = Array.isArray(msg.content) ? msg.content.filter((b: any) => b?.type === "toolCall") : [];
		let pushed = false;
		for (const tc of calls) {
			const tcId = String(tc.id ?? "");
			if (compactOnlyCallIds.has(tcId)) continue;
			const out = toolOutputs.get(tcId);
			if (!out) continue;
			const producedArtifacts = out.text.length >= 1_200 ? extractArtifacts(out.text, 4) : [];
			steps.push({
				userPrompt: pushed ? undefined : pendingUser,
				toolName: out.toolName,
				toolOutput: out.text,
				isError: out.isError,
				ttlExpired: gapMs > 300_000,
				gapMs: pushed ? 1_000 : gapMs,
				switchModelTo: pushed ? undefined : switchModelTo,
				outputTokens: pushed ? 60 : pendingOutputTokens,
				producedArtifacts,
				referencedArtifacts: pushed ? [] : referencedArtifacts,
			});
			pushed = true;
			if (steps.length >= maxTurns) break;
		}
		if (!pushed && calls.length === 0 && pendingUser) {
			// text-only assistant turn: keep as a no-tool step so user prompts are not lost
			steps.push({
				userPrompt: pendingUser,
				toolName: "text_only",
				toolOutput: "",
				gapMs,
				switchModelTo,
				outputTokens: pendingOutputTokens,
			});
			pushed = true;
		}
		pendingUser = undefined;
		if (steps.length >= maxTurns) break;
	}

	if (steps.length < 20) return null;
	return {
		sessionId,
		initialModel: initialModel || "gemini-4-carbon",
		steps,
		charsPerToken: cal.charsPerToken,
		sysOverheadTokens: cal.sysOverheadTokens,
	};
}

// ---- CLI Runner: Hindcast + Multi-Seed Counterfactual Policy Matrix ---- //

interface AggregatedRow {
	policy: AgentPolicyName;
	meanCostUsd: number;
	ciCostUsd: number;
	costPerTaskStepUsd: number;
	meanElongPct: number;
	meanHitPct: number;
	meanPeakK: number;
	folds: string;
	recalls: number;
	cliffTurns: number;
	gates: number;
	health: string;
}

function aggregateRuns(runs: SimRunTelemetry[]): AggregatedRow {
	const mean = (fn: (x: SimRunTelemetry) => number) => runs.reduce((a, x) => a + fn(x), 0) / runs.length;
	const meanCost = mean((x) => x.totalCostUsd);
	const variance = runs.length > 1
		? runs.reduce((a, x) => a + Math.pow(x.totalCostUsd - meanCost, 2), 0) / (runs.length - 1)
		: 0;
	const ci95 = runs.length > 1 ? 1.96 * Math.sqrt(variance / runs.length) : 0;
	const health: string[] = [];
	const wire = runs.reduce((a, x) => a + x.wireIssues.length, 0);
	const parse = runs.reduce((a, x) => a + x.meterParseFailures, 0);
	const sysmut = runs.reduce((a, x) => a + x.systemPromptMutations, 0);
	if (wire > 0) health.push("WIRE=" + wire);
	if (parse > 0) health.push("PARSE=" + parse);
	if (sysmut > 0) health.push("SYSMUT=" + sysmut);
	return {
		policy: runs[0]!.policy,
		meanCostUsd: Math.round(meanCost * 100) / 100,
		ciCostUsd: Math.round(ci95 * 100) / 100,
		costPerTaskStepUsd: Math.round(mean((x) => x.costPerTaskStepUsd) * 10000) / 10000,
		meanElongPct: Math.round(mean((x) => x.elongationPct) * 10) / 10,
		meanHitPct: Math.round(mean((x) => x.cacheHitPct) * 10) / 10,
		meanPeakK: Math.round(mean((x) => x.peakRealCtx) / 1_000),
		folds: Math.round(mean((x) => x.compactionsStaged)) + "(" + Math.round(mean((x) => x.tier0ZeroTokStubs)) + "/" + Math.round(mean((x) => x.sawtoothRangeFolds)) + ")",
		recalls: Math.round(mean((x) => x.recallCalls)),
		cliffTurns: Math.round(mean((x) => x.tierCliffTurns)),
		gates: Math.round(mean((x) => x.gateBlocks)),
		health: health.length === 0 ? "OK" : health.join(","),
	};
}

function printMatrix(title: string, rows: AggregatedRow[]): void {
	console.log("\n=== " + title + " ===");
	const baseCost = rows[0]?.meanCostUsd ?? 1;
	const head = ["policy", "task$", "±95%CI", "vsRaw", "$/step", "+elong%", "hit%", "peakCtx", "folds(T0/R2)", "recalls", ">200k", "gates", "health"];
	const body = rows.map((r) => {
		const delta = baseCost > 0 ? Math.round(((r.meanCostUsd - baseCost) / baseCost) * 1000) / 10 : 0;
		return [
			r.policy,
			"$" + r.meanCostUsd.toFixed(2),
			"±$" + r.ciCostUsd.toFixed(2),
			(delta > 0 ? "+" : "") + delta + "%",
			"$" + r.costPerTaskStepUsd.toFixed(4),
			"+" + r.meanElongPct.toFixed(1) + "%",
			r.meanHitPct.toFixed(1) + "%",
			r.meanPeakK + "k",
			r.folds,
			String(r.recalls),
			String(r.cliffTurns),
			String(r.gates),
			r.health,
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
	const asJson = process.argv.includes("--json");
	const realIdx = process.argv.indexOf("--real");
	const realSid = realIdx >= 0 ? process.argv[realIdx + 1] : undefined;
	const seedIdx = process.argv.indexOf("--seeds");
	const numSeeds = seedIdx >= 0 ? Math.max(1, Number(process.argv[seedIdx + 1] ?? 3)) : fast ? 1 : 3;
	const seeds = Array.from({ length: numSeeds }, (_, i) => 1337 + i * 7919);
	const sensitivity = process.argv.includes("--sensitivity");

	const policies: AgentPolicyName[] = [
		"baseline-none",
		"masking-only",
		"summary-only",
		"reactive-15pct",
		"opportunistic-v2",
		"lazy-gate-hugger",
	];

	const allRuns: SimRunTelemetry[] = [];
	const hindcasts = fast ? [] : runHindcastValidation(["01a27a5f", "01a27c6b", "01a281c8", "01a27b13"]);

	async function runMatrix(scenario: string, steps: readonly WorkloadStep[], initialModel: string, extra?: { charsPerTokenOverride?: number; sysOverheadTokens?: number }): Promise<AggregatedRow[]> {
		const rows: AggregatedRow[] = [];
		for (const policy of policies) {
			const runs: SimRunTelemetry[] = [];
			for (const seed of seeds) {
				const r = await runSimulation({ scenario, policy, steps, initialModel, seed, ...extra });
				runs.push(r);
				allRuns.push(r);
			}
			rows.push(aggregateRuns(runs));
		}
		return rows;
	}

	if (asJson) {
		// JSON mode still executes the full matrix below, then dumps everything at the end.
	} else if (hindcasts.length > 0) {
		console.log("=== PHASE 0: HINDCAST VALIDATION (sim KV-cache vs ACTUAL provider-billed invoices) ===");
		console.log("session   | calls | cov%  | sysTok | chars/tok | actHit% | simHit% | ctxMAPE | actual$ | sim$    | costErr");
		for (const h of hindcasts) {
			console.log([
				h.sessionId.padEnd(9),
				String(h.calls).padEnd(5),
				(h.coveragePct + "%").padEnd(5),
				String(h.sysOverheadTokens).padEnd(6),
				String(h.charsPerToken).padEnd(9),
				(h.actualHitPct + "%").padEnd(7),
				(h.simHitPct + "%").padEnd(7),
				(h.ctxMapePct + "%").padEnd(7),
				("$" + h.actualCostUsd.toFixed(2)).padEnd(7),
				("$" + h.simCostUsd.toFixed(2)).padEnd(7),
				(h.costErrorPct >= 0 ? "+" : "") + h.costErrorPct + "%",
			].join(" | "));
		}
		console.log("cov% = scored/total billed calls. Native-v2 scored post-compaction (unambiguous projection);");
		console.log("legacy-v1 scored on clean-growth head only — between-fold in-memory pruning is not logged,");
		console.log("so full v1 trajectory replay is not identifiable (Law & Kelton: validate where ground truth exists).");
	}

	if (sensitivity) {
		// Bound the assumed info-loss parameters (STUB_RECALL_NEED_PROB, PROSE_RETAIN_BASE)
		// rather than claiming them as measured. Sweep +/-2x need-prob and a plausible
		// retention range on Scenario 1 opportunistic-v2; report the cost/elongation envelope.
		const steps = buildLongHorizonCodingWorkload(240);
		const needGrid = [0.14, 0.28, 0.56];
		const retainGrid = [0.6, 0.78, 0.9];
		console.log("=== INFO-LOSS SENSITIVITY (Scenario 1 long-horizon, opportunistic-v2, " + numSeeds + " seeds) ===");
		console.log("Assumed params swept; inline fraction fixed at calibrated RECALL_INLINE_FRACTION=" + RECALL_INLINE_FRACTION);
		console.log("needProb | retainBase | task$   | +elong% | recalls | hit%  | health");
		const sweepRuns: SimRunTelemetry[] = [];
		for (const need of needGrid) {
			for (const retain of retainGrid) {
				const runs: SimRunTelemetry[] = [];
				for (const seed of seeds) {
					runs.push(await runSimulation({
						scenario: "sensitivity", policy: "opportunistic-v2", steps, initialModel: "qwen4-max", seed,
						stubRecallNeedProb: need, proseRetainBase: retain,
					}));
				}
				const agg = aggregateRuns(runs);
				sweepRuns.push(...runs);
				console.log([
					String(need).padEnd(8), String(retain).padEnd(10),
					("$" + agg.meanCostUsd.toFixed(2)).padEnd(7),
					("+" + agg.meanElongPct.toFixed(1) + "%").padEnd(7),
					String(agg.recalls).padEnd(7), (agg.meanHitPct + "%").padEnd(5), agg.health,
				].join(" | "));
			}
		}
		const costs = sweepRuns.map((r) => r.totalCostUsd);
		const elongs = sweepRuns.map((r) => r.elongationPct);
		console.log("Envelope: task$ $" + Math.min(...costs).toFixed(2) + " .. $" + Math.max(...costs).toFixed(2)
			+ " | elongation +" + Math.min(...elongs).toFixed(1) + "% .. +" + Math.max(...elongs).toFixed(1) + "%");
		console.log("Interpretation: policy cost ranking is robust if the envelope stays below baseline-none;");
		console.log("the absolute recall count scales with needProb, but elongation stays bounded (recovery is a single turn).");
		if (asJson) console.log(JSON.stringify({ sensitivity: sweepRuns }, null, 2));
		return;
	}

	if (realSid) {
		const loaded = loadRealSessionWorkload(realSid, 500);
		if (!loaded) {
			console.error("No real session found matching '" + realSid + "'");
			process.exit(1);
		}
		const rows = await runMatrix("real:" + loaded.sessionId.slice(0, 8), loaded.steps, loaded.initialModel, {
			charsPerTokenOverride: loaded.charsPerToken,
			sysOverheadTokens: loaded.sysOverheadTokens,
		});
		if (!asJson) printMatrix("Real Trace Replay: " + loaded.sessionId.slice(0, 8) + " (" + loaded.initialModel + ", " + loaded.steps.length + "t, " + numSeeds + " seeds)", rows);
	} else {
		const codingSteps = buildLongHorizonCodingWorkload(fast ? 95 : 240);
		const rows1 = await runMatrix("long-horizon-coding", codingSteps, "qwen4-max");
		if (!asJson) printMatrix("Scenario 1: Long-Horizon Coding + Locality + Restart/Reload + Foreign Meters (" + codingSteps.length + "t, qwen4-max, " + numSeeds + " seeds)", rows1);

		const cliffSteps = buildTierCliffWorkload(fast ? 80 : 170);
		const rows2 = await runMatrix("tier-cliff", cliffSteps, "gemini-3.1-pro-preview");
		if (!asJson) printMatrix("Scenario 2: Tiered-Pricing >200k Cliff (" + cliffSteps.length + "t, gemini-3.1-pro-preview 2x >200k, " + numSeeds + " seeds)", rows2);

		const chaosSteps = buildMultiModelChaosWorkload(fast ? 75 : 130);
		const rows3 = await runMatrix("multi-model-chaos", chaosSteps, "gemini-4-carbon");
		if (!asJson) printMatrix("Scenario 3: Multi-Model Chaos (carbon -> glm 8.85% miss -> claude-sonnet 200k 1.25x write -> carbon) + 503s (" + chaosSteps.length + "t, " + numSeeds + " seeds)", rows3);

		if (!fast) {
			for (const sid of ["01a27a5f", "01a27c6b", "01a281c8"]) {
				const loaded = loadRealSessionWorkload(sid, 350);
				if (!loaded) continue;
				const rows = await runMatrix("real:" + sid, loaded.steps, loaded.initialModel, {
					charsPerTokenOverride: loaded.charsPerToken,
					sysOverheadTokens: loaded.sysOverheadTokens,
				});
				if (!asJson) printMatrix("Real Session De-Folded Replay: " + sid + " (" + loaded.initialModel + ", " + loaded.steps.length + "t, cpt=" + loaded.charsPerToken + ", " + numSeeds + " seeds)", rows);
			}
		}
	}

	if (asJson) console.log(JSON.stringify({ hindcasts, runs: allRuns }, null, 2));
}

if (process.argv[1] && process.argv[1].endsWith("sim.ts")) {
	main().catch((err) => {
		console.error(err);
		process.exit(1);
	});
}
