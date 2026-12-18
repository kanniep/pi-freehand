/**
 * Lifecycle & unit tests for pi-sawtooth:
 * - Prompt-section injection (byte-stable, no prompt swap)
 * - Cache-optimal two-regime planner (Regime 1 tail-surgical vs Regime 2 sawtooth fold,
 *   anti-early-head-nibble break-even check, ~24k Hot Tail, AgentFold 18k summary rollup)
 * - Budget-denominated [m] meter (15% soft budget, 3-turn countdown, 20% ceiling)
 * - Auto-snapping [start, end] across toolCall/toolResult boundaries & multi-round compactions
 * - Native compact_context tool (single replaces, batch edits:[...], lossless recall:[start,end] + grep,
 *   automatic archive-ID card tagging, overlap check, in-place toolResult trim, shrink guard)
 * - Post-15% 3-turn grace gate & >=20% ceiling gate (blocks recall-only bypass, allows mutating
 *   codemode prepend + sub-calls, grace cooldown, 2-turn anti-deadlock escape hatch)
 * - Edit adoption via context/turn_end hooks and revert-on-error
 */

import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import sawtoothExtension, {
	buildBreakEvenAdvisory,
	buildGateEscalationNote,
	buildOpportunisticNote,
	buildCompactionLandmarks,
	buildTranscriptSection,
	computeBreakEvenTurns,
	computeCachePenaltyFactor,
	computeEffectiveCacheDiscount,
	computeStagedFoldFacts,
	formatMeterWithFill,
	isCompactingToolCall,
	isHeadSnapshotCacheModel,
	planSurgicalCuration,
} from "../extensions/index.ts";
import { createInitialMeta } from "../extensions/meter.ts";
import { TranscriptManager } from "../extensions/transcript.ts";
import type { ActiveEntry } from "../extensions/transcript.ts";

interface MockHarness {
	handlers: Map<string, Array<(...args: any[]) => any>>;
	commands: Map<string, any>;
	tools: Map<string, any>;
	entries: Array<{ type: string; customType?: string; data?: unknown }>;
	notifications: Array<{ message: string; level: string }>;
	branchMessages: AgentMessage[];
	pi: any;
	ctx: any;
	emit(event: string, payload: any): Promise<any>;
}

function createMockHarness(cwd: string, sessionId: string): MockHarness {
	const handlers = new Map<string, Array<(...args: any[]) => any>>();
	const commands = new Map<string, any>();
	const toolsMap = new Map<string, any>();
	const entries: Array<{ type: string; customType?: string; data?: unknown }> = [];
	const notifications: Array<{ message: string; level: string }> = [];
	const branchMessages: AgentMessage[] = [];

	const pi = {
		on(event: string, fn: (...args: any[]) => any) {
			const list = handlers.get(event) ?? [];
			list.push(fn);
			handlers.set(event, list);
			return () => {};
		},
		registerCommand(name: string, opts: any) {
			commands.set(name, opts);
		},
		registerTool(def: any) {
			toolsMap.set(def.name, def);
		},
		appendEntry(customType: string, data?: unknown) {
			entries.push({ type: "custom", customType, data });
		},
	};

	const ctx = {
		cwd,
		mode: "tui",
		hasUI: true,
		model: {
			id: "test-model",
			provider: "provider-a",
			api: "anthropic-messages",
			contextWindow: 200_000,
		},
		sessionManager: {
			getSessionId: () => sessionId,
			getBranch: () => entries,
			buildSessionProjection: () => ({ messages: branchMessages }),
		},
		ui: {
			notify(message: string, level = "info") {
				notifications.push({ message, level });
			},
		},
	};

	const harness: MockHarness = {
		handlers,
		commands,
		tools: toolsMap,
		entries,
		notifications,
		branchMessages,
		pi,
		ctx,
		async emit(event: string, payload: any) {
			const list = handlers.get(event) ?? [];
			let result: any;
			for (const fn of list) {
				const r = await fn(payload, ctx);
				if (r !== undefined) result = r;
			}
			return result;
		},
	};

	sawtoothExtension(pi as any);
	return harness;
}

function makeAssistantCall(callId: string, command: string, ts = 2000): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "toolCall", id: callId, name: "bash", arguments: { command } }],
		api: "anthropic-messages",
		provider: "provider-a",
		model: "test-model",
		usage: {
			input: 100,
			output: 20,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 120,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "toolUse",
		timestamp: ts,
	};
}

function makeToolRes(callId: string, text: string, ts = 2100): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId: callId,
		toolName: "bash",
		content: [{ type: "text", text }],
		isError: false,
		timestamp: ts,
	};
}

describe("formatMeterWithFill & cache-optimal two-regime planner", () => {
	it("denominates against 15% working budget without flag below 15%", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 6;
		meta.lastContextTokens = 131_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, { idSpan: [0, 42] });
		assert.ok(line.includes("[m] t6 #0..42 ctx 131k/158k-bud (12% of 1.05M) "), line);
		assert.ok(!line.includes("!"), line);
	});

	it("counts down 3 grace turns past 15% (!) and activates CURATE GATE on turn 3 or >=20% (!!)", () => {
		const meta = createInitialMeta(1_000_000);
		meta.turn = 9;
		meta.lastContextTokens = 160_000;
		meta.contextWindow = 1_000_000;

		const t1 = formatMeterWithFill(meta, {
			idSpan: [0, 120],
			nudge: true,
			turnsOverSoftBudget: 1,
			suggestedCallArg: '{replaces:[88, 88], summary:"..."}',
			landmarks: "mode: tail-surgical (break-even ~4.5t) | outputs: #88(~25k) | hot tail >=#96",
		});
		assert.ok(t1.includes("ctx 160k/150k-bud (16% of 1M; curate in 2t)!"), t1);
		assert.ok(t1.includes("OVER 15% (shave ~50k; gate in 2t)"), t1);
		assert.ok(t1.includes('prepend await tools.compact_context({replaces:[88, 88], summary:"..."})'), t1);

		const t3 = formatMeterWithFill(meta, {
			idSpan: [0, 124],
			nudge: true,
			turnsOverSoftBudget: 3,
			suggestedCallArg: '{replaces:[1, 95], summary:"..."}',
		});
		assert.ok(t3.includes("ctx 160k/150k-bud (16% of 1M; CURATE GATE)!!"), t3);
		assert.ok(t3.includes("NON-CURATING CALLS PAUSED"), t3);

		meta.lastContextTokens = 215_000;
		const ceiling = formatMeterWithFill(meta, {
			idSpan: [0, 130],
			nudge: true,
			turnsOverSoftBudget: 1,
			suggestedCallArg: '{replaces:[1, 95], summary:"..."}',
		});
		assert.ok(ceiling.includes("CURATE GATE)!!"), ceiling);
	});

	it("omits inline nudge below 15% even when nudge is true", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 3;
		meta.lastContextTokens = 100_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, { nudge: true, landmarks: "outputs: #2(~3k)" });
		assert.ok(!line.includes("compact_context"), line);
	});

	it("selects Regime 1 (tail-surgical) when bulky outputs sit near the tail, keeping the long prefix cached", () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-r1-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				{ role: "user", content: "[Condensed prior m1-m3] Core workspace built.", timestamp: 900 },
			];
			// ~90k tokens of earlier prefix work (18 turns * ~5k tok each)
			for (let i = 0; i < 18; i++) {
				msgs.push({ role: "user", content: `Subtask step ${i}`, timestamp: 1000 + i * 30 });
				msgs.push(makeAssistantCall(`cp_${i}`, "cargo check", 1010 + i * 30));
				msgs.push(makeToolRes(`cp_${i}`, "P".repeat(19_000), 1020 + i * 30));
			}
			// Near-tail bulky 25k-token llvm-cov dump just before the ~24k Hot Tail
			msgs.push({ role: "user", content: "Run full coverage report", timestamp: 2000 });
			msgs.push(makeAssistantCall("c_cov", "cargo llvm-cov", 2010));
			msgs.push(makeToolRes("c_cov", "V".repeat(100_000), 2020)); // ~25k tokens right near tail!
			// ~24k Hot Tail (4 turns * ~6k tok)
			for (let i = 0; i < 4; i++) {
				msgs.push(makeAssistantCall(`ct_${i}`, "cargo test", 2100 + i * 20));
				msgs.push(makeToolRes(`ct_${i}`, "T".repeat(24_000), 2110 + i * 20));
			}
			mgr.appendMessages(msgs);
			const entries = mgr.getActiveEntries();
			const covEntry = entries.find((e) => e.record.role === "toolResult" && (e.message as ToolResultMessage).toolCallId === "c_cov")!;

			const plan = planSurgicalCuration(entries, 20_000);
			assert.equal(plan.regime, "tail-surgical", JSON.stringify(plan));
			assert.ok(plan.estBreakEvenTurns !== null && plan.estBreakEvenTurns <= 15, String(plan.estBreakEvenTurns));
			assert.ok(plan.suggestedCallArg.includes(String(covEntry.id)), plan.suggestedCallArg);
			assert.ok(!plan.suggestedCallArg.includes("[0,"), plan.suggestedCallArg);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("selects Regime 2 (sawtooth-fold) instead of early-head nibbling when bloat spans the prefix, preserving #0 summary & Hot Tail", () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-r2-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				// #0: compact leading summary (~1k tok < 18k cap -> kept cached!)
				{ role: "user", content: "[Condensed m1-m2] Initial CLI scaffold passing.", timestamp: 800 },
			];
			// 6 uniform subtasks (~22k tok each = ~132k tok distributed across prefix)
			for (let s = 0; s < 6; s++) {
				msgs.push({ role: "user", content: `Implement milestone feature ${s}`, timestamp: 1000 + s * 100 });
				for (let k = 0; k < 4; k++) {
					msgs.push(makeAssistantCall(`cs_${s}_${k}`, "cargo test", 1010 + s * 100 + k * 10));
					msgs.push(makeToolRes(`cs_${s}_${k}`, "M".repeat(22_000), 1015 + s * 100 + k * 10));
				}
			}
			// Hot Tail (~25k tok)
			msgs.push({ role: "user", content: "Active hot-tail work", timestamp: 3000 });
			for (let t = 0; t < 4; t++) {
				msgs.push(makeAssistantCall(`ch_${t}`, "cargo check", 3010 + t * 20));
				msgs.push(makeToolRes(`ch_${t}`, "H".repeat(25_000), 3020 + t * 20));
			}
			mgr.appendMessages(msgs);
			const entries = mgr.getActiveEntries();

			const plan = planSurgicalCuration(entries, 45_000);
			const lm = buildCompactionLandmarks(entries, 45_000);
			assert.equal(plan.regime, "sawtooth-fold", JSON.stringify(plan));
			// Starts at #1 (keeps #0 summary cached!), folds through hotTailCutoff (NOT an early-head [#1..#9] nibble!)
			assert.ok(plan.suggestedCallArg.startsWith("{replaces:[1, "), plan.suggestedCallArg);
			assert.ok(!plan.suggestedCallArg.includes("[1, 9]"), `must not early-nibble head subtask: ${plan.suggestedCallArg}`);
			assert.ok(plan.protectedFromId !== null && plan.protectedFromId > 40, String(plan.protectedFromId));
			assert.ok(lm.includes("mode: sawtooth-fold"), lm);
			assert.ok(lm.includes("hot tail >=#"), lm);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("consolidates stacked leading summaries once they exceed 18k tokens (AgentFold multi-scale rollup)", () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-rollup-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				// 4 stacked summaries totaling ~24k tokens (> 18k cap) -> should roll up from #0!
				{ role: "user", content: `[Condensed phase 1] ${"S".repeat(24_000)}`, timestamp: 700 },
				{ role: "user", content: `[Condensed phase 2] ${"S".repeat(24_000)}`, timestamp: 750 },
				{ role: "user", content: `[Condensed phase 3] ${"S".repeat(24_000)}`, timestamp: 800 },
				{ role: "user", content: `[Condensed phase 4] ${"S".repeat(24_000)}`, timestamp: 850 },
			];
			for (let s = 0; s < 4; s++) {
				msgs.push({ role: "user", content: `Phase ${s + 5} work`, timestamp: 1000 + s * 100 });
				msgs.push(makeAssistantCall(`cr_${s}`, "cargo test", 1010 + s * 100));
				msgs.push(makeToolRes(`cr_${s}`, "R".repeat(60_000), 1020 + s * 100));
			}
			for (let t = 0; t < 4; t++) {
				msgs.push(makeAssistantCall(`crt_${t}`, "cargo check", 2000 + t * 20));
				msgs.push(makeToolRes(`crt_${t}`, "T".repeat(24_000), 2010 + t * 20));
			}
			mgr.appendMessages(msgs);
			const plan = planSurgicalCuration(mgr.getActiveEntries(), 40_000);
			assert.equal(plan.regime, "sawtooth-fold");
			assert.ok(plan.suggestedCallArg.startsWith("{replaces:[0, "), `expected rollup from #0, got ${plan.suggestedCallArg}`);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});

describe("pi-sawtooth extension lifecycle, compact_context & lossless recall", () => {
	it("injects byte-stable transcript prompt section with 4 anchors + recall docs and registers compact_context", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "section-session");
			assert.ok(h.tools.has("compact_context"));
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			const options: any = { contextFiles: [], sections: {} };
			const res = await h.emit("before_agent_start", {
				type: "before_agent_start",
				messageType: "user",
				prompt: "Fix tests",
				systemPrompt: "default pi prompt",
				systemPromptOptions: options,
			});

			assert.equal(res, undefined);
			assert.ok(typeof options.sections.transcript === "string");
			assert.ok(options.sections.transcript.includes("4 anchors"));
			assert.ok(options.sections.transcript.includes("recall:[start,end]"));
			assert.ok(options.sections.transcript.includes("transcript.jsonl"));

			const match = /line\): ([^\s]+transcript\.jsonl)/.exec(options.sections.transcript);
			assert.ok(match);
			assert.ok(existsSync(match[1]!));
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("auto-snaps raw JSONL range patches and supports multi-round prefix compactions", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-snap-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			mgr.appendMessages([
				{ role: "user", content: "Goal: build kctl-rs", timestamp: 1000 },
				makeAssistantCall("c_465", "cargo test", 2000),
				makeToolRes("c_465", "X".repeat(8_000), 2100),
				makeAssistantCall("c_467", "git commit", 3000),
				makeToolRes("c_467", "committed", 3100),
				{ role: "user", content: "Next task", timestamp: 4000 },
			]);
			mgr.markAccepted();

			mgr.stageCompactionPatch({ start: 0, end: 3, summary: "[Condensed m1-m4]" });
			const res1 = mgr.detectAndApplyEdits();
			assert.equal(res1.changed, true);
			assert.equal(mgr.getActiveEntries()[0]!.id, 6);
			assert.equal(mgr.getActiveEntries()[1]!.id, 5);

			mgr.appendMessages([
				makeAssistantCall("c_468", "cargo clippy", 5000),
				makeToolRes("c_468", "Y".repeat(4_000), 5100),
			]);
			const staged2 = mgr.stageCompactionPatch({ start: 6, end: 5, summary: "[Condensed m1-m5]" });
			assert.deepEqual(staged2.appliedRange, [6, 5]);
			const res2 = mgr.detectAndApplyEdits();
			assert.equal(res2.changed, true);
			assert.equal(res2.errorNote, undefined);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("supports batch edits, archive card tagging, and lossless recall:[start,end] + grep after compaction", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-tool-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "tool-session");
			await h.emit("session_start", { type: "session_start", reason: "startup" });
			const compactTool = h.tools.get("compact_context")!;

			const secretLine = "PANIC_ANCHOR: crates/kctl-cli/src/ui.rs:142 index out of bounds";
			const msgs: AgentMessage[] = [
				{ role: "user", content: "Start milestone", timestamp: 1000 }, // 0
				makeAssistantCall("c1", "cargo test", 1100), // 1
				makeToolRes("c1", `${"L".repeat(3_000)}\n${secretLine}\n${"L".repeat(3_000)}`, 1200), // 2
				makeAssistantCall("c2", "cargo clippy", 1300), // 3
				makeToolRes("c2", "W".repeat(5_000), 1400), // 4
				{ role: "user", content: "Recent work", timestamp: 1500 }, // 5
			];
			await h.emit("context", { type: "context", messages: msgs });

			// Overlapping batch edits are rejected cleanly.
			const overlapRes = await compactTool.execute(
				"tc_ov",
				{ edits: [{ replaces: [0, 2], summary: "s1" }, { replaces: [1, 4], summary: "s2" }] },
				undefined,
				undefined,
				h.ctx,
			);
			assert.equal(overlapRes.isError, true);
			assert.ok(overlapRes.content[0].text.includes("overlapping edit spans"), overlapRes.content[0].text);

			// Batch compaction: fold [0..2] into a summary + trim [4..4] in-place.
			const batchRes = await compactTool.execute(
				"tc_batch",
				{
					edits: [
						{ replaces: [0, 2], summary: "[Condensed] ui.rs panic fixed; tests green" },
						{ replaces: [4, 4], summary: "clippy: 0 warnings" },
					],
				},
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!batchRes.isError, JSON.stringify(batchRes));

			const aTurn: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: "curated" }],
				timestamp: 2000,
				stopReason: "end_turn",
				usage: { input: 24_000, output: 100 },
			} as unknown as AssistantMessage;
			const trTurn = makeToolRes("c_cm", "done", 2100);
			await h.emit("turn_end", { type: "turn_end", message: aTurn, toolResults: [trTurn] });

			const ctxNext = await h.emit("context", { type: "context", messages: [...msgs, aTurn, trTurn] });
			assert.ok(h.entries.some((e) => e.customType === "sawtooth-edit"));

			// Summary carries automatic lossless archive card tag (#0..#2) and raw PANIC_ANCHOR is no longer in active context.
			const activeDump = JSON.stringify(ctxNext.messages);
			assert.ok(!activeDump.includes("PANIC_ANCHOR"), "raw panic line should be pruned from active context");
			assert.ok(activeDump.includes("recall:[0,2]"), "summary should carry lossless recall:[0,2] anchor");

			// Lossless recall with grep retrieves the exact archived line from disk without mutating active context!
			const recalled = await compactTool.execute(
				"tc_recall",
				{ recall: [0, 2], grep: "PANIC_ANCHOR" },
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!recalled.isError);
			assert.ok(recalled.content[0].text.includes("=== #2 [toolResult:bash] ==="), recalled.content[0].text);
			assert.ok(recalled.content[0].text.includes("L2: PANIC_ANCHOR: crates/kctl-cli/src/ui.rs:142"), recalled.content[0].text);
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("enforces 3-turn grace gate past 15% + >=20% ceiling, and prevents recall-only calls from bypassing an active gate", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-gate-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			// Verify recall-only calls are NOT classified as mutating compaction calls.
			assert.equal(isCompactingToolCall("compact_context", { recall: [0, 5] }), false);
			assert.equal(isCompactingToolCall("compact_context", { replaces: [0, 5], summary: "ok" }), true);
			assert.equal(
				isCompactingToolCall("codemode", { code: 'return await tools.compact_context({ recall: [0, 5] });' }),
				false,
			);
			assert.equal(
				isCompactingToolCall("codemode", {
					code: 'await tools.compact_context({ replaces: [0, 5], summary: "ok" }); return 1;',
				}),
				true,
			);

			const h = createMockHarness(root, "gate-session"); // contextWindow = 200_000 -> 15% = 30k, 20% = 40k
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			const msgs: AgentMessage[] = [
				{ role: "user", content: "Milestone 1", timestamp: 1000 },
				makeAssistantCall("c1", "cargo test", 1100),
				makeToolRes("c1", "T".repeat(10_000), 1200),
				{ role: "user", content: "Milestone 2", timestamp: 1250 },
				makeAssistantCall("c2", "cargo clippy", 1300),
				makeToolRes("c2", "C".repeat(10_000), 1400),
			];
			await h.emit("context", { type: "context", messages: msgs });

			const a16 = makeAssistantCall("c3", "echo ok", 2000);
			(a16 as any).usage = { input: 32_000, output: 200, cacheRead: 0, cacheWrite: 0 };
			const tr16 = makeToolRes("c3", "ok", 2100);

			// Grace turns 1 & 2 allowed
			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			assert.equal(
				await h.emit("tool_call", {
					type: "tool_call",
					toolName: "codemode",
					toolCallId: "cm_g1",
					input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
				}),
				undefined,
			);

			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			assert.equal(
				await h.emit("tool_call", {
					type: "tool_call",
					toolName: "codemode",
					toolCallId: "cm_g2",
					input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
				}),
				undefined,
			);

			// Turn 3 over 15% -> BLOCKED with cache-optimal plan!
			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			const b1 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_b1",
				input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(b1?.block, true);
			assert.ok(b1.reason.includes("Cache-optimal plan"), b1.reason);

			// Recall-only call while gated is also BLOCKED (must mutate/shrink context).
			const bRecall = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "compact_context",
				toolCallId: "rc_b",
				input: { recall: [0, 2] },
			});
			assert.equal(bRecall?.block, true);

			// Mutating codemode prepend IS ALLOWED.
			const okCm = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_ok",
				input: {
					code: 'await tools.compact_context({ replaces: [2, 2], summary: "tests ok" }); return await tools.read({ path: "Cargo.toml" });',
				},
			});
			assert.equal(okCm, undefined);
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("reverts to the last accepted transcript when the provider errors after an edit", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "revert-session");
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			const options: any = { contextFiles: [], sections: {} };
			await h.emit("before_agent_start", {
				type: "before_agent_start",
				messageType: "user",
				prompt: "Fix tests",
				systemPrompt: "default pi prompt",
				systemPromptOptions: options,
			});
			const transcriptPath = /line\): ([^\s]+transcript\.jsonl)/.exec(options.sections.transcript)![1]!;

			const u1: UserMessage = { role: "user", content: "Fix tests", timestamp: 1000 };
			await h.emit("context", { type: "context", messages: [u1] });

			appendFileSync(
				transcriptPath,
				`${JSON.stringify({ replaces: [0, 0], role: "user", content: "Fix" })}\n`,
				"utf8",
			);
			await h.emit("context", { type: "context", messages: [u1] });

			const aErr: AssistantMessage = {
				role: "assistant",
				content: [],
				timestamp: 3000,
				stopReason: "error",
				errorMessage: "400 invalid request",
			} as unknown as AssistantMessage;
			await h.emit("turn_end", { type: "turn_end", message: aErr, toolResults: [] });

			assert.ok(h.entries.some((e) => e.customType === "sawtooth-revert"));
			assert.ok(h.notifications.some((n) => n.message.includes("reverted transcript")));
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});
});

describe("break-even advisory & opportunistic nudge", () => {
	const planStub = {
		regime: "sawtooth-fold" as const,
		estBreakEvenTurns: 2,
		outputs: [],
		subtasks: [],
		protectedFromId: 40,
		landmarks: "mode: sawtooth-fold",
		suggestedCallArg: '{replaces:[start, end], summary:"..."}',
	};

	function fakeActiveEntry(id: number, role: string, chars: number): ActiveEntry {
		return { id, message: { role } as never, record: { kind: "message", id, role, content: "x".repeat(chars) } } as never;
	}

	it("computeBreakEvenTurns follows Yang Eq. 2 (9x penalty at c = 0.1)", () => {
		assert.equal(computeBreakEvenTurns(10_000, 0), 0);
		assert.equal(computeBreakEvenTurns(10_000, 10_000), 9);
		assert.equal(computeBreakEvenTurns(10_000, 90_000), 81);
		assert.equal(computeBreakEvenTurns(0, 10_000), Number.POSITIVE_INFINITY);
	});

	it("computeStagedFoldFacts prices the cache-bust suffix from the earliest edit", () => {
		const entries = [
			fakeActiveEntry(1, "user", 4_000),
			fakeActiveEntry(2, "toolResult", 40_000),
			fakeActiveEntry(3, "user", 4_000),
			fakeActiveEntry(4, "toolResult", 8_000),
		];
		const facts = computeStagedFoldFacts(entries, 2, 9_000);
		assert.equal(facts.suffixRebuildTokens, 4_000);
		assert.equal(facts.breakEvenTurns, 4);
	});

	it("buildBreakEvenAdvisory fires only past the 15-turn law", () => {
		const good = { earliestId: 2, netSavedTokens: 9_000, suffixRebuildTokens: 4_000, breakEvenTurns: 4 };
		assert.equal(buildBreakEvenAdvisory(good, null), null);
		const bad = { earliestId: 2, netSavedTokens: 3_000, suffixRebuildTokens: 12_000, breakEvenTurns: 36 };
		const advisory = buildBreakEvenAdvisory(bad, null);
		assert.ok(advisory !== null && advisory.includes("break-even ~36t"));
		assert.ok(!advisory.includes("sawtooth"));
		const withAlt = buildBreakEvenAdvisory(bad, { ...planStub, suggestedCallArg: '{replaces:[10, 40], summary:"..."}' });
		assert.ok(withAlt !== null && withAlt.includes("sawtooth fold"));
		const placeholderAlt = buildBreakEvenAdvisory(bad, planStub);
		assert.ok(placeholderAlt !== null && !placeholderAlt.includes("sawtooth"));
	});

	it("buildGateEscalationNote fires on quick re-crossings after minimal shaves", () => {
		assert.equal(buildGateEscalationNote(null, 100), null);
		assert.equal(buildGateEscalationNote({ turn: 90, ratioAfter: 0.13 }, 100), null);
		assert.equal(buildGateEscalationNote({ turn: 98, ratioAfter: 0.1 }, 100), null);
		const note = buildGateEscalationNote({ turn: 98, ratioAfter: 0.13 }, 100);
		assert.ok(note !== null && note.includes("re-crossed within 2t"));
		assert.ok(note.includes("sawtooth fold"));
	});

	it("buildOpportunisticNote requires >=12k bulky tokens and a concrete plan", () => {
		assert.equal(buildOpportunisticNote(planStub, 20_000), null);
		const concrete = { ...planStub, suggestedCallArg: '{edits:[{replaces:[2, 2], summary:"..."}]}' };
		assert.equal(buildOpportunisticNote(concrete, 5_000), null);
		const note = buildOpportunisticNote(concrete, 20_000);
		assert.ok(note !== null && note.includes("opportunistic (below gate)"));
		assert.ok(note !== null && !note.includes("notice #"));
		const nag = buildOpportunisticNote(concrete, 20_000, 3);
		assert.ok(nag !== null && nag.includes("notice #3"));
		assert.ok(nag !== null && nag.includes("CURATE GATE will force"));

		// Cold-cache / model-switch free-fold window fires even when bulky outliers < 12k
		const cold = buildOpportunisticNote(concrete, 3_000, 1, { coldCache: true, cacheDiscount: 0.05 });
		assert.ok(cold !== null && cold.includes("[m] opportunistic"));
		assert.ok(cold.includes("cold-cache free-fold window"));

		// Warm-cache note displays the model's actual effective cache discount (e.g. 0.05x on Gemini 4)
		const geminiWarm = buildOpportunisticNote(concrete, 20_000, 1, { coldCache: false, cacheDiscount: 0.05 });
		assert.ok(geminiWarm !== null && geminiWarm.includes("0.05x"));
	});

	it("computeCachePenaltyFactor calibrates Yang Eq. 2 R* to live model pricing", () => {
		assert.equal(computeCachePenaltyFactor(null), 9);
		const gemini4 = { cost: { input: 4, cacheRead: 0.2, cacheWrite: 0 } };
		assert.equal(computeCachePenaltyFactor(gemini4), 19);
		assert.equal(computeEffectiveCacheDiscount(gemini4), 0.05);
		const qwen4 = { cost: { input: 1.5, cacheRead: 0.075, cacheWrite: 1.875 } };
		assert.equal(computeCachePenaltyFactor(qwen4), 24);
		assert.equal(computeEffectiveCacheDiscount(qwen4), 0.04);
		const glm53 = { cost: { input: 1.4, cacheRead: 0.26, cacheWrite: 0 } };
		assert.equal(computeCachePenaltyFactor(glm53), 4.38);
		assert.ok(computeBreakEvenTurns(20_000, 20_000, computeCachePenaltyFactor(glm53)) < 5);
		assert.equal(computeBreakEvenTurns(20_000, 20_000, computeCachePenaltyFactor(gemini4)), 19);
	});

	it("head-snapshot implicit KV-cache mode (Google Gemini) disables [id,id] tail-surgical trims and prices full post-fold context", () => {
		assert.equal(isHeadSnapshotCacheModel({ provider: "google" }), true);
		assert.equal(isHeadSnapshotCacheModel({ provider: "google-vertex" }), true);
		assert.equal(isHeadSnapshotCacheModel({ provider: "openrouter", api: "openai-completions", id: "google/gemini-4-neon" }), true);
		assert.equal(isHeadSnapshotCacheModel({ provider: "litellm", api: "openai-completions", id: "gemini-4-carbon" }), true);
		assert.equal(isHeadSnapshotCacheModel({ provider: "anthropic", id: "claude-sonnet-4-5" }), false);
		assert.equal(isHeadSnapshotCacheModel(null), false);

		const staticPrompt = buildTranscriptSection("/tmp/t.jsonl");
		assert.ok(staticPrompt.includes("do NOT run warm below-budget [id,id] nibbles"), staticPrompt);
		assert.ok(staticPrompt.includes("standing session rules"), staticPrompt);

		const root = mkdtempSync(join(tmpdir(), "pfmem-hs-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				{ role: "user", content: "[Condensed prior m1-m3] Core workspace built.", timestamp: 900 },
			];
			for (let i = 0; i < 18; i++) {
				msgs.push({ role: "user", content: `Subtask step ${i}`, timestamp: 1000 + i * 30 });
				msgs.push(makeAssistantCall(`cp_${i}`, "cargo check", 1010 + i * 30));
				msgs.push(makeToolRes(`cp_${i}`, "P".repeat(19_000), 1020 + i * 30));
			}
			msgs.push({ role: "user", content: "Run full coverage report", timestamp: 2000 });
			msgs.push(makeAssistantCall("c_cov", "cargo llvm-cov", 2010));
			msgs.push(makeToolRes("c_cov", "V".repeat(100_000), 2020));
			for (let i = 0; i < 4; i++) {
				msgs.push(makeAssistantCall(`ct_${i}`, "cargo test", 2100 + i * 20));
				msgs.push(makeToolRes(`ct_${i}`, "T".repeat(24_000), 2110 + i * 20));
			}
			mgr.appendMessages(msgs);
			const entries = mgr.getActiveEntries();
			const covEntry = entries.find((e) => e.record.role === "toolResult" && (e.message as ToolResultMessage).toolCallId === "c_cov")!;

			// Default LCP cache selects tail-surgical on covEntry; head-snapshot cache selects full [0, cut] sawtooth-fold
			const lcpPlan = planSurgicalCuration(entries, 20_000, { penaltyFactor: 19, headSnapshotCache: false });
			assert.equal(lcpPlan.regime, "tail-surgical");
			const hsPlan = planSurgicalCuration(entries, 20_000, { penaltyFactor: 19, headSnapshotCache: true });
			assert.equal(hsPlan.regime, "sawtooth-fold", JSON.stringify(hsPlan));
			assert.ok(hsPlan.suggestedCallArg.startsWith("{replaces:[0,"), hsPlan.suggestedCallArg);

			// Staged [id,id] tail-trim on head-snapshot cache prices full remaining prefix (~115k+), triggering break-even advisory
			const hsNibbleFacts = computeStagedFoldFacts(entries, covEntry.id, 8_500, 19, { headSnapshotCache: true });
			assert.ok(hsNibbleFacts.suffixRebuildTokens > 100_000, String(hsNibbleFacts.suffixRebuildTokens));
			assert.ok(hsNibbleFacts.breakEvenTurns > 200, String(hsNibbleFacts.breakEvenTurns));
			const adv = buildBreakEvenAdvisory(hsNibbleFacts, hsPlan);
			assert.ok(adv !== null && adv.includes("sawtooth fold"), String(adv));
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});

describe("restart survival", () => {
	it("session_start reason 'startup' loads persisted state instead of resetting (process-restart regression)", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-restart-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			// Session A: build history and apply one fold.
			const hA = createMockHarness(root, "restart-session");
			await hA.emit("session_start", { type: "session_start", reason: "startup" });
			const msgs: AgentMessage[] = [
				{ role: "user", content: "Milestone 1", timestamp: 1000 },
				makeAssistantCall("c1", "cargo test", 1100),
				makeToolRes("c1", "T".repeat(20_000), 1200),
				{ role: "user", content: "Milestone 2", timestamp: 1300 },
			];
			await hA.emit("context", { type: "context", messages: msgs });
			const compactToolA = hA.tools.get("compact_context")!;
			const staged = await compactToolA.execute("tc_r", { replaces: [0, 2], summary: "m1 done" }, undefined, undefined, hA.ctx);
			assert.ok(!staged.isError, JSON.stringify(staged));
			const aTurn: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: "folded" }],
				timestamp: 2000,
				stopReason: "end_turn",
				usage: { input: 20_000, output: 100 },
			} as unknown as AssistantMessage;
			await hA.emit("turn_end", { type: "turn_end", message: aTurn, toolResults: [makeToolRes("c_r", "ok", 2100)] });

			// Session B: fresh extension instance (simulated process restart), same session id.
			const hB = createMockHarness(root, "restart-session");
			hB.notifications.length = 0;
			await hB.emit("session_start", { type: "session_start", reason: "startup" });
			await hB.commands.get("transcript")!.handler("", hB.ctx);
			const status = hB.notifications.map((n) => n.message).join("\n");
			assert.ok(status.includes("edits: 1"), "persisted edits must survive a startup reload: " + status);
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});
});
