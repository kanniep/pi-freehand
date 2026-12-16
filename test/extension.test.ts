/**
 * Lifecycle & unit tests for pi-freehand-memory:
 * - Prompt-section injection (no prompt swap)
 * - Incremental surgical curation planner (bulky outputs + single subtask spans, cached-prefix preservation, ~25-30k tail protection)
 * - Budget-denominated [m] meter (15% soft budget, 3-turn countdown, 20% ceiling)
 * - Auto-snapping [start, end] across toolCall/toolResult boundaries & multi-round prefix compactions
 * - Native compact_context tool (single replaces, batch edits:[...], overlap check, in-place toolResult trim, shrink guard)
 * - Post-15% 3-turn grace gate & >=20% ceiling gate (allows codemode prepend + sub-calls, grace cooldown, 2-turn escape hatch)
 * - Edit adoption via context/turn_end hooks and revert-on-error
 */

import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import freehandMemoryExtension, {
	buildCompactionLandmarks,
	formatMeterWithFill,
	planSurgicalCuration,
} from "../extensions/index.ts";
import { createInitialMeta } from "../extensions/meter.ts";
import { TranscriptManager } from "../extensions/transcript.ts";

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

	freehandMemoryExtension(pi as any);
	return harness;
}

function makeAssistantCall(callId: string, command: string, ts = 2000): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "toolCall", id: callId, name: "bash", arguments: { command } }],
		api: "anthropic-messages",
		provider: "provider-a",
		model: "test-model",
		usage: { input: 100, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 120, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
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

describe("formatMeterWithFill & surgical curation planner", () => {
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
			suggestedCallArg: '{replaces:[44, 44], summary:"..."}',
			landmarks: 'outputs: #44(~10k) | subtasks: [#12..#58 ~28k "actresses"] | keep tail >=#96',
		});
		assert.ok(t1.includes("ctx 160k/150k-bud (16% of 1M; curate in 2t)!"), t1);
		assert.ok(t1.includes("OVER 15% (shave ~40k -> ~12%; gate in 2t)"), t1);
		assert.ok(t1.includes('prepend await tools.compact_context({replaces:[44, 44], summary:"..."})'), t1);

		const t3 = formatMeterWithFill(meta, {
			idSpan: [0, 124],
			nudge: true,
			turnsOverSoftBudget: 3,
			suggestedCallArg: '{replaces:[12, 58], summary:"..."}',
		});
		assert.ok(t3.includes("ctx 160k/150k-bud (16% of 1M; CURATE GATE)!!"), t3);
		assert.ok(t3.includes("do NOT wipe [0..end]"), t3);
		assert.ok(t3.includes("NON-CURATING CALLS PAUSED"), t3);

		meta.lastContextTokens = 215_000;
		const ceiling = formatMeterWithFill(meta, {
			idSpan: [0, 130],
			nudge: true,
			turnsOverSoftBudget: 1,
			suggestedCallArg: '{replaces:[12, 58], summary:"..."}',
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

	it("skips already-condensed #0 summary prefix, surfaces surgical outputs + single subtask spans, and protects recent tail", () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-plan-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				// #0: already-condensed summary prefix (must NOT be re-wiped!)
				{ role: "user", content: "[Condensed prior m1-m3] Built core workspace and passing CLI skeleton.", timestamp: 900 },
				// #1..#5: completed subtask A (~7k tok)
				{ role: "user", content: "Implement spawn_load observability milestone", timestamp: 1000 },
				makeAssistantCall("ca1", "cargo build", 1100),
				makeToolRes("ca1", "A".repeat(16_000), 1200), // #3 bulky output
				makeAssistantCall("ca2", "cargo test", 1300),
				makeToolRes("ca2", "B".repeat(12_000), 1400), // #5 bulky output
				// #6..#8: completed subtask B (~4k tok)
				{ role: "user", content: "Wire git status subcommand", timestamp: 1500 },
				makeAssistantCall("cb1", "cargo test git", 1600),
				makeToolRes("cb1", "G".repeat(16_000), 1700),
				// #9..#17: recent active working tail (kept untouched)
				{ role: "user", content: "Active work on helm diff", timestamp: 2000 },
			];
			for (let i = 0; i < 4; i++) {
				msgs.push(makeAssistantCall(`ct_${i}`, "cargo check", 2100 + i * 20));
				msgs.push(makeToolRes(`ct_${i}`, "T".repeat(4_000), 2110 + i * 20));
			}
			mgr.appendMessages(msgs);
			const entries = mgr.getActiveEntries();
			const plan = planSurgicalCuration(entries, 10_000);
			const lm = buildCompactionLandmarks(entries);

			assert.ok(plan.outputs.some((o) => o.id === 3), JSON.stringify(plan));
			assert.ok(plan.subtasks.length >= 1, JSON.stringify(plan));
			// Subtask candidates must start at #1 (preserving #0 cached summary!), never [0..end].
			assert.equal(plan.subtasks[0]!.startId, 1);
			assert.ok(!plan.suggestedCallArg.includes("[0,"), plan.suggestedCallArg);
			assert.ok(lm.includes("outputs: #3("), lm);
			assert.ok(lm.includes("subtasks: [#1.."), lm);
			assert.ok(lm.includes("keep tail >=#"), lm);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});

describe("pi-freehand-memory extension lifecycle & compact_context", () => {
	it("injects a transcript prompt section without replacing the system prompt and registers compact_context", async () => {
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
			assert.ok(options.sections.transcript.includes("compact_context"));
			assert.ok(options.sections.transcript.includes("do NOT wipe [0..end]"));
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

	it("executes compact_context tool: single, batch edits:[...], overlap rejection, in-place toolResult trim, and shrink guard", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-tool-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "tool-session");
			await h.emit("session_start", { type: "session_start", reason: "startup" });
			const compactTool = h.tools.get("compact_context")!;

			const msgs: AgentMessage[] = [
				{ role: "user", content: "Start milestone", timestamp: 1000 }, // 0
				makeAssistantCall("c1", "cargo build", 1100), // 1
				makeToolRes("c1", "L".repeat(6_000), 1200), // 2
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

			// Batch surgical call: fold subtask [0, 2] (with auto-snap test on [2,2]) + trim bulky toolResult [4, 4] in-place.
			const batchRes = await compactTool.execute(
				"tc_batch",
				{
					edits: [
						{ replaces: [2, 2], summary: undefined },
						{ replaces: [4, 4], summary: "clippy: 0 warnings" },
					],
				},
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!batchRes.isError, JSON.stringify(batchRes));
			assert.ok(batchRes.content[0].text.includes("[1..2] (auto-snapped from [2..2]), [4..4]"), batchRes.content[0].text);

			// Shrink guard rejects a summary that bloats a small span by >200 chars.
			const bloatRes = await compactTool.execute(
				"tc_bloat",
				{ replaces: [0, 0], summary: "BLOATED ".repeat(80) },
				undefined,
				undefined,
				h.ctx,
			);
			assert.equal(bloatRes.isError, true);
			assert.ok(bloatRes.content[0].text.includes("grew replaced span"));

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
			assert.ok(h.entries.some((e) => e.customType === "freehand-memory-edit"));
			const trimmedTr = ctxNext.messages.find((m: AgentMessage) => m.role === "toolResult" && (m as ToolResultMessage).toolCallId === "c2") as ToolResultMessage | undefined;
			assert.ok(trimmedTr);
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("allows 2 grace turns at 16% (>=15%) then enforces surgical curation on turn 3, and gates immediately at >=20%", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-gate-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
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
			(a16 as any).usage = { input: 32_000, output: 200, cacheRead: 0, cacheWrite: 0 }; // 16% (>=15%, <20%)
			const tr16 = makeToolRes("c3", "ok", 2100);

			// Turn 1 over 15% (turnsOverSoftBudget = 1): normal tool calls are ALLOWED during grace.
			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			const g1 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_g1",
				input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(g1, undefined);

			// Turn 2 over 15% (turnsOverSoftBudget = 2): still ALLOWED (last grace turn).
			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			const g2 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_g2",
				input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(g2, undefined);

			// Turn 3 over 15% without curating (turnsOverSoftBudget = 3): BLOCKED with surgical targets!
			await h.emit("turn_end", { type: "turn_end", message: a16, toolResults: [tr16] });
			const b1 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_b1",
				input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(b1?.block, true);
			assert.ok(b1.reason.includes("Incremental curation required"), b1.reason);
			assert.ok(b1.reason.includes("do NOT wipe [0..end]"), b1.reason);
			assert.ok(b1.reason.includes("tools.compact_context"), b1.reason);

			// Sub-calls inside an admitted codemode script (parentToolCallId set) & ask_user_question are NEVER blocked.
			const sub = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "sub_1",
				parentToolCallId: "cm_ok",
				input: { path: "Cargo.toml" },
			});
			assert.equal(sub, undefined);
			const ask = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "ask_user_question",
				toolCallId: "ask_1",
				input: { questions: [] },
			});
			assert.equal(ask, undefined);

			// Codemode call prepending compact_context IS ALLOWED.
			const okCm = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_ok",
				input: { code: 'await tools.compact_context({ replaces: [2, 2], summary: "tests ok" }); return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(okCm, undefined);

			// Verify anti-deadlock escape after 2 consecutive blocked turns, and immediate ceiling block at >=20% (45k / 200k).
			const a22 = makeAssistantCall("c4", "echo big", 3000);
			(a22 as any).usage = { input: 45_000, output: 200, cacheRead: 0, cacheWrite: 0 };
			const tr22 = makeToolRes("c4", "ok", 3100);
			await h.emit("turn_end", { type: "turn_end", message: a22, toolResults: [tr22] });
			const b2 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_2",
				input: { path: "src/main.rs" },
			});
			assert.equal(b2?.block, true);

			await h.emit("turn_end", { type: "turn_end", message: a22, toolResults: [tr22] });
			const escaped = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_3",
				input: { path: "src/main.rs" },
			});
			assert.equal(escaped, undefined);

			// Executing compact_context resets turnsOverSoftBudget and grants post-edit grace.
			await h.emit("turn_end", { type: "turn_end", message: a22, toolResults: [tr22] });
			const compactTool = h.tools.get("compact_context")!;
			const staged = await compactTool.execute("tc_c", { replaces: [2, 2], summary: "tests green" }, undefined, undefined, h.ctx);
			assert.ok(!staged.isError);
			const afterGrace = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_after_compact",
				input: { path: "src/main.rs" },
			});
			assert.equal(afterGrace, undefined);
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

			assert.ok(h.entries.some((e) => e.customType === "freehand-memory-revert"));
			assert.ok(h.notifications.some((n) => n.message.includes("reverted transcript")));
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});
});
