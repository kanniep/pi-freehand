/**
 * Lifecycle & unit tests for pi-freehand-memory:
 * - Prompt-section injection (no prompt swap)
 * - Budget-denominated [m] meter (#first..last IDs, 18% soft budget, >=25% hard gate, 0-turn hint)
 * - Auto-snapping [start, end] across toolCall/toolResult boundaries & multi-round prefix compactions
 * - Native compact_context tool (range compaction, in-place toolResult trim, shrink guard)
 * - >=25% tool_call hard gate (blocks non-compacting calls, allows codemode prepend + sub-calls,
 *   post-edit grace cooldown, and 2-turn anti-deadlock escape hatch)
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

describe("formatMeterWithFill & landmarks", () => {
	it("denominates against 18% working budget without flag below 18%", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 6;
		meta.lastContextTokens = 131_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, { idSpan: [0, 42] });
		assert.ok(line.includes("[m] t6 #0..42 ctx 131k/189k-bud (12% of 1.05M) "), line);
		assert.ok(!line.includes("!"), line);
	});

	it("flags soft budget at 18-25% (!) and hard gate at >=25% (!!) with 0-turn codemode prepend hint", () => {
		const meta = createInitialMeta(1_000_000);
		meta.turn = 9;
		meta.lastContextTokens = 210_000;
		meta.contextWindow = 1_000_000;

		const soft = formatMeterWithFill(meta, {
			idSpan: [0, 120],
			nudge: true,
			suggestedSpan: [0, 112],
			landmarks: 'turns: #0 "Build kctl-rs" | big: #44(38kc) | safe end <=#112',
		});
		assert.ok(soft.includes("ctx 210k/180k-bud (21% of 1M; gate 25%)!"), soft);
		assert.ok(soft.includes('OVER 18% budget'), soft);
		assert.ok(soft.includes('prepend await tools.compact_context({replaces:[0, 112], summary:"..."})'), soft);

		meta.lastContextTokens = 565_000;
		const hard = formatMeterWithFill(meta, {
			idSpan: [0, 580],
			nudge: true,
			suggestedSpan: [0, 526],
			landmarks: 'turns: #0 "Build kctl-rs" | safe end <=#526',
		});
		assert.ok(hard.includes("ctx 565k/180k-bud (56% of 1M; GATE >=25%)!!"), hard);
		assert.ok(hard.includes("HARD GATE >=25%"), hard);
		assert.ok(hard.includes("NON-COMPACTING CALLS BLOCKED"), hard);
	});

	it("omits inline nudge below 18% even when nudge is true", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 3;
		meta.lastContextTokens = 100_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, { nudge: true, landmarks: 'turns: #0 "hi"' });
		assert.ok(!line.includes("compact_context"), line);
	});

	it("builds turn anchors, big tool outputs, and turn-safe tail cutoff", () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-lm-"));
		try {
			const mgr = new TranscriptManager({ sessionDir: join(root, "s"), cwd: root });
			const msgs: AgentMessage[] = [
				{ role: "user", content: "Build kctl-rs milestone 1", timestamp: 1000 },
				makeAssistantCall("c1", "cargo build", 1100),
				makeToolRes("c1", "B".repeat(12_000), 1200),
				{ role: "user", content: "Proceed to milestone 2", timestamp: 1300 },
			];
			for (let i = 0; i < 5; i++) {
				msgs.push(makeAssistantCall(`ct_${i}`, "cargo test", 2000 + i * 20));
				msgs.push(makeToolRes(`ct_${i}`, "ok", 2010 + i * 20));
			}
			mgr.appendMessages(msgs);
			const lm = buildCompactionLandmarks(mgr.getActiveEntries());
			assert.ok(lm.includes('#0 "Build kctl-rs milestone'), lm);
			assert.ok(lm.includes("#2(12kc)"), lm);
			assert.ok(lm.includes("safe end <=#"), lm);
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
			assert.ok(options.sections.transcript.includes("25%"));
			assert.ok(options.sections.transcript.includes("transcript.jsonl"));

			const match = /append\): ([^\s]+transcript\.jsonl)/.exec(options.sections.transcript);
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
				{ role: "user", content: "Goal: build kctl-rs", timestamp: 1000 }, // id 0
				makeAssistantCall("c_465", "cargo test", 2000), // id 1
				makeToolRes("c_465", "X".repeat(8_000), 2100), // id 2 (toolResult!)
				makeAssistantCall("c_467", "git commit", 3000), // id 3 (toolCall!)
				makeToolRes("c_467", "committed", 3100), // id 4
				{ role: "user", content: "Next task", timestamp: 4000 }, // id 5
			]);
			mgr.markAccepted();

			// Round 1: slice [0, 3] — ending on assistant toolCall(c_467) snaps to [0, 4] and creates summary id=6 at active[0].
			mgr.stageCompactionPatch({ start: 0, end: 3, summary: "[Condensed m1-m4]" });
			const res1 = mgr.detectAndApplyEdits();
			assert.equal(res1.changed, true);
			assert.equal(mgr.getActiveEntries()[0]!.id, 6);
			assert.equal(mgr.getActiveEntries()[1]!.id, 5);

			// Round 2: active IDs are now [6, 5, 7, 8] (non-monotonic!). Both [6, 5] and [0, 5] work cleanly.
			mgr.appendMessages([
				makeAssistantCall("c_468", "cargo clippy", 5000), // id 7
				makeToolRes("c_468", "Y".repeat(4_000), 5100), // id 8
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

	it("executes compact_context tool: auto-snaps ranges, trims single toolResult in-place, and enforces shrink guard", async () => {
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
			];
			await h.emit("context", { type: "context", messages: msgs });

			// 1) In-place single toolResult trim [4, 4] preserves toolCallId pairing with #3.
			const trimRes = await compactTool.execute("tc_trim", { replaces: [4, 4], summary: "clippy: 0 warnings" }, undefined, undefined, h.ctx);
			assert.ok(!trimRes.isError, JSON.stringify(trimRes));
			assert.ok(trimRes.content[0].text.includes("[4..4]"));

			// 2) Range compaction starting on toolResult #2 auto-snaps to [1..2].
			const snapRes = await compactTool.execute("tc_snap", { replaces: [2, 2], summary: undefined }, undefined, undefined, h.ctx);
			assert.ok(!snapRes.isError, JSON.stringify(snapRes));
			assert.ok(snapRes.content[0].text.includes("[1..2] (auto-snapped from [2..2])"), snapRes.content[0].text);

			// 3) Shrink guard rejects a summary that bloats a small span by >200 chars.
			const bloatRes = await compactTool.execute(
				"tc_bloat",
				{ replaces: [0, 0], summary: "BLOATED ".repeat(80) },
				undefined,
				undefined,
				h.ctx,
			);
			assert.equal(bloatRes.isError, true);
			assert.ok(bloatRes.content[0].text.includes("grew replaced span"));

			// Turn end adopts both staged compactions cleanly and stamps #first..last on [m].
			const aTurn: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: "compacted" }],
				timestamp: 2000,
				stopReason: "end_turn",
				usage: { input: 50_000, output: 100 },
			} as unknown as AssistantMessage;
			const trTurn = makeToolRes("c_cm", "done", 2100);
			await h.emit("turn_end", { type: "turn_end", message: aTurn, toolResults: [trTurn] });

			const ctxNext = await h.emit("context", { type: "context", messages: [...msgs, aTurn, trTurn] });
			assert.ok(h.entries.some((e) => e.customType === "freehand-memory-edit"));
			assert.equal(ctxNext.messages.length, 5);
			const trimmedTr = ctxNext.messages[2] as ToolResultMessage;
			assert.equal(trimmedTr.role, "toolResult");
			assert.equal(trimmedTr.toolCallId, "c2");
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("enforces >=25% hard tool_call gate while allowing codemode prepend, sub-calls, grace turns, and anti-deadlock escape", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-gate-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "gate-session"); // contextWindow = 200_000 -> 25% = 50_000
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			const msgs: AgentMessage[] = [
				{ role: "user", content: "Build full Rust CLI", timestamp: 1000 },
				makeAssistantCall("c1", "cargo test", 1100),
				makeToolRes("c1", "T".repeat(10_000), 1200),
				makeAssistantCall("c2", "cargo clippy", 1300),
				makeToolRes("c2", "C".repeat(10_000), 1400),
			];
			await h.emit("context", { type: "context", messages: msgs });

			// Record a turn at 60k / 200k = 30% (>= 25% hard gate!).
			const a1 = makeAssistantCall("c3", "echo ok", 2000);
			(a1 as any).usage = { input: 60_000, output: 200, cacheRead: 0, cacheWrite: 0 };
			const tr1 = makeToolRes("c3", "ok", 2100);
			await h.emit("turn_end", { type: "turn_end", message: a1, toolResults: [tr1] });

			// 1) Non-compacting codemode call is BLOCKED on turn 1 (consecutiveBlockedTurns = 1).
			const b1 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_1",
				input: { code: 'return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(b1?.block, true);
			assert.ok(b1.reason.includes("Context hard gate"), b1.reason);
			assert.ok(b1.reason.includes("tools.compact_context"), b1.reason);

			// Sub-calls inside an admitted codemode script (parentToolCallId set) are NEVER blocked.
			const sub = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "sub_1",
				parentToolCallId: "cm_ok",
				input: { path: "Cargo.toml" },
			});
			assert.equal(sub, undefined);

			// ask_user_question is NEVER blocked.
			const ask = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "ask_user_question",
				toolCallId: "ask_1",
				input: { questions: [] },
			});
			assert.equal(ask, undefined);

			// Codemode call that prepends compact_context IS ALLOWED.
			const okCm = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "codemode",
				toolCallId: "cm_ok",
				input: { code: 'await tools.compact_context({ replaces: [0, 2], summary: "m1 done" }); return await tools.read({ path: "Cargo.toml" });' },
			});
			assert.equal(okCm, undefined);

			// Advance turn without compacting so consecutiveBlockedTurns hits 2, then verify escape hatch on turn 3.
			await h.emit("turn_end", { type: "turn_end", message: a1, toolResults: [tr1] });
			const b2 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_2",
				input: { path: "src/main.rs" },
			});
			assert.equal(b2?.block, true);

			await h.emit("turn_end", { type: "turn_end", message: a1, toolResults: [tr1] });
			// 3rd turn after 2 consecutive blocked turns gets anti-deadlock escape pass!
			const escaped = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_3",
				input: { path: "src/main.rs" },
			});
			assert.equal(escaped, undefined);

			// Next turn re-arms the gate; executing compact_context grants post-edit grace turns.
			await h.emit("turn_end", { type: "turn_end", message: a1, toolResults: [tr1] });
			const b4 = await h.emit("tool_call", {
				type: "tool_call",
				toolName: "read",
				toolCallId: "r_4",
				input: { path: "src/main.rs" },
			});
			assert.equal(b4?.block, true);

			const compactTool = h.tools.get("compact_context")!;
			const staged = await compactTool.execute("tc_c", { replaces: [1, 2], summary: "tests green" }, undefined, undefined, h.ctx);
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
			const transcriptPath = /append\): ([^\s]+transcript\.jsonl)/.exec(options.sections.transcript)![1]!;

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
