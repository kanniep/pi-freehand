/**
 * Lifecycle & unit tests for pi-freehand-memory:
 * - Prompt-section injection (no prompt swap)
 * - [m] meter with #first..last IDs, fill %, >=18%! flag, and zero-turn landmarks
 * - Auto-snapping [start, end] across toolCall/toolResult boundaries (kctl-rs regression)
 * - Native compact_context tool (range compaction, in-place toolResult trim, shrink guard)
 * - Edit adoption via context/turn_end hooks and revert-on-error
 */

import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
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
			buildSessionProjection: () => ({ messages: [] as AgentMessage[] }),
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
	it("inserts #first..last IDs and fill percentage without flag below 18%", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 6;
		meta.lastContextTokens = 131_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, { idSpan: [0, 42] });
		assert.ok(line.includes("[m] t6 #0..42 ctx 131k/1.05M 12% "), line);
		assert.ok(!line.includes("12%!"), line);
	});

	it("flags fill at >=18% and appends compact_context landmark hint when nudged", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 9;
		meta.lastContextTokens = 210_000;
		meta.contextWindow = 1_050_000;
		const plain = formatMeterWithFill(meta, { idSpan: [0, 120] });
		assert.ok(plain.includes("[m] t9 #0..120 ctx 210k/1.05M 20%!"), plain);
		assert.ok(!plain.includes("compact_context"), plain);

		const nudged = formatMeterWithFill(meta, {
			idSpan: [0, 120],
			nudge: true,
			landmarks: 'turns: #0 "Build kctl-rs" | big: #44(38kc) | safe end <=#112',
		});
		assert.ok(nudged.includes("ctx 210k/1.05M 20%!"), nudged);
		assert.ok(nudged.includes("compact_context({replaces:[start,end], summary})"), nudged);
		assert.ok(nudged.includes("safe end <=#112"), nudged);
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

	it("auto-snaps raw JSONL range patches starting on a toolResult (kctl-rs regression)", async () => {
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

			// Model slices [2, 3] — starting on toolResult(c_465) and ending on assistant toolCall(c_467)!
			appendFileSync(
				mgr.transcriptPath,
				`${JSON.stringify({ replaces: [2, 3], role: "user", content: "[Condensed m1-m4]" })}\n`,
				"utf8",
			);

			const res = mgr.detectAndApplyEdits();
			assert.equal(res.changed, true);
			assert.equal(res.errorNote, undefined);
			// Entries 1..4 were snapped together into one summary, leaving [0, summary, 5] (coalesced user msgs -> 1 msg).
			const activeEntries = mgr.getActiveEntries();
			assert.deepEqual(
				activeEntries.map((e) => e.record.role),
				["user", "user", "user"],
			);
			assert.equal(activeEntries[1]!.record.content, "[Condensed m1-m4]");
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
			// Remaining: user(0), assistant(3), trimmed toolResult(4->patch), assistant(aTurn), toolResult(trTurn)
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
				`${JSON.stringify({ replaces: [0, 0], role: "user", content: "Fix failing unit tests" })}\n`,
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
