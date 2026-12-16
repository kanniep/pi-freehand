/**
 * Lifecycle tests for the slim fork: prompt-section injection (no prompt swap),
 * edit adoption via the context hook, turn recording with [m] meter, and
 * revert-on-error. Mock harness trimmed from upstream pi-freehand.
 */

import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import freehandMemoryExtension, { buildTranscriptSection, formatMeterWithFill } from "../extensions/index.ts";
import { createInitialMeta } from "../extensions/meter.ts";

interface MockHarness {
	handlers: Map<string, Array<(...args: any[]) => any>>;
	commands: Map<string, any>;
	entries: Array<{ type: string; customType?: string; data?: unknown }>;
	notifications: Array<{ message: string; level: string }>;
	pi: any;
	ctx: any;
	emit(event: string, payload: any): Promise<any>;
}

function createMockHarness(cwd: string, sessionId: string): MockHarness {
	const handlers = new Map<string, Array<(...args: any[]) => any>>();
	const commands = new Map<string, any>();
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

describe("formatMeterWithFill", () => {
	it("inserts the fill percentage without flag below 18%", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 6;
		meta.lastContextTokens = 131_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta);
		assert.ok(line.includes("ctx 131k/1.05M 12% "), line);
		assert.ok(!line.includes("12%!"), line);
	});

	it("flags fill at or above 18% and appends inline nudge when nudgePath is passed", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 9;
		meta.lastContextTokens = 210_000;
		meta.contextWindow = 1_050_000;
		const plain = formatMeterWithFill(meta);
		assert.ok(plain.includes("ctx 210k/1.05M 20%!"), plain);
		assert.ok(!plain.includes("prune stale ranges"), plain);

		const nudged = formatMeterWithFill(meta, "/tmp/session/transcript.jsonl");
		assert.ok(nudged.includes("ctx 210k/1.05M 20%!"), nudged);
		assert.ok(nudged.includes("prune stale ranges in /tmp/session/transcript.jsonl"), nudged);
	});

	it("omits inline nudge below 18% even when nudgePath is passed", () => {
		const meta = createInitialMeta(1_050_000);
		meta.turn = 3;
		meta.lastContextTokens = 100_000;
		meta.contextWindow = 1_050_000;
		const line = formatMeterWithFill(meta, "/tmp/session/transcript.jsonl");
		assert.ok(!line.includes("prune stale ranges"), line);
	});

	it("leaves the meter unchanged when the context window is unknown", () => {
		const meta = createInitialMeta(null);
		meta.turn = 2;
		meta.lastContextTokens = 90_000;
		const line = formatMeterWithFill(meta);
		assert.ok(!line.includes("%"), line);
	});
});

describe("pi-freehand-memory extension lifecycle", () => {
	it("injects a transcript prompt section without replacing the system prompt", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "section-session");
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			const options: any = { contextFiles: [], sections: {} };
			const res = await h.emit("before_agent_start", {
				type: "before_agent_start",
				messageType: "user",
				prompt: "Fix tests",
				systemPrompt: "default pi prompt",
				systemPromptOptions: options,
			});

			// In-place mutation only: no systemPrompt replacement returned.
			assert.equal(res, undefined);
			assert.ok(typeof options.sections.transcript === "string");
			assert.ok(options.sections.transcript.includes("transcript.jsonl"));
			assert.ok(options.sections.transcript.includes('"replaces":[start,end]'));

			const match = /line\): ([^\s]+transcript\.jsonl)/.exec(options.sections.transcript);
			assert.ok(match);
			assert.ok(existsSync(match[1]!));
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("adopts model-appended patch records via the context hook and meters turns", async () => {
		const root = mkdtempSync(join(tmpdir(), "pfmem-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent-dir");

		try {
			const h = createMockHarness(root, "adoption-session");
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
			const ctx1 = await h.emit("context", { type: "context", messages: [u1] });
			assert.equal(ctx1.messages.length, 1);

			// The model curates: replace entry 0 with a sharper instruction.
			appendFileSync(
				transcriptPath,
				`${JSON.stringify({ replaces: [0, 0], role: "user", content: "Fix failing unit tests" })}\n`,
				"utf8",
			);

			const ctx2 = await h.emit("context", { type: "context", messages: [u1] });
			assert.equal(ctx2.messages.length, 1);
			// The replacement text is adopted; the manager appends an [m] edit confirmation note.
			assert.ok(String(ctx2.messages[0].content).startsWith("Fix failing unit tests"));
			assert.ok(String(ctx2.messages[0].content).includes("[m] edit"));
			assert.ok(h.entries.some((e) => e.customType === "freehand-memory-edit"));

			// A completed turn is recorded with the [m] meter.
			const a1: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: "running tests" }],
				timestamp: 2000,
				stopReason: "end_turn",
				usage: { input: 100, output: 20 },
			} as unknown as AssistantMessage;
			const tr1: ToolResultMessage = {
				role: "toolResult",
				toolCallId: "c1",
				toolName: "bash",
				content: [{ type: "text", text: "ok" }],
				isError: false,
				timestamp: 2100,
			};
			await h.emit("turn_end", { type: "turn_end", message: a1, toolResults: [tr1] });

			const onDisk = readFileSync(transcriptPath, "utf8");
			assert.ok(onDisk.includes("[m]"));
			assert.ok(onDisk.includes("running tests"));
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
