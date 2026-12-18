/**
 * Native Pi 1.10 SessionManager DAG integration & Tier 0 structural stub tests (pi-sawtooth v2):
 * - Deterministic structural stubs (JSON, git diff, failing test diagnostics, code symbols)
 * - In-place [id, id] ContextEditEntryDraft observation masking (with & without summary)
 *   preserving role:"toolResult" and toolCallId in SessionManager.buildSessionProjection()
 * - Multi-cycle Regime 2 sawtooth range folds preserving cycle-1 prefix byte-identically,
 *   followed by AgentFold [0..N] consolidation
 * - Lossless recall directly from SessionManager.getBranch() raw entries + TokenPilot >=2x pinning
 * - Native /tree branch isolation via SessionManager.branch(): fold on Branch A -> jump to
 *   ancestor on Branch B (raw entries restored!) -> return to Branch A (folds & pins intact!)
 * - Failed turn rollback (stopReason:"error" discards uncommitted drafts cleanly)
 */

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import {
	SessionManager,
	type SessionBoundaryDraft,
} from "@earendil-works/pi-coding-agent";
import sawtoothExtension, {
	buildStructuralStub,
} from "../extensions/index.ts";

function makeUserMsg(text: string, ts = 1000): UserMessage {
	return { role: "user", content: text, timestamp: ts };
}

function makeAssistantToolCallMsg(callId: string, cmd: string, ts = 1100, inputTok = 12_000): AssistantMessage {
	return {
		role: "assistant",
		api: "google-generative-ai",
		provider: "google",
		model: "gemini-4-carbon",
		content: [{ type: "toolCall", id: callId, name: "bash", arguments: { command: cmd } }],
		stopReason: "toolUse",
		usage: {
			input: 2_000,
			output: 120,
			cacheRead: Math.max(0, inputTok - 2_000),
			cacheWrite: 0,
			totalTokens: inputTok + 120,
			cost: { input: 0.008, output: 0.002, cacheRead: 0.002, cacheWrite: 0, total: 0.012 },
		},
		timestamp: ts,
	};
}

function makeAssistantTextMsg(text: string, ts = 1500, stopReason: "stop" | "error" = "stop"): AssistantMessage {
	return {
		role: "assistant",
		api: "google-generative-ai",
		provider: "google",
		model: "gemini-4-carbon",
		content: [{ type: "text", text }],
		stopReason,
		...(stopReason === "error" ? { errorMessage: "simulated upstream 500" } : {}),
		usage: {
			input: 1_500,
			output: 80,
			cacheRead: 8_000,
			cacheWrite: 0,
			totalTokens: 9_580,
			cost: { input: 0.006, output: 0.001, cacheRead: 0.0016, cacheWrite: 0, total: 0.0086 },
		},
		timestamp: ts,
	};
}

function makeToolResultMsg(callId: string, text: string, ts = 1200, isError = false): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId: callId,
		toolName: "bash",
		content: [{ type: "text", text }],
		isError,
		timestamp: ts,
	};
}

function applyBoundaryDraftsToSessionManager(sm: SessionManager, drafts: SessionBoundaryDraft[]): void {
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
				sm.appendCompaction(draft.summary, draft.firstKeptEntryId, 10_000, draft.details, true, draft.usage);
				break;
		}
	}
}

function createRealNativeHarness(cwd: string, existingSm?: SessionManager) {
	const sm = existingSm ?? SessionManager.inMemory(cwd);
	const handlers = new Map<string, Array<(...args: any[]) => any>>();
	const commands = new Map<string, any>();
	const toolsMap = new Map<string, any>();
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
			sm.appendCustomEntry(customType, data);
		},
	};

	const ctx = {
		cwd,
		mode: "tui",
		hasUI: true,
		model: {
			id: "gemini-4-carbon",
			provider: "google",
			api: "google-generative-ai",
			contextWindow: 1_048_576,
			cost: { input: 4, output: 20, cacheRead: 0.2, cacheWrite: 0 },
		},
		sessionManager: sm,
		ui: {
			notify(message: string, level = "info") {
				notifications.push({ message, level });
			},
		},
	};

	sawtoothExtension(pi as any);

	async function emit(event: string, payload: any) {
		const list = handlers.get(event) ?? [];
		let result: any;
		for (const fn of list) {
			const r = await fn(payload, ctx);
			if (r !== undefined) result = r;
		}
		return result;
	}

	async function runToolTurn(
		callId: string,
		cmd: string,
		toolOutput: string,
		beforeFinishTurn?: () => Promise<void>,
		usageOverride?: { input?: number; cacheRead?: number },
	) {
		const aMsg = makeAssistantToolCallMsg(callId, cmd);
		if (usageOverride) {
			aMsg.usage = {
				...aMsg.usage,
				input: usageOverride.input ?? aMsg.usage.input,
				cacheRead: usageOverride.cacheRead ?? aMsg.usage.cacheRead,
				totalTokens: (usageOverride.input ?? aMsg.usage.input) + (usageOverride.cacheRead ?? aMsg.usage.cacheRead) + aMsg.usage.output,
			};
		}
		const trMsg = makeToolResultMsg(callId, toolOutput);
		const aId = sm.appendMessage(aMsg);
		const trId = sm.appendMessage(trMsg);
		if (beforeFinishTurn) await beforeFinishTurn();
		const boundaryRes = await emit("turn_end", {
			type: "turn_end",
			turnIndex: 0,
			message: aMsg,
			toolResults: [trMsg],
			messageEntryId: aId,
			toolResultEntryIds: [trId],
			outcome: "completed",
			entries: [] as SessionBoundaryDraft[],
			continue: false,
		});
		if (boundaryRes?.entries?.length) {
			applyBoundaryDraftsToSessionManager(sm, boundaryRes.entries);
		}
		return { aId, trId, boundaryRes };
	}

	return { sm, ctx, toolsMap, commands, notifications, emit, runToolTurn };
}

describe("Tier 0 deterministic structural stubs (extensions/structural-stub.ts)", () => {
	it("extracts JSON keys/scalars, unified git diffs, and failing test diagnostics under 900 chars", () => {
		const bigJson = JSON.stringify({
			status: "failed",
			exit_code: 1,
			total: 412,
			results: Array.from({ length: 200 }, (_, i) => ({ id: i, payload: "x".repeat(80) })),
		});
		const jsonStub = buildStructuralStub(bigJson, { id: 14, toolName: "bash" });
		assert.ok(jsonStub.length < 900, `stub too long: ${jsonStub.length}`);
		assert.ok(jsonStub.includes("JSON object"));
		assert.ok(jsonStub.includes("status=failed"));
		assert.ok(jsonStub.includes("exit_code=1"));
		assert.ok(jsonStub.includes("compact_context({recall:[14,14], grep?})"));

		const bigDiff = [
			"diff --git a/src/engine.rs b/src/engine.rs",
			"--- a/src/engine.rs",
			"+++ b/src/engine.rs",
			"@@ -10,4 +10,6 @@",
			"+pub fn solve() -> usize { 42 }",
			"-pub fn old() {}",
			...Array.from({ length: 400 }, (_, i) => `+// line ${i}`),
		].join("\n");
		const diffStub = buildStructuralStub(bigDiff, { id: 22, toolName: "bash" });
		assert.ok(diffStub.includes("Unified diff: 1 file(s) [src/engine.rs]"));
		assert.ok(diffStub.includes("1 hunk(s)"));

		const testFail = [
			...Array.from({ length: 250 }, (_, i) => `ok ${i} - suite pass`),
			"FAIL src/auth.test.ts > rejects expired token",
			"AssertionError: expected 200 to equal 401",
			"# tests 251",
			"# pass 250",
			"# fail 1",
		].join("\n");
		const diagStub = buildStructuralStub(testFail, { id: 31, toolName: "bash", isError: true });
		assert.ok(diagStub.includes("[ERROR]"));
		assert.ok(diagStub.includes("FAIL src/auth.test.ts"));
		assert.ok(diagStub.includes("AssertionError"));
	});
});

describe("pi-sawtooth v2 Native Pi 1.10 SessionManager DAG integration", () => {
	it("masks bulky toolResult in-place via native ContextEditEntryDraft (0-token auto-stub), preserves toolCallId, and supports lossless grep recall + TokenPilot pinning", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-mask-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			h.sm.appendMessage(makeUserMsg("Run full cargo test suite"));
			const secretLine = "UNIQUE_PANIC_MARKER_7781 at crates/core/src/raft.rs:412";
			const bulkyLog = [
				...Array.from({ length: 300 }, (_, i) => `test case_${i} ... ok (${"a".repeat(50)})`),
				`FAIL: ${secretLine}`,
				"test result: FAILED. 300 passed; 1 failed;",
			].join("\n");
			await h.runToolTurn("call_cargo_1", "cargo test", bulkyLog);

			// Next turn: mask #2 ([2, 2]) with NO summary -> auto-generates Tier 0 structural stub!
			const compactTool = h.toolsMap.get("compact_context")!;
			await h.runToolTurn("call_mask_1", "echo next", "done", async () => {
				const res = await compactTool.execute("tc_compact", { replaces: [2, 2] }, undefined, undefined, h.ctx);
				assert.ok(!res.isError, JSON.stringify(res));
				assert.ok(res.content[0].text.includes("Staged compaction [2..2]"));
			});

			// Verify native SessionManager projection replaced #2 in-place while preserving role & toolCallId!
			const proj = h.sm.buildSessionProjection();
			const maskedTr = proj.messages.find(
				(m) => m.role === "toolResult" && (m as ToolResultMessage).toolCallId === "call_cargo_1",
			) as ToolResultMessage | undefined;
			assert.ok(maskedTr, "toolResult with original toolCallId must remain in SessionManager projection");
			const projectedText = (maskedTr.content[0] as { type: "text"; text: string }).text;
			assert.ok(projectedText.includes("[Structural stub #2 (bash):"));
			assert.ok(projectedText.length < 1_500, `expected stub < 1500 chars, got ${projectedText.length}`);

			// Lossless recall with grep still finds the exact unedited raw panic line from SessionManager!
			const r1 = await compactTool.execute(
				"tc_rec1",
				{ recall: [2, 2], grep: "UNIQUE_PANIC_MARKER_7781" },
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(r1.content[0].text.includes(secretLine), r1.content[0].text);

			// Second recall triggers TokenPilot >=2x pinning warning on subsequent fold covering #2!
			await compactTool.execute("tc_rec2", { recall: [2, 2], grep: "raft.rs" }, undefined, undefined, h.ctx);
			const foldRes = await compactTool.execute(
				"tc_fold_pin",
				{ replaces: [0, 2], summary: "[Condensed] cargo test failure investigated" },
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!foldRes.isError);
			assert.ok(
				foldRes.content[0].text.includes("pinned (recalled >=2x): #2"),
				`expected TokenPilot pin warning, got: ${foldRes.content[0].text}`,
			);
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("preserves /tree branch isolation natively via SessionManager.branch() and preserves cycle-1 prefix across cycle-2 sawtooth folds", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-tree-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			// Milestone 1 (#0..#2)
			h.sm.appendMessage(makeUserMsg("Milestone 1: implement parser"));
			const m1Turn = await h.runToolTurn("c_m1", "npm test", "P".repeat(10_000));
			const branchPointBeforeFold = m1Turn.trId; // Save leaf ID BEFORE any fold!

			// Milestone 2 (#3..#5): fold Milestone 1 [0..2] during Milestone 2
			const compactTool = h.toolsMap.get("compact_context")!;
			h.sm.appendMessage(makeUserMsg("Milestone 2: implement optimizer"));
			await h.runToolTurn("c_m2", "npm test", "O".repeat(10_000), async () => {
				const res = await compactTool.execute(
					"tc_f1",
					{ replaces: [0, 2], summary: "[Condensed #0..#2] parser green" },
					undefined,
					undefined,
					h.ctx,
				);
				assert.ok(!res.isError, JSON.stringify(res));
			});

			const afterFold1 = h.sm.buildSessionProjection().messages;
			const firstMsgFold1 = JSON.stringify(afterFold1[0]);
			assert.ok(firstMsgFold1.includes("[Condensed #0..#2] parser green"));
			assert.ok(!JSON.stringify(afterFold1).includes("PPPPPPPPPP"));

			// Milestone 3 (#6..#8): fold Milestone 2 [3..5] while keeping Milestone 1 summary (#0) byte-identical!
			h.sm.appendMessage(makeUserMsg("Milestone 3: ship CLI"));
			const foldedLeafTurn = await h.runToolTurn("c_m3", "npm test", "C".repeat(4_000), async () => {
				const res = await compactTool.execute(
					"tc_f2",
					{ replaces: [3, 5], summary: "[Condensed #3..#5] optimizer green" },
					undefined,
					undefined,
					h.ctx,
				);
				assert.ok(!res.isError, JSON.stringify(res));
			});
			const branchALeafId = h.sm.getLeafId()!;
			assert.ok(foldedLeafTurn);

			const afterFold2 = h.sm.buildSessionProjection().messages;
			assert.equal(
				JSON.stringify(afterFold2[0]),
				firstMsgFold1,
				"Cycle-1 leading summary must remain 100% byte-identical in KV-cache after Cycle-2 fold",
			);
			assert.ok(JSON.stringify(afterFold2[1]).includes("[Condensed #3..#5] optimizer green"));

			// Simulate /tree jump back to branchPointBeforeFold (Branch B)!
			h.sm.branch(branchPointBeforeFold);
			await h.emit("session_tree", { type: "session_tree" });

			const branchBMessages = h.sm.buildSessionProjection().messages;
			assert.ok(
				JSON.stringify(branchBMessages).includes("PPPPPPPPPP"),
				"Branch B before fold must see original raw Milestone 1 output untouched",
			);

			// Jump back to Branch A leaf via /tree -> both folds are immediately restored!
			h.sm.branch(branchALeafId);
			await h.emit("session_tree", { type: "session_tree" });
			const restoredBranchA = h.sm.buildSessionProjection().messages;
			assert.ok(!JSON.stringify(restoredBranchA).includes("PPPPPPPPPP"));
			assert.ok(JSON.stringify(restoredBranchA[0]).includes("[Condensed #0..#2] parser green"));
			assert.ok(JSON.stringify(restoredBranchA[1]).includes("[Condensed #3..#5] optimizer green"));
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("discards uncommitted staged drafts cleanly when turn_end outcome is error", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-err-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			h.sm.appendMessage(makeUserMsg("Initial task"));
			await h.runToolTurn("c_1", "ls", "RAW_PAYLOAD_KEEP_ME_".repeat(300));

			const compactTool = h.toolsMap.get("compact_context")!;
			const staged = await compactTool.execute(
				"tc_err",
				{ replaces: [0, 2], summary: "[Should be discarded on provider error]" },
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!staged.isError);

			const errMsg = makeAssistantTextMsg("", 2000, "error");
			const errId = h.sm.appendMessage(errMsg);
			const boundaryRes = await h.emit("turn_end", {
				type: "turn_end",
				turnIndex: 1,
				message: errMsg,
				toolResults: [],
				messageEntryId: errId,
				toolResultEntryIds: [],
				outcome: "error",
				entries: [],
				continue: false,
			});
			assert.deepEqual(boundaryRes, {
				entries: [{ type: "context_edit", targetId: errId, replacement: null }],
			});
			applyBoundaryDraftsToSessionManager(h.sm, (boundaryRes as any).entries);
			assert.ok(
				JSON.stringify(h.sm.buildSessionProjection().messages).includes("RAW_PAYLOAD_KEEP_ME_"),
				"Error turn must not commit staged context_edit drafts",
			);
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("protects the in-flight trailing assistant toolCall entry when compact_context runs mid-turn (real AgentSession ordering)", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-inflight-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			await h.emit("session_start", { type: "session_start", reason: "startup" });

			h.sm.appendMessage(makeUserMsg("Step 1"));
			await h.runToolTurn("c_step1", "ls", "OLD_OUTPUT_".repeat(400));

			// Real AgentSession appends the in-flight assistant toolCall BEFORE executing compact_context!
			const inFlightAssistant = makeAssistantToolCallMsg("c_codemode_now", "codemode");
			const aId = h.sm.appendMessage(inFlightAssistant);

			const compactTool = h.toolsMap.get("compact_context")!;
			// Agent passes an over-wide span [0, 999]; in-flight assistant toolCall must NOT be folded!
			const staged = await compactTool.execute(
				"c_codemode_now",
				{ replaces: [0, 999], summary: "[Condensed Step 1]" },
				undefined,
				undefined,
				h.ctx,
			);
			assert.ok(!staged.isError, JSON.stringify(staged));

			// Now AgentSession appends toolResult for c_codemode_now and fires turn_end
			const trMsg = makeToolResultMsg("c_codemode_now", "codemode completed");
			const trId = h.sm.appendMessage(trMsg);
			const boundaryRes = await h.emit("turn_end", {
				type: "turn_end",
				turnIndex: 1,
				message: inFlightAssistant,
				toolResults: [trMsg],
				messageEntryId: aId,
				toolResultEntryIds: [trId],
				outcome: "completed",
				entries: [],
				continue: false,
			});
			if (boundaryRes?.entries?.length) {
				applyBoundaryDraftsToSessionManager(h.sm, boundaryRes.entries);
			}

			const msgs = h.sm.buildSessionProjection().messages;
			const hasAssistantCall = msgs.some(
				(m) => m.role === "assistant" && JSON.stringify(m.content).includes("c_codemode_now"),
			);
			const hasPairedToolResult = msgs.some(
				(m) => m.role === "toolResult" && (m as ToolResultMessage).toolCallId === "c_codemode_now",
			);
			assert.ok(hasAssistantCall, "in-flight assistant toolCall must survive mid-turn compaction");
			assert.ok(hasPairedToolResult, "in-flight toolResult must remain paired with assistant toolCall");
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("preserves exact provider lastContextTokens on normal turns, keeps monotonic idSpan after native compaction, and ignores v1 sawtooth-edit entries in hasNativeBranchEdits", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-calibration-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			// Legacy v1 appended customType="sawtooth-edit"; hasNativeBranchEdits must NOT treat that alone as native v2!
			h.sm.appendCustomEntry("sawtooth-edit", { mode: "append", ranges: [[0, 3]] });
			const { hasNativeBranchEdits } = await import("../extensions/session-bridge.ts");
			assert.equal(hasNativeBranchEdits(h.sm.getBranch()), false);

			await h.emit("session_start", { type: "session_start", reason: "startup" });
			h.sm.appendMessage(makeUserMsg("Old turn 1"));
			await h.runToolTurn("c_old1", "read", "X".repeat(16_000), undefined, { input: 2_000, cacheRead: 20_000 });
			const keptUserId = h.sm.appendMessage(makeUserMsg("Kept turn 2"));
			await h.runToolTurn("c_kept2", "read", "Y".repeat(20_000), undefined, { input: 1_500, cacheRead: 22_000 });

			// Native compaction drops Old turn 1 and keeps from keptUserId onward
			h.sm.appendCompaction("Native checkpoint summary", keptUserId, 23_500);
			h.sm.appendMessage(makeUserMsg("Post-compaction turn 3"));
			// Provider reports exact 18,500 tokens (1,000 + 17,500) even though raw chars/4 would differ
			await h.runToolTurn("c_post3", "ls", "Z".repeat(40_000), undefined, { input: 1_000, cacheRead: 17_500 });

			const projectedMsgs = h.sm.buildSessionProjection().messages;
			const lastMsgText = JSON.stringify(projectedMsgs[projectedMsgs.length - 1]);
			// Exact provider 18.5k (no ~ estimate override!) and monotonic post-compaction span (#2..8, not #0..8)
			assert.match(lastMsgText, /ctx 18\.5k\/157k-bud/);
			assert.doesNotMatch(lastMsgText, /#0\.\./);
			assert.equal(hasNativeBranchEdits(h.sm.getBranch()), true);
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("does NOT emit a sunk-cost cold-cache free-fold window after a single re-primed cold miss, only when >=2 consecutive turns are uncached", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-cold-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h = createRealNativeHarness(root);
			await h.emit("session_start", { type: "session_start", reason: "startup" });
			h.sm.appendMessage(makeUserMsg("Milestone 1"));
			await h.runToolTurn("c_m1", "bash", "A".repeat(80_000), undefined, { input: 25_000, cacheRead: 0 });
			h.sm.appendMessage(makeUserMsg("Milestone 2"));
			await h.runToolTurn("c_m2", "bash", "B".repeat(80_000), undefined, { input: 5_000, cacheRead: 45_000 });

			// Single post-idle TTL miss at 90k: prefill ALREADY re-primed the cache -> must NOT nag cold-cache free-fold!
			h.sm.appendMessage(makeUserMsg("Milestone 3 after coffee break"));
			await h.runToolTurn("c_m3", "bash", "C".repeat(20_000), undefined, { input: 90_000, cacheRead: 0 });
			let msgs = h.sm.buildSessionProjection().messages;
			let tailText = JSON.stringify(msgs[msgs.length - 1]);
			assert.ok(!tailText.includes("cold-cache free-fold window"), "single re-primed cold miss must not claim ~0 extra cache-bust cost: " + tailText);

			// Second consecutive uncached turn (caching truly disabled/inactive on backend) -> free-fold window IS valid
			h.sm.appendMessage(makeUserMsg("Milestone 4 on uncached endpoint"));
			await h.runToolTurn("c_m4", "bash", "D".repeat(20_000), undefined, { input: 95_000, cacheRead: 0 });
			msgs = h.sm.buildSessionProjection().messages;
			tailText = JSON.stringify(msgs[msgs.length - 1]);
			assert.ok(tailText.includes("cold-cache free-fold window"), "2 consecutive uncached turns should expose cold-cache free-fold window: " + tailText);
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("persists runtime-detected observedHeadSnapshotCache in native sawtooth-pins across extension reload", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-v2-hspersist-"));
		const prevDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = join(root, "agent");
		try {
			const h1 = createRealNativeHarness(root);
			// Custom unknown proxy model (not matching google/gemini statically)
			h1.ctx.model = {
				id: "custom-proprietary-1m",
				provider: "acme-proxy",
				api: "openai-completions",
				contextWindow: 1_048_576,
				cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
			};
			await h1.emit("session_start", { type: "session_start", reason: "startup" });
			// Build >25k preserved prefix (#0..#2), then trim a later entry (#5) via [5,5]
			h1.sm.appendMessage(makeUserMsg("Step 1"));
			await h1.runToolTurn("c1", "bash", "P".repeat(90_000), undefined, { input: 28_000, cacheRead: 0 });
			h1.sm.appendMessage(makeUserMsg("Step 2"));
			await h1.runToolTurn("c2", "bash", "Q".repeat(80_000), undefined, { input: 22_000, cacheRead: 28_000 });
			h1.sm.appendMessage(makeUserMsg("Step 3"));
			const compactTool1 = h1.toolsMap.get("compact_context")!;
			await h1.runToolTurn("c3", "bash", "R".repeat(80_000), async () => {
				const res = await compactTool1.execute("tc_trim", { replaces: [5, 5] }, undefined, undefined, h1.ctx);
				assert.ok(!res.isError);
			}, { input: 20_000, cacheRead: 50_000 });

			// Post-edit call: provider collapses cacheRead to 2,000 (<25% of ~25k preserved prefix) -> detects & persists headSnapshotCache!
			for (let k = 0; k < 4; k++) {
				h1.sm.appendMessage(makeUserMsg("Warm step " + k));
				await h1.runToolTurn("cw_" + k, "bash", "W".repeat(30_000), undefined, {
					input: k === 0 ? 60_000 : 8_000,
					cacheRead: k === 0 ? 2_000 : 85_000 + k * 8_000,
				});
			}

			// Reload onto a brand-new extension instance sharing the same SessionManager DAG!
			const h2 = createRealNativeHarness(root, h1.sm);
			h2.ctx.model = { ...h1.ctx.model };
			await h2.emit("session_start", { type: "session_start", reason: "reload" });
			h2.sm.appendMessage(makeUserMsg("Post-reload warm turn at ~100k (>7.5% of 1.05M)"));
			await h2.runToolTurn("c_after_reload", "bash", "Z".repeat(70_000), undefined, { input: 18_000, cacheRead: 88_000 });
			const msgs = h2.sm.buildSessionProjection().messages;
			const lastText = JSON.stringify(msgs[msgs.length - 1]);
			assert.ok(!lastText.includes("[m] opportunistic"), "persisted headSnapshotCache must suppress warm below-gate opportunistic nags after /reload: " + lastText);
		} finally {
			if (prevDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevDir;
			rmSync(root, { recursive: true, force: true });
		}
	});
});
