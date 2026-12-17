import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync, readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { aggregateEvents, createJsonlSplitter, createRng, promptTokens, shuffled, type RunResult, type Usage } from "../scripts/ab/protocol.ts";
import { maskToolResults } from "../scripts/ab/arms/masking-only.ts";
import { analyze } from "../scripts/ab/analyze.ts";
import { runExperiment } from "../scripts/ab/runner.ts";
import { TASKS } from "../scripts/ab/tasks.ts";

function usage(input: number, output: number, cacheRead: number, cacheWrite: number): Usage {
	const cost = { input: input * 3e-6, output: output * 15e-6, cacheRead: cacheRead * 0.3e-6, cacheWrite: cacheWrite * 3.75e-6 };
	return { input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite, cost: { ...cost, total: cost.input + cost.output + cost.cacheRead + cost.cacheWrite } };
}

describe("A/B JSONL framing (strict LF, Unicode-safe)", () => {
	it("does NOT split on U+2028/U+2029 inside JSON strings; reassembles partial chunks; strips CR", () => {
		const s = createJsonlSplitter();
		const obj = { type: "message_end", text: "a\u2028b\u2029c" };
		const line = JSON.stringify(obj) + "\r\n";
		const buf = Buffer.from(line, "utf8");
		const out: string[] = [];
		for (let i = 0; i < buf.length; i += 3) out.push(...s.push(buf.subarray(i, i + 3)));
		out.push(...s.flush());
		assert.equal(out.length, 1, "Unicode separators must not create extra records");
		assert.deepEqual(JSON.parse(out[0]!), obj);
	});
	it("splits multiple LF-terminated records and ignores blank lines", () => {
		const s = createJsonlSplitter();
		const out = [...s.push('{"a":1}\n\n{"b":2}\n'), ...s.flush()];
		assert.equal(out.length, 2);
		assert.equal(JSON.parse(out[1]!).b, 2);
	});
});

describe("A/B event aggregation (real billing capture)", () => {
	it("sums main-call + summarizer cost, computes hit%, peak ctx, turns, compactions", () => {
		const events = [
			{ type: "session", id: "s1", timestamp: 1000 },
			{ type: "turn_start" },
			{ type: "message_end", message: { role: "assistant", usage: usage(1000, 200, 8000, 0), timestamp: 1100 } },
			{ type: "tool_execution_end", toolName: "bash", isError: false },
			{ type: "turn_end" },
			{ type: "compaction_start", reason: "threshold" },
			{ type: "compaction_end", reason: "threshold", aborted: false, result: { tokensBefore: 9000, estimatedTokensAfter: 2000, usage: usage(9000, 500, 0, 0) } },
			{ type: "turn_start" },
			{ type: "message_end", message: { role: "assistant", usage: usage(500, 150, 2000, 0), timestamp: 1200 } },
			{ type: "tool_execution_end", toolName: "read", isError: true },
			{ type: "turn_end" },
			{ type: "auto_retry_start", attempt: 1 },
			{ type: "agent_settled", aborted: false },
		];
		const r = aggregateEvents(events, { taskId: "t", seed: 0, arm: "sawtooth", blockId: "t#0", orderIdx: 0, model: "m", thinking: "off", startedAt: 1000, rawEventsFile: null, success: true, successDetail: "ok" });
		assert.equal(r.calls.length, 2);
		assert.equal(r.turns, 2);
		assert.equal(r.toolCalls, 2);
		assert.equal(r.toolErrors, 1);
		assert.equal(r.retries, 1);
		assert.equal(r.compactionCount, 1);
		assert.equal(r.totalCacheRead, 10000);
		assert.equal(r.peakCtxTokens, promptTokens(usage(1000, 200, 8000, 0)));
		assert.ok(r.summarizerCostUsd > 0);
		const expected = r.calls.reduce((s, c) => s + c.usage.cost.total, 0) + r.summarizerCostUsd;
		assert.ok(Math.abs(r.totalCostUsd - expected) < 1e-5);
		assert.equal(r.cacheHitPct, Math.round((10000 / (10000 + 1500 + 0)) * 1000) / 10);
	});
});

describe("A/B masking-only arm (pure transform)", () => {
	it("stubs bulky toolResult, leaves small + non-toolResult untouched", () => {
		const big = "x".repeat(5000);
		const msgs = [
			{ role: "user", content: "hi" },
			{ role: "toolResult", toolName: "bash", content: [{ type: "text", text: big }] },
			{ role: "toolResult", toolName: "read", content: [{ type: "text", text: "small" }] },
		];
		let id = 0;
		const out = maskToolResults(msgs, () => ++id);
		assert.equal(out[0], msgs[0]);
		const stubText = (out[1]!.content as { text: string }[])[0]!.text;
		assert.ok(stubText.length < big.length);
		assert.ok(stubText.includes("Structural stub"));
		assert.equal(out[2], msgs[2]);
	});
});

function mkResult(arm: RunResult["arm"], blockId: string, cost: number, success: boolean): RunResult {
	return { taskId: blockId.split("#")[0]!, seed: 0, arm, blockId, orderIdx: 0, sessionId: null, sessionFile: null, startedAt: 0, endedAt: 1, wallMs: 1, model: "m", thinking: "off", turns: 10, toolCalls: 5, toolErrors: 0, calls: [], totalCostUsd: cost, totalInput: 0, totalOutput: 0, totalCacheRead: 0, totalCacheWrite: 0, cacheHitPct: 0, peakCtxTokens: 0, compactions: [], compactionCount: 0, summarizerCostUsd: 0, retries: 0, aborted: false, success, successDetail: "", rawEventsFile: null };
}

describe("A/B paired analysis", () => {
	it("detects real savings: meanDelta<0, CI entirely <0, non-inferior solve rate", () => {
		const rs: RunResult[] = [];
		for (let b = 0; b < 6; b++) { rs.push(mkResult("baseline-none", "t#" + b, 1.0, true), mkResult("sawtooth", "t#" + b, 0.7, true)); }
		const rep = analyze(rs, { bootstrap: 500, seed: 42 });
		const c = rep.comparisons.find((x) => x.arm === "sawtooth")!;
		assert.ok(c.meanDeltaUsd < 0);
		assert.ok(c.ci95[1] < 0, "upper CI bound must be < 0 for a clean saving");
		assert.equal(c.nonInferior, true);
		assert.equal(c.solveDeltaPp, 0);
	});
	it("flags solve-rate non-inferiority VIOLATION when arm fails more", () => {
		const rs: RunResult[] = [];
		for (let b = 0; b < 6; b++) { rs.push(mkResult("baseline-none", "t#" + b, 1.0, true), mkResult("sawtooth", "t#" + b, 0.7, b < 3)); }
		const rep = analyze(rs, { bootstrap: 200, seed: 42, marginPp: 2 });
		const c = rep.comparisons.find((x) => x.arm === "sawtooth")!;
		assert.equal(c.nonInferior, false);
		assert.ok(c.solveDeltaPp < -2);
	});
});

describe("A/B objective graders discriminate buggy vs fixed", () => {
	it("each task fails on shipped buggy code and passes on a correct fix", () => {
		const fixes: Record<string, [string, string]> = {
			"bugfix-cart": ["cart.js", "export function computeTotal(items, discountRate = 0){let s=0;for(const it of items)s+=it.price*it.quantity;return Math.round(s*(1-discountRate)*100)/100;}"],
			"feature-slugify": ["slugify.js", "export function slugify(t){return t.normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-+|-+$/g,'');}"],
			"refactor-config": ["config.js", "export function parseConfig(text){const o={};for(const line of text.split('\\n')){const s=line.trim();if(!s||s.startsWith('#'))continue;const i=s.indexOf('=');if(i<0)continue;const k=s.slice(0,i).trim();let v=s.slice(i+1).trim();if((v[0]==='\"'&&v.endsWith('\"'))||(v[0]===\"'\"&&v.endsWith(\"'\")))v=v.slice(1,-1);if(v==='true')o[k]=true;else if(v==='false')o[k]=false;else if(/^-?\\d+$/.test(v))o[k]=Number(v);else o[k]=v;}return o;}"],
		};
		for (const task of TASKS.filter((t) => !t.long)) {
			const dir = mkdtempSync(join(tmpdir(), "ab-grade-"));
			try {
				task.setup(dir);
				assert.equal(task.check(dir).success, false, task.id + " must FAIL on buggy initial code");
				const [file, code] = fixes[task.id]!;
				writeFileSync(join(dir, file), code);
				const res = task.check(dir);
				assert.equal(res.success, true, task.id + " must PASS on correct fix: " + res.detail);
			} finally { rmSync(dir, { recursive: true, force: true }); }
		}
	});
});

describe("A/B long-horizon tasks fail on buggy setup", () => {
	it("each long task grader fails on initial buggy code", () => {
		for (const task of TASKS.filter((t) => t.long)) {
			const dir = mkdtempSync(join(tmpdir(), "ab-long-"));
			try {
				task.setup(dir);
				assert.equal(task.check(dir).success, false, task.id + " must fail on buggy setup");
			} finally { rmSync(dir, { recursive: true, force: true }); }
		}
	});
});

describe("A/B dry-run end-to-end pipeline", () => {
	it("runExperiment produces valid results JSONL + analyzable savings without API spend", async () => {
		const dir = mkdtempSync(join(tmpdir(), "ab-dry-"));
		const out = join(dir, "results.jsonl");
		try {
			const results = await runExperiment({ arms: ["baseline-none", "sawtooth"], seeds: 2, taskIds: ["all"], model: "mock", thinking: "off", shuffleSeed: 1337, dryRun: true, piBin: "pi", timeoutSec: 10, keep: false, out, runsDir: join(dir, "runs"), rootDir: process.cwd() });
			assert.equal(results.length, TASKS.length * 2 * 2);
			assert.ok(existsSync(out));
			const lines = readFileSync(out, "utf8").split("\n").filter(Boolean);
			assert.equal(lines.length, results.length);
			for (const r of results) { assert.ok(r.calls.length > 0); assert.ok(r.totalCostUsd >= 0); assert.ok(r.blockId.length > 0); }
			const rep = analyze(results, { bootstrap: 300, seed: 7 });
			const c = rep.comparisons.find((x) => x.arm === "sawtooth");
			assert.ok(c, "sawtooth vs baseline comparison must exist");
			assert.ok(c!.meanDeltaUsd < 0, "mock sawtooth should be cheaper than mock baseline");
		} finally { rmSync(dir, { recursive: true, force: true }); }
	});
});

describe("A/B randomization", () => {
	it("seeded shuffle is deterministic and permutes arm order", () => {
		const a = shuffled(["baseline-none", "sawtooth", "masking-only"], createRng(99));
		const b = shuffled(["baseline-none", "sawtooth", "masking-only"], createRng(99));
		assert.deepEqual(a, b);
		assert.equal(a.length, 3);
		assert.deepEqual([...a].sort(), ["baseline-none", "masking-only", "sawtooth"]);
	});
});
