import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { scanNativeV2File } from "../scripts/report.ts";
import {
	buildLongHorizonCodingWorkload,
	buildMultiModelChaosWorkload,
	createRng,
	KvPrefixCacheSimulator,
	RECALL_INLINE_FRACTION,
	runHindcastValidation,
	runSimulation,
	SIM_MODELS,
	type WorkloadStep,
} from "../scripts/sim.ts";

// Predictable wire: cpt=4, zero sys overhead => totalTokens ~ contentChars/4 (128-tok blocks).
const mkMsg = (chars: number) => ({ role: "user", content: "x".repeat(chars) });
const PHYS = { charsPerTokenOverride: 4, staticSysOverheadTokens: 0, stochasticEviction: false } as const;

describe("Digital Twin Closed-Loop Simulator & Telemetry Parity (sim.ts)", () => {
	it("activates Tier 0 0-token structural stubs, cuts cost vs baseline, and maintains 100% wire & report.ts parity", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-sim-test-"));
		try {
			const steps = buildLongHorizonCodingWorkload(115);
			const baseline = await runSimulation({ scenario: "ci-coding", policy: "baseline-none", steps, initialModel: "qwen4-max" });
			const opp = await runSimulation({ scenario: "ci-coding", policy: "opportunistic-v2", steps, initialModel: "qwen4-max", rootDir: root, keepFiles: true });

			assert.equal(opp.wireIssues.length, 0, JSON.stringify(opp.wireIssues));
			assert.equal(opp.systemPromptMutations, 0, "systemPromptSection must remain 100% byte-identical across all turns");
			assert.equal(opp.meterParseFailures, 0, "every [m] suggestedCallArg must parse cleanly");
			assert.equal(opp.gateBlocks, 0, "obedient opportunistic-v2 agent must hit 0 CURATE GATE blocks");
			assert.ok(opp.tier0ZeroTokStubs >= 1, `expected >=1 Tier 0 0-token structural stub, got ${opp.tier0ZeroTokStubs}`);
			assert.ok(opp.totalCostUsd < baseline.totalCostUsd, `expected opportunistic-v2 ($${opp.totalCostUsd}) to beat baseline ($${baseline.totalCostUsd})`);

			// Closed-loop report.ts audit on the real on-disk .jsonl session file.
			const report = scanNativeV2File(opp.sessionFile);
			assert.ok(report !== null, "report.ts scanNativeV2File must parse simulated v2 session");
			// executedTurns includes elongated recovery turns; report.ts counts on-disk assistant turns.
			assert.equal(report.turns, opp.executedTurns, "report.ts turn count must match executed ground truth");
			assert.equal(report.gateHits, 0, "report.ts must not false-trigger on quoted foreign meters");
			assert.equal(report.edits, opp.compactionsStaged, "report.ts edit count must match staged compactions");
			assert.equal(report.recallCalls, opp.recallCalls, "report.ts recallCalls must match ground truth");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("grants 1-turn grace on model_select window downsize (1.05M -> 200k) and survives 503 + restart/reload with 0 wire errors", async () => {
		const steps = buildMultiModelChaosWorkload(95);
		const reactive = await runSimulation({ scenario: "ci-chaos", policy: "reactive-15pct", steps, initialModel: "gemini-4-carbon" });
		assert.equal(reactive.wireIssues.length, 0, JSON.stringify(reactive.wireIssues));
		assert.equal(reactive.systemPromptMutations, 0);
		assert.equal(reactive.meterParseFailures, 0);
		assert.equal(reactive.gateBlocks, 0, "model_select 1.05M -> 200k must grant 1-turn grace instead of ambush-blocking");
	});

	it("preserves alternating wire roles (0 consecutive assistant messages) during autonomous pure-tool-loop sawtooth folds", async () => {
		const steps: WorkloadStep[] = Array.from({ length: 55 }, (_, i) => ({
			userPrompt: i === 0 ? "Autonomous refactor across 55 steps without user interruption" : undefined,
			toolName: "bash",
			toolOutput: `Step ${i} output:\n` + "const data = { ok: true, payload: 'x'.repeat(200) };\n".repeat(75),
		}));
		const res = await runSimulation({
			scenario: "pure-tool-loop",
			policy: "reactive-15pct",
			steps,
			initialModel: "claude-sonnet-4-5", // 200k window -> forces multiple sawtooth folds across pure [assistant, toolResult] spans
		});
		assert.ok(res.compactionsStaged >= 2, `expected >=2 sawtooth folds in 200k window, got ${res.compactionsStaged}`);
		assert.equal(res.wireIssues.length, 0, `expected 0 consecutive_assistant / wire issues, got ${JSON.stringify(res.wireIssues)}`);
	});
});

describe("KV-prefix cache physics (calibrated provider billing)", () => {
	it("gates BOTH reads and writes behind minPrefixTokens (1024)", () => {
		const kv = new KvPrefixCacheSimulator();
		const m = SIM_MODELS["qwen4-max"]!;
		const small = [mkMsg(2000)]; // ~500 tok < 1024
		kv.evaluateCall(m, "", small, PHYS);
		const s2 = kv.evaluateCall(m, "", small, PHYS);
		assert.equal(s2.usage.cacheRead, 0, "sub-minPrefix prompt must never cache-read");

		const large = [mkMsg(20000)]; // ~5000 tok
		const l1 = kv.evaluateCall(m, "", large, PHYS);
		assert.equal(l1.usage.cacheRead, 0, "first call is cold");
		const l2 = kv.evaluateCall(m, "", large, PHYS);
		assert.ok(l2.usage.cacheRead > 0, "warm identical large prompt must cache-read");
	});

	it("bills implicit 1.0x input bust (Qwen/Gemini) vs explicit 1.25x cacheWrite (Bedrock)", () => {
		const large = [mkMsg(40000)];
		const q = new KvPrefixCacheSimulator().evaluateCall(SIM_MODELS["qwen4-max"]!, "", large, PHYS);
		assert.equal(q.usage.cacheWrite, 0, "Qwen observes cacheWrite=0 (implicit bust billed as input)");
		assert.equal(q.usage.input, q.uncachedTokens);

		const c = new KvPrefixCacheSimulator().evaluateCall(SIM_MODELS["claude-sonnet-4-5"]!, "", large, PHYS);
		assert.equal(c.usage.input, 0, "Bedrock routes uncached tokens through explicit cacheWrite");
		assert.equal(c.usage.cacheWrite, c.uncachedTokens);
		assert.ok(c.usage.cost.cacheWrite > 0);
	});

	it("applies >200k tiered pricing cliff to the WHOLE call (gemini-3.1-pro)", () => {
		const pro = SIM_MODELS["gemini-3.1-pro-preview"]!;
		const below = new KvPrefixCacheSimulator().evaluateCall(pro, "", [mkMsg(400000)], PHYS); // ~100k tok, cold
		assert.equal(below.crossedTierCliff, false);
		const above = new KvPrefixCacheSimulator().evaluateCall(pro, "", [mkMsg(900000)], PHYS); // ~225k tok, cold
		assert.equal(above.crossedTierCliff, true);
		// cliff doubles input rate 2.0 -> 4.0
		assert.ok(above.usage.cost.input > (above.totalInputTokens / 1e6) * 3.0, "cliff rate must exceed base 2.0/M");
	});

	it("expires warm prefix on TTL breach and keeps chained prefix on append-only growth", () => {
		const kv = new KvPrefixCacheSimulator();
		const m = SIM_MODELS["qwen4-max"]!;
		const a = [mkMsg(30000)];
		kv.evaluateCall(m, "", a, { ...PHYS, nowMs: 1000 });
		const warm = kv.evaluateCall(m, "", a, { ...PHYS, nowMs: 2000 });
		assert.ok(warm.usage.cacheRead > 0);
		const expired = kv.evaluateCall(m, "", a, { ...PHYS, nowMs: 3000, ttlExpired: true });
		assert.equal(expired.usage.cacheRead, 0, "ttlExpired forces cold re-write");

		const kv2 = new KvPrefixCacheSimulator();
		const first = kv2.evaluateCall(m, "", a, { ...PHYS, nowMs: 1000 });
		const grown = kv2.evaluateCall(m, "", [...a, mkMsg(4000)], { ...PHYS, nowMs: 2000 });
		assert.ok(grown.usage.cacheRead >= first.totalInputTokens * 0.9, "append-only growth must preserve the chained prefix blocks");
	});

	it("honors wall-clock TTL for explicit cache_control but not best-effort implicit caching", () => {
		const msgs = [mkMsg(30000)];
		const gap = 400_000; // > 300s ttlMs
		const q = new KvPrefixCacheSimulator();
		q.evaluateCall(SIM_MODELS["qwen4-max"]!, "", msgs, { ...PHYS, nowMs: 1000 });
		const qWarm = q.evaluateCall(SIM_MODELS["qwen4-max"]!, "", msgs, { ...PHYS, nowMs: 1000 + gap });
		assert.ok(qWarm.usage.cacheRead > 0, "implicit KV cache persists opportunistically across long gaps (fleet median hit ~98%)");

		const c = new KvPrefixCacheSimulator();
		c.evaluateCall(SIM_MODELS["claude-sonnet-4-5"]!, "", msgs, { ...PHYS, nowMs: 1000 });
		const cCold = c.evaluateCall(SIM_MODELS["claude-sonnet-4-5"]!, "", msgs, { ...PHYS, nowMs: 1000 + gap });
		assert.equal(cCold.usage.cacheRead, 0, "explicit cache_control busts at its wall-clock TTL");
	});

	it("produces deterministic seeded spontaneous misses at empirical per-model rates", () => {
		const run = (seed: number) => {
			const kv = new KvPrefixCacheSimulator();
			const rng = createRng(seed);
			const m = SIM_MODELS["glm-5.3"]!; // 8.85% warm-eligible miss
			const msgs = [mkMsg(30000)];
			const misses: boolean[] = [];
			for (let i = 0; i < 300; i++) {
				const r = kv.evaluateCall(m, "", msgs, { charsPerTokenOverride: 4, staticSysOverheadTokens: 0, nowMs: 1000 + i, rng, stochasticEviction: true });
				misses.push(r.spontaneousMiss);
			}
			return misses;
		};
		const a = run(7), b = run(7);
		assert.deepEqual(a, b, "seeded RNG must reproduce identical miss sequence");
		assert.ok(a.filter(Boolean).length >= 5, "glm 8.85% over ~299 warm calls must yield several misses");
	});

	it("models head-snapshot cache invalidation on Gemini (append hits full prefix; mid-prefix edit resets to static sysBlocks)", () => {
		const sysPhys = { charsPerTokenOverride: 4, staticSysOverheadTokens: 2048, stochasticEviction: false } as const;
		const m1 = mkMsg(24000); // ~6k tok
		const m2 = mkMsg(24000); // ~6k tok
		const m3 = mkMsg(12000); // ~3k tok

		const kvGem = new KvPrefixCacheSimulator();
		const gem = SIM_MODELS["gemini-4-neon"]!;
		kvGem.evaluateCall(gem, "SYS", [m1, m2], sysPhys);
		const gemAppend = kvGem.evaluateCall(gem, "SYS", [m1, m2, m3], sysPhys);
		assert.ok(gemAppend.usage.cacheRead >= 13_000, `pure append on Gemini must hit full prefix, got ${gemAppend.usage.cacheRead}`);

		// Mutate m2 in-place (simulating [id,id] observation mask behind head): Gemini collapses to static ~2048 sys head
		const gemEdit = kvGem.evaluateCall(gem, "SYS", [m1, mkMsg(1000), m3], sysPhys);
		assert.equal(gemEdit.usage.cacheRead, 2048, `mid-prefix edit on Gemini head-snapshot must collapse to static sys head, got ${gemEdit.usage.cacheRead}`);

		// Contrast with LCP model (qwen4-max): keeps m1 (~6k + 2k sys = ~8k) cached!
		const kvLcp = new KvPrefixCacheSimulator();
		const lcp = SIM_MODELS["qwen4-max"]!;
		kvLcp.evaluateCall(lcp, "SYS", [m1, m2], sysPhys);
		kvLcp.evaluateCall(lcp, "SYS", [m1, m2, m3], sysPhys);
		const lcpEdit = kvLcp.evaluateCall(lcp, "SYS", [m1, mkMsg(1000), m3], sysPhys);
		assert.ok(lcpEdit.usage.cacheRead >= 7_500, `LCP cache must retain m1 prefix before edit point, got ${lcpEdit.usage.cacheRead}`);
	});
});

describe("Phase 0 hindcast validation against REAL provider invoices", () => {
	it("reproduces billed context within tolerance on reconstructible native-v2 segments", () => {
		const hs = runHindcastValidation(["01a27b13", "01a27c6b"]);
		if (hs.length === 0) return; // session traces absent (fresh CI checkout) -> nothing to validate
		for (const h of hs) {
			assert.ok(h.calls > 0, `${h.sessionId}: expected scored calls`);
			assert.ok(h.ctxMapePct < 15, `${h.sessionId}: ctx MAPE ${h.ctxMapePct}% must be < 15%`);
			assert.ok(Math.abs(h.costErrorPct) < 15, `${h.sessionId}: cost error ${h.costErrorPct}% must be < 15%`);
			assert.ok(Math.abs(h.simHitPct - h.actualHitPct) < 5, `${h.sessionId}: sim hit ${h.simHitPct}% must track actual ${h.actualHitPct}% within 5pp`);
			assert.ok(h.simHitPct > 80, `${h.sessionId}: sim cache hit ${h.simHitPct}% should track high actual hit`);
		}
	});
});

describe("Info-loss model calibration + parameter overrides", () => {
	it("anchors inline recall fraction to the empirical 97.2% standalone rate", () => {
		assert.equal(RECALL_INLINE_FRACTION, 0.05);
	});
	it("honors stubRecallNeedProb override deterministically (higher need >= recalls)", async () => {
		const steps = buildLongHorizonCodingWorkload(120);
		const base = { scenario: "infoloss-test", policy: "opportunistic-v2" as const, steps, initialModel: "qwen4-max", seed: 4242, informationLoss: true };
		const lo = await runSimulation({ ...base, stubRecallNeedProb: 0 });
		const hi = await runSimulation({ ...base, stubRecallNeedProb: 0.9 });
		const hi2 = await runSimulation({ ...base, stubRecallNeedProb: 0.9 });
		assert.ok(hi.recallCalls >= lo.recallCalls, "higher recall-need prob must not reduce recalls");
		assert.equal(hi.recallCalls, hi2.recallCalls, "same seed+params must give deterministic recall count");
		assert.equal(hi.totalCostUsd, hi2.totalCostUsd, "same seed+params must give deterministic cost");
	});
});
