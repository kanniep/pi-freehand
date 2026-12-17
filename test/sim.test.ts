import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { scanNativeV2File } from "../scripts/report.ts";
import {
	buildLongHorizonCodingWorkload,
	buildMultiModelChaosWorkload,
	runSimulation,
	type WorkloadStep,
} from "../scripts/sim.ts";

describe("Digital Twin Closed-Loop Simulator & Telemetry Parity (sim.ts)", () => {
	it("activates Tier 0 0-token structural stubs, cuts cost vs baseline, and maintains 100% wire & report.ts parity", async () => {
		const root = mkdtempSync(join(tmpdir(), "sawtooth-sim-test-"));
		try {
			const steps = buildLongHorizonCodingWorkload(115);
			const baseline = await runSimulation({
				scenario: "ci-coding",
				policy: "baseline-none",
				steps,
				initialModel: "qwen4-max",
			});
			const opp = await runSimulation({
				scenario: "ci-coding",
				policy: "opportunistic-v2",
				steps,
				initialModel: "qwen4-max",
				rootDir: root,
				keepFiles: true,
			});

			assert.equal(opp.wireIssues.length, 0, JSON.stringify(opp.wireIssues));
			assert.equal(opp.systemPromptMutations, 0, "systemPromptSection must remain 100% byte-identical across all turns");
			assert.equal(opp.meterParseFailures, 0, "every [m] suggestedCallArg must parse cleanly");
			assert.equal(opp.gateBlocks, 0, "obedient opportunistic-v2 agent must hit 0 CURATE GATE blocks");
			assert.ok(opp.tier0ZeroTokStubs >= 1, `expected >=1 Tier 0 0-token structural stub, got ${opp.tier0ZeroTokStubs}`);
			assert.ok(
				opp.totalCostUsd < baseline.totalCostUsd,
				`expected opportunistic-v2 ($${opp.totalCostUsd}) to beat baseline ($${baseline.totalCostUsd})`,
			);

			// Closed-loop report.ts audit on the real on-disk .jsonl session file!
			const report = scanNativeV2File(opp.sessionFile);
			assert.ok(report !== null, "report.ts scanNativeV2File must parse simulated v2 session");
			assert.equal(report.turns, steps.length, "report.ts turn count must match ground truth");
			assert.equal(report.gateHits, 0, "report.ts must not false-trigger on quoted foreign meters");
			assert.equal(report.edits, opp.compactionsStaged, "report.ts edit count must match staged compactions");
			assert.equal(report.recallCalls, opp.recallCalls, "report.ts recallCalls must match ground truth");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("grants 1-turn grace on model_select window downsize (1.05M -> 200k) and survives 503 + restart/reload with 0 wire errors", async () => {
		const steps = buildMultiModelChaosWorkload(95);
		const reactive = await runSimulation({
			scenario: "ci-chaos",
			policy: "reactive-15pct",
			steps,
			initialModel: "gemini-4-carbon",
		});
		assert.equal(reactive.wireIssues.length, 0, JSON.stringify(reactive.wireIssues));
		assert.equal(reactive.systemPromptMutations, 0);
		assert.equal(reactive.meterParseFailures, 0);
		assert.equal(reactive.gateBlocks, 0, "model_select 1.05M -> 200k must grant 1-turn grace instead of ambush-blocking");
	});

	it("preserves alternating wire roles (0 consecutive assistant messages) during autonomous pure-tool-loop sawtooth folds", async () => {
		// Single initial user prompt followed by 55 pure tool turns (zero intermediate user messages!)
		const steps: WorkloadStep[] = Array.from({ length: 55 }, (_, i) => ({
			userPrompt: i === 0 ? "Autonomous refactor across 55 steps without user interruption" : undefined,
			toolName: "bash",
			toolOutput: `Step ${i} output:\n` + "const data = { ok: true, payload: 'x'.repeat(200) };\n".repeat(75),
		}));

		const res = await runSimulation({
			scenario: "pure-tool-loop",
			policy: "reactive-15pct",
			steps,
			initialModel: "glm-5.3", // 200k window -> forces multiple sawtooth folds across pure [assistant, toolResult] spans!
		});

		assert.ok(res.compactionsStaged >= 2, `expected >=2 sawtooth folds in 200k window, got ${res.compactionsStaged}`);
		assert.equal(res.wireIssues.length, 0, `expected 0 consecutive_assistant / wire issues, got ${JSON.stringify(res.wireIssues)}`);
	});
});
