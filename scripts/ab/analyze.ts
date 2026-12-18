/**
 * A/B analysis: paired (randomized-complete-block) inference on REAL billed cost.
 * Primary = cost-per-solved-task; guardrail = solve-rate non-inferiority (McNemar).
 * Cluster bootstrap over blocks (the randomization unit), seeded + reproducible.
 */
import { readFileSync } from "node:fs";
import { createRng, type ArmName, type RunResult } from "./protocol.ts";

export interface ArmSummary {
	arm: ArmName; n: number; solved: number; solveRatePct: number;
	meanCostUsd: number; costPerSolvedUsd: number; meanTurns: number;
	meanCacheHitPct: number; meanPeakK: number; summarizerCostUsd: number;
	meanMilestonePct: number | null; meanStandingRulePct: number | null;
	meanFolds: number; meanRecalls: number; meanReReads: number;
}
export interface PairedComparison {
	arm: ArmName; baseline: ArmName; blocks: number;
	meanDeltaUsd: number; meanDeltaPct: number; ci95: [number, number]; pOneSided: number;
	solveArmPct: number; solveBasePct: number; solveDeltaPp: number;
	mcnemarB: number; mcnemarC: number; mcnemarP: number; nonInferior: boolean;
}
export interface AnalysisReport {
	blocks: number; arms: ArmSummary[]; comparisons: PairedComparison[];
	byTask: Record<string, ArmSummary[]>; marginPp: number;
}

const mean = (a: number[]): number => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
const r2 = (x: number): number => Math.round(x * 100) / 100;
const r3 = (x: number): number => Math.round(x * 1000) / 1000;
const r4 = (x: number): number => Math.round(x * 10000) / 10000;

/**
 * Exact paired sign-flip permutation p-value for H0: E[delta] >= 0 vs H1: E[delta] < 0.
 * Enumerates all 2^N sign assignments when N <= 16 (avoiding small-N bootstrap p=0 artifacts:
 * at N=5 all-negative blocks, exact p = 1/32 = 0.03125); uses Phipson & Smyth (2010)
 * (count + 1) / (B + 1) Monte Carlo sign flips when N > 16.
 */
export function exactSignFlipPOneSided(deltas: readonly number[], rng?: () => number, B = 10_000): number {
	const n = deltas.length;
	if (n === 0) return 1;
	const obsSum = deltas.reduce((s, x) => s + x, 0);
	const abs = deltas.map((x) => Math.abs(x));
	if (n <= 16) {
		const total = 1 << n;
		let extreme = 0;
		for (let mask = 0; mask < total; mask++) {
			let sum = 0;
			for (let i = 0; i < n; i++) sum += (mask & (1 << i)) !== 0 ? abs[i]! : -abs[i]!;
			if (sum <= obsSum + 1e-12) extreme++;
		}
		return r4(extreme / total);
	}
	const draw = rng ?? createRng(20261218);
	let extreme = 0;
	for (let b = 0; b < B; b++) {
		let sum = 0;
		for (let i = 0; i < n; i++) sum += draw() < 0.5 ? -abs[i]! : abs[i]!;
		if (sum <= obsSum + 1e-12) extreme++;
	}
	return r4((extreme + 1) / (B + 1));
}

function binomCdf(k: number, n: number, p: number): number {
	let sum = 0, logP = Math.log(p), log1p = Math.log(1 - p);
	let logChoose = 0;
	for (let i = 0; i <= k; i++) {
		if (i > 0) logChoose += Math.log(n - i + 1) - Math.log(i);
		sum += Math.exp(logChoose + i * logP + (n - i) * log1p);
	}
	return Math.min(1, sum);
}

function summarize(arm: ArmName, rs: RunResult[]): ArmSummary {
	const solved = rs.filter((r) => r.success).length;
	const cost = rs.reduce((s, r) => s + r.totalCostUsd, 0);
	const withMs = rs.filter((r) => typeof r.milestonesTotal === "number" && r.milestonesTotal > 0);
	const withRules = rs.filter((r) => typeof r.standingRulesTotal === "number" && r.standingRulesTotal > 0);
	return {
		arm, n: rs.length, solved, solveRatePct: r2((solved / Math.max(1, rs.length)) * 100),
		meanCostUsd: r3(mean(rs.map((r) => r.totalCostUsd))),
		costPerSolvedUsd: r3(cost / Math.max(1, solved)),
		meanTurns: r2(mean(rs.map((r) => r.turns))),
		meanCacheHitPct: r2(mean(rs.map((r) => r.cacheHitPct))),
		meanPeakK: r2(mean(rs.map((r) => r.peakCtxTokens / 1000))),
		summarizerCostUsd: r3(rs.reduce((s, r) => s + r.summarizerCostUsd, 0)),
		meanMilestonePct: withMs.length
			? r2(mean(withMs.map((r) => ((r.milestonesPassed ?? 0) / (r.milestonesTotal ?? 1)) * 100)))
			: null,
		meanStandingRulePct: withRules.length
			? r2(mean(withRules.map((r) => ((r.standingRulesPassed ?? 0) / (r.standingRulesTotal ?? 1)) * 100)))
			: null,
		meanFolds: r2(mean(rs.map((r) => (r.compactionCount ?? 0) + (r.compactCalls ?? 0)))),
		meanRecalls: r2(mean(rs.map((r) => r.recallCalls ?? 0))),
		meanReReads: r2(mean(rs.map((r) => r.reReadCalls ?? 0))),
	};
}

export function analyze(
	results: readonly RunResult[],
	opts: { baseline?: ArmName; bootstrap?: number; seed?: number; marginPp?: number; scenarioOf?: (taskId: string) => string } = {},
): AnalysisReport {
	const baseline = opts.baseline ?? "baseline-none";
	const B = opts.bootstrap ?? 2000;
	const marginPp = opts.marginPp ?? 2;
	const rng = createRng(opts.seed ?? 20261217);

	const byBlockArm = new Map<string, RunResult>();
	for (const r of results) byBlockArm.set(r.blockId + "|" + r.arm, r);
	const blocks = [...new Set(results.map((r) => r.blockId))];
	const armsPresent = [...new Set(results.map((r) => r.arm))];

	const arms: ArmSummary[] = armsPresent.map((a) => summarize(a, results.filter((r) => r.arm === a)));

	const comparisons: PairedComparison[] = [];
	for (const arm of armsPresent) {
		if (arm === baseline) continue;
		const paired = blocks
			.map((b) => ({ a: byBlockArm.get(b + "|" + arm), base: byBlockArm.get(b + "|" + baseline) }))
			.filter((x): x is { a: RunResult; base: RunResult } => !!x.a && !!x.base);
		if (paired.length === 0) continue;
		const deltas = paired.map((x) => x.a.totalCostUsd - x.base.totalCostUsd);
		const baseCosts = paired.map((x) => x.base.totalCostUsd);
		const meanDelta = mean(deltas);
		const boot: number[] = [];
		for (let i = 0; i < B; i++) {
			const samp: number[] = [];
			for (let j = 0; j < deltas.length; j++) samp.push(deltas[Math.floor(rng() * deltas.length)]!);
			boot.push(mean(samp));
		}
		boot.sort((x, y) => x - y);
		const lo = boot[Math.floor(0.025 * (B - 1))]!;
		const hi = boot[Math.floor(0.975 * (B - 1))]!;
		const pOneSided = exactSignFlipPOneSided(deltas, rng, Math.max(B, 10_000));
		let b = 0, c = 0;
		for (const x of paired) { if (x.a.success && !x.base.success) b++; else if (!x.a.success && x.base.success) c++; }
		const n = b + c;
		const mcnemarP = n === 0 ? 1 : r3(Math.min(1, 2 * binomCdf(Math.min(b, c), n, 0.5)));
		const solveArm = (paired.filter((x) => x.a.success).length / paired.length) * 100;
		const solveBase = (paired.filter((x) => x.base.success).length / paired.length) * 100;
		const solveDeltaPp = r2(solveArm - solveBase);
		comparisons.push({
			arm, baseline, blocks: paired.length,
			meanDeltaUsd: r3(meanDelta), meanDeltaPct: r2((meanDelta / Math.max(1e-9, mean(baseCosts))) * 100),
			ci95: [r3(lo), r3(hi)], pOneSided,
			solveArmPct: r2(solveArm), solveBasePct: r2(solveBase), solveDeltaPp,
			mcnemarB: b, mcnemarC: c, mcnemarP, nonInferior: solveDeltaPp >= -marginPp,
		});
	}

	const byTask: Record<string, ArmSummary[]> = {};
	const groupKey = opts.scenarioOf ?? ((t: string) => t);
	const groups = [...new Set(results.map((r) => groupKey(r.taskId)))];
	for (const g of groups) {
		const rs = results.filter((r) => groupKey(r.taskId) === g);
		byTask[g] = [...new Set(rs.map((r) => r.arm))].map((a) => summarize(a, rs.filter((r) => r.arm === a)));
	}

	return { blocks: blocks.length, arms, comparisons, byTask, marginPp };
}

export function formatReport(rep: AnalysisReport): string {
	const L: string[] = [];
	L.push("=== A/B RESULTS (real provider billing; block = task x seed) ===");
	L.push("blocks=" + rep.blocks + "  non-inferiority margin=" + rep.marginPp + "pp");
	L.push("\narm            | n | solved | solve% | ms%   | rules% | mean$  | $/solved | turns | hit%  | peakK | folds | recalls | reReads | summ$");
	for (const a of rep.arms) {
		const msStr = a.meanMilestonePct !== null ? a.meanMilestonePct + "%" : "-";
		const rlStr = a.meanStandingRulePct !== null ? a.meanStandingRulePct + "%" : "-";
		L.push([a.arm.padEnd(14), String(a.n).padEnd(2), String(a.solved).padEnd(6), (a.solveRatePct + "%").padEnd(6),
			msStr.padEnd(5), rlStr.padEnd(6),
			("$" + a.meanCostUsd.toFixed(3)).padEnd(6), ("$" + a.costPerSolvedUsd.toFixed(3)).padEnd(8),
			String(a.meanTurns).padEnd(5), (a.meanCacheHitPct + "%").padEnd(5), String(a.meanPeakK).padEnd(5),
			String(a.meanFolds).padEnd(5), String(a.meanRecalls).padEnd(7), String(a.meanReReads).padEnd(7),
			"$" + a.summarizerCostUsd.toFixed(3)].join(" | "));
	}
	L.push("\n--- paired vs baseline (cluster bootstrap over blocks) ---");
	L.push("arm            | blocks | meanD$  | meanD%  | 95% CI            | p(D>=0) | solveDpp | McNemar b/c | p      | nonInf");
	for (const c of rep.comparisons) {
		L.push([c.arm.padEnd(14), String(c.blocks).padEnd(6), (c.meanDeltaUsd >= 0 ? "+" : "") + c.meanDeltaUsd.toFixed(3),
			(c.meanDeltaPct >= 0 ? "+" : "") + c.meanDeltaPct + "%",
			("[" + c.ci95[0].toFixed(3) + "," + c.ci95[1].toFixed(3) + "]").padEnd(19),
			String(c.pOneSided).padEnd(7), (c.solveDeltaPp >= 0 ? "+" : "") + c.solveDeltaPp,
			(c.mcnemarB + "/" + c.mcnemarC).padEnd(11), String(c.mcnemarP).padEnd(6), c.nonInferior ? "OK" : "VIOLATION"].join(" | "));
	}
	L.push("\nReading: meanD%<0 with 95% CI entirely <0 and p(D>=0)<0.05 => real cost savings.");
	L.push("nonInf=OK => solve rate not degraded beyond margin. Cost savings only count if nonInf holds.");
	return L.join("\n");
}

function main(): void {
	const argv = process.argv.slice(2);
	const i = argv.indexOf("--in");
	const file = i >= 0 && argv[i + 1] ? argv[i + 1]! : "scripts/ab/results.jsonl";
	const bi = argv.indexOf("--baseline");
	const baseline = bi >= 0 && argv[bi + 1] ? (argv[bi + 1]! as ArmName) : undefined;
	const results = readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as RunResult);
	console.log(formatReport(analyze(results, { baseline })));
}

if (process.argv[1] && process.argv[1].endsWith("analyze.ts")) main();
