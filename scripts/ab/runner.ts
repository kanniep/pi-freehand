/**
 * A/B headless runner. Drives pi --mode json per (block x arm), captures REAL provider
 * billing from the JSONL event stream, grades with the hidden task checker, and appends
 * one RunResult per run to a results JSONL.
 *
 * Arm isolation: -ne disables discovered/configured/built-in extensions (so the installed
 * pi-sawtooth package does NOT leak into baseline); explicit -e loads exactly the arm.
 * -nc/-ns/-np/--no-themes/--no-mcp strip context files, skills, templates, themes, MCP.
 * Built-in read/bash/edit/write tools remain. --session-dir isolates session storage.
 *
 *   bun scripts/ab/runner.ts --dry-run                 # offline pipeline check (no API spend)
 *   bun scripts/ab/runner.ts --arms baseline-none,sawtooth --seeds 3
 *   bun scripts/ab/runner.ts --fork <sid8> --seeds 2   # real-prefix matched blocks
 */
import { spawn } from "node:child_process";
import { appendFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
	aggregateEvents, ARMS, ARM_ORDER, type ArmName, createJsonlSplitter, createRng,
	type RunResult, shuffled, type Usage,
} from "./protocol.ts";
import { TASKS, type TaskDef, taskById } from "./tasks.ts";
import { analyze, formatReport } from "./analyze.ts";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..", "..");

export interface RunnerOpts {
	arms: ArmName[]; seeds: number; seedOffset: number; taskIds: string[]; model: string; thinking: string;
	shuffleSeed: number; dryRun: boolean; fork?: string; piBin: string; timeoutSec: number;
	keep: boolean; out: string; runsDir: string; rootDir: string; summaryRatio?: number; softBudget?: number;
	milestoneGapSec?: number; gapEvery?: number; concurrency?: number;
}

interface Block { blockId: string; task: TaskDef; seed: number; order: ArmName[] }

function buildBlocks(opts: RunnerOpts): Block[] {
	let tasks: TaskDef[];
	if (opts.taskIds.includes("all")) tasks = TASKS;
	else if (opts.taskIds.includes("long")) tasks = TASKS.filter((t) => t.long);
	else if (opts.taskIds.includes("smoke")) tasks = TASKS.filter((t) => !t.long);
	else tasks = opts.taskIds.map((id) => taskById(id)).filter((t): t is TaskDef => !!t);
	const blocks: Block[] = [];
	let bi = 0;
	for (const task of tasks) {
		for (let s = opts.seedOffset; s < opts.seedOffset + opts.seeds; s++) {
			const rng = createRng(opts.shuffleSeed + bi * 7919);
			blocks.push({ blockId: task.id + "#" + s, task, seed: s, order: shuffled(opts.arms, rng) });
			bi++;
		}
	}
	return blocks;
}

function mkUsage(input: number, output: number, cacheRead: number, cacheWrite: number): Usage {
	const cost = {
		input: (input / 1e6) * 3, output: (output / 1e6) * 15,
		cacheRead: (cacheRead / 1e6) * 0.3, cacheWrite: (cacheWrite / 1e6) * 3.75,
	};
	return { input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite,
		cost: { ...cost, total: cost.input + cost.output + cost.cacheRead + cost.cacheWrite } };
}

/** Deterministic synthetic event stream for --dry-run (exercises parser/aggregator/analyzer). */
export function mockEvents(arm: ArmName, seed: number, taskIdx: number): any[] {
	const rng = createRng((arm.length * 131 + seed * 7919 + taskIdx * 104729) >>> 0);
	const turns = 12 + Math.floor(rng() * 6);
	const ev: any[] = [{ type: "session", version: 3, id: "mock-" + arm + "-" + seed, timestamp: 1_700_000_000_000, cwd: "/tmp/mock" }, { type: "agent_start" }];
	let ctx = 4000;
	const compactAt = arm === "sawtooth" ? 5 : arm === "summary-only" ? 7 : -1;
	for (let t = 0; t < turns; t++) {
		ev.push({ type: "turn_start" });
		const grow = 1200 + Math.floor(rng() * 900);
		ctx += grow;
		let input: number, cacheRead: number, cacheWrite: number;
		if (arm === "baseline-none") { input = ctx; cacheRead = Math.floor(ctx * 0.05); cacheWrite = 0; }
		else if (arm === "masking-only") { input = Math.floor(ctx * 0.45); cacheRead = Math.floor(ctx * 0.5); cacheWrite = 0; }
		else { input = Math.floor(ctx * 0.12); cacheRead = Math.floor(ctx * 0.85); cacheWrite = Math.floor(ctx * 0.03); }
		const output = 200 + Math.floor(rng() * 250);
		const usage = mkUsage(input, output, cacheRead, cacheWrite);
		ev.push({ type: "message_start", message: { role: "assistant", content: [], stopReason: "pending" } });
		ev.push({ type: "message_end", message: { role: "assistant", content: [{ type: "text", text: "step " + t }], stopReason: "toolUse", usage, timestamp: 1_700_000_000_000 + t * 1000 } });
		ev.push({ type: "tool_execution_end", toolCallId: "c" + t, toolName: "bash", isError: false, durationMs: 50 });
		ev.push({ type: "turn_end", message: { role: "assistant" }, toolResults: [] });
		if (t === compactAt) {
			ev.push({ type: "compaction_start", reason: "threshold" });
			const before = ctx; ctx = 5000;
			ev.push({ type: "compaction_end", reason: "threshold", aborted: false, willRetry: false,
				result: { summary: "fold", firstKeptEntryId: "e" + t, tokensBefore: before, estimatedTokensAfter: ctx, usage: mkUsage(before, 600, 0, 0) } });
		}
	}
	ev.push({ type: "agent_end", messages: [], willRetry: false }, { type: "agent_settled", aborted: false });
	return ev;
}

function mockSuccess(arm: ArmName, seed: number): boolean {
	const rng = createRng((seed * 31 + arm.length * 17) >>> 0);
	const p = arm === "baseline-none" ? 0.8 : arm === "summary-only" ? 0.78 : 0.85;
	return rng() < p;
}

async function runLiveBlockArm(block: Block, arm: ArmName, orderIdx: number, opts: RunnerOpts): Promise<RunResult> {
	const def = ARMS[arm];
	const taskDir = mkdtempSync(join(tmpdir(), "ab-"));
	block.task.setup(taskDir);
	const blockDir = join(opts.runsDir, block.blockId.replace(/[^A-Za-z0-9._-]/g, "-"));
	mkdirSync(blockDir, { recursive: true });
	const rawFile = join(blockDir, arm + ".jsonl");
	writeFileSync(rawFile, "");
	const sessionStore = join(opts.runsDir, "sessions");
	mkdirSync(sessionStore, { recursive: true });
	const armExt = def.extensionRelPath ? join(opts.rootDir, def.extensionRelPath) : null;
	const sid = (block.blockId + "-" + arm).replace(/[^A-Za-z0-9._-]/g, "-");
	const args = ["-ne", "-nc", "-ns", "-np", "-p", "--no-themes", "--no-mcp", "-a",
		"-e", "builtin:codemode",
		"--mode", "json", "--model", opts.model, "--thinking", opts.thinking, "--session-dir", sessionStore];
	if (armExt) args.push("-e", armExt);
	if (opts.fork) args.push("--fork", opts.fork, "--session-id", sid);
	args.push("--", block.task.prompt);

	const startedAt = Date.now();
	const events: any[] = [];
	const splitter = createJsonlSplitter();
	let stderr = "";
	const child = spawn(opts.piBin, args, { cwd: taskDir, env: { ...process.env, ...(opts.summaryRatio != null ? { PI_AB_SUMMARY_RATIO: String(opts.summaryRatio) } : {}), ...(opts.softBudget != null ? { PI_AB_SOFT_BUDGET: String(opts.softBudget) } : {}) } });
	child.stdin?.end();
	const timer = setTimeout(() => { try { child.kill("SIGKILL"); } catch { /* noop */ } }, opts.timeoutSec * 1000);
	child.stdout.on("data", (chunk: Buffer) => {
		for (const line of splitter.push(chunk)) {
			appendFileSync(rawFile, line + "\n");
			try { events.push(JSON.parse(line)); } catch { /* ignore non-JSON */ }
		}
	});
	child.stderr.on("data", (c: Buffer) => { stderr += c.toString("utf8"); });
	const code: number = await new Promise((resolve) => { child.on("close", (c) => resolve(c ?? -1)); child.on("error", () => resolve(-1)); });
	clearTimeout(timer);
	for (const line of splitter.flush()) { try { events.push(JSON.parse(line)); } catch { /* ignore */ } }

	const timedOut = code === -1 || code === 137;
	const chk = timedOut ? { success: false, detail: "timeout/kill (code " + code + ")" } : block.task.check(taskDir);
	const result = aggregateEvents(events, {
		taskId: block.task.id, seed: block.seed, arm, blockId: block.blockId, orderIdx,
		model: opts.model, thinking: opts.thinking, startedAt, rawEventsFile: rawFile,
		success: chk.success, successDetail: chk.detail + (stderr ? " | stderr:" + stderr.slice(-200) : ""),
	});
	if (!opts.keep) rmSync(taskDir, { recursive: true, force: true });
	return result;
}

async function runLiveRpcBlockArm(block: Block, arm: ArmName, orderIdx: number, opts: RunnerOpts): Promise<RunResult> {
	const milestones = block.task.milestones ?? [];
	const def = ARMS[arm];
	const taskDir = mkdtempSync(join(tmpdir(), "ab-rpc-"));
	block.task.setup(taskDir);
	const blockDir = join(opts.runsDir, block.blockId.replace(/[^A-Za-z0-9._-]/g, "-"));
	mkdirSync(blockDir, { recursive: true });
	const rawFile = join(blockDir, arm + ".jsonl");
	writeFileSync(rawFile, "");
	const sessionStore = join(opts.runsDir, "sessions");
	mkdirSync(sessionStore, { recursive: true });
	const armExt = def.extensionRelPath ? join(opts.rootDir, def.extensionRelPath) : null;

	const args = [
		"-ne", "-nc", "-ns", "-np", "--no-themes", "--no-mcp",
		"-e", "builtin:codemode",
		"--mode", "rpc",
		"--model", opts.model,
		"--thinking", opts.thinking,
		"--session-dir", sessionStore,
	];
	if (armExt) args.push("-e", armExt);

	const startedAt = Date.now();
	const events: any[] = [];
	const splitter = createJsonlSplitter();
	let stderr = "";
	let childClosed = false;
	let exitCode = -1;
	let compactingDepth = 0;
	const listeners = new Set<(rec: any) => void>();

	const child = spawn(opts.piBin, args, {
		cwd: taskDir,
		env: {
			...process.env,
			PI_AB_RPC: "1",
			...(opts.summaryRatio != null ? { PI_AB_SUMMARY_RATIO: String(opts.summaryRatio) } : {}),
			...(opts.softBudget != null ? { PI_AB_SOFT_BUDGET: String(opts.softBudget) } : {}),
		},
	});

	let timedOut = false;
	const timer = setTimeout(() => {
		timedOut = true;
		try { child.kill("SIGKILL"); } catch { /* noop */ }
	}, opts.timeoutSec * 1000);

	const closePromise = new Promise<number>((resolve) => {
		child.on("close", (c) => {
			childClosed = true;
			exitCode = c ?? -1;
			for (const fn of [...listeners]) fn({ type: "__child_closed__", code: exitCode });
			resolve(exitCode);
		});
		child.on("error", () => {
			childClosed = true;
			exitCode = -1;
			for (const fn of [...listeners]) fn({ type: "__child_closed__", code: -1 });
			resolve(-1);
		});
	});

	child.stdout.on("data", (chunk: Buffer) => {
		for (const line of splitter.push(chunk)) {
			appendFileSync(rawFile, line + "\n");
			try {
				const rec = JSON.parse(line);
				if (rec.type === "compaction_start") compactingDepth++;
				else if (rec.type === "compaction_end") compactingDepth = Math.max(0, compactingDepth - 1);
				if (rec.type !== "response") events.push(rec);
				for (const fn of [...listeners]) fn(rec);
			} catch { /* ignore non-JSON */ }
		}
	});
	child.stderr.on("data", (c: Buffer) => { stderr += c.toString("utf8"); });

	const sendRpc = (cmd: Record<string, unknown>): void => {
		if (!childClosed && child.stdin && !child.stdin.destroyed) {
			child.stdin.write(JSON.stringify(cmd) + "\n");
		}
	};

	const waitResponse = (id: string, ms = 15_000): Promise<any> =>
		new Promise((resolve) => {
			if (childClosed) { resolve(null); return; }
			const t = setTimeout(() => { listeners.delete(onRec); resolve(null); }, ms);
			const onRec = (rec: any): void => {
				if (rec.type === "__child_closed__" || (rec.type === "response" && rec.id === id)) {
					clearTimeout(t);
					listeners.delete(onRec);
					resolve(rec);
				}
			};
			listeners.add(onRec);
		});

	// Disable native ceiling auto-compaction on non-sawtooth arms so arm mechanisms stay strictly isolated
	if (arm !== "sawtooth") {
		const p = waitResponse("init-ac");
		sendRpc({ id: "init-ac", type: "set_auto_compaction", enabled: false });
		await p;
	}
	// Capture initial session metadata + exact contextWindow via get_state
	const stP = waitResponse("init-state");
	sendRpc({ id: "init-state", type: "get_state" });
	const stRec = await stP;
	const modelContextWindow: number = stRec?.data?.model?.contextWindow ?? 1_048_576;
	const summaryRatio = opts.summaryRatio ?? opts.softBudget ?? Number(process.env.PI_AB_SUMMARY_RATIO ?? 0.15);
	let lastCompactedAtCallIdx = -1;
	if (stRec?.data?.sessionId) {
		events.push({ type: "session", id: stRec.data.sessionId, file: stRec.data.sessionFile ?? null, timestamp: Date.now() });
	}

	const gapSec = opts.milestoneGapSec ?? 0;
	const gapEvery = Math.max(1, opts.gapEvery ?? 4);

	for (let m = 0; m < milestones.length; m++) {
		if (childClosed || timedOut) break;
		if (gapSec > 0 && m > 0 && m % gapEvery === 0) {
			console.error("  [" + block.blockId + " " + arm + "] sleeping " + gapSec + "s (TTL cliff simulation)...");
			await new Promise((r) => setTimeout(r, gapSec * 1000));
		}
		const ms = milestones[m]!;
		ms.beforePrompt?.(taskDir);
		const reqId = "ms-" + (m + 1);

		await new Promise<void>((resolve) => {
			if (childClosed || timedOut) { resolve(); return; }
			let settled = false;
			let finishTimer: ReturnType<typeof setTimeout> | null = null;
			const tryFinish = (): void => {
				if (!settled || compactingDepth > 0) return;
				if (finishTimer) clearTimeout(finishTimer);
				finishTimer = setTimeout(() => {
					if (compactingDepth === 0) {
						listeners.delete(onRec);
						resolve();
					}
				}, 60);
			};
			const onRec = (rec: any): void => {
				if (rec.type === "__child_closed__") {
					if (finishTimer) clearTimeout(finishTimer);
					listeners.delete(onRec);
					resolve();
					return;
				}
				if (rec.type === "response" && rec.id === reqId) {
					if (rec.success === false || rec.data?.disposition === "handled") {
						listeners.delete(onRec);
						resolve();
						return;
					}
				}
				if (rec.type === "agent_settled") {
					settled = true;
					tryFinish();
				} else if (rec.type === "compaction_end" && settled) {
					tryFinish();
				}
			};
			listeners.add(onRec);
			sendRpc({ id: reqId, type: "prompt", message: ms.prompt });
		});

		const msChk = ms.check(taskDir);
		const snap = aggregateEvents(events, {
			taskId: block.task.id, seed: block.seed, arm, blockId: block.blockId, orderIdx,
			model: opts.model, thinking: opts.thinking, startedAt, rawEventsFile: rawFile,
			success: msChk.success, successDetail: msChk.detail,
		});
		const lastCall = snap.calls[snap.calls.length - 1];
		const curCtxTokens = lastCall ? (lastCall.usage.input + lastCall.usage.cacheRead + lastCall.usage.cacheWrite) : 0;
		const curCtxK = (curCtxTokens / 1000).toFixed(1);
		console.error(
			"  -> [" + block.blockId + " " + arm + " " + (m + 1) + "/" + milestones.length + " " + ms.id + "] " +
			"ok=" + msChk.success + " ctx=" + curCtxK + "k peak=" + (snap.peakCtxTokens / 1000).toFixed(1) + "k " +
			"$" + snap.totalCostUsd.toFixed(3) + " hit=" + snap.cacheHitPct + "% " +
			"turns=" + snap.turns + " folds=" + ((snap.compactionCount ?? 0) + (snap.compactCalls ?? 0)) +
			" recalls=" + (snap.recallCalls ?? 0) + " reReads=" + (snap.reReadCalls ?? 0) +
			(msChk.success ? "" : " err=" + msChk.detail.slice(0, 100))
		);
		if (
			!childClosed && !timedOut &&
			arm === "summary-only" &&
			m < milestones.length - 1 &&
			snap.calls.length > lastCompactedAtCallIdx &&
			curCtxTokens >= Math.round(modelContextWindow * summaryRatio)
		) {
			const cmpId = "cmp-" + (m + 1);
			const cmpP = waitResponse(cmpId, 120_000);
			sendRpc({
				id: cmpId,
				type: "compact",
				customInstructions: "Preserve modified file paths, exported public API signatures, and standing system rules.",
			});
			const cmpResp = await cmpP;
			lastCompactedAtCallIdx = snap.calls.length;
			console.error("  -> [" + block.blockId + " summary-only] threshold compact @" + curCtxK + "k ok=" + Boolean(cmpResp?.success));
		}
	}

	try { child.stdin?.end(); } catch { /* noop */ }
	const killGrace = setTimeout(() => { try { child.kill("SIGTERM"); } catch { /* noop */ } }, 8_000);
	const killHard = setTimeout(() => { try { child.kill("SIGKILL"); } catch { /* noop */ } }, 12_000);
	await closePromise;
	clearTimeout(timer);
	clearTimeout(killGrace);
	clearTimeout(killHard);
	for (const line of splitter.flush()) {
		try {
			const rec = JSON.parse(line);
			if (rec.type !== "response") events.push(rec);
		} catch { /* ignore */ }
	}

	let success = false;
	let detail = "";
	let milestonesPassed: number | undefined;
	let milestonesTotal: number | undefined;
	let standingRulesPassed: number | undefined;
	let standingRulesTotal: number | undefined;

	if (timedOut) {
		success = false;
		detail = "timeout/kill (code " + exitCode + ")";
		if (block.task.audit) {
			const aud = block.task.audit(taskDir);
			milestonesPassed = aud.milestonesPassed;
			milestonesTotal = aud.milestonesTotal;
			standingRulesPassed = aud.standingRulesPassed;
			standingRulesTotal = aud.standingRulesTotal;
			detail += " | " + aud.detail;
		}
	} else if (block.task.audit) {
		const aud = block.task.audit(taskDir);
		success = aud.success;
		detail = aud.detail;
		milestonesPassed = aud.milestonesPassed;
		milestonesTotal = aud.milestonesTotal;
		standingRulesPassed = aud.standingRulesPassed;
		standingRulesTotal = aud.standingRulesTotal;
	} else {
		const chk = block.task.check(taskDir);
		success = chk.success;
		detail = chk.detail;
	}

	const result = aggregateEvents(events, {
		taskId: block.task.id, seed: block.seed, arm, blockId: block.blockId, orderIdx,
		model: opts.model, thinking: opts.thinking, startedAt, rawEventsFile: rawFile,
		success, successDetail: detail + (stderr ? " | stderr:" + stderr.slice(-200) : ""),
		milestonesPassed, milestonesTotal, standingRulesPassed, standingRulesTotal,
	});
	if (!opts.keep) rmSync(taskDir, { recursive: true, force: true });
	return result;
}

function runDryBlockArm(block: Block, arm: ArmName, orderIdx: number, opts: RunnerOpts, taskIdx: number): RunResult {
	const events = mockEvents(arm, block.seed, taskIdx);
	const startedAt = 1_700_000_000_000;
	const ok = mockSuccess(arm, block.seed);
	const msTotal = block.task.milestones?.length;
	return aggregateEvents(events, {
		taskId: block.task.id, seed: block.seed, arm, blockId: block.blockId, orderIdx,
		model: opts.model, thinking: opts.thinking, startedAt, rawEventsFile: null,
		success: ok, successDetail: ok ? "mock-pass" : "mock-fail",
		...(msTotal ? {
			milestonesPassed: ok ? msTotal : msTotal - 2,
			milestonesTotal: msTotal,
			standingRulesPassed: arm === "summary-only" && !ok ? 1 : 3,
			standingRulesTotal: 3,
		} : {}),
	});
}

export async function runExperiment(opts: RunnerOpts): Promise<RunResult[]> {
	const blocks = buildBlocks(opts);
	const taskIdxOf = new Map(TASKS.map((t, i) => [t.id, i]));
	mkdirSync(opts.runsDir, { recursive: true });
	const runOneBlock = async (block: Block): Promise<RunResult[]> => {
		const blockOut: RunResult[] = [];
		for (let oi = 0; oi < block.order.length; oi++) {
			const arm = block.order[oi]!;
			const r = opts.dryRun
				? runDryBlockArm(block, arm, oi, opts, taskIdxOf.get(block.task.id) ?? 0)
				: (block.task.milestones && block.task.milestones.length > 0
					? await runLiveRpcBlockArm(block, arm, oi, opts)
					: await runLiveBlockArm(block, arm, oi, opts));
			blockOut.push(r);
			appendFileSync(opts.out, JSON.stringify(r) + "\n");
			if (!opts.dryRun) console.error("[" + block.blockId + " " + arm + "] $" + r.totalCostUsd.toFixed(3) + " turns=" + r.turns + " hit=" + r.cacheHitPct + "% solved=" + r.success);
		}
		return blockOut;
	};
	const conc = opts.dryRun ? 1 : Math.max(1, opts.concurrency ?? 1);
	if (conc <= 1 || blocks.length <= 1) {
		const results: RunResult[] = [];
		for (const block of blocks) results.push(...(await runOneBlock(block)));
		return results;
	}
	const perBlock: RunResult[][] = new Array(blocks.length);
	let nextIdx = 0;
	const workers = Array.from({ length: Math.min(conc, blocks.length) }, async () => {
		while (nextIdx < blocks.length) {
			const idx = nextIdx++;
			perBlock[idx] = await runOneBlock(blocks[idx]!);
		}
	});
	await Promise.all(workers);
	return perBlock.flat();
}

function parseArgs(argv: string[]): RunnerOpts {
	const get = (flag: string, def: string): string => { const i = argv.indexOf(flag); return i >= 0 && argv[i + 1] ? argv[i + 1]! : def; };
	const has = (flag: string): boolean => argv.includes(flag);
	const armsRaw = get("--arms", "baseline-none,sawtooth").split(",").map((s) => s.trim()).filter(Boolean);
	const arms = armsRaw.filter((a): a is ArmName => (ARM_ORDER as string[]).includes(a));
	const seeds = Math.max(1, Number(get("--seeds", "3")));
	const taskIds = get("--tasks", "platform-evolution").split(",").map((s) => s.trim()).filter(Boolean);
	return {
		arms: arms.length ? arms : ["baseline-none", "sawtooth"], seeds, taskIds, seedOffset: Math.max(0, Number(get("--seed-offset", "0"))),
		model: get("--model", process.env.PI_AB_MODEL ?? "gemini-4-neon"), thinking: get("--thinking", "medium"),
		shuffleSeed: Number(get("--shuffle-seed", "1337")), dryRun: has("--dry-run"),
		fork: has("--fork") ? get("--fork", "") : undefined, piBin: get("--pi", "pi"),
		// 4800s covers ~2.5 min/milestone providers (qwen4-max: 22 milestones ≈ 55 min);
		// faster providers (gemini ≈ 20 min) end naturally well before the wall.
		timeoutSec: Number(get("--timeout", "4800")), keep: has("--keep"),
		out: get("--out", join(HERE, "results.jsonl")), runsDir: get("--runs-dir", join(HERE, "runs")),
		rootDir: ROOT, summaryRatio: has("--summary-ratio") ? Number(get("--summary-ratio", "0.15")) : undefined,
		softBudget: has("--soft-budget") ? Number(get("--soft-budget", "0.012")) : undefined,
		milestoneGapSec: has("--milestone-gap-sec") ? Number(get("--milestone-gap-sec", "0")) : 0,
		gapEvery: has("--gap-every") ? Number(get("--gap-every", "4")) : 4,
		concurrency: Math.max(1, Number(get("--concurrency", "1"))),
	};
}

async function main(): Promise<void> {
	const argv = process.argv.slice(2);
	const opts = parseArgs(argv);
	if (opts.dryRun) { rmSync(opts.out, { force: true }); }
	console.error("A/B " + (opts.dryRun ? "DRY-RUN (mock, no API spend)" : "LIVE") + " arms=" + opts.arms.join(",") + " seeds=" + opts.seeds + " tasks=" + opts.taskIds.join(",") + " model=" + opts.model);
	const results = await runExperiment(opts);
	if (!argv.includes("--no-analyze")) {
		const rep = analyze(results, { scenarioOf: (id) => taskById(id)?.scenario ?? id });
		console.log(formatReport(rep));
	}
	console.error("\nresults -> " + opts.out + "  (" + results.length + " runs)");
}

if (process.argv[1] && process.argv[1].endsWith("runner.ts")) {
	main().catch((e) => { console.error(e); process.exit(1); });
}
