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
	arms: ArmName[]; seeds: number; taskIds: string[]; model: string; thinking: string;
	shuffleSeed: number; dryRun: boolean; fork?: string; piBin: string; timeoutSec: number;
	keep: boolean; out: string; runsDir: string; rootDir: string; summaryRatio?: number; softBudget?: number;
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
		for (let s = 0; s < opts.seeds; s++) {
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

function runDryBlockArm(block: Block, arm: ArmName, orderIdx: number, opts: RunnerOpts, taskIdx: number): RunResult {
	const events = mockEvents(arm, block.seed, taskIdx);
	const startedAt = 1_700_000_000_000;
	const ok = mockSuccess(arm, block.seed);
	return aggregateEvents(events, {
		taskId: block.task.id, seed: block.seed, arm, blockId: block.blockId, orderIdx,
		model: opts.model, thinking: opts.thinking, startedAt, rawEventsFile: null,
		success: ok, successDetail: ok ? "mock-pass" : "mock-fail",
	});
}

export async function runExperiment(opts: RunnerOpts): Promise<RunResult[]> {
	const blocks = buildBlocks(opts);
	const results: RunResult[] = [];
	const taskIdxOf = new Map(TASKS.map((t, i) => [t.id, i]));
	mkdirSync(opts.runsDir, { recursive: true });
	for (const block of blocks) {
		for (let oi = 0; oi < block.order.length; oi++) {
			const arm = block.order[oi]!;
			const r = opts.dryRun
				? runDryBlockArm(block, arm, oi, opts, taskIdxOf.get(block.task.id) ?? 0)
				: await runLiveBlockArm(block, arm, oi, opts);
			results.push(r);
			appendFileSync(opts.out, JSON.stringify(r) + "\n");
			if (!opts.dryRun) console.error("[" + block.blockId + " " + arm + "] $" + r.totalCostUsd.toFixed(3) + " turns=" + r.turns + " hit=" + r.cacheHitPct + "% solved=" + r.success);
		}
	}
	return results;
}

function parseArgs(argv: string[]): RunnerOpts {
	const get = (flag: string, def: string): string => { const i = argv.indexOf(flag); return i >= 0 && argv[i + 1] ? argv[i + 1]! : def; };
	const has = (flag: string): boolean => argv.includes(flag);
	const armsRaw = get("--arms", "baseline-none,sawtooth").split(",").map((s) => s.trim()).filter(Boolean);
	const arms = armsRaw.filter((a): a is ArmName => (ARM_ORDER as string[]).includes(a));
	const seeds = Math.max(1, Number(get("--seeds", "3")));
	const taskIds = get("--tasks", "long").split(",").map((s) => s.trim()).filter(Boolean);
	return {
		arms: arms.length ? arms : ["baseline-none", "sawtooth"], seeds, taskIds,
		model: get("--model", process.env.PI_AB_MODEL ?? "gemini-4-carbon"), thinking: get("--thinking", "low"),
		shuffleSeed: Number(get("--shuffle-seed", "1337")), dryRun: has("--dry-run"),
		fork: has("--fork") ? get("--fork", "") : undefined, piBin: get("--pi", "pi"),
		timeoutSec: Number(get("--timeout", "600")), keep: has("--keep"),
		out: get("--out", join(HERE, "results.jsonl")), runsDir: get("--runs-dir", join(HERE, "runs")),
		rootDir: ROOT, summaryRatio: has("--summary-ratio") ? Number(get("--summary-ratio", "0.5")) : undefined,
		softBudget: has("--soft-budget") ? Number(get("--soft-budget", "0.012")) : undefined,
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
