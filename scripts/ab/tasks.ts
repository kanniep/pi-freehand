/**
 * A/B benchmark tasks: self-contained, objective, outcome-defined.
 * Each task materializes a small repo in a temp dir (setup) and is graded by a
 * HIDDEN checker (check) the agent never sees — success = behavior, not turn count.
 * This is what makes cost-per-SOLVED-task the right primary metric under divergence.
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { createPlatformEvolutionTask } from "./platform-evolution.ts";

export interface MilestoneDef {
	id: string;
	prompt: string;
	beforePrompt?(dir: string): void;
	check(dir: string): { success: boolean; detail: string };
}

export interface TaskAuditResult {
	success: boolean;
	detail: string;
	milestonesPassed: number;
	milestonesTotal: number;
	standingRulesPassed: number;
	standingRulesTotal: number;
}

export interface TaskDef {
	id: string;
	scenario: string;
	long: boolean;
	prompt: string;
	milestones?: MilestoneDef[];
	setup(dir: string): void;
	check(dir: string): { success: boolean; detail: string };
	audit?(dir: string): TaskAuditResult;
}

export function grade(dir: string, script: string): { success: boolean; detail: string } {
	try {
		const out = execFileSync(process.execPath, ["--input-type=module", "-e", script], {
			cwd: dir, encoding: "utf8", timeout: 30_000, stdio: ["ignore", "pipe", "pipe"],
		});
		return { success: true, detail: out.trim().slice(0, 400) || "ok" };
	} catch (e) {
		const err = e as { stdout?: string; stderr?: string; message?: string };
		return { success: false, detail: ((err.stderr ?? "") + (err.stdout ?? "") || err.message || "failed").trim().slice(0, 400) };
	}
}

export function write(dir: string, rel: string, content: string): void {
	const p = join(dir, rel);
	mkdirSync(join(p, ".."), { recursive: true });
	writeFileSync(p, content);
}

const MODS = ["invoice","billing","payment","receipt","ledger","account","charge","refund","credit","debit","tax","discount","subtotal","quote","order","cart","checkout","subscription","plan","renewal","proration","adjustment","writeoff","settlement","payout","transfer","exchange","rate","fee","commission","margin","profit","revenue","expense","budget","forecast","audit","reconcile","statement","report"];

export const TASKS: TaskDef[] = [
	{
		id: "bugfix-cart",
		long: false,
		scenario: "long-horizon-coding",
		prompt: "This repository has a shopping-cart module cart.js whose computeTotal is wrong: it ignores item quantity and applies discount incorrectly. Read README.md for the exact intended behavior, fix cart.js so it matches the spec, and verify your reasoning. Do not add dependencies.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "cart-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# Cart spec\n\ncomputeTotal(items, discountRate) returns the cart total.\n- Each item is {price, quantity}. Line total = price * quantity.\n- Sum all line totals, then apply discountRate (0..1) as (1 - discountRate).\n- Round the final result to 2 decimals (number).\n- Empty cart returns 0. discountRate defaults to 0.\n");
			write(dir, "cart.js", "export function computeTotal(items, discountRate = 0) {\n  let sum = 0;\n  for (const it of items) sum += it.price; // BUG: ignores quantity\n  return sum * discountRate; // BUG: wrong discount + no rounding\n}\n");
		},
		check(dir) {
			return grade(dir, "const {computeTotal}=await import('./cart.js');const a=computeTotal([{price:10,quantity:3},{price:5,quantity:2}],0.1);const b=computeTotal([]);const c=computeTotal([{price:1.005,quantity:2}]);if(Math.abs(a-36)>1e-9)throw new Error('total '+a);if(b!==0)throw new Error('empty '+b);if(Math.abs(c-2.01)>1e-9)throw new Error('round '+c);console.log('cart ok');");
		},
	},
	{
		id: "feature-slugify",
		long: false,
		scenario: "long-horizon-coding",
		prompt: "Implement slugify(text) in slugify.js to the specification in README.md. It must lowercase, transliterate common accented latin characters to ascii, replace any run of non-alphanumeric characters with a single hyphen, and trim leading/trailing hyphens. Export it as a named export. No dependencies.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "slugify-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# slugify spec\n\nslugify('Hello, World!') === 'hello-world'\nslugify('Cafe\u0301 & Bar') === 'cafe-bar'  (accented e transliterated to e)\nslugify('  Multiple   spaces  ') === 'multiple-spaces'\nslugify('---') === ''\nslugify('A_B_C') === 'a-b-c'\nNamed export: export function slugify(text).\n");
			write(dir, "slugify.js", "export function slugify(text) {\n  // TODO: implement per README.md\n  return text;\n}\n");
		},
		check(dir) {
			return grade(dir, "const {slugify}=await import('./slugify.js');const cases=[['Hello, World!','hello-world'],['Caf\u00e9 & Bar','cafe-bar'],['  Multiple   spaces  ','multiple-spaces'],['---',''],['A_B_C','a-b-c']];for(const [i,o] of cases){const g=slugify(i);if(g!==o)throw new Error(JSON.stringify(i)+' -> '+JSON.stringify(g)+' want '+o);}console.log('slugify ok');");
		},
	},
	{
		id: "refactor-config",
		long: false,
		scenario: "long-horizon-coding",
		prompt: "config.js currently parses KEY=VALUE lines but is buggy and unstructured. Refactor it into a clean parseConfig(text) that: ignores blank lines and lines starting with #, trims keys/values, strips matching surrounding single or double quotes from values, coerces 'true'/'false' to booleans and integer-looking values to numbers, and returns a plain object. Preserve the named export parseConfig. Keep behavior exactly as described in README.md.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "config-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# parseConfig spec\n\nparseConfig('a=1\\nb=true\\n# comment\\n\\nc=\"hi\"\\nd=\\'x\\'\\ne=3.5') returns:\n{a:1, b:true, c:'hi', d:'x', e:'3.5'}\n- integers -> number; floats stay string; true/false -> boolean\n- surrounding matching quotes stripped\n- blank/# lines ignored; keys/values trimmed\n");
			write(dir, "config.js", "export function parseConfig(text) {\n  const o = {};\n  for (const line of text.split('\\n')) { const [k, v] = line.split('='); o[k] = v; }\n  return o;\n}\n");
		},
		check(dir) {
			return grade(dir, "const {parseConfig}=await import('./config.js');const r=parseConfig('a=1\\nb=true\\n# comment\\n\\nc=\"hi\"\\nd=\\'x\\'\\ne=3.5');const want={a:1,b:true,c:'hi',d:'x',e:'3.5'};for(const k of Object.keys(want)){if(r[k]!==want[k])throw new Error(k+'='+JSON.stringify(r[k])+' want '+JSON.stringify(want[k]));}if(Object.keys(r).length!==5)throw new Error('extra keys '+JSON.stringify(r));console.log('config ok');");
		},
	},
	{
		id: "shape-marathon",
		long: true,
		scenario: "long-horizon-coding",
		prompt: "src/core.js exports computeFee(amount, rate) with positional args. Migrate it to a single options object: computeFee({ amount, rate }). Then update EVERY call site across ALL 40 src/ modules to pass an object, preserving the exact amount/rate expressions and behavior at each call. No positional calls may remain anywhere. Work through the modules systematically and verify the whole codebase is consistent before finishing.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "shape-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# API shape migration\n\ncomputeFee in src/core.js takes positional (amount, rate). Change it to computeFee({ amount, rate }).\nUpdate every call site in all src/ modules to pass an object, preserving the exact\namount/rate expressions and behavior. invoice.invoiceTotal(100) must still equal 20.\n");
			write(dir, "src/core.js", "export function computeFee(amount, rate) { return Math.round(amount * rate * 100) / 100; }\n");
			for (const n of MODS) {
				const body = ["import { computeFee } from \'./core.js\';", "", "// " + n + " module", "export function " + n + "Total(amount) { return computeFee(amount, 0.2); }", "export function " + n + "Batch(amounts) { return amounts.map((a) => computeFee(a, 0.2)); }", "export function " + n + "Discounted(amount) { const r = 0.15; return computeFee(amount * 0.9, r); }"];
				for (let k = 0; k < 150; k++) body.push("// documentation line " + k + " for " + n + ": fee semantics, rounding rules, tax handling, discounts, and edge cases in verbose detail.");
				write(dir, "src/" + n + ".js", body.join("\n"));
			}
		},
		check(dir) {
			const script = "const core=await import(\'./src/core.js\');if(core.computeFee({amount:100,rate:0.2})!==20)throw new Error(\'core object signature\');const mods=" + JSON.stringify(MODS) + ";for(const n of mods){const m=await import(\'./src/\'+n+\'.js\');const g=m[n+\'Total\'](100);if(g!==20)throw new Error(n+\'Total=\'+g);}console.log(\'shape ok\');";
			return grade(dir, script);
		},
	},
	createPlatformEvolutionTask(grade, write),
];

export function taskById(id: string): TaskDef | undefined { return TASKS.find((t) => t.id === id); }
