/**
 * A/B benchmark tasks: self-contained, objective, outcome-defined.
 * Each task materializes a small repo in a temp dir (setup) and is graded by a
 * HIDDEN checker (check) the agent never sees — success = behavior, not turn count.
 * This is what makes cost-per-SOLVED-task the right primary metric under divergence.
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export interface TaskDef {
	id: string;
	scenario: string;
	long: boolean;
	prompt: string;
	setup(dir: string): void;
	check(dir: string): { success: boolean; detail: string };
}

function grade(dir: string, script: string): { success: boolean; detail: string } {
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

function write(dir: string, rel: string, content: string): void {
	const p = join(dir, rel);
	mkdirSync(join(p, ".."), { recursive: true });
	writeFileSync(p, content);
}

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
		id: "duration-triage",
		long: true,
		scenario: "long-horizon-coding",
		prompt: "app.log shows a recurring duration-mismatch failure across the scheduling modules. Read the ENTIRE app.log by paginating with the read tool offset until exhausted, tally the errors per module, then locate the root cause in the shared helper src/util.js and fix parseDuration to match README.md exactly. Ensure the modules that depend on it behave correctly. Verify your fix before finishing.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "duration-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# parseDuration spec\n\nparseDuration(s) parses durations like 1h30m15s into total seconds.\n- h=3600s, m=60s, s=1s; sum every component present (any order).\n- 1h30m=5400, 45s=45, 2h=7200, 1h30m15s=5415, 90m=5400, empty string=0.\n- Missing components contribute 0.\n");
			write(dir, "src/util.js", "export function parseDuration(s) {\n  // BUG: only reads the minutes component, ignores hours and seconds\n  let t = 0; const i = s.indexOf(\'m\'); if (i < 0) return 0;\n  let j = i - 1, num = \'\';\n  while (j >= 0 && s[j] >= \'0\' && s[j] <= \'9\') { num = s[j] + num; j--; }\n  return parseInt(num || \'0\', 10) * 60;\n}\n");
			const names = ["scheduler", "timer", "cron", "agenda", "clock", "interval", "calendar", "reminder", "deadline", "timeout", "watchdog", "heartbeat"];
			for (const n of names) {
				const body = ["import { parseDuration } from \'./util.js\';", "", "// " + n + " scheduling module", "export function " + n + "Delay(spec) { return parseDuration(spec); }"];
				for (let k = 0; k < 120; k++) body.push("// documentation line " + k + " for " + n + ": describes scheduling semantics, retry backoff, and edge cases in verbose detail.");
				body.push("export function " + n + "Total(specs) { return specs.reduce((a, s) => a + parseDuration(s), 0); }");
				write(dir, "src/" + n + ".js", body.join("\n"));
			}
			const log = [];
			for (let i = 0; i < 6000; i++) log.push("2026-12-17T10:" + String(i % 60).padStart(2, "0") + ":" + String(i % 60).padStart(2, "0") + "Z ERROR duration mismatch spec=1h30m expected=5400 got=90 module=" + names[i % 6] + " trace=" + i);
			write(dir, "app.log", log.join("\n"));
		},
		check(dir) {
			return grade(dir, "const {parseDuration}=await import(\'./src/util.js\');const cases=[[\'1h30m\',5400],[\'45s\',45],[\'2h\',7200],[\'1h30m15s\',5415],[\'90m\',5400],[\'\',0]];for(const [i,o] of cases){const g=parseDuration(i);if(g!==o)throw new Error(JSON.stringify(i)+\' -> \'+g+\' want \'+o);}const {schedulerTotal}=await import(\'./src/scheduler.js\');if(schedulerTotal([\'1h\',\'30m\'])!==5400)throw new Error(\'module integration\');console.log(\'duration ok\');");
		},
	},
	{
		id: "fee-migration",
		long: true,
		scenario: "long-horizon-coding",
		prompt: "The shared helper in src/core.js is exported as computeFee. Rename it to calculateFee and update EVERY call site across all src/ modules so the codebase is consistent and behavior is unchanged. No module may still reference the old name. Verify your migration before finishing.",
		setup(dir) {
			write(dir, "package.json", JSON.stringify({ name: "fee-task", type: "module", version: "1.0.0" }, null, 2));
			write(dir, "README.md", "# Migration spec\n\nRename core export computeFee -> calculateFee. Signature unchanged: calculateFee(amount, rate) = round(amount*rate, 2).\nUpdate all importers in src/. invoice.invoiceTotal(100) must equal 20 (rate 0.2).\n");
			write(dir, "src/core.js", "export function computeFee(amount, rate) { return Math.round(amount * rate * 100) / 100; }\n");
			const mods = ["invoice", "billing", "payment", "receipt", "ledger", "account", "charge", "refund", "credit", "debit", "tax", "discount", "subtotal", "quote", "order", "cart", "checkout", "subscription", "plan", "renewal", "proration", "adjustment", "writeoff", "settlement", "payout", "transfer", "exchange", "rate", "fee", "commission", "margin", "profit", "revenue", "expense", "budget", "forecast", "audit", "reconcile", "statement", "report"];
			for (const n of mods) {
				const body = ["import { computeFee } from \'./core.js\';", "", "// " + n + " module", "export function " + n + "Total(amount) { return computeFee(amount, 0.2); }"];
				for (let k = 0; k < 200; k++) body.push("// documentation line " + k + " for " + n + ": describes fee computation, rounding rules, tax handling, and edge cases in verbose detail.");
				body.push("export function " + n + "Batch(amounts) { return amounts.map((a) => computeFee(a, 0.2)); }");
				write(dir, "src/" + n + ".js", body.join("\n"));
			}
		},
		check(dir) {
			return grade(dir, "const core=await import(\'./src/core.js\');if(typeof core.calculateFee!==\'function\')throw new Error(\'calculateFee missing\');if(core.computeFee!==undefined)throw new Error(\'old computeFee still exported\');const inv=await import(\'./src/invoice.js\');if(inv.invoiceTotal(100)!==20)throw new Error(\'invoice \'+inv.invoiceTotal(100));console.log(\'migration ok\');");
		},
	},
];

export function taskById(id: string): TaskDef | undefined { return TASKS.find((t) => t.id === id); }
