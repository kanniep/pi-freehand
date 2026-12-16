/**
 * Unit tests for the sawtooth report/bench parsing layer:
 * - parseTok across all compact formats
 * - METER_RE across new (budget-denominated) and legacy meter formats
 * - consecutive-turn decontamination filter
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { METER_RE, parseTok } from "../scripts/report.ts";

describe("sawtooth report parsing", () => {
	it("parses compact token counts", () => {
		assert.equal(parseTok("994"), 994);
		assert.equal(parseTok("21.8k"), 21800);
		assert.equal(parseTok("150k"), 150000);
		assert.equal(parseTok("52.7M"), 52700000);
		assert.equal(parseTok("1.05M"), 1050000);
		assert.equal(parseTok("~120k"), 120000);
		assert.equal(parseTok("5.5k"), 5500);
	});

	it("matches the new budget-denominated meter format", () => {
		const line =
			'{"id":1423,"role":"toolResult","toolCallId":"c1","toolName":"bash","content":[{"type":"text","text":"ok\n[m] t416 #1251..1423 ctx 21.8k/150k-bud (2.2% of 1M) (r20k u1.8k) tot 52.7M/494k $9.283 358.4m"}],"isError":false}';
		const m = METER_RE.exec(line);
		assert.ok(m, line);
		assert.equal(m[1], "416");
		assert.equal(parseTok(m[4]!), 21800);
		assert.equal(m[7], "2.2");
		assert.equal(parseTok(m[8]!), 1000000);
		assert.equal(parseTok(m[9]!), 20000);
		assert.equal(parseTok(m[10]!), 1800);
		assert.equal(m[13], "9.283");
	});

	it("matches the legacy meter format (bare %, no -bud)", () => {
		const line = '[m] t24 ctx 30.2k/1.05M 2.9% (r26.6k u3.6k) tot 426k/10.2k $0.408 13.3m';
		const m = METER_RE.exec(line);
		assert.ok(m, line);
		assert.equal(m[1], "24");
		assert.equal(parseTok(m[4]!), 30200);
		assert.equal(m[6], "2.9"); // bare pct
		assert.equal(m[7], undefined); // no "(x% of Y)" group
		assert.equal(parseTok(m[9]!), 26600);
		assert.equal(parseTok(m[10]!), 3600);
	});

	it("consecutive-turn filter rejects quoted foreign meters and accepts real sequences", () => {
		// Simulate the filter used in scanSession: accept first, then only turn in (last, last+2].
		const samples: Array<{ line: string; turn: number }> = [
			{ line: "[m] t5 ctx 10k/150k-bud (1% of 1M) tot 1M/10k", turn: 5 },
			{ line: "[m] t6 ctx 11k/150k-bud (1% of 1M) tot 1M/10k", turn: 6 },
			{ line: "[m] t416 ctx 21.8k/150k-bud (2.2% of 1M) tot 52.7M/494k $9.283 358.4m", turn: 416 }, // quoted foreign meter
			{ line: "[m] t7 ctx 12k/150k-bud (1% of 1M) tot 1M/10k", turn: 7 },
		];
		const kept: number[] = [];
		let lastTurn: number | null = null;
		for (const s of samples) {
			const m = METER_RE.exec(s.line);
			assert.ok(m);
			const turn = Number(m[1]);
			const ok = lastTurn === null || (turn > lastTurn && turn <= lastTurn + 2);
			if (ok) {
				kept.push(turn);
				lastTurn = turn;
			}
		}
		assert.deepEqual(kept, [5, 6, 7]);
	});
});
