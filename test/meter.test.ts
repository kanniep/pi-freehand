/**
 * Unit tests for compact cache-aware resource meter formatting and usage accounting.
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
	buildMeterBar,
	createInitialMeta,
	formatCompactTokens,
	formatFullMeterLine,
	formatInt,
	formatStatusLine,
	getContextFillRatio,
	recordTurnUsage,
} from "../extensions/meter.ts";

describe("Sawtooth compact cache-aware meter", () => {
	it("formats compact [m] meter with r/w/u cache split and cumulative totals", () => {
		const startedAt = 1_700_000_000_000;
		const meta = createInitialMeta(200_000, startedAt);

		recordTurnUsage(
			meta,
			{
				input: 320,
				cacheRead: 14_200,
				cacheWrite: 3_900,
				output: 640,
				totalTokens: 19_060,
				cost: { input: 0.001, output: 0.01, cacheRead: 0.004, cacheWrite: 0.015, total: 0.03 },
			},
			200_000,
		);

		assert.equal(meta.turn, 1);
		assert.equal(meta.lastContextTokens, 18_420);
		assert.equal(meta.lastCacheReadTokens, 14_200);
		assert.equal(meta.lastCacheWriteTokens, 3_900);
		assert.equal(meta.lastUncachedInputTokens, 320);

		const line = formatStatusLine(meta, startedAt + 72_000);
		assert.equal(line, "[m] t1 ctx 18.4k/200k (r14.2k w3.9k u320) tot 18.4k/640 $0.030 1.2m");

		const full = formatFullMeterLine(meta, startedAt + 72_000);
		assert.equal(
			full,
			"turn 1 | ctx 18,420/200,000 [9.2%] (cache_read 14,200 [77%], cache_write 3,900, uncached 320) | total in 18,420 (cache_read 14,200 [77%], cache_write 3,900, uncached 320) out 640 | $0.030 | 1.2m",
		);
	});

	it("omits zero cacheWrite/uncached/cost in model meter while keeping all fields in full TUI meter", () => {
		const startedAt = 1_700_000_000_000;
		const meta = createInitialMeta(128_000, startedAt);

		recordTurnUsage(
			meta,
			{
				input: 0,
				cacheRead: 50_000,
				cacheWrite: 2_000,
				output: 500,
				totalTokens: 52_500,
				cost: { input: 0, output: 0.005, cacheRead: 0.01, cacheWrite: 0.005, total: 0.02 },
			},
			128_000,
		);

		assert.equal(formatStatusLine(meta, startedAt + 60_000), "[m] t1 ctx 52k/128k (r50k w2k) tot 52k/500 $0.020 1.0m");

		meta.contextEstimate = 12_500;
		assert.equal(formatStatusLine(meta, startedAt + 60_000), "[m] t1 ctx ~12.5k/128k (r50k w2k) tot 52k/500 $0.020 1.0m");

		// When cacheWrite is 0 and cost is 0, both are omitted cleanly.
		const metaNoWrite = createInitialMeta(128_000, startedAt);
		recordTurnUsage(
			metaNoWrite,
			{
				input: 2_000,
				cacheRead: 50_000,
				cacheWrite: 0,
				output: 400,
				totalTokens: 52_400,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			128_000,
		);
		assert.equal(formatStatusLine(metaNoWrite, startedAt + 30_000), "[m] t1 ctx 52k/128k (r50k u2k) tot 52k/400 0.5m");
		assert.equal(
			formatFullMeterLine(metaNoWrite, startedAt + 30_000),
			"turn 1 | ctx 52,000/128,000 [41%] (cache_read 50,000 [96%], cache_write 0, uncached 2,000) | total in 52,000 (cache_read 50,000 [96%], cache_write 0, uncached 2,000) out 400 | $0.000 | 0.5m",
		);
		assert.equal(formatInt(1_000_000), "1,000,000");
	});

	it("renders compact token counts, fill ratios, and meter bars accurately", () => {
		const meta = createInitialMeta(100_000, 0);
		meta.lastContextTokens = 25_000;
		assert.equal(getContextFillRatio(meta), 0.25);
		assert.equal(buildMeterBar(0.25, 16), "████░░░░░░░░░░░░");
		assert.equal(buildMeterBar(null, 8), "░░░░░░░░");
		assert.equal(formatCompactTokens(950), "950");
		assert.equal(formatCompactTokens(50_000), "50k");
		assert.equal(formatCompactTokens(18_420), "18.4k");
		assert.equal(formatCompactTokens(1_000_000), "1M");
		assert.equal(formatCompactTokens(1_048_576), "1.05M");
	});
});
