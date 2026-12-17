/**
 * A/B arm: summary-only (standard self-summarization archetype).
 * Triggers prose compaction via ctx.compact() when context crosses a threshold.
 * No observation masking. Threshold = SUMMARY_RATIO * active model context window.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const SUMMARY_RATIO = Number(process.env.PI_AB_SUMMARY_RATIO ?? 0.5);

export default function (pi: ExtensionAPI) {
	let prev: number | null = null;
	pi.on("turn_end", (_event, ctx) => {
		const usage = ctx.getContextUsage();
		const tokens = usage?.tokens ?? null;
		if (tokens === null) return;
		const cw = (ctx.model as { contextWindow?: number } | undefined)?.contextWindow ?? 128_000;
		const threshold = Math.round(cw * SUMMARY_RATIO);
		const crossed = prev !== null && prev <= threshold;
		prev = tokens;
		if (crossed && tokens > threshold) {
			ctx.compact({});
		}
	});
}
