/**
 * A/B arm: summary-only (standard self-summarization archetype).
 * Triggers prose compaction via ctx.compact() when context crosses a threshold.
 * No observation masking. Threshold = SUMMARY_RATIO * active model context window.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const SUMMARY_RATIO = Number(process.env.PI_AB_SUMMARY_RATIO ?? 0.15);

export default function (pi: ExtensionAPI) {
	// In multi-milestone RPC mode, runner.ts triggers synchronous {"type":"compact"}
	// between milestones after agent_settled so ctx.compact()'s internal abort() never
	// interrupts an in-flight tool loop.
	if (process.env.PI_AB_RPC === "1") return;
	let compacting = false;
	let turnCount = 0;
	let lastCompactTurn = -99;
	pi.on("turn_end", (_event, ctx) => {
		turnCount++;
		if (compacting || turnCount - lastCompactTurn < 3) return;
		const usage = ctx.getContextUsage();
		const tokens = usage?.tokens ?? null;
		if (tokens === null) return;
		const cw = (ctx.model as { contextWindow?: number } | undefined)?.contextWindow ?? 128_000;
		const threshold = Math.round(cw * SUMMARY_RATIO);
		if (tokens > threshold) {
			compacting = true;
			lastCompactTurn = turnCount;
			ctx.compact({
				onComplete: () => { compacting = false; },
				onError: () => { compacting = false; },
			});
		}
	});
}
