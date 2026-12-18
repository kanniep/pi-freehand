/**
 * A/B arm: masking-only (JetBrains/TUM observation-masking archetype).
 * Tier-0 structural stubs for bulky toolResult payloads via the context hook.
 * NEVER folds prose / never triggers compaction. Reuses the shipped structural-stub.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { buildStructuralStub, extractRawEntryText, STRUCTURAL_STUB_MIN_CHARS } from "../../../extensions/structural-stub.ts";

interface Maskable { role: string; content?: unknown; toolName?: string; isError?: boolean; [k: string]: unknown }

/**
 * Pure, testable masking transform: stub bulky toolResult text older than
 * keepRecentAssistantSteps assistant tool turns (0 = mask all).
 * Using a deterministic index-based nextId preserves KV-cache prefix stability across calls.
 */
export function maskToolResults(
	messages: readonly Maskable[],
	nextId: (idx: number) => number,
	keepRecentAssistantSteps = 0,
): Maskable[] {
	let cutoffIdx = messages.length;
	if (keepRecentAssistantSteps > 0) {
		let seenAssistant = 0;
		for (let i = messages.length - 1; i >= 0; i--) {
			if (messages[i]?.role === "assistant") {
				seenAssistant++;
				if (seenAssistant >= keepRecentAssistantSteps) {
					cutoffIdx = i;
					break;
				}
			}
		}
		if (seenAssistant < keepRecentAssistantSteps) cutoffIdx = 0;
	}
	return messages.map((m, idx) => {
		if (idx >= cutoffIdx || m.role !== "toolResult") return m;
		const text = extractRawEntryText(m.content);
		if (text.length < STRUCTURAL_STUB_MIN_CHARS) return m;
		const stub = buildStructuralStub(text, { id: nextId(idx), toolName: m.toolName, isError: m.isError });
		return { ...m, content: [{ type: "text", text: stub }] };
	});
}

export default function (pi: ExtensionAPI) {
	pi.on("context", async (event) => {
		const masked = maskToolResults(event.messages as unknown as Maskable[], (idx) => idx + 1, 2);
		return { messages: masked as unknown as typeof event.messages };
	});
}
