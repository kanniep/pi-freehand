/**
 * A/B arm: masking-only (JetBrains/TUM observation-masking archetype).
 * Tier-0 structural stubs for bulky toolResult payloads via the context hook.
 * NEVER folds prose / never triggers compaction. Reuses the shipped structural-stub.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { buildStructuralStub, extractRawEntryText, STRUCTURAL_STUB_MIN_CHARS } from "../../../extensions/structural-stub.ts";

interface Maskable { role: string; content?: unknown; toolName?: string; isError?: boolean; [k: string]: unknown }

/** Pure, testable masking transform: stub bulky toolResult text, leave everything else. */
export function maskToolResults(messages: readonly Maskable[], nextId: () => number): Maskable[] {
	return messages.map((m) => {
		if (m.role !== "toolResult") return m;
		const text = extractRawEntryText(m.content);
		if (text.length < STRUCTURAL_STUB_MIN_CHARS) return m;
		const stub = buildStructuralStub(text, { id: nextId(), toolName: m.toolName, isError: m.isError });
		return { ...m, content: [{ type: "text", text: stub }] };
	});
}

export default function (pi: ExtensionAPI) {
	let id = 0;
	pi.on("context", async (event) => {
		const masked = maskToolResults(event.messages as unknown as Maskable[], () => ++id);
		return { messages: masked as unknown as typeof event.messages };
	});
}
