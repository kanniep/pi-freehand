/**
 * Deterministic structural observation stubs (Tier 0, 0 LLM calls).
 *
 * Inspired by JetBrains Research / TUM observation masking (arXiv:2508.21433v2)
 * and Voltropy LCM ExplorationSummary (arXiv:2605.04050): replaces bulky >=1.2k-char
 * toolResult payloads in-place with a compact (<900 char) structural map (JSON schema
 * keys, git diff file/hunk summary, test/compiler diagnostics, or code symbol landmarks
 * + head/tail preview) and a lossless compact_context({recall:[id,id], grep?}) handle.
 */

export const STRUCTURAL_STUB_MIN_CHARS = 1_200;
export const STRUCTURAL_OUTLIER_CHARS = 24_000;
const MAX_STUB_BODY_CHARS = 700;
const MAX_LINE_PREVIEW_CHARS = 120;

export interface StructuralStubMeta {
	id: number;
	toolName?: string;
	isError?: boolean;
}

function isObj(v: unknown): v is Record<string, unknown> {
	return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Extract plain text from raw transcript/message content for structural inspection. */
export function extractRawEntryText(content: unknown): string {
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		return content
			.map((block) => {
				if (typeof block === "string") return block;
				if (isObj(block)) {
					if (typeof block.text === "string") return block.text;
					if (block.type === "image") return "[image]";
					if (block.type === "toolCall") {
						return `[toolCall ${String(block.name ?? "")}]`;
					}
				}
				return JSON.stringify(block);
			})
			.join("\n");
	}
	return content == null ? "" : JSON.stringify(content);
}

function clipLine(line: string, max = MAX_LINE_PREVIEW_CHARS): string {
	const trimmed = line.trim();
	return trimmed.length <= max ? trimmed : `${trimmed.slice(0, max - 1)}…`;
}

function tryDescribeJson(trimmed: string): string | null {
	const first = trimmed[0];
	if (first !== "{" && first !== "[") return null;
	try {
		const parsed: unknown = JSON.parse(trimmed);
		if (Array.isArray(parsed)) {
			const len = parsed.length;
			const sample = parsed.find((item) => isObj(item)) as Record<string, unknown> | undefined;
			const sampleKeys = sample ? Object.keys(sample).slice(0, 10) : [];
			return `JSON array (${len} items)${sampleKeys.length > 0 ? ` · item keys: [${sampleKeys.join(", ")}]` : ""}`;
		}
		if (isObj(parsed)) {
			const keys = Object.keys(parsed);
			const shown = keys.slice(0, 12);
			const more = keys.length > shown.length ? ` +${keys.length - shown.length} more` : "";
			const scalars: string[] = [];
			for (const k of ["status", "ok", "exit_code", "exitCode", "error", "count", "total"]) {
				const val = parsed[k];
				if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
					scalars.push(`${k}=${ clipLine(String(val), 48) }`);
				}
			}
			return `JSON object (${keys.length} keys: [${shown.join(", ")}${more}])${scalars.length > 0 ? ` · ${scalars.join(", ")}` : ""}`;
		}
	} catch {
		// Fall through to JSONL probe.
	}

	const nonEmpty = trimmed.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
	if (nonEmpty.length >= 3 && nonEmpty[0]?.startsWith("{") && nonEmpty[1]?.startsWith("{")) {
		try {
			const first0 = JSON.parse(nonEmpty[0]!) as unknown;
			const first1 = JSON.parse(nonEmpty[1]!) as unknown;
			if (isObj(first0) && isObj(first1)) {
				const keys = Object.keys(first0).slice(0, 10);
				return `JSONL stream (${nonEmpty.length} records) · keys: [${keys.join(", ")}]`;
			}
		} catch {
			return null;
		}
	}
	return null;
}

function tryDescribeDiff(lines: string[]): string | null {
	const files: string[] = [];
	let hunks = 0;
	let added = 0;
	let removed = 0;
	for (const line of lines) {
		if (line.startsWith("diff --git ")) {
			const m = /\sb\/(.+)$/.exec(line);
			if (m?.[1] && !files.includes(m[1])) files.push(m[1]);
		} else if (line.startsWith("+++ b/")) {
			const p = line.slice(6).trim();
			if (p && !files.includes(p)) files.push(p);
		} else if (line.startsWith("@@ ")) {
			hunks += 1;
		} else if (line.startsWith("+") && !line.startsWith("+++")) {
			added += 1;
		} else if (line.startsWith("-") && !line.startsWith("---")) {
			removed += 1;
		}
	}
	if (files.length === 0 && hunks === 0) return null;
	const shown = files.slice(0, 10);
	const more = files.length > shown.length ? ` (+${files.length - shown.length} more)` : "";
	return `Unified diff: ${files.length || 1} file(s) [${shown.join(", ")}${more}] · ${hunks} hunk(s) · +${added}/-${removed} lines`;
}

const DIAGNOSTIC_RE =
	/(\bFAIL\b|\bERROR\b|error\[E\d+\]|AssertionError|TypeError|SyntaxError|ReferenceError|# (?:tests|pass|fail)\b|test result:|exit[_ ]code\b|\bpanicked at\b)/i;

const SYMBOL_RE =
	/^(?:#{1,3}\s+\S|export\s+(?:async\s+)?(?:function|class|interface|type|const|enum)\s+\w+|(?:async\s+)?function\s+\w+|class\s+\w+|(?:pub\s+)?(?:async\s+)?fn\s+\w+|(?:pub\s+)?(?:struct|enum|trait|impl)\s+\w+|def\s+\w+)/;

/**
 * Build a deterministic, compact structural stub (<900 chars) for a bulky output.
 */
export function buildStructuralStub(rawText: string, meta: StructuralStubMeta): string {
	const totalChars = rawText.length;
	const estTokens = Math.max(1, Math.ceil(totalChars / 4));
	const lines = rawText.split(/\r?\n/);
	const totalLines = lines.length;
	const nonEmpty = lines.map((l) => l.trim()).filter((l) => l.length > 0);
	const trimmed = rawText.trim();

	const sections: string[] = [];

	const jsonDesc = tryDescribeJson(trimmed);
	const diffDesc = !jsonDesc ? tryDescribeDiff(lines) : null;
	if (jsonDesc) {
		sections.push(jsonDesc);
	} else if (diffDesc) {
		sections.push(diffDesc);
	}

	const diagnostics: string[] = [];
	const symbols: string[] = [];
	for (const line of lines) {
		const clean = line.trim();
		if (!clean) continue;
		if (diagnostics.length < 6 && DIAGNOSTIC_RE.test(clean)) {
			diagnostics.push(clipLine(clean, 110));
		} else if (!jsonDesc && !diffDesc && symbols.length < 8 && SYMBOL_RE.test(clean)) {
			symbols.push(clipLine(clean, 90));
		}
	}

	if (diagnostics.length > 0) {
		sections.push(`Diagnostics: ${diagnostics.join(" | ")}`);
	}
	if (symbols.length > 0) {
		sections.push(`Symbols/headings: ${symbols.join("; ")}`);
	}

	if (nonEmpty.length > 0) {
		const head = nonEmpty.slice(0, 2).map((l) => clipLine(l, 100));
		const tail = nonEmpty.length > 2 ? nonEmpty.slice(-3).map((l) => clipLine(l, 100)) : [];
		sections.push(`Head: ${head.join(" / ")}`);
		if (tail.length > 0) sections.push(`Tail: ${tail.join(" / ")}`);
	}

	let body = sections.join("\n");
	if (body.length > MAX_STUB_BODY_CHARS) {
		body = `${body.slice(0, MAX_STUB_BODY_CHARS - 1)}…`;
	}

	const toolLabel = meta.toolName ? ` (${meta.toolName})` : "";
	const errLabel = meta.isError ? " [ERROR]" : "";
	const header = `[Structural stub #${meta.id}${toolLabel}${errLabel}: ${totalLines}L, ${totalChars} chars (~${estTokens} tok). Recall raw: compact_context({recall:[${meta.id},${meta.id}], grep?})]`;
	return body ? `${header}\n${body}` : header;
}
