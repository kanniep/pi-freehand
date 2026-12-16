# pi-freehand-memory

Incremental FreeHand + CLM + CTXAgent working-memory curation for standard Pi — no mode switch.

Fork of [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT), informed by:
- [Microsoft FreeHand](https://arxiv.org/abs/2612.02442) (append-only editable `transcript.jsonl`, per-turn `[m]` meter, revert-to-last-good)
- [Context Language Models / CLM](https://arxiv.org/abs/2609.37725) (budget-denominated readout, inline entry IDs, shrink gate)
- [CTXAgent](https://arxiv.org/abs/2610.34425) (turn-safe `compact_context` tool with auto-snapped `toolCall`/`toolResult` boundaries)

## How incremental curation works (~11–15% working band)

1. **`compact_context` tool (single or batch surgical edits):**
   - Single: `compact_context({ replaces: [44, 44], summary: "..." })` or `{ replaces: [120, 165], summary: "..." }`
   - Batch: `compact_context({ edits: [{ replaces: [44, 44], summary: "..." }, { replaces: [120, 165], summary: "..." }] })`
   - Callable inside `codemode` via `await tools.compact_context(...)` prepended at the top of the next script for **0 extra turns**.
   - Auto-snaps `[start, end]` across `toolCall`/`toolResult` boundaries and enforces CLM's shrink guard.
2. **Surgical targets (no `[0..end]` full-history wipes):**
   - Protects the recent ~25–30k-token active working tail and skips already-condensed prefix summaries so cached prefixes stay hot.
   - Surfaces stale bulky `toolResult`s (`outputs: #44(~10k)`) and individual completed subtask spans (`subtasks: [#120..#165 ~28k "..."]`) sized to shave just the excess back toward ~12%.
3. **3-turn grace past `15%` + `20%` ceiling:**
   - At `>=15%`, `[m]` shows a 3-turn countdown (`curate in 2t` → `1t`). If `>=15%` goes uncurated for 3 consecutive turns (or reaches `20%`), non-curating top-level `tool_call`s pause until a surgical prune runs (with sub-call pass-through, post-edit grace, and a 2-turn anti-deadlock escape hatch).

All normal Pi tools, `AGENTS.md`, and built-in threshold compaction keep working. `/transcript status|edit|revert|reset` manages the log manually.

## Dev

```bash
npm install && npm run check   # typecheck + 20 tests
```

## License

MIT — © Xiyan Zhou (upstream), Microsoft FreeHand contributors (original design).
