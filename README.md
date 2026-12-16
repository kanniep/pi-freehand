# pi-freehand-memory

Self-managed working context for standard Pi — no mode switch, no tool gating.

Fork of [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT), combining:
- **Microsoft FreeHand** ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442)): append-only editable `transcript.jsonl`, edit adoption before each LLM call, revert-to-last-good on provider rejection, and per-turn `[m]` telemetry.
- **Meta/MIT CLM** ([arXiv:2609.37725](https://arxiv.org/abs/2609.37725)): working-budget-denominated meter (`ctx X/Y-bud`), zero-turn in-context entry IDs (`#first..last`), boundary landmarks, and a shrink guard rejecting bloat edits.
- **CTXAgent** ([arXiv:2610.34425](https://arxiv.org/abs/2610.34425)): native `compact_context` tool (callable directly or prepended inside `codemode` via `await tools.compact_context(...)` in 0 extra turns) with turn-atomic auto-snapping across `toolCall`/`toolResult` pairs.

## Two-tier budget enforcement

- **Soft budget (`15%` of window):** `[m]` denominates against the 15% target (`ctx 160k/150k-bud (16% of 1M; gate 25%)!`) and appends a 1-line landmark + ready-to-run `tools.compact_context` prepend hint on every turn over 15% (0 extra tokens below 15%).
- **Hard gate (`>=25%` of window):** `tool_call` hook blocks non-compacting top-level tool calls with exact `[start, end]` landmarks until `compact_context` runs (alone or prepended at the top of a `codemode` script). Sub-calls inside `codemode`, `ask_user_question`, a 2-turn post-edit grace window, and a 2-turn consecutive-block escape hatch prevent deadlocks.

All normal Pi tools, `AGENTS.md`, and built-in overflow compaction remain untouched. `/transcript status|edit|revert|reset` manages the log manually.

## Dev

```bash
npm install && npm run check
```

## License

MIT — © Xiyan Zhou (upstream), Microsoft FreeHand contributors (original design).
