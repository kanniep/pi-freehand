# pi-freehand-memory

Self-managed session context for standard Pi — combining [Microsoft FreeHand](https://arxiv.org/abs/2612.02442), [Meta/MIT CLM](https://arxiv.org/abs/2609.37725), and [CTXAgent](https://arxiv.org/abs/2610.34425) without a mode switch.

Fork of [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT).

## What it provides

1. **`compact_context({ replaces: [start, end], summary? })` tool** — callable directly or inside `codemode` (`tools.compact_context`). Condenses a completed subtask range into a handoff summary, trims a single bulky `toolResult` in-place (`[id, id]`), or drops stale spans. Enforces a CLM shrink guard so compactions never bloat context.
2. **Auto-snapped tool-pair boundaries** — both `compact_context` and raw `transcript.jsonl` patches automatically expand `[start, end]` across atomic `toolCall`/`toolResult` groups, eliminating `unpaired toolCall` / `orphaned toolResult` failures.
3. **Zero-turn IDs & `>=18%` landmarks** — `[m]` stamps the active entry ID span (`#first..last`) and window-fill % (`18%!` knee). When fill is `>=18%`, a throttled 1-line hint surfaces turn anchor IDs, largest tool outputs, and a turn-safe tail cutoff so models compact in 1 step without inspecting `transcript.jsonl`.
4. **Revert safety net** — append-only `transcript.jsonl` backing log with automatic revert to `last_good.json` if a provider rejects an edit. `/transcript status|edit|revert|reset` manages the log manually.

## Dev

```bash
npm install && npm run check   # typecheck + 19 tests
```

## License

MIT — © Xiyan Zhou (upstream), Microsoft FreeHand contributors (original design).
