# pi-freehand-memory

FreeHand's context-curation mechanism for standard Pi — no mode switch.

Fork of [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT), which ports
[Microsoft FreeHand](https://github.com/microsoft/FreeHand) ([paper](https://arxiv.org/abs/2612.02442)).
Kept: the append-only editable `transcript.jsonl`, edit adoption before each LLM call,
revert-to-last-good on provider rejection, and the compact `[m]` meter.
Removed: the mode toggle, prompt swap, tool gating, and footer bar.

## How it works

1. `before_agent_start` appends one small prompt section naming the transcript path
   (Pi patches only the changed section — the normal prompt and cache prefix stay intact).
2. The model curates its own context by appending JSONL patch records to the transcript:
   `{"replaces":[start,end],"role":"user","content":"..."}` — omit `content` to drop,
   keep tool-call/result pairs together. Edits apply next turn.
3. The `context` hook adopts edits before each LLM call and returns the active message list.
4. If the provider rejects an edited transcript, it reverts to the last API-accepted one.

All normal Pi tools, AGENTS.md, and built-in threshold compaction (the overflow safety net)
keep working. `/transcript status|edit|revert|reset` manages the log manually.

## Dev

```bash
npm install && npm run check   # typecheck + tests
```

Upstream tests for `transcript.ts` and `meter.ts` are kept unchanged and must stay green.

## License

MIT — © Xiyan Zhou (upstream), Microsoft FreeHand contributors (original design).
