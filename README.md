# pi-freehand-memory

Cache-optimal self-managed working memory for standard Pi — no mode switch, no tool gating.

Fork of [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT), synthesizing findings from:
- **FreeHand** (Microsoft, [arXiv:2612.02442](https://arxiv.org/abs/2612.02442)): append-only editable `transcript.jsonl` + `[m]` meter, combining tail-surgical output pruning with sawtooth milestone folds.
- **Context Language Models / CLM** (Meta / MIT / UW, [arXiv:2609.37725](https://arxiv.org/abs/2609.37725)): visible `#first..last` entry IDs, budget-denominated meter, shrink gate, and prefix-cache suffix awareness.
- **Context Has a Price** (Yang et al., [arXiv:2611.22238](https://arxiv.org/abs/2611.22238)): prefix-cache break-even law $R^* = \frac{(1-c) S_{\text{after}}}{c \cdot B_{\text{net}}}$ and 4 actionable summary anchors to prevent 1.5–3× file re-fetch loops.
- **CADOC** ([arXiv:2609.37012](https://arxiv.org/abs/2609.37012)) & **ACM** (CMU / Meta, [arXiv:2607.23809](https://arxiv.org/abs/2607.23809)): batch pending replacements up to a protected `~24k`-token Hot Tail ($T_{\text{hot}}$), plus lossless on-demand `recall:[start,end]` of archived raw entries from disk.
- **AgentFold** (ICLR 2026, [arXiv:2510.24699](https://arxiv.org/abs/2510.24699)) & **TokenPilot** ([arXiv:2606.17016](https://arxiv.org/abs/2606.17016)): multi-scale consolidation once stacked leading summaries exceed `18k` tokens, and byte-identical prompt prefixes.

## Architecture

1. **Two-regime cache-optimal planner (`planSurgicalCuration`)**:
   - **Regime 1 (`tail-surgical`)**: When bulky stale `toolResult`s or a recent dead-end subtask sit near the tail ($S_{\text{after}} \le 38\text{k}$, break-even $R^* \le 15$ turns), trims from that tail anchor (sweeping any later bulky outputs in one batch) while keeping the entire earlier prefix 100% cached.
   - **Regime 2 (`sawtooth-fold`)**: When bloat spans the prefix so reaching back would invalidate $>38\text{k}$ of suffix anyway (avoiding the early-head nibble cache-bust trap), folds `[foldStart..hotTailCutoff]` in one batch ($R^* \approx 2$ turns), keeping leading summaries ($<18\text{k}$ tok) cached and the `~24k`-token Hot Tail verbatim.
2. **Lossless archive & recall (`compact_context({ recall: [start, end], grep? })`)**:
   - Because `transcript.jsonl` is append-only, every compacted summary carries `[raw #start..#end archived — recall via compact_context({recall:[start,end]})]`, letting the agent inspect exact raw lines/stack traces anytime without re-running commands.
3. **15% soft budget + 3-turn grace (`20%` ceiling)**:
   - `[m]` denominates against the 15% working budget (`ctx 160k/150k-bud (16% of 1M; curate in 2t)!`) and suggests a 0-extra-turn `codemode` prepend call. After 3 uncurated turns $\ge 15\%$ (or $\ge 20\%$), `tool_call` pauses non-curating calls until context is curated.

## Dev

```bash
npm install && npm run check   # typecheck + tests
```

## License

MIT — © Xiyan Zhou (upstream), Microsoft FreeHand contributors (original design).
