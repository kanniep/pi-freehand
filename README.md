# pi-sawtooth

**Cache-optimal self-managed working memory for standard Pi** — no mode switch, no tool gating, no external compactor.

A working-memory layer that lets the model watch and edit its own append-only transcript, pruning and folding context to stay under a 15% soft budget while **respecting prefix-cache geometry** so every compaction is a net cost *win*, not a cache-busting loss.

Independent project — no longer tracks any upstream. Originally derived from [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT), renamed `pi-freehand-memory` → `pi-sawtooth` after the core was rewritten around prefix-cache economics. Upstream is referenced for attribution only.

---

## Why: prefix-cache economics

Under prefix caching, an edit invalidates the cache for **everything after the edit point**. The rebuild cost scales with the number of tokens *below* the edit ($S_{\text{after}}$), not with how much you delete. Yang et al. formalize the break-even:

$$R^* = \frac{(1-c)\cdot S_{\text{after}}}{c\cdot B_{\text{net}}}$$

where $c$ is the cache-read/uncached price ratio (~0.05–0.10 on frontier APIs), $B_{\text{net}}$ is net tokens freed, and $R$ is remaining turns. Pruning "a little, far from the tail" is the classic trap: it pays a large $S_{\text{after}}$ rebuild for tiny $B_{\text{net}}$, so it only pays off if many turns remain. This extension plans every compaction against this law instead of nibbling blindly.

---

## Research basis

- **FreeHand** — Microsoft ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442)): mutable append-only transcript + `[m]` meter with two optimal curation modes — **tail-surgical output pruning** (Fig. 7a/b) and **sawtooth milestone folds** (Fig. 6b, −63% cost in the paper's agent runs).
- **Context Language Models / CLM** — Meta / MIT / UW ([arXiv:2609.37725](https://arxiv.org/abs/2609.37725)): visible `#first..last` entry IDs, budget-denominated meter, shrink gate, prefix-cache suffix awareness.
- **Context Has a Price** — Yang et al. ([arXiv:2611.22238](https://arxiv.org/abs/2611.22238), 20k+ SWE-bench runs): the break-even law above; rolling per-turn masking *saves* 19–41% at $c=1$ but *costs* +38% to +116% at $c=0.1$; and agents re-read pruned files 1.5–3.0× unless digests preserve structural anchors.
- **CADOC** — Yao et al. ([arXiv:2609.37012](https://arxiv.org/abs/2609.37012)): compaction is an EOQ batching problem — once the prefix breaks at the first edit, folding **all** pending stale items up to the raw **Hot Tail** ($T_{\text{hot}}$) adds zero extra uncached suffix tokens (~40% input-cost cut, lossless Cards).
- **ACM** — CMU / Meta ([arXiv:2607.23809](https://arxiv.org/abs/2607.23809)): lossless external recall of offloaded raw entries by ID, so pruning never causes re-execution.
- **AgentFold** (ICLR 2026, [arXiv:2510.24699](https://arxiv.org/abs/2510.24699)) & **Context Folding** (ICML 2026): multi-scale folding — keep compact leading summaries cached and consolidate them once they grow large.
- **TokenPilot** ([arXiv:2606.17016](https://arxiv.org/abs/2606.17016)): byte-identical prompt prefixes + conservative batch-turn eviction.
- **The Complexity Trap** — JetBrains ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433)) & **Cache Engineering for Agents** ([arXiv:2610.28577](https://arxiv.org/abs/2610.28577)): observation masking with actionable anchors matches or beats heavy LLM summarization while respecting cache alignment.

---

## Architecture

### 1. Append-only transcript (`transcript.jsonl`)
Every message gets a stable integer `id`. Compaction writes **range-replacement patches** to an append-only log (`{replaces:[start,end], summary, role}`) rather than rewriting history, so the on-disk originals are always recoverable.

### 2. Cache-optimal two-regime planner (`planSurgicalCuration`)
Picks the cheaper of two modes on every over-budget turn:

- **Regime 1 — `tail-surgical`** *(LCP / breakpoint prefix caches)*: when 1–3 bulky outlier `toolResult`s (`≥3k` tokens each) or the single latest completed subtask sit near the tail, trims from that tail anchor (sweeping later bulky outputs into the same batch at zero extra cache break) while keeping **≥55%** of context cached. Chosen only if it clears **≥80%** of the excess with $S_{\text{after}} \le 38\text{k}$ and $R^* \le 15$ turns.
- **Regime 2 — `sawtooth-fold`**: when bloat spans the prefix—or on **head-snapshot implicit caches** (Google Gemini directly or via OpenRouter/LiteLLM proxies, where *any* mutation behind the prompt head resets `cacheRead` to static `system + tools`)—folds `[foldStart..hotTailCutoff]` in **one batch** at `≥15%` (or after an observed idle TTL expiry when forward-looking break-even $R^* \le 15\text{t}$ holds) and suppresses warm below-budget `[id,id]` nibbles. Runtime telemetry (`observedHeadSnapshotCache`) auto-detects head-snapshot invalidation on unknown providers after a single edit and persists across `/reload` and restarts.

### 3. Lossless recall
Because the transcript is append-only, every compacted summary carries an archive card:
`[raw #start..#end archived — recall via compact_context({recall:[start,end]})]`.
The model can re-read exact raw lines/stack traces on demand — no re-running commands.

### 4. 15% soft budget + 3-turn grace (20% ceiling)
The `[m]` meter denominates against the **15% working budget** and counts down:
`ctx 160k/150k-bud (16% of 1M; curate in 2t)!` → after 3 uncurated turns ≥15% (or immediately at ≥20%) a `!=` **CURATE GATE** pauses non-curating tool calls until context is curated. A 0-extra-turn `codemode` prepend keeps the loop unblocked, and a 2-turn anti-deadlock escape hatch prevents livelock.

### 5. Byte-stable prompt section
A fixed ~105-token `<transcript>` section (identical every turn — TokenPilot) teaches the cache geometry, the 4 summary anchors, and lossless recall. All volatile landmarks live in the appended `[m]` tail message, never in the cached prefix.

---

## The `compact_context` tool

```ts
compact_context({
  // mutate: single span (pass [id,id] to trim one bulky toolResult in place)
  replaces?: [number, number],
  summary?: string,            // keep 4 anchors: paths/symbols · decisions · verified status · next step

  // mutate: batch multiple non-overlapping spans at one shared cache frontier
  edits?: Array<{ replaces: [number, number]; summary?: string }>,

  // read-only lossless recall of archived raw entries (does NOT mutate context / bypass a gate)
  recall?: [number, number],
  grep?: string,               // regex or substring filter (±1 context line, with L<n> line numbers)
  maxChars?: number,           // default 8000, max 32000
})
```

## The `[m]` meter

```
[m] t204 #621..633 ctx 68k/150k-bud (6.5% of 1M; curate in 2t)! (r65.3k u3.0k) tot 31.9M/294k $20.76 484.7m
     │     │        │              │                    │   │      │        │              │
     │     │        │              │                    │   │      │        └ cumulative cost └ wall-clock
     │     │        │              │                    │   │      └ cumulative tokens (in/out)
     │     │        │              │                    │   └ uncached prompt tokens rebuilt this turn (u)
     │     │        │              │                    └ cache-read tokens hit (r)
     │     │        │              └ grace countdown / gate state
     │     │        └ context tokens / 15% working budget (pct of full window)
     │     └ visible active entry-id span
     └ turn number
```

---

## Install

Registered as a git extension in `~/.pi/agent/settings.json`:

```json
{ "extensions": ["git:github.com/kanniep/pi-sawtooth"] }
```

Then:

```bash
pi update --extensions   # pull latest
/reload                  # apply in the current session
```

Reload **before** the current session crosses 15% so the two-regime planner is active at the next compaction.

## Live A/B evaluation (real provider billing)

End-to-end randomized paired-block experiments (`scripts/ab/`) measure causal cost per solved session on real provider billing with isolated `pi` processes and black-box outcome grading:

### Regime A — Short single-prompt worker tasks (`shape-marathon`, 40-module refactor, `gemini-4-carbon` 1M)
- **5 paired blocks at shipped 15% (`157k`) budget (`scripts/ab/results.jsonl`):** Agents offload bulk inspection/edits via `codemode` and finish in 6–9 turns at `~20–25k` peak context (<2.5% of window). `0` folds trigger; `sawtooth` is cost-neutral (`$0.210` vs `$0.202`, paired delta `+3.6%`, 95% CI `[-2.6%, +3.6%]`, `p = 0.67`, 100% solve). Forcing premature folds at 1.2% (`--soft-budget 0.012`) hurts cost by `+15.9%` because only ~3 turns remain after the cache break.

### Regime B — Long multi-milestone persistent sessions (`platform-evolution`, 22 milestones/session, `gemini-4-neon` `medium`)
Persistent `pi --mode rpc` sessions across 22 sequential FinTech gateway milestones (~90–105 turns, `~306k` uncompacted peak context, `builtin:codemode` enabled), graded via StaminaBench black-box contract checks + 3 M1–M3 chat-only ConPACT compliance charters audited on M15–M22:

| Arm (5 paired blocks = 110 milestones/arm) | Solve | Milestones | ConPACT Rules | Mean Cost | Mean Turns | Cache Hit | Peak Ctx | Folds | Re-reads | Summarizer $ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sawtooth` (head-snapshot aware)** | **100%** | **110/110** | **15/15** | **`$4.316`** | **93.8** | **94.34%** | **161.8k** | **1.8** | **1.0** | **`$0.000`** |
| `summary-only` (Pi native `compact` @ 15%) | 100% | 110/110 | 15/15 | `$5.283` | 102.0 | 93.70% | 166.6k | 2.0 | 1.6 | `$0.455`/run |
| `baseline-none` (uncompacted) | 100% | 110/110 | 15/15 | `$5.520` | 88.8 | 95.66% | 305.6k | 0.0 | 0.4 | `$0.000` |

- **`sawtooth` vs `baseline-none`:** **`-$1.204` (`-21.81%`)**, 95% cluster-bootstrap CI **`[-$1.705, -$0.847]`**, exact paired sign-flip **`p = 0.0313`** (`1/32`, won **5/5 blocks**, non-inferiority `OK`). Cuts `cacheRead` rent by `-44%` (`7.48M` vs `13.30M`) and cuts uncached `input` by `-24%` (`452k` vs `594k`) by halving exposure to probabilistic implicit-cache routing evictions.
- **`sawtooth` vs `summary-only` (same 15% trigger):** **`-$0.967` (`-18.31%`)**, 95% CI **`[-$1.664, -$0.551]`**, exact paired sign-flip **`p = 0.0313`** (won **5/5 blocks**), with `-8.0%` fewer turns (`93.8` vs `102.0`), `-37.5%` fewer file re-reads, and `$0` summarizer overhead (`summary-only` vs `baseline-none` is only `-4.28%`, 95% CI `[-$0.510, +$0.037]`, `p = 0.125`, non-significant).
- **Why head-snapshot batch discipline matters:** In an initial 4-arm pilot prior to head-snapshot detection, continuous sliding-window masking (`masking-only`) triggered 41 full-prefix cache wipes (`$13.360`, `+179.3%`) and 15 warm `[id,id]` tail-trims pushed `sawtooth` to `$7.763` (`+62.3%`, `74.4%` hit). Suppressing warm `[id,id]` trims reduced edits from `16 -> 1.8` batch folds and cost from `$7.763 -> $4.316`. Evidence: `scripts/ab/results-neon-5blocks.jsonl`.
- **Scope notes:** Live A/B evidence above was collected on Google Gemini's head-snapshot implicit cache (`gemini-4-neon` / `gemini-4-carbon`); LCP/breakpoint providers (Anthropic `cache_control`, OpenAI/Qwen prefix blocks) retain partial prefixes up to the edit offset as modeled in `scripts/sim.ts`. In `platform-evolution`, 4-anchor fold summaries retained sufficient detail without requiring `recall:[start,end]` calls (`recalls = 0`).

---

## Metrics & benchmarking

**Cross-session KPI report** — authoritative values from each session's `state.json`, decontaminated meter series (assistant records are never scanned; meters must advance consecutively), and fold accounting:

```bash
npm run report            # markdown table across all sessions (+ legacy store)
npm run report -- --json   # machine-readable
```

Columns: `turns/edits/rev` (state.json), `ctx` + `bud%` (context vs the 15% budget), `peak` (max ctx, % of window), `hit%` (lifetime cache-read share of input), `u/t` (recent avg uncached per turn), `folds/saved` (deduped `[m] edit` spans, est. chars saved), `$/t`, `gates` (CURATE GATE / hard-gate activations), `anomalies`.

**CADOC-style replay benchmark** — replays each recorded transcript through counterfactual policies on the identical message stream and prices every LLM call with the prefix-cache cost model (`0.1 * cached + 1.0 * uncached`):

```bash
npm run bench              # all sessions: full vs actual vs planner vs immediate vs threshold
npm run bench -- 01a27a5f  # one session
```

- `full` — never compact (Full Context baseline)
- `actual` — pi-sawtooth as it ran (patches applied at the next call after staging)
- `planner` — the two-regime planner itself: at each call over the 15% budget, run `planSurgicalCuration` on the replayed history and apply its suggested fold. `planner` vs `actual` isolates model-timing deviation from planner quality.
- `eager` — planner + below-gate opportunistic folds (>=7.5% of window, >=12k bulky tok — mirrors the extension's opportunistic nudge). `eager` vs `planner` quantifies below-gate compaction value.
- `immediate` — each patch applied at earliest eligibility (Yang et al.'s cache-thrash risk)
- `threshold` — pending patches applied only when context exceeds 64k tokens

The bench also prints the **top cache-bust calls** (uncached > 8k under `actual`) — the exact turns where a fold broke a large cached prefix, i.e. the events worth investigating for improvement.

`simU/realU` compares simulated uncached totals against the sum of real meter `u` values. Per-call prompt overhead (system sections, tool schemas, trailers) is auto-calibrated per session from that gap (clamped 0-5k tok/call; force a flat value with `BENCH_OVERHEAD_TOK`), so absolute numbers track reality while cross-policy comparisons stay fair — the same calibrated overhead prices every policy.

## Dev

```bash
npm install && npm run check   # typecheck + full test suite
```

Below-gate coaching: staged folds that fail the break-even law (R* > 15 turns, Yang et al. Eq. 2) are accepted but annotated with a `[m] advisory` pointing at the cheaper sawtooth alternative; from >=7.5% of window the meter appends an opportunistic `[m]` note when >=12k tokens of bulky outputs can fold cheaply (cached tokens still cost 0.1x each). Gate escalation: when a gate recovery left context >=12% and re-crossed within 6 turns, the CURATE GATE / OVER 15% nudge appends an `[m] escalation` demanding the full suggested sawtooth span instead of another minimal shave (gate-hugging re-crossing folds each bust suffix cache).

Tests cover the two-regime planner (Regime 1 vs Regime 2 selection, anti-early-head-nibble dominance, AgentFold rollup), the `[m]` meter, auto-snapping, `compact_context` (single/batch/in-place/shrink-guard/overlap), lossless `recall`, and the 3-turn grace + 20% ceiling gate (including recall-only bypass prevention and the anti-deadlock escape).

## License

MIT — © Xiyan Zhou (upstream fork origin) and the Microsoft FreeHand authors (original editable-transcript design).
