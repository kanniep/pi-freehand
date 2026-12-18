# A/B validation: from model-internal counterfactual to ground truth

The simulator's policy savings (-25%..-53%) are a **counterfactual** — unvalidatable by
replay because compaction changes what the agent sees, which changes what it does next.
This harness measures the **total causal effect** on **real provider billing**, with tasks
defined by **outcome** (hidden grader), not fixed turn count.

## Design (pre-registered)
- **Unit = session.** Never switch policy mid-session (contaminates KV cache + elongation).
- **Block = task x seed.** Every arm runs within each block on identical prompt + repo + seed.
- **Arm order randomized within block** (seeded) — controls wall-clock cache warmth / provider load.
- **Primary metric:** billed **cost per SOLVED task** (sum cost / #solved). Raw cost alone is
  invalid: a policy that saves money by failing tasks must lose.
- **Guardrail:** solve-rate **non-inferiority** vs baseline (McNemar exact, margin 2pp).
- **Inference:** paired within-block deltas, **cluster bootstrap over blocks** (the
  randomization unit), 95% CI + one-sided p(D>=0). Savings claim requires CI entirely < 0
  AND non-inferiority OK.

## Arms (isolated via `pi -ne` so the installed package never leaks into baseline)
| arm | extension | behavior |
|---|---|---|
| baseline-none | (none) | native pi default compaction only |
| masking-only | scripts/ab/arms/masking-only.ts | Tier-0 structural stubs via `context`; never folds |
| summary-only | scripts/ab/arms/summary-only.ts | threshold prose `ctx.compact()`; no masking |
| sawtooth | extensions/index.ts | full shipped opportunistic-v2 working memory |

Isolation flags: `-ne -nc -ns -np --no-themes --no-mcp -a --session-dir <store>`.
Built-in read/bash/edit/write tools remain. `--model`/`--thinking` pinned across arms.

## Run
```bash
npm run ab:dry                       # offline mock pipeline check (NO API spend)
npm run ab -- --seeds 3              # LIVE: baseline-none vs sawtooth, all tasks, 3 seeds
npm run ab -- --arms baseline-none,masking-only,summary-only,sawtooth --seeds 5
npm run ab -- --fork <sid8> --seeds 2   # real-prefix matched blocks (fork a recorded session)
npm run ab:analyze -- --in scripts/ab/results.jsonl
```
Flags: `--model` (default gemini-4-neon / $PI_AB_MODEL), `--thinking` (default medium),
`--tasks all|long|id,id` (default `platform-evolution`), `--timeout` sec/run (default 2400),
`--concurrency` (parallel blocks while keeping arms sequential & randomized within each block; default 1),
`--summary-ratio` (default 0.15), `--milestone-gap-sec` + `--gap-every` (optional inter-milestone idle delay),
`--soft-budget` (default 0.15), `--keep` (retain task dirs), `--out`, `--no-analyze`.

Each run appends one RunResult to results.jsonl and saves raw events to runs/<block>/<arm>.jsonl.

## Context-window sizing (CRITICAL)
The soft budget is 0.15 x contextWindow. Default gemini-4-carbon has a **1M window** =>
~157k tokens before any policy folds. The long tasks are sized to ingest >157k tokens
(fee-migration: 40 modules the agent must read+edit; duration-triage: a ~660k-char log
read in full + 12 modules). On a smaller-window model the same tasks cross even sooner.
If you shrink the tasks or pick a huge window without scaling fuel, the run is NULL
(no compaction triggers, all arms identical).

## Budget warning
Carbon 1M + >157k-token tasks => each live block ingests ~160k+ tokens across many turns.
Expect ~$1-3 per block; 30 blocks x 2 arms ~ $60-180. Pilot ONE block first (--seeds 1
--tasks fee-migration) to measure real per-block cost before committing to a full run.

## Live pilot findings (gemini-4-carbon, 1M window)
**Definitive multi-seed result (5 blocks, shipped 15% budget, shape-marathon):**
sawtooth mean $0.210 vs baseline $0.202; paired delta **+3.6%, 95% CI [-2.6%, +3.6%]** (spans 0),
p(D>=0)=0.67; solve rate 100% both arms (non-inferiority OK). **No statistically significant cost
effect** -- sawtooth is cost-neutral on realistic carbon tasks. Evidence: scripts/ab/results.jsonl.

Three single-block pilots on shape-marathon (40-module signature migration, ~195k tok fuel):
- **Shipped 15% budget (157k):** agent peaks ~20-25k via selective reads + codemode offloading.
  0 compaction events; sawtooth inert; cost delta +/-5% (noise). The budget is never reached.
- **Forced 1.2% budget (--soft-budget 0.012 = 12.6k):** sawtooth folds (1 compact_context call),
  cache hit drops 74%->44%, cost **+16%** vs baseline. Folding a SMALL cached prefix breaks cache
  reuse (cacheRead is 0.075x) and forces re-fetch at full input price => net negative.

**Conclusion:** sawtooth savings are regime-specific. They require accumulated context large enough
that retention cache-read cost exceeds fold+refetch cost (the sim's synthetic 240-turn regime).
Real agents on 1M windows keep context lean (~20-25k) and never reach that regime on typical tasks,
so the sim's large savings are NOT reproduced live. The harness measures this faithfully (real billing).

`--soft-budget B` scales soft/post-prune/hard-gate ratios proportionally (default 0.15 unchanged).
Note: sawtooth folds via the compact_context TOOL, not pi native compaction (compaction_end stays 0).

## Multi-milestone persistent RPC benchmark (`platform-evolution`, gemini-4-neon medium)
To reach the genuine >157k-token multi-hour engineering regime with `builtin:codemode` enabled,
`platform-evolution` drives a single persistent `pi --mode rpc` session across **22 sequential
milestones** (~90-120 turns, ~297k uncompacted peak context), materializing ~31KB of prose spec +
staging replay incident dossiers just-in-time per milestone (`beforePrompt`), grading via
StaminaBench black-box contract checks (`./src/gateway.js`), and auditing 3 M1-M3 chat-only
ConPACT standing compliance charters on M15-M22 endpoints + repository hygiene.

**4-arm live pilot (`scripts/ab/results-neon-pilot.jsonl`, gemini-4-neon, thinking=medium, 1 block):**
| arm | solved | ms | charters | cost | input$ | cacheRead$ | output$ | summ$ | turns | hit% | peakK | folds | reReads |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-none | 100% | 22/22 | 3/3 | **$4.783** | $1.169 | $2.006 | $1.608 | $0.000 | 91 | 97.2% | 296.6k | 0 | 0 |
| summary-only (15%) | 100% | 22/22 | 3/3 | **$5.685** (+18.9%) | $2.139 | $1.256 | $1.839 | $0.452 | 102 | 92.2% | 171.2k | 2 | 2 |
| sawtooth (shipped v2) | 100% | 22/22 | 3/3 | **$7.763** (+62.3%) | $5.132 | $0.744 | $1.886 | $0.000 | **89** | 74.4% | **139.6k** | 16 | 1 |
| masking-only (k=2) | 100% | 22/22 | 3/3 | **$13.360** (+179.3%) | $10.788 | $0.799 | $1.773 | $0.000 | 120 | 59.7% | 144.8k | 0 | 2 |

Key empirical discoveries on live Gemini implicit KV caching (20:1 `input:cacheRead`):
1. **Head-snapshot implicit KV invalidation:** Unlike LCP/radix simulator assumptions, ANY historical
   message edit behind the current prompt head on Gemini wipes `cacheRead` back to static
   `system + tools` (~2.2k-3.0k tokens). Continuous sliding-window masking (`masking-only`) triggers
   41 full-prefix wipes ($9.35 wipe penalty => +179% cost).
2. **Threshold LLM summary tax (`summary-only`):** Saves $0.75 in `cacheRead`, but pays $0.452 in
   summarizer LLM calls + $0.839 in cache-wipe refetch + $0.231 in post-compaction turn elongation
   (91 -> 102 turns, +12.1%, 2 file re-reads — reproducing TUM Complexity Trap live) => +18.9% net cost.
3. **Sawtooth batch fold vs `[id,id]` tail-trim bug:** `sawtooth` achieved the lowest turn count (89,
   zero turn elongation), lowest peak context (139.6k), $0 summarizer cost, and largest `cacheRead`
   savings (-$1.262). Its single batch sawtooth fold (`[0,95]`: 139.6k -> 34.6k) cost only $0.104 to
   re-prefill and broke even in <7 calls — **but** 15 single-entry `[id,id]` tail-trims (recommended
   under the false assumption that tail edits keep the prefix cached on Gemini) caused 15 full-prefix
   cache wipes ($3.814 wasted penalty).

### 5-block x 3-arm confirmation after head-snapshot implicit-cache patch (`scripts/ab/results-neon-5blocks.jsonl`)
Patching `extensions/index.ts` (`isHeadSnapshotCacheModel` + runtime `observedHeadSnapshotCache` auto-detection)
suppresses warm below-budget opportunistic nags and forces Regime 2 full-prefix `sawtooth-fold` `[0, hotTailCutoff]`
on head-snapshot implicit caches while keeping the system prompt byte-static (`0` prompt mutations).

Across **5 paired randomized blocks** (15 sessions = **330 graded milestones**, `gemini-4-neon`, `thinking=medium`):
| arm | n | solved | ms% | rules% | mean$ | $/solved | turns | hit% | peakK | folds | recalls | reReads | summ$ (5 runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **sawtooth (patched)** | **5** | **5/5 (100%)** | **100%** | **100%** | **$4.316** | **$4.316** | **93.8** | **94.34%** | **161.8k** | **1.8** | **0** | **1.0** | **$0.000** |
| summary-only (15%) | 5 | 5/5 (100%) | 100% | 100% | $5.283 | $5.283 | 102.0 | 93.70% | 166.6k | 2.0 | 0 | 1.6 | $2.274 |
| baseline-none | 5 | 5/5 (100%) | 100% | 100% | $5.520 | $5.520 | 88.8 | 95.66% | 305.6k | 0.0 | 0 | 0.4 | $0.000 |

Paired cluster bootstrap (10,000 resamples over blocks, non-inferiority margin 2pp):
- **`sawtooth` vs `baseline-none`:** **meanD$ = -$1.204 (-21.81%)**, 95% CI **[-$1.705, -$0.847]**, **p(D>=0) = 0**, `nonInf = OK` (won **5/5** blocks: `[-$1.104, -$1.017, -$0.704, -$1.052, -$2.141]`).
- **`sawtooth` vs `summary-only`:** **meanD$ = -$0.967 (-18.31%)**, 95% CI **[-$1.664, -$0.551]**, **p(D>=0) = 0**, `nonInf = OK` (won **5/5** blocks: `[-$0.602, -$0.577, -$0.826, -$0.499, -$2.332]`), with -8.0% fewer turns and $0 summarizer tax.
- **`summary-only` vs `baseline-none`:** meanD$ = -$0.236 (-4.28%), 95% CI [-$0.510, +$0.037], p(D>=0) = 0.08 (not statistically significant).

Reproduce analysis: `npm run ab:analyze -- --in scripts/ab/results-neon-5blocks.jsonl`.

## Power
Sim predicts ~25% savings; paired SD ~30% of mean => ~12-15 blocks minimum for 80% power
at alpha=0.05. Use **30+ blocks** for tight CIs and per-scenario subgroups.

## Validity threats (control before claiming)
1. **Benchmark representativeness** — savings generalize only to the sampled task distribution.
2. **Wall-clock cache confound** — inherent; mitigated by order randomization + replicates.
3. **Observer overhead** — extension meter computation; measured, should be negligible.
4. **Provider drift** — pin model version + thinking; log retries/503s consistently across arms.

---

## Cross-provider pilot: Alibaba Qwen4-Max (LCP cache geometry, `scripts/ab/results-qwen-pilot.jsonl`)

1 paired block × 3 arms on `alibaba-maas/qwen4-max` (`thinking=medium`, same 22-milestone `platform-evolution` protocol; per-session timeout raised to 4800s — Qwen paces ~2.5 min/milestone):

| Arm | Solved | Milestones | Charters | Cost | Turns | Hit | Peak | Folds | Summ$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sawtooth`** | **100%** | **22/22** | **3/3** | **`$2.697`** | **141** | `93.1%` | `108k` | 6 | `$0.000` |
| `summary-only` | **0%** *(charter fail)* | 22/22 | **2/3** | `$4.249` | 185 | `96.0%` | `177k` | 4 | `$0.428` |
| `baseline-none` | 100% | 22/22 | 3/3 | `$5.708` | 151 | `98.7%` | `562k` | 0 | `$0.000` |

- **`sawtooth` vs `baseline-none`: `-52.75%`** (`-$3.011`) — larger than Gemini's `-21.81%`: Qwen's uncompacted baseline grew to `562k` tokens (151 turns) paying `$0.075/M` cache rent on the whole mass, while sawtooth capped peak at `108k`.
- **LCP geometry confirmed live:** 6 sawtooth folds kept `93.1%` cache hit (edits only rebuild the suffix after the edit point — no head-snapshot full wipes).
- **`summary-only` dropped a standing rule (ConPACT F2):** passed all 22 milestones but violated the SC2 Sandbox/Schema charter injected in M1-M3 — the external summarizer lost the rule during native compaction. `sawtooth`'s 4-anchor handoff summaries retained all 3 charters.
- n=1 block: directional evidence only (exact sign-flip p needs 5 paired blocks).

## Fidelity loop
Run the SAME task instances through sim and live; measure sim error on the counterfactual
itself, then recalibrate STUB_RECALL_NEED_PROB / PROSE_RETAIN_* from assumed priors to measured.
