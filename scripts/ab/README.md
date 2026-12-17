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

## Arms (isolated via \`pi -ne\` so the installed package never leaks into baseline)
| arm | extension | behavior |
|---|---|---|
| baseline-none | (none) | native pi default compaction only |
| masking-only | scripts/ab/arms/masking-only.ts | Tier-0 structural stubs via \`context\`; never folds |
| summary-only | scripts/ab/arms/summary-only.ts | threshold prose \`ctx.compact()\`; no masking |
| sawtooth | extensions/index.ts | full shipped opportunistic-v2 working memory |

Isolation flags: \`-ne -nc -ns -np --no-themes --no-mcp -a --session-dir <store>\`.
Built-in read/bash/edit/write tools remain. \`--model\`/\`--thinking\` pinned across arms.

## Run
\`\`\`bash
npm run ab:dry                       # offline mock pipeline check (NO API spend)
npm run ab -- --seeds 3              # LIVE: baseline-none vs sawtooth, all tasks, 3 seeds
npm run ab -- --arms baseline-none,masking-only,summary-only,sawtooth --seeds 5
npm run ab -- --fork <sid8> --seeds 2   # real-prefix matched blocks (fork a recorded session)
npm run ab:analyze -- --in scripts/ab/results.jsonl
\`\`\`
Flags: \`--model\` (default gemini-4-carbon / \$PI_AB_MODEL), \`--thinking\` (default low),
\`--tasks all|id,id\`, \`--timeout\` sec/run, \`--keep\` (retain task dirs), \`--out\`, \`--no-analyze\`.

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
Expect ~\$1-3 per block; 30 blocks x 2 arms ~ \$60-180. Pilot ONE block first (--seeds 1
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

\`--soft-budget B\` scales soft/post-prune/hard-gate ratios proportionally (default 0.15 unchanged).
Note: sawtooth folds via the compact_context TOOL, not pi native compaction (compaction_end stays 0).

## Power
Sim predicts ~25% savings; paired SD ~30% of mean => ~12-15 blocks minimum for 80% power
at alpha=0.05. Use **30+ blocks** for tight CIs and per-scenario subgroups.

## Validity threats (control before claiming)
1. **Benchmark representativeness** — savings generalize only to the sampled task distribution.
2. **Wall-clock cache confound** — inherent; mitigated by order randomization + replicates.
3. **Observer overhead** — extension meter computation; measured, should be negligible.
4. **Provider drift** — pin model version + thinking; log retries/503s consistently across arms.

## Fidelity loop
Run the SAME task instances through sim and live; measure sim error on the counterfactual
itself, then recalibrate STUB_RECALL_NEED_PROB / PROSE_RETAIN_* from assumed priors to measured.
