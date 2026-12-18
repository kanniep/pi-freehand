# pi-sawtooth — Technical Architecture, Cache Economics & Benchmark Specification

Companion deep-dive to **[README.md](./README.md)** (overview) and **[RESEARCH.md](./RESEARCH.md)** (2023–2026 literature synthesis). This document specifies the formal prefix-cache cost model, native Pi 1.10 DAG session bridge, two-regime curation planner, sunk-cost guards, and full empirical evaluation (live provider-billed A/B experiments + digital-twin & hindcast validation).

---

## 1. Formal Prefix-Cache Economics

### 1.1 Per-Call Billing Law & Effective Cache Discount

Let an agent turn submit prompt token sequence $P_t$ of length $S_t = S_{\text{cached},t} + S_{\text{uncached},t}$ and generate $O_t$ output/thinking tokens. Provider billing per call is:

$$\text{Cost}_t = w_{\text{read}} \cdot S_{\text{cached},t} + w_{\text{write}} \cdot S_{\text{uncached},t} + w_{\text{out}} \cdot O_t$$

where:
- **Implicit prefix caches** (Google Gemini, OpenAI, Qwen implicit): $w_{\text{write}} = w_{\text{input}}$ (no explicit write surcharge; e.g., `gemini-4-neon` bills $w_{\text{input}} = \$3.00/\text{M}$, $w_{\text{read}} = \$0.15/\text{M}$, $w_{\text{out}} = \$15.00/\text{M}$).
- **Explicit breakpoint caches** (Anthropic `cache_control`, Bedrock, Qwen explicit): $w_{\text{write}} = 1.25 \cdot w_{\text{input}}$.

`computeEffectiveCacheDiscount(model)` (`extensions/index.ts`) derives the exact unitless cache-read discount ratio $c \in (0, 1]$ and rebuild penalty factor $\rho$ directly from live model pricing metadata:

$$c = \frac{w_{\text{read}}}{w_{\text{bust}}}, \qquad w_{\text{bust}} = \max(w_{\text{input}}, w_{\text{write}}), \qquad \rho = \frac{1 - c}{c}$$

| Model Family | $w_{\text{input}}$ | $w_{\text{write}}$ | $w_{\text{read}}$ | Effective Discount $c$ | Penalty Factor $\rho = (1-c)/c$ |
|---|---:|---:|---:|---:|---:|
| Google Gemini 4 (`neon` / `carbon`) | `$3.00` / `$4.00` | `$0` *(implicit)* | `$0.15` / `$0.20` | **`0.050`** *(20:1)* | **`19.0×`** |
| Anthropic Claude Sonnet 4.5 | `$3.00` | `$3.75` *(1.25×)* | `$0.30` | **`0.080`** *(12.5:1)* | **`11.5×`** |
| Qwen4-Max *(explicit write)* | `$1.50` | `$1.875` *(1.25×)* | `$0.075` | **`0.040`** *(25:1)* | **`24.0×`** |
| GLM-5.3 | `$1.40` | `$0` *(implicit)* | `$0.26` | **`0.186`** *(5.4:1)* | **`4.38×`** |

### 1.2 Two Distinct Provider Cache Geometries: LCP vs. Head-Snapshot

Suppose a transcript mutation at turn $t$ modifies or deletes entries starting at token offset $S_{\text{prefix}}$ (after static `system + tools` overhead $S_{\text{sys}}$), freeing $B_{\text{net}} > 0$ net tokens and leaving $S_{\text{tail}}$ surviving dynamic tokens after the edit point (total surviving dynamic tokens $S_{\text{dyn,after}} = (S_{\text{prefix}} - S_{\text{sys}}) + S_{\text{tail}}$).

Live provider-invoice auditing revealed two fundamentally different invalidation operators:

1. **Longest-Common-Prefix (LCP) / Block-Chained Caches** *(Anthropic breakpoints, OpenAI 128-token prefix blocks, Qwen)*:
   The cache retains everything up to the 128-token block boundary preceding the first mutated byte:
   $$S_{\text{cached},t+1}^{\text{LCP}} \approx S_{\text{prefix}}, \qquad S_{\text{rebuild}}^{\text{LCP}} = S_{\text{tail}}$$
   Near-tail surgical edits ($S_{\text{tail}} \ll S_{\text{prefix}}$) pay only a small suffix rebuild $S_{\text{tail}}$.

2. **Head-Snapshot Implicit Caches** *(Google Gemini / Vertex / Gemini CLI, including OpenRouter & LiteLLM proxies serving Gemini IDs)*:
   Implicit cache lookup matches strict extensions of the previous turn's full prompt snapshot. **Any** mutation behind the previous prompt head fails snapshot extension and collapses `cacheRead` back to static `system + tools`:
   $$S_{\text{cached},t+1}^{\text{HS}} \approx S_{\text{sys}}, \qquad S_{\text{rebuild}}^{\text{HS}} = S_{\text{dyn,after}} = (S_{\text{prefix}} - S_{\text{sys}}) + S_{\text{tail}}$$
   Consequently, a near-tail `[id, id]` single-entry trim freeing $B_{\text{net}} = 8\text{k}$ inside a $140\text{k}$ prompt forces an uncached rebuild of $S_{\text{rebuild}}^{\text{HS}} \approx 130\text{k}$ tokens ($R^* = \frac{19 \times 130\text{k}}{8\text{k}} \approx 309\text{ turns}$), guaranteeing a severe net loss.

### 1.3 Break-Even Horizon (Yang et al. Eq. 2 Generalized)

An edit freeing $B_{\text{net}}$ tokens with geometry-specific rebuild mass $S_{\text{rebuild}} \in \{S_{\text{tail}}, S_{\text{dyn,after}}\}$ pays a one-time rebuild premium $(1 - c)\cdot S_{\text{rebuild}}$ (in uncached-token equivalents) and saves $c \cdot B_{\text{net}}$ per subsequent warm turn. The minimum remaining warm turns $R^*$ required to break even is:

$$R^* = \frac{(1 - c)\cdot S_{\text{rebuild}}}{c \cdot B_{\text{net}}} = \rho \cdot \frac{S_{\text{rebuild}}}{B_{\text{net}}}$$

### 1.4 Why Single-Turn Cache Misses Are Sunk Costs

`turn_end(t)` executes **after** turn $t$'s LLM prefill has already completed:
- If turn $t$ experienced a cold miss (e.g., >5-minute user idle TTL expiry or `model_select` switch), turn $t$ **already paid** $1.0\times$ input price to re-prime the full prefix $S_t$ into the provider's KV cache.
- Entering turn $t+1$, the cache is **warm again**. Setting $\rho = 0$ ("free fold") after a single cold miss commits a **sunk-cost fallacy**: folding a small $B_{\text{net}} = 15\text{k}$ prefix with a large active Hot Tail $S_{\text{rebuild}} = 72\text{k}$ ($R^* = 91\text{ turns}$) immediately busts the newly re-primed $72\text{k}$ suffix on turn $t+2$.
- **Implemented rule (`evaluateTurnEndStatus`):**
  - $\rho = 0$ (`coldCache = true`) triggers **only** when `consecutiveColdMissTurns >= 2` on $\ge 40\text{k}$-token prompts without intervening edits — proving prefix caching is genuinely inactive/disabled on the backend ($c_{\text{eff}} = 1$).
  - On head-snapshot models, a single genuine natural cold miss (`turnWasUncached && !justSwitchedModel`) unlocks a below-budget opportunistic evaluation **using the true forward-looking $\rho$** (requiring $R^* \le 15\text{t}$ and $\ge 12\text{k}$ bulky tokens), capturing multi-pause interactive human-session savings while rejecting high-tail sunk-cost traps.

---

## 2. System Architecture

### 2.1 Dual-Backend Storage: Native Pi 1.10 DAG Bridge (`v2`) + Append-Only Fallback (`v1`)

`extensions/index.ts` detects Pi's native v2 `SessionManager` mutation capabilities at runtime (`supportsNativeMutableSession`) and selects `NativeSessionBridge` (`extensions/session-bridge.ts`), falling back to `TranscriptManager` (`extensions/transcript.ts`) only on pre-1.10 harnesses:

| Capability | Native v2 `NativeSessionBridge` (Pi `>= 1.10.0`) | Legacy v1 `TranscriptManager` |
|---|---|---|
| **Storage backing** | Pi's own append-only session JSONL DAG (`SessionEntry[]`) | Sidecar `<sessionDir>/transcript.jsonl` + `state.json` |
| **In-place `[id,id]` masking** | Native `ContextEditEntryDraft` (`type: "context_edit"`, `targetId`) | Range replacement record in `transcript.jsonl` |
| **Prefix `[0, cut]` sawtooth fold** | Native `CompactionEntryDraft` (`type: "compaction"`, `firstKeptEntryId`) | Range replacement `[0, cut]` in `transcript.jsonl` |
| **Mid-prefix `[a, b]` fold ($a > 0$)** | First entry replaced with summary + `a+1..b` dropped (`replacement: null`) | Range replacement `[a, b]` in `transcript.jsonl` |
| **Commit atomicity** | Staged during tool execution; emitted atomically in `turn_end` return drafts (discarded automatically if `stopReason === "error"` or `"aborted"`) | Staged in memory; committed in `turn_end` with 1-turn `revertToLastGood` rollback on provider rejection |
| **`/tree` branch isolation** | 100% native via `SessionManager.getBranch()` leaf lineage | Resets from active branch messages on `session_tree` |
| **Metadata persistence** | Zero-prompt-token `custom` entries: `sawtooth-edit` & `sawtooth-pins` (`recallCounts` + `headSnapshotCache`) | `state.json` |

### 2.2 Proxy-Aware & Runtime-Persisted Head-Snapshot Detection

`useHeadSnapshotCache(model)` combines three layers so batch-only discipline holds across direct APIs, OpenAI-compatible proxy gateways, and `/reload`:
1. **Static metadata (`isHeadSnapshotCacheModel`):** `provider.startsWith("google") || api.startsWith("google") || id.includes("gemini")` (covers direct Google GenAI, Vertex, Gemini CLI, OpenRouter `google/gemini-*`, and LiteLLM proxies).
2. **Runtime post-edit telemetry probe:** Whenever a staged edit preserves `stagedPreservedPrefixToks >= 15_000` tokens before the edit offset, the next turn checks whether `cacheRead < 0.25 * checkPostEditCacheToks`. A collapse immediately flips `observedHeadSnapshotCache = true`.
3. **Branch-persisted state:** `NativeSessionBridge.markObservedHeadSnapshotCache()` writes `{ headSnapshotCache: true }` into the `sawtooth-pins` custom session entry on `turn_end`, hydrating automatically in `syncFromSession()` across `/reload`, process restarts, and `/tree` jumps.

### 2.3 Two-Regime Cache-Optimal Planner (`planSurgicalCuration`)

Given active entries $E$, target token reduction $\Delta_{\text{excess}} = \max(4\text{k}, S_{\text{ctx}} - 0.11 \cdot W)$, penalty factor $\rho$, and `headSnapshotCache`:

1. **Hot-Tail Safety Invariant (`computeSafeCutoffIndex`):**
   Locks at least `MIN_PROTECTED_TAIL = 3` trailing entries (and walks backward across any `assistant(toolCall) -> toolResult` boundary, plus any in-flight trailing assistant tool-call message during mid-turn execution) so active tool-call pairs are never orphaned or mutated.
2. **TokenPilot Recall Pinning:**
   Entries recalled $\ge 2\times$ via `compact_context({ recall })` carry `pinned = true` (persisted in `sawtooth-pins`) and are excluded from Tier-0 outlier eviction; sawtooth span suggestions advance past pinned entries when feasible.
3. **Regime 1 — `tail-surgical` *(evaluated only when `!headSnapshotCache`)*:**
   - Candidates: unpinned `toolResult` outliers outside the Hot Tail with $S_e \ge 3{,}000$ tokens (scored by $\text{score}(e) = \frac{S_e}{1 + S_{\text{after}}(e) / 8{,}000}$), plus the single latest completed subtask near the tail.
   - Once the earliest cut anchor $i_0$ in a batch ($\le 3$ outliers) is chosen, any later bulky `toolResult` $j > i_0$ outside the Hot Tail is swept into the same `edits: [...]` batch at **zero extra cache break** (CADOC EOQ batching).
   - **Selection gates (all must pass):**
     - Preserved cached prefix $\frac{S_{\text{before}}(i_0)}{S_{\text{total}}} \ge 0.55$ (`MIN_PRESERVED_PREFIX_RATIO`)
     - Rebuilt dynamic suffix $S_{\text{after}}(i_0) \le 38{,}000$ tokens (`MAX_TAIL_SURGICAL_SUFFIX_TOKENS`)
     - Net freed tokens $B_{\text{net}} \ge 0.80 \cdot \Delta_{\text{excess}}$ (or single outlier $\ge 10\text{k}$)
     - Break-even horizon $R^* \le 15$ turns (`MAX_TAIL_SURGICAL_BREAKEVEN_TURNS`)
4. **Regime 2 — `sawtooth-fold` *(default whenever Regime 1 fails or `headSnapshotCache === true`)*:**
   - Partitions entries before `safeCutoff` into user-turn subtask chunks.
   - **AgentFold multi-scale summary preservation:** Leading already-condensed summary blocks totaling $< 12{,}000$ tokens (`MAX_CACHED_SUMMARY_PREFIX_TOKENS`, $< 3$ consecutive summaries) stay untouched at the head so previously cached summaries are not gratuitously re-summarized; once leading summaries exceed $12\text{k}$ (or $\ge 3$ accumulate), `foldStart` resets to entry `0` to consolidate them into one clean block.
   - Emits `{ replaces: [foldStartId, hotTailEndId], summary: "..." }`, folding **all** completed prefix work up to `hotTailCutoff` at a single shared cache frontier.

### 2.4 Tier-0 Deterministic Structural Stubs (`extensions/structural-stub.ts`)

When `compact_context` masks a single `[id, id]` `toolResult` with `summary` omitted, `buildStructuralStub()` deterministically extracts high-value anchors in $< 1\text{ ms}$ ($le 900$ chars, 0 LLM tokens):
- **JSON payloads:** Top-level keys, array lengths, and scalar status/count fields.
- **Unified `git diff`:** Changed file paths and `@@` hunk headers with `+added/-removed` line counts.
- **Test / build logs:** Exit/summary lines plus first `FAIL` / `Error:` / assertion diagnostics and file:line pointers.
- Every stub and fold summary appends a lossless archive pointer: `[raw #start..#end archived — recall via compact_context({recall:[start,end]})]`.

### 2.5 Budget Schedule, Coaching & Anti-Deadlock Gate

- **Soft budget:** `SOFT_BUDGET_RATIO = 0.15` (15% of window; e.g., `157k` on 1.05M models, `30k` on 200k models). Overridable for controlled experiments via `PI_AB_SOFT_BUDGET`, which scales `TARGET_POST_PRUNE_RATIO` (`11%`), `HARD_GATE_RATIO` (`20%`), and all dynamic prompt/meter `%` labels proportionally.
- **Grace & ceiling:** Crossing 15% sets `!` on `[m]` and starts a `3`-turn countdown (`OVER_BUDGET_GRACE_TURNS = 3`). Reaching 3 uncurated turns $\ge 15\%$ or hitting the `20%` ceiling (`HARD_GATE_RATIO`) activates `CURATE GATE` (`!!`), blocking non-curating `tool_call`s with an exact `await tools.compact_context(...)` prepend instruction (0 extra turns when prepended inside `codemode`).
- **Safety valves:**
  - Read-only `recall` calls do **not** clear `stagedThisTurn` and cannot bypass an active `CURATE GATE`.
  - On `model_select` downsize (e.g., `1M -> 200k`), 1 turn of grace is granted so the model sees the updated `[m]` meter and `suggestedCallArg` before any gate blocks.
  - `MAX_CONSECUTIVE_BLOCKED_TURNS = 2` grants a 1-turn escape hatch if a model fails to curate twice consecutively, preventing livelock.
  - **Gate-hugging escalation:** If a minimal shave left context $\ge 12\%$ and re-crossed $15\%$ within 6 turns, `[m] escalation` demands folding the full suggested sawtooth span.

### 2.6 Byte-Stable System Prompt Contract

`buildTranscriptSection(transcriptPath)` appends a **fixed, ~105-token byte-identical** `<transcript>` block on `before_agent_start`. Zero per-turn counters, landmarks, or volatile IDs ever enter the system prompt (TokenPilot prefix stability); all dynamic telemetry rides exclusively in the trailing `[m]` note appended to the turn's final `toolResult` (or coalesced onto the next user turn when a turn had no tool calls).

---

## 3. Empirical Evaluation

### 3.1 Live Provider-Billed Paired A/B Harness (`scripts/ab/`)

- **Design:** Randomized paired blocks (`task × blockSeed`). Every arm inside a block runs against an identical freshly materialized git workspace in an isolated `pi` child process with real provider API billing captured from raw JSONL stream events (`aggregateEvents` sums main assistant calls + any native `compaction_end` summarizer bills).
- **Statistical inference (`scripts/ab/analyze.ts`):**
  - Paired block deltas $\Delta_b = C_{\text{arm},b} - C_{\text{base},b}$.
  - **95% confidence intervals:** Cluster bootstrap over paired blocks ($B = 10{,}000$).
  - **Hypothesis test ($H_0: \mathbb{E}[\Delta] \ge 0$ vs. $H_1: \mathbb{E}[\Delta] < 0$):** Exact $2^N$ paired sign-flip permutation test (`exactSignFlipPOneSided`, enumerating all $2^N$ sign vectors for $N \le 16$ and Phipson–Smyth Monte Carlo $(k+1)/(B+1)$ for $N > 16$). At $N = 5$ blocks, winning 5/5 blocks yields the exact minimum $p = 1/32 = 0.0313$.
  - **Non-inferiority guard:** Solve rate must remain within `marginPp = 2.0` percentage points of baseline.

### 3.2 Regime A — Short Single-Prompt Worker Tasks (`shape-marathon`, `gemini-4-carbon` 1.05M)

40-module signature refactor (`computeFee(amount, rate) -> computeFee({ amount, rate })` across non-grep-able call sites, ~195k tokens of raw workspace fuel):
- **5 paired blocks at shipped 15% (`157k`) budget (`scripts/ab/results.jsonl`):** With `builtin:codemode` enabled, agents batch inspection/edits inside scripts and finish in **6–9 turns** at **`20–25k` peak context** (<2.5% of window). `0` folds fire; `sawtooth` is cost-neutral (`$0.210` vs `$0.202`, paired delta `+3.6%`, `p = 0.969`, **100% solve** both arms).
- **Forced early-fold negative control (`--soft-budget 0.012` = `12.6k`):** Forcing a fold 3 turns before task completion increased cost by **`+15.9%`** (`$0.195` vs `$0.169`, cache hit dropping `73.7% -> 44.2%`), directly confirming Yang et al.'s $R^*$ break-even law on live billing.

### 3.3 Regime B — Long Multi-Milestone Persistent Sessions (`platform-evolution`, `gemini-4-neon` `medium`)

Persistent `pi --mode rpc` sessions across **22 sequential FinTech gateway milestones** (`./src/gateway.js`, ~30KB/milestone prose specs & incident dossiers materialized just-in-time via `beforePrompt` so agents cannot read ahead, `builtin:codemode` enabled):
- **StaminaBench black-box contract grading:** Audits all 22 milestone behavioral contracts via public facade methods only.
- **ConPACT standing-rule retention audit:** Milestones 1–3 inject **3 chat-only standing compliance charters** (never repeated in M4–M22 prompts; writing notes/cheat files in workspace fails a repo-hygiene grader) audited behaviorally on M15–M22 endpoints.

#### Pilot Ablation (1 Paired Block across 4 Arms — Pre-Head-Snapshot Patch, `scripts/ab/results-neon-pilot.jsonl`)

| Arm (Pre-Head-Snapshot Pilot) | Solve | Milestones | Charters | Total USD | Turns | Cache Hit | Peak Ctx | Edits / Folds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline-none` *(uncompacted)* | 100% | 22/22 | 3/3 | `$4.783` | 91 | `97.2%` | `299.1k` | 0 |
| `summary-only` *(Pi native `compact` @ 15%)* | 100% | 22/22 | 3/3 | `$5.685` | 102 | `92.2%` | `169.3k` | 2 *(`$0.45` summ)* |
| `sawtooth` *(pre-patch: allowed 15 warm `[id,id]` trims)* | 100% | 22/22 | 3/3 | `$7.763` | 89 | `74.4%` | `145.2k` | 16 *(15 `[id,id]`)* |
| `masking-only` *(sliding-window toolResult masking)* | 100% | 22/22 | 3/3 | `$13.360` | 120 | `59.7%` | `84.1k` | 41 wipes |

This pilot uncovered Gemini's **head-snapshot cache geometry**: every `[id,id]` mask behind the prompt head collapsed `cacheRead` to ~3k static system tokens.

#### Main Confirmation Experiment (5 Paired Blocks × 3 Arms = 15 Live Sessions / 330 Milestones, `scripts/ab/results-neon-5blocks.jsonl`)

| Arm (5 Blocks = 110 Milestones/Arm) | Solve | Milestones | ConPACT Rules | Mean USD | Mean Turns | Cache Hit | Peak Ctx | Folds | Re-reads | Summarizer USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sawtooth` *(head-snapshot aware @ 15%)*** | **100%** | **110/110** | **15/15** | **`$4.316`** | **93.8** | **`94.34%`** | **`161.8k`** | **1.8** | **1.0** | **`$0.000`** |
| `summary-only` *(Pi native `compact` @ 15%)* | 100% | 110/110 | 15/15 | `$5.283` | 102.0 | `93.70%` | `166.6k` | 2.0 | 1.6 | `$0.455`/run |
| `summary-only` *(@ 20% = `210k`, calibrated est.)* | — | — | — | `~$5.15` | ~94.5 | ~94.5% | ~212k | 1.0 | — | `~$0.24`/run |
| `baseline-none` *(no compaction)* | 100% | 110/110 | 15/15 | `$5.520` | 88.8 | `95.66%` | `305.6k` | 0.0 | 0.4 | `$0.000` |

**Paired Block Statistics:**
- **`sawtooth` vs. `baseline-none`:** **`-$1.204` (`-21.81%`)**, 95% CI **`[-$1.705, -$0.847]`**, exact paired sign-flip **`p = 0.0313`** (won **5/5 blocks**, non-inferiority `OK`). Cuts `cacheRead` volume by `-43.8%` (`7.48M` vs. `13.30M` tok/run) and uncached `input` by `-23.9%` (`452k` vs. `594k` tok/run — smaller live context halves exposure to ~2.4%/turn spontaneous implicit-cache routing misses).
- **`sawtooth` vs. `summary-only` (@ 15%):** **`-$0.967` (`-18.31%`)**, 95% CI **`[-$1.664, -$0.551]`**, exact paired sign-flip **`p = 0.0313`** (won **5/5 blocks**), saving **`-8.2` turns/run (`-8.0%`)**, **`-37.5%` file re-reads**, and **`$0.455`/run** in external summarizer billing.
- **`summary-only` vs. `baseline-none`:** `-$0.236` (`-4.28%`), 95% CI `[-$0.510, +$0.037]`, exact sign-flip `p = 0.125` *(not statistically significant)*.

---

### 3.4 Cross-Provider Pilot — Alibaba Qwen4-Max (LCP Cache Geometry, `scripts/ab/results-qwen-pilot.jsonl`)

1 paired block × 3 arms on `alibaba-maas/qwen4-max` (`thinking=medium`, identical 22-milestone protocol, per-session timeout 4800s at Qwen's ~2.5 min/milestone pace):

| Arm | Solved | Milestones | Charters | Cost | Turns | Cache Hit | Peak Ctx | Folds | Summarizer $ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sawtooth`** | **100%** | **22/22** | **3/3** | **`$2.697`** | **141** | `93.1%` | `108k` | 6 | `$0.000` |
| `summary-only` *(Pi native @ 15%)* | **0%** *(charter fail)* | 22/22 | **2/3** | `$4.249` | 185 | `96.0%` | `177k` | 4 | `$0.428` |
| `baseline-none` | 100% | 22/22 | 3/3 | `$5.708` | 151 | `98.7%` | `562k` | 0 | `$0.000` |

- **`sawtooth` vs `baseline-none`: `-52.75%` (`-$3.011`)** — larger than Gemini's `-21.81%`. Mechanism: Qwen's uncompacted baseline reached `562k` tokens across 151 turns, paying `$0.075/M` cache rent on the full mass each turn; sawtooth capped peak context at `108k` via 6 batch folds.
- **LCP geometry confirmed from live billing:** all 6 sawtooth folds preserved `93.1%` aggregate cache hit — mid-prefix edits on Qwen's OpenAI-compatible API only rebuild the suffix after the edit point (unlike Gemini's head-snapshot full reset), exactly as modeled in `KvPrefixCacheSimulator`.
- **`summary-only` committed a ConPACT F2 information-loss failure:** it passed all 22 milestone contracts but violated the **SC2 Sandbox/Schema standing charter** (injected chat-only in M1-M3, audited behaviorally on M15-M22) — the external summarizer dropped the rule during a native compaction. `sawtooth`'s agent-written 4-anchor handoff summaries retained all 3 charters (`rules=3/3`).
- Scope: n=1 paired block (directional evidence; exact sign-flip inference requires 5 paired blocks).

---

## 4. Audit Verification Benchmarks (`Before 33172cd` vs. `After 2d7a848`)

### 4.1 Simulator Hindcast Accuracy vs. Real Gemini Invoices (`scripts/sim.ts`)

Adding exact prefix-digest `headSnapshotCache` invalidation to `KvPrefixCacheSimulator` closed the hindcast gap on historical-edit Gemini sessions:

| Live Gemini Session (`results-neon-pilot.jsonl`) | Actual Hit% | Sim Hit% (LCP `33172cd`) | Sim Hit% (Head-Snapshot `2d7a848`) | Actual USD | Sim USD (LCP Error) | Sim USD (HS Error) |
|---|---:|---:|---:|---:|---:|---:|
| `sawtooth` (`01a284a8`, 15 `[id,id]` edits) | `74.4%` | `91.2%` *(+16.8 pp)* | **`75.6%` *(+1.2 pp)*** | `$7.76` | `$4.43` *(-43.0%)* | **`$7.23` *(-6.8%)*** |
| `baseline-none` (`01a284b9`, 0 edits) | `97.2%` | `97.8%` *(+0.6 pp)* | **`97.8%` *(+0.6 pp)*** | `$4.78` | `$4.54` *(-5.1%)* | **`$4.54` *(-5.1%)*** |

### 4.2 Closed-Loop Policy Benchmarks Across Edge Regimes (5 Seeds / Scenario)

| Scenario | `baseline-none` | Pre-Audit (`33172cd`) | Post-Audit (`2d7a848`) | Post vs. Pre Improvement |
|---|---:|---:|---:|---:|
| **Proxied Gemini** (`openrouter/google/gemini-4-neon`, 96t + `/reload`) | `$3.706` (98.0% hit) | `$3.434` (91.4% hit, 3 T0 + 2 R2 folds, `655k` uncached) | **`$3.020`** (94.9% hit, 0 T0 + 2 R2 folds, `448k` uncached) | **`-12.05%` (`-$0.414/run`, `-31.6%` uncached)** |
| **Unknown Custom Head-Snapshot Proxy** (`acme-gateway` + 3 `/reload`s, 96t) | `$3.394` (98.1% hit) | `$3.401` (90.4% hit, 3 T0 + 3 R2 folds) | **`$3.191`** (94.0% hit, 1 probe + 2 R2 folds, persisted) | **`-6.17%` (`-$0.210/run`, `-23.2%` uncached)** |
| **Heavy Hot-Tail Post-Break Sunk-Cost Trap** (`18k` curatable / `72k` hot tail, $R^* = 76\text{t}$) | `$0.498` (86.4% hit) | `$0.708` (74.9% hit, 1 post-reprime bust, `193k` uncached) | **`$0.498`** (86.4% hit, 0 folds, `115k` uncached) | **`-29.66%` (`-$0.210/run`, `+11.5 pp` hit)** |
| **Mid-Session Model Switch** (`gemini-4-carbon -> gemini-4-neon` @ `~90k` + 8t) | `$0.862` (85.7% hit) | `$0.896` (77.2% hit, 1 post-switch bust) | **`$0.862`** (85.7% hit, 0 folds) | **`-3.79%` (`+8.5 pp` hit)** |
| **Interactive Multi-Pause Human Session** (`70k` curatable / `25k` hot tail, $R^* = 6.8\text{t}$, 3 breaks) | `$1.297` (78.0% hit) | `$0.967` (1 fold, `-25.4%` vs. base) | **`$0.967`** (1 fold, `-25.4%` vs. base preserved) | **`0.00%` *(preserves valid post-TTL folds)*** |
| **LCP Multi-Turn Coding + Reload** (`qwen4-max`, 95t, `sim.ts --fast` S1) | `$1.28` (95.2% hit) | `$0.99` (`-22.7%` vs. base, 4 folds) | **`$0.92`** (`-28.1%` vs. base, 3 folds) | **`-7.07%` (`-$0.07/run`)** |

---

## 5. Tool Schema, Wire Format & Diagnostics Reference

### 5.1 `compact_context` Tool Parameters

```ts
compact_context({
  // Single-span mutation: pass [id, id] to mask one bulky toolResult in-place (omit summary
  // for a 0-token deterministic structural stub), or [foldStart, hotTailCutoff] for a sawtooth fold.
  replaces?: [number, number],
  summary?: string, // 4 anchors: file paths/symbols · decisions/findings · verified test status · next step + rules

  // Batch mutation: apply up to 12 non-overlapping spans at one shared cache frontier.
  edits?: Array<{ replaces: [number, number]; summary?: string }>,

  // Read-only lossless recall from archived raw entries (does NOT mutate context or bypass CURATE GATE).
  recall?: [number, number],
  grep?: string,     // regex or substring filter (±1 context line with L<n> line numbers)
  maxChars?: number, // integer 500..32000 (default 8000)
})
```

**Validation & safety checks:**
- Rejects mixed `recall` + mutation (`replaces`/`edits`) in one call, overlapping or unsorted batch spans, out-of-range IDs, mutations invading `computeSafeCutoffIndex` (active Hot Tail), and net-expansion summaries where replacement chars $\ge$ original chars.

### 5.2 `[m]` Meter Wire Format

```text
[m] t204 #621..633 ctx 160k/157k-bud (15% of 1.05M; curate in 2t)! (r152k u8.1k) tot 31.9M/294k $20.76 484.7m
```

- `t<turn>` — monotonic turn counter in session.
- `#<firstId>..<lastId>` — active visible integer entry-ID span.
- `ctx <current>/<budget>-bud (<pct> of <window>[; curate in Nt | ; CURATE GATE])[!|!!]` — working-memory fill vs. 15% soft budget, remaining grace turns, and `!` (over soft budget) / `!!` (gate active).
- `(r<cacheRead> u<uncachedInput>)` — last LLM call's cached vs. uncached prompt tokens.
- `tot <cumInput>/<cumOutput> $<cumCostUsd> <elapsedMin>m` — cumulative session totals.

### 5.3 CLI Evaluation & Replay Suite

- `npm run check` — `tsc --noEmit` + 69 unit/integration tests (`test/{extension,transcript,v2-native,sim,ab,bench,report}.test.ts`).
- `npm run report [-- --json]` — Cross-session KPI aggregator with decontaminated meter parsing (assistant echo filtering + monotonic turn validation).
- `npm run bench [-- --head-snapshot] [sessionPrefix]` — Counterfactual replay benchmark comparing `full`, `actual`, `planner`, `eager`, `immediate`, and `threshold` policies with auto-calibrated system/tool token overhead.
- `npm run sim [-- --fast]` — Closed-loop prefix-cache digital twin (`KvPrefixCacheSimulator` supporting both 128-token LCP chaining and Gemini `headSnapshotCache`, spontaneous routing evictions, explicit `1.25×` `cacheWrite`, >200k tiered-pricing cliffs, and real-invoice hindcast validation).
- `npm run ab` / `npm run ab:analyze -- --in <results.jsonl> [--baseline <arm>]` — Randomized paired-block live A/B runner (single-prompt JSON mode + persistent multi-milestone `--mode rpc`) and cluster-bootstrap + exact sign-flip statistical analyzer.
