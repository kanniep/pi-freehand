# Context management for long-horizon coding agents — research map

Deep-research map of every technique and paper we could find (2023–Dec 2026) on managing agent context under prefix caching, plus the combination we selected for pi-sawtooth and the live evidence behind it. Companion to `README.md` (overview), `TECHNICAL.md` (formal architecture, cache-economics proofs, and benchmark specification), and `scripts/ab/README.md` (live A/B harness).

---

## 1. The problem, stated precisely

An agent loop resends the whole growing history every turn. Under prefix caching the marginal cost of a turn is:

`cost = P_uncached * (delta + rebuilt_suffix) + P_cache * (cached_prefix) + P_output * out`

with `P_cache ≈ 0.05–0.10 * P_uncached`. Everything below is a lever on one of three quantities: **what enters context** (offloading, masking, JIT retrieval), **what stays in context** (compaction, folding, eviction), and **how much of the prefix stays cached** (byte-stability, batch discipline, provider geometry). Chroma's *Context Rot* study (18 models, Jul 2025, [research.trychroma.com/context-rot](https://www.trychroma.com/research/context-rot)) adds the quality side: every model degrades as input tokens grow, so smaller live context is also an accuracy lever, not just cost.

---

## 2. Taxonomy (EMNLP 2026 survey frame + cache economics)

The EMNLP 2026 survey ([2026.emnlp-main.2396](https://aclanthology.org/2026.emnlp-main.2396)) classifies along three axes — **target** (what is compressed), **mechanism** (how), **control policy** (who decides) — and names three recurring failure modes:

- **F1 Pre-compression decision error** — compacting the wrong thing at the wrong time (our live `+15.9%` on forced early folds; CTXAgent's "some models compact so often that other costs increase").
- **F2 In-compression information loss** — summaries dropping standing rules/state (ConPACT: chat-only standing rules drop ~33% on first compaction; Compact-Bench: 5–64% task-preservation damage).
- **F3 Post-compression access failure** — pruned info needed again, with no cheap way back (re-read churn: TUM Complexity Trap +13–15% turn elongation; our `reReads` telemetry).

The rate–distortion lens ([arXiv:2607.08032](https://arxiv.org/abs/2607.08032)) unifies KV eviction, prompt pruning, and agent memory as one problem: *what to keep, at what fidelity, under a budget, before the query is known* — and observes that every layer's keep-signal (attention/recency) fails the same way: discarding, pre-query and irreversibly, exactly what the query later needs. **Lossless recoverability is the only structural fix**, which is why recall-by-ID appears in every winning design below.

---

## 3. Technique catalog

### 3.1 Self-managed / proprioceptive context (the agent edits its own context)
| Technique | Source | Core idea |
|---|---|---|
| Editable append-only transcript + `[m]` meter | FreeHand, Microsoft, [arXiv:2612.02442](https://arxiv.org/abs/2612.02442) | Model prunes/folds its own transcript; two optimal modes: tail-surgical pruning (Fig. 7) and sawtooth milestone folds (Fig. 6b, −63% in paper's runs) |
| Proprioceptive dashboard | VISTA, [arXiv:2606.30005](https://arxiv.org/abs/2606.30005) | Models are blind to their own context; surface typed blocks, per-block token usage/recency/budget; archive as recoverable payloads. Gemini-3-Flash on LOCA-Bench: 22.7% → 50.7% |
| Self-controlled context via 2 tools | CTXAgent, [arXiv:2610.34425](https://arxiv.org/abs/2610.34425) | Frontier models (Opus 5.5) self-manage: matches Claude Code success at **−34%** vs its 200k config, **−49%** vs default; caveat: some models over-compact (F1) |
| Budget-denominated meter + shrink gate | CLM, [arXiv:2609.37725](https://arxiv.org/abs/2609.37725) | Meter denominates against a working budget, not the window; visible entry IDs |
| Self-organizing memory | [arXiv:2611.11929](https://arxiv.org/abs/2611.11929) | Agents can organize external memory without fixed schemas |

### 3.2 Compaction / folding (shrink what stays)
| Technique | Source | Core idea |
|---|---|---|
| Threshold summarization (harness-native) | Claude Code / pi `compact()` | Summarize when window fills. Live (our A/B): **−4.3% vs baseline, p=0.08 (not significant)** — summarizer tax + cache wipe + elongation eat the savings |
| **Truncation-faithful compaction** | CliffCompaction, [arXiv:2609.26779](https://arxiv.org/abs/2609.26779) | Only truncate/drop, **never rephrase**; **never compact a compaction** (each pass operates on original content only; prior compacted output discarded) → no drift accumulation; −50% cost, >1M-token continual learning; scaffold-agnostic API proxy |
| Learned when/what to compact | AutoCompact, [arXiv:2610.02163](https://arxiv.org/abs/2610.02163) | SFT+RL on judge-corrected compaction decisions; +9.2% SWE-bench Verified. Needs training access — not applicable to API-only frontiers |
| Guideline-optimized compression | ACON, ICML 2026, [PMLR v306 kang26b](https://proceedings.mlr.press/v306/kang26b.html) | Iteratively refine natural-language compression guidelines from failure analysis; distill into small compressor; −26–54% peak tokens |
| Multi-scale / milestone folding | AgentFold, ICLR 2026, [arXiv:2510.24699](https://arxiv.org/abs/2510.24699); Context Folding, ICML 2026, [PMLR v306 sun26x](https://proceedings.mlr.press/v306/sun26x.html) | Keep compact leading summaries cached; roll them up when they stack |
| **Recoverable multi-resolution folding** | Folio, [arXiv:2611.16627](https://arxiv.org/abs/2611.16627) | Record 3 linked levels: **L1** short turn note the model writes as part of its ordinary reply, **L2** runtime event manifest, **L3** raw source records. Runtime folds programmatically — coarser views for older turns — printing recall handles. No separate summarizer pass |
| Structure-guided memory folding | MemFolder, [arXiv:2611.26427](https://arxiv.org/abs/2611.26427) | Fold external memory along structural boundaries |
| Weighted task/subtask/action hierarchy | WMT, [arXiv:2608.20631](https://arxiv.org/abs/2608.20631) | Weights decide which memories stay active |

### 3.3 Keeping things OUT of context (input-side)
| Technique | Source | Core idea |
|---|---|---|
| Tool-result offloading | LangChain FilesystemMiddleware; Agno `offload_tool_results` | Results >N chars go to filesystem; context keeps an envelope (preview, size, `result_id`) readable on demand |
| Observation masking | Complexity Trap, [arXiv:2508.21433](https://arxiv.org/abs/2508.21433); Cache Engineering, [arXiv:2610.28577](https://arxiv.org/abs/2610.28577) | Replace stale tool outputs with short structural stubs; keeps reasoning/actions. **Live (our A/B, head-snapshot caches): +179.3% cost** — every mask edit wipes the whole dynamic prefix |
| Truncation → masking → summarization → JIT-retrieval ladder | Beyond HI Labs, [beyondhilabs.com](https://beyondhilabs.com/blog/tool-output-pruning-for-agents) | Ordered escalation of tool-output pruning aggressiveness |
| Deferred tool loading | Baseten | Lazy-load tool schemas; **−62.5%** cost with no model/harness change |
| Just-in-time materialization | our `platform-evolution` design; JIT retrieval generally | Materialize large reference docs only when the milestone needs them |

### 3.4 External memory / lossless recall
| Technique | Source | Core idea |
|---|---|---|
| OS-style paging | MemGPT, [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) | Context window as RAM, store as disk; model pages via function calls |
| Lossless recall by ID | ACM, [arXiv:2607.23809](https://arxiv.org/abs/2607.23809) | Offloaded raw entries recoverable exactly; pruning never causes re-execution |
| Append-only archive + range patches | sawtooth `transcript.jsonl` | Originals never destroyed; compaction = patch log |

### 3.5 Serving-side KV management (context for completeness; API consumers can't control these)
| Technique | Source | Core idea |
|---|---|---|
| Radix-tree prefix cache | SGLang RadixAttention, NeurIPS 2024 | LCP matching across requests |
| Block-level APC | vLLM Automatic Prefix Caching | Reuse KV blocks on prefix match |
| Hierarchical prefix scheduling | CacheSched, ATC 2026 | Batch-matching cache reuse across DP ranks |
| Token eviction | H2O, SnapKV, StreamingLLM, PyramidKV (+ surveys [2412.19442](https://arxiv.org/abs/2412.19442), [2607.02574](https://arxiv.org/abs/2607.02574)) | Keep heavy-hitter/recent tokens' KV inside the window |
| **Metastability of prefix-cached agent serving** | Bursts That Outlast Themselves, [arXiv:2611.13412](https://arxiv.org/abs/2611.13412) | Brief arrival bursts leave vLLM/SGLang in a degraded ~10%-hit regime for ~70 min; fix = budgeter bounding resident KV demand. **Explains the probabilistic implicit-cache eviction misses we observed on Gemini** |
| Coordinated KV residency + adaptive prefix eviction | [arXiv:2612.16206](https://arxiv.org/abs/2612.16206) | Cross-instance KV placement for agentic workloads |

### 3.6 Cache-aware compaction economics (when editing context is net-positive)
| Technique | Source | Core idea |
|---|---|---|
| Break-even law R* | Yang et al., [arXiv:2611.22238](https://arxiv.org/abs/2611.22238) | An edit pays iff `R > R* = (1−c)·S_after / (c·B_net)`; masking saves 19–41% at c=1 but **costs +38–116% at c=0.1** |
| EOQ batching | CADOC, [arXiv:2609.37012](https://arxiv.org/abs/2609.37012) | Once the prefix breaks, fold ALL pending stale items up to the raw Hot Tail at zero extra suffix cost (~40% input cut) |
| Byte-identical prefixes | TokenPilot, [arXiv:2606.17016](https://arxiv.org/abs/2606.17016) | Stable prompt prefix + conservative batch eviction |
| Production telemetry | MSR CompactionBench / Agentic Coding in the Wild, [arXiv:2608.00101](https://arxiv.org/abs/2608.00101) | 7.8% of Copilot sessions compact but consume 44.2% of tokens; sync compaction cuts post-compaction cache hit by median 66.1%; median user idle 25.2 min (>10 min ⇒ 0–5% hit) |

### 3.7 Provider cache geometry (as of Nov–Dec 2026)
| | OpenAI | Anthropic | Google Gemini |
|---|---|---|---|
| Mode | automatic | **explicit** `cache_control` breakpoints (max 4) | implicit (since 2.5) + explicit billed hourly |
| Order | tools → instructions → messages (instructions uncached on some Responses paths) | tools → system → messages | system + tools static head, then dynamic |
| Min size | 1024 tokens | 1024 tokens (per breakpoint, ≥2048 for some models) | implicit: no documented floor; explicit: 4096 |
| TTL | 30 min min (GPT-5.6+) | 5 min default, 1 h optional | implicit: undocumented best-effort; explicit: hourly |
| Read price | 0.1× input (0.05× on GPT-6.2 Sol) | 0.1× input (0.05× Sonnet 5.5) | 0.05–0.075× input |
| Write price | 1.25× input | 1.25× input | implicit: free; explicit: hourly storage |
| Invalidation | prefix match to breakpoint | prefix match to breakpoint | **head-snapshot: any change behind the previous head resets cacheRead to the static head** (our live billing traces; NOT partial LCP) |

Sources: [theaiengineering.com](https://theaiengineering.com/articles/prompt-caching), [HoneyHive](https://www.honeyhive.ai/learn/prompt-caching), [diffox.ai](https://diffox.ai/blog/prompt-caching), [platform.claude.com docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching), [anthropics/skills](https://github.com/anthropics/skills/blob/main/skills/claude-api/shared/prompt-caching.md).

**Universal rules:** (1) stable content first, volatile last; (2) eliminate per-request churn (timestamps, UUIDs) from the head; (3) tool-definition edits invalidate everything after them; (4) hit rate = cached input / total input, but read the provider's usage fields carefully (Anthropic excludes cached from `input_tokens`; OpenAI/Google include them).

### 3.8 Benchmarks & evaluation
| Benchmark | Source | What it measures |
|---|---|---|
| CompactionBench | [arXiv:2608.00101](https://arxiv.org/abs/2608.00101) | Real compaction frequency + cost in 13.5M Copilot sessions |
| ConPACT | [arXiv:2608.11242](https://arxiv.org/abs/2608.11242) | Standing-rule retention across compaction (chat-only rules 6× more fragile than build specs) |
| Compact-Bench | [arXiv:2610.31710](https://arxiv.org/abs/2610.31710) | Executable continuation + recurring-detail retention; 5–64% damage range |
| Benchmarks Are Surprisingly Compaction-Friendly | [arXiv:2610.31778](https://arxiv.org/abs/2610.31778) | Disk state masks compaction loss; chat-only rules drop ~33% on 1st compaction |
| StaminaBench | [arXiv:2606.19613](https://arxiv.org/abs/2606.19613) | Multi-turn drift; grade strictly via black-box public facade |
| LOCA-Bench | ICML 2026, [arXiv:2602.07962](https://arxiv.org/abs/2602.07962) | Controllable extreme context growth (tool outputs) |
| Complexity Trap | [arXiv:2508.21433](https://arxiv.org/abs/2508.21433) | Summary quality ≤2.45/5 on file/artifact ledgers → re-read churn |

---

## 4. Our live evidence (the selection ground truth)

Randomized paired-block A/B on real provider billing (`gemini-4-neon`, 22-milestone `platform-evolution` sessions, 5 blocks × 3 arms = 330 graded milestones; `scripts/ab/results-neon-5blocks.jsonl`):

| Arm | Mean cost | vs baseline | Turns | Cache hit | Peak ctx |
|---|---:|---:|---:|---:|---:|
| baseline-none (never compact) | $5.520 | — | 88.8 | 95.7% | 305.6k |
| summary-only (native threshold compaction @15%) | $5.283 | −4.3% (p=0.125, ns) | 102.0 | 93.7% | 166.6k |
| **sawtooth (self-managed, head-snapshot-aware)** | **$4.316** | **−21.8% (p=0.0313 exact sign-flip, 5/5 blocks)** | 93.8 | 94.3% | 161.8k |

Earlier pilots: masking-only **+179.3%** (41 head-snapshot wipes); sawtooth pre-patch with warm `[id,id]` nibbles **+62.3%**; forced early folds at 1.2% budget **+15.9%**; short single-prompt tasks (6–9 turns, ~20k ctx): compaction never triggers, all policies identical (cost-neutral).

**What the evidence pins down:** on implicit head-snapshot caches, *every* historical edit is a full-prefix rebuild. Therefore: (a) editing context is only net-positive in large-batch, low-frequency folds with many warm turns after; (b) masking/rolling edits are catastrophically wrong; (c) threshold summarization's separate summarizer pass + single big wipe ≈ break-even at best; (d) on short tasks, do nothing.

**Scope & boundary conditions:** Live A/B confirmation ($N = 5$ paired blocks, 110 milestones/arm, exact paired sign-flip $p = 1/32 = 0.0313$) was run on Google Gemini head-snapshot implicit caching; true LCP/breakpoint caches (Anthropic/OpenAI/Qwen) preserve partial prefixes before the edit point and remain suitable for Regime 1 `tail-surgical` trims when $R^* \le 15\text{t}$. In `platform-evolution`, 4-anchor summaries sufficed with `recalls = 0`, so the `recall:[start,end]` safety net is validated primarily via unit/integration and information-loss stress tests rather than frequent live triggers.

---

## 5. Selected combination for pi-sawtooth

**Job profile:** live coding agent on frontier APIs (implicit head-snapshot caches), long multi-milestone sessions, minimize $/solved at equal solve rate, no training access, no serving-side control.

### Already implemented (validated live)
1. **Byte-stable prompt + tools** (TokenPilot; provider geometry) — static `<transcript>` section, volatile landmarks only in the appended `[m]` tail; 0 prompt mutations.
2. **Proprioceptive meter** (VISTA/CLM/FreeHand) — `[m]` with ctx/budget/ids/hit/grace; the model sees exactly what the rate-distortion lens says it must: size, recency, budget.
3. **Cache-geometry-aware trigger** (Yang R*) — fold at ≥15% budget (or after a genuine post-idle TTL miss only when forward-looking $R^* \le 15\text{t}$ holds, avoiding single-turn sunk-cost double busts); proxy-aware Gemini detection + persisted runtime head-snapshot detection (`observedHeadSnapshotCache` in `sawtooth-pins`) survive `/reload` and restarts.
4. **EOQ batch fold to the Hot Tail** (CADOC) — one `compact_context({replaces:[0, cut]})` per epoch; never warm nibbles (the +62.3% lesson).
5. **Multi-scale rollup** (AgentFold) — stacked leading summaries rolled up from #0 within the same fold.
6. **Lossless recall by ID** (ACM/MemGPT disk tier) — append-only archive, `recall:[start,end]`.
7. **Standing-rule anchoring** (ConPACT) — 4-anchor summaries explicitly carry standing session rules; 3/3 charters retained across folds in all 15 live runs.
8. **Black-box contract grading** (StaminaBench) for evaluation; per-milestone + charter audits.

### Adopt next (highest value per effort)
9. **Folio L1 turn notes** — have the model write a 1–2 line note per completed subtask as part of its ordinary reply; the runtime can then fold programmatically to coarser views without a separate summarizer pass. This attacks our measured post-fold cost (+5 turns, `reReads=1.0`) at its root: the fold material is already written, token-cheap, and anchor-rich.
10. **CliffCompaction discipline** — prefer truncation-faithful folds for tool outputs (drop/trim verbatim spans, keep structural anchors) over prose rewriting; and when re-folding a region, discard the prior compacted output and re-derive from originals (never compact a compaction). Cheap to implement inside `planSurgicalCuration`: structural stubs for raw tool outputs, model-written prose only for decisions/state.
11. **ACON-style guideline refinement** — after each A/B block, mine post-fold `reReads`/grep-lookup events and refine the 4-anchor summary guidelines (paths/symbols, decisions, verified status, next step). No training; pure prompt/telemetry loop.

### Noted, harness-level (out of extension scope)
12. **Deferred tool loading** (Baseten, −62.5%) — lazy tool schemas; a pi-harness lever.
13. **Tool-result offloading envelopes** (Agno/LangChain) — pi's `codemode` already achieves most of this by keeping bulky tool outputs inside the sandbox process.

### Rejected (with evidence)
- **Observation masking / rolling edits** — +179.3% live on head-snapshot caches (also Yang: +38–116% at c=0.1).
- **Threshold summarizer compaction as the primary policy** — −4.3% ns live; summarizer tax + wipe + elongation.
- **Learned compaction policies** (AutoCompact) — requires SFT/RL access to the model.
- **Serving-side KV management** — irrelevant to API consumers; useful only as an explanation of observed implicit-cache evictions (Bursts, metastability).
- **Warm below-budget nibbling of any kind** — +62.3% pre-patch; CTXAgent's over-compaction caveat generalizes it.

---

## 6. Full reference list

1. FreeHand — Microsoft, arXiv:2612.02442
2. CLM: Context Language Models — arXiv:2609.37725
3. Context Has a Price (break-even law) — Yang et al., arXiv:2611.22238
4. CADOC — arXiv:2609.37012
5. ACM: Agentic Context Management — arXiv:2607.23809
6. AgentFold — ICLR 2026, arXiv:2510.24699; Context Folding — ICML 2026, PMLR v306 sun26x
7. TokenPilot — arXiv:2606.17016
8. The Complexity Trap — arXiv:2508.21433; Cache Engineering for Agents — arXiv:2610.28577
9. Context Rot — Chroma, Jul 2025
10. MemGPT — arXiv:2310.08560
11. VISTA / LLM Agents Are Latent Context Managers — arXiv:2606.30005
12. CTXAgent — arXiv:2610.34425
13. CliffCompaction — arXiv:2609.26779
14. AutoCompact — arXiv:2610.02163
15. ACON — ICML 2026, PMLR v306 kang26b
16. Folio — arXiv:2611.16627
17. MemFolder — arXiv:2611.26427
18. Weighted Memory Tree — arXiv:2608.20631
19. What to Keep, What to Forget (rate–distortion) — arXiv:2607.08032
20. Context Compression for LLM Agents: A Survey — EMNLP 2026, 2026.emnlp-main.2396
21. LLM Agent Memory: A Survey — AACL 2026, 2026.aacl-long.169
22. CompactionBench / Agentic Coding in the Wild — arXiv:2608.00101
23. ConPACT — arXiv:2608.11242
24. Compact-Bench — arXiv:2610.31710
25. Benchmarks Are Surprisingly Compaction-Friendly — arXiv:2610.31778
26. StaminaBench — arXiv:2606.19613
27. LOCA-Bench — ICML 2026, arXiv:2602.07962
28. Bursts That Outlast Themselves — arXiv:2611.13412
29. Coordinated KV Cache Residency and Adaptive Prefix Eviction — arXiv:2612.16206
30. KV-cache management surveys — arXiv:2412.19442, arXiv:2607.02574, ACL Findings 2026 1916
31. SGLang / RadixAttention — NeurIPS 2024; vLLM Automatic Prefix Caching docs; CacheSched — ATC 2026
32. Provider prompt-caching docs/guides — platform.claude.com, theaiengineering.com, honeyhive.ai, diffox.ai, braintrust.dev, anthropics/skills
33. Tool-output pruning ladder — beyondhilabs.com; Tool-result offloading — agno.com, langchain.com; Deferred tool loading — baseten.co
34. pi-sawtooth live A/B evidence — scripts/ab/results-neon-5blocks.jsonl, scripts/ab/results-neon-pilot.jsonl, scripts/ab/results.jsonl
