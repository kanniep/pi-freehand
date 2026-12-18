# pi-sawtooth

**Cut long-session Pi costs by 22–28% — without extra summarizer bills, cache thrashing, or post-compaction amnesia.**

`pi-sawtooth` is a self-managed working-memory extension for [Pi](https://github.com/earendil-works/pi-mono). It lets the coding agent keep long sessions under a clean **15% working-memory budget** while protecting your provider's prompt cache — so compacting context actually *saves* money and turns instead of quietly costing more.

> Looking for the formal cache-economics equations, Pi 1.10 DAG internals, and full statistical tables? See **[TECHNICAL.md](./TECHNICAL.md)** and **[RESEARCH.md](./RESEARCH.md)**.

---

## Why Standard Compaction Falls Short

On modern 1M-token models, prompt caching makes cached history ~10–20× cheaper than fresh input tokens — **as long as you don't break the cached prefix**. That creates three common traps on long coding sessions:

1. **No Compaction *(Pi's default on 1M models)* — slow cache-rent bleed**
   Out-of-the-box auto-compaction waits until the window is nearly full (~800k+ tokens), so a 90-turn session growing to `306k` tokens never compacts at all. You pay cache rent on hundreds of thousands of stale tokens every single turn, and huge contexts degrade model focus (*context rot*).
2. **Built-in Auto-Compaction *(at 15% or 20%)* — summarizer tax + extra re-read turns**
   Lowering standard auto-compaction to 15–20% fires a **separate background LLM call** (`~$0.23` each time) to summarize the chat from the outside. Because an external summarizer doesn't know what the agent is editing next, the agent loses active details and spends **+6 to +13 extra turns** re-reading files — wiping out most of the savings.
3. **Per-Turn Observation Masking — catastrophic cache thrashing**
   Trimming old tool outputs every few turns mutates earlier messages in the prompt. On full-prefix caches like Google Gemini, *any* edit behind the latest turn invalidates the entire dynamic cache, making per-turn masking **2.4× more expensive** than doing nothing (`$13.36` vs `$5.52`).

**`pi-sawtooth` fixes all three:** the working agent folds its own completed work **inline** (`$0` summarizer call, `0` extra turns), protects the active recent turns, and **batches edits** so prompt-cache hit rates stay around **94–95%**.

---

## Cost & Average Turns Comparison

Measured on **real Google Gemini billing** (`gemini-4-neon`, 22-milestone persistent coding sessions, 100% black-box test & rule pass rate across all arms):

| Strategy | Avg Cost / Session | vs No Compaction | Avg Turns | Extra Summarizer Bill | Peak Context | Cache Hit % |
|---|---:|---:|---:|---:|---:|---:|
| **pi-sawtooth** *(15% budget)* | **$4.32** | **−21.8%** *(cheapest)* | **93.8** | **$0.00** | **162k** | **94.3%** |
| Built-in Compaction @ 20% *(`210k`, est.)* | ~$5.15 | −6.7% | ~94.5 | ~$0.24 *(1 call)* | ~212k | ~94.5% |
| Built-in Compaction @ 15% *(`157k`, live)* | $5.28 | −4.3% *(wash)* | 102.0 *(+13t)* | $0.46 *(2 calls)* | 167k | 93.7% |
| No Compaction *(default 1M behavior, live)* | $5.52 | baseline | 88.8 | $0.00 | 306k | 95.7% |
| Sawtooth *(early prototype with warm nibbles)* | $7.76 | +40.6% *(worse)* | 89.0 | $0.00 | 145k | 74.4% |
| Per-Turn Observation Masking *(live pilot)* | $13.36 | +142.0% *(worse)* | 120.0 *(+31t)* | $0.00 | 84k | 59.7% |

**Key takeaways on turns and cost:**
- **8.2 fewer turns than Built-in Compaction @ 15%** (`93.8` vs `102.0` turns) and **~$0.97 cheaper per session** — no external summarizer bill and 38% fewer file re-reads.
- **26 fewer turns and 3× cheaper than Per-Turn Masking** (`93.8` vs `120.0` turns; `$4.32` vs `$13.36`).
- **Up to −28% cheaper on partial-prefix caches** (such as Qwen / Claude / OpenAI in multi-turn coding benchmarks) and **−19% cheaper on proxied Gemini** (OpenRouter / LiteLLM).
- **Zero overhead on short tasks:** On quick 6–9 turn tasks (`~20–25k` tokens), `pi-sawtooth` never triggers (`0` folds) and stays completely out of the way.

**Cross-provider check (Alibaba Qwen4-Max pilot, 1 block):** `pi-sawtooth` `$2.70` vs No Compaction `$5.71` (**−52.8%**) vs Built-in Compaction `$4.25` (**−36.6%**) — and Built-in Compaction **forgot one of the 3 standing rules** given in Milestone 1–3 (external summarizer dropped it during compaction), while `pi-sawtooth` remembered all 3.

---

## Techniques We Use (Plain English)

### 1. Sawtooth Batch Folding *(Protect the Prompt Cache)*
Every time you edit an old message in chat history, you pay to re-cache tokens after that edit. Instead of nibbling small outputs every turn, `pi-sawtooth` lets context climb smoothly to **15% of the window** (`~157k` on a 1M model), then folds **all** finished earlier subtasks in **one single sweep** down to ~40–60k. Context traces a clean **sawtooth wave**: high cache hits on the way up, one amortized fold at the peak.

### 2. Provider-Aware Cache Modes *(Auto-Detected)*
Not all LLM prompt caches work the same way, so `pi-sawtooth` adapts automatically:
- **Full-prefix ("head-snapshot") mode — Google Gemini *(direct or via OpenRouter / LiteLLM)*:** Editing *anything* earlier in the chat resets the entire dynamic cache. Sawtooth disables small mid-session trims and strictly waits for full batch folds that are guaranteed to pay off.
- **Partial-prefix (LCP) mode — Claude, Qwen, OpenAI:** Editing near the end of the chat keeps earlier history cached. When a single giant test dump or build log lands near the end, Sawtooth can snip just that outlier (*tail-surgical* mode) while keeping >55% of the prompt cached.
- **Live telemetry fallback:** On unknown custom proxies, Sawtooth watches actual `cacheRead` tokens after the first edit, auto-detects full-prefix resets, and remembers across `/reload` and restarts.

### 3. Inline Self-Compaction *($0 Summarizer Bill, 0 Extra Turns)*
Standard compaction pauses your session to run a separate full-context LLM summarizer call. With `pi-sawtooth`, the agent already has the full context loaded in memory — so when the meter hits 15%, it simply prepends `compact_context(...)` at the top of its next `codemode` script or tool step. Compaction costs **$0 in extra API calls** and **0 extra turns**.

### 4. Protected "Hot Tail" + 4-Anchor Handoff *(No Amnesia)*
To stop the agent from losing its train of thought (or forgetting rules you gave in turn 1):
- **Protected Hot Tail:** The most recent active turns and in-flight tool calls are locked and never compacted.
- **4-Anchor Handoff Summaries:** When folding completed milestones, the agent writes its own concise handoff preserving four anchors:
  1. **File paths & symbols** touched
  2. **Key decisions & findings**
  3. **Verified test / build status**
  4. **Next step + standing session rules**

In our 22-milestone live benchmark, `pi-sawtooth` remembered **100% (15/15)** of chat-only rules given in Milestones 1–3 all the way through Milestone 22 — without writing cheat notes to disk.

### 5. Zero-Token Structural Stubs & Lossless Disk Recall
- **Structural stubs:** When trimming a single huge tool result (like a 50k JSON payload, `git diff`, or test log) without a custom summary, Sawtooth deterministically extracts top-level JSON keys, changed file headers, or failing test lines in milliseconds — zero LLM tokens spent.
- **Lossless `recall`:** Raw messages are never destroyed. Every folded summary includes an archive tag like `[raw #12..#48 archived — recall via compact_context({recall:[12,48]})]`. If the agent ever needs an exact line or stack trace later, it can grep or read those archived entries on demand without re-running slow commands.

### 6. The `[m]` Meter & Sunk-Cost-Safe Guardrails
At the end of each turn, the agent sees a tiny one-line fuel gauge:

```text
[m] t42 #1..86 ctx 160k/157k-bud (15% of 1.05M; curate in 2t)! (r152k u8.1k) tot 4.2M/85k $1.42 12.4m
```

- **Ready-to-paste plan:** When context crosses 15% (`!`), `[m]` suggests the exact cache-optimal `compact_context(...)` span so the agent doesn't have to guess IDs.
- **3-turn grace + 20% ceiling:** The agent gets 3 turns to finish its thought and fold naturally before a `CURATE GATE` (`!!`) pauses non-curating tools.
- **Sunk-cost guard:** After a coffee-break cache expiry or mid-session model switch, the just-completed turn has *already* paid to refill the cache. Sawtooth never tricks the agent into a bad "free fold" that wipes a freshly rebuilt cache unless the forward-looking math genuinely breaks even within 15 turns.

---

## Install

Add `pi-sawtooth` to `~/.pi/agent/settings.json`:

```json
{
  "extensions": ["git:github.com/kanniep/pi-sawtooth"]
}
```

Update or reload inside Pi:

```bash
pi update --extensions
/reload
```

---

## Everyday Commands

Inside Pi:
- `/transcript` — inspect current turn count, context budget fill, active entry span, and fold count.

From a repo checkout:
```bash
npm install && npm run check   # TypeScript typecheck + 69-test suite
npm run report                 # Cross-session cost, cache-hit%, and fold KPI table
npm run bench                  # Counterfactual replay benchmark (--head-snapshot for Gemini)
npm run sim -- --fast          # Calibrated prefix-cache digital-twin simulation
```

---

## Further Reading

- **[TECHNICAL.md](./TECHNICAL.md)** — Full engineering specification: prefix-cache break-even equations, Pi 1.10 native `SessionManager` DAG bridge, two-regime planner thresholds, hindcast validation, and full paired A/B + audit benchmark tables.
- **[RESEARCH.md](./RESEARCH.md)** — Literature survey (2023–2026) mapping prefix-cache economics, observation masking, context rot, and self-managed agent memory papers to `pi-sawtooth`.
- **[scripts/ab/README.md](./scripts/ab/README.md)** — How to run randomized paired-block live A/B experiments on real provider billing.

## Attribution & License

MIT. Independently engineered around prefix-cache economics; originally forked from [xiyanzhou/pi-freehand](https://github.com/xiyanzhou/pi-freehand) (MIT) and inspired by Microsoft's FreeHand editable-transcript design ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442)).
