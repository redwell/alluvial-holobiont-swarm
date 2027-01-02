# Alluvial Holobiont Swarm (AHS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml)
[![Formal Verification: TLA+ / TLC2](https://img.shields.io/badge/TLA%2B%20%2F%20TLC2-Verified-brightgreen.svg)](specs/README.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640413.svg)](https://doi.org/10.5281/zenodo.25640413)

**A self-cleaning, zero-write-LLM long-term memory engine for AI agents — pure `NumPy`, ~1 ms CPU search, no vector DB bloat.**

[日本語版 README (README.ja.md)](README.ja.md) · [Operations & Prompt Guide](docs/operations.md) · [MCP Server Guide (`ahs-mcp`)](docs/mcp.md) · [Technical Preprint PDF](paper/main.pdf) · [Reproducibility Guide](REPRODUCIBILITY.md) · [Formal TLA+ Spec](specs/README.md) · [Browser Simulator](demo/simulator.html)

<p align="center">
  <img src="docs/assets/ahs_demo_en.gif" alt="Alluvial Holobiont Swarm (AHS) — 20-second visual overview showing automatic archiving of stale rules, protection of unrelated topics, and automatic restore on rare queries" width="840">
</p>

---

## What Is AHS? (The 30-Second Developer Pitch)

If you have ever built an AI agent or an internal RAG bot, you have probably hit one of three walls:

1. **Vector DBs never forget old rules or junk.** Update a policy from `v1` to `v2`, and `v1` keeps showing up in top-`k` forever—polluting your LLM prompt and wasting tokens.
2. **LLM-based memory extractors (like Mem0) are expensive on write.** Running an LLM to summarize/deduplicate every single ingested message costs tens of thousands of tokens per user—even for memories nobody ever asks about.
3. **Simple time-decay caches forget rare but critical facts.** If you expire old notes by timestamp, that one disaster-recovery rule from six months ago vanishes right when you need it.

**AHS solves all three with zero write-time LLM calls and zero heavy dependencies (only `numpy>=2.0`).**

| What You Get | Why It Matters in Practice |
| :--- | :--- |
| **$0 write-time LLM cost** | `mem.remember(text)` just embeds and stores—no LLM calls on ingestion (`12.6×` fewer total tokens than write-LLM extraction on single-shot LongMemEval). |
| **Self-cleaning prompts (`87–96%` clean slots)** | Outdated `v1` docs and noisy stubs that keep showing up without being cited automatically retire themselves—no manual re-indexing or delete scripts. |
| **`~98%` smaller active index (`~1–3 ms` on CPU)** | Cold memories automatically move to a zero-cost archive, so everyday queries scan only `1–2%` of your data—**226× faster** than full-corpus Hybrid + Cross-Encoder reranking, with no GPU required. |
| **Never permanently loses rare facts** | When a rare "Black Swan" question isn't answered by the active pool, matching archived memories wake right back up on demand. |
| **Adapts to how users actually phrase questions** | Search vectors gently drift toward real user wording while staying tethered to the original source text (so they adapt without hallucinating). |

---

## 5-Line Quickstart

Works completely offline out of the box (no API keys required):

```python
from ahs import LivingMemory  # alias: AgentMemory

mem = LivingMemory()  # or LivingMemory(mode="wiki" | "news", embedder="fastembed" | "ollama" | "hf" | "openai")
mem.remember("API rate limit v1: 60 req/min.", memory_id="rate_v1")
mem.remember("API rate limit v2 (supersedes v1): 300 req/min.", memory_id="rate_v2")
hits = mem.recall("What is the current API rate limit?")
mem.feedback(hits, adopted=["rate_v2"])  # rewards v2, strikes stale v1
mem.sleep()                              # cleans up clutter & builds shortcuts
```

Save and reload anytime (immutable raw docs and lightweight dynamic state are stored in two separate tiers):

```python
mem.save("./my_agent_memory")
reloaded = LivingMemory.load("./my_agent_memory")  # pass embedder="openai" if saved with OpenAI
```

### Install & Try the Demo in 10 Seconds

```bash
# Install (core depends ONLY on numpy>=2.0; OpenAI/Gemini use Python stdlib)
uv sync                    # or: pip install -e .

# Run the zero-API-key lifecycle demo (watches stale v1 & spam auto-quarantine in 4 turns)
uv run python examples/quickstart_local.py

# Or try with real OpenAI (text-embedding-3-small + gpt-4o-mini)
export OPENAI_API_KEY="sk-..."
uv run python examples/agent_memory_openai.py
```

Optional extras: `pip install -e ".[local-embed]"` (PyTorch-free CPU ONNX via `fastembed` — **recommended for Japanese, proper nouns, and production**), `".[hf]"` (HuggingFace `sentence-transformers`, e.g. Japanese `cl-nagoya/ruri-v3-70m`/`310m`), `".[dev]"` (tests & wheel build), `".[rerank]"` (cross-encoder rerankers), `".[bench]"` (open-weight GPU benchmarks). `ollama`, `openai-compat` (LM Studio / llama.cpp / vLLM), `openai`, and `gemini` all work with **zero extra Python dependencies**. The built-in `local` hashing embedder is intended for zero-dep testing, CI, and offline prototypes.

### CLI (`ahs`) & Zero-Dependency MCP Server (`ahs-mcp`)

```bash
uv run ahs --store .ahs_store ingest docs/
uv run ahs --store .ahs_store ask "How does AHS clean up outdated documents?"
uv run ahs --store .ahs_store sleep
uv run ahs --store .ahs_store status
```

**Connect directly to Claude Code, Cursor, Codex, VS Code, or Antigravity via MCP** (zero extra dependencies — stdlib JSON-RPC 2.0 over stdio):

```bash
# Claude Code example (zero-API-key local mode, auto-sleep every 20 settlements)
claude mcp add-json ahs '{"type":"stdio","command":"ahs-mcp","env":{"AHS_STORE":"/path/to/.ahs_store","AHS_MODE":"wiki","AHS_AUTO_SLEEP_EVERY":"20"}}' -s user
```

Full setup snippets (Cursor, Codex, Antigravity, OpenAI embeddings, `AHS_INGEST_ROOT` sandboxing) live in **[docs/mcp.md](docs/mcp.md)**. For role-specific playbooks and **copy-pasteable prompt rules** (AI Coding Tools vs. Autonomous CLI/Cron Agents vs. Human Operators), see **[docs/operations.md](docs/operations.md)** ([日本語版](docs/operations.ja.md)).

### Use as a One-Shot Agent CLI (`v0.13.0`: Cross-Process `recall_id`, `news` Mode, Tags, Lineage & Safety Guards)

Prefer shell/cron/custom-agent scripts over a resident MCP server? `recall_id` traces are persisted atomically inside the store (`state/pending_traces.npz`), so `recall` and `feedback` work seamlessly **across separate processes and MCP server restarts**:

```bash
export AHS_STORE=./my_mem AHS_PROVIDER=fastembed AHS_TZ=Asia/Tokyo

ahs warmup                                                        # pre-download model without touching store
ahs remember "API v2 rate limit is 300 req/min." --id rate_v2 \
  --tag api --dedupe-exact --warn-similar --warn-similar-same-tags
ahs supersede rate_v2 "API v3 rate limit is 600 req/min." --created-at 2027-01-02
ahs retire rate_v1 --superseded-by mem_0002                       # fast (~50 ms) lineage link, no model load
ahs recall "What is the API rate limit?" --tag api --since 2027-01-01 --json
ahs feedback rc_a1b2c3d4e5f6 --adopted mem_0002                   # fast (~50 ms; skips model load!)
ahs feedback rc_test123456 --dismiss                              # no-signal trace cleanup (zero strikes)
ahs ask "Current API rate limit?" --min-confidence 0.45           # confidence-gated settlement (or --no-settle)
ahs list --state quarantined && ahs revive mem_0001
ahs sleep && ahs status                                           # warns if >20 pending traces accumulate
```

---

## How It Works (Without the Academic Jargon)

Think of AHS as a **living front desk backed by a deep cold archive**:

1. **Two-tier memory (Active Desk vs. Cold Archive)**: Frequently useful memories stay in the tiny active pool (`1–2%` of total docs) for `~0.1–1.5 ms` **engine routing** *(excluding query embedding time, e.g., `~9–15 ms` on CPU with `embeddinggemma-300m`)*. Unused memories go to sleep in the cold archive at zero runtime cost.
2. **Diverse multi-hop recall (`recall`)**: Instead of returning 3 near-duplicate chunks, each hop subtracts what the previous chunk already covered—bringing back complementary pieces of an answer.
3. **Learn from real citations (`feedback`)**: After your LLM answers a question, you tell AHS which recalled memories were actually used (`adopted=[...]`).
   - **Helpful memories** gain energy and nudge their search vector slightly toward the user's phrasing (anchored by an elastic restoring force to the immutable original text).
   - **Outdated or spam memories** that repeatedly claim relevance without getting cited get benched to the cold archive after **3 strikes**.
   - **No friendly fire**: Proven memories from *other* topics that just happened to appear as secondary candidates recoil safely without taking a strike (*Peripheral Self-Tolerance*).
4. **On-demand wake-up & overnight cleanup (`sleep`)**: If a rare query doesn't match anything on the active desk, AHS automatically checks the cold archive and wakes up the right memory. Calling `mem.sleep()` periodically trims idle bloat and creates direct shortcuts between memories that are frequently used together.

```mermaid
flowchart LR
    Q["User Query"] --> R["1. recall()<br/>Fast 1–2% Active Pool<br/>(Wakes Cold Archive if Needed)"]
    R --> LLM["Your LLM / Agent<br/>Generates Answer + Citations"]
    LLM --> F["2. feedback()<br/>Zero Write-LLM Cost"]
    F -->|Cited| UP["Strengthen & Adapt<br/>(Anchored to Original Text)"]
    F -->|Wrong Topic Specialist| SAFE["Safe Recoil<br/>(0 Strikes — No Friendly Fire)"]
    F -->|Stale v1 / Spam| CULL["3-Strike Cleanup<br/>(Move to Zero-Cost Archive)"]
    UP --> SL["3. sleep()<br/>Trim Clutter & Build Shortcuts"]
    SAFE --> SL
    CULL --> SL
    SL -.-> DISK["Two-Tier Snapshot<br/>Immutable Vault + Dynamic State"]
```

Want to see the dynamics visually? Open [demo/simulator.html](demo/simulator.html) directly in your browser.

---

## When Should You Use AHS? (Honest Guide)

### 1. By Architecture & Budget

| Use Case | Best Choice |
| :--- | :--- |
| **AI agent long-term memory, evolving wikis, SOP runbooks** (frequent updates, noisy logs, tight latency/token budget, no write-LLM budget) | **AHS [Lean]** (`98%` index compression, `~1–3 ms` CPU latency, `87–96%` clean slots, `$0` write-LLM cost) |
| **Large-scale evolving enterprise corpora needing both high recall and clean prompts** | **AHS [Lean] + Selective Cross-Encoder Reranker** (only reranks unadapted/woken candidates: `~8×` lower GPU cost than full-corpus Hybrid+Reranker) |
| **Static document archive that never changes** (one-shot keyword/semantic search) | **Hybrid Search (BM25 + Dense) + Reranker** (no feedback loop needed) |
| **One-shot cold-start long-dialogue QA with generous write-time LLM budget** | **Write-LLM Memory Extraction (e.g., Mem0)** (pays `~40k` write tokens/user up front for compressed semantic facts) |

### 2. By Workload & Scale (Preset Modes & Boundaries)

Pick a workload preset in one argument—no manual physics tuning required (`LivingMemory(mode="agent" | "wiki" | "strict" | "news")` or `ahs --mode ...`):

| Mode | Target Workload | Key Behavior |
| :--- | :--- | :--- |
| **`agent`** *(default)* | AI-agent long-term memory, personal/task assistants | Aggressive clutter eviction, adaptive vocabulary drift, adaptive hop early-stopping (`AHS [Lean]`), timeless ranking (`recency_weight=0.0`) |
| **`wiki`** | Long-lived internal Wiki, FAQ, SOP runbooks | Higher source fidelity (`honesty_spring=0.16`), gentler metabolism, **time-decayed immune amnesty** (`10` sleep cycles → probation `1`, preventing permanent quarantine of unseen rare docs while blocking spam), timeless ranking |
| **`news`** | Daily briefings, release feeds, evolving news stores | `wiki`-grade fidelity & `10`-sleep amnesty + **semantic-gated recency ranking** (`recency_weight=0.20`, `recency_half_life_days=21.0`; override per query via `--recency-weight`, e.g. `0.5–1.0` for "latest" queries or `0.0` for timeless lookups; `score`, `feedback`, and `min_confidence` remain strictly geometric) |
| **`strict`** | Audit, legal, incident response (recall-first) | Full multi-hop (`adaptive_hop_stopping=False`), zero breakthrough margin, high source fidelity (`0.22`), fast probation amnesty (`5` sleep cycles) |

Because AHS bounds all internal state (energy, tube degrees/weights, clone count `<= 4`, unit-sphere receptors anchored to immutable cores) and uses **O(1) incremental SoA buffers** (verified **41.6× faster** than full rebuilds on 5k-doc long-tail events, sustaining **4,057 end-to-end QPS** and `0.19 ms` p99 recall across **50,000 consecutive queries** on CPU with `0` extra cache rebuilds — [bench_50k_queries.py](scripts/bench_50k_queries.py)), it does not bloat or diverge over tens of thousands of queries:

| Dimension | Sweet Spot (Out of the Box) | Where Extra Architecture Is Needed |
| :--- | :--- | :--- |
| **Corpus size (per instance)** | **~100 to ~50,000 atomic chunks** (per-user agent, per-team wiki, per-project memory) | `100k+` to multi-million docs in a single shared store (plug a custom ANN `SporeIndex` — FAISS/HNSW/Qdrant — into `LivingMemory(spore_index=...)`) |
| **Query distribution** | **Skewed / Zipf-like** (repeated everyday topics + occasional rare questions; 50k+ queries at sub-ms CPU latency) | Uniformly random, never-repeated one-off queries over `100k+` docs without an ANN `SporeIndex` |
| **Updates & noise** | Ongoing revisions (`v1 -> v2` via `supersede` / `retire --superseded-by`), noisy logs, shifting phrasing, lightweight `tags`, `--tz` date filters, `--dedupe-exact` + `--warn-similar` | Completely static archive that is never updated |
| **Feedback loop** | Can return post-answer adoption signals (e.g., LLM citation IDs or user thumbs-up/clicks) + periodic `sleep()` | Pure fire-and-forget search with zero feedback signal |
| **Concurrency** | Per-user/per-agent instance, or low-to-moderate write concurrency | High-QPS concurrent multi-writer traffic hitting one in-memory instance simultaneously |

### 3. Remaining Roadmap

- **External ANN & Distributed Scale ([#39](https://github.com/redwell/alluvial-holobiont-swarm/issues/39), [#6](https://github.com/redwell/alluvial-holobiont-swarm/issues/6))**: Ready-made FAISS/HNSW `SporeIndex` adapters (protocol shipped in `v0.5.0`), multi-worker concurrency locks, and append-only WAL persistence.

---

## Technical Deep Dive: Benchmarks & Formal Verification

All benchmark numbers below were measured with **live LLM synthesis (`gpt-4o-mini` or open-weight `google/gemma-4-12B-it`)**, strict zero-leak train/eval splits, `read_only=True` frozen evaluation, and runtime TLA+ safety checks. Full details and raw JSONs live in [paper/main.pdf](paper/main.pdf), [docs/issue31_autoimmune_fix.md](docs/issue31_autoimmune_fix.md), and [docs/pub_step2_generalization.md](docs/pub_step2_generalization.md).

### 1. Evolving Corpus Stress Test (`BEIR/SciFact`, 5,183 → 5,353 docs, `N=45` Revisions; **Synthesis LLM: `gpt-4o-mini`**)

*Compares two **embedding models** (commercial OpenAI `text-embedding-3-small` vs. open-weight `Qwen/Qwen3-Embedding-4B`) under the same live `gpt-4o-mini` synthesis LLM.*

| Embedder | System | v2 R@3 | v2 Acc | Stale v1 | Noise | Clean Slot | Index Comp. | Eff. Latency | Ans / 10k Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenAI `3-small`** | Static Top-K Vector RAG | 64.4% | 60.0% | 31.1% | 97.8% | 25.9% | 0.0% | 1.06 ms | 8.38 |
| **OpenAI `3-small`** | Hybrid + Reranker (`bge-v2-m3`) | 88.9% | 84.4% | 33.3% | 66.7% | 50.4% | 0.0% | 293.96 ms | 9.06 |
| **OpenAI `3-small`** | MemoryBank (Ebbinghaus) | 26.7% | 22.2% | 2.2% | 100.0% | 10.4% | 0.0% | 1.04 ms | 5.14 |
| **OpenAI `3-small`** | **AHS [Lean]** | **80.0%** | **75.6%** | **13.3%** | **4.4%** | **94.1%** | **98.3%** | **1.30 ms** | **9.15** |
| **OpenAI `3-small`** | **AHS [Lean] + Reranker** | **82.2%** | **77.8%** | **13.3%** | **0.0%** | **95.6%** | **98.3%** | **41.44 ms** | **9.48** |
| **`Qwen3-Emb-4B`** | Static Top-K Vector RAG | 73.3% | 68.9% | 33.3% | 93.3% | 31.1% | 0.0% | 1.57 ms | 9.44 |
| **`Qwen3-Emb-4B`** | Hybrid + Reranker (`bge-v2-m3`) | 91.1% | 86.7% | 35.6% | 73.3% | 49.6% | 0.0% | 294.22 ms | 9.53 |
| **`Qwen3-Emb-4B`** | **AHS [Lean]** | **80.0%** | **73.3%** | **26.7%** | **13.3%** | **86.7%** | **97.9%** | **2.49 ms** | **7.70** |
| **`Qwen3-Emb-4B`** | **AHS [Full]** | **82.2%** | **75.6%** | **24.4%** | **28.9%** | **82.2%** | **97.9%** | **2.78 ms** | **8.16** |

- **Small Open-Weight LLM (`google/gemma-4-12B-it`, nf4, `N=15` English)**: On [Pub Step 1](docs/pub_step1_sota_baselines.md), `Gemma 4 12B` reaches **`99.0%` strict JSON citation compliance** (`300/303`), and `AHS [Lean]` achieves **`80.0%` `v2 Acc`** (vs. `66.7%` Static Top-K, `40.0%` MemoryBank), **`0.0%` noise**, and **`93.3%` Clean Slot** (full-corpus `Hybrid + Reranker` edges `86.7%` by `+1` question at `55.6%` Clean Slot).
- **3-Seed Reproducibility (`Qwen3-Embedding-4B` + `gpt-4o-mini`, `N=15` × 3 seeds)**: `AHS [Lean]` reaches **`84.4% ± 3.8` `v2 R@3`** / **`75.6% ± 7.7` `v2 Acc`** / **`91.1%` Clean Slot** / **`9.09` Ans/10k Tok**; `AHS [Lean] + Reranker` reaches **`91.1% ± 7.7` `v2 R@3`** / **`9.62` Ans/10k Tok**.
- **Severe Vocabulary Drift (Step 3a, `gpt-4o-mini`)**: `AHS Closed-Loop` reaches **`66.9%` Recall@5** vs. **`47.5%`** for `Hybrid + Reranker` (**`+19.4 pt`**) and **`19.4%`** for `BM25 + Dense`.

### 2. External Benchmarks (`LongMemEval-S` & 100% Open-Weight Japanese `JQaRA`)

- **`LongMemEval-S` (60q, Cold-Start, `text-embedding-3-small` + `gpt-4o-mini`, 3,200-char session cap)**: `AHS [Cone-Tangent GS]` ties `Hybrid + Reranker` (`28.3%` QA Acc vs. `21.7%` Static Top-K) at **`0.75 ms/q`** (**1,044× faster**) and **`3,267` total tokens/q** (**12.6× cheaper** than `Mem0-Style`'s `41,118` tok/q with `47.3` write-LLM calls/user; `Mem0-Style` reaches `51.7%` single-shot QA Acc by paying that write-time cost).
- **Japanese `JQaRA` (4,988 docs, 100% Open-Weight: Embedder `ruri-v3-310m` + LLM `Gemma 4 12B`, zero commercial APIs)**: `AHS [Lean]` ties `Hybrid + Reranker` at **`76.0%` `v2 Acc`** (vs. `52.0%` Static Top-K, `12.0%` MemoryBank), leads Clean Slot (`74.7%` vs. `32.0%`), recovers **`93.3%`** of Black Swan facts (vs. **`0.0%`** for MemoryBank), compresses **`98.8%`**, and achieves **`100.0%` strict JSON citation compliance** on `Gemma 4 12B`.

### 3. Formal Verification (`TLA+ / TLC2`)

The core state machine ([specs/AHS_Core.tla](specs/AHS_Core.tla)) is exhaustively model-checked on every CI run across **3,175,020 states** (`186,992` distinct across 4 fixed configs including Rule 3c immune amnesty) with **0 errors**, plus a pre-fix mutation check confirming non-vacuity ([specs/README.md](specs/README.md)).

---

## Project Layout

```text
.
├── LICENSE                        # MIT License
├── pyproject.toml                 # PEP 621/639 package metadata & optional extras
├── README.md                      # English guide (this file)
├── README.ja.md                   # Japanese guide
├── REPRODUCIBILITY.md             # 1-command reproduction guide (benchmarks, TLA+, figures, PDF)
├── .github/workflows/ci.yml       # Automated Pytest, Wheel/CLI build, & TLC2 CI
├── examples/
│   ├── quickstart_local.py        # Zero-API-key 5-line LivingMemory demo
│   └── agent_memory_openai.py     # Real OpenAI agent memory demo
├── demo/
│   └── simulator.html             # Standalone interactive browser simulator
├── paper/
│   ├── main.tex                   # Technical preprint LaTeX source (published on GitHub)
│   ├── main.pdf                   # Compiled technical preprint PDF
│   ├── references.bib             # Verified bibliography (22 entries)
│   ├── figures/                   # Reproducible PDF/PNG figures generated from JSONs
│   └── scripts/generate_figures.py
├── specs/                         # TLA+ formal specification & 4 TLC2 configs
├── docs/                          # Architecture doc, benchmark reports, & raw JSON artifacts
├── src/ahs/                       # Pure-NumPy core engine, LivingMemory API, & CLI
└── tests/                         # Unit, API, benchmark, and TLA+ invariant fuzz tests
```

---

## Research Collaboration & Attribution

This project and its accompanying technical preprint ([paper/main.pdf](paper/main.pdf)) are published openly on GitHub as an independent research effort.

- **Human Author (`redwell`)**: Conceived the core cross-disciplinary ideas, research hypotheses, biological/physical analogies, evaluation priorities, and project direction.
- **AI Research & Engineering Collaborators (`Gemini Neon` & `Gemini Carbon`)**: Collaborated on mathematical formalization, engine implementation, TLA+/TLC2 formal verification, benchmark engineering, independent adversarial reviews, and drafting the technical preprint.

All code, TLA+ proofs, benchmark JSONs, and figures are open-sourced for full independent verification.

## Citation

If you reference this project or its GitHub technical preprint ([paper/main.pdf](paper/main.pdf)):

```bibtex
@software{redwell2026ahs,
  title={Alluvial Holobiont Swarm (AHS): Zero-Write-LLM Self-Organizing Agent Memory with Immune Homeostasis and Formal TLA+ Safety Guarantees},
  author={redwell},
  year={2026},
  version={v0.4.0},
  publisher={Zenodo},
  doi={10.5281/zenodo.25640413},
  url={https://doi.org/10.5281/zenodo.25640413},
  note={Independent open-source software and technical preprint (developed in collaboration with Google Gemini Neon and Gemini Carbon)}
}
```

## License

Released under the [MIT License](LICENSE).
