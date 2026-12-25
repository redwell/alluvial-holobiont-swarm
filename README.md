# Alluvial Holobiont Swarm (AHS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml)
[![Formal Verification: TLA+ / TLC2](https://img.shields.io/badge/TLA%2B%20%2F%20TLC2-Verified-brightgreen.svg)](specs/README.md)

**Self-evolving, zero-write-LLM agent memory and dynamic RAG engine powered by alluvial swarm intelligence and immune homeostasis.**

[日本語版 README はこちら (README.ja.md)](README.ja.md) · [arXiv Preprint PDF](paper/main.pdf) · [Reproducibility Guide](REPRODUCIBILITY.md) · [Formal TLA+ Spec](specs/README.md) · [Interactive Browser Simulator](demo/simulator.html)

---

## Why AHS?

Static vector databases and heavy write-time LLM memory extractors hit two opposite failure modes in long-running AI agents and evolving knowledge bases:

- **Static RAG / Hybrid+Reranker** never forgets outdated facts (`v1`) or noisy stubs—top-`k` slots stay polluted (`Clean Slot = 26–50%`), latency climbs to hundreds of milliseconds with cross-encoders, and the active index grows unbounded.
- **Write-LLM Memory Systems (e.g., Mem0-style extraction)** call an LLM on every ingested session (`~40k+` write tokens per user), making continuous ingestion expensive.
- **Naive Time-Decay Memory (e.g., Ebbinghaus MemoryBank)** forgets rare but vital "Black Swan" facts permanently (`0–36%` recovery).

**Alluvial Holobiont Swarm (AHS)** takes a third path: **zero write-time LLM calls**, **pure NumPy (`numpy>=2.0` only) core**, and **four decentralized biological/physical local rules** that continuously self-organize, quarantine stale/noisy cells, protect proven specialists, compress the active search pool by **~98%**, and resurrect dormant spores on demand during rare queries.

---

## Architecture Overview

Each knowledge cell $i$ carries an **immutable source core** $\mathbf{k}_i$ (stored in an append-only Vault), a **plastic surface receptor** $\mathbf{r}_i$ (in a lightweight dynamic State tier), metabolic **energy** $E_i$, **mycelial tubes** $\{D_{ij}\}$, and **peripheral self-tolerance** memory (`adoption_count`, `home_query_vec`).

```mermaid
flowchart LR
    Q["Query Pulse (q, B)"] --> P1["1. Cone-Preserving Tangent GS<br/>Multi-Hop Residual Routing"]
    P1 -->|Canopy transmits| SP["Dormant Spore Vault<br/>(Superbloom Germination)"]
    SP --> P1
    P1 --> LLM["Downstream Agent / LLM<br/>(Answer + Citation Weights)"]
    LLM --> P2["2. Two-Phase Credit Settlement<br/>(Zero Write-LLM Cost)"]
    P2 -->|Adopted| R1["Receptor Drift + Honesty Spring<br/>+ Clonal Speciation + Home Epitope"]
    P2 -->|Off-Niche Proven Cell| R2["Peripheral Self-Tolerance<br/>(Zero-Strike Recoil to Core)"]
    P2 -->|Stale v1 / Cuckoo / Hijacker| R3["3-Strike Immune Quarantine<br/>(Demote to Zero-Rent Spore)"]
    R1 --> SL["3. Sleep Cycle<br/>(Crowding Rent + Wood-Wide-Web Reflux<br/>+ Multi-Hop Bypass Replay)"]
    R2 --> SL
    R3 --> SL
    SL -.->|Two-Tier Snapshot| ST["Vault (Immutable Cores)<br/>+ State (Dynamic Receptors)"]
```

### The Four Local Rules
1. **Residual Refraction & Adaptive Multi-Hop Subcontracting**: Absorbs the query component matched by cell $i$ and passes the orthogonal tangent residual to complementary neighbors (no redundant top-`k` clones).
2. **Alluvial Shear Drift, Honesty Spring & Clonal Speciation**: Shifts receptors $\mathbf{r}_i$ toward real query phrasing while an elastic restoring force toward immutable $\mathbf{k}_i$ prevents hallucination drift; polysemous high-strain cells split into specialized daughter clones with exact energy conservation.
3. **Immune Quarantine + Peripheral Self-Tolerance & Superbloom Spores**: Unproven noise stubs and superseded `v1` documents lose energy and are quarantined into zero-rent dormant `SPORE`s after 3 strikes, while proven off-niche specialists recoil safely without collateral strikes ([Issue #31](docs/issue31_autoimmune_fix.md)). Dormant spores remain permanently recoverable when an under-covered "Black Swan" query pierces the active canopy.
4. **Mycelial Reflux & Sleep Bypass Replay**: Active multi-hop chains reinforce conductive tubes and reflux energy to foundational upstream knowledge; periodic `sleep()` cycles mint direct shortcut bypasses (`A -> C`) and prune weak noise links.

---

## Installation

AHS's core engine—including its OpenAI and Gemini REST adapters—depends **only on `numpy>=2.0`** (zero external SDK dependencies).

```bash
# Using uv (recommended)
uv sync

# Or standard pip (editable install)
pip install -e .

# Optional extras
pip install -e ".[dev]"      # pytest & build tools
pip install -e ".[rerank]"   # HuggingFace / SentenceTransformers cross-encoder rerankers
pip install -e ".[bench]"    # Full open-weight GPU benchmark suite (Qwen3, ruri-v3, Gemma 4)
```

---

## 5-Line Quickstart (`LivingMemory` / `AgentMemory`)

Runs completely offline out of the box (no API keys required):

```python
from ahs import LivingMemory  # alias: AgentMemory

mem = LivingMemory()  # or LivingMemory(embedder="openai")
mem.remember("API rate limit v1: 60 req/min.", memory_id="rate_v1")
mem.remember("API rate limit v2 (supersedes v1): 300 req/min.", memory_id="rate_v2")
hits = mem.recall("What is the current API rate limit?")
mem.feedback(hits, adopted=["rate_v2"])  # rewards v2, applies immune strike to stale v1
mem.sleep()                              # metabolic rent + sleep bypass consolidation
```

Persist and reload anytime using the two-tier Vault + State store:

```python
mem.save("./my_agent_memory")
reloaded = LivingMemory.load("./my_agent_memory")  # pass embedder="openai" if saved with OpenAI
```

Run the included examples:

```bash
# Zero-API-key full lifecycle demo (revision culling, specialist protection, sleep, persistence)
uv run python examples/quickstart_local.py

# Real OpenAI (text-embedding-3-small + gpt-4o-mini) agent memory demo
export OPENAI_API_KEY="sk-..."
uv run python examples/agent_memory_openai.py
```

### CLI Usage (`ahs`)

```bash
# Ingest Markdown/text files without building a centralized index
uv run ahs --store .ahs_store ingest docs/

# Query with citation-based credit assignment (use --provider openai or gemini for cloud models)
uv run ahs --store .ahs_store ask "How do dormant spores trigger superbloom?"

# Run metabolism + sleep bypass replay, and inspect swarm health
uv run ahs --store .ahs_store sleep
uv run ahs --store .ahs_store status
```

---

## Verified Benchmark Highlights

All results below were measured with **live LLM synthesis (`gpt-4o-mini` or open-weight `google/gemma-4-12B-it`)**, strict zero-leak checks, `read_only` immutability checks, and runtime TLA+ invariant checks (`22/22 PASS`).

### 1. Dynamic Lifecycle Stress Test (`BEIR/SciFact`, 5,183 → 5,353 docs, `N=45` Independent Revisions)

*With Issue #31 Peripheral Self-Tolerance ([full report](docs/issue31_autoimmune_fix.md)).*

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

- **3-Seed Reproducibility (`Qwen3-Embedding-4B`, `N=15` × 3 seeds)**: `AHS [Lean]` reaches **`84.4% ± 3.8` `v2 R@3`** / **`75.6% ± 7.7` `v2 Acc`** / **`91.1%` Clean Slot** / **`9.09` Ans/10k Tok**; `AHS [Lean] + Reranker` reaches **`91.1% ± 7.7` `v2 R@3`** / **`82.2% ± 7.7` `v2 Acc`** / **`93.3%` Clean Slot** / **`9.62` Ans/10k Tok**.
- **226× lower latency than full-corpus Hybrid+Reranker** (`1.30 ms` vs `293.96 ms`) while closing the `v2 Acc` gap to statistical non-significance (`p = 0.289` on OpenAI `N=45`, `p = 0.125` on Qwen3 `N=45`) and leading `Clean Slot` by **`+33` to `+45 pt`** (`p < 0.0001`).

### 2. External Public Benchmarks (`LongMemEval-S` & Japanese 100% Open-Weight `JQaRA`)

*Full tables and statistical tests in [docs/pub_step2_generalization.md](docs/pub_step2_generalization.md).*

- **`LongMemEval-S` (60q, Cold-Start, 3,200-char session cap)**:
  - `AHS [Cone-Tangent GS]` matches `Hybrid + Reranker` (`28.3%` QA Acc vs `21.7%` Static Top-K, Bootstrap `p = 0.036*`) at **`0.75 ms/q`** (**1,044× faster** than `783.27 ms/q`) and **`3,267` total tokens/q** (**12.6× cheaper** than `Mem0-Style`'s `41,118` tokens/q with `47.3` write-LLM calls/user, though `Mem0-Style` achieves higher `51.7%` single-shot cold-start QA accuracy by paying that write-time LLM summarization cost).
- **Japanese `JQaRA` (4,988 docs, 100% Open-Weight: `ruri-v3-310m` + `ruri-v3-reranker-310m` + `Gemma 4 12B`, zero commercial APIs)**:
  - `AHS [Lean]` achieves **`84.0%` `v2 R@3`**, ties `Hybrid + Reranker` on **`76.0%` `v2 Acc`** (vs `52.0%` Static Top-K, `12.0%` MemoryBank), reaches **`74.7%` Clean Slot** (vs `32.0%` Hybrid+Reranker, `p < 0.0001`), **`93.3%` Black Swan recovery** (vs `0.0%` MemoryBank), **`98.8%` index compression**, and **`100.0%` strict JSON citation compliance** on `Gemma 4 12B`.

### 3. Formal Verification (`TLA+ / TLC2`)

The core state machine is formally specified in [specs/AHS_Core.tla](specs/AHS_Core.tla) and exhaustively model-checked on every CI run across 4 configurations:

| TLC2 Config | Scope | States Generated | Distinct States | Result |
| :--- | :--- | :---: | :---: | :---: |
| `AHS_Core_PreFix.cfg` | Regression proof (pre-fix semantics) | — | — | Counterexample found (expected) |
| `AHS_Core_Liveness.cfg` | Safety + Action + Temporal Liveness | 756,209 | 35,364 | **0 errors** |
| `AHS_Core_Speciation.cfg` | Clonal energy conservation & tube partition | 1,551,583 | 71,943 | **0 errors** |
| `AHS_Core_Apoptosis.cfg` | 3-Strike apoptosis + peripheral self-tolerance | 617,807 | 56,892 | **0 errors** |

---

## When to Use AHS (Honest Positioning)

| Workload | Recommended Choice |
| :--- | :--- |
| **Long-running AI agent memory / evolving SOPs & wikis** (frequent revisions, noisy logs, tight latency/token budgets, zero write-LLM budget) | **AHS [Lean]** (98% index compression, ~1–3 ms latency, 87–95% clean context slots, zero write-LLM cost) |
| **Large-scale evolving corpora needing both high recall and clean slots** | **AHS [Lean] + Reranker** (combines AHS immune pruning with cross-encoder precision at ~6× lower rerank latency than full-corpus Hybrid+Reranker) |
| **Static, never-updated document archive with one-shot queries** | **Hybrid Search + Reranker** (no online feedback loop needed) |
| **Cold-start single-question long-dialogue QA with generous write-time LLM budget** | **Write-LLM Memory Extraction (e.g., Mem0)** (pays ~40k write tokens/user up front for compressed semantic facts) |

---

## Project Layout

```text
.
├── LICENSE                        # MIT License
├── pyproject.toml                 # PEP 621 package metadata & optional extras
├── README.md                      # English documentation (this file)
├── README.ja.md                   # Japanese documentation
├── REPRODUCIBILITY.md             # 1-command reproduction guide (benchmarks & TLA+)
├── .github/workflows/ci.yml       # Automated Pytest, Wheel build, & TLC2 CI
├── examples/
│   ├── quickstart_local.py        # Zero-API-key 5-line LivingMemory demo
│   └── agent_memory_openai.py     # Real OpenAI agent memory demo
├── demo/
│   └── simulator.html             # Standalone interactive browser swarm simulator
├── specs/
│   ├── AHS_Core.tla               # TLA+ formal specification of core engine
│   └── AHS_Core_*.cfg             # 4 TLC2 model-checking configurations
├── paper/
│   ├── main.tex                   # arXiv preprint LaTeX source (Reviewer #2 audited)
│   ├── main.pdf                   # Compiled preprint PDF (17 pages)
│   ├── references.bib             # Verified bibliography (22 entries)
│   ├── figures/                   # Reproducible PDF/PNG figures from committed JSONs
│   └── scripts/generate_figures.py
├── docs/                          # Architecture doc & Step 1–4 / Pub Step 1–2 / #31 reports & JSONs
├── src/ahs/
│   ├── memory.py                  # LivingMemory / AgentMemory 5-line facade
│   ├── swarm.py                   # Core 4-rule swarm engine + peripheral self-tolerance
│   ├── models.py                  # KnowledgeCell / QueryPulse / QueryTrace
│   ├── storage.py                 # Two-tier Vault (immutable) + State (dynamic) store
│   ├── embeddings.py              # Local hashing + OpenAI + Gemini REST adapters
│   ├── llm.py                     # Extractive + OpenAI + Gemini citation generators
│   ├── pipeline.py                # AHSRAGPipeline end-to-end RAG integration
│   ├── cli.py                     # `ahs` command-line interface
│   └── benchmarks/                # Reproducible benchmark & statistical test suite
└── tests/                         # Unit, API, benchmark, and TLA+ invariant fuzz tests
```

---

## Citation

If you use AHS in research or production, please cite the preprint ([paper/main.pdf](paper/main.pdf)):

```bibtex
@misc{redwell2026ahs,
  title={Alluvial Holobiont Swarm: Zero-Write-LLM Self-Organizing Agent Memory with Immune Homeostasis and Formal TLA+ Safety Guarantees},
  author={redwell},
  year={2026},
  howpublished={\url{https://github.com/redwell/alluvial-holobiont-swarm}}
}
```

## License

Released under the [MIT License](LICENSE).
