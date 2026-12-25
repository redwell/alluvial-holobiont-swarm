# Reproducibility Guide

This guide provides exact, self-contained commands to reproduce:
1. Unit, public API, and TLA+ randomized fuzz tests
2. Exhaustive **TLA+ / TLC2** formal verification across all 4 configurations
3. Synthetic query-drift & dynamic ingestion benchmarks
4. Real-data benchmarks (**Step 1–4**, **Pub Step 1–2**, and **Issue #31** Peripheral Self-Tolerance)

---

## 1. Environment Setup

Requires **Python >= 3.11** (tested on Python 3.11 and 3.13) and **JDK 21+** (only for TLA+ / TLC2).

```bash
# Recommended: uv
uv sync

# Or standard pip
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For cloud LLM/embedding tracks (`--provider openai`), copy `.env.example` to `.env` and set `OPENAI_API_KEY`:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
```

For GPU open-weight tracks (`Qwen/Qwen3-Embedding-4B`, `BAAI/bge-reranker-v2-m3`, `cl-nagoya/ruri-v3-310m`, `google/gemma-4-12B-it`), install the optional benchmark extras on a CUDA host (e.g., Google Colab T4 / A100):

```bash
pip install -e ".[bench]"
```

> **Caching**: All dataset downloads, embedding matrices, LLM synthesis responses, and cross-encoder scores are cached deterministically under `.ahs_cache/` (gitignored). Re-running any benchmark with populated caches performs **zero** redundant API or GPU calls.

---

## 2. Unit, Public API, & Runtime Invariant Tests

```bash
uv run pytest -v
```

Verify the zero-API-key `LivingMemory` quickstart and wheel build:

```bash
uv run python examples/quickstart_local.py
uv run python -m build
```

---

## 3. TLA+ / TLC2 Formal Verification (All 4 Configurations)

Download the pinned `tla2tools.jar` release (`v1.8.0`):

```bash
mkdir -p .ahs_cache/tools
curl -fL -o .ahs_cache/tools/tla2tools.jar \
  https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
```

Run all 4 TLC2 model-checking configurations from `specs/`:

```bash
cd specs

# 1. Pre-Fix Regression Proof (EXPECTED: non-zero exit with counterexample trace)
java -XX:+UseParallelGC -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC \
  -workers auto -cleanup -deadlock -noGenerateSpecTE \
  -config AHS_Core_PreFix.cfg AHS_Core.tla

# 2. Safety + Action + Temporal Liveness (3 origins, no symmetry -> 0 errors)
java -XX:+UseParallelGC -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC \
  -workers auto -metadir /tmp/tlc_liveness -cleanup -deadlock -noGenerateSpecTE \
  -config AHS_Core_Liveness.cfg AHS_Core.tla

# 3. Clonal Speciation Energy Conservation & Tube Partitioning (2 origins x 2 clones -> 0 errors)
java -XX:+UseParallelGC -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC \
  -workers auto -metadir /tmp/tlc_speciation -cleanup -deadlock -noGenerateSpecTE \
  -config AHS_Core_Speciation.cfg AHS_Core.tla

# 4. 3-Strike Active T-Cell Apoptosis + Peripheral Self-Tolerance + Liveness (0 errors)
java -XX:+UseParallelGC -cp ../.ahs_cache/tools/tla2tools.jar tlc2.TLC \
  -workers auto -metadir /tmp/tlc_apoptosis -cleanup -deadlock -noGenerateSpecTE \
  -config AHS_Core_Apoptosis.cfg AHS_Core.tla
```

Expected verified state counts on `AHS_Core.tla` (`FIX_BUGS = TRUE`):
- `AHS_Core_Liveness.cfg`: `756,209` states generated / `35,364` distinct — **0 errors**
- `AHS_Core_Speciation.cfg`: `1,551,583` states generated / `71,943` distinct — **0 errors**
- `AHS_Core_Apoptosis.cfg`: `617,807` states generated / `56,892` distinct — **0 errors**

---

## 4. Synthetic Query-Drift & Dynamic Ingestion Benchmark (Offline, No API Key)

```bash
uv run python -m ahs.benchmarks --markdown-out docs/benchmark_report.md
```

---

## 5. Real-Data Benchmarks (Steps 1–4)

Every runner supports `--provider local` (fully offline smoke run, zero API keys) and `--provider openai` (full publication run with `text-embedding-3-small` + `gpt-4o-mini`, seed `2026`).

### Step 1/4: Cold-Start Out-of-Sample Calibration (`BEIR/SciFact` 5,183 docs / 300q & `JQaRA` 50q)
```bash
uv run python -m ahs.benchmarks.step1_runner \
  --provider openai --dim 1536 --markdown-out docs/bench_step1_report.md
```

### Step 2/4: Multi-Hop Reasoning, Credit Assignment & Sleep Bypass (`HotpotQA`)
```bash
uv run python -m ahs.benchmarks.step2_runner \
  --provider openai --dim 1536 --markdown-out docs/bench_step2_report.md
```

### Step 3/4: Vocabulary Drift, Polysemous Clonal Speciation & Honesty Spring (`BEIR/SciFact`)
```bash
uv run python -m ahs.benchmarks.step3_runner \
  --provider openai --dim 1536 --markdown-out docs/bench_step3_report.md
```

### Step 4/4: Dynamic Lifecycle Stress Test (`N=15` Revisions, Noise Culling, Superbloom)
```bash
uv run python -m ahs.benchmarks.step4_runner \
  --provider openai --dim 1536 --seed 2026 \
  --markdown-out docs/bench_step4_report.md \
  --summary-out docs/real_data_benchmark_results.md
```

---

## 6. Publication-Grade SOTA & Generalization Benchmarks (Pub Steps 1–2 & Issue #31)

### Pub Step 1/4: SOTA Baselines (`Hybrid + BGE Reranker`, `MemoryBank`) & Open-Weight `Gemma 4 12B` Showdown
```bash
# Offline cache-replay mode (after populating .ahs_cache/) or live GPU mode (--reranker-backend hf --track-b-backend hf)
uv run python -m ahs.benchmarks.pub_step1_runner \
  --provider openai --dim 1536 --seed 2026 \
  --reranker-backend hf --reranker-model BAAI/bge-reranker-v2-m3 \
  --track-b-backend hf --track-b-model google/gemma-4-12B-it \
  --markdown-out docs/pub_step1_sota_baselines.md \
  --json-out docs/pub_step1_sota_baselines.json
```

### Pub Step 2/4 & Issue #31: `N=45` Power, `Qwen3-Embedding-4B` + 3-Seed, `LongMemEval-S` (60q), & Japanese `JQaRA` (`ruri-v3` + `Gemma 4 12B`)

```bash
# Pillar 1 (OpenAI N=45 + Qwen3-Embedding-4B N=45 + Qwen3 3-Seed [2026,2027,2028]) + Pillar 2 (LongMemEval-S 60q)
uv run python -m ahs.benchmarks.pub_step2_runner \
  --provider openai --seed 2026 \
  --run-pillar1 --qwen3-backend hf --multiseed-seeds 2026,2027,2028 \
  --run-pillar2 --lme-max-per-type 30 \
  --reranker-backend hf --reranker-model BAAI/bge-reranker-v2-m3 \
  --markdown-out docs/pub_step2_generalization.md \
  --json-out docs/pub_step2_generalization.json

# Pillar 3: 100% Open-Weight Japanese JQaRA (ruri-v3-310m + ruri-v3-reranker-310m + Gemma 4 12B; zero commercial APIs)
uv run python -m ahs.benchmarks.pub_step2_runner \
  --no-run-pillar1 --no-run-pillar2 \
  --run-pillar3 --pillar3-backend hf --seed 2026 \
  --json-out .ahs_cache/reports/pillar3_ja.json
```

> **Note on Issue #31 Before/After Comparison**: `docs/pub_step2_generalization.md` preserves the pre-#31 baseline (`main@0f0672a`) for ablation transparency, while `docs/issue31_autoimmune_fix.md` records the exact Before/After deltas and paired significance tests after introducing Peripheral Self-Tolerance.

---

## 7. Reproducing Preprint Figures & PDF (`paper/`)

All four figures in `paper/figures/` are generated deterministically from the committed JSON artifacts (`docs/pub_step1_sota_baselines.json`, `docs/pub_step2_generalization.json`, `docs/issue31_autoimmune_fix.json`) with zero API calls:

```bash
# Regenerate all PDF/PNG figures from committed JSONs
uv run --with matplotlib python paper/scripts/generate_figures.py

# Compile paper/main.pdf (requires pdflatex + bibtex; compatible with minimal BasicTeX / arXiv TeXLive)
make -C paper pdf
```

---

## 8. Pinned Datasets & Model Versions

| Track | Dataset | Embedder(s) | Reranker | Synthesis / Judge LLM |
| :--- | :--- | :--- | :--- | :--- |
| Step 1–4 / Pub Step 1 | `BEIR/SciFact` (5,183 docs), `HotpotQA`, `JQaRA` | `text-embedding-3-small` (`d=1536`) | `BAAI/bge-reranker-v2-m3` | `gpt-4o-mini`, `google/gemma-4-12B-it` (`nf4`) |
| Pub Step 2 Pillar 1 & #31 | `BEIR/SciFact` (`N=45` & 3-seed `N=15`) | `text-embedding-3-small`, `Qwen/Qwen3-Embedding-4B` | `BAAI/bge-reranker-v2-m3` | `gpt-4o-mini` |
| Pub Step 2 Pillar 2 | `xiaowu0162/longmemeval-cleaned` (`LongMemEval-S`, 60q) | `text-embedding-3-small` | `BAAI/bge-reranker-v2-m3` (`max_length=1024`) | `gpt-4o-mini` |
| Pub Step 2 Pillar 3 | `hotchpotch/JQaRA` (4,988 passages, `N=25` rev) | `cl-nagoya/ruri-v3-310m`, `Qwen/Qwen3-Embedding-4B` | `cl-nagoya/ruri-v3-reranker-310m` | `google/gemma-4-12B-it` (`nf4`) |
