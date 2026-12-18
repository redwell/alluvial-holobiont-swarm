# Query-Drift & Dynamic Document Influx Benchmark Report

- **Embedding Dimension**: `64` | **Base Seed**: `2026`
- **Evaluated Scenarios**:
  1. **Holobiont Complementary Team Formation** (6 redundant concept copies vs `Concept + Impl + Exception` assembly)
  2. **Progressive & Shock Query Drift** (terminology shifts up to `82°` amidst 64 competing homonym distractors)
  3. **300-Step Dynamic Lifecycle** (`v1 -> v2` spec revision with 83% lexical overlap + `132` ephemeral Slack noise logs + `300`-step dormant Black-Swan crisis)

## 1. Core 4-Metric Summary

| Retriever Model | ① Holobiont Coverage (Full 3/3) | ② Post-Drift Recall@3 (Recovery) | ③ Stale & Noise Suppression (v2+Guide) | ④ Superbloom Recall (t=300) | Composite Score | Active Search Pool |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 33.3% (0%) | 0.0% (Unrecovered) | 50.0% (0%) | 100.0% | 45.8% | 100.0% |
| Recency-Weighted RAG | 33.3% (0%) | 0.0% (Unrecovered) | 50.0% (0%) | 75.0% | 39.6% | 100.0% |
| Static Graph + MMR RAG | 100.0% (100%) | 0.0% (Unrecovered) | 100.0% (100%) | 100.0% | 75.0% | 100.0% |
| **Alluvial Holobiont Swarm (AHS)** | **91.7%** (75%) | **91.7%** (1 ep) | **100.0%** (96%) | **100.0%** | **95.8%** | 33.5% |

## 2. Query-Drift Recall Trajectory by Epoch

| Epoch (Drift Angle) | Static Top-K Vector RAG | Recency-Weighted RAG | Static Graph + MMR RAG | Alluvial Holobiont Swarm (AHS) |
| :--- | :---: | :---: | :---: | :---: |
| Ep 01 (`0°`) | 100.0% | 100.0% | 100.0% | 100.0% |
| Ep 02 (`22°`) | 100.0% | 100.0% | 100.0% | 100.0% |
| Ep 03 (`42°`) | 100.0% | 100.0% | 100.0% | 100.0% |
| Ep 04 (`60°`) | 100.0% | 100.0% | 100.0% | 100.0% |
| Ep 05 (`82°`) *(Shock)* | 0.0% | 0.0% | 0.0% | 100.0% |
| Ep 06 (`82°`) | 0.0% | 0.0% | 0.0% | 100.0% |
| Ep 07 (`82°`) | 0.0% | 0.0% | 0.0% | 100.0% |
| Ep 08 (`82°`) | 0.0% | 0.0% | 0.0% | 93.8% |
| Ep 09 (`82°`) | 0.0% | 0.0% | 0.0% | 87.5% |
| Ep 10 (`82°`) | 0.0% | 0.0% | 0.0% | 93.8% |
