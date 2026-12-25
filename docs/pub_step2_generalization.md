# Pub Step 2/4 (Issue #27): 統計的検出力・外部公認 LongMemEval・日本語完全オープンウェイト一般化検証レポート

本レポートはプレプリント査読の 4 大懸念（サンプルサイズ `N=15`・自作ベンチマーク依存・商用 Embedding 依存・英語単一言語依存）を定量的に検証した結果をまとめたものである。

## 1. Pillar 1: 統計的検出力の強化（`N=45` 独立改訂コホート ＋ `N=15` × 3シード再現性）＆ 英語オープンウェイト Embedding 追試

### 1A. BEIR/SciFact `N=45`（OpenAI `text-embedding-3-small`）

- **Track**: `Pillar 1A: BEIR/SciFact N=45 (OpenAI text-embedding-3-small)` | LLM=`gpt-4o-mini` | Reranker=`BAAI/bge-reranker-v2-m3` | Docs=`5183 -> 5353` | Cohorts=`R=20, Rev=45, BS=25` | Zero-Leak=`PASS (0)` | `read_only`=`PASS` | TLA+=`22/22`

| System | v2 R@3 (±SEM) | Stale v1 | Noise | Clean Slot | v2 Acc (±SEM) | BS R@3 (Recov) | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 64.4% (±7.2) | 31.1% | 97.8% | 25.9% | 60.0% (±7.4) | 62.0% (100.0%) | 64.2% | 0.0% | 1.06 | 8.38 |
| Recency-Weighted RAG | 64.4% (±7.2) | 15.6% | 100.0% | 25.9% | 60.0% (±7.4) | 62.0% (100.0%) | 64.2% | 0.0% | 1.02 | 9.56 |
| Static Graph + MMR (λ=0.70) | 66.7% (±7.1) | 2.2% | 100.0% | 32.6% | 62.2% (±7.3) | 60.0% (96.8%) | 56.7% | 0.0% | 3.46 | 9.51 |
| BM25 + Dense Hybrid (RRF) | 64.4% (±7.2) | 24.4% | 100.0% | 24.4% | 60.0% (±7.4) | 64.0% (103.2%) | 71.7% | 0.0% | 6.99 | 8.87 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 88.9% (±4.7) | 33.3% | 66.7% | 50.4% | 84.4% (±5.5) | 58.0% (93.5%) | 73.3% | 0.0% | 293.96 | 9.06 |
| MemoryBank (Ebbinghaus) | 26.7% (±6.7) | 2.2% | 100.0% | 10.4% | 22.2% (±6.3) | 36.0% (58.1%) | 56.7% | 0.0% | 1.04 | 5.14 |
| **AHS [Lean]** | 64.4% (±7.2) | 17.8% | 4.4% | 92.6% | 62.2% (±7.3) | 52.0% (83.9%) | 66.7% | 98.4% | 1.07 | 6.10 |
| **AHS [Full]** | 64.4% (±7.2) | 17.8% | 4.4% | 92.6% | 60.0% (±7.4) | 52.0% (83.9%) | 66.7% | 98.4% | 1.11 | 6.40 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 64.4% (±7.2) | 20.0% | 2.2% | 92.6% | 62.2% (±7.3) | 58.0% (93.5%) | 66.7% | 98.4% | 44.57 | 6.49 |

#### 統計的検定結果（`N=45`, Paired Bootstrap 95% CI / Exact McNemar / Wilcoxon）

| Comparison | Metric | N | Mean A | Mean B | Δ (A − B) [95% Bootstrap CI] | Bootstrap p | Formal Test | Test p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| AHS [Full] vs Static Top-K Vector RAG | `v2_r3` | 45 | 64.4% | 64.4% | +0.0pt [-17.8, +17.8] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `v2_acc` | 45 | 60.0% | 60.0% | +0.0pt [-17.8, +17.8] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `clean_slot` | 45 | 92.6% | 25.9% | +66.7pt [+59.3, +74.1] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `v2_acc` | 45 | 60.0% | 22.2% | +37.8pt [+20.0, +55.6] | `0.0002***` | McNemar (exact) | `0.0005***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `bs_r3` | 25 | 52.0% | 36.0% | +16.0pt [+4.0, +32.0] | `0.0238*` | Wilcoxon (exact) | `0.1250n.s.` |
| AHS [Full] vs Hybrid + Reranker (bge-reranker-v2-m3) | `v2_acc` | 45 | 60.0% | 84.4% | -24.4pt [-40.0, -8.9] | `0.0032**` | McNemar (exact) | `0.0074**` |
| AHS [Full] vs Hybrid + Reranker (bge-reranker-v2-m3) | `clean_slot` | 45 | 92.6% | 50.4% | +42.2pt [+32.6, +51.1] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_r3` | 45 | 64.4% | 64.4% | +0.0pt [-17.8, +17.8] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_acc` | 45 | 62.2% | 60.0% | +2.2pt [-15.6, +20.0] | `0.9073n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `clean_slot` | 45 | 92.6% | 25.9% | +66.7pt [+59.3, +74.1] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `v2_acc` | 45 | 62.2% | 22.2% | +40.0pt [+22.2, +57.8] | `0.0002***` | McNemar (exact) | `0.0003***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `bs_r3` | 25 | 52.0% | 36.0% | +16.0pt [+4.0, +32.0] | `0.0238*` | Wilcoxon (exact) | `0.1250n.s.` |
| AHS [Lean] vs Hybrid + Reranker (bge-reranker-v2-m3) | `v2_acc` | 45 | 62.2% | 84.4% | -22.2pt [-37.8, -6.7] | `0.0050**` | McNemar (exact) | `0.0129*` |
| AHS [Lean] vs Hybrid + Reranker (bge-reranker-v2-m3) | `clean_slot` | 45 | 92.6% | 50.4% | +42.2pt [+32.6, +51.1] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |

### 1B. BEIR/SciFact `N=45`（オープンウェイト `Qwen/Qwen3-Embedding-4B`, Apache 2.0）

- **Track**: `Pillar 1B: BEIR/SciFact N=45 (Qwen/Qwen3-Embedding-4B)` | LLM=`gpt-4o-mini` | Reranker=`BAAI/bge-reranker-v2-m3` | Docs=`5183 -> 5353` | Cohorts=`R=20, Rev=45, BS=25` | Zero-Leak=`PASS (0)` | `read_only`=`PASS` | TLA+=`22/22`

| System | v2 R@3 (±SEM) | Stale v1 | Noise | Clean Slot | v2 Acc (±SEM) | BS R@3 (Recov) | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% (±6.7) | 33.3% | 93.3% | 31.1% | 68.9% (±7.0) | 78.0% (100.0%) | 67.5% | 0.0% | 1.57 | 9.44 |
| Recency-Weighted RAG | 66.7% (±7.1) | 8.9% | 97.8% | 25.2% | 62.2% (±7.3) | 70.0% (89.7%) | 67.5% | 0.0% | 1.75 | 10.63 |
| Static Graph + MMR (λ=0.70) | 66.7% (±7.1) | 17.8% | 88.9% | 34.1% | 62.2% (±7.3) | 74.0% (94.9%) | 70.0% | 0.0% | 7.61 | 8.89 |
| BM25 + Dense Hybrid (RRF) | 64.4% (±7.2) | 28.9% | 97.8% | 25.2% | 60.0% (±7.4) | 68.0% (87.2%) | 71.7% | 0.0% | 9.07 | 8.65 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 91.1% (±4.3) | 35.6% | 73.3% | 49.6% | 86.7% (±5.1) | 58.0% (74.4%) | 71.7% | 0.0% | 294.22 | 9.53 |
| MemoryBank (Ebbinghaus) | 35.6% (±7.2) | 11.1% | 100.0% | 14.8% | 33.3% (±7.1) | 50.0% (64.1%) | 74.2% | 0.0% | 1.51 | 6.87 |
| **AHS [Lean]** | 57.8% (±7.4) | 37.8% | 0.0% | 87.4% | 53.3% (±7.5) | 70.0% (89.7%) | 71.7% | 98.2% | 2.36 | 4.89 |
| **AHS [Full]** | 55.6% (±7.5) | 35.6% | 0.0% | 88.1% | 51.1% (±7.5) | 70.0% (89.7%) | 71.7% | 98.2% | 2.06 | 4.77 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 57.8% (±7.4) | 28.9% | 0.0% | 90.4% | 53.3% (±7.5) | 72.0% (92.3%) | 71.7% | 98.2% | 54.91 | 4.91 |

#### 統計的検定結果（`Qwen3-Embedding-4B`, `N=45`）

| Comparison | Metric | N | Mean A | Mean B | Δ (A − B) [95% Bootstrap CI] | Bootstrap p | Formal Test | Test p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| AHS [Full] vs Static Top-K Vector RAG | `v2_r3` | 45 | 55.6% | 73.3% | -17.8pt [-37.8, +2.2] | `0.1136n.s.` | McNemar (exact) | `0.1516n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `v2_acc` | 45 | 51.1% | 68.9% | -17.8pt [-37.8, +2.2] | `0.1136n.s.` | McNemar (exact) | `0.1516n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `clean_slot` | 45 | 88.1% | 31.1% | +57.0pt [+46.7, +66.7] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `v2_acc` | 45 | 51.1% | 33.3% | +17.8pt [-4.4, +37.8] | `0.1254n.s.` | McNemar (exact) | `0.1516n.s.` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `bs_r3` | 25 | 70.0% | 50.0% | +20.0pt [+0.0, +40.0] | `0.0630n.s.` | Wilcoxon (exact) | `0.1250n.s.` |
| AHS [Full] vs Hybrid + Reranker (bge-reranker-v2-m3) | `v2_acc` | 45 | 51.1% | 86.7% | -35.6pt [-51.1, -20.0] | `0.0002***` | McNemar (exact) | `0.0004***` |
| AHS [Full] vs Hybrid + Reranker (bge-reranker-v2-m3) | `clean_slot` | 45 | 88.1% | 49.6% | +38.5pt [+28.9, +48.1] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_r3` | 45 | 57.8% | 73.3% | -15.6pt [-35.6, +4.4] | `0.1622n.s.` | McNemar (exact) | `0.2100n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_acc` | 45 | 53.3% | 68.9% | -15.6pt [-35.6, +4.4] | `0.1622n.s.` | McNemar (exact) | `0.2100n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `clean_slot` | 45 | 87.4% | 31.1% | +56.3pt [+46.7, +65.9] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `v2_acc` | 45 | 53.3% | 33.3% | +20.0pt [+0.0, +40.0] | `0.0736n.s.` | McNemar (exact) | `0.0931n.s.` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `bs_r3` | 25 | 70.0% | 50.0% | +20.0pt [+0.0, +40.0] | `0.0630n.s.` | Wilcoxon (exact) | `0.1250n.s.` |
| AHS [Lean] vs Hybrid + Reranker (bge-reranker-v2-m3) | `v2_acc` | 45 | 53.3% | 86.7% | -33.3pt [-48.9, -17.8] | `0.0002***` | McNemar (exact) | `0.0007***` |
| AHS [Lean] vs Hybrid + Reranker (bge-reranker-v2-m3) | `clean_slot` | 45 | 87.4% | 49.6% | +37.8pt [+28.1, +46.7] | `0.0002***` | Wilcoxon (normal_approx) | `<0.0001***` |

### 1C. 3 シード再現性検証（`Qwen/Qwen3-Embedding-4B`, `N=15` × seeds=`[2026, 2027, 2028]`）

| System | v2 R@3 (Mean±SD) | v2 Acc (Mean±SD) | Clean Slot (Mean±SD) | Noise (Mean±SD) | BS R@3 (Mean±SD) | Compress | Ans/10k (Mean±SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 62.2% ±21.4 | 55.6% ±16.8 | 21.5% ±8.4 | 100.0% ±0.0 | 72.6% ±2.3 | 0.0% | 8.51 ±1.31 |
| Recency-Weighted RAG | 57.8% ±13.9 | 51.1% ±10.2 | 19.3% ±4.6 | 100.0% ±0.0 | 64.3% ±10.2 | 0.0% | 9.07 ±1.13 |
| Static Graph + MMR (λ=0.70) | 66.7% ±20.0 | 60.0% ±13.3 | 31.1% ±11.8 | 95.6% ±3.8 | 68.9% ±7.4 | 0.0% | 9.29 ±0.38 |
| BM25 + Dense Hybrid (RRF) | 55.6% ±21.4 | 48.9% ±15.4 | 19.3% ±6.8 | 97.8% ±3.8 | 67.4% ±3.2 | 0.0% | 8.01 ±1.18 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 100.0% ±0.0 | 86.7% ±6.7 | 62.2% ±4.4 | 66.7% ±11.5 | 65.7% ±2.8 | 0.0% | 8.57 ±1.63 |
| MemoryBank (Ebbinghaus) | 31.1% ±13.9 | 26.7% ±13.3 | 10.4% ±4.6 | 100.0% ±0.0 | 38.5% ±9.1 | 0.0% | 5.71 ±2.42 |
| **AHS [Lean]** | 71.1% ±13.9 | 57.8% ±13.9 | 88.9% ±0.0 | 4.4% ±3.8 | 70.5% ±7.2 | 98.8% | 6.15 ±1.76 |
| **AHS [Full]** | 71.1% ±13.9 | 57.8% ±13.9 | 88.9% ±2.2 | 4.4% ±3.8 | 70.5% ±7.2 | 98.8% | 6.07 ±1.82 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 71.1% ±13.9 | 62.2% ±10.2 | 91.9% ±2.6 | 0.0% ±0.0 | 67.3% ±4.5 | 98.8% | 6.45 ±1.47 |

## 2. Pillar 2: 外部公認ベンチマーク `LongMemEval` 検証（精度 vs 書き込み＋検索トータルコスト）

- **Dataset**: `LongMemEval-S (xiaowu0162/longmemeval-cleaned)` (`Total=60q`: Knowledge-Update=`30q`, Multi-Session=`30q`)
- **Models**: Embedder=`text-embedding-3-small` | Reranker=`BAAI/bge-reranker-v2-m3` (`max_length=1024`) | Synthesis LLM=`gpt-4o-mini` | Judge=`LLM-as-a-Judge (gpt-4o-mini)`
- **実験条件の開示（Cold-Start & Session Truncation Budget）**: LongMemEval-S は 1 ユーザー当たり 1 問のみの単発コールドスタート評価（事前オンライン検索・引用フィードバック 0 回）であるため、AHS は活性プール `100%` のまま **Cone-Preserving Tangent GS マルチホップ多様性＋林冠吸収閾値（`AHS [Cone-Tangent GS]`）** のみを分離評価している（動的淘汰・ノイズ免疫は Pillar 1 / 3 で評価）。また全 7 手法の入出力プロンプト上限を揃えるため各セッション本文を先頭 **`max_session_chars=3200` 文字** で一律打ち切りした（長文の応答ターンを含む LongMemEval-S では `33/60` 問で `>=1` 個の正解ターン、`8/60` 問で全正解ターンが打ち切り対象となり生セッション系の絶対正答率上限を抑えるが、全 7 手法・全モデルで完全同一コンテキスト条件を保証している）。

| System | Overall Session R@5 | Overall NDCG@5 | Overall QA Acc (±SEM) | KU R@5 | KU QA Acc | MS R@5 | MS QA Acc | Active Pool | Write LLM Calls/User | Write Tok/User | Read Tok/q | Total Tok/q (1q/User) | Eff Lat ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 94.0% | 90.9% | 21.7% (±5.4) | 93.3% | 30.0% | 94.7% | 13.3% | 100.0% | 0.0 | 0 | 4108 | 4108 | 0.08 |
| Recency-Weighted RAG | 89.7% | 87.7% | 28.3% (±5.9) | 85.0% | 43.3% | 94.4% | 13.3% | 100.0% | 0.0 | 0 | 4085 | 4085 | 0.08 |
| BM25 + Dense Hybrid (RRF) | 80.5% | 78.8% | 21.7% (±5.4) | 83.3% | 36.7% | 77.7% | 6.7% | 100.0% | 0.0 | 0 | 4132 | 4132 | 0.22 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 76.4% | 76.7% | 28.3% (±5.9) | 83.3% | 40.0% | 69.5% | 16.7% | 100.0% | 0.0 | 0 | 4171 | 4171 | 783.27 |
| Mem0-Style (Write-LLM Extract) | 93.3% | 91.3% | 51.7% (±6.5) | 88.3% | 63.3% | 98.3% | 40.0% | 100.0% | 47.3 | 40499 | 618 | 41118 | 0.29 |
| **AHS [Cone-Tangent GS]** | 85.4% | 84.7% | 28.3% (±5.9) | 81.7% | 40.0% | 89.1% | 16.7% | 100.0% | 0.0 | 0 | 3267 | 3267 | 0.75 |
| **AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3)** | 83.2% | 84.0% | 25.0% (±5.6) | 83.3% | 40.0% | 83.1% | 10.0% | 100.0% | 0.0 | 0 | 3322 | 3322 | 187.81 |

### LongMemEval 統計的検定結果

| Comparison | Metric | N | Mean A | Mean B | Δ (A − B) [95% Bootstrap CI] | Bootstrap p | Formal Test | Test p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| AHS [Cone-Tangent GS] vs Static Top-K Vector RAG | `qa_acc` | 60 | 28.3% | 21.7% | +6.7pt [+1.7, +13.3] | `0.0362*` | McNemar (exact) | `0.1250n.s.` |
| AHS [Cone-Tangent GS] vs Static Top-K Vector RAG | `session_r5` | 60 | 85.4% | 94.0% | -8.7pt [-13.3, -4.6] | `0.0002***` | Wilcoxon (exact) | `0.0002***` |
| AHS [Cone-Tangent GS] vs Hybrid + Reranker (bge-reranker-v2-m3) | `qa_acc` | 60 | 28.3% | 28.3% | +0.0pt [-10.0, +10.0] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Cone-Tangent GS] vs Hybrid + Reranker (bge-reranker-v2-m3) | `session_r5` | 60 | 85.4% | 76.4% | +8.9pt [+1.9, +16.4] | `0.0126*` | Wilcoxon (exact) | `0.0230*` |
| AHS [Cone-Tangent GS] vs Mem0-Style (Write-LLM Extract) | `qa_acc` | 60 | 28.3% | 51.7% | -23.3pt [-35.0, -11.7] | `0.0002***` | McNemar (exact) | `0.0005***` |
| AHS [Cone-Tangent GS] vs Mem0-Style (Write-LLM Extract) | `session_r5` | 60 | 85.4% | 93.3% | -8.0pt [-13.4, -2.7] | `0.0030**` | Wilcoxon (exact) | `0.0149*` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Static Top-K Vector RAG | `qa_acc` | 60 | 25.0% | 21.7% | +3.3pt [-5.0, +11.7] | `0.5285n.s.` | McNemar (exact) | `0.6875n.s.` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Static Top-K Vector RAG | `session_r5` | 60 | 83.2% | 94.0% | -10.8pt [-15.4, -6.7] | `0.0002***` | Wilcoxon (exact) | `<0.0001***` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Hybrid + Reranker (bge-reranker-v2-m3) | `qa_acc` | 60 | 25.0% | 28.3% | -3.3pt [-11.7, +5.0] | `0.5515n.s.` | McNemar (exact) | `0.6875n.s.` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Hybrid + Reranker (bge-reranker-v2-m3) | `session_r5` | 60 | 83.2% | 76.4% | +6.8pt [+1.2, +12.8] | `0.0178*` | Wilcoxon (exact) | `0.0424*` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Mem0-Style (Write-LLM Extract) | `qa_acc` | 60 | 25.0% | 51.7% | -26.7pt [-38.3, -16.6] | `0.0002***` | McNemar (exact) | `<0.0001***` |
| AHS [Cone-Tangent GS] + Reranker (bge-reranker-v2-m3) vs Mem0-Style (Write-LLM Extract) | `session_r5` | 60 | 83.2% | 93.3% | -10.1pt [-15.6, -4.7] | `0.0004***` | Wilcoxon (exact) | `0.0027**` |

## 3. Pillar 3: 日本語ダイナミック・ライフサイクル検証（`JQaRA` 4,988文書・完全オープンウェイト構成）

- **評価注記**: 複数正解パッセージを持つ JQaRA の `BS R@3` および `Routine` は `Hit@3`（Top-3 内に正解パッセージを 1 件以上含む割合、厳格二値のため統計検定は Exact McNemar を適用）として算出。また `Ans/10k Tok` は英語トラックと同一の簡易推定（`4文字 = 1 pseudo-token`）を用いているため、日本語の絶対値は英語比で約 3 倍高く算出されるが、同一トラック内の相対比較には影響しない。

### 3A. 日本語特化 Embedding (`cl-nagoya/ruri-v3-310m`) + `ruri-v3-reranker-310m` + `Gemma 4 12B`

- **Track**: `Pillar 3A: JA ruri-v3-310m + Gemma 4 12B` | LLM=`google/gemma-4-12B-it` | Reranker=`cl-nagoya/ruri-v3-reranker-310m` | Docs=`4988 -> 5093` | Cohorts=`R=10, Rev=25, BS=15` | Zero-Leak=`PASS (0)` | `read_only`=`PASS` | TLA+=`16/16`
- **Open-Weight LLM JSON 引用遵守率**: **`100.0%`** (strict=`370`, extracted=`0`, failed=`0`, precision=`nf4`, device=`Tesla T4`)

| System | v2 R@3 (±SEM) | Stale v1 | Noise | Clean Slot | v2 Acc (±SEM) | BS R@3 (Recov) | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 64.0% (±9.8) | 12.0% | 100.0% | 24.0% | 52.0% (±10.2) | 93.3% (100.0%) | 90.0% | 0.0% | 1.85 | 18.60 |
| Recency-Weighted RAG | 8.0% (±5.5) | 0.0% | 100.0% | 2.7% | 8.0% (±5.5) | 60.0% (64.3%) | 40.0% | 0.0% | 1.98 | 3.08 |
| Static Graph + MMR (λ=0.70) | 24.0% (±8.7) | 32.0% | 92.0% | 44.0% | 24.0% (±8.7) | 93.3% (100.0%) | 50.0% | 0.0% | 7.63 | 8.71 |
| BM25 + Dense Hybrid (RRF) | 56.0% (±10.1) | 8.0% | 100.0% | 18.7% | 44.0% (±10.1) | 93.3% (100.0%) | 90.0% | 0.0% | 20.76 | 16.24 |
| Hybrid + Reranker (ruri-v3-reranker-310m) | 92.0% (±5.5) | 8.0% | 92.0% | 32.0% | 76.0% (±8.7) | 100.0% (107.1%) | 90.0% | 0.0% | 220.97 | 27.28 |
| MemoryBank (Ebbinghaus) | 12.0% (±6.6) | 0.0% | 100.0% | 4.0% | 12.0% (±6.6) | 0.0% (0.0%) | 60.0% | 0.0% | 2.62 | 4.64 |
| **AHS [Lean]** | 84.0% (±7.5) | 24.0% | 48.0% | 74.7% | 76.0% (±8.7) | 93.3% (100.0%) | 80.0% | 98.8% | 2.90 | 23.45 |
| **AHS [Full]** | 84.0% (±7.5) | 24.0% | 48.0% | 69.3% | 76.0% (±8.7) | 93.3% (100.0%) | 90.0% | 98.8% | 2.15 | 23.83 |
| **AHS [Lean] + Reranker (ruri-v3-reranker-310m)** | 84.0% (±7.5) | 20.0% | 24.0% | 80.0% | 72.0% (±9.2) | 93.3% (100.0%) | 80.0% | 98.8% | 59.46 | 23.86 |

#### 統計的検定結果（`ruri-v3-310m`, `N=25`）

| Comparison | Metric | N | Mean A | Mean B | Δ (A − B) [95% Bootstrap CI] | Bootstrap p | Formal Test | Test p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| AHS [Full] vs Static Top-K Vector RAG | `v2_r3` | 25 | 84.0% | 64.0% | +20.0pt [-8.0, +48.0] | `0.2042n.s.` | McNemar (exact) | `0.2668n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `v2_acc` | 25 | 76.0% | 52.0% | +24.0pt [+0.0, +48.0] | `0.1000n.s.` | McNemar (exact) | `0.1460n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `clean_slot` | 25 | 69.3% | 24.0% | +45.3pt [+30.7, +60.0] | `0.0002***` | Wilcoxon (exact) | `<0.0001***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `v2_acc` | 25 | 76.0% | 12.0% | +64.0pt [+40.0, +84.0] | `0.0002***` | McNemar (exact) | `0.0001***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `bs_r3` | 15 | 93.3% | 0.0% | +93.3pt [+80.0, +100.0] | `0.0002***` | McNemar (exact) | `0.0001***` |
| AHS [Full] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `v2_acc` | 25 | 76.0% | 76.0% | +0.0pt [-20.0, +20.0] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Full] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `clean_slot` | 25 | 69.3% | 32.0% | +37.3pt [+24.0, +50.7] | `0.0002***` | Wilcoxon (exact) | `<0.0001***` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_r3` | 25 | 84.0% | 64.0% | +20.0pt [-8.0, +48.0] | `0.2042n.s.` | McNemar (exact) | `0.2668n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_acc` | 25 | 76.0% | 52.0% | +24.0pt [+0.0, +48.0] | `0.1000n.s.` | McNemar (exact) | `0.1460n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `clean_slot` | 25 | 74.7% | 24.0% | +50.7pt [+38.7, +64.0] | `0.0002***` | Wilcoxon (exact) | `<0.0001***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `v2_acc` | 25 | 76.0% | 12.0% | +64.0pt [+40.0, +84.0] | `0.0002***` | McNemar (exact) | `0.0001***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `bs_r3` | 15 | 93.3% | 0.0% | +93.3pt [+80.0, +100.0] | `0.0002***` | McNemar (exact) | `0.0001***` |
| AHS [Lean] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `v2_acc` | 25 | 76.0% | 76.0% | +0.0pt [-20.0, +20.0] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Lean] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `clean_slot` | 25 | 74.7% | 32.0% | +42.7pt [+32.0, +53.3] | `0.0002***` | Wilcoxon (exact) | `<0.0001***` |

### 3B. 日英共通 Embedding (`Qwen/Qwen3-Embedding-4B`) + `ruri-v3-reranker-310m` + `Gemma 4 12B`

- **Track**: `Pillar 3B: JA Qwen3-Embedding-4B + Gemma 4 12B` | LLM=`google/gemma-4-12B-it` | Reranker=`cl-nagoya/ruri-v3-reranker-310m` | Docs=`4988 -> 5093` | Cohorts=`R=10, Rev=25, BS=15` | Zero-Leak=`PASS (0)` | `read_only`=`PASS` | TLA+=`16/16`
- **Open-Weight LLM JSON 引用遵守率**: **`100.0%`** (strict=`684`, extracted=`0`, failed=`0`, precision=`nf4`, device=`Tesla T4`)

| System | v2 R@3 (±SEM) | Stale v1 | Noise | Clean Slot | v2 Acc (±SEM) | BS R@3 (Recov) | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 60.0% (±10.0) | 24.0% | 92.0% | 22.7% | 52.0% (±10.2) | 93.3% (100.0%) | 90.0% | 0.0% | 4.70 | 18.48 |
| Recency-Weighted RAG | 56.0% (±10.1) | 4.0% | 100.0% | 18.7% | 48.0% (±10.2) | 93.3% (100.0%) | 90.0% | 0.0% | 4.42 | 17.60 |
| Static Graph + MMR (λ=0.70) | 76.0% (±8.7) | 16.0% | 96.0% | 30.7% | 72.0% (±9.2) | 93.3% (100.0%) | 90.0% | 0.0% | 23.29 | 25.47 |
| BM25 + Dense Hybrid (RRF) | 48.0% (±10.2) | 8.0% | 96.0% | 17.3% | 36.0% (±9.8) | 93.3% (100.0%) | 90.0% | 0.0% | 21.15 | 13.29 |
| Hybrid + Reranker (ruri-v3-reranker-310m) | 84.0% (±7.5) | 8.0% | 92.0% | 29.3% | 68.0% (±9.5) | 100.0% (107.1%) | 90.0% | 0.0% | 217.54 | 24.47 |
| MemoryBank (Ebbinghaus) | 40.0% (±10.0) | 0.0% | 100.0% | 14.7% | 36.0% (±9.8) | 93.3% (100.0%) | 80.0% | 0.0% | 5.00 | 13.49 |
| **AHS [Lean]** | 80.0% (±8.2) | 32.0% | 64.0% | 57.3% | 72.0% (±9.2) | 93.3% (100.0%) | 80.0% | 98.1% | 10.52 | 26.56 |
| **AHS [Full]** | 76.0% (±8.7) | 28.0% | 52.0% | 60.0% | 72.0% (±9.2) | 93.3% (100.0%) | 80.0% | 98.1% | 8.90 | 27.56 |
| **AHS [Lean] + Reranker (ruri-v3-reranker-310m)** | 84.0% (±7.5) | 16.0% | 60.0% | 61.3% | 72.0% (±9.2) | 93.3% (100.0%) | 80.0% | 98.1% | 50.87 | 27.01 |

#### 統計的検定結果（`Qwen3-Embedding-4B` 日本語, `N=25`）

| Comparison | Metric | N | Mean A | Mean B | Δ (A − B) [95% Bootstrap CI] | Bootstrap p | Formal Test | Test p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| AHS [Full] vs Static Top-K Vector RAG | `v2_r3` | 25 | 76.0% | 60.0% | +16.0pt [-12.0, +44.0] | `0.3452n.s.` | McNemar (exact) | `0.4240n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `v2_acc` | 25 | 72.0% | 52.0% | +20.0pt [-8.0, +48.0] | `0.2332n.s.` | McNemar (exact) | `0.3018n.s.` |
| AHS [Full] vs Static Top-K Vector RAG | `clean_slot` | 25 | 60.0% | 22.7% | +37.3pt [+21.3, +53.3] | `0.0002***` | Wilcoxon (exact) | `0.0003***` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `v2_acc` | 25 | 72.0% | 36.0% | +36.0pt [+8.0, +60.0] | `0.0144*` | McNemar (exact) | `0.0352*` |
| AHS [Full] vs MemoryBank (Ebbinghaus) | `bs_r3` | 15 | 93.3% | 93.3% | +0.0pt [+0.0, +0.0] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Full] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `v2_acc` | 25 | 72.0% | 68.0% | +4.0pt [-20.0, +28.0] | `0.8689n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Full] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `clean_slot` | 25 | 60.0% | 29.3% | +30.7pt [+16.0, +45.3] | `0.0002***` | Wilcoxon (exact) | `0.0005***` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_r3` | 25 | 80.0% | 60.0% | +20.0pt [-8.0, +48.0] | `0.2310n.s.` | McNemar (exact) | `0.3018n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `v2_acc` | 25 | 72.0% | 52.0% | +20.0pt [-12.0, +52.0] | `0.2696n.s.` | McNemar (exact) | `0.3323n.s.` |
| AHS [Lean] vs Static Top-K Vector RAG | `clean_slot` | 25 | 57.3% | 22.7% | +34.7pt [+20.0, +49.3] | `0.0002***` | Wilcoxon (exact) | `0.0004***` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `v2_acc` | 25 | 72.0% | 36.0% | +36.0pt [+4.0, +64.0] | `0.0256*` | McNemar (exact) | `0.0490*` |
| AHS [Lean] vs MemoryBank (Ebbinghaus) | `bs_r3` | 15 | 93.3% | 93.3% | +0.0pt [+0.0, +0.0] | `1.0000n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Lean] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `v2_acc` | 25 | 72.0% | 68.0% | +4.0pt [-20.0, +28.0] | `0.8713n.s.` | McNemar (exact) | `1.0000n.s.` |
| AHS [Lean] vs Hybrid + Reranker (ruri-v3-reranker-310m) | `clean_slot` | 25 | 57.3% | 29.3% | +28.0pt [+14.7, +41.3] | `0.0002***` | Wilcoxon (exact) | `0.0009***` |

## 4. 検証考察と正直なトレードオフ（Honest Findings & Limitations）

### 4.1 Pillar 1 の考察（統計的検出力と高密度スケーリング限界）
- **統計的優位性の確立 (`N=45`, OpenAI)**: `AHS [Full]` の `Clean Slot` は `92.6%` （`Static Top-K` `25.9%` 比 `+66.7pt` [Wilcoxon `p <0.0001***`]、`Hybrid + Reranker` `50.4%` 比 `+42.2pt` [Wilcoxon `p <0.0001***`]）、ノイズ混入率 `4.4%`（非 AHS ベースライン `66.7%–100.0%`）を達成。`MemoryBank` に対しても `v2 Acc` `60.0%` vs `22.2%` で有意に勝利（Exact McNemar `p = 0.0005***`）。
- **オープンウェイト英語 Embedding (`Qwen/Qwen3-Embedding-4B`, Apache 2.0)**: `AHS [Full]` はノイズ混入率 `0.0%`・`Clean Slot` `88.1%` （`Top-K` `31.1%` 比 Wilcoxon `p <0.0001***`、`Hybrid + Reranker` `49.6%` に対しても大幅優位）を維持した。 3シード再現性（`N=15×3`）でも `AHS [Full]` は `Clean Slot = 88.9%`・`Noise = 4.4%`・平均 `v2 R@3 = 71.1%`（vs `Top-K` `62.2%`、`MemoryBank` `31.1%`）を安定再現した（なお `v2 Acc` は `MMR` `60.0%` と僅差、`BS R@3` / `Ans/10k` は `Top-K` が上回る）。
- **正直なスケーリング限界の発見（Dense-Manifold Autoimmune Collateral Quarantine → Issue `#31`）**: 一方、改訂コホートを `N=15` から `N=45` へ3倍化すると、`AHS [Full]` の `v2 Acc` は OpenAI `60.0%`・Qwen3 `51.1%` に留まり、`Hybrid + bge-reranker-v2-m3`（`86.7%`）を下回った。原因は 45 件の改訂版が共通テンプレート接頭辞（`[2026 Revised Guideline: ...]`）を共有することで別トピック間の類似度 `cos(q_A, v2_B)` が `opaque_th` を超過し、Hop 0 で正解 `v2_A` が採択済みでも Hop 1/2 に引き込まれた無関係 `v2_B` が非採択ストライク（`rejection_count += 1`）を誤蓄積する「自己免疫的な巻き添え隔離（Friendly Fire）」であった。本検証ではコア実装（`src/ahs/swarm.py`）の事後ハックを行わず事実をありのまま記録し、独立のコア改善課題 `#31` として分離した。

### 4.2 Pillar 2 の考察（LongMemEval: Cold-Start Cone-Tangent GS の効率性と Mem0 との直交補完性）
- **Zero-Write-LLM（書き込み LLM コスト 0）領域でのトレードオフ**: `AHS [Cone-Tangent GS]` は Cone-Tangent GS の多様性制御と吸収閾値打ち切りにより読込プロンプトを `Static Top-K` 比 **`20.5%` 削減**（`3267` vs `4108` tok/q）しつつ、QA 正答率では `28.3%` vs `21.7%`（`+6.7pt`、Exact McNemar `p = 0.1250n.s.` / Bootstrap `p = 0.0362*`）と改善傾向を示した。一方、早期打ち切りにより Session R@5 は `Static Top-K`（`94.0%`）より `-8.7pt` 低下（Wilcoxon `p = 0.0002***`）するトレードオフがある。`Hybrid + Reranker`（`max_length=1024`）との比較では検索レイテンシ **`1040×` 高速**（`0.75ms` vs `783.27ms`）、Session R@5 `85.4%` vs `76.4%`（Wilcoxon `p = 0.0230*`）、QA 正答率 `28.3%` vs `28.3%` であった。
- **Mem0 方式との明確な精度／コスト境界（償却損益分岐点を含む）**: `Mem0-Style (Write-LLM Extract)` は全会話セッションを書き込み時に LLM で箇条書き事実へ蒸留することで QA 正答率 `51.7%`（読込 `618` tok/q）に到達したが、その代償としてユーザー当たり **`47.3` 回の書き込み LLM 呼び出し**と書き込みコスト **`40499` tok/user** を要する（単発 `1q/user` 評価では総トークン `41118` tok/q = AHS の `12.6×`）。なお 1 ユーザーの同一履歴に対して反復検索する場合、書き込みトークンの償却損益分岐点は約 **`15.3` クエリ/ユーザー**（`40499 / (3267 - 618)`）となる。すなわち「書き込み時の高コスト事実蒸留（Mem0）」と「書き込み LLM ゼロでの Cone-Tangent GS 多様性検索・オンライン動的淘汰（AHS）」は競合ではなく**直交する2層**であり、書き込み頻度と反復検索回数に応じた使い分け・統合が最も合理的である。

### 4.3 Pillar 3 の考察（日本語・完全オープンウェイト構成での一般化実証）
- **日本語特化 (`ruri-v3-310m`) + `Gemma 4 12B`（完全オープンウェイト・OpenAI API 0回）**: `AHS [Full]` は `98.8%` のプール圧縮下で `v2 Acc = 76.0%` を達成し、`Hybrid + ruri-v3-reranker-310m`（`76.0%`）と**リランカー無しで完全同率**かつ **`103×` 高速**（`2.15ms` vs `220.97ms`）、`Static Top-K`（`52.0%`）を `+24.0pt` 上回った。さらに `MemoryBank` が日本語高密度空間での減衰過多により Black-Swan 蘇生率 `0.0%` へ崩壊したのに対し、`AHS` は **`93.3%`**（`Top-K` 比 `100%` 回復、McNemar (exact) `p = 0.0001***`）を維持した。`AHS [Lean] + ruri-v3-reranker-310m` は全9手法中最高の `Clean Slot = 80.0%`・最小ノイズ `24.0%` を記録。
- **日英共通 (`Qwen/Qwen3-Embedding-4B`) + `Gemma 4 12B`**: `AHS [Full]` は `v2 Acc = 72.0%` で `Hybrid + ruri-v3-reranker-310m`（`68.0%`）と同等以上（`+4.0pt`, Exact McNemar `p = 1.0000n.s.`・統計的同等水準）でありながら、検索速度 `24.5×` 高速・トークン効率全手法中 1 位（`27.56` Ans/10k Tok）・`Clean Slot = 60.0%`（`Top-K` `22.7%` 比 Wilcoxon `p = 0.0003***`）を達成した。
- **オープンウェイト LLM (`google/gemma-4-12B-it`) の日本語 JSON 構造出力信頼性**: Pillar 3A（`370` 回）および 3A+3B 累計（`684` 回、同一 GPU インスタンス共有キャッシュ）の全クローズドループ呼び出しにおいて **厳格 JSON 遵守率 `100.0%`**（有効 JSON 率 `100.0%`, `strict=684`, `failed=0`）を記録し、商用 API 依存ゼロで日本語 AHS 運用が成立することを実証した。
