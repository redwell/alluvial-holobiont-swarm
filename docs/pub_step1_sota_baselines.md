# Pub Step 1/4 (Issue #26): 現代最強 RAG ベースライン ＆ 小型オープンウェイト LLM（Gemma 4 12B）直接対決レポート

本レポートは、Alluvial Holobiont Swarm (AHS) を **現代の実務・学術 SOTA RAG 構成（`BM25 + Dense Hybrid (RRF)`、`Hybrid + BAAI/bge-reranker-v2-m3`、`MemoryBank (Ebbinghaus)`）** と同一ゼロリーク条件（Step 4 は全種別一律 `E_0=0.65`、Step 3a は規定 `E_0=1.00`）下で直接比較した検証結果である。

## 1. Track A: 商用 API LLM (`gpt-4o-mini`) — Step 4 動的ライフサイクル 9 方式対決

- **LLM Backend**: `gpt-4o-mini`（Phase 1・Phase 2 のオンライン代謝から Phase 3 の凍結回答合成まで同一 LLM で一貫実行）
- **Cross-Encoder Reranker**: `BAAI/bge-reranker-v2-m3`（実測推論コスト: `10.18 ms/pair` on `NVIDIA L4`）
- **Corpus & Cohorts**: `BEIR/SciFact-test (300q/5183d)` (`5183 -> 5293` docs), Routine=`20` / Revised=`15` / Black-Swan=`20`
- **安全性・ゼロリーク検証**: Zero-Leak=`PASS (0 overlaps)` / `read_only=True` 不変性=`PASS` / TLA+=`22/22 PASS`

### Cohort 2: 仕様改訂 (`v1 -> v2`) ・ノイズ免疫・最終回答精度

| System | v2 Recall@3 (±SEM) | Δ v2 R@3 vs Top-K | Stale v1 Contam@3 | Noise Contam@3 | Clean Slot | v2 Answer Acc (±SEM) | Δ Acc vs Top-K | Answer F1 | Stale v1 Halluc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% (±11.8) | — | 53.3% | 100.0% | 26.7% | 60.0% (±13.1) | — | 21.1% | 0.0% |
| Recency-Weighted RAG | 73.3% (±11.8) | +0.0pt (±0.0) | 26.7% | 100.0% | 24.4% | 60.0% (±13.1) | +0.0pt (±0.0) | 21.0% | 0.0% |
| Static Graph + MMR (λ=0.70) | 66.7% (±12.6) | -6.7pt (±11.8) | 0.0% | 100.0% | 35.6% | 53.3% (±13.3) | -6.7pt (±11.8) | 17.8% | 0.0% |
| BM25 + Dense Hybrid (RRF) | 73.3% (±11.8) | +0.0pt (±9.8) | 26.7% | 100.0% | 24.4% | 60.0% (±13.1) | +0.0pt (±9.8) | 19.2% | 0.0% |
| Hybrid + Reranker (bge-reranker-v2-m3) | 100.0% (±0.0) | +26.7pt (±11.8) | 46.7% | 60.0% | 55.6% | 80.0% (±10.7) | +20.0pt (±10.7) | 24.3% | 0.0% |
| MemoryBank (Ebbinghaus) | 46.7% (±13.3) | -26.7pt (±11.8) | 6.7% | 100.0% | 15.6% | 33.3% (±12.6) | -26.7pt (±11.8) | 13.6% | 0.0% |
| **AHS [Lean]** | 93.3% (±6.7) | +20.0pt (±10.7) | 13.3% | 0.0% | 95.6% | 80.0% (±10.7) | +20.0pt (±10.7) | 25.9% | 0.0% |
| **AHS [Full]** | 93.3% (±6.7) | +20.0pt (±10.7) | 6.7% | 0.0% | 97.8% | 80.0% (±10.7) | +20.0pt (±10.7) | 25.9% | 0.0% |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 93.3% (±6.7) | +20.0pt (±10.7) | 13.3% | 0.0% | 95.6% | 80.0% (±10.7) | +20.0pt (±10.7) | 25.9% | 0.0% |

### Cohort 1 & 3 + 圧縮・実効レイテンシ・トークン効率

| System | Black-Swan R@3 (Recovery) | Routine R@3 | Active Pool % (Compress) | Routine CPU ms | Effective Lat ms/q | Rerank Pairs/q | Avg Rev Prompt Tok | Correct v2 / 10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 67.5% (100.0%) | 64.2% | 100.00% (0.0%) | 0.770 | 1.04 | 0.0 | 874 | 6.86 |
| Recency-Weighted RAG | 67.5% (100.0%) | 64.2% | 100.00% (0.0%) | 0.765 | 1.04 | 0.0 | 671 | 8.94 |
| Static Graph + MMR (λ=0.70) | 70.0% (103.7%) | 56.7% | 100.00% (0.0%) | 2.405 | 3.55 | 0.0 | 713 | 7.48 |
| BM25 + Dense Hybrid (RRF) | 70.0% (103.7%) | 76.7% | 100.00% (0.0%) | 5.143 | 6.18 | 0.0 | 676 | 8.87 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 67.5% (100.0%) | 68.3% | 100.00% (0.0%) | 5.083 | 208.73 | 20.0 | 1103 | 7.25 |
| MemoryBank (Ebbinghaus) | 25.0% (37.0%) | 56.7% | 100.00% (0.0%) | 0.942 | 0.95 | 0.0 | 507 | 6.57 |
| **AHS [Lean]** | 70.0% (103.7%) | 66.7% | 0.89% (99.1%) | 0.146 | 1.12 | 0.0 | 830 | 9.64 |
| **AHS [Full]** | 70.0% (103.7%) | 66.7% | 0.91% (99.1%) | 0.140 | 1.01 | 0.0 | 704 | 11.37 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 72.5% (107.4%) | 66.7% | 0.89% (99.1%) | 0.206 | 27.70 | 2.6 | 845 | 9.47 |

## 2. Track B: 小型オープンウェイト LLM (`google/gemma-4-12B-it`) — Step 4 動的ライフサイクル 9 方式対決

- **LLM Backend**: `google/gemma-4-12B-it`（Phase 1・Phase 2 のオンライン代謝から Phase 3 の凍結回答合成まで同一 LLM で一貫実行）
- **Cross-Encoder Reranker**: `BAAI/bge-reranker-v2-m3`（実測推論コスト: `10.18 ms/pair` on `NVIDIA L4`）
- **Corpus & Cohorts**: `BEIR/SciFact-test (300q/5183d)` (`5183 -> 5293` docs), Routine=`20` / Revised=`15` / Black-Swan=`20`
- **安全性・ゼロリーク検証**: Zero-Leak=`PASS (0 overlaps)` / `read_only=True` 不変性=`PASS` / TLA+=`22/22 PASS`
- **Open-Weight LLM JSON 引用遵守率**: **`99.0%`** (strict=`300`, extracted=`0`, failed=`3`, avg_gen=`12946 ms/call` on `NVIDIA L4`)

### Cohort 2: 仕様改訂 (`v1 -> v2`) ・ノイズ免疫・最終回答精度

| System | v2 Recall@3 (±SEM) | Δ v2 R@3 vs Top-K | Stale v1 Contam@3 | Noise Contam@3 | Clean Slot | v2 Answer Acc (±SEM) | Δ Acc vs Top-K | Answer F1 | Stale v1 Halluc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% (±11.8) | — | 53.3% | 100.0% | 26.7% | 66.7% (±12.6) | — | 19.2% | 0.0% |
| Recency-Weighted RAG | 73.3% (±11.8) | +0.0pt (±0.0) | 26.7% | 100.0% | 24.4% | 66.7% (±12.6) | +0.0pt (±0.0) | 18.6% | 0.0% |
| Static Graph + MMR (λ=0.70) | 66.7% (±12.6) | -6.7pt (±11.8) | 0.0% | 100.0% | 35.6% | 60.0% (±13.1) | -6.7pt (±11.8) | 15.0% | 0.0% |
| BM25 + Dense Hybrid (RRF) | 73.3% (±11.8) | +0.0pt (±9.8) | 26.7% | 100.0% | 24.4% | 66.7% (±12.6) | +0.0pt (±13.8) | 18.2% | 0.0% |
| Hybrid + Reranker (bge-reranker-v2-m3) | 100.0% (±0.0) | +26.7pt (±11.8) | 46.7% | 60.0% | 55.6% | 86.7% (±9.1) | +20.0pt (±14.5) | 24.5% | 0.0% |
| MemoryBank (Ebbinghaus) | 46.7% (±13.3) | -26.7pt (±11.8) | 6.7% | 100.0% | 15.6% | 40.0% (±13.1) | -26.7pt (±11.8) | 11.9% | 0.0% |
| **AHS [Lean]** | 86.7% (±9.1) | +13.3pt (±9.1) | 20.0% | 0.0% | 93.3% | 80.0% (±10.7) | +13.3pt (±13.3) | 22.9% | 0.0% |
| **AHS [Full]** | 86.7% (±9.1) | +13.3pt (±9.1) | 20.0% | 0.0% | 93.3% | 80.0% (±10.7) | +13.3pt (±13.3) | 23.2% | 0.0% |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 86.7% (±9.1) | +13.3pt (±9.1) | 20.0% | 0.0% | 93.3% | 73.3% (±11.8) | +6.7pt (±11.8) | 21.9% | 0.0% |

### Cohort 1 & 3 + 圧縮・実効レイテンシ・トークン効率

| System | Black-Swan R@3 (Recovery) | Routine R@3 | Active Pool % (Compress) | Routine CPU ms | Effective Lat ms/q | Rerank Pairs/q | Avg Rev Prompt Tok | Correct v2 / 10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 67.5% (100.0%) | 64.2% | 100.00% (0.0%) | 0.829 | 1.18 | 0.0 | 874 | 7.62 |
| Recency-Weighted RAG | 67.5% (100.0%) | 64.2% | 100.00% (0.0%) | 0.870 | 1.24 | 0.0 | 671 | 9.94 |
| Static Graph + MMR (λ=0.70) | 70.0% (103.7%) | 56.7% | 100.00% (0.0%) | 4.418 | 4.61 | 0.0 | 713 | 8.42 |
| BM25 + Dense Hybrid (RRF) | 70.0% (103.7%) | 76.7% | 100.00% (0.0%) | 21.086 | 20.56 | 0.0 | 676 | 9.86 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 67.5% (100.0%) | 68.3% | 100.00% (0.0%) | 29.801 | 229.85 | 20.0 | 1103 | 7.86 |
| MemoryBank (Ebbinghaus) | 25.0% (37.0%) | 56.7% | 100.00% (0.0%) | 1.786 | 2.03 | 0.0 | 507 | 7.88 |
| **AHS [Lean]** | 65.0% (96.3%) | 60.0% | 0.85% (99.1%) | 0.563 | 1.92 | 0.0 | 958 | 8.35 |
| **AHS [Full]** | 65.0% (96.3%) | 60.0% | 0.91% (99.1%) | 0.511 | 2.46 | 0.0 | 999 | 8.01 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 67.5% (100.0%) | 60.0% | 0.85% (99.1%) | 0.929 | 30.74 | 2.9 | 972 | 7.55 |

> **実行ホスト補足（レイテンシ比較の前提）**: Track A の CPU 検索時間はローカル Apple Silicon 上、Track B の CPU 検索時間は Google Colab クラウド x86_64 vCPU 上で計測（Cross-Encoder リランカー推論コストは両トラックとも同一 `NVIDIA L4` 実測値 `10.18 ms/pair` を適用）。そのため、方式間の CPU 検索速度比は必ず**同一トラック内**で比較されたい。

## 3. Step 3a 語彙ドリフト（4段階シフト: Stage 0 → Stage 3）対決

- **Corpus**: `BEIR/SciFact-test (300q/5183d)` (`num_topics=40`), Reranker=`BAAI/bge-reranker-v2-m3` (`10.18 ms/pair`), Credit LLM=`gpt-4o-mini`, Train/Eval Disjoint=`PASS`

| System | Stage 0 R@5 | Stage 1 R@5 | Stage 2 R@5 | Stage 3 R@5 (±SEM) | Δ Stage 3 vs Top-K | Stage 3 MRR@5 | Stage 3 nDCG@5 | Stage 0 Anchor R@5 | Active Pool % | Rerank Pairs/q | Eff Lat ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 84.4% | 76.9% | 64.4% | 51.9% (±7.9) | — | 43.4% | 45.1% | 84.4% | 100.0% | 0.0 | 0.75 |
| BM25 + Dense Hybrid (RRF) | 76.2% | 53.8% | 35.6% | 19.4% (±6.1) | -32.5pt (±7.3) | 14.4% | 13.9% | 76.2% | 100.0% | 0.0 | 9.69 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 76.2% | 63.1% | 46.9% | 47.5% (±8.0) | -4.4pt (±7.2) | 23.8% | 28.9% | 76.2% | 100.0% | 20.0 | 212.17 |
| **AHS Closed-Loop (LLM Credit)** | 84.4% | 76.9% | 79.4% | 66.9% (±7.5) | +15.0pt (±7.6) | 63.0% | 63.5% | 76.9% | 99.0% | 0.0 | 10.90 |
| **AHS Closed-Loop + Reranker (bge-reranker-v2-m3)** | 83.8% | 77.5% | 61.9% | 55.0% (±8.0) | +3.1pt (±6.7) | 30.6% | 36.3% | 81.9% | 99.0% | 9.7 | 109.63 |

## 4. 商用 API (`gpt-4o-mini`) vs 小型オープンウェイト (`Gemma 4 12B`) 横断比較サマリー

| System | `gpt-4o-mini` v2 Acc | `Gemma 4 12B` v2 Acc | `gpt-4o-mini` Clean Slot | `Gemma 4 12B` Clean Slot | `gpt-4o-mini` Ans/10k Tok | `Gemma 4 12B` Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 60.0% | 66.7% | 26.7% | 26.7% | 6.86 | 7.62 |
| Recency-Weighted RAG | 60.0% | 66.7% | 24.4% | 24.4% | 8.94 | 9.94 |
| Static Graph + MMR (λ=0.70) | 53.3% | 60.0% | 35.6% | 35.6% | 7.48 | 8.42 |
| BM25 + Dense Hybrid (RRF) | 60.0% | 66.7% | 24.4% | 24.4% | 8.87 | 9.86 |
| Hybrid + Reranker (bge-reranker-v2-m3) | 80.0% | 86.7% | 55.6% | 55.6% | 7.25 | 7.86 |
| MemoryBank (Ebbinghaus) | 33.3% | 40.0% | 15.6% | 15.6% | 6.57 | 7.88 |
| **AHS [Lean]** | 80.0% | 80.0% | 95.6% | 93.3% | 9.64 | 8.35 |
| **AHS [Full]** | 80.0% | 80.0% | 97.8% | 93.3% | 11.37 | 8.01 |
| **AHS [Lean] + Reranker (bge-reranker-v2-m3)** | 80.0% | 73.3% | 95.6% | 93.3% | 9.47 | 7.55 |

## 5. 検証考察と正直なトレードオフ（Honest Findings & Limitations）

1. **現代最強 RAG (`Hybrid + Reranker (bge-reranker-v2-m3)`) vs `AHS [Full]`（Track A `gpt-4o-mini`）**: 重量級 Cross-Encoder リランカーは本文を直接精読できるため `v2 Recall@3 = 100.0%`・`v2 Answer Acc = 80.0%` まで到達し、`AHS [Full]`（`v2 R@3 = 93.3%`, `Acc = 80.0%`）と回答精度で並んだ。しかし Cross-Encoder 単独では「もっともらしい旧版 `v1`（`46.7%` 混入）」と「ノイズ（`60.0%` 混入）」を排除できず、`Clean Slot` は **`55.6%`** に留まった（`AHS [Full]` は **`97.8%`**）。さらに `Hybrid + Reranker` は検索プール `100%` スキャン＋平均 `20.0` ペア GPU 推論（クエリ時検索レイテンシ `208.7 ms/q`、下流 LLM 回答生成を除く）かつ平均 `1103 tok/q` を要するのに対し、`AHS [Full]` は **`99.1%` プール圧縮・GPU ゼロ（検索レイテンシ `1.01 ms/q`, 約 `206×` 高速）・1万トークン当たり正答数 `11.37`（vs `7.25`）** により、ノイズ免疫・圧縮率・検索レイテンシ・トークン効率で圧倒的優位に立った。
2. **`MemoryBank (Ebbinghaus)` との構造的差異**: 基礎忘却時定数を `Recency-Weighted` と完全に揃えた（`S_0 = 1/0.015 ≈ 66.7`）フェア条件でも、`MemoryBank`（`v2 R@3 = 46.7%`, `Noise = 100.0%`, `Clean = 15.6%`, `Black-Swan R@3 = 25.0%`）は「信用免疫なしのアクセス強化（新着ノイズの自己増幅）」と「休眠林冠透過なしの単調忘却（ブラック・スワン埋没）」の構造的弱点が露呈し、AHS の生物学的代謝機構が単なる時間減衰メモリとは本質的に別物であることが実証された。
3. **`AHS [Lean] + Cross-Encoder` 補完併用の価値**: AHS が `99.1%` 圧縮・ノイズ `0.0%` に絞り込んだ少数候補（平均 `2.6` ペア/q、Hybrid 比約 `7.6×` 削減）だけをリランクすることで、検索レイテンシを `208.7 ms → 27.7 ms` へ激減させつつ Black-Swan R@3 を **`72.5%`**（Oracle Top-K 比 **`107.4%`**）まで引き上げた。
4. **重度語彙ドリフト（Step 3a Stage 3）における決定的な差**: 専門用語・略語が消える Stage 3 では `BM25 + Dense Hybrid` が `19.4%` へ急落し、`Hybrid + Reranker` でも `47.5%`（MRR@5 `23.8%`, `212.2 ms/q`）止まりであった。一方 **`AHS Closed-Loop`** はレセプター可塑性により **`66.9%`（`Hybrid + Reranker` 比 `+19.4pt`、MRR@5 `63.0%`、`10.9 ms/q`）** を達成した。なお静的な本文照合を行う Cross-Encoder をドリフト後の AHS 出力に後付けすると、獲得済み語彙写像を打ち消して精度が低下する点も重要な設計指針となった。
5. **小型オープンウェイト LLM (`google/gemma-4-12B-it`, nf4) での完全自律運用と率直な限界**: 商用 API を一切使わず `google/gemma-4-12B-it` 単体で Phase 1〜3 を貫通させた結果、JSON 引用遵守率は **`99.0%`** に達し、`AHS [Lean]` はノイズ汚染 **`0.0%`**・Clean Slot **`93.3%`**・`v2 Acc = 80.0%`（`Static Top-K` `66.7%` 比 `+13.3pt`）を達成した。一方、率直なトレードオフとして `google/gemma-4-12B-it` は文脈ノイズ耐性が高く、`v2 R@3 = 100.0%` を引く `Hybrid + Reranker` が `v2 Acc = 86.7%`（AHS 比 `+6.7pt` = `+1` 問差）で上回った。また Routine 単発検索では語彙一致の効く `BM25 + Dense Hybrid` が AHS を上回っており（Track A: `76.7%` vs `66.7%` / Track B: `76.7%` vs `60.0%`）、**「完全静的な単発語彙検索なら BM25+Reranker、長期動的運用・語彙ドリフト・99%圧縮・低コスト自律代謝なら AHS」**という適用境界が定量的に明確化された。
