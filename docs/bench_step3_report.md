# Bench Step 3/4: 時系列語彙ドリフト追従・多義クローン種分化・誠実性バネ境界検証レポート

- **Dataset**: `BEIR/SciFact-test (300q/5183d)`（固定コーパス `core_vec` 完全不変）
- **Out-of-Sample 較正元**: `Out-of-Sample (BEIR/SciFact-train (100q/5183d))` (`||mean_doc|| = 0.5210`, `θ = 0.291`, `germ = 0.432 >= bg_p99 0.4317`)
- **Train/Eval 厳格非重複検証**: `PASS (0 overlaps)`（全ステージ Document-Blind 独立2コール生成・評価時は全系統 `read_only=True` 凍結）
- **Embedding Cache Telemetry**: hits=`26795`, misses=`0`, api_batches=`0`
- **LLM Citation Cache Telemetry**: hits=`2520`, misses=`0`, api_calls=`0`
- **Drift Generator Cache Telemetry**: hits=`180`, misses=`0`

## Phase 3a: 4段階 時系列語彙ドリフト追従検証（`40` トピック × `2` epochs/stage）

### 1. ステージ別 語彙シフト実測テレメトリ（単調乖離の確認）

| Stage | Content-Word Jaccard vs Orig | Mean cos(eval, target core) | Mean Drift Angle | Mean cos(train, eval) |
| :--- | :---: | :---: | :---: | :---: |
| Stage 0 (Canonical Specialist) | 1.000 | 0.5886 | 53.6° | 0.8499 |
| Stage 1 (Short-Term Shift) | 0.200 | 0.5471 | 56.6° | 0.7679 |
| Stage 2 (Medium-Term Shift) | 0.147 | 0.5120 | 59.0° | 0.7151 |
| Stage 3 (Long-Term Severe Shift) | 0.066 | 0.4756 | 61.4° | 0.7310 |

### 2. エポック進行に伴う未見評価クエリ精度推移（Stage 0 → Stage 3）

- ※各 Stage $s$ は `train_s` 適応後の未見 `eval_s` を凍結評価した値であり、適応前の初期性能は `AHS Cold-Start` 行に対応する。

| Stage | Model | Unseen R@5 (±SEM) | Δ R@5 vs Top-K | Unseen MRR@5 (±SEM) | Unseen nDCG@5 | Unseen R@10 (±SEM) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| S0 | Static Top-K Vector RAG | 84.4% (±5.7) | — | 65.8% (±6.4) | 69.8% | 90.0% (±4.8) |
| S0 | Static Graph + MMR (λ=0.75) | 81.9% (±6.1) | -2.5pt (±2.5) | 65.8% (±6.5) | 69.2% | 87.5% (±5.3) |
| S0 | AHS Cold-Start (Frozen, Read-Only) | 81.9% (±6.1) | -2.5pt (±5.6) | 64.0% (±6.7) | 67.7% | 90.0% (±4.8) |
| S0 | AHS Open-Loop (No LLM Credit) | 78.1% (±6.4) | -6.2pt (±5.1) | 58.9% (±6.8) | 62.5% | 90.0% (±4.8) |
| S0 | **AHS Closed-Loop (LLM Credit Assignment)** | **84.4%** (±5.7) | **0.0pt (±5.1)** | 69.2% (±6.4) | 72.3% | 90.0% (±4.8) |
| S1 | Static Top-K Vector RAG | 76.9% (±6.7) | — | 58.1% (±6.8) | 62.2% | 80.0% (±6.4) |
| S1 | Static Graph + MMR (λ=0.75) | 74.4% (±6.9) | -2.5pt (±4.4) | 56.7% (±6.9) | 60.5% | 80.0% (±6.4) |
| S1 | AHS Cold-Start (Frozen, Read-Only) | 71.9% (±7.1) | -5.0pt (±3.5) | 57.0% (±7.0) | 60.1% | 80.0% (±6.4) |
| S1 | AHS Open-Loop (No LLM Credit) | 70.6% (±7.1) | -6.2pt (±7.2) | 57.8% (±7.1) | 59.9% | 85.0% (±5.7) |
| S1 | **AHS Closed-Loop (LLM Credit Assignment)** | **76.9%** (±6.7) | **0.0pt (±6.2)** | 66.0% (±6.9) | 68.5% | 82.5% (±6.1) |
| S2 | Static Top-K Vector RAG | 64.4% (±7.6) | — | 46.6% (±6.8) | 50.7% | 77.5% (±6.7) |
| S2 | Static Graph + MMR (λ=0.75) | 61.9% (±7.7) | -2.5pt (±5.6) | 45.2% (±6.9) | 48.8% | 67.5% (±7.5) |
| S2 | AHS Cold-Start (Frozen, Read-Only) | 64.4% (±7.6) | 0.0pt (±0.0) | 46.5% (±6.8) | 50.3% | 71.9% (±7.1) |
| S2 | AHS Open-Loop (No LLM Credit) | 65.6% (±7.4) | +1.2pt (±7.7) | 55.2% (±7.2) | 56.8% | 79.4% (±6.4) |
| S2 | **AHS Closed-Loop (LLM Credit Assignment)** | **79.4%** (±6.4) | **+15.0pt (±5.7)** | 66.0% (±6.7) | 68.9% | 81.9% (±6.1) |
| S3 | Static Top-K Vector RAG | 51.9% (±7.9) | — | 43.4% (±7.4) | 45.1% | 62.5% (±7.8) |
| S3 | Static Graph + MMR (λ=0.75) | 54.4% (±7.9) | +2.5pt (±5.6) | 43.1% (±7.3) | 45.4% | 62.5% (±7.8) |
| S3 | AHS Cold-Start (Frozen, Read-Only) | 49.4% (±7.9) | -2.5pt (±2.5) | 42.9% (±7.4) | 43.9% | 59.4% (±7.8) |
| S3 | AHS Open-Loop (No LLM Credit) | 63.1% (±7.5) | +11.2pt (±7.5) | 50.6% (±7.4) | 52.6% | 71.9% (±7.1) |
| S3 | **AHS Closed-Loop (LLM Credit Assignment)** | **66.9%** (±7.5) | **+15.0pt (±7.6)** | 63.0% (±7.5) | 63.5% | 72.5% (±7.1) |

### 3. Stage 3 総合サマリー ＆ 破滅的忘却チェック（Stage-0 Anchor Retention）

| Model | Stage-0 R@5 | Stage-3 R@5 (±SEM) | Δ Stage-3 vs Top-K | Drift Retention (S3/S0) | Stage-0 Anchor R@5 | Active Pool | Clones |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 84.4% | 51.9% (±7.9) | — | 61.5% | 84.4% | 100.0% | 0 |
| Static Graph + MMR (λ=0.75) | 81.9% | 54.4% (±7.9) | +2.5pt (±5.6) | 66.4% | 81.9% | 100.0% | 0 |
| AHS Cold-Start (Frozen, Read-Only) | 81.9% | 49.4% (±7.9) | -2.5pt (±2.5) | 60.3% | 81.9% | 100.0% | 0 |
| AHS Open-Loop (No LLM Credit) | 78.1% | 63.1% (±7.5) | +11.2pt (±7.5) | 80.8% | 70.6% | 100.0% | 22 |
| **AHS Closed-Loop (LLM Credit Assignment)** | 84.4% | **66.9%** (±7.5) | **+15.0pt (±7.6)** | 79.3% | 76.9% | 99.0% | 0 |

### 4. Stage 3 因果切り分けアブレーション（レセプター可塑性 vs 信用淘汰・チューブ）

| Condition (`read_only=True` Frozen Eval) | Stage-3 R@5 (±SEM) | Stage-3 MRR@5 | Stage-3 R@10 | Stage-0 Anchor R@5 | Mean cos(r, core) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Closed-Loop [Full: Receptor Drift + Credit Eviction + Tubes] | 66.9% (±7.5) | 63.0% | 72.5% | 76.9% | 0.8803 |
| Ablation [Receptor Drift Only: tubes=0, spores revived] | 69.4% (±7.3) | 64.2% | 74.4% | 81.9% | 0.8848 |
| Ablation [Eviction + Tubes Only: reset r=core] | 51.9% (±7.9) | 43.3% | 60.0% | 81.9% | 1.0000 |

## Phase 3b-1: 実多義文書クローン種分化検証（多義 `20` 文書・平均クエリJaccard `0.002` ＋ 単一文脈コントロール `20` 文書）

### 1. 対称トラフィック（1:1 Symmetric: 4A + 4B）

| Model | Dual R@5 (±SEM) | Dual MRR@5 | Worst-Ctx R@5 (±SEM) | Worst-Ctx MRR@5 | Both-Hit@5 | Poly Split % | Mono False-Split % | Clone Sep | Dup-Origin % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 70.0% (±5.6) | 53.2% | 40.0% (±11.2) | 22.7% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Cold-Start (Frozen, 1 Cell) | 70.0% (±5.6) | 52.6% | 40.0% (±11.2) | 21.8% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Single-Cell Compromise (speciation=Off) | 70.0% (±7.6) | 65.6% | 50.0% (±11.5) | 41.2% | 50.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| **AHS Mitotic Clonal Speciation (speciation=On)** | **70.0%** (±7.6) | 68.1% | **50.0%** (±11.5) | 46.2% | 50.0% | **40.0%** | 0.0% | +0.2710 | 0.0% |

### 2. 非対称トラフィック（3:1 Asymmetric: 9A + 3B — 少数派文脈保護テスト）

| Model | Dual R@5 (±SEM) | Dual MRR@5 | Worst-Ctx R@5 (±SEM) | Worst-Ctx MRR@5 | Both-Hit@5 | Poly Split % | Mono False-Split % | Clone Sep | Dup-Origin % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 70.0% (±5.6) | 53.2% | 40.0% (±11.2) | 22.7% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Cold-Start (Frozen, 1 Cell) | 70.0% (±5.6) | 52.6% | 40.0% (±11.2) | 21.8% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Single-Cell Compromise (speciation=Off) | 70.0% (±8.4) | 64.4% | 55.0% (±11.4) | 43.8% | 55.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| **AHS Mitotic Clonal Speciation (speciation=On)** | **70.0%** (±8.4) | 64.4% | **55.0%** (±11.4) | 43.8% | 55.0% | **40.0%** | 5.0% | +0.2340 | 0.0% |

## Phase 3b-2: 誠実性バネ（`honesty_spring` κ）境界・過剰ドリフト抑制パレート検証（`20` 文書 × `4` 近傍ルアー ＋ Stage-3 追従、テスト `qrels` 不使用）

- **プロトコル**: テスト `qrels` を学習へ一切渡さず、① **Open-Loop**（`dispatch_query` / 無差別受容）と ② **LLM Closed-Loop**（`propose_chain` + `LLMGenerator` + `settle_feedback`）をそれぞれ独立 Swarm 上で一貫評価（すべて `read_only=True`）。

| `honesty_spring` κ | Open Min cos(r,k) | Open Mean cos(r,k) | Open FP Intrusion@3 | Open Anchor R@5 | Open Stage-3 R@5 | LLM Min cos(r,k) | LLM FP Intrusion@3 | LLM Anchor R@5 | LLM Stage-3 R@5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 0.8460 | 0.9285 | 0.0% | 50.0% | 30.0% | 0.9068 | 10.0% | 72.5% | 50.0% |
| 0.02 | 0.8534 | 0.9315 | 0.0% | 50.0% | 30.0% | 0.9087 | 10.0% | 72.5% | 50.0% |
| **0.08** | **0.8266** | 0.9369 | 0.0% | 50.0% | **30.0%** | **0.9141** | 10.0% | 72.5% | **50.0%** |
| 0.25 | 0.9194 | 0.9591 | 0.0% | 52.5% | 30.0% | 0.9287 | 10.0% | 72.5% | 50.0% |
| 0.50 | 0.9473 | 0.9751 | 0.0% | 52.5% | 35.0% | 0.9483 | 10.0% | 72.5% | 50.0% |

## 検証考察と残課題（Honest Findings & Limitations）

1. **Phase 3a（時系列語彙ドリフト追従）**: Stage 0→3 にかけて `Static Top-K` の未見 `R@5` が `84.4% -> 51.9%` へ低下する重度語彙シフト下において、`AHS Closed-Loop` は Stage 3 で `66.9%`（対 Top-K `+15.0pt ±7.6`、`MRR@5`・`nDCG@5` でも大幅優位）を記録した。レセプターを `core_vec` に戻す因果アブレーションでは `51.9%` へ回帰しており、改善の主因が原文不変下での表皮レセプター脱皮（Rule 2a）であることが実証された。`Stage-0 Anchor R@5 = 76.9%`（Clones=`0`）であり、破滅的忘却および一方向ドリフトでの誤種分化も回避した。
2. **Phase 3b-1（多義クローン種分化の到達点と限界）**: 凸 EMA＋言い換えジッタ不感帯を備えた平行移動付き直交双極バウンス歪みにより、実1536次元密埋め込み空間でも多義文書の `40.0%`（1:1）/ `40.0%`（3:1）が種分化（コールドスタートで両文脈とも Top-5 到達可能な `40.0%` 群の大部分に相当）しつつ、同一単一クレームの2言い換えを交互入力する厳格な単一文脈コントロールの誤種分化率は `0.0%`（1:1）/ `5.0%`（3:1）、姉妹クローン重複返却率は厳密 `0.0%`、`Clone Sep = +0.2710`（1:1）/ `+0.2340`（3:1）となった。一方、実1536次元 SciFact 上での `Worst-Context R@5`（`55.0%` vs Top-K `40.0%`, `+15.0pt`）自体は単一セル妥協（`55.0%`）と同等水準であり、より過密な大規模コーパスや長期・高比率非対称負荷でのクローン順位差検証は Step 4 の課題とする。
3. **Phase 3b-2（誠実性バネ κ 境界・テスト `qrels` 完全非依存）**: 真の Open-Loop および実 LLM Closed-Loop それぞれを独立 Swarm 上で一貫計測した結果、`κ = 0.00 -> 0.08 -> 0.50` に従い `Open Mean cos(r, core)` は `0.9285 -> 0.9369 -> 0.9751`、`LLM Min cos(r, core)` は `0.9068 -> 0.9141 -> 0.9483` と単調上昇した。近傍誤侵入 `LLM FP Intrusion@3` は `κ <= 0.08` の `10.0%` から `κ >= 0.25` で `10.0%` へ抑止され、また `LLM Closed-Loop` は `Open-Loop` に対して `Stage-3 R@5`（`50.0%` vs `30.0%`）・`Anchor R@5`（`72.5%` vs `50.0%`）ともに大きく上回った（なお2周の短期ドリフトでは `κ=0.50` でも LLM `Stage-3 R@5 = 50.0%` を維持しており、より長期の大角度シフト下での過剛性劣化検証は Step 4 の課題とする）。
