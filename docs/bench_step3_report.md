# Bench Step 3/4: 時系列語彙ドリフト追従・多義クローン種分化・誠実性バネ境界検証レポート

- **Dataset**: `BEIR/SciFact-test (300q/5183d)`（固定コーパス `core_vec` 完全不変）
- **Out-of-Sample 較正元**: `Out-of-Sample (BEIR/SciFact-train (100q/5183d))` (`||mean_doc|| = 0.5210`, `θ = 0.291`, `germ = 0.432 >= bg_p99 0.4317`)
- **Train/Eval 厳格非重複検証**: `PASS (0 overlaps)`（全ステージ Document-Blind 独立2コール生成・評価時は全系統 `read_only=True` 凍結）
- **Embedding Cache Telemetry**: hits=`26737`, misses=`38`, api_batches=`2`
- **LLM Citation Cache Telemetry**: hits=`1920`, misses=`0`, api_calls=`0`
- **Drift Generator Cache Telemetry**: hits=`142`, misses=`38`

## Phase 3a: 4段階 時系列語彙ドリフト追従検証（`40` トピック × `2` epochs/stage）

### 1. ステージ別 語彙シフト実測テレメトリ（単調乖離の確認）

| Stage | Content-Word Jaccard vs Orig | Mean cos(eval, target core) | Mean Drift Angle | Mean cos(train, eval) |
| :--- | :---: | :---: | :---: | :---: |
| Stage 0 (Canonical Specialist) | 1.000 | 0.5886 | 53.6° | 0.8499 |
| Stage 1 (Short-Term Shift) | 0.200 | 0.5471 | 56.6° | 0.7679 |
| Stage 2 (Medium-Term Shift) | 0.147 | 0.5120 | 59.0° | 0.7151 |
| Stage 3 (Long-Term Severe Shift) | 0.066 | 0.4756 | 61.4° | 0.7310 |

### 2. エポック進行に伴う未見評価クエリ精度推移（Stage 0 → Stage 3）

| Stage | Model | Unseen R@5 (±SEM) | Δ R@5 vs Top-K | Unseen MRR@5 (±SEM) | Unseen nDCG@5 | Unseen R@10 (±SEM) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| S0 | Static Top-K Vector RAG | 84.4% (±5.7) | — | 65.8% (±6.4) | 69.8% | 90.0% (±4.8) |
| S0 | Static Graph + MMR (λ=0.75) | 81.9% (±6.1) | -2.5pt (±2.5) | 65.8% (±6.5) | 69.2% | 87.5% (±5.3) |
| S0 | AHS Cold-Start (Frozen, Read-Only) | 81.9% (±6.1) | -2.5pt (±5.6) | 64.0% (±6.7) | 67.7% | 90.0% (±4.8) |
| S0 | AHS Open-Loop (No LLM Credit) | 75.6% (±6.7) | -8.8pt (±5.6) | 58.4% (±6.9) | 61.5% | 90.0% (±4.8) |
| S0 | **AHS Closed-Loop (LLM Credit Assignment)** | **84.4%** (±5.7) | **0.0pt (±5.1)** | 68.8% (±6.4) | 72.0% | 90.0% (±4.8) |
| S1 | Static Top-K Vector RAG | 76.9% (±6.7) | — | 58.1% (±6.8) | 62.2% | 80.0% (±6.4) |
| S1 | Static Graph + MMR (λ=0.75) | 74.4% (±6.9) | -2.5pt (±4.4) | 56.7% (±6.9) | 60.5% | 80.0% (±6.4) |
| S1 | AHS Cold-Start (Frozen, Read-Only) | 71.9% (±7.1) | -5.0pt (±3.5) | 57.0% (±7.0) | 60.1% | 80.0% (±6.4) |
| S1 | AHS Open-Loop (No LLM Credit) | 73.1% (±6.9) | -3.8pt (±6.8) | 58.3% (±7.0) | 60.9% | 85.0% (±5.7) |
| S1 | **AHS Closed-Loop (LLM Credit Assignment)** | **79.4%** (±6.4) | **+2.5pt (±5.6)** | 67.2% (±6.7) | 69.9% | 85.0% (±5.7) |
| S2 | Static Top-K Vector RAG | 64.4% (±7.6) | — | 46.6% (±6.8) | 50.7% | 77.5% (±6.7) |
| S2 | Static Graph + MMR (λ=0.75) | 61.9% (±7.7) | -2.5pt (±5.6) | 45.2% (±6.9) | 48.8% | 67.5% (±7.5) |
| S2 | AHS Cold-Start (Frozen, Read-Only) | 64.4% (±7.6) | 0.0pt (±0.0) | 46.5% (±6.8) | 50.3% | 71.9% (±7.1) |
| S2 | AHS Open-Loop (No LLM Credit) | 68.1% (±7.3) | +3.8pt (±7.2) | 55.7% (±7.1) | 57.8% | 79.4% (±6.4) |
| S2 | **AHS Closed-Loop (LLM Credit Assignment)** | **79.4%** (±6.4) | **+15.0pt (±5.7)** | 65.6% (±6.7) | 68.6% | 84.4% (±5.7) |
| S3 | Static Top-K Vector RAG | 51.9% (±7.9) | — | 43.4% (±7.4) | 45.1% | 62.5% (±7.8) |
| S3 | Static Graph + MMR (λ=0.75) | 54.4% (±7.9) | +2.5pt (±5.6) | 43.1% (±7.3) | 45.4% | 62.5% (±7.8) |
| S3 | AHS Cold-Start (Frozen, Read-Only) | 49.4% (±7.9) | -2.5pt (±2.5) | 42.9% (±7.4) | 43.9% | 59.4% (±7.8) |
| S3 | AHS Open-Loop (No LLM Credit) | 63.1% (±7.5) | +11.2pt (±7.5) | 50.5% (±7.4) | 52.5% | 74.4% (±6.9) |
| S3 | **AHS Closed-Loop (LLM Credit Assignment)** | **66.9%** (±7.5) | **+15.0pt (±6.7)** | 61.7% (±7.4) | 62.6% | 71.9% (±7.1) |

### 3. Stage 3 総合サマリー ＆ 破滅的忘却チェック（Stage-0 Anchor Retention）

| Model | Stage-0 R@5 | Stage-3 R@5 (±SEM) | Δ Stage-3 vs Top-K | Drift Retention (S3/S0) | Stage-0 Anchor R@5 | Active Pool | Clones |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 84.4% | 51.9% (±7.9) | — | 61.5% | 84.4% | 100.0% | 0 |
| Static Graph + MMR (λ=0.75) | 81.9% | 54.4% (±7.9) | +2.5pt (±5.6) | 66.4% | 81.9% | 100.0% | 0 |
| AHS Cold-Start (Frozen, Read-Only) | 81.9% | 49.4% (±7.9) | -2.5pt (±2.5) | 60.3% | 81.9% | 100.0% | 0 |
| AHS Open-Loop (No LLM Credit) | 75.6% | 63.1% (±7.5) | +11.2pt (±7.5) | 83.5% | 73.1% | 100.0% | 30 |
| **AHS Closed-Loop (LLM Credit Assignment)** | 84.4% | **66.9%** (±7.5) | **+15.0pt (±6.7)** | 79.3% | 81.9% | 99.2% | 0 |

### 4. Stage 3 因果切り分けアブレーション（レセプター可塑性 vs 信用淘汰・チューブ）

| Condition (`read_only=True` Frozen Eval) | Stage-3 R@5 (±SEM) | Stage-3 MRR@5 | Stage-3 R@10 | Stage-0 Anchor R@5 | Mean cos(r, core) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Closed-Loop [Full: Receptor Drift + Credit Eviction + Tubes] | 66.9% (±7.5) | 61.7% | 71.9% | 81.9% | 0.8975 |
| Ablation [Receptor Drift Only: tubes=0, spores revived] | 66.9% (±7.5) | 60.9% | 74.4% | 81.9% | 0.8998 |
| Ablation [Eviction + Tubes Only: reset r=core] | 51.9% (±7.9) | 43.3% | 61.9% | 84.4% | 1.0000 |

## Phase 3b-1: 実多義文書クローン種分化検証（多義 `20` 文書・平均クエリJaccard `0.000` ＋ 単一文脈コントロール `20` 文書）

### 1. 対称トラフィック（1:1 Symmetric: 4A + 4B）

| Model | Dual R@5 (±SEM) | Dual MRR@5 | Worst-Ctx R@5 (±SEM) | Worst-Ctx MRR@5 | Both-Hit@5 | Poly Split % | Mono False-Split % | Clone Sep | Dup-Origin % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 67.5% (±6.6) | 53.2% | 40.0% (±11.2) | 25.2% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Cold-Start (Frozen, 1 Cell) | 67.5% (±6.6) | 52.6% | 40.0% (±11.2) | 24.3% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Single-Cell Compromise (speciation=Off) | 72.5% (±7.7) | 69.4% | 55.0% (±11.4) | 48.8% | 55.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| **AHS Mitotic Clonal Speciation (speciation=On)** | **72.5%** (±7.7) | 69.4% | **55.0%** (±11.4) | 48.8% | 55.0% | **40.0%** | 0.0% | +0.2386 | 0.0% |

### 2. 非対称トラフィック（3:1 Asymmetric: 9A + 3B — 少数派文脈保護テスト）

| Model | Dual R@5 (±SEM) | Dual MRR@5 | Worst-Ctx R@5 (±SEM) | Worst-Ctx MRR@5 | Both-Hit@5 | Poly Split % | Mono False-Split % | Clone Sep | Dup-Origin % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 67.5% (±6.6) | 53.2% | 40.0% (±11.2) | 25.2% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Cold-Start (Frozen, 1 Cell) | 67.5% (±6.6) | 52.6% | 40.0% (±11.2) | 24.3% | 40.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| AHS Single-Cell Compromise (speciation=Off) | 72.5% (±7.7) | 64.2% | 55.0% (±11.4) | 41.0% | 55.0% | 0.0% | 0.0% | +0.0000 | 0.0% |
| **AHS Mitotic Clonal Speciation (speciation=On)** | **72.5%** (±7.7) | 64.2% | **55.0%** (±11.4) | 41.0% | 55.0% | **35.0%** | 0.0% | +0.2094 | 0.0% |

## Phase 3b-2: 誠実性バネ（`honesty_spring` κ）境界・過剰ドリフト抑制パレート検証（`20` 文書 × `6` 近傍ノイズ牽引）

| `honesty_spring` κ | Min cos(r, core) | Mean cos(r, core) | FP Neighbor Intrusion@3 (Stress) | FP Neighbor Intrusion@3 (Closed-Loop) | Canonical Anchor R@5 | Drifted Query R@5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 0.5717 | 0.7841 | 30.0% | 0.0% | 75.8% | 64.2% |
| 0.02 | 0.5997 | 0.8012 | 30.0% | 0.0% | 75.8% | 64.2% |
| **0.08** | **0.6721** | 0.8400 | **30.0%** | 5.0% | 75.8% | **64.2%** |
| 0.25 | 0.8129 | 0.8999 | 30.0% | 0.0% | 80.8% | 64.2% |
| 0.50 | 0.9152 | 0.9449 | 35.0% | 0.0% | 80.8% | 61.7% |

## 検証考察と残課題（Honest Findings & Limitations）

1. **Phase 3a（時系列語彙ドリフト追従）**: Stage 0→3 にかけて `Static Top-K` の未見 `R@5` が `84.4% -> 51.9%` へ低下する重度語彙シフト下において、`AHS Closed-Loop` は Stage 3 で `66.9%`（対 Top-K `+15.0pt ±6.7`、`MRR@5`・`nDCG@5` でも大幅優位）を記録した。レセプターを `core_vec` に戻す因果アブレーションでは `51.9%` へ回帰しており、改善の主因が原文不変下での表皮レセプター脱皮（Rule 2a）であることが実証された。`Stage-0 Anchor R@5 = 81.9%`（Clones=`0`）であり、破滅的忘却および一方向ドリフトでの誤種分化も回避した。
2. **Phase 3b-1（多義クローン種分化の到達点と限界）**: 平行移動付き直交双極バウンス歪みにより、実1536次元密埋め込み空間でも多義文書の `40.0%`（1:1）/ `35.0%`（3:1）が種分化（コールドスタートで両文脈とも Top-5 到達可能な `40.0%` 群のほぼ全件に相当）し、単一文脈コントロールの誤種分化率は `0.0%`、姉妹クローン重複返却率は厳密 `0.0%`、`Clone Sep = +0.2386`（1:1）/ `+0.2094`（3:1）と幾何学的専門分化を確認した。一方、実1536次元 SciFact 上での `Worst-Context R@5`（`55.0%` vs Top-K `40.0%`, `+15.0pt`）自体は単一セル妥協（`55.0%`）と同率であった（1536次元では直交2文脈の中点ベクトルでも $\cos \approx 1/\sqrt{2}$ の高い類似度を保ち Top-5 に収まるため）。より過密な大規模コーパスや長期・高比率非対称負荷でのクローン順位差検証は Step 4 の課題とする。
3. **Phase 3b-2（誠実性バネ κ 境界）**: 公開APIのみを用いた近傍ハードネガティブ牽引下で `κ = 0.00 -> 0.08 -> 0.50` をスイープした結果、`Min cos(r, core)` は `0.5717 -> 0.6721 -> 0.9152` と単調上昇し、ストレス下での近傍誤侵入（`FP Intrusion@3`）は `30.0% -> 30.0% -> 35.0%`（Closed-Loop 棄却併用時は `0.0%〜5.0%`）、`Canonical Anchor R@5` は `75.8% -> 80.8%`、Stage-3 重度ドリフト追従 `R@5` は `64.2% -> 64.2% -> 61.7%` となった。
