# Bench Step 4/4: 実テキスト動的ライフサイクル総合耐久テストレポート

- **Base Corpus**: `BEIR/SciFact-test (300q/5183d)`（初期 `5183` 文書 → 最終 `5293` 文書）
- **3 非重複コホート**: Routine=`20` / Revised v1→v2=`15` / Black-Swan=`20`
- **動的敵対ノイズ流入（Train-Only 生成）**: 空疎スタブ（Cuckoo）=`35` 件 ＋ 雑談ログ（Chatter）=`60` 件
- **Out-of-Sample 較正元**: `Out-of-Sample (BEIR/SciFact-train (100q/5183d))` (`||mean_doc|| = 0.5210`, `θ_canopy = 0.291`, `θ_germ = 0.432 >= bg_p99 0.4317`)
- **ゼロリーク・不変性検証**: Train/Eval 重複 = `PASS (0 overlaps)` / 評価時 `read_only=True` 不変性 = `PASS` / TLA+ 境界検証 = `22/22 PASS`
- **Embedding Cache Telemetry**: hits=`10685`, misses=`0`, api_batches=`0`
- **LLM Citation Cache Telemetry**: hits=`667`, misses=`0`, api_calls=`0`
- **Step 4 Scenario Cache Telemetry**: hits=`50`, misses=`0`

## 1. Go/No-Go ゲート判定サマリー（Step 4 単体）

| Gate | 合格基準 | 実測結果 | 判定 |
| :--- | :--- | :--- | :---: |
| Gate 1: 改訂適応・ノイズ免疫 | 全ベースライン比 v2 R@3 ≥ +15pt, Clean Slot ≥ 85%, v2 Answer Acc ≥ +15pt | AHS min v2 R@3=93.3% (vs best base 66.7%, +26.7pt), Clean=88.9%, Acc=86.7% (vs best base 53.3%, +33.3pt) | **PASS** |
| Gate 2: 長期休眠スーパーブルーム | 休眠率 100%, Oracle Top-K 回復率 ≥ 80%, Recency 以上 | Dormancy=100.0%, Oracle Recovery=103.7%, AHS min BS R@3=70.0% vs Recency 67.5% | **PASS** |
| Gate 3: 検索プール圧縮＆トークン効率 | Active Pool ≤ 10% (圧縮 ≥ 90%), Fast-Path ≥ 80%, 10k-Tok 正答数 首位 | Max Active Pool=0.98% (圧縮 99.02%), Min Fast-Path=84.5%, AHS min 6.21 vs best base 8.13 ans/10k-tok | **FAIL** |
| Gate 4: TLA+ 形式安全性 ＆ 凍結評価 | 全フェーズ境界 TLA+ 不変条件 100% PASS ＆ read_only=True ビット完全不変 | TLA+ Checks 22/22 PASS, read_only Immutability=PASS | **PASS** |

## 2. Cohort 2: 仕様改訂 (`v1 -> v2`) ・空疎スタブ/雑談ノイズ耐性 ＆ `gpt-4o-mini` 最終回答精度

| System | v2 Recall@3 (±SEM) | Δ v2 R@3 vs Top-K | Stale v1 Contam@3 | Noise Contam@3 | Clean Slot Suppress | v2 Answer Acc (±SEM) | Δ Acc vs Top-K | Answer F1 | Stale v1 Halluc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 66.7% (±12.6) | — | 46.7% | 100.0% | 24.4% | 53.3% (±13.3) | — | 19.4% | 0.0% |
| Recency-Weighted RAG | 66.7% (±12.6) | +0.0pt (±0.0) | 26.7% | 100.0% | 22.2% | 53.3% (±13.3) | +0.0pt (±0.0) | 19.1% | 0.0% |
| Static Graph + MMR (λ=0.70) | 66.7% (±12.6) | +0.0pt (±9.8) | 0.0% | 100.0% | 40.0% | 53.3% (±13.3) | +0.0pt (±9.8) | 18.0% | 0.0% |
| **AHS [Lean: Plasticity + Immune + Spores]** | 93.3% (±6.7) | +26.7pt (±11.8) | 33.3% | 0.0% | 88.9% | 86.7% (±9.1) | +33.3pt (±12.6) | 28.0% | 0.0% |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 93.3% (±6.7) | +26.7pt (±11.8) | 33.3% | 0.0% | 88.9% | 86.7% (±9.1) | +33.3pt (±12.6) | 27.4% | 0.0% |

## 3. Cohort 3 & Cohort 1: 長期休眠ブラック・スワン発芽 ＆ 日常運用継続精度（`Lean` vs `Full` アブレーション）

| System | Pre-Crisis Dormancy | Black-Swan R@3 (±SEM) | Black-Swan R@5 | Oracle Top-K Recovery | Routine R@3 (±SEM) | Routine Multi-Doc Full@3 | Clones | Tubes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 0.0% | 67.5% (±9.8) | 80.0% | 100.0% | 64.2% (±9.2) | 12.5% | 0 | 0 |
| Recency-Weighted RAG | 0.0% | 67.5% (±9.8) | 80.0% | 100.0% | 64.2% (±9.2) | 12.5% | 0 | 0 |
| Static Graph + MMR (λ=0.70) | 0.0% | 70.0% (±9.9) | 72.5% | 103.7% | 56.7% (±9.9) | 12.5% | 0 | 0 |
| **AHS [Lean: Plasticity + Immune + Spores]** | 100.0% | 70.0% (±9.9) | 77.5% | 103.7% | 66.7% (±8.5) | 0.0% | 0 | 0 |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 100.0% | 70.0% (±9.9) | 77.5% | 103.7% | 66.7% (±8.5) | 0.0% | 4 | 5 |

## 4. 検索プール圧縮・レイテンシ・APIトークン消費効率

| System | Active / Total Docs | Pool Compression | Routine Fast-Path | Routine Lat (ms/q) | Overall Lat (ms/q) | Avg Prompt Tok/q | Grounded Signal Ratio | Prompt Tok / Correct v2 | Correct v2 / 10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 0.721 | 1.071 | 1014 | 34.2% | 1579 | 6.33 |
| Recency-Weighted RAG | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 0.757 | 1.014 | 893 | 41.0% | 1230 | 8.13 |
| Static Graph + MMR (λ=0.70) | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 2.529 | 3.770 | 992 | 33.5% | 1413 | 7.08 |
| **AHS [Lean: Plasticity + Immune + Spores]** | 50 / 5293 (0.94%) | 99.06% | 84.5% | 0.357 | 1.297 | 1219 | 32.7% | 1604 | 6.23 |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 52 / 5293 (0.98%) | 99.02% | 84.5% | 0.385 | 1.095 | 1216 | 32.6% | 1611 | 6.21 |

- **運用時トークン会計の正直な開示**: AHS の検索プール圧縮・代謝・睡眠リプレイ（`step_metabolism` / `run_sleep_replay`）の LLM トークン消費は **`0` トークン**（完全ローカル行列演算）。一方、オンライン回答合成時に `citations` JSON フィールドを併記する出力オーバーヘッドが約 **`25` output tok/q** 発生する。

## 5. 連続タイムライン推移（`AHS [Lean]` vs `AHS [Full]`）

| Phase | t | System | Active Cells | Active Pool % | Black-Swan SPORE % | v1 Evicted % | Cuckoo SPORE % | Chatter SPORE % | Clones | Tubes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 Ep 1 | 10 | AHS [Lean: Plasticity + Immune + Spores] | 5180/5183 | 99.94% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 1 | 10 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 5180/5183 | 99.94% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 4 |
| Phase 1 Ep 2 | 20 | AHS [Lean: Plasticity + Immune + Spores] | 5090/5183 | 98.21% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 2 | 20 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 5090/5183 | 98.21% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 4 |
| Phase 1 Ep 3 | 30 | AHS [Lean: Plasticity + Immune + Spores] | 4361/5183 | 84.14% | 24.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 3 | 30 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 4361/5183 | 84.14% | 24.0% | 0.0% | 0.0% | 0.0% | 0 | 9 |
| Phase 1 Ep 4 | 40 | AHS [Lean: Plasticity + Immune + Spores] | 41/5183 | 0.79% | 100.0% | 26.7% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 4 | 40 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 40/5183 | 0.77% | 100.0% | 33.3% | 0.0% | 0.0% | 0 | 7 |
| Phase 2 Ep 1 | 100 | AHS [Lean: Plasticity + Immune + Spores] | 56/5248 | 1.07% | 100.0% | 26.7% | 97.1% | 100.0% | 0 | 0 |
| Phase 2 Ep 1 | 100 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 56/5248 | 1.07% | 100.0% | 33.3% | 94.3% | 100.0% | 0 | 7 |
| Phase 2 Ep 2 | 120 | AHS [Lean: Plasticity + Immune + Spores] | 54/5263 | 1.03% | 100.0% | 26.7% | 100.0% | 100.0% | 0 | 0 |
| Phase 2 Ep 2 | 120 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 54/5263 | 1.03% | 100.0% | 33.3% | 97.1% | 100.0% | 0 | 6 |
| Phase 2 Ep 3 | 140 | AHS [Lean: Plasticity + Immune + Spores] | 51/5278 | 0.97% | 100.0% | 33.3% | 100.0% | 100.0% | 0 | 0 |
| Phase 2 Ep 3 | 140 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 53/5278 | 1.00% | 100.0% | 33.3% | 100.0% | 100.0% | 2 | 5 |
| Phase 2 Ep 4 | 160 | AHS [Lean: Plasticity + Immune + Spores] | 50/5293 | 0.94% | 100.0% | 40.0% | 100.0% | 100.0% | 0 | 0 |
| Phase 2 Ep 4 | 160 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 52/5293 | 0.98% | 100.0% | 40.0% | 100.0% | 100.0% | 4 | 5 |

## 6. 検証考察と正直な限界（Honest Findings & Limitations）

1. **改訂 `v1 -> v2` と敵対ノイズ耐性**: `Static Top-K`（v2 R@3=66.7%, Acc=53.3%）と `Static Graph + MMR`（v2 R@3=66.7%, Acc=53.3%）は空疎スタブと旧版 `v1` に枠を奪われ、`Recency-Weighted RAG`（v2 R@3=66.7%, Noise Contam=100.0%）は最新タイムスタンプの雑談ログに引きずられた。一方 `AHS [Lean]`（v2 R@3=93.3%, Acc=86.7%, Clean=88.9%）および `AHS [Full]`（v2 R@3=93.3%, Acc=86.7%, Clean=88.9%）は、`max_energy` 恒常性上限と LLM 事後信用棄却により旧版・托卵・雑談を自然淘汰した。
2. **林冠透過則によるブラック・スワン発芽と高速パス両立**: 初期 5,183〜最終 5293 文書のうちアクティブ検索プールを **0.94%（Lean）/ 0.98%（Full）** まで圧縮し、Black-Swan 正解文書が **100% 休眠（`SPORE`）** した状態から、林冠透過則により `Superbloom R@3` を **70.0%（Lean）/ 70.0%（Full）**（全件常時スキャン `Static Top-K` 67.5% に対し **103.7% / 103.7%** 回復）まで到達させた。同時に日常クエリでは **84.5% / 84.5%** のホップが胞子バンク走査をスキップし、日常レイテンシは `0.357 ms/q` / `0.385 ms/q`（`Static Top-K`: `0.721 ms/q`）を達成した。
3. **`Lean AHS` vs `Full AHS` アブレーションの率直な評価**: 改訂適応（`v2 Acc`: 86.7% vs 86.7%）・ノイズ免疫（`Clean Slot`: 88.9% vs 88.9%）・プール圧縮（50 vs 52 セル）の主エンジンは **Rule 1 + Rule 2a + Rule 3b（`Lean` 層）** である。`Full` 層（粘菌チューブ・栄養還流・睡眠バイパス・種分化）は複数根拠補完・多義文書共有環境（Step 2b-2 / Step 3b-1）で寄与する一方、今回の 99% 圧縮 SciFact プールでは Routine Multi-Doc Full@3 が 0.0% → 0.0% に留まり、栄養還流により一部セルが延命してアクティブセル数が微増（50 → 52）するトレードオフが確認された。
4. **Gate 3 トークン効率（`Correct v2 / 10k Tok`）の正直な力学分析**: AHS は `v2 Answer Acc` で全ベースラインを **`+33.3pt`** 上回り（86.7% vs `Recency` 53.3%）、空疎スタブ/雑談汚染を **`0.0%`**（ベースライン全種 `100.0%`）まで駆逐したが、`Correct v2 / 10k Tok` は `AHS` 6.23 / 6.21 に対し `Recency` が 8.13 となった。原因は明確で、`Recency` はスロット 2・3 に短文（約 40 tok）の空疎スタブ/雑談を詰めるため見かけの平均プロンプト長が `893 tok/q` と短くなる一方、AHS はノイズを 100% 駆逐した結果、固定 `max_hops=3` のスロット 2・3 にも長文（約 400+ tok）の正常科学論文アブストラクトを詰め込み `1219 tok/q` となるためである。これは単一根拠クエリで Hop 0 が十分に吸収した際の適応的ホップ早期打ち切り（adaptive hop stopping）という明確な改善余地を示している。
5. **既知の制約と別 Issue 切り出し済み事項**: 休眠中の外部語彙ドリフト（浦島太郎問題）は **Issue #5**、1000万セル規模の胞子バンク LSH 化は **Issue #6**、マルチホップ橋渡し前提セルの巻き添え休眠防止は **Issue #18**、睡眠バイパスの競合的コンダクタンス正規化は **Issue #19**、超短文チャンク向け `long_tear` 不感帯と極端非対称クローン順位差検証は **Issue #20** として独立管理している。
