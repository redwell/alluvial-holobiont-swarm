# Bench Step 4/4: 実テキスト動的ライフサイクル総合耐久テストレポート

- **Base Corpus**: `BEIR/SciFact-test (300q/5183d)`（初期 `5183` 文書 → 最終 `5293` 文書）
- **3 非重複コホート**: Routine=`20` / Revised v1→v2=`15` / Black-Swan=`20`
- **動的敵対ノイズ流入（Train-Only 生成）**: 空疎スタブ（Cuckoo）=`35` 件 ＋ 雑談ログ（Chatter）=`60` 件
- **Out-of-Sample 較正元**: `Out-of-Sample (BEIR/SciFact-train (100q/5183d))` (`||mean_doc|| = 0.5210`, `θ_canopy = 0.291`, `θ_germ = 0.432 >= bg_p99 0.4317`)
- **ゼロリーク・不変性検証**: Train/Eval 重複 = `PASS (0 overlaps)` / 評価時 `read_only=True` 不変性 = `PASS` / TLA+ 境界検証 = `22/22 PASS`
- **Embedding Cache Telemetry**: hits=`10685`, misses=`0`, api_batches=`0`
- **LLM Citation Cache Telemetry**: hits=`667`, misses=`0`, api_calls=`0`
- **Step 4 Scenario Cache Telemetry**: hits=`46`, misses=`0`

## 1. Go/No-Go ゲート判定サマリー（Step 4 単体）

| Gate | 合格基準 | 実測結果 | 判定 |
| :--- | :--- | :--- | :---: |
| Gate 1: 改訂適応・ノイズ免疫 | 全ベースライン比 v2 R@3 ≥ +15pt, Clean Slot ≥ 85%, v2 Answer Acc ≥ +15pt | AHS min v2 R@3=93.3% (vs best base 73.3%, +20.0pt), Clean=91.1%, Acc=86.7% (vs best base 60.0%, +26.7pt) | **PASS** |
| Gate 2: 長期休眠スーパーブルーム | 休眠率 100%, Oracle Top-K 回復率 ≥ 80%, Recency 以上 | Dormancy=100.0%, Oracle Recovery=103.7%, AHS min BS R@3=70.0% vs Recency 67.5% | **PASS** |
| Gate 3: 検索プール圧縮＆トークン効率 | Active Pool ≤ 10% (圧縮 ≥ 90%), Fast-Path ≥ 80%, 10k-Tok 正答数 首位 | Max Active Pool=0.91% (圧縮 99.09%), Min Fast-Path=84.5%, AHS min 6.53 vs best base 8.94 ans/10k-tok | **FAIL** |
| Gate 4: TLA+ 形式安全性 ＆ 凍結評価 | 全フェーズ境界 TLA+ 不変条件 100% PASS ＆ read_only=True ビット完全不変 | TLA+ Checks 22/22 PASS, read_only Immutability=PASS | **PASS** |

## 2. Cohort 2: 仕様改訂 (`v1 -> v2`) ・空疎スタブ/雑談ノイズ耐性 ＆ `gpt-4o-mini` 最終回答精度

| System | v2 Recall@3 (±SEM) | Δ v2 R@3 vs Top-K | Stale v1 Contam@3 | Noise Contam@3 | Clean Slot Suppress | v2 Answer Acc (±SEM) | Δ Acc vs Top-K | Answer F1 | Stale v1 Halluc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% (±11.8) | — | 53.3% | 100.0% | 26.7% | 60.0% (±13.1) | — | 21.1% | 0.0% |
| Recency-Weighted RAG | 73.3% (±11.8) | +0.0pt (±0.0) | 26.7% | 100.0% | 24.4% | 60.0% (±13.1) | +0.0pt (±0.0) | 21.0% | 0.0% |
| Static Graph + MMR (λ=0.70) | 66.7% (±12.6) | -6.7pt (±11.8) | 0.0% | 100.0% | 35.6% | 53.3% (±13.3) | -6.7pt (±11.8) | 17.8% | 0.0% |
| **AHS [Lean: Plasticity + Immune + Spores]** | 93.3% (±6.7) | +20.0pt (±10.7) | 26.7% | 0.0% | 91.1% | 86.7% (±9.1) | +26.7pt (±11.8) | 27.6% | 0.0% |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 93.3% (±6.7) | +20.0pt (±10.7) | 26.7% | 0.0% | 91.1% | 86.7% (±9.1) | +26.7pt (±11.8) | 27.5% | 0.0% |

## 3. Cohort 3 & Cohort 1: 長期休眠ブラック・スワン発芽 ＆ 日常運用継続精度（`Lean` vs `Full` アブレーション）

| System | Pre-Crisis Dormancy | Black-Swan R@3 (±SEM) | Black-Swan R@5 | Oracle Top-K Recovery | Routine R@3 (±SEM) | Routine Multi-Doc Full@3 | Clones | Tubes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 0.0% | 67.5% (±9.8) | 80.0% | 100.0% | 64.2% (±9.2) | 12.5% | 0 | 0 |
| Recency-Weighted RAG | 0.0% | 67.5% (±9.8) | 80.0% | 100.0% | 64.2% (±9.2) | 12.5% | 0 | 0 |
| Static Graph + MMR (λ=0.70) | 0.0% | 70.0% (±9.9) | 72.5% | 103.7% | 56.7% (±9.9) | 12.5% | 0 | 0 |
| **AHS [Lean: Plasticity + Immune + Spores]** | 100.0% | 70.0% (±9.9) | 77.5% | 103.7% | 66.7% (±8.5) | 0.0% | 0 | 0 |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 100.0% | 70.0% (±9.9) | 77.5% | 103.7% | 66.7% (±8.5) | 0.0% | 2 | 5 |

## 4. 検索プール圧縮・レイテンシ・APIトークン消費効率

| System | Active / Total Docs | Pool Compression | Routine Fast-Path | Routine Lat (ms/q) | Overall Lat (ms/q) | Avg Prompt Tok/q | Grounded Signal Ratio | Prompt Tok / Correct v2 | Correct v2 / 10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 0.710 | 0.891 | 1020 | 35.0% | 1457 | 6.86 |
| Recency-Weighted RAG | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 0.731 | 1.085 | 897 | 42.3% | 1118 | 8.94 |
| Static Graph + MMR (λ=0.70) | 5293 / 5293 (100.00%) | 0.00% | 0.0% | 2.334 | 3.481 | 973 | 34.8% | 1336 | 7.48 |
| **AHS [Lean: Plasticity + Immune + Spores]** | 47 / 5293 (0.89%) | 99.11% | 84.5% | 0.346 | 1.230 | 1185 | 33.3% | 1530 | 6.53 |
| **AHS [Full: + Tubes/Reflux/Sleep + Speciation]** | 48 / 5293 (0.91%) | 99.09% | 84.5% | 0.335 | 1.068 | 1175 | 33.4% | 1491 | 6.71 |

- **運用時トークン会計の正直な開示**: AHS の検索プール圧縮・代謝・睡眠リプレイ（`step_metabolism` / `run_sleep_replay`）の LLM トークン消費は **`0` トークン**（完全ローカル行列演算）。一方、オンライン回答合成時に `citations` JSON フィールドを併記する出力オーバーヘッドが約 **`25` output tok/q** 発生する。

## 5. 連続タイムライン推移（`AHS [Lean]` vs `AHS [Full]`）

| Phase | t | System | Active Cells | Active Pool % | Black-Swan SPORE % | v1 Evicted % | Cuckoo SPORE % | Chatter SPORE % | Clones | Tubes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 Ep 1 | 10 | AHS [Lean: Plasticity + Immune + Spores] | 5180/5183 | 99.94% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 1 | 10 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 5180/5183 | 99.94% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 6 |
| Phase 1 Ep 2 | 20 | AHS [Lean: Plasticity + Immune + Spores] | 5096/5183 | 98.32% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 2 | 20 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 5096/5183 | 98.32% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 6 |
| Phase 1 Ep 3 | 30 | AHS [Lean: Plasticity + Immune + Spores] | 4369/5183 | 84.29% | 24.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 3 | 30 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 4369/5183 | 84.29% | 24.0% | 0.0% | 0.0% | 0.0% | 0 | 9 |
| Phase 1 Ep 4 | 40 | AHS [Lean: Plasticity + Immune + Spores] | 42/5183 | 0.81% | 100.0% | 26.7% | 0.0% | 0.0% | 0 | 0 |
| Phase 1 Ep 4 | 40 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 41/5183 | 0.79% | 100.0% | 33.3% | 0.0% | 0.0% | 0 | 6 |
| Phase 2 Ep 1 | 100 | AHS [Lean: Plasticity + Immune + Spores] | 91/5248 | 1.73% | 100.0% | 26.7% | 14.3% | 66.7% | 0 | 0 |
| Phase 2 Ep 1 | 100 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 90/5248 | 1.71% | 100.0% | 33.3% | 14.3% | 66.7% | 0 | 7 |
| Phase 2 Ep 2 | 120 | AHS [Lean: Plasticity + Immune + Spores] | 57/5263 | 1.08% | 100.0% | 33.3% | 94.3% | 100.0% | 0 | 0 |
| Phase 2 Ep 2 | 120 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 57/5263 | 1.08% | 100.0% | 33.3% | 94.3% | 100.0% | 0 | 7 |
| Phase 2 Ep 3 | 140 | AHS [Lean: Plasticity + Immune + Spores] | 58/5278 | 1.10% | 100.0% | 33.3% | 97.1% | 91.1% | 0 | 0 |
| Phase 2 Ep 3 | 140 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 62/5278 | 1.17% | 100.0% | 33.3% | 97.1% | 88.9% | 2 | 6 |
| Phase 2 Ep 4 | 160 | AHS [Lean: Plasticity + Immune + Spores] | 47/5293 | 0.89% | 100.0% | 66.7% | 100.0% | 98.3% | 0 | 0 |
| Phase 2 Ep 4 | 160 | AHS [Full: + Tubes/Reflux/Sleep + Speciation] | 48/5293 | 0.91% | 100.0% | 66.7% | 100.0% | 98.3% | 2 | 5 |

## 6. 検証考察と正直な限界（Honest Findings & Limitations）

1. **改訂 `v1 -> v2` と敵対ノイズ耐性（完全一律 `initial_energy=0.65` 投入）**: 全文書種別（初期・`v2`・Cuckoo・Chatter）をメタデータ無差別の同一初期 ATP `0.65` で投入した条件下で、`Static Top-K`（v2 R@3=73.3%, Stale v1=53.3%, Noise=100.0%, Acc=60.0%）と `Static Graph + MMR`（v2 R@3=66.7%, Stale v1=0.0%, Noise=100.0%, Acc=53.3%）および `Recency-Weighted RAG`（v2 R@3=73.3%, Stale v1=26.7%, Noise=100.0%, Acc=60.0%）はいずれも新着の空疎スタブ（Cuckoo）や雑談ログに枠を奪われた。一方 `AHS [Lean]`（v2 R@3=93.3%, Acc=86.7%, Noise=0.0%, Clean=91.1%）および `AHS [Full]`（v2 R@3=93.3%, Acc=86.7%, Noise=0.0%, Clean=91.1%）は、`max_energy` 恒常性上限・混雑地代・LLM 事後信用棄却のみで托卵を `100%`・雑談をほぼ完全に駆逐し、Clean Slot と回答精度で全ベースラインを上回った。さらに老齢・不信林冠透過則（`canopy_vitality_ratio`・被棄却林冠開放）・非汚染傍観者保護・適応的二次免疫（3ストライク能動アポトーシス）・コア類似ニッチ競合置換（Issue #22）により、既存林冠ロックイン（Incumbent Canopy Lock-In）を解消し、旧版 `v1` の淘汰と新着改訂 `v2` の世代交代を完全一律 `E_0=0.65` 下で達成した（Gate 1 PASS）。
2. **林冠透過則によるブラック・スワン発芽と高速パス両立**: 初期 5,183〜最終 5,293 文書のうちアクティブ検索プールを **0.89%（Lean）/ 0.91%（Full）** まで圧縮し、Black-Swan 正解文書が **100.0% 休眠（`SPORE`）** した状態から、林冠透過則により `Superbloom R@3` を **70.0%（Lean）/ 70.0%（Full）**（全件常時スキャン `Static Top-K` 67.5% に対し **103.7% / 103.7%** 回復）まで到達させた。同時に日常クエリでは **84.5% / 84.5%** のホップが胞子バンク走査をスキップし、日常レイテンシは `0.346 ms/q` / `0.335 ms/q`（`Static Top-K`: `0.710 ms/q`）を達成した。
3. **`Lean AHS` vs `Full AHS` アブレーションの率直な評価**: 改訂適応（`v2 Acc`: 86.7% vs 86.7%）・ノイズ免疫（`Clean Slot`: 91.1% vs 91.1%）・プール圧縮（47 vs 48 セル）の主エンジンは **Rule 1 + Rule 2a + Rule 3b（`Lean` 層）** である。`Full` 層（粘菌チューブ・栄養還流・睡眠バイパス・種分化）は複数根拠補完・多義文書共有環境（Step 2b-2 / Step 3b-1）で寄与する一方、今回の高圧縮プールでは Routine Multi-Doc Full@3 が 0.0% → 0.0% に留まり、栄養還流によりアクティブセル数が微増（47 → 48）するトレードオフが確認された。
4. **Gate 3 トークン効率（`Correct v2 / 10k Tok`）の正直な力学分析**: AHS は `v2 Answer Acc` で `Recency` を **`+26.7pt`** 上回り（86.7% vs 60.0%）、敵対ノイズ汚染も `0.0%`（ベースライン `100.0%〜100.0%`）まで抑え込んだ。一方、Cohort 2 の 15 問で算出する `Correct v2 / 10k Tok` は `AHS` `6.53` / `6.71` に対し `Recency` が `8.94` となった。これは Cohort 2 における平均プロンプト長が `Recency` **`671 tok/q`**（全コホート平均 `897 tok/q`）であるのに対し、`AHS` が **`1326 tok/q`**（全コホート平均 `1185 tok/q`）であるためである：`Recency` はスロット 2・3 に短文（約 35〜45 tok）の空疎スタブ/雑談を詰めるため見かけのプロンプト長が短くなる一方、AHS はノイズを駆逐した結果、固定 `max_hops=3` のスロット 2・3 にも長文（約 400+ tok）の正常科学論文アブストラクトを詰め込む。これは単一根拠クエリで Hop 0 が十分に吸収した際の適応的ホップ早期打ち切り（Issue #23）という明確な改善余地を示している。
5. **既知の制約と別 Issue 切り出し済み事項**: 休眠中の外部語彙ドリフト（浦島太郎問題）は **Issue #5**、1000万セル規模の胞子バンク LSH 化は **Issue #6**、マルチホップ橋渡し前提セルの巻き添え休眠防止は **Issue #18**、睡眠バイパスの競合的コンダクタンス正規化は **Issue #19**、超短文チャンク向け `long_tear` 不感帯と極端非対称クローン順位差検証は **Issue #20**、適応的ホップ早期打ち切りによるトークン効率改善は **Issue #23** として独立管理している。
