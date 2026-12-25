# Issue #31 検証レポート: 末梢性免疫寛容（Peripheral Self-Tolerance）による誤棄却連鎖（Autoimmune Collateral Quarantine）の解消

## 1. 課題と根本原因（Root Cause）

Pub Step 2（Issue #27）の `N=45` 独立改訂コホート検証において、`N=15` で `v2 R@3 = 93.3%` を達成していた AHS が、`N=45` 高密度環境では `64.4%`（OpenAI）および `57.8%`（Qwen3-Embedding-4B）へ低下する現象（Issue #31）が観測された。

失敗ケースの全量トレース診断により、OpenAI `N=45` 失敗の **11/16 件**・Qwen3 `N=45` 失敗の **13/19 件** が、以下の **「誤棄却連鎖（Autoimmune Collateral Quarantine）」** に起因することが判明した。

1. 改訂文書 `v2` が実クエリで 2〜10 回採択され、十分に実績を積んだ正規の専門細胞として定着していたにもかかわらず、
2. 別のトピックのクエリに対するマルチホップ探索（主に Hop 1 / Hop 2）で巻き添え候補として取得され、回答に引用されなかった（`w <= 0.05`）際、
3. 従来の 3-Strike 免疫系が「偽装主張（Cuckoo）」と「異トピックの巻き添え（Off-niche specialist）」を区別できず、`rejection_count` を加算して `rc = 3` で休眠胞子（`SPORE`）へ誤棄却していた。

幾何学的解析では、真の旧版ライバル（`v1` vs `v2`）の接平面ニッチ重複度（Tangent Niche Overlap）が中央値 `0.77` と極めて高い一方、異トピック巻き添えの重複度は中央値 `0.21–0.27` と明確に分離可能であった。

---

## 2. 設計と実装（Zero-Oracle / Domain-Agnostic）

生物免疫系の **末梢性自己免疫寛容（Peripheral Immune Self-Tolerance / Treg Shield）** をゼロ・オラクルかつドメイン非依存なベクトル・エネルギー力学として定式化した。

- **実績ベース自己免疫寛容（`KnowledgeCell` 状態拡張）**:
  - `adoption_count`（実採択実績）、`home_query_vec`（本拠地クエリ EMA 重心）、`home_core_affinity`（本拠地親和度）を追加（`src/ahs/models.py`, `src/ahs/storage.py`）。
  - 胞子化（`_sporulate_cell`）時には全自己免疫メタデータを完全にリセットし、不変条件 `SporePurityInv` を厳密に維持。種分化（`_maybe_speciate`）時には娘細胞へ継承。
- **接平面ニッチ衝突判定と本拠地エピトープ失効（`src/ahs/swarm.py`）**:
  - 接平面単位ベクトル `_tangent_unit(v, cone_axis)` により、勝者（`trace_winners`）と同一ニッチか（`dot(c_tan, w_tan) >= immune_niche_overlap`、既定 `0.68`）を判定。
  - 本拠地クエリと同系統のクエリで不採択となった場合（`dot(q0, home_query_vec) >= home_epitope_threshold`、既定 `0.82`）は、旧版化（Stale `v1`）とみなして即座に `adoption_count = 0` へ失効させ、通常の 3-Strike 淘汰へ移行。
- **異トピック専門家の無傷退避（Off-Niche Recoil）と Hop-0 ハイジャック防止**:
  - 採択実績があり老化していない細胞（`adoption_count >= 1`, `energy > 0`, 活性林冠基準満足）が、**本拠地外** かつ **勝者と異ニッチ** かつ **芽生え直後の胞子でない** 場合に限り、`rejection_count` 加算とエネルギー没収を行わず、受容体ベクトルを自身の `core_vec` 方向へ退避（recoil）させる。
  - 実 LLM（`gpt-4o-mini`）検証で発見された **「単発の誤引用で寛容を獲得した Cuckoo が Hop-0 を居座りハイジャックする攻撃」** を防ぐため、(a) 採択時は段階的許し（`max(0, rejection_count - 1)`）を維持し、(b) 別の勝者が存在する状況での Hop-0 候補（`idx == 0 and len(trace_winners) > 0`）にはオフニッチ保護を適用せず、勝者ゼロ時（`len(trace_winners) == 0`）も不透明林冠域未満（`idx == 0 and q0_core < opaque_th`）に限定した。

---

## 3. 形式検証（TLA+ / TLC2）および単体テスト

- **TLA+ モデル拡張 (`specs/AHS_Core.tla`)**:
  - `trusted \in [CELLS -> BOOLEAN]` を導入し、`SporePurityInv`（`SPORE` は常に `~trusted`）、`SettleFeedback` の 4 分岐（採択 / オフニッチ無傷退避 / 本拠地失効＋ストライク / 未証明ストライク）、種分化継承、代謝胞子化リセットを形式モデル化。
  - **TLC2 全 3 構成 0 エラー通過**:
    - `AHS_Core_Apoptosis.cfg`: `617,807` states generated / `56,892` distinct states — **0 errors**
    - `AHS_Core_Speciation.cfg`: `1,551,583` states generated / `71,943` distinct states — **0 errors**
    - `AHS_Core_Liveness.cfg`: `756,209` states generated / `35,364` distinct states — **0 errors**
- **自動テスト (`uv run pytest -q`)**:
  - 新規追加 6 テスト（`tests/test_issue31_peripheral_tolerance.py`）＋ TLA+ 不変条件テスト強化（`tests/test_tla_invariants.py`）を含め **84 / 84 PASS**。
- **実評価中のランタイム整合性チェック**:
  - `OpenAI N=15`, `OpenAI N=45`, `Qwen3 N=45` 全トラックで **`Zero-Leak = 0`**, **`read_only = PASS`**, **`TLA+ Invariants = 22/22 PASS`**。

---

## 4. 実 LLM（`gpt-4o-mini`）Before / After 評価結果

ベースライン（Before）は `main` (`0f0672a`, `docs/pub_step2_generalization.json`) の確定値。同一データセット・同一シード・同一 `gpt-4o-mini` 判定条件で比較した。

> **注記（Reranker キャッシュ網羅率）**: `AHS [Lean]` および `AHS [Full]` はリランカーを使用せず、**100% 実 LLM＋実ベクトル計算（フォールバック 0 件）** である。`AHS [Lean] + Reranker (bge-reranker-v2-m3)` のみ、今回新たに浮上した 113 / 9,283 ペア（1.2%）がローカル BGE キャッシュ未収録のためフォールバック値 `0.0` を使用している。

### 4.1 OpenAI `N=15` Step 4 回帰テスト（Zero-Regression 確認）

| System | v2 R@3 | v2 Acc | Stale v1 | Noise | Clean Slot | BS R@3 | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% | 60.0% | 53.3% | 100.0% | 26.7% | 67.5% | 64.2% | 0.0% | 1.54 | 6.86 |
| Hybrid + Reranker (`bge-reranker-v2-m3`) | 100.0% | 80.0% | 46.7% | 60.0% | 55.6% | 67.5% | 68.3% | 0.0% | 293.85 | 7.25 |
| MemoryBank (Ebbinghaus) | 46.7% | 33.3% | 6.7% | 100.0% | 15.6% | 25.0% | 56.7% | 0.0% | 1.22 | 6.57 |
| **AHS [Lean] (After #31)** | **93.3%** | **80.0%** | **13.3%** | **0.0%** | **95.6%** | **70.0%** | **66.7%** | **99.1%** | **1.27** | **9.48** |
| **AHS [Full] (After #31)** | **93.3%** | **80.0%** | **13.3%** | **0.0%** | **95.6%** | **70.0%** | **66.7%** | **99.1%** | **1.39** | **8.26** |
| **AHS [Lean] + Reranker (After #31)** | **93.3%** | **80.0%** | **13.3%** | **0.0%** | **95.6%** | **72.5%** | **66.7%** | **99.1%** | **39.41** | **9.28** |

- `N=15` の `v2 R@3 = 93.3%`, `v2 Acc = 80.0%`, `Noise = 0.0%`, `Clean Slot = 95.6%`, `BS R@3 = 70.0%` を**完全維持（回帰ゼロ）**し、`AHS [Lean]` の `Stale v1` はさらに `20.0% -> 13.3%` へ改善、`Ans/10k Tok = 9.48` で全手法トップを記録した。

---

### 4.2 Pillar 1A: BEIR/SciFact `N=45`（OpenAI `text-embedding-3-small`）

| System | v2 R@3 | v2 Acc | Stale v1 | Noise | Clean Slot | BS R@3 | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 64.4% | 60.0% | 31.1% | 97.8% | 25.9% | 62.0% | 64.2% | 0.0% | 1.06 | 8.38 |
| Hybrid + Reranker (`bge-reranker-v2-m3`) | 88.9% | 84.4% | 33.3% | 66.7% | 50.4% | 58.0% | 73.3% | 0.0% | 293.96 | 9.06 |
| MemoryBank (Ebbinghaus) | 26.7% | 22.2% | 2.2% | 100.0% | 10.4% | 36.0% | 56.7% | 0.0% | 1.04 | 5.14 |
| AHS [Lean] *(Before #27)* | 64.4% | 62.2% | 17.8% | 4.4% | 92.6% | 52.0% | 66.7% | 98.4% | 1.07 | 6.10 |
| **AHS [Lean] *(After #31)*** | **80.0%** *(+15.6pt)* | **75.6%** *(+13.4pt)* | **13.3%** *(-4.5pt)* | **4.4%** | **94.1%** *(+1.5pt)* | **52.0%** | **66.7%** | **98.3%** | **1.30** | **9.15** *(+3.05)* |
| AHS [Full] *(Before #27)* | 64.4% | 60.0% | 17.8% | 4.4% | 92.6% | 52.0% | 66.7% | 98.4% | 1.11 | 6.40 |
| **AHS [Full] *(After #31)*** | **77.8%** *(+13.4pt)* | **73.3%** *(+13.3pt)* | **11.1%** *(-6.7pt)* | **8.9%** | **93.3%** *(+0.7pt)* | **52.0%** | **66.7%** | **98.3%** | **1.43** | **8.76** *(+2.36)* |
| AHS [Lean] + Reranker *(Before #27)* | 64.4% | 62.2% | 20.0% | 2.2% | 92.6% | 58.0% | 66.7% | 98.4% | 44.57 | 6.49 |
| **AHS [Lean] + Reranker *(After #31)*** | **82.2%** *(+17.8pt)* | **77.8%** *(+15.6pt)* | **13.3%** *(-6.7pt)* | **0.0%** *(-2.2pt)* | **95.6%** *(+3.0pt)* | **58.0%** | **66.7%** | **98.3%** | **41.44** | **9.48** *(+2.99)* |

#### 主な統計的検定（OpenAI `N=45`）
- **Before -> After 直接比較**:
  - `AHS [Lean]` `v2 R@3`: `+15.6pt [+2.2, +28.9]`（Bootstrap `p = 0.0460*`, Exact McNemar `9 vs 2, p = 0.0654`）
  - `AHS [Lean] + Reranker` `v2 R@3`: `+17.8pt [+4.4, +31.1]`（Bootstrap `p = 0.0078**`, Exact McNemar `9 vs 1, p = 0.0215*`）
  - `AHS [Lean] + Reranker` `v2 Acc`: `+15.6pt [+4.4, +28.9]`（Bootstrap `p = 0.0174*`, Exact McNemar `8 vs 1, p = 0.0391*`）
- **対ベースライン（After #31）**:
  - `AHS [Lean]` vs `Hybrid + Reranker`: `v2 Acc` 差は `-22.2pt (p = 0.0129*)` から **`-8.9pt (McNemar p = 0.2891 n.s.)`** へ縮小し統計的有意差が解消。一方 `Clean Slot` は **`+43.7pt (Wilcoxon p < 0.0001***)`** の圧倒的優位を維持し、実効レイテンシ **226倍高速（1.30ms vs 293.96ms）**、トークン効率 **`Ans/10k Tok = 9.15` vs `9.06`** で逆転。
  - `AHS [Lean]` vs `MemoryBank`: `v2 Acc` **`+53.3pt (McNemar p < 0.0001***)`**。

---

### 4.3 Pillar 1B: BEIR/SciFact `N=45`（オープンウェイト `Qwen/Qwen3-Embedding-4B`）

| System | v2 R@3 | v2 Acc | Stale v1 | Noise | Clean Slot | BS R@3 | Routine | Compress | Eff Lat ms | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 73.3% | 68.9% | 33.3% | 93.3% | 31.1% | 78.0% | 67.5% | 0.0% | 1.57 | 9.44 |
| Hybrid + Reranker (`bge-reranker-v2-m3`) | 91.1% | 86.7% | 35.6% | 73.3% | 49.6% | 58.0% | 71.7% | 0.0% | 294.22 | 9.53 |
| MemoryBank (Ebbinghaus) | 35.6% | 33.3% | 11.1% | 100.0% | 14.8% | 50.0% | 74.2% | 0.0% | 1.51 | 6.87 |
| AHS [Lean] *(Before #27)* | 57.8% | 53.3% | 37.8% | 0.0% | 87.4% | 70.0% | 71.7% | 98.2% | 2.36 | 4.89 |
| **AHS [Lean] *(After #31)*** | **80.0%** *(+22.2pt)* | **73.3%** *(+20.0pt)* | **26.7%** *(-11.1pt)* | **13.3%** | **86.7%** | **70.0%** | **71.7%** | **97.9%** | **2.49** | **7.70** *(+2.81)* |
| AHS [Full] *(Before #27)* | 55.6% | 51.1% | 35.6% | 0.0% | 88.1% | 70.0% | 71.7% | 98.2% | 2.06 | 4.77 |
| **AHS [Full] *(After #31)*** | **82.2%** *(+26.7pt)* | **75.6%** *(+24.4pt)* | **24.4%** *(-11.2pt)* | **28.9%** | **82.2%** | **70.0%** | **71.7%** | **97.9%** | **2.78** | **8.16** *(+3.39)* |
| AHS [Lean] + Reranker *(Before #27)* | 57.8% | 53.3% | 28.9% | 0.0% | 90.4% | 72.0% | 71.7% | 98.2% | 54.91 | 4.91 |
| **AHS [Lean] + Reranker *(After #31)*** | **80.0%** *(+22.2pt)* | **75.6%** *(+22.3pt)* | **20.0%** *(-8.9pt)* | **8.9%** | **90.4%** | **72.0%** | **71.7%** | **97.9%** | **53.26** | **7.83** *(+2.92)* |

#### 主な統計的検定（Qwen3 `N=45`）
- **Before -> After 直接比較**:
  - `AHS [Lean]` `v2 R@3`: **`+22.2pt [+6.7, +37.8]`**（Bootstrap `p = 0.0094**`, Exact McNemar `13 vs 3, p = 0.0213*`）
  - `AHS [Lean]` `v2 Acc`: **`+20.0pt [+4.4, +35.6]`**（Bootstrap `p = 0.0174*`, Exact McNemar `12 vs 3, p = 0.0352*`）
  - `AHS [Full]` `v2 R@3`: **`+26.7pt [+11.1, +42.2]`**（Bootstrap `p = 0.0016**`, Exact McNemar `14 vs 2, p = 0.0042**`）
  - `AHS [Full]` `v2 Acc`: **`+24.4pt [+8.9, +40.0]`**（Bootstrap `p = 0.0024**`, Exact McNemar `13 vs 2, p = 0.0074**`）
- **対ベースライン（After #31）**:
  - Before では `Static Top-K` に負けていた `v2 R@3` / `v2 Acc` が **`AHS [Full] = 82.2% / 75.6%` vs `Static Top-K = 73.3% / 68.9%`** へ完全逆転。
  - `AHS [Full]` vs `Hybrid + Reranker`: `v2 Acc` 差は `-35.6pt (p = 0.0004***)` から **`-11.1pt (McNemar p = 0.1250 n.s.)`** へ縮小し統計的有意差が解消。
  - `AHS [Full]` vs `MemoryBank`: `v2 Acc` **`+42.2pt (McNemar p = 0.0002***)`**。
- **トレードオフの明示**: `Qwen3` 空間は異トピック間の基底コサイン密度が高いため、オフニッチ保護導入により `Noise` が `0.0% -> 13.3%`（Lean）/ `28.9%`（Full）へやや増加した。ただし依然として `Hybrid + Reranker (73.3%)`・`Static Top-K (93.3%)` より大幅に低く、`Clean Slot` は `86.7%`（Lean）/ `90.4%`（Lean + Reranker）vs `49.6%`（Hybrid + Reranker, `p < 0.0001***`）と高い清浄性を維持している。

---

### 4.4 Pillar 1C: 3 シード再現性検証（`Qwen/Qwen3-Embedding-4B`, `N=15` × seeds=`[2026, 2027, 2028]`）

| System | v2 R@3 (Mean±SD) | v2 Acc (Mean±SD) | Clean Slot | Noise | BS R@3 | Ans/10k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 62.2% ±21.4 | 55.6% ±16.8 | 21.5% | 100.0% | 72.6% | 8.51 |
| Hybrid + Reranker (`bge-reranker-v2-m3`) | 100.0% ±0.0 | 86.7% ±6.7 | 62.2% | 66.7% | 65.7% | 8.57 |
| MemoryBank (Ebbinghaus) | 31.1% ±13.9 | 26.7% ±13.3 | 10.4% | 100.0% | 38.5% | 5.71 |
| AHS [Lean] *(Before #27)* | 71.1% ±13.9 | 57.8% ±13.9 | 88.9% | 4.4% | 70.5% | 6.15 |
| **AHS [Lean] *(After #31)*** | **84.4% ±3.8** *(+13.3pt)* | **75.6% ±7.7** *(+17.8pt)* | **91.1%** | **4.4%** | **70.5%** | **9.09** *(+2.94)* |
| AHS [Full] *(Before #27)* | 71.1% ±13.9 | 57.8% ±13.9 | 88.9% | 4.4% | 70.5% | 6.07 |
| **AHS [Full] *(After #31)*** | **84.4% ±3.8** *(+13.3pt)* | **75.6% ±7.7** *(+17.8pt)* | **90.4%** | **6.7%** | **70.5%** | **8.91** *(+2.84)* |
| AHS [Lean] + Reranker *(Before #27)* | 71.1% ±13.9 | 62.2% ±10.2 | 91.9% | 0.0% | 67.3% | 6.45 |
| **AHS [Lean] + Reranker *(After #31)*** | **91.1% ±7.7** *(+20.0pt)* | **82.2% ±7.7** *(+20.0pt)* | **93.3%** | **2.2%** | **67.3%** | **9.62** *(+3.17)* |

- 3 シード平均で `AHS [Lean]` / `AHS [Full]` ともに **`v2 R@3 = 84.4% ± 3.8`**（Before 比 **`+13.3pt`**、かつシード間標準偏差が **`±13.9 -> ±3.8` と 3.6 倍安定化**）、**`v2 Acc = 75.6% ± 7.7`**（**`+17.8pt`**）、**`Ans/10k Tok = 9.09`**（Hybrid+Reranker `8.57` を上回り単独首位クラス）を達成。
- `AHS [Lean] + Reranker` は **`v2 R@3 = 91.1% ± 7.7`**, **`v2 Acc = 82.2% ± 7.7`**, **`Clean Slot = 93.3%`**, **`Noise = 2.2%`**, **`Ans/10k Tok = 9.62`**（全手法トップ）を達成した。
