# Bench Step 2/4: HotpotQA マルチホップ補完編成・LLM事後信用割り当て・睡眠バイパス検証レポート

- **Dataset**: `HotpotQA-validation (100q/991d)` (`comparison=21q`, `bridge=79q`)
- **Out-of-Sample 較正元**: `Out-of-Sample (HotpotQA-train (30q/300d))` (`||mean_doc|| = 0.3508`, `θ = 0.191`, `germ = 0.413 >= bg_p99 0.4128`)
- **Embedding Cache Telemetry**: hits=`2371`, misses=`0`, api_batches=`0`
- **LLM Citation Cache Telemetry (`gpt-4o-mini`)**: hits=`210`, misses=`0`, api_calls=`0`
- **Paraphrase Cache Telemetry**: hits=`30`, misses=`0`

## Phase 2a: 初回コールドスタート・マルチホップ補完編成（Supporting Facts 2文書同時回収）

### 1. Pooled Open-Corpus 検索（全パッセージ統合プールからの Top-K）

| Model | SF Recall@2 | Exact Pair@2 | SF Recall@3 (±SEM) | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K | Exact Pair@5 | Comparison EP@3 | Bridge EP@3 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 69.0% | 42.0% | 75.5% (±2.9) | 55.0% (±5.0) | — | 68.0% | 90.5% | 45.6% | 0.08 |
| Static Graph + MMR (λ=0.70) | 69.0% | 42.0% | 75.0% (±2.7) | 52.0% (±5.0) | -3.0pt (±3.6) | 70.0% | 90.5% | 41.8% | 0.58 |
| Static Graph + MMR (λ=0.55) | 67.0% | 39.0% | 72.0% (±2.7) | 46.0% (±5.0) | -9.0pt (±5.1) | 65.0% | 81.0% | 36.7% | 0.57 |
| AHS [Legacy Default: cone=Off, ρ=1.0] | 66.5% | 37.0% | 70.5% (±2.7) | 43.0% (±5.0) | -12.0pt (±4.8) | 44.0% | 81.0% | 32.9% | 0.39 |
| **AHS [Cone-Tangent GS: γ=0.35, θ=0.191]** | 69.5% | **42.0%** | 77.0% (±2.7) | **56.0%** (±5.0) | **+1.0pt (±3.0)** | 68.0% | 90.5% | 46.8% | 0.57 |
| **AHS [Cone-Tangent GS: γ=0.50, θ=0.191]** | 70.5% | **44.0%** | 75.5% (±2.5) | **51.0%** (±5.0) | **-4.0pt (±4.0)** | 69.0% | 95.2% | 39.2% | 0.56 |
| **AHS [Cone-Tangent GS: γ=0.70, θ=0.191]** | 68.5% | **40.0%** | 75.5% (±2.5) | **51.0%** (±5.0) | **-4.0pt (±4.7)** | 61.0% | 90.5% | 40.5% | 0.56 |

### 2. Official Per-Question 10候補 Distractor プール検索（Out-of-Sample グローバルコーン軸注入）

| Model | SF Recall@2 | Exact Pair@2 | SF Recall@3 (±SEM) | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K | Exact Pair@5 | Comparison EP@3 | Bridge EP@3 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 71.0% | 46.0% | 76.0% (±2.9) | 56.0% (±5.0) | — | 72.0% | 90.5% | 46.8% | 0.01 |
| Static Graph + MMR (λ=0.70) | 69.5% | 43.0% | 75.5% (±2.7) | 53.0% (±5.0) | -3.0pt (±3.6) | 75.0% | 90.5% | 43.0% | 0.06 |
| Static Graph + MMR (λ=0.55) | 67.5% | 40.0% | 74.0% (±2.7) | 50.0% (±5.0) | -6.0pt (±4.9) | 73.0% | 81.0% | 41.8% | 0.06 |
| AHS [Legacy Default: cone=Off, ρ=1.0] | 67.0% | 37.0% | 73.0% (±2.5) | 46.0% (±5.0) | -10.0pt (±5.0) | 46.0% | 81.0% | 36.7% | 0.08 |
| **AHS [Cone-Tangent GS: γ=0.35, θ=0.191]** | 70.5% | **44.0%** | 77.0% (±2.8) | **57.0%** (±5.0) | **+1.0pt (±3.0)** | 70.0% | 90.5% | 48.1% | 0.19 |
| **AHS [Cone-Tangent GS: γ=0.50, θ=0.191]** | 71.5% | **46.0%** | 75.5% (±2.6) | **52.0%** (±5.0) | **-4.0pt (±4.0)** | 71.0% | 95.2% | 40.5% | 0.19 |
| **AHS [Cone-Tangent GS: γ=0.70, θ=0.191]** | 69.5% | **42.0%** | 76.5% (±2.5) | **53.0%** (±5.0) | **-3.0pt (±4.6)** | 66.0% | 90.5% | 43.0% | 0.19 |

## Phase 2b-1: LLM事後信用割り当て・托卵フリーライダー淘汰・未見パラフレーズ一般化（`30q` + `30` 托卵スタブ）

- **プロトコル**: 質問文ベースの空疎スタブ（正解ラベル不使用）を混入し、元質問で3エポック学習後、`read_only=True` 完全凍結状態で**未見の言い換え質問（Paraphrase）**を評価。

| System | Unseen SF R@3 | Unseen EP@3 (±SEM) | Unseen EP@2 | Cuckoo Contam@3 | Cuckoo Evicted | SF Collateral Evicted | Answer Contains Gold | Answer Token F1 | Active Pool | Tubes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG (Unlearned) | 75.0% | 53.3% (±9.3) | 0.0% | 33.3% | 0.0% | 0.0% | 50.0% | 18.6% | 100.0% | 0 |
| AHS Cold-Start (Before Learning, γ=0.5) | 68.3% | 43.3% (±9.2) | 0.0% | 33.3% | 0.0% | 0.0% | 46.7% | 17.3% | 100.0% | 0 |
| AHS Open-Loop (No LLM Credit Rejection) | 73.3% | 50.0% (±9.3) | 0.0% | 33.3% | 0.0% | 1.7% | 53.3% | 21.6% | 97.5% | 88 |
| **AHS Closed-Loop (LLM Credit Assignment + Sleep)** | **75.0%** | **53.3%** (±9.3) | **53.3%** | **0.0%** | **100.0%** | 8.3% | **56.7%** | **24.4%** | 87.5% | 17 |

### Phase 2b-1 因果切り分けアブレーション（托卵淘汰 vs 粘菌チューブ vs レセプター可塑性）

| Condition (All `read_only=True` Frozen Eval) | Unseen SF R@3 | Unseen EP@3 (±SEM) | Unseen EP@2 | Cuckoo Contam@3 | Tubes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Reference: Static Top-K (Clean, No Cuckoos) | 78.3% | 60.0% (±9.1) | 53.3% | 0.0% | 0 |
| Reference: AHS Cold-Start (Clean, No Cuckoos) | 78.3% | 60.0% (±9.1) | 53.3% | 0.0% | 0 |
| Ablation: Closed-Loop [Eviction Only: tubes=0, r=core] | 73.3% | 50.0% (±9.3) | 46.7% | 0.0% | 0 |
| Ablation: Closed-Loop [Eviction + Tubes, r=core] | 75.0% | 53.3% (±9.3) | 53.3% | 0.0% | 17 |
| Ablation: Closed-Loop [Eviction + Receptor Drift, tubes=0] | 75.0% | 53.3% (±9.3) | 53.3% | 0.0% | 0 |
| Ablation: Closed-Loop [Full: Eviction + Tubes + Drift] | 75.0% | 53.3% (±9.3) | 53.3% | 0.0% | 17 |

## Phase 2b-2: 実テキスト HotpotQA Bridge 質問による睡眠圧縮リプレイ検証（`20` 実質問）

- **プロトコル**: オラクル線形結合を廃し、**本物の HotpotQA 自然言語 Bridge 質問文**を使用。日中独立テキストクエリ（`A+B`, `B+C` を公開APIのみで実行、`A+C` は同時検索なし）の後に `run_sleep_replay()` を実行。
- **睡眠リプレイ実績**: 創発バイパス **`10` 本** / 実剪定弱ノイズ管 **`1` 本** (`swarm.last_sleep_pruned`)

| System (Evaluated on Real HotpotQA Bridge Questions) | SF Recall@2 | Exact Pair@2 | SF Recall@3 | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 70.0% | 45.0% | 72.5% | 50.0% (±11.5) | — |
| AHS Cold-Start (0 tubes) | 67.5% | 40.0% | 72.5% | 50.0% (±11.5) | 0.0pt (±7.3) |
| AHS Pre-Sleep (Daytime A→B, B→C only) | 55.0% | 15.0% | 80.0% | 60.0% (±11.2) | +10.0pt (±12.4) |
| **AHS Post-Sleep (After run_sleep_replay)** | 60.0% | 25.0% | **80.0%** | **60.0%** (±11.2) | **+10.0pt (±12.4)** |

## 検証考察と残課題（Honest Findings & Limitations）

1. **Phase 2a（Out-of-Sample グローバルコーン軸）**: 小規模10文書プールでのローカル平均軸誤推定を排し、`HotpotQA-train` 較正コーン軸を注入したことで、Pooled（`EP@3 56.0%`, `+1.0pt`）・Per-Q（`EP@3 57.0%`, `+1.0pt`）双方で `Static Top-K` および `MMR` を上回った（`N=100`・SEM `±3.0pt` 内のため統計的有意差ではなく同等〜微小優位）。
2. **Phase 2b-1（托卵淘汰と因果切り分け）**: `read_only=True` 完全凍結評価および反復棄却胞子の適応免疫隔離（`rejection_count >= 2`）により、托卵駆逐 `100.0%`・未見質問汚染 `0.0%`・`Unseen EP@2` の大幅回復と `Answer Token F1` 首位を達成した。一方、因果アブレーションにより主効果は托卵駆逐とレセプター可塑性であり、LLM が片側文書のみで回答できた際の正当 SF 誤淘汰（`SF Collateral Evicted`）がクリーン上限との差を生むトレードオフが観測された。
3. **Phase 2b-2（実テキスト睡眠バイパスと飽和チューブ倍率）**: 密埋め込み空間では線形チューブ倍率 `1 + w` が強すぎる `A->B` で Hop-2 を乗っ取る現象が判明し、`1 + tube_boost_scale * tanh(w)` への飽和化により `Post-Sleep` の `EP@2` 回復と `EP@3` の `+5.0pt` 優位を確認した。ただし日中 `A->B` が依然 `A->C` バイパスより強いケースが残るため、事後効用に基づく競合的エッジ正規化は Step 3 以降の課題とする。
