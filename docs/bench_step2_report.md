# Bench Step 2/4: HotpotQA マルチホップ補完編成・LLM事後信用割り当て・睡眠バイパス検証レポート

- **Dataset**: `HotpotQA-validation (100q/991d)` (`comparison=21q`, `bridge=79q`)
- **Out-of-Sample 較正元**: `Out-of-Sample (HotpotQA-train (30q/300d))` (`||mean_doc|| = 0.3508`, `θ = 0.191`, `germ = 0.413 >= bg_p99 0.4128`)
- **Embedding Cache Telemetry**: hits=`2102`, misses=`0`, api_batches=`0`
- **LLM Cache Telemetry (`gpt-4o-mini`)**: hits=`180`, misses=`0`, api_calls=`0`

## Phase 2a: 初回コールドスタート・マルチホップ補完編成（Supporting Facts 2文書同時回収）

### 1. Pooled Open-Corpus 検索（全パッセージ統合プールからの Top-K）

| Model | SF Recall@2 | Exact Pair@2 | SF Recall@3 (±SEM) | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K | Exact Pair@5 | Comparison EP@3 | Bridge EP@3 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 69.0% | 42.0% | 75.5% (±2.9) | 55.0% (±5.0) | — | 68.0% | 90.5% | 45.6% | 0.08 |
| Static Graph + MMR (λ=0.70) | 69.0% | 42.0% | 75.0% (±2.7) | 52.0% (±5.0) | -3.0pt (±3.6) | 71.0% | 90.5% | 41.8% | 0.66 |
| Static Graph + MMR (λ=0.55) | 67.0% | 39.0% | 72.0% (±2.7) | 46.0% (±5.0) | -9.0pt (±5.1) | 65.0% | 81.0% | 36.7% | 0.65 |
| AHS [Legacy Default: cone=Off, ρ=1.0] | 66.5% | 37.0% | 70.5% (±2.7) | 43.0% (±5.0) | -12.0pt (±4.8) | 44.0% | 81.0% | 32.9% | 0.39 |
| **AHS [Cone-Tangent GS: γ=0.35, θ=0.191]** | 69.5% | **42.0%** | 77.0% (±2.7) | **56.0%** (±5.0) | **+1.0pt (±3.0)** | 68.0% | 90.5% | 46.8% | 0.57 |
| **AHS [Cone-Tangent GS: γ=0.50, θ=0.191]** | 70.5% | **44.0%** | 76.0% (±2.5) | **52.0%** (±5.0) | **-3.0pt (±3.9)** | 69.0% | 95.2% | 40.5% | 0.56 |
| **AHS [Cone-Tangent GS: γ=0.70, θ=0.191]** | 68.5% | **40.0%** | 75.5% (±2.5) | **51.0%** (±5.0) | **-4.0pt (±4.7)** | 61.0% | 90.5% | 40.5% | 0.57 |

### 2. Official Per-Question 10候補 Distractor プール検索

| Model | SF Recall@2 | Exact Pair@2 | SF Recall@3 (±SEM) | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K | Exact Pair@5 | Comparison EP@3 | Bridge EP@3 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 71.0% | 46.0% | 76.0% (±2.9) | 56.0% (±5.0) | — | 72.0% | 90.5% | 46.8% | 0.01 |
| Static Graph + MMR (λ=0.70) | 69.5% | 43.0% | 75.5% (±2.7) | 53.0% (±5.0) | -3.0pt (±3.6) | 76.0% | 90.5% | 43.0% | 0.07 |
| Static Graph + MMR (λ=0.55) | 67.5% | 40.0% | 74.0% (±2.7) | 50.0% (±5.0) | -6.0pt (±4.9) | 74.0% | 81.0% | 41.8% | 0.07 |
| AHS [Legacy Default: cone=Off, ρ=1.0] | 67.0% | 37.0% | 73.0% (±2.5) | 46.0% (±5.0) | -10.0pt (±5.0) | 46.0% | 81.0% | 36.7% | 0.12 |
| **AHS [Cone-Tangent GS: γ=0.35, θ=0.191]** | 69.5% | **43.0%** | 75.5% (±2.9) | **55.0%** (±5.0) | **-1.0pt (±1.7)** | 66.0% | 95.2% | 44.3% | 0.24 |
| **AHS [Cone-Tangent GS: γ=0.50, θ=0.191]** | 70.0% | **44.0%** | 75.0% (±2.9) | **54.0%** (±5.0) | **-2.0pt (±2.0)** | 65.0% | 95.2% | 43.0% | 0.24 |
| **AHS [Cone-Tangent GS: γ=0.70, θ=0.191]** | 69.0% | **42.0%** | 73.5% (±2.9) | **51.0%** (±5.0) | **-5.0pt (±3.0)** | 60.0% | 95.2% | 39.2% | 0.24 |

## Phase 2b-1: LLM事後信用割り当て・托卵フリーライダー淘汰・未見パラフレーズ一般化（`30q` + `30` 托卵スタブ）

- **プロトコル**: 質問文ベースの空疎スタブ（正解ラベル不使用）を混入し、元質問で2エポック学習後、状態を凍結して**未見の言い換え質問（Paraphrase）**で評価。

| System | Unseen SF Recall@3 | Unseen Exact Pair@3 (±SEM) | Unseen EP@2 | Cuckoo Contam@3 | Cuckoo Evicted (SPORE) | Answer Contains Gold | Active Pool | Tubes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG (Unlearned) | 75.0% | 53.3% (±9.3) | 0.0% | 33.3% | 0.0% | 50.0% | 100.0% | 0 |
| AHS Cold-Start (Before Learning, γ=0.5) | 68.3% | 43.3% (±9.2) | 0.0% | 33.3% | 0.0% | 46.7% | 100.0% | 0 |
| AHS Open-Loop (No LLM Credit Rejection) | 73.3% | 50.0% (±9.3) | 0.0% | 33.3% | 0.0% | 50.0% | 95.0% | 90 |
| **AHS Closed-Loop (LLM Credit Assignment + Sleep)** | **75.0%** | **53.3%** (±9.3) | **46.7%** | **1.1%** | **96.7%** | **46.7%** | 81.0% | 12 |

## Phase 2b-2: 睡眠圧縮リプレイ（`A → B → C` 直結バイパス `D_AC` 創発検証：`15` 実文書トリプレット）

| Phase | Cross-Query `q_AC` SF Recall@2 | Cross-Query `q_AC` Exact Pair@2 | Δ Exact Pair@2 (±SEM) | Bypasses Created | Weak Noise Pruned |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pre-Sleep (日中独立経路 `A→B`, `B→C` のみ) | 50.0% | 0.0% | — | 0 | 0 |
| **Post-Sleep (`run_sleep_replay()` 実行後)** | **90.0%** | **80.0%** | **+80.0pt (±10.7)** | **15** | **30** |
