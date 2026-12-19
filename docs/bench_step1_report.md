# Bench Step 1/4: 実データ コールドスタート基礎精度 & 閾値キャリブレーションレポート

- **Embedding Model**: OpenAI `text-embedding-3-small` (`1536`-dim, ローカル `.npz` ディスクキャッシュ共通化)
- **Cache Telemetry**: hits=`2311`, misses=`0`, api_batches=`0`

## Dataset: `JQaRA-test (12q/1199d)` (`lang=ja`, `docs=1199`, `queries=12`)

### コサイン類似度分布プロファイル & 推奨閾値
- 正解パッセージ類似度: **p10 = `0.4127`**, **median = `0.4978`**, **p90 = `0.5717`**
- 負例類似度: Hard-Neg p90 = `0.6106`, Background p95 = `0.4160`
- 推奨キャリブレーション閾値: `canopy_absorption_threshold = 0.297`, `germination_threshold = 0.351`

### Cold-Start 検索精度・レイテンシ比較

| Model | Recall@5 | nDCG@5 | MRR@5 | Recall@10 | nDCG@10 | Avg Ret@10 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 23.0% | 40.2% | 61.4% | 29.4% | 36.4% | 10.0 | 0.16 |
| Static Graph + MMR RAG | 14.2% | 33.2% | 61.1% | 35.6% | 35.3% | 10.0 | 2.32 |
| AHS Cold-Start (Default: full orthogonal, decay=0.65) | 6.7% | 19.8% | 54.2% | 6.7% | 14.5% | 4.4 | 1.70 |
| **AHS Cold-Start (Calibrated Balanced: θ=0.297, ρ=0.35, decay=0.90)** | **14.7%** | **30.1%** | **60.4%** | **23.9%** | **30.5%** | 10.0 | 2.62 |
| **AHS Cold-Start (Calibrated Parity: θ=0.297, ρ=0.15, decay=0.92)** | **16.1%** | **33.0%** | **62.5%** | **29.8%** | **35.0%** | 10.0 | 2.62 |

## Dataset: `BEIR/SciFact (100q/1000d)` (`lang=en`, `docs=1000`, `queries=100`)

### コサイン類似度分布プロファイル & 推奨閾値
- 正解パッセージ類似度: **p10 = `0.4177`**, **median = `0.5691`**, **p90 = `0.7346`**
- 負例類似度: Hard-Neg p90 = `0.5214`, Background p95 = `0.3745`
- 推奨キャリブレーション閾値: `canopy_absorption_threshold = 0.301`, `germination_threshold = 0.355`

### Cold-Start 検索精度・レイテンシ比較

| Model | Recall@5 | nDCG@5 | MRR@5 | Recall@10 | nDCG@10 | Avg Ret@10 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Top-K Vector RAG | 89.5% | 80.0% | 77.0% | 93.5% | 81.4% | 10.0 | 0.08 |
| Static Graph + MMR RAG | 84.5% | 77.7% | 75.7% | 86.5% | 78.3% | 10.0 | 1.51 |
| AHS Cold-Start (Default: full orthogonal, decay=0.65) | 74.3% | 71.5% | 72.2% | 74.3% | 71.5% | 2.5 | 0.51 |
| **AHS Cold-Start (Calibrated Balanced: θ=0.301, ρ=0.35, decay=0.90)** | **85.0%** | **77.7%** | **75.9%** | **91.5%** | **79.9%** | 7.2 | 1.17 |
| **AHS Cold-Start (Calibrated Parity: θ=0.301, ρ=0.15, decay=0.92)** | **88.5%** | **79.7%** | **77.0%** | **92.5%** | **81.0%** | 9.5 | 1.52 |
