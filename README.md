# Alluvial Holobiont Swarm (AHS)
**沖積ホロビオント群知能 — 動的に増えるドキュメントとドリフトするクエリに適応する群知能ナレッジマネジメント**

従来のベクトルDBやGraphRAGが抱える**「死んだ固定座標へのピン留め」**と**「中央集権的な再インデックスの限界」**を打破するため、3つの異分野の複雑系原理を交差・統合した実験的ナレッジマネジメント・アーキテクチャです。

## コンセプト：3領域のクロスオーバー

| 導入領域 | 抽出した局所メカニズム | 解決する課題 |
| :--- | :--- | :--- |
| **河川地形学 × アクティブマター** | 特徴量を固定座標ではなく推進スピンとみなし、クエリ水流の**せん断応力**で岸を削り再堆積させる（河川の蛇行・三日月湖化） | クエリ・ドリフトへの空間的追従と死蔵ルートの自然分離 |
| **ハイエク的市場 × 共生生態系** | 自身が満たせなかった**残差需要（食べ残し）**だけを下請け発注し、類似ライバルと**ガウゼ反発・混雑地代**で競合。採算割れは**休眠胞子**へ | 冗長な類似検索の排除、異種補完チームの自生、無索引での新着代謝とスーパーブルーム |
| **獲得免疫 × 菌根網 × 睡眠神経** | 原文（核）は不変のまま**表皮レセプターのみ脱皮**。**菌根（Wood Wide Web）**で基礎知識へ栄養を逆流分配し、**睡眠リプレイ**で直結バイパスを創発 | ハルシネーションなき語彙適応、公共財（基礎知識）の保護、暗黙知ショートカットの発見 |

## 単体が持つ「4つの局所ルール」

中央インデックスは存在せず、各知識セル $i$ は不変の原文コア $\mathbf{k}_i$、可変の表皮レセプター $\mathbf{r}_i$、活力エネルギー $E_i$、局所菌糸チューブ $\{D_{ij}\}$ のみを持ちます。

1. **残差屈折と下請け連鎖**：クエリ水流 $(\mathbf{q}, B)$ から自身の核 $\mathbf{k}_i$ で満たせる成分を吸収し、未解決の残差水流 $\mathbf{q}_{\text{res}}$ へ屈折させて近傍へ下請けパスする。
2. **せん断侵食と表皮の3力脱皮**：水流との角度ズレ（せん断応力）で再流動化し、表皮 $\mathbf{r}_i$ を「①クエリ引力 − ②類似ライバルとのガウゼ斥力 − ③原文コアへの誠実性バネ」で更新する。
3. **粘菌チューブ還流と混雑地代・ギャップ発芽**：連続発火チューブを太くして上流の基礎セルへ栄養を還流。混雑地代で $E_i \le 0$ となったセルは維持費ゼロの**休眠胞子（Spore）**へ沈降し、表層を貫通した未充足クエリでのみ一斉発芽（スーパーブルーム）する。
4. **睡眠圧縮リプレイ**：アイドル時に高変動セルが高速スパイクを発火し、多段経路 $A \to B \to C$ に直結バイパス $D_{AC}$ を創発しつつ微弱ノイズ管を剪定する。

詳細は [docs/architecture.md](docs/architecture.md) を参照してください。

## ディレクトリ構成

```text
.
├── README.md
├── pyproject.toml
├── docs/
│   ├── architecture.md            # 数理モデル・創発現象・3領域統合の詳細設計書
│   ├── benchmark_report.md        # 合成クエリ・ドリフト＆動的文書流入ベンチマーク結果
│   ├── real_data_benchmark_plan.md # 実データ検証（Step 1〜4）ロードマップ計画書
│   ├── bench_step1_report.md      # Step 1/4: JQaRA & BEIR/SciFact 実測レポート (OpenAI Embedding)
│   ├── bench_step2_report.md      # Step 2/4: HotpotQA マルチホップ・LLM信用割り当て・睡眠バイパス実測レポート
│   ├── bench_step3_report.md      # Step 3/4: BEIR/SciFact 語彙ドリフト・多義クローン種分化・誠実性バネ検証レポート
│   ├── bench_step4_report.md      # Step 4/4: BEIR/SciFact 動的ライフサイクル総合耐久テストレポート
│   └── real_data_benchmark_results.md # Step 1〜4 実データベンチマーク総合結果 ＆ プロダクト Go/No-Go レポート
├── demo/
│   └── simulator.html       # ブラウザ単体で動作するインタラクティブ群知能シミュレーター
├── src/
│   └── ahs/                 # NumPyベクトル演算コアエンジン & RAGパイプライン
│       ├── __init__.py
│       ├── models.py        # KnowledgeCell / QueryPulse / QueryTrace (2フェーズ決済)
│       ├── swarm.py         # 4つの局所ルール・事後信用割り当て・クローン種分化エンジン
│       ├── chunker.py       # 見出し階層パンくず付き Markdown チャンカー
│       ├── embeddings.py    # Embeddingアダプタ (Local N-gram Hashing / OpenAI / Gemini)
│       ├── llm.py           # 根拠引用・フリーライダー棄却評価アダプタ (Local / OpenAI / Gemini)
│       ├── storage.py       # 不変原典 Vault と軽量セル状態層の2層分離スナップショット永続化
│       ├── pipeline.py      # AHSRAGPipeline エンドツーエンド統合クラス
│       ├── cli.py           # `ahs` コマンドラインインターフェース
│       └── benchmarks/      # Static Top-K / Recency / Graph+MMR との比較評価スイート
└── tests/
    ├── test_swarm_smoke.py          # 基本創発挙動のスモークテスト
    ├── test_issue1_core_engine.py   # クローン種分化・パラメータ感度・大規模バッチ検証
    ├── test_issue2_benchmarks.py    # 4大指標ベンチマーク再現性・優位性テスト
    └── test_issue3_rag_pipeline.py  # 信用割り当て・フリーライダー排除・2層永続化・CLIテスト
```

## クイックスタート

### 1. インタラクティブ・シミュレーターを開く
`demo/simulator.html` をそのままブラウザで開くと、クエリ水流のドラッグ移動（ドリフト）、新着文書の無索引放流、休眠胞子のスーパーブルーム発芽、睡眠リプレイによるバイパス創発を体験できます。

```bash
open demo/simulator.html
```

### 2. セットアップとテストの実行

```bash
uv sync --python 3.13.5
uv run pytest -v
```

### 3. CLIで実ドキュメントを投入・検索・睡眠リプレイする
APIキー不要のローカル決定論モード（`--provider local`）のほか、`OPENAI_API_KEY` / `GEMINI_API_KEY` 環境変数を設定して `--provider openai` / `--provider gemini` も利用できます。

```bash
# Markdownディレクトリやファイルを無索引放流（不変Vault + 軽量状態層へ保存）
uv run ahs --store .ahs_store ingest docs/

# 質問を投げてホロビオント検索＆事後信用割り当てフィードバックを実行
uv run ahs --store .ahs_store ask "クエリ・ドリフトと休眠胞子の発芽はどう動く？"

# 代謝（混雑地代・胞子化）と睡眠圧縮リプレイ（直結バイパス創発）を実行
uv run ahs --store .ahs_store sleep

# 群れの健康状態（原典数・現役セル・休眠胞子・クローン株・菌糸数）を確認
uv run ahs --store .ahs_store status
```

### 4. クエリ・ドリフト＆動的流入ベンチマークの実行

```bash
uv run python -m ahs.benchmarks --markdown-out docs/benchmark_report.md
```
最新の実測比較結果は [docs/benchmark_report.md](docs/benchmark_report.md) を参照してください。
