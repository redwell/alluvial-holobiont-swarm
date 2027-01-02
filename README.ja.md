# Alluvial Holobiont Swarm (AHS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml)
[![Formal Verification: TLA+ / TLC2](https://img.shields.io/badge/TLA%2B%20%2F%20TLC2-Verified-brightgreen.svg)](specs/README.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640413.svg)](https://doi.org/10.5281/zenodo.25640413)

**書き込み時 LLM コストゼロ・`NumPy` だけで動く、AI エージェント向けの「勝手に掃除される」長期記憶エンジン。**

[English README](README.md) · [運用・プロンプトガイド](docs/operations.ja.md) · [MCP サーバー連携ガイド (`ahs-mcp`)](docs/mcp.md) · [テクニカル・プレプリント PDF (GitHub 公開)](paper/main.pdf) · [完全再現ガイド (REPRODUCIBILITY.md)](REPRODUCIBILITY.md) · [TLA+ 形式仕様](specs/README.md) · [ブラウザシミュレーター](demo/simulator.html)

<p align="center">
  <img src="docs/assets/ahs_demo_ja.gif" alt="Alluvial Holobiont Swarm (AHS) — 古いルールやノイズを自動で書庫へ片付け、別テーマの重要情報は保護し、レアな質問が来たら自動で復活させる20秒デモ" width="840">
</p>

---

## 開発者向け 30 秒まとめ：何が嬉しいのか？

AI エージェントの長期記憶や、日々更新される社内 Wiki の RAG を作ると、だいたい次の 3 つの壁にぶつかります。

1. **普通のベクトル DB は「古い情報」や「ノイズ」を永遠に忘れない**
   ルールを `v1` から `v2` に書き換えても、古い `v1` や中身のないログが検索上位に居座り続け、LLM のプロンプトを汚して誤答やトークン浪費を招きます。
2. **書き込み時に LLM で要約するメモリ（Mem0 型）はコストが重い**
   会話や文書を登録するたびに LLM を呼ぶため、誰も二度と聞かない情報にも大量の API トークンを消費します。
3. **時間経過だけで忘れるキャッシュは「めったに使わない重要知識」まで消してしまう**
   「半年に 1 回しか聞かれない障害対応手順」が、必要な瞬間に消えて見つかりません。

**AHS は、書き込み時の LLM 呼び出しゼロ・依存パッケージ `numpy>=2.0` のみで、この 3 つを同時に解決します。**

| 開発者にとってのメリット | 実務でどう効くか |
| :--- | :--- |
| **書き込み時 LLM コスト 0 円** | `mem.remember(text)` はベクトル化して置くだけ。書き込み LLM 要約型と比べて総トークンを最大 **12.6 倍削減**（LongMemEval 単発評価）。 |
| **古い仕様やゴミが自動で消える（清浄度 87〜96%）** | 検索に出ても LLM に引用されなかった古い情報やスパムは、3 回で自動的に一軍から外れます。手動の再インデックスや削除バッチは不要です。 |
| **検索対象を約 98% 圧縮（CPU で 1〜3 ms）** | 使われない記憶は維持費ゼロの書庫へ眠るため、日常の検索は全体の 1〜2% を引くだけ。GPU なしで全件 Hybrid+Reranker より **226 倍高速** です。 |
| **めったに聞かれない記憶も完全に忘れない** | 一軍に答えがないレアな質問が来ると、眠っていた記憶が自動で目を覚まして回答に出てきます。 |
| **ユーザーの言い回し変化に自動で慣れる** | 実際に聞かれる言葉遣いへ検索ベクトルが少しずつ適応します（原文への復元バネ付きなのでハルシネーションしません）。 |

---

## 5 行クイックスタート（`LivingMemory` / `AgentMemory`）

API キー不要・ローカル完結で今すぐ試せます：

```python
from ahs import LivingMemory  # 別名: AgentMemory

mem = LivingMemory()  # 用途モード・CPUモデル対応: LivingMemory(mode="wiki" | "news", embedder="fastembed" | "ollama" | "hf" | "openai")
mem.remember("API レート制限 v1: 毎分 60 リクエスト。", memory_id="rate_v1")
mem.remember("API レート制限 v2（v1 を置換）: 毎分 300 リクエスト。", memory_id="rate_v2")
hits = mem.recall("現在の API レート制限は？")
mem.feedback(hits, adopted=["rate_v2"])  # v2 を強化し、古い v1 を自動淘汰へ
mem.sleep()                              # 棚卸し＆よく一緒に使う記憶のショートカット作成
```

保存と復元も 1 行です（不変の原文 Vault と、軽量な動的 State の 2 層で保存されます）：

```python
mem.save("./my_agent_memory")
reloaded = LivingMemory.load("./my_agent_memory")  # OpenAI 等で保存した場合は embedder="openai" を指定
```

### インストール ＆ 10 秒デモ

```bash
# インストール（コア依存は numpy>=2.0 のみ。OpenAI / Gemini も標準ライブラリで動作）
uv sync                    # または: pip install -e .

# API キー不要のフルデモ（4 ターンでスパムと古い v1 が消え、最新版 v2 だけが残る様子を確認）
uv run python examples/quickstart_local.py

# 実 OpenAI（text-embedding-3-small + gpt-4o-mini）連携デモ
export OPENAI_API_KEY="sk-..."
uv run python examples/agent_memory_openai.py
```

オプション extras: `pip install -e ".[local-embed]"`（PyTorch 不要の CPU ONNX 推論 `fastembed` — **日本語・固有名詞・実運用におすすめ**）、`".[hf]"`（日本語 `cl-nagoya/ruri-v3-70m`/`310m` 等の `sentence-transformers`）、`".[dev]"`（テスト・ビルド）、`".[rerank]"`（Cross-Encoder リランカー）、`".[bench]"`（オープンウェイト GPU ベンチマーク）。`ollama`・`openai-compat`（LM Studio / llama.cpp / vLLM）・`openai`・`gemini` は **追加依存ゼロ（標準ライブラリのみ）** で動作します。既定の `local` ハッシュ埋め込みはゼロ依存テスト・CI・オフライン試作用です。

### CLI（`ahs`）＆ AI コーディングツール向けゼロ依存 MCP サーバー（`ahs-mcp`）

```bash
uv run ahs --store .ahs_store ingest docs/
uv run ahs --store .ahs_store ask "古い文書はどうやって自動で掃除される？"
uv run ahs --store .ahs_store sleep
uv run ahs --store .ahs_store status
```

**Claude Code / Cursor / Codex / VS Code / Antigravity から MCP 経由でそのまま接続**できます（追加依存ゼロ・Python 標準ライブラリのみで動作）：

```bash
# Claude Code 登録例（API キー不要のローカル構成・20 フィードバック毎に自動 sleep）
claude mcp add-json ahs '{"type":"stdio","command":"ahs-mcp","env":{"AHS_STORE":"/path/to/.ahs_store","AHS_MODE":"wiki","AHS_AUTO_SLEEP_EVERY":"20"}}' -s user
```

Cursor / Codex / Antigravity 向けの `mcpServers` JSON や設定リファレンスは **[docs/mcp.md](docs/mcp.md)** を参照してください。**AI コーディングツール／自律エージェント・cron／人間別の運用ルール＆コピペ用プロンプト例**は **[docs/operations.ja.md](docs/operations.ja.md)**（[English](docs/operations.md)）にまとめています。

### ワンショット CLI として使う（`v0.13.0`: プロセス跨ぎ `recall_id`・`news` モード・タグ・系譜・誤精算ガード）

常駐 MCP サーバーだけでなく、自作エージェントやシェルスクリプト・cron からも 1 コマンドずつ使えます。未精算の `recall_id` はストア内（`state/pending_traces.npz`）にアトミック永続化されるため、**別プロセスからの `feedback` 精算や MCP サーバー再起動跨ぎ**にも対応します：

```bash
export AHS_STORE=./my_mem AHS_PROVIDER=fastembed AHS_TZ=Asia/Tokyo

ahs warmup                                                         # ストアに触れずモデルを事前ダウンロード
ahs remember "API v2 のレート制限は 300 req/min。" --id rate_v2 \
  --tag api --dedupe-exact --warn-similar --warn-similar-same-tags
ahs supersede rate_v2 "API v3 のレート制限は 600 req/min。" --created-at 2027-01-02
ahs retire rate_v1 --superseded-by mem_0002                        # 高速（~50 ms・モデル読込なし）で系譜リンク
ahs recall "APIのレート制限は？" --tag api --since 2027-01-01 --json
ahs feedback rc_a1b2c3d4e5f6 --adopted mem_0002                    # 高速精算（モデル再ロード不要）
ahs feedback rc_test123456 --dismiss                               # 無信号でトレース破棄（ペナルティなし）
ahs ask "現在のAPIレート制限は？" --min-confidence 0.45            # 確信度ガード付き精算（または --no-settle）
ahs list --state quarantined && ahs revive mem_0001
ahs sleep && ahs status                                            # 未精算トレース 20 件超で警告を表示
```

---

## ざっくりどういう仕組み？（専門用語なしで 4 ステップ）

AHS は **「よく使う本だけ並んだ手元の本棚（一軍）」と「奥の書庫（休眠アーカイブ）」** のように動きます。

1. **一軍（1〜2%）だけを超高速検索（`recall`）**
   普段の質問は手元の小さな本棚だけを見るので、**検索エンジン本体は 0.1〜1.5 ms**（2 万件でも ~1.5 ms）で終わります（※クエリの埋め込み時間は別途：`embeddinggemma-300m` CPU で約 9〜15 ms）。しかも似た文書を 3 件並べるのではなく、「1 件目で足りなかった情報」を補うように 2 件目・3 件目を選びます。
2. **LLM が実際に引用したかどうかで学習（`feedback`）**
   回答生成に使われた記憶の ID を `mem.feedback(hits, adopted=[...])` で渡すだけ。
   - **役に立った記憶**：エネルギーが増えて一軍に残り、ユーザーの言い回しへ少しずつ近づきます（原文から離れすぎないよう復元バネで固定）。
   - **古い情報やノイズ**：何度も候補に出たのに引用されなかった記憶は、**3 ストライク** で一軍から奥の書庫へ片付けられます。
   - **巻き添え防止**：別分野で実績がある優秀な記憶がたまたま 2〜3 番手に紛れ込んだ場合は、ペナルティなしでそっと持ち場へ帰します（末梢性自己免疫寛容）。
3. **レアな質問が来たら書庫から自動復活**
   一軍にぴったりの答えがない質問が来たときだけ奥の書庫を覗き、眠っていた重要記憶を即座に起こします。
4. **定期的なお掃除とショートカット作成（`sleep`）**
   アイドル時に `mem.sleep()` を呼ぶと、使われなくなった記憶を書庫へ移しつつ、よく一緒に使われる記憶どうしをショートカットで直結します。

```mermaid
flowchart LR
    Q["ユーザーの質問"] --> R["1. recall()<br/>一軍 1〜2% を高速検索<br/>（答えが無ければ書庫から復活）"]
    R --> LLM["あなたの LLM / Agent<br/>回答生成 ＋ 引用 ID を取得"]
    LLM --> F["2. feedback()<br/>書き込み時 LLM コストゼロ"]
    F -->|引用された| UP["強化 ＆ 言い回し適応<br/>（原文への復元バネ付き）"]
    F -->|別分野の実績あり| SAFE["無傷で退避<br/>（巻き添えクビ防止）"]
    F -->|古い v1 / スパム| CULL["3 ストライクで自動隔離<br/>（維持費ゼロの書庫へ）"]
    UP --> SL["3. sleep()<br/>棚卸し ＆ ショートカット創発"]
    SAFE --> SL
    CULL --> SL
    SL -.-> DISK["2 層スナップショット<br/>不変の原文 Vault ＋ 動的 State"]
```

動きを視覚的に触ってみたい場合は、[demo/simulator.html](demo/simulator.html) をそのままブラウザで開いてみてください。

---

## いつ AHS を使うべき？（正直な使い分けガイド）

### 1. アーキテクチャ・コスト別の使い分け

| ユースケース | おすすめ構成 |
| :--- | :--- |
| **AI エージェント長期記憶・更新の多い社内 Wiki / 運用手順書**（改訂やノイズが多く、低遅延・低コスト重視） | **AHS [Lean] 単体**（98% 圧縮・CPU 1〜3 ms・清浄度 87〜96%・書き込み LLM ゼロ） |
| **大規模で精度も清浄度も両方ほしい企業検索** | **AHS [Lean] ＋ 選択的 Cross-Encoder リランク**（一軍で解決できない少数候補だけ GPU リランクするため GPU コストを約 1/8 に圧縮） |
| **まったく更新されない静的アーカイブの単発検索** | **BM25+Dense ハイブリッド検索 ＋ リランカー**（オンライン学習ループが不要） |
| **書き込み時 LLM 予算に余裕がある単発コールドスタート長文会話 QA** | **書き込み LLM 要約型メモリ（Mem0 等）**（事前要約コストと引き換えに単発精度が高い） |

### 2. 用途別モードと規模・クエリ傾向別の適正範囲

内部パラメータを手動調整せず、1 引数で用途別の最適設定に切り替えられます（`LivingMemory(mode="agent" | "wiki" | "strict" | "news")` / CLI `ahs --mode ...`）：

| モード | 想定ユースケース | 主な挙動 |
| :--- | :--- | :--- |
| **`agent`** *(デフォルト)* | AI エージェント長期記憶・タスク支援 | 積極的なノイズ自動掃除・語彙ドリフト適応・早期打ち切り（`AHS [Lean]`）・時間中立（`recency_weight=0.0`） |
| **`wiki`** | 長期運用の社内 Wiki・FAQ・運用手順書 | 原文忠実度アップ（`honesty_spring=0.16`）・穏やかな代謝・**時間減衰による不採用恩赦**（10 sleep 後に仮免 `1` へ緩和し、未採用レア文書の永久隔離を防止しつつスパムは遮断）・時間中立 |
| **`news`** | 毎朝のニュース・リリース情報・時系列メモ | `wiki` 相当の忠実度＆10 sleep 恩赦 ＋ **意味ゲート付き新着ブースト**（`recency_weight=0.20`, `recency_half_life_days=21.0`。クエリ毎に `--recency-weight` で上書き可：「最新」系は `0.5〜1.0`、時間中立なら `0.0`。`score`・`feedback`・`min_confidence` は純粋な幾何スコアを維持） |
| **`strict`** | 監査・法務・障害対応（取りこぼし厳禁） | 早期打ち切りオフ（フル多段探索）・書庫突き抜けマージン 0・高原文忠実（`0.22`）・高速恩赦（5 sleep） |

AHS は内部状態がすべて有界であり、さらに **O(1) 差分 SoA バッファ**（5,000 文書ロングテール発芽で v0.4 比 **41.6 倍高速**、CPU 上での **5 万クエリ連続耐久テストで 4,057 E2E QPS・検索 p99 `0.19 ms`・追加キャッシュ再構築 0 回** を実測 — [bench_50k_queries.py](scripts/bench_50k_queries.py)）により、数万クエリ回しても肥大・暴走しません。

| 判断軸 | 今の AHS がど真ん中で効く領域 | 単体だと工夫が要る／不向きな領域 |
| :--- | :--- | :--- |
| **文書規模（1 インスタンス）** | **数百〜数万チャンク**（ユーザー単位・チーム単位・プロジェクト単位） | 10 万〜数百万文書を 1 インスタンスに全部入れる構成（`LivingMemory(spore_index=...)` で FAISS/HNSW/Qdrant 等の ANN 書庫を差し替え可能） |
| **クエリの傾向** | **偏り・反復あり（Zipf 分布）**（定番 8 割＋たまにレア質問。5 万クエリ超でもサブミリ秒） | 毎回バラバラな未知質問が 10 万文書超に一様飛来する構成（外部 ANN `SporeIndex` 推奨） |
| **更新・ノイズ** | 仕様改定（`supersede` / `retire --superseded-by`）・ログ蓄積・言い回し変化・軽量 `tags`・`--tz` 時間フィルタ・`--dedupe-exact` ＋ `--warn-similar` | 一度入れたら二度と変わらない静的アーカイブ |
| **フィードバック** | LLM の引用 ID やユーザー反応（採用/不採用）を返せるループ＋定期 `sleep()` がある | 完全に投げっぱなしの単発検索（フィードバックなし） |
| **並列度** | ユーザー／エージェント単位の分離、または低〜中並列 | 1 インスタンスに高 QPS で同時書き込みが集中する構成 |

### 3. 今後の残ロードマップ

- **外部 ANN アダプタ＆高並列・WAL 永続化（[#39](https://github.com/redwell/alluvial-holobiont-swarm/issues/39), [#6](https://github.com/redwell/alluvial-holobiont-swarm/issues/6)）**: `v0.5.0` で導入した `SporeIndex` プロトコル向けの FAISS / HNSW 公式アダプタ、マルチワーカー並列制御、追記型 WAL 永続化。

---

## 技術詳細：ベンチマーク実測 ＆ 形式検証サマリー

全評価で **実 LLM（`gpt-4o-mini` またはオープンウェイト `google/gemma-4-12B-it`）** を使用し、Zero-Leak = 0・`read_only` 不変性・TLA+ ランタイム不変条件を全件検証しています。詳細な数式・統計検定・生 JSON は [paper/main.pdf](paper/main.pdf)・[docs/issue31_autoimmune_fix.md](docs/issue31_autoimmune_fix.md)・[docs/pub_step2_generalization.md](docs/pub_step2_generalization.md) を参照してください。

### 1. 動的ライフサイクル耐久テスト（`BEIR/SciFact` 5,183→5,353 文書, `N=45` 独立改訂 / **回答生成 LLM: `gpt-4o-mini`**）

*同一の回答生成 LLM（`gpt-4o-mini`）のもと、商用 Embedding（OpenAI `text-embedding-3-small`）とオープンウェイト Embedding（`Qwen/Qwen3-Embedding-4B`）の 2 系統を比較した結果です。*

| Embedding | システム | 最新版発見 (`v2 R@3`) | 最新版正答 (`v2 Acc`) | 旧版混入 (`v1`) | ノイズ (`Noise`) | 清浄度 (`Clean Slot`) | インデックス圧縮 | 実効遅延 | 効率 (`Ans/10k Tok`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenAI `3-small`** | Static Top-K Vector RAG | 64.4% | 60.0% | 31.1% | 97.8% | 25.9% | 0.0% | 1.06 ms | 8.38 |
| **OpenAI `3-small`** | Hybrid + Reranker (`bge-v2-m3`) | 88.9% | 84.4% | 33.3% | 66.7% | 50.4% | 0.0% | 293.96 ms | 9.06 |
| **OpenAI `3-small`** | MemoryBank (Ebbinghaus) | 26.7% | 22.2% | 2.2% | 100.0% | 10.4% | 0.0% | 1.04 ms | 5.14 |
| **OpenAI `3-small`** | **AHS [Lean]** | **80.0%** | **75.6%** | **13.3%** | **4.4%** | **94.1%** | **98.3%** | **1.30 ms** | **9.15** |
| **OpenAI `3-small`** | **AHS [Lean] + Reranker** | **82.2%** | **77.8%** | **13.3%** | **0.0%** | **95.6%** | **98.3%** | **41.44 ms** | **9.48** |
| **`Qwen3-Emb-4B`** | Static Top-K Vector RAG | 73.3% | 68.9% | 33.3% | 93.3% | 31.1% | 0.0% | 1.57 ms | 9.44 |
| **`Qwen3-Emb-4B`** | Hybrid + Reranker (`bge-v2-m3`) | 91.1% | 86.7% | 35.6% | 73.3% | 49.6% | 0.0% | 294.22 ms | 9.53 |
| **`Qwen3-Emb-4B`** | **AHS [Lean]** | **80.0%** | **73.3%** | **26.7%** | **13.3%** | **86.7%** | **97.9%** | **2.49 ms** | **7.70** |
| **`Qwen3-Emb-4B`** | **AHS [Full]** | **82.2%** | **75.6%** | **24.4%** | **28.9%** | **82.2%** | **97.9%** | **2.78 ms** | **8.16** |

- **小型オープンウェイト LLM（`google/gemma-4-12B-it` nf4, 英語 `N=15`）**: [Pub Step 1](docs/pub_step1_sota_baselines.md) にて `Gemma 4 12B` 単体で **JSON 引用遵守率 `99.0%`**（`300/303`）を記録し、`AHS [Lean]` が **`v2 Acc = 80.0%`**（Static Top-K `66.7%` / MemoryBank `40.0%`）、**ノイズ `0.0%`**、**清浄度 `93.3%`** を達成（全件 `Hybrid + Reranker` は清浄度 `55.6%` の一方 `v2 Acc = 86.7%` で `+1` 問上回る）。
- **3 シード再現性（Embedding `Qwen3-Embedding-4B` ＋ LLM `gpt-4o-mini`, `N=15` × 3 シード）**: `AHS [Lean]` が **`84.4% ± 3.8` (`v2 R@3`) / `75.6% ± 7.7` (`v2 Acc`) / `91.1%` Clean Slot / `9.09` Ans/10k Tok**、`AHS [Lean] + Reranker` が **`91.1% ± 7.7` (`v2 R@3`) / `9.62` Ans/10k Tok** を達成。
- **重度語彙ドリフト（Step 3a, LLM `gpt-4o-mini`）**: 言い回しが大きく変わる環境で `AHS Closed-Loop` が **`66.9%` Recall@5** を記録し、`Hybrid + Reranker`（`47.5%`）を **`+19.4pt`**、`BM25 + Dense`（`19.4%`）を大幅に上回りました。

### 2. 外部公認ベンチマーク（`LongMemEval-S` & 日本語完全オープンウェイト `JQaRA`）

- **`LongMemEval-S`（60問・単発コールドスタート / Embedding `text-embedding-3-small` ＋ LLM `gpt-4o-mini`）**: `AHS [Cone-Tangent GS]` は `Hybrid + Reranker` と同等の正答率（`28.3%` vs Static Top-K `21.7%`）を **1,044 倍高速（0.75 ms）** かつ **`Mem0-Style` 比 12.6 倍の低トークン（3,267 vs 41,118 tok/q、書き込み LLM 0 回）** で達成（なお書き込み時 LLM 要約コストを払う `Mem0-Style` の単発コールドスタート QA 正答率は `51.7%`）。
- **日本語 `JQaRA`（4,988文書・完全オープンウェイト：Embedding `ruri-v3-310m` ＋ Reranker `ruri-v3-reranker-310m` ＋ LLM `Gemma 4 12B`）**: 商用 API ゼロで `AHS [Lean]` が **`v2 Acc = 76.0%`**（`Hybrid + Reranker` とタイ）, **`Clean Slot = 74.7%`**（`+42.7pt`）, **希少知識回復 `93.3%`**（MemoryBank は `0.0%`）, **`Gemma 4 12B` JSON 引用遵守率 `100.0%`** を達成。

### 3. TLA+ / TLC2 形式検証

[specs/AHS_Core.tla](specs/AHS_Core.tla) にてコア状態遷移を形式仕様化し、全 5 構成（修正前反例再現＋Liveness `756,209` 状態 / Speciation `1,551,583` 状態 / Apoptosis `617,807` 状態 / Amnesty `249,421` 状態、合計 **`3,175,020` 状態・0 エラー**）を GitHub Actions CI で自動検証しています。

---

## AI 共同研究の明記（Research Collaboration）

本プロジェクトおよび GitHub 上で公開しているテクニカル・プレプリント（[paper/main.pdf](paper/main.pdf)）は、個人による独立研究として制作されたものです。

- **発案・方針決定（人間: `redwell`）**：異分野のアイデア統合・仮説設定・検証方針・プロダクト方向性の立案。
- **研究・実装・執筆の共同遂行（AI: `Gemini Neon` & `Gemini Carbon`）**：数理定式化、コア実装、TLA+/TLC2 形式検証、ベンチマーク設計・評価、独立模擬査読、プレプリント執筆を Google Gemini モデル（**Gemini Neon** および **Gemini Carbon**）との協働によって進めました。

すべてのコード・TLA+ 仕様・実測 JSON・図表生成スクリプトを公開しており、誰でも独立に再検証できます。

---

## プレプリント・再現手順・ライセンス

- Zenodo 永続アーカイブ DOI: **[10.5281/zenodo.25640413](https://doi.org/10.5281/zenodo.25640413)**
- テクニカル・プレプリント（GitHub 公開 LaTeX / PDF / 図表自動生成）: **[paper/main.pdf](paper/main.pdf)** · **[paper/main.tex](paper/main.tex)**
- 全ベンチマークおよび TLA+/TLC2 の 1 コマンド再現手順: **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**
- TLA+ 形式仕様の詳細: **[specs/README.md](specs/README.md)**
- ライセンス: **[MIT License](LICENSE)**
