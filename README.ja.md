# Alluvial Holobiont Swarm (AHS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/redwell/alluvial-holobiont-swarm/actions/workflows/ci.yml)
[![Formal Verification: TLA+ / TLC2](https://img.shields.io/badge/TLA%2B%20%2F%20TLC2-Verified-brightgreen.svg)](specs/README.md)

**沖積ホロビオント群知能 — 書き込み時 LLM コストゼロで自己進化するエージェント長期記憶 ＆ 動的 RAG エンジン**

[English README](README.md) · [arXiv プレプリント PDF](paper/main.pdf) · [完全再現ガイド (REPRODUCIBILITY.md)](REPRODUCIBILITY.md) · [TLA+ 形式仕様 (specs/README.md)](specs/README.md) · [ブラウザシミュレーター](demo/simulator.html)

---

## コンセプト：3 領域のクロスオーバー

従来の静的ベクトル DB（古い情報やノイズが永久に残り続ける）、書き込み時 LLM 要約型メモリ（投入ごとに大量の LLM トークンを消費）、単純時間減衰型メモリ（希少な重要知識を永久忘却する）のトレードオフを打破するため、3 つの複雑系原理を **NumPy のみ（外部 SDK ゼロ）** の局所ルールへ統合しています。

| 導入領域 | 局所メカニズム | 解決する課題 |
| :--- | :--- | :--- |
| **河川地形学 × アクティブマター** | 特徴量を固定座標ではなく推進スピンとみなし、クエリ水流のせん断応力で受容体を適応させる | 語彙・クエリドリフトへの追従と死蔵ルートの自然分離 |
| **ハイエク的市場 × 共生生態系** | 自身が満たせない**残差需要**だけを下請け発注し、類似ライバルとガウゼ反発・混雑地代で競合。採算割れは維持費ゼロの**休眠胞子**へ | 冗長な類似検索の排除、約 98% のインデックス圧縮、希少クエリでのスーパーブルーム発芽 |
| **獲得免疫 × 菌根網 × 睡眠神経** | 原文コアは不変のまま表皮受容体のみ更新。3-Strike 免疫淘汰＋**末梢性自己免疫寛容**で偽物・旧版だけを駆除しつつ正規専門家を保護。睡眠リプレイで直結バイパスを創発 | ハルシネーションなき適応、ノイズ・旧版排除（Clean Slot 87〜96%）、暗黙知ショートカット発見 |

詳細は [docs/architecture.md](docs/architecture.md) を参照してください。

---

## インストール

コアエンジン（OpenAI / Gemini REST アダプタを含む）は **`numpy>=2.0` のみ** で動作します。

```bash
# uv を推奨
uv sync

# または pip
pip install -e .

# オプション extras
pip install -e ".[dev]"      # pytest / build
pip install -e ".[rerank]"   # HuggingFace / SentenceTransformers リランカー
pip install -e ".[bench]"    # オープンウェイト GPU ベンチマーク一式 (Qwen3, ruri-v3, Gemma 4)
```

---

## 5 行クイックスタート（`LivingMemory` / `AgentMemory`）

API キー不要・ローカル完結で今すぐ試せます：

```python
from ahs import LivingMemory  # 別名: AgentMemory

mem = LivingMemory()  # OpenAI を使う場合は LivingMemory(embedder="openai")
mem.remember("API レート制限 v1: 毎分 60 リクエスト。", memory_id="rate_v1")
mem.remember("API レート制限 v2（v1 を置換）: 毎分 300 リクエスト。", memory_id="rate_v2")
hits = mem.recall("現在の API レート制限は？")
mem.feedback(hits, adopted=["rate_v2"])  # v2 を強化し、古い v1 へ免疫ストライクを付与
mem.sleep()                              # 混雑地代・胞子化・睡眠バイパス創発
```

2 層スナップショット（不変 Vault ＋ 軽量動的 State）で簡単に永続化・復元できます：

```python
mem.save("./my_agent_memory")
reloaded = LivingMemory.load("./my_agent_memory")  # OpenAI 等で保存した場合は embedder="openai" を指定
```

### 同梱デモと CLI の実行

```bash
# 1. API キー不要のフルライフサイクル・デモ
uv run python examples/quickstart_local.py

# 2. 実 OpenAI（text-embedding-3-small + gpt-4o-mini）エージェント記憶デモ
export OPENAI_API_KEY="sk-..."
uv run python examples/agent_memory_openai.py

# 3. CLI (`ahs`) で Markdown ドキュメント投入・検索・睡眠・状態確認
uv run ahs --store .ahs_store ingest docs/
uv run ahs --store .ahs_store ask "休眠胞子のスーパーブルーム発芽とは？"
uv run ahs --store .ahs_store sleep
uv run ahs --store .ahs_store status

# 4. ブラウザ単体インタラクティブ・シミュレーター
open demo/simulator.html
```

---

## 主要ベンチマーク実測サマリー

全評価で **実 LLM（`gpt-4o-mini` またはオープンウェイト `google/gemma-4-12B-it`）** を使用し、Zero-Leak = 0・`read_only` 不変性・TLA+ ランタイム不変条件（22/22）を全件検証済みです。

### 1. 動的ライフサイクル耐久テスト（`BEIR/SciFact` 5,183→5,353 文書, `N=45` 独立改訂・Issue #31 反映後）

詳細は [docs/issue31_autoimmune_fix.md](docs/issue31_autoimmune_fix.md) を参照。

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

- **3 シード再現性 (`Qwen3-Embedding-4B`, `N=15` × 3 シード)**: `AHS [Lean]` が **`84.4% ± 3.8` (`v2 R@3`) / `75.6% ± 7.7` (`v2 Acc`) / `91.1%` Clean Slot / `9.09` Ans/10k Tok**、`AHS [Lean] + Reranker` が **`91.1% ± 7.7` (`v2 R@3`) / `82.2% ± 7.7` (`v2 Acc`) / `93.3%` Clean Slot / `9.62` Ans/10k Tok** を達成。

### 2. 外部公認ベンチマーク（`LongMemEval-S` & 日本語完全オープンウェイト `JQaRA`）

詳細は [docs/pub_step2_generalization.md](docs/pub_step2_generalization.md) を参照。

- **`LongMemEval-S`（60問・単発コールドスタート）**: `AHS [Cone-Tangent GS]` は `Hybrid + Reranker` と同等の正答率（`28.3%` vs Static Top-K `21.7%`）を **1,044 倍高速（0.75 ms）** かつ **`Mem0-Style` 比 12.6 倍の低トークン（3,267 vs 41,118 tok/q、書き込み LLM 0 回）** で達成（なお書き込み時 LLM 要約コストを払う `Mem0-Style` の単発コールドスタート QA 正答率は `51.7%`）。
- **日本語 `JQaRA`（4,988文書・完全オープンウェイト `ruri-v3-310m` + `ruri-v3-reranker-310m` + `Gemma 4 12B`）**: 商用 API ゼロで `AHS [Lean]` が **`v2 R@3 = 84.0%`**, **`v2 Acc = 76.0%`**（`Hybrid + Reranker` とタイ）, **`Clean Slot = 74.7%`**（`+42.7pt`）, **希少知識回復 `93.3%`**（MemoryBank は `0.0%`）, **`Gemma 4 12B` JSON 引用遵守率 `100.0%`** を達成。

### 3. TLA+ / TLC2 形式検証

[specs/AHS_Core.tla](specs/AHS_Core.tla) にてコア状態遷移を形式仕様化し、全 4 構成（修正前反例再現＋Liveness `756,209` 状態 / Speciation `1,551,583` 状態 / Apoptosis `617,807` 状態、いずれも **0 エラー**）を GitHub Actions CI で自動検証しています。

---

## 再現手順・プレプリント・ライセンス

- arXiv プレプリント原稿（LaTeX ソース / 17 ページ PDF / 図表自動生成）: **[paper/main.pdf](paper/main.pdf)** · **[paper/main.tex](paper/main.tex)**
- 全ベンチマーク（Step 1〜4・Pub Step 1〜2・Issue #31）および TLA+/TLC2 の 1 コマンド再現手順: **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**
- TLA+ 形式仕様の詳細: **[specs/README.md](specs/README.md)**
- ライセンス: **[MIT License](LICENSE)**
