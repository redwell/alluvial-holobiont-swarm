# AHS 運用＆エージェント指示（プロンプト）ガイド

Alluvial Holobiont Swarm（AHS）は **誰が使うか** によって最適な運用方法が異なります：
1. **AI コーディングツール**（Claude Code / Cursor / Codex / Antigravity — MCP 常駐）
2. **自律 AI エージェント・cron ボット**（ワンショット CLI — MUSE / OpenClaw / 自作スクリプト）
3. **人間による直接運用・メンテナンス**（状態確認・重複整理・誤隔離からの復旧）

このガイドでは、それぞれの推奨設定と **そのままコピペして使えるエージェント向け指示文** をまとめています。

---

## 0. Embedding とモードの選び方

### Embedding プロバイダの選び方
| 用途 | おすすめプロバイダ | 速度の目安 |
| :--- | :--- | :--- |
| **日本語・固有名詞・実運用（推奨）** | `fastembed`（`google/embeddinggemma-300m`、CPU ONNX）または `hf`（`cl-nagoya/ruri-v3-70m`）または `ollama`（`bge-m3`）または `openai` | AHS 検索エンジン本体は **`~0.1〜1.5 ms`**（2万件でも ~1.5 ms）。`recall` 全体時間は **クエリ埋め込み時間**（`embeddinggemma-300m` CPU で約 `9〜15 ms`）＋ エンジン時間です。**Linux での注意：** `v0.10.2` 以降、`fastembed` / `hf` 併用時は AHS 側で自動的に `SGEMV` を行分割して OpenBLAS ↔ ONNX Runtime のスレッド競合（1,000 件超での ~10 倍遅延）を回避し、`fastembed` では `AHS_EMBED_THREADS` でのスレッド上限指定にも対応しています。`export OPENBLAS_NUM_THREADS=1` は 1 万件超のバッチ登録時など特別な場合のみ使い、大規模 `local`（2 万件など）には付けないでください（OpenBLAS 並列が効かなくなり `1.6 ms` → `7.7 ms` と遅くなります）。 |
| **ゼロ依存 CI・テスト・オフライン試作** | `local`（`LocalHashingEmbedder`） | 全体 `~0.3 ms`・追加依存ゼロ。ただし日本語カタカナ固有名詞やバージョン番号差（`v3.1` vs `v3.2`）の識別には不向きです。 |

### プリセットモード（`--mode` / `AHS_MODE`）の選び方
- **`agent`** *(デフォルト)*：ノイズを積極的に自動隔離（恩赦なし：`amnesty_sleep_cycles=0`）。毎ターン正確な `feedback` が返るエージェント向け。
- **`wiki`** *(保有株ノート・朝刊まとめ・社内ルールに推奨)*：原文忠実度が高く、**時間減衰の恩赦**（10 sleep ごとにストライク減刑）があるため、重要記憶の永久隔離を防ぎやすい。
- **`strict`**：監査・法務・障害手順書向けの取りこぼし厳禁モード（早期打ち切りオフ・5 sleep で高速恩赦）。

---

## 1. パターン A：AI コーディングツール（MCP サーバー `ahs-mcp`）

**Claude Code / Cursor / Codex / VS Code / Antigravity** 向け。

### 推奨設定
- プロジェクト規約・設計判断には `AHS_MODE=wiki` を推奨。
- `AHS_AUTO_SLEEP_EVERY=20` を設定しておくと、手動 `sleep` なしで定期整理が回ります。
- 日本語を扱う場合は `AHS_PROVIDER=fastembed`（または `ollama` / `openai`）を指定。

### `CLAUDE.md` / `.cursorrules` / `AGENTS.md` 用コピペ指示文

```markdown
## 長期記憶の運用ルール（AHS MCP）

1. **回答前に必ず検索する**：設計方針・規約・過去の決定・ユーザー設定を答える前に `recall(query=...)` を呼ぶこと（直近の期間に絞りたい場合は ISO-8601 の `since` / `until` を併用可）。
   - 動作確認やテスト目的の検索では、必ず `read_only: true` を付けること。
2. **フィードバックの使い分けを厳守する**：
   - 回答後、実際に根拠として使った `memory_id` だけを `feedback(recall_id=..., adopted_ids=[...])` で報告すること。
   - `adopted_ids: []` は **返ってきた候補が本当に間違い・古い情報だった時だけ** 使うこと（ペナルティが入り、3回で隔離される）。
   - テストや中断でトレースを片付けたい時は、必ず `feedback(recall_id=..., dismiss=true)` を使うこと（無信号・ペナルティなし）。
3. **記憶の追加・更新・整理**：
   - 1 回の `remember()` には 1 つの独立した事実・ルールを入れること（日付やバージョンを明記し、必要なら `created_at` を渡す）。
   - 重複登録を防ぐため、定常的な記録には `dedupe_threshold: 0.95` を付けること。
   - 既存の記憶（`<old_id>`）の内容が改訂された場合は、`remember(content=..., supersede_id="<old_id>")`（重複が複数ある場合は `supersede_ids: ["<id1>", "<id2>"]`）で原子的に置き換えること。
   - ストアの確認には `list(state=..., since=..., until=...)`、不要な重複の整理には `retire(memory_id=...)` / `retire(memory_ids=[...])` を使うこと。
```

---

## 2. パターン B：自律 AI エージェント・cron ボット（ワンショット CLI）

**毎朝のニュース/市況まとめボット・個人アシスタント・OpenClaw / 自作スクリプト** 向け。

### 運用のコツ
- 環境変数 `AHS_STORE` と `AHS_PROVIDER` を設定し、全コマンドに `--json` を付けて呼び出す（日本時間で日付のみ `--since 2026-12-31` を使いたい場合は `AHS_TZ=Asia/Tokyo` または `+09:00` も設定しておくと、0時〜9時の取りこぼしを防げます。未設定時は UTC 基準）。
- 初回セットアップ時に **`ahs warmup`** を 1 回実行しておくと、ローカル ONNX/HF モデルを事前ダウンロード・キャッシュでき、初回 `remember` のタイムアウトを防げます。
- 毎朝の複数ファクト追加は **`ahs remember --lines - --dedupe --dedupe-include-retired --warn-similar --json`** を推奨します。ONNX モデルの起動が **1 回だけ** で済み、高類似度重複（`>= 0.95`）や置換済み再投入を弾きつつ、**言い換え重複（`0.78〜0.95`）は保存を止めずに `similar_memories` で通知**してくれるため、短い追記を失わずに `supersede` / `retire` を判断できます。
- 続報や短い追記で古い記憶を更新したい時は **`ahs supersede <old_id> "<新しい事実>" --json`**（別 ID の複製も同時に退避したい時は **`--also-retire <dup_id>`** を併用）を使います。新旧どちらも既に保存済みなら古い方を `ahs retire <old_id>` するだけで OK です。
- 期間を絞って最新記事だけ検索したい時は **`ahs recall "<質問>" --since YYYY-MM-DD --until YYYY-MM-DD --tz Asia/Tokyo`**（または `AHS_TZ=Asia/Tokyo`）を使います（Active 検索・Spore 発芽の両方を決定的に絞り込み、範囲外の記憶に Gause ペナルティを与えません）。
- **`ahs ask`** を使う場合、低確信度ヒットの誤強化を防ぐため **`--min-confidence 0.65`**（または **`--no-settle`**）の併用を推奨します。
- **テスト検索には必ず `--read-only` を付ける。**
- **溜まったトレースの片付けに `--none` は絶対に使わない！** 必ず **`ahs feedback <rid> --dismiss`** または **`ahs trace clear`** を使う（無信号・ストライク 0）。
- `feedback` / `sleep` / `status` / `list` / `trace` / `revive` / `retire` はすべて **モデル起動なしの高速パス（~50〜100 ms）** で動作します。

### 自律 CLI エージェント向けコピペシステムプロンプト

```markdown
## AHS メモリ CLI 運用ルール

前提：環境変数 `AHS_STORE` / `AHS_PROVIDER` 設定済み。コマンドには常に `--json` を付けること。

1. **質問への回答（2ステップ）**：
   - Step 1：`ahs recall "<質問>" --top-k 3 --json` を実行し、`memories`（`created_at` 日時含む）と `recall_id` を確認する。
   - Step 2：回答を作ったあと、結果に応じて精算する：
     - 記憶が役に立った：`ahs feedback <recall_id> --adopted <id1> <id2> --json`
     - 候補がすべて本当に的外れ／古い情報だった：`ahs feedback <recall_id> --none --json`（※ペナルティ＆3回で隔離）
     - テストや中断で精算を中止したい：`ahs feedback <recall_id> --dismiss --json`（無信号・安全）
2. **テスト・確認時のルール**：
   - 検証目的の検索には必ず `ahs recall ... --read-only --json` を使うこと。
   - 未精算トレースを一括で片付けたい時は `ahs trace clear --json` を使うこと（`--none` で片付けてはいけない）。
3. **日次 cron での追加・続報の置き換え**：
   - 複数ファクトのまとめ登録：`printf "事実1\n事実2\n" | ahs remember --lines - --dedupe --json`
   - 既存記憶 `<old_id>` の続報・改訂：`ahs supersede <old_id> "<最新内容>" --created-at YYYY-MM-DD --json`
   - 記号だけのメモや空行は登録せず、固有名詞・日付・バージョンを含めること。
4. **定期メンテナンス**：
   - 定期的に `ahs sleep --json` を実行し、`ahs status --json` で `quarantined_spores` と `pending_recall_traces` を監視すること。
```

---

## 3. パターン C：人間による確認・整理・復旧

人間が直接ストアをメンテするときは、モデル起動不要の高速コマンド群を使います：

```bash
# 0. バージョン確認＆初回モデル事前ダウンロード（ストアは作成しません）
ahs --version
ahs warmup --provider fastembed

# 1. ストア全体の健康状態を確認（隔離件数・未精算件数・20件超の滞留警告 warnings）
ahs status --json

# 2. 記憶の一覧表示（状態フィルタ・ISO-8601 日付範囲フィルタ対応）
#    ※ 日付のみ (YYYY-MM-DD) は既定 UTC 基準です。日本時間 (JST) で絞る場合は --tz Asia/Tokyo（または AHS_TZ=Asia/Tokyo）を指定してください。
ahs list
ahs list --state quarantined
ahs list --since 2026-12-20 --until 2026-12-31
ahs list --since 2026-12-31 --until 2026-12-31 --tz Asia/Tokyo

# 3. 誤って隔離された記憶を一軍へ復帰
#    ※ 仕様：revive はエネルギーを --energy（既定 0.85）へリセットし、rejection_count=0 にした上で、
#      --keep-receptor を付けない限り学習済み受容体ベクトルも元の core_vec に戻します。
ahs revive mem_0001 mem_0002
ahs revive mem_0003 --energy 1.5 --keep-receptor

# 4. 重複や廃止ファクトを安全に休眠隔離（TLA+ 不変条件を厳守）
ahs retire mem_0016              # 隔離 SPORE（検索に自動復帰しない）
ahs retire mem_0009 --dormant    # 通常休眠 SPORE（強い一致があれば自動発芽可能）

# 5. 古い記憶を 1 コマンドで最新版に差し替え
ahs supersede mem_0003 "最新版の事実（2027年1月施行・詳細）" --created-at 2026-12-31

# 6. 未精算トレースを無信号で確認・一括クリア
ahs trace list
ahs trace clear
```

### ストライク数・休眠・免疫隔離の 2 段階仕様
| フェーズ・条件 | ライフサイクル | 挙動 |
| :--- | :--- | :--- |
| **Active $\to$ SPORE（胞子化）** | `ACTIVE` $\to$ `SPORE` | **拒否 3 回（`rejection_count >= 3`）**、またはそれ以前にエネルギーが `<= 0.0`（ペナルティ・混雑家賃・Gause 置換）になった時点で胞子化。 |
| **通常休眠（`rejection_count == 0`）** | `dormant` | 強い一致（`cos >= germination_threshold`）があれば自動発芽で復帰。 |
| **保護観察（`rejection_count == 1`）** | `dormant`（保護観察） | 高閾値（`opaque_threshold + probation_breakthrough_margin`）の一致時のみ復帰。もう 1 回拒否（`1 -> 2`）されると隔離へ。 |
| **免疫隔離（`rejection_count >= 2`）** | `quarantined` | 自動発芽を完全にブロック（3 ストライク退場、`ahs retire`/`supersede`、および拒否 2 回状態でエネルギー枯渇した胞子を含む）。 |
| **時間減衰の恩赦（`wiki`: 10 sleep / `strict`: 5 sleep）** | `quarantined` $\to$ 保護観察 | 恩赦周期ごとに `rejection_count` を 1 減刑（**下限 1 ＝保護観察まで**。完全リセットは `ahs revive <id>` を使用）。 |

### トラブルシュート早見表
| 症状 | 主な原因 | 対処法 |
| :--- | :--- | :--- |
| 大事な記憶が急に検索に出なくなった | 誤った `--none` 等で 3 ストライク隔離された | `ahs list --state quarantined` で確認し、`ahs revive <id>` で復帰 |
| 同じ話題の記憶が重複して順位がブレる | 既存記憶がある状態で `remember` を重ねた | `ahs list` で確認し、不要な方を `ahs retire <id>`（今後は `--dedupe` や `supersede` を使用） |
| 続報より古い記事が上に出る | フィードバック未実施または `supersede` 未使用 | `ahs supersede <old_id> "<続報>"` で明示置換、または新記事へ `feedback --adopted` |
| 日本語のカタカナ固有名詞が外れる | 既定の `local` ハッシュ埋め込みを使っている | `AHS_PROVIDER=fastembed`（`google/embeddinggemma-300m`）または `hf`（`cl-nagoya/ruri-v3-70m`）へ切替 |
| `Unknown or already-settled recall_id` | 精算済み・破棄済み・または直近 64 件の上限から押し出された | `ahs trace list` で確認し、必要なら再度 `ahs recall` を実行 |
