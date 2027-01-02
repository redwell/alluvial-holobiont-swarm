# Using AHS as an MCP Server (`ahs-mcp`)

Alluvial Holobiont Swarm (AHS) ships a **zero-extra-dependency** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) stdio server (`ahs-mcp` / `ahs mcp`) powered purely by Python's standard library + `numpy>=2.0`.

Plug it into **Claude Code**, **Cursor**, **Codex**, **VS Code**, or **Antigravity** to give your coding agent a **self-cleaning, zero-write-LLM long-term memory** that automatically retires outdated rules (`v1` -> `v2`) and noise without manual maintenance.

---

## 1. Install

```bash
# From GitHub release wheel or editable clone (depends ONLY on numpy>=2.0)
pip install -e .
# or via uv:
uv sync
```

Verify both entrypoints (`ahs-mcp` and `ahs mcp` accept the exact same options):

```bash
ahs-mcp --help
ahs mcp --help
```

---

## 2. Connect to Your AI Coding Tool

### Claude Code

**Zero-API-key local mode (works completely offline):**

```bash
claude mcp add-json ahs '{
  "type": "stdio",
  "command": "ahs-mcp",
  "env": {
    "AHS_STORE": "/absolute/path/to/.ahs_store",
    "AHS_MODE": "wiki",
    "AHS_PROVIDER": "local",
    "AHS_AUTO_SLEEP_EVERY": "20",
    "AHS_INGEST_ROOT": "/absolute/path/to/your/project/docs"
  }
}' -s user
```

**With local CPU neural embeddings via Ollama (zero API fees, zero extra Python deps):**

```bash
# Pull a CPU-friendly multilingual model once (e.g. bge-m3, embeddinggemma, or nomic-embed-text)
ollama pull bge-m3

claude mcp add-json ahs '{
  "type": "stdio",
  "command": "ahs-mcp",
  "env": {
    "AHS_STORE": "/absolute/path/to/.ahs_store",
    "AHS_MODE": "wiki",
    "AHS_PROVIDER": "ollama",
    "AHS_EMBED_MODEL": "bge-m3",
    "AHS_AUTO_SLEEP_EVERY": "20",
    "AHS_INGEST_ROOT": "/absolute/path/to/your/project/docs"
  }
}' -s user
```

**With in-process CPU ONNX (`fastembed`, no PyTorch, no separate server):**

```bash
pip install "alluvial-holobiont-swarm[local-embed]"
claude mcp add-json ahs '{
  "type": "stdio",
  "command": "ahs-mcp",
  "env": {
    "AHS_STORE": "/absolute/path/to/.ahs_store",
    "AHS_MODE": "wiki",
    "AHS_PROVIDER": "fastembed",
    "AHS_EMBED_MODEL": "google/embeddinggemma-300m",
    "AHS_AUTO_SLEEP_EVERY": "20"
  }
}' -s user
```

> **First-run download & cache note:** `google/embeddinggemma-300m` downloads ~1.24 GB on first use (usually 1–3 minutes; if Hugging Face read-times out on a slow link, `huggingface_hub` retries automatically, or you can set `HF_HUB_DOWNLOAD_TIMEOUT`). Models are cached persistently under `~/.cache/ahs/fastembed` (configurable via `FASTEMBED_CACHE_PATH` or `AHS_CACHE_DIR`), so subsequent runs start quickly without using `/tmp`. If you prefer a much smaller (~140 MB) Japanese+English CPU model, use `--provider hf --embed-model cl-nagoya/ruri-v3-70m` (`pip install "alluvial-holobiont-swarm[hf]"`).

> **Why `recall` may return fewer than `top_k` results:** AHS intentionally stops early when the top memory already saturates the query and remaining candidates are unrelated noise (keeping LLM prompts clean). If your workflow prefers always receiving broader multi-document candidates up to `top_k`, switch to `AHS_MODE=strict`.

**With OpenAI embeddings (`text-embedding-3-small`, still `$0` write-time LLM calls):**

```bash
claude mcp add-json ahs '{
  "type": "stdio",
  "command": "ahs-mcp",
  "env": {
    "AHS_STORE": "/absolute/path/to/.ahs_store",
    "AHS_MODE": "wiki",
    "AHS_PROVIDER": "openai",
    "OPENAI_API_KEY": "sk-...",
    "AHS_AUTO_SLEEP_EVERY": "20",
    "AHS_INGEST_ROOT": "/absolute/path/to/your/project/docs"
  }
}' -s user
```

### Cursor / VS Code / Antigravity (`mcpServers` JSON)

Add to your client's MCP configuration (`~/.cursor/mcp.json`, `.vscode/mcp.json`, or Antigravity MCP config):

```json
{
  "mcpServers": {
    "ahs": {
      "command": "ahs-mcp",
      "args": ["--mode", "wiki", "--auto-sleep-every", "20"],
      "env": {
        "AHS_STORE": "/absolute/path/to/.ahs_store",
        "AHS_PROVIDER": "local",
        "AHS_INGEST_ROOT": "/absolute/path/to/your/project/docs"
      }
    }
  }
}
```

> **Security Note (`AHS_INGEST_ROOT`):** `ingest_file` is **disabled by default** unless `--ingest-root` / `AHS_INGEST_ROOT` is set to an existing directory. Hidden dotfiles (`.env`, `.git`, `.ssh`, etc.), symlinks escaping the root, and oversized files (`> 1 MiB` per file / `> 5 MiB` total / `> 200` files / `> 1,000` chunks) are blocked automatically. Omit `AHS_INGEST_ROOT` if you only want `remember` / `recall` / `feedback`.

> **Tip (`uv` without global install):** Set `"command": "uv"`, `"args": ["run", "--directory", "/path/to/alluvial-holobiont-swarm", "ahs-mcp", "--mode", "wiki", "--auto-sleep-every", "20"]`.

### Codex CLI

```bash
codex mcp add ahs -- ahs-mcp --store /absolute/path/to/.ahs_store --mode wiki --auto-sleep-every 20 --ingest-root /absolute/path/to/your/project/docs
```

---

## 3. Recommended Agent Rule (Close the Self-Cleaning Loop!)

AHS's MCP `initialize` response already sends built-in `instructions` to MCP clients. For best results, add this 4-line rule to your `CLAUDE.md`, `.cursorrules`, or `AGENTS.md`:

```markdown
## Long-Term Memory (AHS MCP)
- Before answering project architecture, convention, or preference questions, call `recall`.
- After answering, call `feedback` with the `recall_id` and the exact `memory_id`s you actually relied on (pass `[]` if none helped) so AHS automatically retires stale rules and noise.
- When a design decision or rule changes, call `remember` with a new `memory_id` (e.g. `auth_policy_v2`) — never overwrite old IDs.
```

---

## 4. Available MCP Tools

| Tool | Purpose | Key Arguments |
| :--- | :--- | :--- |
| `remember` | Store an atomic fact, decision, or revised rule (`$0` write-LLM) | `content`, optional `memory_id`, `initial_energy`, `created_at`, `tags`, `dedupe_threshold`, `dedupe_exact_only`, `dedupe_include_retired`, `warn_similar_threshold`, `warn_similar_include_retired`, `warn_similar_tags`, `warn_similar_same_tags`, `supersede_id`, `supersede_ids` (1–50) |
| `recall` | Multi-hop retrieval; returns `recall_id` for credit settlement | `query`, optional `top_k` (1–20), `read_only`, `since`, `until` (ISO-8601), `tz` (IANA or UTC offset), `tags`, `exclude_tags`, `recency_weight`, `recency_half_life_days` |
| `feedback` | Reward cited `memory_id`s and retire unchosen stale/noise cells | `recall_id`, `adopted_ids` (`list[str]` or `{id: weight}` in `[0, 2]`), optional `rejection_penalty`, `dismiss` |
| `sleep` | Run crowding rent, archive consolidation, immune amnesty, shortcuts | optional `dt` (`[0.0, 1e6]`, default `1.0`) |
| `status` | Inspect active cells, archive spores, compression %, mode, recency config, warnings | *(none)* |
| `ingest_file` | Chunk & ingest local `.md`/`.txt` inside `ingest_root` | `path`, optional `id_prefix`, `extensions`, `max_chars`, `tags` |
| `list` | Inspect stored memories by lifecycle state, date window, and tags | optional `state` (`all`/`active`/`spores`/`dormant`/`quarantined`), `since`, `until`, `tz`, `tags`, `exclude_tags`, `limit` (1–200), `offset`, `max_content_chars` |
| `retire` | Atomically retire obsolete or duplicate memory ID(s) to cold SPORE archive | `memory_id` or `memory_ids` (1–50), optional `quarantine` (default `true`), `superseded_by`, `include_clones` |

> **Note:** In `recall` responses, `score` is the raw geometric cosine (`cos_align`), while `routing_score` is the composite ranking score (`0.6 × receptor + 0.4 × core`, plus tube and optional recency boosts) — so the two can legitimately differ once receptors adapt via `feedback`. Also, while `v0.11.0`/`v0.12.0` binaries can read `v0.13.0` snapshots, re-saving with a pre-`v0.13.0` binary drops `tags` and `superseded_by`.

---

## 5. Configuration Reference (CLI Flags & Environment Variables)

CLI flags take precedence over environment variables (both `ahs-mcp` and `ahs mcp` accept all flags below):

| CLI Flag | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--store` | `AHS_STORE` | `.ahs_store` | Persistent two-tier Vault + State directory (file-locked against corruption; one active writer per store recommended) |
| `--provider` | `AHS_PROVIDER` | `local` | `local` (zero-dep hashing), `ollama`, `openai-compat`, `fastembed` (`onnx`), `hf` (`sentence-transformers`), `openai`, or `gemini` |
| `--embed-model` | `AHS_EMBED_MODEL` | *(provider default)* | Model name (e.g. `bge-m3`, `google/embeddinggemma-300m`, `cl-nagoya/ruri-v3-70m`) |
| `--embed-url` | `AHS_EMBED_URL` | *(provider default)* | Endpoint URL for `ollama` or `openai-compat` (LM Studio, llama.cpp, vLLM) |
| *(header)* | `AHS_EMBED_API_KEY` | *(none)* | Optional Bearer token for authenticated `openai-compat` servers |
| *(cache)* | `FASTEMBED_CACHE_PATH` / `AHS_CACHE_DIR` | `~/.cache/ahs/fastembed` | Persistent ONNX model cache directory for `fastembed` (avoids small/volatile `/tmp` limits) |
| `--mode` | `AHS_MODE` | `agent` *(new store)* | Preset mode: `agent`, `wiki`, `strict`, or `news` |
| `--dim` | `AHS_DIM` | *(auto)* | Vector dimension (inferred from existing store or provider) |
| `--auto-sleep-every` | `AHS_AUTO_SLEEP_EVERY` | `0` *(off)* | Auto-run `sleep()` every `N` feedback settlements |
| `--ingest-root` | `AHS_INGEST_ROOT` | *(disabled)* | Existing directory enabling and sandboxing `ingest_file` |
| `--env-file` | *(none)* | *(none)* | Explicit `.env` file for API keys (never walks untrusted ancestor dirs) |

---

## 6. Cross-Process & Restart-Resilient `recall_id` (One-Shot CLI Mode)

Pending recall traces are persisted atomically in `<store>/state/pending_traces.npz` (FIFO-capped at 64 entries, guarded by `fcntl.flock`). This enables two workflows out of the box:

1. **MCP server restarts mid-turn**: If your MCP client restarts `ahs-mcp` between `recall` and `feedback`, the next `feedback(recall_id=...)` still settles cleanly against the persisted trace.
2. **One-shot CLI / custom agents / cron jobs**: Use the native `ahs remember`, `ahs recall`, and `ahs feedback` commands across separate processes:

```bash
export AHS_STORE=/path/to/.ahs_store
export AHS_PROVIDER=fastembed

# 1. Store atomic facts (pipe multiline fact via '-', or batch 1 fact per line via '--lines')
ahs remember "API v2 rate limit is 300 req/min." --id rate_v2 --json
printf "Fact A\nFact B\n" | ahs remember --lines - --json

# 2. Retrieve complementary memories and receive a persisted recall_id
ahs recall "What is the API rate limit?" --top-k 3 --json

# 3. Settle feedback in a separate process (skips loading heavy embedding models!)
ahs feedback rc_a1b2c3d4e5f6 --adopted rate_v2 --json
# Continuous weights or explicit rejection (applies strikes):
ahs feedback rc_a1b2c3d4e5f6 --weight rate_v2=0.9 --json
ahs feedback rc_a1b2c3d4e5f6 --none --json
# No-signal cleanup for test/aborted recalls (never penalizes or quarantines memories!):
ahs feedback rc_a1b2c3d4e5f6 --dismiss --json
ahs trace list --json && ahs trace clear --json

# 4. Inspect, revive, or retire memories & run periodic maintenance (all fast-path without model load)
ahs list --state quarantined --json
ahs revive mem_0001 mem_0002 --json
ahs retire mem_0016 --json
ahs sleep --json && ahs status --json
```
