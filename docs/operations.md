# AHS Operations & Agent Prompt Guide

Alluvial Holobiont Swarm (AHS) works differently depending on **who** is operating it:
1. **AI Coding Tools** (Claude Code, Cursor, Codex, Antigravity via MCP)
2. **Autonomous AI Agents & Cron Bots** (one-shot CLI scripts, daily briefing bots)
3. **Human Operators** (inspecting, curating, recovering, and debugging stores)

This guide defines the recommended setup, safety rules, and **copy-pasteable agent instructions** for each track.

---

## 0. Choosing an Embedder & Mode

### Embedder Selection
| Environment | Recommended Provider | Latency Note |
| :--- | :--- | :--- |
| **Production / Multilingual / Japanese / Proper Nouns** | `fastembed` (`google/embeddinggemma-300m`, CPU ONNX) or `hf` (`cl-nagoya/ruri-v3-70m`) or `ollama` (`bge-m3`) or `openai` | AHS engine routing is **`~0.1–1.5 ms`** (even at 20k docs). Total `recall` latency = **query embedding time** (`~9–15 ms` on CPU for `embeddinggemma-300m`) + engine routing. **Linux note:** Since `v0.10.2`, AHS automatically slices `SGEMV` rows when paired with in-process threaded neural embedders (`fastembed` / `hf`) to prevent OpenBLAS ↔ ONNX Runtime thread-pool spin contention (~10× spike at 1,000+ docs) out of the box, and `fastembed` honors `AHS_EMBED_THREADS` for container CPU limits. You only need `export OPENBLAS_NUM_THREADS=1` as an optional fallback for `10,000+`-doc batch `SGEMM` jobs — **do not** set it globally for large-scale `local` hashing (20k docs), which benefits from multi-threaded OpenBLAS (`1.6 ms` vs `7.7 ms`). |
| **Zero-dependency CI / Offline Unit Tests / Quick Prototypes** | `local` (`LocalHashingEmbedder`) | `~0.3 ms` total, 0 external deps. Not recommended for Japanese proper nouns, katakana, or version-number discrimination (`v3.1` vs `v3.2`). |

### Preset Mode Selection (`--mode` / `AHS_MODE`)
- **`agent`** *(default)*: Aggressive clutter eviction, no automatic amnesty (`amnesty_sleep_cycles=0`), timeless ranking (`recency_weight=0.0`). Best when an agent actively gives accurate `feedback` every turn.
- **`wiki`** *(recommended for portfolios, team conventions, evergreen knowledge bases)*: Higher source fidelity (`honesty_spring=0.16`), gentler decay, timeless ranking (`recency_weight=0.0`), and **time-decayed amnesty** (`10` sleeps → probation).
- **`news`** *(recommended for daily briefings, release feeds, evolving news stores)*: `wiki`-grade fidelity and immune amnesty paired with **semantic-gated recency ranking** (`recency_weight=0.20`, `recency_half_life_days=21.0`). Only candidates clearing raw semantic thresholds receive a freshness boost; `cos_align`, `feedback`, and `min_confidence` remain strictly geometric. (Default `0.20` is intentionally gentle; for *"latest version"* queries where fresher updates should jump higher, pass `--recency-weight 0.5`–`1.0` per query, or `--recency-weight 0` for timeless lookups on a `news` store.)
- **`strict`**: Recall-first for audit/legal/incident runbooks (`adaptive_hop_stopping=False`, fast amnesty `5` sleeps, `recency_weight=0.0`).

> **Note on `score` vs `routing_score` (`recall --json` / MCP):** `score` is the raw geometric cosine (`cos_align`, used by `min_confidence` and credit settlement), whereas `routing_score` is the composite ranking score (`0.6 × receptor + 0.4 × core`, plus mycelial tube and optional recency boosts). Once a cell's receptor drifts via feedback, `score` and `routing_score` can legitimately differ even in `wiki` / `agent` modes.

---

## 1. Track A: AI Coding Tools (MCP Server — `ahs-mcp`)

Best for **Claude Code, Cursor, Codex, VS Code, Antigravity**.

### Setup Checklist
- Set `AHS_MODE=wiki` (for project conventions/architecture) or `agent`.
- Set `AHS_AUTO_SLEEP_EVERY=20` so maintenance runs automatically without manual `sleep` calls.
- Use `AHS_PROVIDER=fastembed` (or `ollama` / `openai`) for semantic & multilingual accuracy.
- Omit `AHS_INGEST_ROOT` unless you explicitly want the agent to ingest local files.

### Copy-Paste Prompt for `CLAUDE.md` / `.cursorrules` / `AGENTS.md`

```markdown
## Long-Term Memory Rules (AHS MCP)

1. **Recall before answering**: Before answering questions about project architecture, conventions, past decisions, or user preferences, call `recall(query=...)` (optionally narrow to a recent window with ISO-8601 `since`/`until`).
   - For debug/verification probes where you do NOT intend to answer the user, ALWAYS pass `read_only: true`.
2. **Close the feedback loop accurately**:
   - After answering, call `feedback(recall_id=..., adopted_ids=[...])` with ONLY the exact `memory_id`s you actually relied on.
   - Pass `adopted_ids: []` **ONLY** when the recalled candidates were genuinely wrong, outdated, or unhelpful (this applies strikes and quarantines bad memories after 3 strikes).
   - If you aborted a task or ran a probe by mistake, call `feedback(recall_id=..., dismiss=true)` to discard the trace with **zero penalty**.
3. **Writing, updating & curating facts**:
   - Store one atomic fact/decision per `remember()` call (include dates/versions when relevant via `created_at` or in text).
   - Pass `dedupe_threshold: 0.95` when recording recurring observations to avoid duplicates.
   - When a known rule or fact changes and you know the old ID(s), call `remember(content=..., supersede_id="<old_id>")` (or `supersede_ids: ["<id1>", "<id2>"]` to consolidate multiple duplicates) to atomically replace the old version(s).
   - Use `list(state=..., since=..., until=...)` to inspect memories and `retire(memory_id=...)` / `retire(memory_ids=[...])` to archive obsolete duplicates without deleting Vault origins.
```

---

## 2. Track B: Autonomous AI Agents & Cron Bots (One-Shot CLI)

Best for **scheduled briefing bots, research assistants, personal portfolio agents, OpenClaw/custom agents** that invoke `ahs` as separate short-lived shell commands.

### Key Operational Rules
- Export `AHS_STORE` and `AHS_PROVIDER` once in the agent environment (and optionally `AHS_TZ=Asia/Tokyo` or `+09:00` if your agent passes bare local `YYYY-MM-DD` dates to `--since`/`--until`, since bare dates default to UTC).
- Run **`ahs warmup`** once during setup/provisioning to pre-download and cache local ONNX/HF embedding models before your first cron `remember`.
- Prefer **`ahs remember --lines - --dedupe-exact --dedupe-include-retired --warn-similar --json`** for addendum-safe daily cron ingestion: loads the local ONNX model **once** for all lines, drops verbatim/whitespace repeats (including retired items), **always saves short addenda and version updates**, and reports close existing memories (`>= 0.78`) in `similar_memories`. For daily briefings with multiple item types (e.g. full articles vs. *"try today"* highlights), tag each write by kind and pass **`--tag article --warn-similar-same-tags`** (or `--tag try-today --warn-similar-same-tags`) to suppress cross-kind false warnings while preserving follow-up detection. If you prefer blocking near-duplicates too, use `--dedupe` (`0.95`) — deduplicated JSON responses include rich `dedupe_match` metadata (`content_preview`, `created_at`, `tags`, `content_length`).
- **Downgrade compatibility note:** Older binaries (`v0.11.0` / `v0.12.0`) can safely read a `v0.13.0` store, but **re-saving** the store with a pre-`v0.13.0` binary drops `tags` and `superseded_by` fields. Once you start using tags or `retire --superseded-by`, keep all writers on `v0.13.0+`.
- Use **`ahs supersede <old_id> "<new fact>" --json`** (with repeatable **`--also-retire <dup_id>`** to retire duplicate copies in the same transaction; inherits tags from `<old_id>` unless `--tag` or `--clear-tags` is passed) whenever a follow-up updates an existing memory. If both old and new versions are already saved, link them in fast-path (`~50 ms`, no model load) via **`ahs retire <old_id> --superseded-by <new_id>`** (automatically sweeps active sibling `#clone`s).
- Use **`ahs recall "<query>" --since YYYY-MM-DD --until YYYY-MM-DD`** (with `--tz` or `AHS_TZ` for local day bounds) and/or **`--tag <tag>` / `--exclude-tag <tag>`** to deterministically scope search, spore germination, and Gause displacement.
- If using **`ahs ask`**, calibrate **`--min-confidence`** to your embedder (or pass **`--no-settle`**) before enabling automatic settlement:
  - `fastembed` (`google/embeddinggemma-300m`): **`0.40–0.50`** *(in-domain hits typically `0.45–0.65`, noise `0.22–0.36`)*
  - `hf` (`cl-nagoya/ruri-v3-70m`), `ollama` (`bge-m3`), `bge-small-en-v1.5`, `openai` (`text-embedding-3-small`): **`0.55–0.68`**
  - `local` (`LocalHashingEmbedder`): **`0.18–0.25`**
  - **Quick calibration**: run `ahs ask "<sample>" --no-settle --json` on 3 in-domain and 3 out-of-domain queries, inspect `top_score`, and set `--min-confidence` between those two bands.
- Use **`ahs recall ... --read-only`** for automated tests/health checks.
- **Never clean up leftover test traces with `--none`!** Use **`ahs feedback <rid> --dismiss`** or **`ahs trace clear`** (zero signal, zero strikes).
- Run **`ahs sleep --json`** on a periodic schedule (e.g. daily/weekly cron). Note: `feedback`, `sleep`, `status`, `list`, `trace`, `revive`, and `retire` all run in fast-path (`~50–100 ms`) without loading the embedding model.

### Copy-Paste System Prompt for Autonomous CLI Agents

```markdown
## AHS Memory CLI Operating Rules

Environment: `AHS_STORE` and `AHS_PROVIDER` are pre-configured. Always pass `--json`.

1. **Answering questions (2-step loop)**:
   - Step 1: Run `ahs recall "<query>" --top-k 3 --json`. Inspect `memories` (including `created_at` timestamps) and `recall_id`.
   - Step 2: After drafting your answer, settle the trace:
     - If specific memories helped: `ahs feedback <recall_id> --adopted <id1> <id2> --json`
     - If all candidates were genuinely wrong/outdated: `ahs feedback <recall_id> --none --json` (warning: applies strikes; 3 strikes quarantines a memory!)
     - If this was a test/cancelled lookup: `ahs feedback <recall_id> --dismiss --json` (zero penalty)
2. **Testing / Verification**:
   - ALWAYS pass `--read-only` to `ahs recall` during tests so no pending trace is created.
   - To clean up leftover pending traces without penalizing any memory, run `ahs trace clear --json` (NEVER loop `feedback --none`).
3. **Adding & Updating Facts (Daily Cron / Follow-ups)**:
   - Batch new facts in one process: `printf "Fact 1\nFact 2\n" | ahs remember --lines - --dedupe --json`
   - When a follow-up supersedes an existing memory `<old_id>`: `ahs supersede <old_id> "<updated fact>" --created-at YYYY-MM-DD --json`
   - Do not store punctuation-only or empty snippets; include concrete entity names, dates, or versions.
4. **Maintenance**:
   - Periodically run `ahs sleep --json` and check `ahs status --json` (watch `quarantined_spores` and `pending_recall_traces`).
```

---

## 3. Track C: Human Operators (Inspection, Curation & Recovery)

Humans rarely need to call `feedback` manually—instead, use the fast-path inspection and lifecycle commands to audit and maintain the store:

```bash
# 0. Version check & first-run model warmup (zero store mutation)
ahs --version
ahs warmup --provider fastembed

# 1. Health overview (active cells, dormant & quarantined spores, pending traces & >=20 warning)
ahs status --json

# 2. Inspect memories by lifecycle state & optional ISO-8601 date window
#    (bare YYYY-MM-DD uses UTC by default; pass --tz Asia/Tokyo / --tz +09:00 or set AHS_TZ for local day bounds)
ahs list
ahs list --state quarantined
ahs list --since 2026-12-20 --until 2026-12-31
ahs list --since 2026-12-31 --until 2026-12-31 --tz Asia/Tokyo

# 3. Recover accidentally quarantined memories back to ACTIVE
#    NOTE: revive resets energy to --energy (default 0.85), sets rejection_count=0, and resets
#    receptor_vec back to immutable core_vec (clearing learned phrasing drift) unless --keep-receptor is passed.
ahs revive mem_0001 mem_0002
ahs revive mem_0003 --energy 1.5 --keep-receptor

# 4. Retire duplicates or obsolete facts safely (preserves all TLA+ invariants)
ahs retire mem_0016                                 # quarantined SPORE (will not wake automatically)
ahs retire mem_0016 --superseded-by mem_0024        # link to already-stored ACTIVE revision (+ sweeps sibling clones)
ahs retire mem_0009 --dormant                       # plain dormant SPORE (can still auto-wake on strong match)

# 5. Replace an outdated memory in one atomic command (inherits tags unless --tag or --clear-tags)
ahs supersede mem_0003 "Updated fact text with latest 2027 details." --created-at 2026-12-31

# 6. Inspect or clear unsettled traces with zero penalty
ahs trace list
ahs trace clear
```

### 2-Tier Strike, Dormancy & Quarantine Lifecycle
| Stage / Condition | Lifecycle | Behavior |
| :--- | :--- | :--- |
| **Active $\to$ SPORE Eviction** | `ACTIVE` $\to$ `SPORE` | Triggered at **3 strikes (`rejection_count >= 3`)**, OR earlier if energy drains to `<= 0.0` (from rejection penalties, crowding rent, or Gause displacement). |
| **Dormant Spore (`rejection_count == 0`)** | `dormant` | Auto-wakes on strong match (`cos >= germination_threshold`). |
| **Probation Spore (`rejection_count == 1`)** | `dormant` (probation) | Auto-wakes only on high-bar match (`opaque_threshold + probation_breakthrough_margin`); one more strike (`1 -> 2`) re-sporulates into quarantine. |
| **Immune-Quarantined Spore (`rejection_count >= 2`)** | `quarantined` | Blocked from automatic superbloom germination (covers 3-strike evictions, `ahs retire`/`supersede`, and 2-strike cells whose energy reached `0`). |
| **Time-Decayed Amnesty (`wiki`/`news`: 10 sleeps, `strict`: 5 sleeps)** | `quarantined` $\to$ probation | Decrements `rejection_count` by `1` per interval down to a **floor of `1`** (probation, never `0`). Use `ahs revive <id>` for immediate full reset to `0`. |

### Quick Troubleshooting Cheat Sheet
| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Important memory stopped appearing in `recall` | Hit 3 strikes (`rejection_count >= 3`) from accidental `--none` or repeated unchosen lookups | Run `ahs list --state quarantined`, then `ahs revive <id>` |
| Duplicate memories competing for Rank #1 | Re-added via `remember` while old version was active or quarantined | Run `ahs list`, keep the richer one, and `ahs retire <dup_id>` (use `--dedupe` or `supersede` going forward) |
| Stale news article ranks above a newer follow-up | No `feedback` or `supersede` was applied yet | Call `ahs supersede <old_id> "<new fact>"` (or give positive `feedback` to the new memory) |
| Katakana / Japanese proper nouns miss | Running with default `local` hashing embedder | Switch to `AHS_PROVIDER=fastembed` (`google/embeddinggemma-300m`) or `hf` (`cl-nagoya/ruri-v3-70m`) |
| `Unknown or already-settled recall_id` | Trace already settled, dismissed, or evicted past the 64-trace FIFO cap | Run `ahs trace list` or issue a fresh `ahs recall` |
