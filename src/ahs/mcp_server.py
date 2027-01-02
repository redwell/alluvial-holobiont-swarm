"""Zero-dependency Model Context Protocol (MCP) stdio server for AHS (`ahs-mcp` / `ahs mcp`).

Implements JSON-RPC 2.0 over newline-delimited stdio using only the Python standard
library so AI coding tools (Claude Code, Cursor, Codex, VS Code, Antigravity) can
attach AHS as a self-cleaning long-term memory server with zero extra dependencies.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import http.client
import json
import math
import os
from pathlib import Path
import stat
import sys
import traceback
from typing import Any, Dict, List, Mapping, Sequence, Set, TextIO

from .chunker import MarkdownChunker
from .embeddings import Embedder, canonicalize_provider, resolve_embedder
from .env import load_dotenv
from .memory import LivingMemory, _cell_lifecycle, RecallResult
from .models import MAX_TAGS_PER_CELL, _normalize_tags, _parse_temporal_bounds, _resolve_timezone, _validate_recency_params
from .presets import VALID_MODES, resolve_mode_profile
from .storage import SwarmSnapshotStore

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "alluvial-holobiont-swarm"

SERVER_INSTRUCTIONS = (
    "Alluvial Holobiont Swarm (AHS) is a self-cleaning long-term memory engine with zero write-time LLM cost. "
    "Workflow: (1) Call `recall` before answering project, preference, or evolving-fact questions "
    "(use `read_only: true` for test/debug probes, and optional ISO-8601 `since`/`until` bounds for date windows). "
    "(2) After answering, call `feedback` with `recall_id` and the exact `memory_id`s you cited "
    "(pass `adopted_ids: []` ONLY when recalled candidates were genuinely wrong/outdated; "
    "pass `dismiss: true` to discard a trace with zero penalty). "
    "(3) Call `remember` to record new facts (pass `dedupe_threshold: 0.95` to avoid duplicates, or "
    "`supersede_id` / `supersede_ids` to atomically replace outdated memories with a new revision). "
    "(4) Use `list` to inspect stored memories by lifecycle state/date window and `retire` to archive obsolete duplicates."
)

# Standard JSON-RPC 2.0 error codes
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603

# Security & resource limits
DEFAULT_MAX_FILE_BYTES = 1_048_576  # 1 MiB per file
DEFAULT_MAX_TOTAL_BYTES = 5_242_880  # 5 MiB per ingest_file call
DEFAULT_MAX_FILES = 200
DEFAULT_MAX_CHUNKS = 1_000
DEFAULT_MAX_LINE_BYTES = 10_485_760  # 10 MiB max JSON-RPC line
MAX_DT = 1_000_000.0
MIN_INITIAL_ENERGY = 1e-5
MAX_BATCH_IDS = 50
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200
MAX_LIST_OFFSET = 1_000_000
DEFAULT_LIST_CONTENT_CHARS = 500
MAX_LIST_CONTENT_CHARS = 8_000
SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".ahs_store"}
)

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "remember",
        "description": (
            "Store a new atomic memory (fact, architecture decision, preference, or revised rule) "
            "with zero write-time LLM calls. Origins are immutable: pass a new `memory_id` (or omit it) "
            "when storing an updated revision so AHS can automatically supersede the old version."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Atomic text content to remember.",
                },
                "memory_id": {
                    "type": "string",
                    "description": "Optional unique ID (auto-generated if omitted).",
                },
                "initial_energy": {
                    "type": "number",
                    "description": "Optional initial vitality in [1e-5, max_energy], default 0.85.",
                    "minimum": 1e-5,
                },
                "created_at": {
                    "type": "string",
                    "description": "Optional ISO-8601 timestamp for this memory (defaults to current UTC time).",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": (
                        "Optional list of tags (normalized to lowercase, max 32, no commas). "
                        "With `supersede_id`/`supersede_ids`, omitting `tags` inherits old tags; `[]` clears them."
                    ),
                },
                "dedupe_threshold": {
                    "type": "number",
                    "description": (
                        "Optional cosine similarity threshold in (0.0, 1.0] (e.g. 0.95). If a memory "
                        "matches by normalized text or >= threshold, returns its existing ID without duplicating."
                    ),
                    "exclusiveMinimum": 0.0,
                    "maximum": 1.0,
                },
                "dedupe_exact_only": {
                    "type": "boolean",
                    "description": (
                        "If true (mutually exclusive with `dedupe_threshold`), skip only whitespace-normalized "
                        "exact duplicates so short addenda and version bumps are always saved."
                    ),
                },
                "dedupe_include_retired": {
                    "type": "boolean",
                    "description": (
                        "If true (requires `dedupe_threshold` or `dedupe_exact_only`), also deduplicate against "
                        "retired/quarantined spores so re-ingesting superseded items does not resurrect them."
                    ),
                },
                "warn_similar_threshold": {
                    "type": "number",
                    "description": (
                        "Optional non-destructive cosine advisory threshold in (0.0, 1.0] (e.g. 0.78). Never blocks "
                        "saving; returns top `similar_memories` so you can `retire` or `supersede` duplicates."
                    ),
                    "exclusiveMinimum": 0.0,
                    "maximum": 1.0,
                },
                "warn_similar_include_retired": {
                    "type": "boolean",
                    "description": (
                        "If true (requires `warn_similar_threshold`), also include retired/quarantined spores "
                        "in `similar_memories` advisory warnings."
                    ),
                },
                "warn_similar_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": (
                        "Optional tag filter (requires `warn_similar_threshold`) restricting `similar_memories` "
                        "warnings to existing memories carrying all specified tags."
                    ),
                },
                "warn_similar_same_tags": {
                    "type": "boolean",
                    "description": (
                        "If true (requires `warn_similar_threshold` and non-empty `tags`), restrict "
                        "`similar_memories` warnings to existing memories carrying all `tags` of this write."
                    ),
                },
                "supersede_id": {
                    "type": "string",
                    "description": (
                        "Optional existing `memory_id` to atomically retire/quarantine while storing this "
                        "updated revision under a new `memory_id`."
                    ),
                },
                "supersede_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_BATCH_IDS,
                    "description": (
                        "Optional list of 1..50 existing `memory_id`s to atomically retire/quarantine while "
                        "consolidating them into this updated memory (mutually exclusive with `supersede_id` and `dedupe_threshold`)."
                    ),
                },
            },
            "required": ["content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recall",
        "description": (
            "Retrieve complementary memories for a natural-language query via AHS multi-hop routing. "
            "Returns `recall_id` (when read_only=false and hits are non-empty) so you can call `feedback` "
            "after answering to keep the memory index self-cleaning."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of complementary memories to retrieve (default 3).",
                    "minimum": 1,
                    "maximum": 20,
                },
                "read_only": {
                    "type": "boolean",
                    "description": "If true, inspect memories without mutating swarm state (no feedback token).",
                },
                "since": {
                    "type": "string",
                    "description": "Optional ISO-8601 lower bound on `created_at` (bare YYYY-MM-DD uses UTC 00:00:00Z).",
                },
                "until": {
                    "type": "string",
                    "description": "Optional ISO-8601 upper bound on `created_at` (bare YYYY-MM-DD uses UTC 23:59:59.999999Z).",
                },
                "tz": {
                    "type": "string",
                    "description": (
                        "Optional IANA timezone (e.g. 'Asia/Tokyo') or UTC offset (e.g. '+09:00', 'UTC') for "
                        "bare/naive `since`/`until` dates (defaults to AHS_TZ or UTC)."
                    ),
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": "Optional AND tag filter: only search memories carrying all specified tags.",
                },
                "exclude_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": "Optional NOT tag filter: exclude memories carrying any specified tag.",
                },
                "recency_weight": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 2.0,
                    "description": "Optional semantic-gated recency weight in [0.0, 2.0] overriding store preset.",
                },
                "recency_half_life_days": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "maximum": 36500.0,
                    "description": "Optional recency half-life in days in (0.0, 36500.0] overriding store preset.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "feedback",
        "description": (
            "Settle post-answer credit assignment for a prior `recall` call. Strengthens `adopted_ids` "
            "and adapts their receptors to user phrasing while striking unchosen stale/noisy candidates "
            "toward the cold archive (unrelated specialists stay protected)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "recall_id": {
                    "type": "string",
                    "description": "The `recall_id` token returned by `recall`.",
                },
                "adopted_ids": {
                    "description": (
                        "List of helpful `memory_id`s (or `origin_id`s) actually used in the answer, "
                        "or an object mapping `{memory_id: weight}` in [0.0, 2.0]. Pass `[]` to reject "
                        "all candidates (applies strikes), or set `dismiss: true` for no-signal cleanup."
                    ),
                    "anyOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {
                            "type": "object",
                            "additionalProperties": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 2.0,
                            },
                        },
                    ],
                },
                "rejection_penalty": {
                    "type": "number",
                    "description": "Optional override for unchosen-candidate energy penalty (>= 0.0).",
                    "minimum": 0.0,
                },
                "dismiss": {
                    "type": "boolean",
                    "description": (
                        "If true, discard this pending `recall_id` with zero feedback signal "
                        "(no reward, no penalty, no strikes). Useful for test/aborted recalls."
                    ),
                },
            },
            "required": ["recall_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sleep",
        "description": (
            "Run metabolic maintenance: crowding rent, sporulation of unused clutter, "
            "time-decayed immune amnesty (in wiki/news/strict modes), and multi-hop shortcut consolidation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dt": {
                    "type": "number",
                    "description": "Metabolic time delta in [0.0, 1e6] (default 1.0).",
                    "minimum": 0.0,
                    "maximum": MAX_DT,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "status",
        "description": (
            "Return current AHS memory health: active preset mode, active cells, dormant & quarantined "
            "archive spores, compression percentage, specialized clones, mycelial shortcuts, and pending feedback traces."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "ingest_file",
        "description": (
            "Chunk and ingest a local Markdown/text file or directory within the configured `ingest_root` "
            "sandbox with zero write-LLM calls. Pass a distinct `id_prefix` (e.g. 'v2/') when ingesting a "
            "revised version of an already-stored file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Local path to a Markdown/text file or directory inside `ingest_root`.",
                },
                "id_prefix": {
                    "type": "string",
                    "description": "Optional prefix prepended to generated chunk memory_ids (useful for revisions).",
                },
                "extensions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Allowed file extensions (default ['.md', '.txt']).",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters per chunk (default 500).",
                    "minimum": 64,
                    "maximum": 8000,
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": "Optional list of tags attached to all ingested chunks.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list",
        "description": (
            "Inspect stored memories filtered by lifecycle state (`all`, `active`, `spores`, `dormant`, "
            "`quarantined`) and optional ISO-8601 `since`/`until` timestamps, with bounded pagination."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "enum": ["all", "active", "spores", "dormant", "quarantined"],
                    "description": "Lifecycle filter (default 'all').",
                },
                "since": {
                    "type": "string",
                    "description": "Include memories with created_at >= ISO-8601 date/datetime (bare YYYY-MM-DD uses UTC 00:00:00Z).",
                },
                "until": {
                    "type": "string",
                    "description": "Include memories with created_at <= ISO-8601 date/datetime (bare YYYY-MM-DD uses UTC 23:59:59.999999Z).",
                },
                "tz": {
                    "type": "string",
                    "description": (
                        "Optional IANA timezone (e.g. 'Asia/Tokyo') or UTC offset (e.g. '+09:00', 'UTC') for "
                        "bare/naive `since`/`until` dates (defaults to AHS_TZ or UTC)."
                    ),
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": "Optional AND tag filter: only list memories carrying all specified tags.",
                },
                "exclude_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_TAGS_PER_CELL,
                    "description": "Optional NOT tag filter: exclude memories carrying any specified tag.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIST_LIMIT,
                    "description": f"Maximum memories to return per page in [1, {MAX_LIST_LIMIT}] (default {DEFAULT_LIST_LIMIT}).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_LIST_OFFSET,
                    "description": "0-based pagination offset (default 0).",
                },
                "max_content_chars": {
                    "type": "integer",
                    "minimum": 32,
                    "maximum": MAX_LIST_CONTENT_CHARS,
                    "description": (
                        f"Truncate each memory's `content` preview at this character limit in [32, {MAX_LIST_CONTENT_CHARS}] "
                        f"(default {DEFAULT_LIST_CONTENT_CHARS})."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "retire",
        "description": (
            "Atomically retire one or more obsolete or duplicate memories to the cold SPORE archive "
            "(quarantined by default so they do not auto-wake; raw origins remain safely preserved in Vault)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": "Single existing `memory_id` to retire (mutually exclusive with `memory_ids`).",
                },
                "memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_BATCH_IDS,
                    "description": (
                        f"Non-empty list of 1..{MAX_BATCH_IDS} `memory_id`s to retire atomically "
                        "(mutually exclusive with `memory_id`)."
                    ),
                },
                "quarantine": {
                    "type": "boolean",
                    "description": (
                        "If true (default), quarantine retired cells (`rejection_count >= 3`) so they stay retired; "
                        "if false, archive as wakeable dormant spores."
                    ),
                },
                "superseded_by": {
                    "type": "string",
                    "description": (
                        "Optional existing ACTIVE `memory_id` that replaces the retired memory ID(s) "
                        "(requires `quarantine: true`; defaults `include_clones` to true)."
                    ),
                },
                "include_clones": {
                    "type": "boolean",
                    "description": "If true, also retire active sibling `#clone` cells of the specified memory ID(s).",
                },
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_error(message: str) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _check_allowed_keys(args: Mapping[str, Any], allowed: Set[str]) -> str | None:
    extra = sorted(str(k) for k in args.keys() if k not in allowed)
    if extra:
        return f"Unexpected argument(s): {', '.join(extra)}"
    return None


def _get_env_str(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _parse_int_env(name: str, default: int | None) -> int | None:
    raw = _get_env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _resolve_server_embedder(
    provider: str,
    dim: int | None,
    store_dir: Path,
    *,
    embed_model: str | None = None,
    embed_url: str | None = None,
) -> Embedder:
    if dim is not None and (not _is_real_int(dim) or dim < 1):
        raise ValueError(f"dim must be an integer >= 1, got {dim!r}")
    resolved_dim = dim
    if resolved_dim is None:
        store = SwarmSnapshotStore(store_dir)
        if store.vault_meta_path.exists():
            try:
                meta = json.loads(store.vault_meta_path.read_text(encoding="utf-8"))
                raw_dim = int(meta.get("dim") or 0)
                resolved_dim = raw_dim if raw_dim > 0 else None
            except (OSError, ValueError, TypeError) as exc:
                raise ValueError(f"Failed to read store metadata at {store.vault_meta_path}: {exc}") from exc

    return resolve_embedder(
        provider,
        dim=resolved_dim,
        model=embed_model,
        base_url=embed_url,
        auto_load_dotenv=False,
    )


def _has_hidden_segment(rel_path: Path) -> bool:
    return any(part.startswith(".") or part in SKIPPED_DIR_NAMES for part in rel_path.parts)


def _read_regular_utf8_file(path: Path, max_bytes: int) -> str:
    """Open a resolved regular file without following symlinks and read bounded UTF-8 text."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Cannot open file safely: {exc.strerror or exc}") from exc
    owns_fd = True
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Target is not a regular file.")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds max_file_bytes limit ({st.st_size} > {max_bytes} bytes).")
        fh = os.fdopen(fd, "rb")
        owns_fd = False
        with fh:
            data = fh.read(max_bytes + 1)
    finally:
        if owns_fd:
            os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"File exceeds max_file_bytes limit (> {max_bytes} bytes).")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("File is not valid UTF-8 text.") from exc


class AHSMCPServer:
    """Stateful JSON-RPC 2.0 MCP handler over a persistent `LivingMemory` instance."""

    def __init__(
        self,
        memory: LivingMemory,
        *,
        auto_sleep_every: int = 0,
        max_pending_traces: int = 64,
        ingest_root: Path | str | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
        max_files: int = DEFAULT_MAX_FILES,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        server_version: str | None = None,
        default_tz: str | None = None,
    ) -> None:
        if not _is_real_int(auto_sleep_every) or auto_sleep_every < 0:
            raise ValueError(f"auto_sleep_every must be an int >= 0, got {auto_sleep_every!r}")
        if not _is_real_int(max_pending_traces) or max_pending_traces < 1:
            raise ValueError(f"max_pending_traces must be an int >= 1, got {max_pending_traces!r}")
        if not _is_real_int(max_file_bytes) or max_file_bytes < 1:
            raise ValueError(f"max_file_bytes must be an int >= 1, got {max_file_bytes!r}")
        if not _is_real_int(max_total_bytes) or max_total_bytes < max_file_bytes:
            raise ValueError(f"max_total_bytes must be >= max_file_bytes, got {max_total_bytes!r}")
        if not _is_real_int(max_files) or max_files < 1:
            raise ValueError(f"max_files must be an int >= 1, got {max_files!r}")
        if not _is_real_int(max_chunks) or max_chunks < 1:
            raise ValueError(f"max_chunks must be an int >= 1, got {max_chunks!r}")
        if not _is_real_int(max_line_bytes) or max_line_bytes < 1024:
            raise ValueError(f"max_line_bytes must be an int >= 1024, got {max_line_bytes!r}")

        resolved_root: Path | None = None
        if ingest_root is not None:
            raw_root = str(ingest_root).strip()
            if not raw_root:
                raise ValueError("ingest_root must be a non-empty existing directory path")
            cand = Path(raw_root).expanduser().resolve()
            if not cand.is_dir():
                raise ValueError(f"ingest_root must be an existing directory, got {cand}")
            resolved_root = cand

        if default_tz is not None:
            _resolve_timezone(default_tz)
        self.default_tz: str | None = default_tz.strip() if isinstance(default_tz, str) else None

        self.memory = memory
        self.memory.max_pending_traces = max_pending_traces
        while len(self.memory._pending_traces) > max_pending_traces:
            evicted_id, _ = self.memory._pending_traces.popitem(last=False)
            self.memory._persisted_trace_ids.discard(evicted_id)
        self.auto_sleep_every = auto_sleep_every
        self.max_pending_traces = max_pending_traces
        self.ingest_root = resolved_root
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_files = max_files
        self.max_chunks = max_chunks
        self.max_line_bytes = max_line_bytes

        if server_version is None:
            from . import __version__

            self.server_version = __version__
        else:
            self.server_version = server_version

        self._negotiated_protocol: str = SUPPORTED_PROTOCOL_VERSIONS[0]
        self._feedback_count: int = 0
        self._pending_traces: "OrderedDict[str, RecallResult]" = self.memory._pending_traces

    def _tool_ok(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        res: Dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)}],
            "isError": False,
        }
        # `structuredContent` was introduced in MCP 2025-06-18
        if self._negotiated_protocol >= "2025-06-18":
            res["structuredContent"] = payload
        return res

    def _tool_remember(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(
            args,
            {
                "content",
                "memory_id",
                "initial_energy",
                "created_at",
                "tags",
                "dedupe_threshold",
                "dedupe_exact_only",
                "dedupe_include_retired",
                "warn_similar_threshold",
                "warn_similar_include_retired",
                "warn_similar_tags",
                "warn_similar_same_tags",
                "supersede_id",
                "supersede_ids",
            },
        )
        if extra_err:
            return _tool_error(extra_err)
        content = args.get("content")
        if not isinstance(content, str) or not content.strip():
            return _tool_error("`content` must be a non-empty string.")
        memory_id = args.get("memory_id")
        if memory_id is not None:
            if not isinstance(memory_id, str) or not memory_id.strip():
                return _tool_error("`memory_id` must be a non-empty string when provided.")
            if memory_id != memory_id.strip():
                return _tool_error("`memory_id` must not have leading or trailing whitespace.")
            if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in memory_id):
                return _tool_error("`memory_id` must not contain control characters or null bytes.")
            if "#clone" in memory_id:
                return _tool_error("`memory_id` must not contain reserved delimiter '#clone'.")
        initial_energy = args.get("initial_energy", 0.85)
        if not _is_finite_number(initial_energy) or float(initial_energy) < MIN_INITIAL_ENERGY:
            return _tool_error(
                f"`initial_energy` must be a finite number in [{MIN_INITIAL_ENERGY}, {self.memory.swarm.max_energy}]."
            )

        created_at = args.get("created_at")
        if created_at is not None and not isinstance(created_at, str):
            return _tool_error("`created_at` must be a string when provided.")

        has_tags_arg = "tags" in args and args.get("tags") is not None
        raw_tags = args.get("tags")
        if raw_tags is not None and not isinstance(raw_tags, list):
            return _tool_error("`tags` must be a list of tag strings when provided.")
        norm_tags = _normalize_tags(raw_tags, field_name="tags") if raw_tags is not None else ()

        dedupe_threshold = args.get("dedupe_threshold")
        if dedupe_threshold is not None:
            if not _is_finite_number(dedupe_threshold) or not (0.0 < float(dedupe_threshold) <= 1.0):
                return _tool_error("`dedupe_threshold` must be a finite number in (0.0, 1.0].")
        dedupe_exact_only = args.get("dedupe_exact_only", False)
        if not isinstance(dedupe_exact_only, bool):
            return _tool_error("`dedupe_exact_only` must be a boolean.")
        if dedupe_exact_only and dedupe_threshold is not None:
            return _tool_error("`dedupe_exact_only: true` cannot be combined with `dedupe_threshold`.")
        dedupe_include_retired = args.get("dedupe_include_retired", False)
        if not isinstance(dedupe_include_retired, bool):
            return _tool_error("`dedupe_include_retired` must be a boolean.")
        if dedupe_include_retired and dedupe_threshold is None and not dedupe_exact_only:
            return _tool_error("`dedupe_include_retired: true` requires `dedupe_threshold` or `dedupe_exact_only: true`.")
        warn_similar_threshold = args.get("warn_similar_threshold")
        if warn_similar_threshold is not None:
            if not _is_finite_number(warn_similar_threshold) or not (0.0 < float(warn_similar_threshold) <= 1.0):
                return _tool_error("`warn_similar_threshold` must be a finite number in (0.0, 1.0].")
        warn_similar_include_retired = args.get("warn_similar_include_retired", False)
        if not isinstance(warn_similar_include_retired, bool):
            return _tool_error("`warn_similar_include_retired` must be a boolean.")
        if warn_similar_include_retired and warn_similar_threshold is None:
            return _tool_error("`warn_similar_include_retired: true` requires `warn_similar_threshold`.")
        raw_warn_tags = args.get("warn_similar_tags")
        if raw_warn_tags is not None and not isinstance(raw_warn_tags, list):
            return _tool_error("`warn_similar_tags` must be a list of tag strings when provided.")
        warn_similar_same_tags = args.get("warn_similar_same_tags", False)
        if not isinstance(warn_similar_same_tags, bool):
            return _tool_error("`warn_similar_same_tags` must be a boolean.")
        if warn_similar_same_tags and raw_warn_tags is not None:
            return _tool_error("`warn_similar_same_tags` cannot be combined with `warn_similar_tags`.")
        if warn_similar_same_tags:
            if warn_similar_threshold is None:
                return _tool_error("`warn_similar_same_tags: true` requires `warn_similar_threshold`.")
            if not norm_tags:
                return _tool_error("`warn_similar_same_tags: true` requires non-empty `tags`.")
            eff_warn_tags: tuple[str, ...] = norm_tags
        elif raw_warn_tags is not None:
            eff_warn_tags = _normalize_tags(raw_warn_tags, field_name="warn_similar_tags")
            if eff_warn_tags and warn_similar_threshold is None:
                return _tool_error("`warn_similar_tags` requires `warn_similar_threshold`.")
        else:
            eff_warn_tags = ()

        supersede_id = args.get("supersede_id")
        supersede_ids = args.get("supersede_ids")
        if supersede_id is not None and supersede_ids is not None:
            return _tool_error("`supersede_id` and `supersede_ids` are mutually exclusive.")
        has_dedupe_or_warn = (
            dedupe_threshold is not None
            or dedupe_exact_only
            or dedupe_include_retired
            or warn_similar_threshold is not None
            or warn_similar_include_retired
            or raw_warn_tags is not None
            or warn_similar_same_tags
        )
        if supersede_id is not None:
            if not isinstance(supersede_id, str) or not supersede_id.strip():
                return _tool_error("`supersede_id` must be a non-empty string when provided.")
            if has_dedupe_or_warn:
                return _tool_error(
                    "`supersede_id` cannot be combined with `dedupe_*` / `warn_similar_*` options."
                )
            try:
                sup_res = self.memory.supersede(
                    supersede_id,
                    content,
                    new_memory_id=memory_id,
                    initial_energy=float(initial_energy),
                    created_at=created_at,
                    tags=norm_tags if has_tags_arg else None,
                )
            except KeyError as exc:
                return _tool_error(exc.args[0] if exc.args else str(exc))
            return self._tool_ok(sup_res)

        if supersede_ids is not None:
            if not isinstance(supersede_ids, list) or not (1 <= len(supersede_ids) <= MAX_BATCH_IDS):
                return _tool_error(
                    f"`supersede_ids` must be a non-empty list of 1..{MAX_BATCH_IDS} memory_id strings."
                )
            for sid in supersede_ids:
                if not isinstance(sid, str) or not sid.strip():
                    return _tool_error("Every element of `supersede_ids` must be a non-empty string.")
                if sid != sid.strip():
                    return _tool_error("Elements of `supersede_ids` must not have leading or trailing whitespace.")
                if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in sid):
                    return _tool_error("Elements of `supersede_ids` must not contain control characters or null bytes.")
            if has_dedupe_or_warn:
                return _tool_error(
                    "`supersede_ids` cannot be combined with `dedupe_*` / `warn_similar_*` options."
                )
            try:
                sup_res = self.memory.supersede(
                    supersede_ids,
                    content,
                    new_memory_id=memory_id,
                    initial_energy=float(initial_energy),
                    created_at=created_at,
                    tags=norm_tags if has_tags_arg else None,
                )
            except KeyError as exc:
                return _tool_error(exc.args[0] if exc.args else str(exc))
            return self._tool_ok(sup_res)

        mid = self.memory.remember(
            content,
            memory_id=memory_id,
            initial_energy=float(initial_energy),
            created_at=created_at,
            tags=norm_tags or None,
            dedupe_threshold=None if dedupe_threshold is None else float(dedupe_threshold),
            dedupe_exact_only=dedupe_exact_only,
            dedupe_include_retired=dedupe_include_retired,
            warn_similar_threshold=None if warn_similar_threshold is None else float(warn_similar_threshold),
            warn_similar_include_retired=warn_similar_include_retired,
            warn_similar_tags=eff_warn_tags or None,
        )
        cell = self.memory.swarm.cells.get(mid)
        deduped = bool(self.memory.last_remember_deduplicated)
        resp: Dict[str, Any] = {
            "memory_id": mid,
            "deduplicated": deduped,
            "lifecycle": _cell_lifecycle(cell) if cell is not None else "active",
            "created_at": cell.created_at if cell is not None else None,
            "tags": list(cell.tags) if cell is not None else [],
            "mode": self.memory.mode,
            "status": self.memory.status(),
        }
        if deduped:
            resp["dedupe_exact"] = bool(self.memory.last_remember_dedupe_exact)
            if self.memory.last_remember_dedupe_similarity is not None:
                resp["dedupe_similarity"] = round(float(self.memory.last_remember_dedupe_similarity), 6)
            resp["dedupe_match"] = self.memory.last_remember_dedupe_match
        if warn_similar_threshold is not None:
            sim_list = list(self.memory.last_remember_similar_memories)
            resp["similar_warnings_count"] = 1 if sim_list else 0
            resp["similar_memories"] = sim_list
        return self._tool_ok(resp)

    def _tool_recall(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(
            args,
            {
                "query",
                "top_k",
                "read_only",
                "since",
                "until",
                "tz",
                "tags",
                "exclude_tags",
                "recency_weight",
                "recency_half_life_days",
            },
        )
        if extra_err:
            return _tool_error(extra_err)
        query = args.get("query")
        if not isinstance(query, str):
            return _tool_error("`query` must be a non-empty string.")
        if "\x00" in query:
            return _tool_error("`query` must not contain null bytes ('\\x00').")
        if not query.strip():
            return _tool_error("`query` must be a non-empty string.")
        top_k = args.get("top_k", 3)
        if not _is_real_int(top_k) or top_k < 1 or top_k > 20:
            return _tool_error("`top_k` must be an integer between 1 and 20.")
        read_only = args.get("read_only", False)
        if not isinstance(read_only, bool):
            return _tool_error("`read_only` must be a boolean.")
        since = args.get("since")
        if since is not None and not isinstance(since, str):
            return _tool_error("`since` must be a string when provided.")
        until = args.get("until")
        if until is not None and not isinstance(until, str):
            return _tool_error("`until` must be a string when provided.")
        tz = args.get("tz")
        if tz is not None and not isinstance(tz, str):
            return _tool_error("`tz` must be a string when provided.")
        raw_tags = args.get("tags")
        if raw_tags is not None and not isinstance(raw_tags, list):
            return _tool_error("`tags` must be a list of tag strings when provided.")
        raw_exclude_tags = args.get("exclude_tags")
        if raw_exclude_tags is not None and not isinstance(raw_exclude_tags, list):
            return _tool_error("`exclude_tags` must be a list of tag strings when provided.")
        norm_tags = _normalize_tags(raw_tags, field_name="tags") if raw_tags is not None else ()
        norm_exclude_tags = _normalize_tags(raw_exclude_tags, field_name="exclude_tags") if raw_exclude_tags is not None else ()
        raw_rw = args.get("recency_weight")
        raw_rhl = args.get("recency_half_life_days")
        norm_rw, norm_rhl = _validate_recency_params(raw_rw, raw_rhl)
        eff_tz = tz if tz is not None else self.default_tz

        result = self.memory.recall(
            query,
            top_k=top_k,
            read_only=read_only,
            since=since,
            until=until,
            tz=eff_tz,
            tags=norm_tags or None,
            exclude_tags=norm_exclude_tags or None,
            recency_weight=norm_rw,
            recency_half_life_days=norm_rhl,
        )
        recall_id: str | None = result.recall_id if (not read_only and len(result) > 0) else None

        memories = [
            {
                "memory_id": hit.memory_id,
                "origin_id": hit.origin_id,
                "content": hit.content,
                "score": round(float(hit.score), 6),
                "routing_score": round(float(hit.routing_score), 6),
                "energy": round(float(hit.energy), 6),
                "hop": hit.hop,
                "germinated_from_spore": hit.germinated_from_spore,
                "created_at": hit.created_at,
                "tags": list(hit.tags),
            }
            for hit in result
        ]
        return self._tool_ok(
            {
                "recall_id": recall_id,
                "query": query,
                "read_only": read_only,
                "since": result.since,
                "until": result.until,
                "tags": list(result.tags),
                "exclude_tags": list(result.exclude_tags),
                "count": len(memories),
                "memories": memories,
                "formatted_context": result.format_context(),
            }
        )

    def _tool_feedback(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(args, {"recall_id", "adopted_ids", "rejection_penalty", "dismiss"})
        if extra_err:
            return _tool_error(extra_err)
        recall_id = args.get("recall_id")
        if not isinstance(recall_id, str) or not recall_id.strip():
            return _tool_error("`recall_id` must be a non-empty string.")
        recall_id = recall_id.strip()

        dismiss = args.get("dismiss", False)
        if not isinstance(dismiss, bool):
            return _tool_error("`dismiss` must be a boolean.")
        if dismiss:
            if "adopted_ids" in args:
                raw_adopted = args.get("adopted_ids")
                if raw_adopted != [] and raw_adopted != {}:
                    return _tool_error("`dismiss: true` cannot be combined with non-empty or null `adopted_ids`.")
            if args.get("rejection_penalty") is not None:
                return _tool_error("`dismiss: true` cannot be combined with `rejection_penalty`.")
            if not self.memory.dismiss_trace(recall_id):
                return _tool_error(
                    f"Unknown or already-settled recall_id {recall_id!r}. "
                    "Call `recall` first (with read_only=false) to obtain a fresh `recall_id`."
                )
            return self._tool_ok(
                {
                    "recall_id": recall_id,
                    "dismissed": True,
                    "pending_recall_traces": self.memory.pending_trace_count(),
                    "status": self.memory.status(),
                }
            )

        if "adopted_ids" not in args:
            return _tool_error("`adopted_ids` is required unless `dismiss` is true.")

        result = self.memory.get_pending_trace(recall_id)
        if result is None:
            return _tool_error(
                f"Unknown or already-settled recall_id {recall_id!r}. "
                "Call `recall` first (with read_only=false) to obtain a fresh `recall_id`."
            )

        valid_trace_ids: Set[str] = set()
        for hit in result.memories:
            valid_trace_ids.add(hit.memory_id)
            valid_trace_ids.add(hit.origin_id)

        raw_adopted = args.get("adopted_ids")
        adopted: List[str] | Dict[str, float]
        if isinstance(raw_adopted, list):
            if not all(isinstance(item, str) and item.strip() for item in raw_adopted):
                return _tool_error("`adopted_ids` array elements must all be non-empty strings.")
            unknown = [item for item in raw_adopted if item not in valid_trace_ids]
            if unknown:
                return _tool_error(
                    f"`adopted_ids` contains ID(s) not present in recall {recall_id!r}: {unknown}. "
                    f"Valid IDs for this trace: {sorted(valid_trace_ids)}."
                )
            adopted = list(raw_adopted)
        elif isinstance(raw_adopted, Mapping):
            parsed: Dict[str, float] = {}
            unknown_keys: List[str] = []
            for k, v in raw_adopted.items():
                if not isinstance(k, str) or not k.strip():
                    return _tool_error("`adopted_ids` mapping keys must be non-empty strings.")
                if not _is_finite_number(v) or not (0.0 <= float(v) <= 2.0):
                    return _tool_error("`adopted_ids` mapping values must be finite numbers in [0.0, 2.0].")
                if k not in valid_trace_ids:
                    unknown_keys.append(k)
                parsed[k] = float(v)
            if unknown_keys:
                return _tool_error(
                    f"`adopted_ids` contains ID(s) not present in recall {recall_id!r}: {unknown_keys}. "
                    f"Valid IDs for this trace: {sorted(valid_trace_ids)}."
                )
            adopted = parsed
        else:
            return _tool_error("`adopted_ids` must be a list of memory_id strings or a {memory_id: weight} map.")

        penalty = args.get("rejection_penalty")
        if penalty is not None and (not _is_finite_number(penalty) or float(penalty) < 0.0):
            return _tool_error("`rejection_penalty` must be a finite number >= 0.0.")

        try:
            payouts = self.memory.feedback(
                recall_id,
                adopted=adopted,
                rejection_penalty=None if penalty is None else float(penalty),
            )
        except KeyError:
            return _tool_error(
                f"Unknown or already-settled recall_id {recall_id!r}. "
                "Call `recall` first (with read_only=false) to obtain a fresh `recall_id`."
            )

        self._feedback_count += 1
        payload: Dict[str, Any] = {
            "recall_id": recall_id,
            "settled_payouts": {k: round(float(v), 6) for k, v in payouts.items()},
            "status": self.memory.status(),
        }
        if self.auto_sleep_every > 0 and (self._feedback_count % self.auto_sleep_every == 0):
            try:
                payload["auto_sleep"] = self.memory.sleep()
            except Exception as exc:
                payload["auto_sleep_error"] = str(exc)
        return self._tool_ok(payload)

    def _tool_sleep(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(args, {"dt"})
        if extra_err:
            return _tool_error(extra_err)
        dt = args.get("dt", 1.0)
        if not _is_finite_number(dt) or not (0.0 <= float(dt) <= MAX_DT):
            return _tool_error(f"`dt` must be a finite number in [0.0, {MAX_DT}].")
        stats = self.memory.sleep(dt=float(dt))
        return self._tool_ok({"dt": float(dt), "mode": self.memory.mode, "stats": stats})

    def _tool_status(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(args, set())
        if extra_err:
            return _tool_error(extra_err)
        st = self.memory.status()
        total = st["total_cells"]
        compression_pct = round(100.0 * st["dormant_spores"] / total, 2) if total > 0 else 0.0
        known_dim = getattr(self.memory.embedder, "_dim", None)
        if known_dim is None:
            known_dim = self.memory.swarm._dim
        pending_error: str | None = None
        try:
            pending_count: int | None = self.memory.pending_trace_count()
        except ValueError as exc:
            pending_count = None
            pending_error = str(exc)
        payload: Dict[str, Any] = {
            "mode": self.memory.mode,
            "recency_weight": round(float(self.memory.swarm.recency_weight), 6),
            "recency_half_life_days": round(float(self.memory.swarm.recency_half_life_days), 6),
            "embedder": type(self.memory.embedder).__name__,
            "embed_model": getattr(self.memory.embedder, "model", None),
            "dim": known_dim,
            "store_path": str(self.memory.store.root_dir) if self.memory.store is not None else None,
            "ingest_root": str(self.ingest_root) if self.ingest_root is not None else None,
            "auto_save": self.memory.auto_save,
            "auto_sleep_every": self.auto_sleep_every,
            "pending_recall_traces": pending_count,
            "compression_pct": compression_pct,
            **st,
        }
        if pending_error is not None:
            payload["pending_traces_error"] = pending_error
        return self._tool_ok(payload)

    def _tool_ingest_file(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(args, {"path", "id_prefix", "extensions", "max_chars", "tags"})
        if extra_err:
            return _tool_error(extra_err)
        if self.ingest_root is None:
            return _tool_error(
                "`ingest_file` is disabled until `--ingest-root` (or `AHS_INGEST_ROOT`) is configured "
                "to sandbox local file access."
            )

        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return _tool_error("`path` must be a non-empty string.")
        id_prefix = args.get("id_prefix", "")
        if not isinstance(id_prefix, str):
            return _tool_error("`id_prefix` must be a string.")
        if "#clone" in id_prefix:
            return _tool_error("`id_prefix` must not contain reserved delimiter '#clone'.")
        raw_tags = args.get("tags")
        if raw_tags is not None and not isinstance(raw_tags, list):
            return _tool_error("`tags` must be a list of tag strings when provided.")
        norm_tags = _normalize_tags(raw_tags, field_name="tags") if raw_tags is not None else ()

        raw_exts = args.get("extensions", [".md", ".txt"])
        if (
            not isinstance(raw_exts, list)
            or not raw_exts
            or not all(isinstance(e, str) and len(e) >= 2 and e.startswith(".") for e in raw_exts)
        ):
            return _tool_error("`extensions` must be a non-empty list of strings starting with '.' (e.g. ['.md', '.txt']).")
        exts = tuple(e.lower() for e in raw_exts)
        max_chars = args.get("max_chars", 500)
        if not _is_real_int(max_chars) or max_chars < 64 or max_chars > 8000:
            return _tool_error("`max_chars` must be an integer between 64 and 8000.")

        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.ingest_root / candidate
        # Pre-check lexical/non-strict resolution before strict stat to avoid an outside-root existence oracle
        try:
            candidate.resolve(strict=False).relative_to(self.ingest_root)
        except (OSError, ValueError):
            return _tool_error(f"Path {raw_path!r} is outside allowed ingest_root.")
        try:
            resolved_target = candidate.resolve(strict=True)
        except OSError:
            return _tool_error(f"Path does not exist or cannot be accessed: {raw_path!r}")

        try:
            rel_target = resolved_target.relative_to(self.ingest_root)
        except ValueError:
            # Never disclose the resolved target path outside ingest_root
            return _tool_error(f"Path {raw_path!r} is outside allowed ingest_root.")

        if rel_target.parts and _has_hidden_segment(rel_target):
            return _tool_error(f"Refusing to ingest hidden or protected path: {raw_path!r}")

        resolved_files: List[tuple[Path, str]] = []
        if resolved_target.is_file():
            if resolved_target.suffix.lower() not in exts:
                return _tool_error(
                    f"File extension {resolved_target.suffix!r} is not in allowed extensions {list(exts)}."
                )
            resolved_files.append((resolved_target, resolved_target.name))
        elif resolved_target.is_dir():
            for root_str, dirs, filenames in os.walk(resolved_target, followlinks=False):
                dirs[:] = sorted(
                    d for d in dirs if not d.startswith(".") and d not in SKIPPED_DIR_NAMES
                )
                root_path = Path(root_str)
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    fpath = root_path / fname
                    if fpath.is_symlink():
                        # Resolve symlink and enforce both ingest_root and real extension
                        try:
                            rf = fpath.resolve(strict=True)
                            rrel = rf.relative_to(self.ingest_root)
                        except (OSError, ValueError):
                            continue
                        if _has_hidden_segment(rrel):
                            continue
                    else:
                        rf = fpath
                    if rf.suffix.lower() not in exts:
                        continue
                    if len(resolved_files) >= self.max_files:
                        return _tool_error(
                            f"Directory exceeds max_files limit ({self.max_files}). Narrow the target path."
                        )
                    rel_id = str(fpath.relative_to(resolved_target))
                    resolved_files.append((rf, rel_id))
        else:
            return _tool_error(f"Path is neither a regular file nor directory: {raw_path!r}")

        chunker = MarkdownChunker(max_chars=max_chars, overlap_chars=min(60, max_chars // 4))
        items: List[tuple[str, str]] = []
        total_bytes = 0
        for rf, rel_id in resolved_files:
            text = _read_regular_utf8_file(rf, self.max_file_bytes)
            total_bytes += len(text.encode("utf-8"))
            if total_bytes > self.max_total_bytes:
                return _tool_error(
                    f"Total ingested bytes exceed max_total_bytes limit ({self.max_total_bytes} bytes)."
                )
            for chunk in chunker.chunk_document(f"{id_prefix}{rel_id}", text):
                if len(items) >= self.max_chunks:
                    return _tool_error(
                        f"Ingest exceeds max_chunks limit ({self.max_chunks}). Increase `max_chars` or narrow target."
                    )
                items.append((chunk.chunk_id, chunk.content))

        if not items:
            return self._tool_ok({"ingested_chunks": 0, "files_scanned": len(resolved_files), "memory_ids": []})

        ids = self.memory.remember_many(items, tags=norm_tags or None)
        return self._tool_ok(
            {
                "ingested_chunks": len(ids),
                "files_scanned": len(resolved_files),
                "memory_ids": ids,
                "tags": list(norm_tags),
                "status": self.memory.status(),
            }
        )

    def _tool_list(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(
            args,
            {"state", "since", "until", "tz", "tags", "exclude_tags", "limit", "offset", "max_content_chars"},
        )
        if extra_err:
            return _tool_error(extra_err)
        state = args.get("state", "all")
        if not isinstance(state, str) or state.strip().lower() not in (
            "all",
            "active",
            "spores",
            "dormant",
            "quarantined",
        ):
            return _tool_error("`state` must be one of 'all', 'active', 'spores', 'dormant', 'quarantined'.")
        since = args.get("since")
        if since is not None and not isinstance(since, str):
            return _tool_error("`since` must be a string when provided.")
        until = args.get("until")
        if until is not None and not isinstance(until, str):
            return _tool_error("`until` must be a string when provided.")
        tz = args.get("tz")
        if tz is not None and not isinstance(tz, str):
            return _tool_error("`tz` must be a string when provided.")
        raw_tags = args.get("tags")
        if raw_tags is not None and not isinstance(raw_tags, list):
            return _tool_error("`tags` must be a list of tag strings when provided.")
        raw_exclude_tags = args.get("exclude_tags")
        if raw_exclude_tags is not None and not isinstance(raw_exclude_tags, list):
            return _tool_error("`exclude_tags` must be a list of tag strings when provided.")
        norm_tags = _normalize_tags(raw_tags, field_name="tags") if raw_tags is not None else ()
        norm_exclude_tags = _normalize_tags(raw_exclude_tags, field_name="exclude_tags") if raw_exclude_tags is not None else ()
        eff_tz = tz if tz is not None else self.default_tz
        limit = args.get("limit", DEFAULT_LIST_LIMIT)
        if not _is_real_int(limit) or not (1 <= limit <= MAX_LIST_LIMIT):
            return _tool_error(f"`limit` must be an integer in [1, {MAX_LIST_LIMIT}].")
        offset = args.get("offset", 0)
        if not _is_real_int(offset) or not (0 <= offset <= MAX_LIST_OFFSET):
            return _tool_error(f"`offset` must be an integer in [0, {MAX_LIST_OFFSET}].")
        max_content_chars = args.get("max_content_chars", DEFAULT_LIST_CONTENT_CHARS)
        if not _is_real_int(max_content_chars) or not (32 <= max_content_chars <= MAX_LIST_CONTENT_CHARS):
            return _tool_error(f"`max_content_chars` must be an integer in [32, {MAX_LIST_CONTENT_CHARS}].")

        norm_since, norm_until, _, _ = _parse_temporal_bounds(since, until, tz=eff_tz)
        rows = self.memory.list_memories(
            state=state,
            since=since,
            until=until,
            tz=eff_tz,
            tags=norm_tags or None,
            exclude_tags=norm_exclude_tags or None,
        )
        page = rows[offset : offset + limit]
        memories_out: List[Dict[str, Any]] = []
        for row in page:
            item = dict(row)
            raw_content = str(item.get("content", ""))
            if len(raw_content) > max_content_chars:
                item["content"] = raw_content[: max_content_chars - 3] + "..."
                item["content_truncated"] = True
            else:
                item["content_truncated"] = False
            memories_out.append(item)

        return self._tool_ok(
            {
                "mode": self.memory.mode,
                "state_filter": state.strip().lower(),
                "since": norm_since,
                "until": norm_until,
                "tags": list(norm_tags),
                "exclude_tags": list(norm_exclude_tags),
                "total_matching": len(rows),
                "offset": offset,
                "limit": limit,
                "has_more": (offset + len(memories_out)) < len(rows),
                "count": len(memories_out),
                "memories": memories_out,
            }
        )

    def _tool_retire(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        extra_err = _check_allowed_keys(args, {"memory_id", "memory_ids", "quarantine", "superseded_by", "include_clones"})
        if extra_err:
            return _tool_error(extra_err)
        single_id = args.get("memory_id")
        batch_ids = args.get("memory_ids")
        if (single_id is None and batch_ids is None) or (single_id is not None and batch_ids is not None):
            return _tool_error("Provide exactly one of `memory_id` or `memory_ids`.")

        if single_id is not None:
            if not isinstance(single_id, str) or not single_id.strip():
                return _tool_error("`memory_id` must be a non-empty string.")
            target_ids = [single_id]
        else:
            if not isinstance(batch_ids, list) or not (1 <= len(batch_ids) <= MAX_BATCH_IDS):
                return _tool_error(f"`memory_ids` must be a non-empty list of 1..{MAX_BATCH_IDS} strings.")
            target_ids = batch_ids

        for tid in target_ids:
            if not isinstance(tid, str) or not tid.strip():
                return _tool_error("Every memory ID must be a non-empty string.")
            if tid != tid.strip():
                return _tool_error("Memory IDs must not have leading or trailing whitespace.")
            if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in tid):
                return _tool_error("Memory IDs must not contain control characters or null bytes.")

        quarantine = args.get("quarantine", True)
        if not isinstance(quarantine, bool):
            return _tool_error("`quarantine` must be a boolean.")
        superseded_by = args.get("superseded_by")
        if superseded_by is not None:
            if not isinstance(superseded_by, str) or not superseded_by.strip():
                return _tool_error("`superseded_by` must be a non-empty string when provided.")
            if superseded_by != superseded_by.strip():
                return _tool_error("`superseded_by` must not have leading or trailing whitespace.")
            if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in superseded_by):
                return _tool_error("`superseded_by` must not contain control characters or null bytes.")
        include_clones = args.get("include_clones")
        if include_clones is not None and not isinstance(include_clones, bool):
            return _tool_error("`include_clones` must be a boolean when provided.")

        try:
            retired = self.memory.retire_many(
                target_ids,
                quarantine=quarantine,
                superseded_by=superseded_by,
                include_clones=include_clones,
            )
        except KeyError as exc:
            return _tool_error(exc.args[0] if exc.args else str(exc))

        return self._tool_ok(
            {
                "retired": retired,
                "count": len(retired),
                "mode": self.memory.mode,
                "status": self.memory.status(),
            }
        )

    def _handle_single_message(self, message: Any) -> Dict[str, Any] | None:
        if not isinstance(message, Mapping):
            return _jsonrpc_error(None, ERR_INVALID_REQUEST, "JSON-RPC message must be an object")

        if message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, ERR_INVALID_REQUEST, "Missing or unsupported 'jsonrpc' version (expected '2.0')")

        has_id = "id" in message
        req_id = message.get("id")
        if has_id and not (isinstance(req_id, str) or _is_real_int(req_id)):
            return _jsonrpc_error(None, ERR_INVALID_REQUEST, "JSON-RPC 'id' must be a string or integer")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id if has_id else None, ERR_INVALID_REQUEST, "Missing or invalid 'method'")

        # JSON-RPC 2.0 notifications carry no `id` and MUST NOT receive a response
        if not has_id:
            return None

        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "'params' must be an object")

        if method == "initialize":
            client_proto = params.get("protocolVersion")
            negotiated = (
                client_proto
                if isinstance(client_proto, str) and client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            self._negotiated_protocol = negotiated
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": self.server_version},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "Missing or invalid tool 'name'")
            tool_args = params.get("arguments", {})
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, Mapping):
                return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "Tool 'arguments' must be an object")

            handlers = {
                "remember": self._tool_remember,
                "recall": self._tool_recall,
                "feedback": self._tool_feedback,
                "sleep": self._tool_sleep,
                "status": self._tool_status,
                "ingest_file": self._tool_ingest_file,
                "list": self._tool_list,
                "retire": self._tool_retire,
            }
            handler = handlers.get(tool_name)
            if handler is None:
                return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, f"Unknown tool: {tool_name!r}")

            try:
                tool_res = handler(tool_args)
            except (
                ValueError,
                TypeError,
                OverflowError,
                FileNotFoundError,
                OSError,
                RuntimeError,
                ImportError,
                http.client.HTTPException,
            ) as exc:
                tool_res = _tool_error(str(exc))
            except Exception:  # pragma: no cover - defensive server boundary
                traceback.print_exc(file=sys.stderr)
                return _jsonrpc_error(req_id, ERR_INTERNAL, "Internal server error")
            return _jsonrpc_result(req_id, tool_res)

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": []})

        if method == "prompts/list":
            return _jsonrpc_result(req_id, {"prompts": []})

        return _jsonrpc_error(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method!r}")

    def handle_message(self, message: Any) -> Dict[str, Any] | List[Dict[str, Any]] | None:
        """Process a single decoded JSON-RPC 2.0 message or batch array."""
        if isinstance(message, list):
            if not message:
                return _jsonrpc_error(None, ERR_INVALID_REQUEST, "Empty JSON-RPC batch is invalid")
            responses: List[Dict[str, Any]] = []
            for item in message:
                res = self._handle_single_message(item)
                if res is not None:
                    responses.append(res)
            return responses if responses else None
        return self._handle_single_message(message)

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> int:
        """Run the newline-delimited JSON-RPC 2.0 loop over stdio until EOF."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout

        try:
            while True:
                try:
                    raw_line = in_stream.readline(self.max_line_bytes + 1)
                except UnicodeDecodeError as exc:
                    err_resp = _jsonrpc_error(None, ERR_PARSE, f"Invalid UTF-8 on stdin: {exc}")
                    out_stream.write(
                        json.dumps(err_resp, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                    out_stream.flush()
                    continue
                if not raw_line:
                    break
                if len(raw_line) > self.max_line_bytes and not raw_line.endswith("\n"):
                    # Drain remainder of oversized line
                    while True:
                        chunk = in_stream.readline(self.max_line_bytes)
                        if not chunk or chunk.endswith("\n"):
                            break
                    resp: Any = _jsonrpc_error(None, ERR_INVALID_REQUEST, "JSON-RPC line exceeds maximum size")
                else:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        decoded = json.loads(line, parse_constant=_reject_json_constant)
                    except (json.JSONDecodeError, ValueError) as exc:
                        resp = _jsonrpc_error(None, ERR_PARSE, f"Parse error: {exc}")
                    else:
                        resp = self.handle_message(decoded)

                if resp is not None:
                    # `ensure_ascii=True` prevents ASCII-locale encoding crashes AND escapes U+2028/U+2029
                    out_stream.write(
                        json.dumps(resp, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                    out_stream.flush()
        except (BrokenPipeError, KeyboardInterrupt):
            return 0
        return 0


def build_arg_parser(prog: str = "ahs-mcp") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Alluvial Holobiont Swarm (AHS) — Zero-dependency MCP stdio server",
    )
    parser.add_argument(
        "--store",
        type=str,
        default=None,
        help="Snapshot store directory (env: AHS_STORE, default: .ahs_store)",
    )
    parser.add_argument(
        "--provider",
        type=canonicalize_provider,
        default=None,
        help=(
            "Embedding provider: local, openai, gemini, ollama, openai-compat, fastembed (onnx), or hf "
            "(sentence-transformers) (env: AHS_PROVIDER, default: local)"
        ),
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=None,
        help="Optional embedding model name (env: AHS_EMBED_MODEL; e.g. bge-m3, google/embeddinggemma-300m, cl-nagoya/ruri-v3-70m)",
    )
    parser.add_argument(
        "--embed-url",
        type=str,
        default=None,
        help="Optional HTTP endpoint URL for ollama or openai-compat providers (env: AHS_EMBED_URL)",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help="Workload preset mode for new stores: agent, wiki, strict, or news (env: AHS_MODE)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Embedding dimension (env: AHS_DIM; defaults to existing store dim or provider default)",
    )
    parser.add_argument(
        "--auto-sleep-every",
        type=int,
        default=None,
        help="Automatically run sleep() every N feedback settlements; 0 disables (env: AHS_AUTO_SLEEP_EVERY)",
    )
    parser.add_argument(
        "--ingest-root",
        type=str,
        default=None,
        help="Directory boundary enabling and sandboxing `ingest_file` (env: AHS_INGEST_ROOT)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional explicit .env file to load provider API keys from (no unscoped ancestor .env walk)",
    )
    parser.add_argument(
        "--tz",
        type=str,
        default=None,
        help="Default timezone for bare/naive since/until dates (e.g. Asia/Tokyo, +09:00, UTC; env: AHS_TZ, default: UTC)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="store_true",
        help="Show program's version number and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(f"{parser.prog} {__version__}")
        return 0

    # Only load .env when explicitly requested via --env-file so untrusted repo/ancestor .env files
    # cannot hijack AHS_INGEST_ROOT, AHS_STORE, or provider settings.
    if args.env_file is not None:
        if not args.env_file.is_file():
            parser.error(f"--env-file does not exist: {args.env_file}")
        load_dotenv(args.env_file)

    try:
        if args.store is not None:
            store_str = args.store.strip()
            if not store_str:
                raise ValueError("--store must not be empty")
        else:
            store_str = _get_env_str("AHS_STORE") or ".ahs_store"
        store_dir = Path(store_str)

        env_provider_raw = _get_env_str("AHS_PROVIDER")
        if args.provider is not None:
            provider = args.provider
            try:
                env_provider = canonicalize_provider(env_provider_raw) if env_provider_raw is not None else None
            except ValueError:
                env_provider = None
            provider_switched = env_provider_raw is not None and env_provider != provider
        else:
            env_provider = canonicalize_provider(env_provider_raw) if env_provider_raw is not None else None
            provider = env_provider or "local"
            provider_switched = False
        embed_model = (
            args.embed_model
            if args.embed_model is not None
            else (None if provider_switched else _get_env_str("AHS_EMBED_MODEL"))
        )
        embed_url = (
            args.embed_url
            if args.embed_url is not None
            else (None if provider_switched else _get_env_str("AHS_EMBED_URL"))
        )
        mode = args.mode if args.mode is not None else _get_env_str("AHS_MODE")
        if mode is not None:
            mode = resolve_mode_profile(mode).name

        dim = args.dim if args.dim is not None else _parse_int_env("AHS_DIM", None)
        auto_sleep_every = (
            args.auto_sleep_every
            if args.auto_sleep_every is not None
            else (_parse_int_env("AHS_AUTO_SLEEP_EVERY", 0) or 0)
        )
        if args.ingest_root is not None:
            ingest_root_str = args.ingest_root.strip()
            if not ingest_root_str:
                raise ValueError("--ingest-root must not be empty")
            ingest_root: Path | None = Path(ingest_root_str)
        else:
            ingest_root_raw = _get_env_str("AHS_INGEST_ROOT")
            ingest_root = Path(ingest_root_raw) if ingest_root_raw is not None else None

        default_tz = args.tz if args.tz is not None else _get_env_str("AHS_TZ")
        if default_tz is not None:
            _resolve_timezone(default_tz)

        embedder = _resolve_server_embedder(
            provider,
            dim,
            store_dir,
            embed_model=embed_model,
            embed_url=embed_url,
        )
        memory = LivingMemory.open(
            store_dir,
            embedder=embedder,
            mode=mode,
            auto_save=True,
        )
        server = AHSMCPServer(
            memory,
            auto_sleep_every=auto_sleep_every,
            ingest_root=ingest_root,
            default_tz=default_tz,
        )
    except ValueError as exc:
        parser.error(str(exc))

    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
