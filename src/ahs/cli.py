"""Command-line interface (`ahs`) for agent memory loops, ingestion, querying, and sleep cycles."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import time
from typing import Dict, List, Sequence, Set
import warnings

from .embeddings import Embedder, canonicalize_provider, resolve_embedder
from .env import load_dotenv
from .llm import (
    ExtractiveCitationGenerator,
    GeminiChatGenerator,
    LLMGenerator,
    OpenAIChatGenerator,
)
from .memory import (
    DEFAULT_WARN_SIMILAR_THRESHOLD,
    LivingMemory,
    _cell_lifecycle,
    _has_meaningful_token,
    _validate_content,
    _validate_created_at,
    _validate_dedupe_threshold,
    _validate_memory_id,
    _validate_similarity_threshold,
)
from .models import (
    Vector,
    _cell_matches_tags,
    _cell_matches_temporal_bounds,
    _normalize_tags,
    _parse_temporal_bounds,
    _validate_recency_params,
)
from .pipeline import AHSRAGPipeline
from .presets import VALID_MODES, resolve_mode_profile
from .storage import SwarmSnapshotStore

_MIN_INITIAL_ENERGY = 1e-5
_MAX_DT = 1e6
_MAX_TOP_K = 20
_MAX_STDIN_BYTES = 1024 * 1024  # 1 MiB cap for piped `ahs remember`
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


class _NoOpEmbedder(Embedder):
    """Lightweight placeholder embedder for non-embedding CLI operations (`feedback`, `sleep`, `status`)."""

    def __init__(self, dim: int) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be an integer >= 1, got {dim!r}")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> List[Vector]:
        raise RuntimeError("No-op embedder cannot embed texts")


def _get_env_str(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    val = raw.strip()
    return val if val else None


def _parse_int_env(name: str) -> int | None:
    raw = _get_env_str(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _parse_float_env(name: str) -> float | None:
    raw = _get_env_str(name)
    if raw is None:
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Environment variable {name} must be a finite number, got {raw!r}")
    return val


def _parse_tag_flags(raw_values: Sequence[str] | None, *, flag_name: str = "--tag") -> tuple[str, ...]:
    """Parse repeatable or comma-separated CLI tag flags into a normalized deduplicated tuple."""
    if not raw_values:
        return ()
    tokens: List[str] = []
    for raw in raw_values:
        if not isinstance(raw, str):
            raise ValueError(f"{flag_name} expects a string value.")
        parts = raw.split(",")
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                raise ValueError(f"{flag_name} must not contain empty tags (got {raw!r}).")
            tokens.append(cleaned)
    return _normalize_tags(tokens, field_name=flag_name)


def _resolve_common_options(
    args: argparse.Namespace,
    *,
    need_provider: bool,
) -> tuple[Path, str, str | None, str | None, str | None, int | None]:
    opt_store = getattr(args, "store", None)
    opt_provider = getattr(args, "provider", None)
    opt_embed_model = getattr(args, "embed_model", None)
    opt_embed_url = getattr(args, "embed_url", None)
    opt_mode = getattr(args, "mode", None)
    opt_dim = getattr(args, "dim", None)

    if opt_store is not None:
        store_str = str(opt_store).strip()
        if not store_str:
            raise ValueError("--store must not be empty")
    else:
        store_str = _get_env_str("AHS_STORE") or ".ahs_store"
    store_dir = Path(store_str)

    mode = opt_mode if opt_mode is not None else _get_env_str("AHS_MODE")
    if mode is not None:
        mode = resolve_mode_profile(mode).name
    dim = opt_dim if opt_dim is not None else _parse_int_env("AHS_DIM")
    if dim is not None and dim < 1:
        raise ValueError(f"--dim must be >= 1, got {dim}")

    if not need_provider:
        return store_dir, "local", None, None, mode, dim

    env_provider_raw = _get_env_str("AHS_PROVIDER")
    if opt_provider is not None:
        provider = opt_provider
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
        opt_embed_model
        if opt_embed_model is not None
        else (None if provider_switched else _get_env_str("AHS_EMBED_MODEL"))
    )
    embed_url = (
        opt_embed_url
        if opt_embed_url is not None
        else (None if provider_switched else _get_env_str("AHS_EMBED_URL"))
    )

    return store_dir, provider, embed_model, embed_url, mode, dim


def _infer_store_dim(store_dir: Path, dim: int | None) -> int | None:
    if dim is not None:
        return dim
    store = SwarmSnapshotStore(store_dir)
    if store.vault_meta_path.exists():
        try:
            meta = json.loads(store.vault_meta_path.read_text(encoding="utf-8"))
            raw_dim = int(meta.get("dim") or 0)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Corrupted vault metadata at {store.vault_meta_path}: {exc}") from exc
        return raw_dim if raw_dim > 0 else None
    return None


def _build_embedder(
    provider: str,
    dim: int | None,
    store_dir: Path,
    *,
    embed_model: str | None = None,
    embed_url: str | None = None,
) -> Embedder:
    resolved_dim = _infer_store_dim(store_dir, dim)
    return resolve_embedder(
        provider,
        dim=resolved_dim,
        model=embed_model,
        base_url=embed_url,
        auto_load_dotenv=False,
    )


def _build_generator(provider: str) -> LLMGenerator:
    key = canonicalize_provider(provider)
    if key == "openai":
        return OpenAIChatGenerator()
    if key == "gemini":
        return GeminiChatGenerator()
    return ExtractiveCitationGenerator()


def _open_memory_lightweight(
    store_dir: Path,
    *,
    mode: str | None = None,
    dim: int | None = None,
    auto_save: bool = True,
) -> LivingMemory:
    """Open an existing (or fresh) store without initializing heavy local/remote embedding models.

    Safe for non-embedding operations (`feedback`, `sleep`, `status`) that operate purely on
    stored vectors and swarm state, supporting any stored dimension >= 1.
    """
    store = SwarmSnapshotStore(store_dir)
    if store.exists():
        swarm = store.load()
        stored_dim = swarm._dim or _infer_store_dim(store_dir, None) or 256
        if dim is not None and dim != stored_dim:
            raise ValueError(f"Requested --dim ({dim}) does not match stored snapshot dim ({stored_dim}).")
        if mode is not None:
            requested = resolve_mode_profile(mode).name
            if requested != swarm.mode:
                warnings.warn(
                    f"Opened existing snapshot with saved mode={swarm.mode!r}, ignoring requested mode={requested!r}.",
                    UserWarning,
                    stacklevel=2,
                )
        mem = LivingMemory(
            embedder=_NoOpEmbedder(dim=stored_dim),
            swarm=swarm,
            store=store,
            auto_save=auto_save,
        )
        mem._store_rev = store.last_loaded_rev
        return mem
    return LivingMemory(
        embedder=_NoOpEmbedder(dim=dim or 256),
        mode=mode,
        store=store,
        auto_save=auto_save,
    )


def _parse_feedback_adopted(
    adopted_tokens: Sequence[str] | None,
    weight_tokens: Sequence[str] | None,
    none_flag: bool,
    *,
    valid_trace_ids: Set[str] | None = None,
) -> List[str] | Dict[str, float]:
    has_adopted = bool(adopted_tokens)
    has_weights = bool(weight_tokens)
    if none_flag and (has_adopted or has_weights):
        raise ValueError("Cannot combine --none with --adopted or --weight.")
    if not none_flag and not has_adopted and not has_weights:
        raise ValueError("Specify --adopted <id ...>, --weight <id=weight ...>, or --none.")
    if none_flag:
        return []

    parsed_ids: List[str] = []
    if adopted_tokens:
        for raw in adopted_tokens:
            if valid_trace_ids is not None and raw in valid_trace_ids:
                parsed_ids.append(raw)
                continue
            for part in raw.split(","):
                item = part.strip()
                if not item:
                    raise ValueError("--adopted contains an empty memory ID.")
                parsed_ids.append(item)

    if not has_weights:
        return parsed_ids

    weights: Dict[str, float] = {}
    for mid in parsed_ids:
        weights[mid] = 1.0
    for raw in weight_tokens or ():
        if "=" not in raw:
            raise ValueError(f"Invalid --weight {raw!r}; expected MEMORY_ID=WEIGHT (e.g. mem_0001=0.8).")
        key, val_str = raw.rsplit("=", 1)
        mid = key.strip()
        if not mid:
            raise ValueError(f"Invalid --weight {raw!r}: memory ID must not be empty.")
        try:
            w = float(val_str.strip())
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid --weight {raw!r}: weight must be a finite number.") from exc
        if not math.isfinite(w) or not (0.0 <= w <= 2.0):
            raise ValueError(f"Invalid --weight {raw!r}: weight must be finite and in [0.0, 2.0].")
        if mid in weights and not math.isclose(weights[mid], w, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Conflicting weights specified for memory ID {mid!r} ({weights[mid]} vs {w}).")
        weights[mid] = w
    return weights


def _read_bounded_stdin(max_bytes: int = _MAX_STDIN_BYTES) -> str:
    if getattr(sys.stdin, "isatty", lambda: False)():
        raise ValueError("No memory content provided. Pass content as an argument or pipe text via stdin.")
    buf = sys.stdin.read(max_bytes + 1)
    if len(buf.encode("utf-8")) > max_bytes:
        raise ValueError(f"Stdin content exceeds maximum allowed size ({max_bytes} bytes).")
    return buf


def _dumps_json(payload: object) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--store",
        type=str,
        default=argparse.SUPPRESS,
        help="Snapshot store directory (env: AHS_STORE, default: .ahs_store)",
    )
    common.add_argument(
        "--provider",
        type=canonicalize_provider,
        default=argparse.SUPPRESS,
        help=(
            "Embedding provider: local, openai, gemini, ollama, openai-compat, fastembed (onnx), or hf "
            "(sentence-transformers) (env: AHS_PROVIDER, default: local)"
        ),
    )
    common.add_argument(
        "--embed-model",
        type=str,
        default=argparse.SUPPRESS,
        help="Optional embedding model name (env: AHS_EMBED_MODEL; e.g. bge-m3, google/embeddinggemma-300m, cl-nagoya/ruri-v3-70m)",
    )
    common.add_argument(
        "--embed-url",
        type=str,
        default=argparse.SUPPRESS,
        help="Optional HTTP endpoint URL for ollama or openai-compat providers (env: AHS_EMBED_URL)",
    )
    common.add_argument(
        "--dim",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Embedding dimension (env: AHS_DIM; defaults to existing store dim, 256 local / 1536 openai / 768 gemini, "
            "or auto-inferred from ollama / openai-compat / fastembed / hf)"
        ),
    )
    common.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=argparse.SUPPRESS,
        help="Workload preset mode for new stores: agent (default), wiki, strict, or news (env: AHS_MODE)",
    )
    common.add_argument(
        "--env-file",
        type=Path,
        default=argparse.SUPPRESS,
        help="Optional explicit .env file to load provider API keys / AHS_* settings from",
    )
    common.add_argument(
        "--tz",
        type=str,
        default=argparse.SUPPRESS,
        help="Timezone for bare/naive --since/--until dates (e.g. Asia/Tokyo, +09:00, UTC; env: AHS_TZ, default: UTC)",
    )
    common.add_argument(
        "-V",
        "--version",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Show program's version number and exit",
    )

    parser = argparse.ArgumentParser(
        prog="ahs",
        parents=[common],
        description="Alluvial Holobiont Swarm (AHS) — Self-Evolving Agent Memory & Dynamic RAG CLI",
    )

    sub = parser.add_subparsers(dest="command", required=False)

    p_remember = sub.add_parser(
        "remember",
        parents=[common],
        help="Store an atomic memory with zero write-time LLM calls (reads stdin when content is omitted or '-')",
    )
    p_remember.add_argument("content", nargs="?", default=None, help="Memory text (omit or pass '-' to read stdin)")
    p_remember.add_argument("--id", "--memory-id", dest="memory_id", type=str, default=None, help="Optional unique memory ID")
    p_remember.add_argument(
        "--energy",
        "--initial-energy",
        dest="initial_energy",
        type=float,
        default=0.85,
        help="Initial cell vitality in [1e-5, max_energy] (default: 0.85)",
    )
    p_remember.add_argument(
        "--lines",
        action="store_true",
        help="Split input by non-empty lines and batch-store each line as its own atomic memory (single model load)",
    )
    p_remember.add_argument(
        "--created-at",
        type=str,
        default=None,
        help="Optional ISO-8601 timestamp (e.g. 2026-12-31T09:00:00Z; defaults to current UTC time)",
    )
    p_remember.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Attach tag(s) to this memory (repeatable or comma-separated, normalized to lowercase; max 32)",
    )
    p_remember.add_argument(
        "--dedupe",
        action="store_true",
        help="Skip creating duplicates if an active memory matches by normalized text or cosine >= 0.95",
    )
    p_remember.add_argument(
        "--dedupe-threshold",
        type=float,
        default=None,
        help="Custom cosine similarity deduplication threshold in (0.0, 1.0] (cannot combine with --dedupe / --dedupe-exact)",
    )
    p_remember.add_argument(
        "--dedupe-exact",
        action="store_true",
        help="Skip only verbatim/whitespace-normalized exact duplicates (never drops short addenda or version bumps)",
    )
    p_remember.add_argument(
        "--dedupe-include-retired",
        action="store_true",
        help="Also deduplicate against retired/quarantined spores (prevents cron re-ingestion of superseded items; implies --dedupe 0.95 if neither --dedupe-threshold nor --dedupe-exact is set)",
    )
    p_remember.add_argument(
        "--warn-similar",
        action="store_true",
        help=f"Save non-destructively and report close existing memories with cosine >= {DEFAULT_WARN_SIMILAR_THRESHOLD}",
    )
    p_remember.add_argument(
        "--warn-similar-threshold",
        type=float,
        default=None,
        help="Custom non-destructive similar-memory warning threshold in (0.0, 1.0] (cannot combine with --warn-similar)",
    )
    p_remember.add_argument(
        "--warn-similar-include-retired",
        action="store_true",
        help=f"Also warn on similar retired/quarantined spores (implies {DEFAULT_WARN_SIMILAR_THRESHOLD} threshold if omitted)",
    )
    p_remember.add_argument(
        "--warn-similar-tag",
        dest="warn_similar_tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Restrict similar-memory warnings to existing memories carrying this tag (repeatable/comma-separated)",
    )
    p_remember.add_argument(
        "--warn-similar-same-tags",
        action="store_true",
        help="Restrict similar-memory warnings to existing memories carrying all --tag values of this write",
    )
    p_remember.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_supersede = sub.add_parser(
        "supersede",
        parents=[common],
        help="Atomically store a revised memory and retire/quarantine an outdated memory ID",
    )
    p_supersede.add_argument("old_memory_id", type=str, help="Existing memory ID to retire")
    p_supersede.add_argument("content", nargs="?", default=None, help="Replacement text (omit or '-' to read stdin)")
    p_supersede.add_argument("--id", "--memory-id", dest="memory_id", type=str, default=None, help="Optional new memory ID")
    p_supersede.add_argument(
        "--energy",
        "--initial-energy",
        dest="initial_energy",
        type=float,
        default=0.85,
        help="Initial vitality for the new memory in [1e-5, max_energy] (default: 0.85)",
    )
    p_supersede.add_argument(
        "--created-at",
        type=str,
        default=None,
        help="Optional ISO-8601 timestamp for the replacement memory (defaults to current UTC time)",
    )
    p_supersede.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Replace inherited tags with explicit tag(s) (repeatable/comma-separated; omits inheritance from old IDs)",
    )
    p_supersede.add_argument(
        "--clear-tags",
        action="store_true",
        help="Store the replacement memory with no tags instead of inheriting tags from old ID(s)",
    )
    p_supersede.add_argument(
        "--also-retire",
        dest="also_retire",
        action="append",
        type=str,
        default=None,
        metavar="OLD_ID",
        help="Additional existing memory ID to retire atomically in the same transaction (repeatable)",
    )
    p_supersede.add_argument(
        "--dormant",
        action="store_true",
        help="Archive the old memory as plain dormant SPORE (rejection_count=0) instead of quarantined",
    )
    p_supersede.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_recall = sub.add_parser(
        "recall",
        parents=[common],
        help="Retrieve complementary memories and persist a cross-process `recall_id` for `ahs feedback`",
    )
    p_recall.add_argument("query", type=str, help="Natural-language query")
    p_recall.add_argument(
        "--top-k",
        type=int,
        default=3,
        help=f"Maximum complementary hops in [1, {_MAX_TOP_K}] (default: 3)",
    )
    p_recall.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only search memories with created_at >= ISO date/datetime (bare YYYY-MM-DD uses UTC 00:00:00Z)",
    )
    p_recall.add_argument(
        "--until",
        type=str,
        default=None,
        help="Only search memories with created_at <= ISO date/datetime (bare YYYY-MM-DD uses UTC 23:59:59.999999Z)",
    )
    p_recall.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Only search memories carrying all specified tag(s) (repeatable/comma-separated)",
    )
    p_recall.add_argument(
        "--exclude-tag",
        dest="exclude_tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Exclude memories carrying any specified tag(s) (repeatable/comma-separated)",
    )
    p_recall.add_argument(
        "--recency-weight",
        type=float,
        default=None,
        help="Optional semantic-gated recency weight in [0.0, 2.0] (env: AHS_RECENCY_WEIGHT; overrides store preset)",
    )
    p_recall.add_argument(
        "--recency-half-life",
        dest="recency_half_life_days",
        type=float,
        default=None,
        help="Optional recency half-life in days > 0 (env: AHS_RECENCY_HALF_LIFE_DAYS; overrides store preset)",
    )
    p_recall.add_argument(
        "--read-only",
        action="store_true",
        help="Inspect memories without mutating swarm state or issuing a recall_id",
    )
    p_recall.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_feedback = sub.add_parser(
        "feedback",
        parents=[common],
        help="Settle post-answer credit assignment for a persisted `recall_id` (works across processes)",
    )
    p_feedback.add_argument("recall_id", type=str, help="The `recall_id` token returned by `ahs recall` or MCP `recall`")
    p_feedback.add_argument(
        "--adopted",
        nargs="+",
        action="extend",
        default=None,
        help="Memory ID(s) or origin ID(s) actually used in the answer (space- or comma-separated)",
    )
    p_feedback.add_argument(
        "--weight",
        nargs="+",
        action="extend",
        default=None,
        help="Continuous citation weights as MEMORY_ID=WEIGHT in [0.0, 2.0]",
    )
    p_feedback.add_argument(
        "--none",
        action="store_true",
        help=(
            "Explicitly reject ALL recalled candidates (applies energy penalty & 3-strike quarantine; "
            "use --dismiss to discard a trace with zero signal)"
        ),
    )
    p_feedback.add_argument(
        "--dismiss",
        action="store_true",
        help="Discard this pending recall_id with ZERO feedback signal (no reward, penalty, or strikes)",
    )
    p_feedback.add_argument(
        "--rejection-penalty",
        type=float,
        default=None,
        help="Optional override for unchosen-candidate energy penalty (>= 0.0)",
    )
    p_feedback.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_trace = sub.add_parser(
        "trace",
        parents=[common],
        help="Inspect or clear unsettled pending recall_id traces (zero feedback signal)",
    )
    trace_sub = p_trace.add_subparsers(dest="trace_command", required=True)
    p_trace_list = trace_sub.add_parser(
        "list",
        parents=[common],
        help="List all unsettled pending recall_id traces",
    )
    p_trace_list.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")
    p_trace_clear = trace_sub.add_parser(
        "clear",
        parents=[common],
        help="Discard all pending recall_id traces with ZERO feedback signal",
    )
    p_trace_clear.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_list = sub.add_parser(
        "list",
        parents=[common],
        help="List memories and their lifecycle state (active, dormant, quarantined)",
    )
    p_list.add_argument(
        "--state",
        choices=("all", "active", "spores", "dormant", "quarantined"),
        default="all",
        help="Filter by lifecycle state (default: all)",
    )
    p_list.add_argument(
        "--since",
        type=str,
        default=None,
        help="Include memories with created_at >= ISO date/datetime (bare YYYY-MM-DD uses UTC 00:00:00Z)",
    )
    p_list.add_argument(
        "--until",
        type=str,
        default=None,
        help="Include memories with created_at <= ISO date/datetime (bare YYYY-MM-DD uses UTC 23:59:59.999999Z)",
    )
    p_list.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Only list memories carrying all specified tag(s) (repeatable/comma-separated)",
    )
    p_list.add_argument(
        "--exclude-tag",
        dest="exclude_tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Exclude memories carrying any specified tag(s) (repeatable/comma-separated)",
    )
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_revive = sub.add_parser(
        "revive",
        parents=[common],
        help="Revive dormant or immune-quarantined memory ID(s) back to ACTIVE (resets energy & receptor to core_vec unless --keep-receptor)",
    )
    p_revive.add_argument("memory_ids", nargs="+", help="One or more memory IDs to revive")
    p_revive.add_argument(
        "--energy",
        "--initial-energy",
        dest="initial_energy",
        type=float,
        default=0.85,
        help="Restored cell vitality in [1e-5, max_energy] (default: 0.85; replaces pre-quarantine energy)",
    )
    p_revive.add_argument(
        "--keep-receptor",
        action="store_true",
        help="Keep existing learned receptor vector instead of resetting to immutable core_vec",
    )
    p_revive.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_retire = sub.add_parser(
        "retire",
        parents=[common],
        help="Retire memory ID(s) to SPORE (quarantined by default so duplicates/obsolete facts stay retired)",
    )
    p_retire.add_argument("memory_ids", nargs="+", help="One or more memory IDs to retire")
    p_retire.add_argument(
        "--superseded-by",
        dest="superseded_by",
        type=str,
        default=None,
        metavar="CANONICAL_ID",
        help="Link retired memory ID(s) to an already-stored ACTIVE revision (sweeps active sibling #clones)",
    )
    p_retire.add_argument(
        "--include-clones",
        action="store_true",
        help="Also retire active sibling #clone cells of the specified memory ID(s)",
    )
    p_retire.add_argument(
        "--dormant",
        action="store_true",
        help="Archive as plain dormant SPORE (rejection_count=0, still auto-wakeable) instead of quarantined",
    )
    p_retire.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_ingest = sub.add_parser(
        "ingest",
        parents=[common],
        help="Chunk and release Markdown/text files into the swarm",
    )
    p_ingest.add_argument("path", type=Path, help="File or directory to ingest")
    p_ingest.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Attach tag(s) to all ingested chunks (repeatable/comma-separated)",
    )
    p_ingest.add_argument(
        "--created-at",
        type=str,
        default=None,
        help="Optional ISO-8601 timestamp for ingested chunks",
    )

    p_ask = sub.add_parser(
        "ask",
        parents=[common],
        help="Query the swarm with credit-assigned feedback settlement",
    )
    p_ask.add_argument("question", type=str, help="Natural-language query")
    p_ask.add_argument("--top-k", type=int, default=3, help=f"Maximum complementary hops in [1, {_MAX_TOP_K}] (default: 3)")
    p_ask.add_argument(
        "--tag",
        dest="tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Only search memories carrying all specified tag(s) (repeatable/comma-separated)",
    )
    p_ask.add_argument(
        "--exclude-tag",
        dest="exclude_tags",
        action="append",
        type=str,
        default=None,
        metavar="TAG",
        help="Exclude memories carrying any specified tag(s) (repeatable/comma-separated)",
    )
    p_ask.add_argument(
        "--recency-weight",
        type=float,
        default=None,
        help="Optional semantic-gated recency weight in [0.0, 2.0] (env: AHS_RECENCY_WEIGHT; overrides store preset)",
    )
    p_ask.add_argument(
        "--recency-half-life",
        dest="recency_half_life_days",
        type=float,
        default=None,
        help="Optional recency half-life in days > 0 (env: AHS_RECENCY_HALF_LIFE_DAYS; overrides store preset)",
    )
    p_ask.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Skip credit settlement when top-1 alignment score < threshold in [0.0, 1.0]",
    )
    p_ask.add_argument(
        "--no-settle",
        action="store_true",
        help="Answer without settling credit feedback or mutating swarm state",
    )
    p_ask.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_warmup = sub.add_parser(
        "warmup",
        parents=[common],
        help="Pre-download/initialize the configured embedder and run a single probe without creating a store",
    )
    p_warmup.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")

    p_sleep = sub.add_parser(
        "sleep",
        parents=[common],
        help="Run metabolism, sporulation, immune amnesty, and sleep bypass replay",
    )
    p_sleep.add_argument("--dt", type=float, default=1.0, help="Metabolic time delta (default: 1.0)")
    p_sleep.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON (default)")

    p_status = sub.add_parser(
        "status",
        parents=[common],
        help="Display swarm health, active cells, spores, mycelial tubes, and pending recall traces",
    )
    p_status.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON (default)")

    p_mcp = sub.add_parser(
        "mcp",
        parents=[common],
        help="Run zero-dependency MCP stdio server (same as `ahs-mcp`)",
    )
    p_mcp.add_argument(
        "--auto-sleep-every",
        type=int,
        default=None,
        help="Automatically run sleep() every N feedback settlements (env: AHS_AUTO_SLEEP_EVERY)",
    )
    p_mcp.add_argument(
        "--ingest-root",
        type=str,
        default=None,
        help="Directory boundary enabling and sandboxing `ingest_file` (env: AHS_INGEST_ROOT)",
    )

    args, unknown = parser.parse_known_args(argv)
    if args.command == "supersede" and args.content is None and unknown:
        # Python 3.11 argparse eagerly binds optional positional `content` (`nargs="?"`) to None
        # when an option (e.g. `--also-retire <id>`) sits between `old_memory_id` and `content`.
        if len(unknown) == 1 and (unknown[0] == "-" or not unknown[0].startswith("-")):
            args.content = unknown[0]
            unknown = []
        elif len(unknown) == 2 and unknown[0] == "--":
            args.content = unknown[1]
            unknown = []
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if getattr(args, "version", False) and args.command != "mcp":
        from . import __version__

        print(f"ahs {__version__}")
        return 0
    if args.command is None:
        parser.error("the following arguments are required: command")
    opt_store = getattr(args, "store", None)
    opt_provider = getattr(args, "provider", None)
    opt_embed_model = getattr(args, "embed_model", None)
    opt_embed_url = getattr(args, "embed_url", None)
    opt_mode = getattr(args, "mode", None)
    opt_dim = getattr(args, "dim", None)
    opt_env_file = getattr(args, "env_file", None)
    opt_tz = getattr(args, "tz", None)

    if args.command == "mcp":
        from .mcp_server import main as mcp_main

        mcp_argv: list[str] = []
        if getattr(args, "version", False):
            mcp_argv.append("--version")
        if opt_store is not None:
            mcp_argv.append(f"--store={opt_store}")
        if opt_provider is not None:
            mcp_argv.append(f"--provider={opt_provider}")
        if opt_embed_model is not None:
            mcp_argv.append(f"--embed-model={opt_embed_model}")
        if opt_embed_url is not None:
            mcp_argv.append(f"--embed-url={opt_embed_url}")
        if opt_mode is not None:
            mcp_argv.append(f"--mode={opt_mode}")
        if opt_dim is not None:
            mcp_argv.append(f"--dim={opt_dim}")
        if args.auto_sleep_every is not None:
            mcp_argv.append(f"--auto-sleep-every={args.auto_sleep_every}")
        if args.ingest_root is not None:
            mcp_argv.append(f"--ingest-root={args.ingest_root}")
        if opt_env_file is not None:
            mcp_argv.append(f"--env-file={opt_env_file}")
        if opt_tz is not None:
            mcp_argv.append(f"--tz={opt_tz}")
        return mcp_main(mcp_argv)

    # Load explicit --env-file BEFORE resolving AHS_* env vars (never walk untrusted ancestor dirs)
    if opt_env_file is not None:
        if not opt_env_file.is_file():
            print(f"Error: --env-file does not exist: {opt_env_file}", file=sys.stderr)
            return 1
        load_dotenv(opt_env_file)

    need_provider = args.command not in {"status", "sleep", "feedback", "trace", "list", "revive", "retire"}
    try:
        store_dir, provider, embed_model, embed_url, mode, dim = _resolve_common_options(
            args,
            need_provider=need_provider,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Fast-path commands that do NOT need to initialize heavy embedding models
    if args.command == "status":
        try:
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=False)
            pending_error: str | None = None
            try:
                pending_count: int | None = mem.pending_trace_count()
            except ValueError as exc:
                pending_count = None
                pending_error = str(exc)
            payload: Dict[str, object] = {
                "mode": mem.mode,
                "recency_weight": round(float(mem.swarm.recency_weight), 6),
                "recency_half_life_days": round(float(mem.swarm.recency_half_life_days), 6),
                "store_path": str(store_dir),
                "pending_recall_traces": pending_count,
                **mem.status(),
            }
            if pending_error is not None:
                payload["pending_traces_error"] = pending_error
            rendered = _dumps_json(payload)
        except (ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(rendered)
        if not args.as_json:
            for warn_msg in payload.get("warnings", []):  # type: ignore[union-attr]
                print(f"Warning: {warn_msg}", file=sys.stderr)
        return 0

    if args.command == "warmup":
        try:
            t0 = time.perf_counter()
            embedder = _build_embedder(
                provider,
                dim,
                store_dir,
                embed_model=embed_model,
                embed_url=embed_url,
            )
            vec = embedder.embed_query("warmup")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            payload = {
                "provider": provider,
                "embedder": type(embedder).__name__,
                "model": getattr(embedder, "model", None),
                "dim": int(vec.shape[0]),
                "cache_dir": getattr(embedder, "cache_dir", None),
                "elapsed_ms": elapsed_ms,
            }
            rendered = _dumps_json(payload)
        except (TypeError, ValueError, RuntimeError, ImportError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(rendered)
        else:
            model_part = f" model={payload['model']}" if payload["model"] else ""
            cache_part = f", cache_dir={payload['cache_dir']}" if payload["cache_dir"] else ""
            print(
                f"Warmed up {payload['provider']} ({payload['embedder']}{model_part}, "
                f"dim={payload['dim']}{cache_part}) in {payload['elapsed_ms']:.2f} ms"
            )
        return 0

    if args.command == "sleep":
        if not math.isfinite(args.dt) or not (0.0 <= args.dt <= _MAX_DT):
            print(f"Error: --dt must be a finite number in [0.0, {_MAX_DT}].", file=sys.stderr)
            return 1
        try:
            store = SwarmSnapshotStore(store_dir)
            if not store.exists():
                raise FileNotFoundError(f"No AHS store found at {store_dir}")
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=True)
            stats = mem.sleep(dt=args.dt)
            rendered = _dumps_json(stats)
        except (ValueError, FileNotFoundError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(rendered)
        return 0

    if args.command == "trace":
        try:
            store = SwarmSnapshotStore(store_dir)
            if args.trace_command == "list":
                traces = store.list_pending_trace_summaries()
                payload = {"count": len(traces), "traces": traces}
                rendered = _dumps_json(payload)
                if args.as_json:
                    print(rendered)
                elif not traces:
                    print("No pending recall traces.")
                else:
                    for t in traces:
                        q_snip = " ".join(_CTRL_CHARS_RE.sub(" ", str(t["query"])).split())
                        if len(q_snip) > 64:
                            q_snip = q_snip[:61] + "..."
                        mids = (
                            ",".join(_CTRL_CHARS_RE.sub("", str(m)) for m in t["memory_ids"])
                            if t["memory_ids"]
                            else "-"
                        )
                        safe_rid = _CTRL_CHARS_RE.sub("", str(t["recall_id"]))
                        print(f"{safe_rid} | candidates=[{mids}] | query={q_snip!r}")
                return 0

            if args.trace_command == "clear":
                cleared = store.clear_pending_traces()
                payload = {"cleared": cleared, "pending_recall_traces": 0}
                rendered = _dumps_json(payload)
                if args.as_json:
                    print(rendered)
                else:
                    print(f"Cleared {cleared} pending recall trace(s) (no feedback signal applied).")
                return 0
        except (ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if args.command == "list":
        try:
            eff_tz = opt_tz if opt_tz is not None else _get_env_str("AHS_TZ")
            norm_since, norm_until, _, _ = _parse_temporal_bounds(args.since, args.until, tz=eff_tz)
            norm_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            norm_exclude_tags = _parse_tag_flags(args.exclude_tags, flag_name="--exclude-tag")
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=False)
            rows = mem.list_memories(
                state=args.state,
                since=args.since,
                until=args.until,
                tz=eff_tz,
                tags=norm_tags or None,
                exclude_tags=norm_exclude_tags or None,
            )
            payload = {
                "mode": mem.mode,
                "state_filter": args.state,
                "since": norm_since,
                "until": norm_until,
                "tags": list(norm_tags),
                "exclude_tags": list(norm_exclude_tags),
                "count": len(rows),
                "memories": rows,
            }
            rendered = _dumps_json(payload)
        except (TypeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        elif not rows:
            print(f"No memories found (state={args.state}).")
        else:
            for r in rows:
                snippet = " ".join(_CTRL_CHARS_RE.sub(" ", str(r["content"])).split())
                if len(snippet) > 84:
                    snippet = snippet[:81] + "..."
                tag = str(r["lifecycle"]).upper()
                safe_mid = _CTRL_CHARS_RE.sub("", str(r["memory_id"]))
                safe_ts = _CTRL_CHARS_RE.sub("", str(r["created_at"]))[:10] if r.get("created_at") else ""
                ts_part = f" | {safe_ts}" if safe_ts else ""
                r_tags = r.get("tags") or []
                tags_part = f" | tags={','.join(str(t) for t in r_tags)}" if r_tags else ""
                sup_by = _CTRL_CHARS_RE.sub("", str(r["superseded_by"])) if r.get("superseded_by") else ""
                sup_part = f" | -> {sup_by}" if sup_by else ""
                print(
                    f"[{tag:<11}] {safe_mid} | E={r['energy']:.3f} | "
                    f"rej={r['rejection_count']} | adopt={r['adoption_count']}{ts_part}{tags_part}{sup_part} | {snippet}"
                )
        return 0

    if args.command == "revive":
        try:
            if not math.isfinite(args.initial_energy) or args.initial_energy < _MIN_INITIAL_ENERGY:
                raise ValueError(f"--energy must be a finite number >= {_MIN_INITIAL_ENERGY}.")
            store = SwarmSnapshotStore(store_dir)
            if not store.exists():
                raise FileNotFoundError(f"No AHS store found at {store_dir}")
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=True)
            revived = mem.revive_many(
                args.memory_ids,
                initial_energy=args.initial_energy,
                reset_receptor=not args.keep_receptor,
            )
            payload = {
                "revived": revived,
                "count": len(revived),
                "status": mem.status(),
            }
            rendered = _dumps_json(payload)
        except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            print(f"Error: {msg}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            for r in revived:
                print(
                    f"Revived {r['memory_id']} ({r['previous_state']} -> {r['state']}, "
                    f"E={r['energy']:.3f}, rej={r['rejection_count']})"
                )
            st = payload["status"]
            print(
                f"Status: active={st['active_cells']} spores={st['dormant_spores']} "  # type: ignore[index]
                f"quarantined={st['quarantined_spores']} origins={st['unique_origins']}"  # type: ignore[index]
            )
        return 0

    if args.command == "retire":
        try:
            store = SwarmSnapshotStore(store_dir)
            if not store.exists():
                raise FileNotFoundError(f"No AHS store found at {store_dir}")
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=True)
            retired = mem.retire_many(
                args.memory_ids,
                quarantine=not args.dormant,
                superseded_by=args.superseded_by,
                include_clones=True if args.include_clones else None,
            )
            payload = {
                "retired": retired,
                "count": len(retired),
                "status": mem.status(),
            }
            rendered = _dumps_json(payload)
        except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            print(f"Error: {msg}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            for r in retired:
                kind = "quarantined" if r["quarantined"] else "dormant"
                sup_part = f", superseded_by={_CTRL_CHARS_RE.sub('', str(r['superseded_by']))}" if r.get("superseded_by") else ""
                print(
                    f"Retired {r['memory_id']} ({r['previous_state']} -> {r['state']} [{kind}], "
                    f"rej={r['rejection_count']}{sup_part})"
                )
            st = payload["status"]
            print(
                f"Status: active={st['active_cells']} spores={st['dormant_spores']} "  # type: ignore[index]
                f"quarantined={st['quarantined_spores']} origins={st['unique_origins']}"  # type: ignore[index]
            )
        return 0

    if args.command == "feedback":
        try:
            recall_id = args.recall_id.strip()
            if not recall_id:
                raise ValueError("recall_id must be a non-empty string.")

            if args.dismiss:
                if args.none or bool(args.adopted) or bool(args.weight) or args.rejection_penalty is not None:
                    raise ValueError("Cannot combine --dismiss with --adopted, --weight, --none, or --rejection-penalty.")
                store = SwarmSnapshotStore(store_dir)
                if not store.exists():
                    raise FileNotFoundError(f"No AHS store found at {store_dir}")
                mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=False)
                if not mem.dismiss_trace(recall_id):
                    raise KeyError(
                        f"Unknown or already-settled recall_id {recall_id!r}."
                    )
                payload = {
                    "recall_id": recall_id,
                    "dismissed": True,
                    "pending_recall_traces": mem.pending_trace_count(),
                }
                rendered = _dumps_json(payload)
                if args.as_json:
                    print(rendered)
                else:
                    print(
                        f"Dismissed {recall_id} (no feedback signal applied; "
                        f"{payload['pending_recall_traces']} pending trace(s) remaining)."
                    )
                return 0

            if args.rejection_penalty is not None and (
                not math.isfinite(args.rejection_penalty) or args.rejection_penalty < 0.0
            ):
                raise ValueError("--rejection-penalty must be a finite number >= 0.0.")
            # Pre-validate basic flag presence before touching disk (without comma-splitting raw IDs yet)
            if args.none and (bool(args.adopted) or bool(args.weight)):
                raise ValueError("Cannot combine --none with --adopted or --weight.")
            if not args.none and not args.adopted and not args.weight:
                raise ValueError("Specify --adopted <id ...>, --weight <id=weight ...>, --none, or --dismiss.")

            store = SwarmSnapshotStore(store_dir)
            if not store.exists():
                raise FileNotFoundError(f"No AHS store found at {store_dir}")
            mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=True)
            pending = mem.get_pending_trace(recall_id)
            if pending is None:
                raise KeyError(
                    f"Unknown or already-settled recall_id {recall_id!r}. "
                    "Run `ahs recall` first (without --read-only) to obtain a fresh recall_id."
                )

            valid_trace_ids: Set[str] = set()
            for hit in pending.memories:
                valid_trace_ids.add(hit.memory_id)
                valid_trace_ids.add(hit.origin_id)
            adopted = _parse_feedback_adopted(
                args.adopted,
                args.weight,
                args.none,
                valid_trace_ids=valid_trace_ids,
            )
            check_ids = list(adopted.keys()) if isinstance(adopted, dict) else list(adopted)
            unknown = [item for item in check_ids if item not in valid_trace_ids]
            if unknown:
                raise ValueError(
                    f"Adopted ID(s) not present in recall {recall_id!r}: {unknown}. "
                    f"Valid IDs for this trace: {sorted(valid_trace_ids)}."
                )

            payouts = mem.feedback(
                recall_id,
                adopted=adopted,
                rejection_penalty=args.rejection_penalty,
            )
            payload = {
                "recall_id": recall_id,
                "settled_payouts": {k: round(float(v), 6) for k, v in payouts.items()},
                "status": mem.status(),
            }
            rendered = _dumps_json(payload)
        except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            print(f"Error: {msg}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            print(f"Settled feedback for {_CTRL_CHARS_RE.sub('', str(recall_id))}:")
            for cid, p in payload["settled_payouts"].items():  # type: ignore[union-attr]
                tag = "ADOPTED" if p > 0.0 else "REJECTED"
                safe_cid = _CTRL_CHARS_RE.sub("", str(cid))
                print(f"  [{tag}] {safe_cid} | payout={p:.4f}")
            st = payload["status"]
            print(
                f"Status: active={st['active_cells']} spores={st['dormant_spores']} "  # type: ignore[index]
                f"tubes={st['mycelial_tubes']} origins={st['unique_origins']}"  # type: ignore[index]
            )
        return 0

    # Validate remember / supersede / recall arguments BEFORE initializing potentially heavy embedding models
    if args.command == "remember":
        try:
            if args.lines and args.memory_id is not None:
                raise ValueError("Cannot combine --lines with --id.")
            norm_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            if args.dedupe_exact and (args.dedupe or args.dedupe_threshold is not None):
                raise ValueError("Cannot combine --dedupe-exact with --dedupe or --dedupe-threshold.")
            if args.dedupe and args.dedupe_threshold is not None:
                raise ValueError("Cannot combine --dedupe with --dedupe-threshold.")
            if args.dedupe_exact:
                dedupe_th = None
                dedupe_exact_only = True
            elif args.dedupe_threshold is not None:
                dedupe_th = _validate_dedupe_threshold(args.dedupe_threshold)
                dedupe_exact_only = False
            elif args.dedupe or args.dedupe_include_retired:
                dedupe_th = 0.95
                dedupe_exact_only = False
            else:
                dedupe_th = None
                dedupe_exact_only = False
            if args.warn_similar_same_tags and args.warn_similar_tags:
                raise ValueError("Cannot combine --warn-similar-same-tags with --warn-similar-tag.")
            if args.warn_similar_same_tags:
                if not norm_tags:
                    raise ValueError("--warn-similar-same-tags requires at least one --tag.")
                warn_tags = norm_tags
            else:
                warn_tags = _parse_tag_flags(args.warn_similar_tags, flag_name="--warn-similar-tag")
            if args.warn_similar and args.warn_similar_threshold is not None:
                raise ValueError("Cannot combine --warn-similar with --warn-similar-threshold.")
            if args.warn_similar_threshold is not None:
                warn_th = _validate_similarity_threshold(
                    args.warn_similar_threshold,
                    field_name="--warn-similar-threshold",
                )
            elif (
                args.warn_similar
                or args.warn_similar_include_retired
                or args.warn_similar_same_tags
                or bool(warn_tags)
            ):
                warn_th = DEFAULT_WARN_SIMILAR_THRESHOLD
            else:
                warn_th = None
            if args.memory_id is not None:
                _validate_memory_id(args.memory_id)
                if "#clone" in args.memory_id:
                    raise ValueError("--id must not contain reserved delimiter '#clone'.")
            if args.created_at is not None:
                _validate_created_at(args.created_at)
            if not math.isfinite(args.initial_energy) or args.initial_energy < _MIN_INITIAL_ENERGY:
                raise ValueError(f"--energy must be a finite number >= {_MIN_INITIAL_ENERGY}.")
            content = _read_bounded_stdin() if (args.content is None or args.content == "-") else args.content
            if args.lines:
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                if not lines:
                    raise ValueError("No non-empty memory lines provided.")
                for line in lines:
                    _validate_content(line)
            else:
                lines = []
                _validate_content(content)
            embedder = _build_embedder(
                provider,
                dim,
                store_dir,
                embed_model=embed_model,
                embed_url=embed_url,
            )
            mem = LivingMemory.open(store_dir, embedder=embedder, mode=mode, auto_save=True)
            max_e = mem.swarm.max_energy
            if args.initial_energy > max_e:
                raise ValueError(f"--energy must be a finite number in [{_MIN_INITIAL_ENERGY}, {max_e}].")
            if args.lines:
                mids = mem.remember_many(
                    lines,
                    initial_energy=args.initial_energy,
                    created_at=args.created_at,
                    tags=norm_tags or None,
                    dedupe_threshold=dedupe_th,
                    dedupe_exact_only=dedupe_exact_only,
                    dedupe_include_retired=args.dedupe_include_retired,
                    warn_similar_threshold=warn_th,
                    warn_similar_include_retired=args.warn_similar_include_retired,
                    warn_similar_tags=warn_tags or None,
                )
                items_details = list(mem.last_remember_many_details)
                near_count = sum(1 for d in items_details if d["deduplicated"] and not d["dedupe_exact"])
                similar_warn_count = sum(1 for d in items_details if d.get("similar_memories"))
                payload = {
                    "memory_ids": mids,
                    "count": len(mids),
                    "deduplicated_count": mem.last_remember_deduplicated_count,
                    "near_deduplicated_count": near_count,
                    "similar_warnings_count": similar_warn_count,
                    "items": items_details,
                    "mode": mem.mode,
                    "status": mem.status(),
                }
            else:
                mid = mem.remember(
                    content,
                    memory_id=args.memory_id,
                    initial_energy=args.initial_energy,
                    created_at=args.created_at,
                    tags=norm_tags or None,
                    dedupe_threshold=dedupe_th,
                    dedupe_exact_only=dedupe_exact_only,
                    dedupe_include_retired=args.dedupe_include_retired,
                    warn_similar_threshold=warn_th,
                    warn_similar_include_retired=args.warn_similar_include_retired,
                    warn_similar_tags=warn_tags or None,
                )
                cell = mem.swarm.cells.get(mid)
                deduped = bool(mem.last_remember_deduplicated)
                sim_list = list(mem.last_remember_similar_memories)
                payload = {
                    "memory_id": mid,
                    "deduplicated": deduped,
                    "lifecycle": _cell_lifecycle(cell) if cell is not None else "active",
                    "created_at": cell.created_at if cell is not None else None,
                    "tags": list(cell.tags) if cell is not None else [],
                    "similar_warnings_count": 1 if sim_list else 0,
                    "similar_memories": sim_list,
                    "mode": mem.mode,
                    "status": mem.status(),
                }
                if deduped:
                    payload["dedupe_exact"] = bool(mem.last_remember_dedupe_exact)
                    if mem.last_remember_dedupe_similarity is not None:
                        payload["dedupe_similarity"] = round(float(mem.last_remember_dedupe_similarity), 6)
                    payload["dedupe_match"] = mem.last_remember_dedupe_match
            rendered = _dumps_json(payload)
        except (TypeError, ValueError, RuntimeError, ImportError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            st = payload["status"]
            if args.lines:
                mids_list = payload["memory_ids"]
                safe_preview_ids = [_CTRL_CHARS_RE.sub("", str(m)) for m in mids_list[:5]]  # type: ignore[index]
                preview = ", ".join(safe_preview_ids) + (", ..." if len(mids_list) > 5 else "")  # type: ignore[arg-type]
                near_cnt = int(payload.get("near_deduplicated_count", 0))  # type: ignore[arg-type]
                sim_warn_cnt = int(payload.get("similar_warnings_count", 0))  # type: ignore[arg-type]
                dedup_note = ""
                if payload["deduplicated_count"]:
                    dedup_note = f", deduplicated={payload['deduplicated_count']}"
                    if near_cnt > 0:
                        dedup_note += f", near={near_cnt}"
                if sim_warn_cnt > 0:
                    dedup_note += f", similar_warnings={sim_warn_cnt}"
                print(
                    f"Remembered {len(mids_list)} memories: {preview} "  # type: ignore[arg-type]
                    f"(active={st['active_cells']}, origins={st['unique_origins']}{dedup_note}, mode={payload['mode']})"  # type: ignore[index]
                )
                near_items = [
                    d for d in payload.get("items", [])  # type: ignore[union-attr]
                    if d.get("deduplicated") and not d.get("dedupe_exact")
                ]
                for item in near_items[:10]:
                    line_no = int(item["index"]) + 1
                    safe_mid = _CTRL_CHARS_RE.sub("", str(item["memory_id"]))
                    sim_val = item.get("dedupe_similarity")
                    sim_txt = f" cos={sim_val:.3f}" if isinstance(sim_val, (int, float)) else ""
                    lifecycle = str(item.get("lifecycle", "active"))
                    batch_txt = ", intra-batch" if item.get("intra_batch") else ""
                    if lifecycle == "active":
                        hint = f"use: ahs supersede {shlex.quote(safe_mid)}"
                    else:
                        hint = "omit --dedupe-include-retired to store new revision"
                    print(
                        f"  [line {line_no}: DEDUPLICATED near -> {safe_mid}{sim_txt}, "
                        f"lifecycle={lifecycle}{batch_txt}; {hint}]"
                    )
                if len(near_items) > 10:
                    print(
                        f"  ... and {len(near_items) - 10} more near-deduplicated line(s) (pass --json for full details)"
                    )
                sim_warn_items = [
                    d for d in payload.get("items", [])  # type: ignore[union-attr]
                    if d.get("similar_memories")
                ]
                for item in sim_warn_items[:10]:
                    line_no = int(item["index"]) + 1
                    new_mid = _CTRL_CHARS_RE.sub("", str(item["memory_id"]))
                    top_sim = item["similar_memories"][0]
                    s_mid = _CTRL_CHARS_RE.sub("", str(top_sim["memory_id"]))
                    s_cos = float(top_sim["similarity"])
                    s_life = str(top_sim.get("lifecycle", "active"))
                    batch_txt = ", intra-batch" if top_sim.get("intra_batch") else ""
                    q_mid = shlex.quote(s_mid)
                    if s_life == "active":
                        s_hint = f"consider 'ahs supersede {q_mid} ...' or 'ahs retire {q_mid}'"
                    else:
                        s_hint = "matches retired memory"
                    print(
                        f"  [line {line_no} ({new_mid}): SIMILAR -> {s_mid} cos={s_cos:.3f} "
                        f"({s_life}{batch_txt}); {s_hint}]"
                    )
                if len(sim_warn_items) > 10:
                    print(
                        f"  ... and {len(sim_warn_items) - 10} more line(s) with similar-memory warnings (pass --json for full details)"
                    )
            else:
                safe_mid = _CTRL_CHARS_RE.sub("", str(payload["memory_id"]))
                if payload["deduplicated"]:
                    if payload.get("dedupe_exact"):
                        dedup_tag = f" [DEDUPLICATED exact, lifecycle={payload['lifecycle']}]"
                    else:
                        sim_val = payload.get("dedupe_similarity")
                        sim_txt = f" cos={sim_val:.3f}" if isinstance(sim_val, (int, float)) else ""
                        if payload["lifecycle"] == "active":
                            hint = f"use: ahs supersede {shlex.quote(safe_mid)}"
                        else:
                            hint = "omit --dedupe-include-retired to store new revision"
                        dedup_tag = (
                            f" [DEDUPLICATED near{sim_txt}, lifecycle={payload['lifecycle']}; {hint}]"
                        )
                else:
                    dedup_tag = ""
                print(
                    f"Remembered {safe_mid}{dedup_tag} "
                    f"(active={st['active_cells']}, origins={st['unique_origins']}, mode={payload['mode']})"  # type: ignore[index]
                )
                for sim in payload.get("similar_memories", []):  # type: ignore[union-attr]
                    s_mid = _CTRL_CHARS_RE.sub("", str(sim["memory_id"]))
                    s_cos = float(sim["similarity"])
                    s_life = str(sim.get("lifecycle", "active"))
                    q_mid = shlex.quote(s_mid)
                    if s_life == "active":
                        print(
                            f"  [SIMILAR: {s_mid} cos={s_cos:.3f} (active); "
                            f"consider 'ahs supersede {q_mid} ...' or 'ahs retire {q_mid}']"
                        )
                    else:
                        print(f"  [SIMILAR: {s_mid} cos={s_cos:.3f} ({s_life}); matches retired memory]")
        return 0

    if args.command == "supersede":
        try:
            raw_old_ids = [args.old_memory_id, *(args.also_retire or [])]
            old_mids: List[str] = []
            seen_old: Set[str] = set()
            for raw_old in raw_old_ids:
                valid_old = _validate_memory_id(raw_old)
                if valid_old not in seen_old:
                    seen_old.add(valid_old)
                    old_mids.append(valid_old)
            if args.memory_id is not None:
                _validate_memory_id(args.memory_id)
                if "#clone" in args.memory_id:
                    raise ValueError("--id must not contain reserved delimiter '#clone'.")
                if args.memory_id in seen_old:
                    raise ValueError("--id must differ from old_memory_id; AHS origins are immutable.")
            if args.created_at is not None:
                _validate_created_at(args.created_at)
            if args.clear_tags and args.tags:
                raise ValueError("Cannot combine --clear-tags with --tag.")
            if args.clear_tags:
                sup_tags: tuple[str, ...] | None = ()
            elif args.tags:
                sup_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            else:
                sup_tags = None
            if not math.isfinite(args.initial_energy) or args.initial_energy < _MIN_INITIAL_ENERGY:
                raise ValueError(f"--energy must be a finite number >= {_MIN_INITIAL_ENERGY}.")
            content = _read_bounded_stdin() if (args.content is None or args.content == "-") else args.content
            _validate_content(content, label="Replacement content")

            store = SwarmSnapshotStore(store_dir)
            if not store.exists():
                raise FileNotFoundError(f"No AHS store found at {store_dir}")
            # Pre-check all target IDs existence / active state & explicit ID collision BEFORE loading heavy embedder
            pre_mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=False)
            missing_old = [mid for mid in old_mids if mid not in pre_mem.swarm.cells]
            if missing_old:
                if len(old_mids) == 1:
                    raise KeyError(f"Unknown memory_id {missing_old[0]!r}")
                raise KeyError(f"Unknown memory_id(s): {missing_old}")
            for mid in old_mids:
                if pre_mem.swarm.cells[mid].state.value != "ACTIVE":
                    raise ValueError(
                        f"memory_id {mid!r} is already retired ({pre_mem.swarm.cells[mid].state.value})."
                    )
            if args.initial_energy > pre_mem.swarm.max_energy:
                raise ValueError(
                    f"--energy must be a finite number in [{_MIN_INITIAL_ENERGY}, {pre_mem.swarm.max_energy}]."
                )
            if args.memory_id is not None and args.memory_id in pre_mem._known_ids():
                raise ValueError(
                    f"memory_id {args.memory_id!r} already exists; AHS memories are immutable origins "
                    "(use `ahs retire <old_id> --superseded-by <existing_id>` to link an already-stored revision)."
                )

            embedder = _build_embedder(
                provider,
                dim,
                store_dir,
                embed_model=embed_model,
                embed_url=embed_url,
            )
            mem = LivingMemory.open(store_dir, embedder=embedder, mode=mode, auto_save=True)
            max_e = mem.swarm.max_energy
            if args.initial_energy > max_e:
                raise ValueError(f"--energy must be a finite number in [{_MIN_INITIAL_ENERGY}, {max_e}].")
            target_arg: str | List[str] = old_mids[0] if len(old_mids) == 1 else old_mids
            payload = mem.supersede(
                target_arg,
                content,
                new_memory_id=args.memory_id,
                initial_energy=args.initial_energy,
                created_at=args.created_at,
                tags=sup_tags,
                quarantine_old=not args.dormant,
            )
            rendered = _dumps_json(payload)
        except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError, ImportError, OSError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            print(f"Error: {msg}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            st = payload["status"]
            old_kind = "quarantined" if payload["quarantined_old"] else "dormant"
            sup_ids = payload.get("superseded_ids", [payload["superseded_id"]])
            safe_old = ", ".join(_CTRL_CHARS_RE.sub("", str(oid)) for oid in sup_ids)  # type: ignore[union-attr]
            safe_new = _CTRL_CHARS_RE.sub("", str(payload["memory_id"]))
            print(
                f"Superseded {safe_old} ({old_kind}) -> {safe_new} "
                f"(active={st['active_cells']}, quarantined={st['quarantined_spores']}, mode={payload['mode']})"  # type: ignore[index]
            )
        return 0

    if args.command == "recall":
        try:
            if not isinstance(args.query, str) or "\x00" in args.query:
                raise ValueError("Query must not contain null bytes ('\\x00').")
            if not args.query or not args.query.strip():
                raise ValueError("Query must not be empty.")
            if args.top_k < 1 or args.top_k > _MAX_TOP_K:
                raise ValueError(f"--top-k must be between 1 and {_MAX_TOP_K}.")
            eff_tz = opt_tz if opt_tz is not None else _get_env_str("AHS_TZ")
            norm_since, norm_until, since_dt, until_dt = _parse_temporal_bounds(
                args.since,
                args.until,
                tz=eff_tz,
            )
            norm_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            norm_exclude_tags = _parse_tag_flags(args.exclude_tags, flag_name="--exclude-tag")
            raw_rw = args.recency_weight if args.recency_weight is not None else _parse_float_env("AHS_RECENCY_WEIGHT")
            raw_rhl = (
                args.recency_half_life_days
                if args.recency_half_life_days is not None
                else _parse_float_env("AHS_RECENCY_HALF_LIFE_DAYS")
            )
            norm_rw, norm_rhl = _validate_recency_params(raw_rw, raw_rhl)
            has_filter = (
                since_dt is not None
                or until_dt is not None
                or bool(norm_tags)
                or bool(norm_exclude_tags)
            )

            def _emit_empty_recall() -> int:
                empty_payload = {
                    "recall_id": None,
                    "query": args.query,
                    "read_only": args.read_only,
                    "since": norm_since,
                    "until": norm_until,
                    "tags": list(norm_tags),
                    "exclude_tags": list(norm_exclude_tags),
                    "count": 0,
                    "memories": [],
                    "formatted_context": "",
                }
                if args.as_json:
                    print(_dumps_json(empty_payload))
                else:
                    print("No memories recalled.")
                return 0

            if not _has_meaningful_token(args.query):
                return _emit_empty_recall()

            if has_filter:
                store = SwarmSnapshotStore(store_dir)
                if not store.exists():
                    return _emit_empty_recall()
                pre_mem = _open_memory_lightweight(store_dir, mode=mode, dim=dim, auto_save=False)
                if not any(
                    _cell_matches_temporal_bounds(c, since_dt, until_dt)
                    and _cell_matches_tags(c, norm_tags, norm_exclude_tags)
                    for c in pre_mem.swarm.cells.values()
                ):
                    return _emit_empty_recall()

            embedder = _build_embedder(
                provider,
                dim,
                store_dir,
                embed_model=embed_model,
                embed_url=embed_url,
            )
            mem = LivingMemory.open(store_dir, embedder=embedder, mode=mode, auto_save=True)
            result = mem.recall(
                args.query,
                top_k=args.top_k,
                read_only=args.read_only,
                since=norm_since,
                until=norm_until,
                tags=norm_tags or None,
                exclude_tags=norm_exclude_tags or None,
                recency_weight=norm_rw,
                recency_half_life_days=norm_rhl,
            )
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
            payload = {
                "recall_id": result.recall_id,
                "query": args.query,
                "read_only": args.read_only,
                "since": result.since,
                "until": result.until,
                "tags": list(result.tags),
                "exclude_tags": list(result.exclude_tags),
                "count": len(memories),
                "memories": memories,
                "formatted_context": result.format_context(),
            }
            rendered = _dumps_json(payload)
        except (TypeError, ValueError, RuntimeError, ImportError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(rendered)
        else:
            if not memories:
                print("No memories recalled.")
            else:
                for m in memories:
                    spore_tag = " [GERMINATED]" if m["germinated_from_spore"] else ""
                    safe_mid = _CTRL_CHARS_RE.sub("", str(m["memory_id"]))
                    safe_ts = _CTRL_CHARS_RE.sub("", str(m["created_at"])) if m.get("created_at") else ""
                    ts_tag = f", {safe_ts}" if safe_ts else ""
                    safe_content = _CTRL_CHARS_RE.sub(" ", str(m["content"]))
                    print(
                        f"[{safe_mid}] (score={m['score']:.3f}, energy={m['energy']:.3f}, hop={m['hop']}{ts_tag}){spore_tag}\n"
                        f"  {safe_content}"
                    )
                if result.recall_id:
                    first_id = shlex.quote(_CTRL_CHARS_RE.sub("", str(memories[0]["memory_id"])))
                    print(f"\nrecall_id: {result.recall_id}")
                    print(f"Next: ahs feedback {result.recall_id} --adopted {first_id}")
        return 0

    ingest_tags: tuple[str, ...] = ()
    ingest_created_at: str | None = None
    if args.command == "ingest":
        if not Path(args.path).exists():
            print(f"Error: Path does not exist: {args.path}", file=sys.stderr)
            return 1
        try:
            ingest_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            if args.created_at is not None:
                ingest_created_at = _validate_created_at(args.created_at)
        except (TypeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    ask_tags: tuple[str, ...] = ()
    ask_exclude_tags: tuple[str, ...] = ()
    ask_rw: float | None = None
    ask_rhl: float | None = None
    if args.command == "ask":
        if not isinstance(args.question, str) or "\x00" in args.question:
            print("Error: Question must not contain null bytes ('\\x00').", file=sys.stderr)
            return 1
        if not args.question.strip():
            print("Error: Question must not be empty.", file=sys.stderr)
            return 1
        if args.top_k < 1 or args.top_k > _MAX_TOP_K:
            print(f"Error: --top-k must be between 1 and {_MAX_TOP_K}.", file=sys.stderr)
            return 1
        if args.min_confidence is not None and (
            not math.isfinite(args.min_confidence) or not (0.0 <= args.min_confidence <= 1.0)
        ):
            print("Error: --min-confidence must be a finite number in [0.0, 1.0].", file=sys.stderr)
            return 1
        try:
            ask_tags = _parse_tag_flags(args.tags, flag_name="--tag")
            ask_exclude_tags = _parse_tag_flags(args.exclude_tags, flag_name="--exclude-tag")
            raw_ask_rw = (
                args.recency_weight if args.recency_weight is not None else _parse_float_env("AHS_RECENCY_WEIGHT")
            )
            raw_ask_rhl = (
                args.recency_half_life_days
                if args.recency_half_life_days is not None
                else _parse_float_env("AHS_RECENCY_HALF_LIFE_DAYS")
            )
            ask_rw, ask_rhl = _validate_recency_params(raw_ask_rw, raw_ask_rhl)
        except (TypeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    try:
        embedder = _build_embedder(
            provider,
            dim,
            store_dir,
            embed_model=embed_model,
            embed_url=embed_url,
        )
        generator = _build_generator(provider)
        pipeline = AHSRAGPipeline.open_or_create(
            store_dir,
            embedder=embedder,
            generator=generator,
            mode=mode,
        )
        if args.command == "ingest":
            created = pipeline.ingest_path(
                args.path,
                created_at=ingest_created_at,
                tags=ingest_tags or None,
            )
            st = pipeline.status()
            print(f"Ingested {len(created)} chunks into {store_dir}")
            print(_dumps_json(st))
            return 0

        if args.command == "ask":
            resp = pipeline.ask(
                args.question,
                top_k=args.top_k,
                settle_credit=not args.no_settle,
                min_confidence=args.min_confidence,
                tags=ask_tags or None,
                exclude_tags=ask_exclude_tags or None,
                recency_weight=ask_rw,
                recency_half_life_days=ask_rhl,
            )
            if args.as_json:
                ask_payload = {
                    "question": resp.question,
                    "answer": resp.answer,
                    "top_score": round(float(resp.top_score), 6),
                    "settled": bool(resp.settled),
                    "settlement_skipped_reason": resp.settlement_skipped_reason,
                    "citations": {k: round(float(v), 6) for k, v in resp.citations.items()},
                    "settled_payouts": {k: round(float(v), 6) for k, v in resp.settled_payouts.items()},
                    "germinated_ids": list(resp.germinated_ids),
                    "candidates": [
                        {
                            "memory_id": cell.cell_id,
                            "origin_id": cell.origin_id or cell.cell_id,
                            "energy": round(float(cell.energy), 6),
                            "citation": round(float(resp.citations.get(cell.cell_id, 0.0)), 6),
                            "payout": round(float(resp.settled_payouts.get(cell.cell_id, 0.0)), 6),
                            "tags": list(cell.tags),
                            "content": cell.content,
                        }
                        for cell in resp.candidate_cells
                    ],
                }
                print(_dumps_json(ask_payload))
                return 0
            print("=== Answer ===")
            print(resp.answer)
            print("\n=== Swarm Credit Settlement ===")
            if not resp.settled:
                print(
                    f"  [SKIPPED] Credit settlement skipped: {resp.settlement_skipped_reason} "
                    f"(top_score={resp.top_score:.3f}; swarm state unchanged)"
                )
                for cell in resp.candidate_cells:
                    w = resp.citations.get(cell.cell_id, 0.0)
                    safe_cid = _CTRL_CHARS_RE.sub("", str(cell.cell_id))
                    print(f"  [UNSETTLED] {safe_cid} | cite={w:.2f} | energy={cell.energy:.3f}")
            else:
                for cell in resp.candidate_cells:
                    w = resp.citations.get(cell.cell_id, 0.0)
                    p = resp.settled_payouts.get(cell.cell_id, 0.0)
                    tag = "ADOPTED" if w > 0.05 else "REJECTED (Free-Rider Penalty)"
                    safe_cid = _CTRL_CHARS_RE.sub("", str(cell.cell_id))
                    print(f"  [{tag}] {safe_cid} | cite={w:.2f} | payout={p:.3f} | energy={cell.energy:.3f}")
            if resp.germinated_ids:
                safe_germ = [_CTRL_CHARS_RE.sub("", str(gid)) for gid in resp.germinated_ids]
                print(f"\nSuperbloom germinated spores: {safe_germ}")
            return 0
    except (TypeError, ValueError, FileNotFoundError, RuntimeError, ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
