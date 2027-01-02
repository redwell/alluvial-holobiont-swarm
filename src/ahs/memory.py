"""High-level Agent Long-Term Memory facade (`LivingMemory` / `AgentMemory`).

Provides a 5-line Python API over `AlluvialHolobiontSwarm` and `SwarmSnapshotStore`:
    remember() -> recall() -> feedback() -> sleep() -> save() / load()
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import secrets
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Set, Tuple
import warnings

import numpy as np

from .embeddings import Embedder, resolve_embedder
from .index import SporeIndex
from .models import (
    CellState,
    MAX_TAGS_PER_CELL,
    QueryHopProposal,
    QueryPulse,
    QueryTrace,
    _ISO_DATE_OR_DATETIME_RE,
    _cell_matches_tags,
    _cell_matches_temporal_bounds,
    _has_control_chars,
    _normalize_tags,
    _parse_iso_timestamp,
    _parse_temporal_bounds,
    _resolve_timezone,
    _validate_iso_timestamp,
    _validate_recency_params,
)
from .pipeline import _default_swarm_for_embedder
from .presets import MemoryMode, has_inprocess_threadpool, resolve_mode_profile
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm


def _resolve_embedder(
    embedder: Embedder | str | None,
    *,
    dim: int | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Embedder:
    """Resolve an embedder instance or provider shorthand into an `Embedder`."""
    return resolve_embedder(embedder, dim=dim, model=model, base_url=base_url)


@dataclass(frozen=True)
class MemoryHit:
    """A single recalled memory cell with routing telemetry."""

    memory_id: str
    origin_id: str
    content: str
    score: float
    energy: float
    hop: int
    germinated_from_spore: bool = False
    created_at: str | None = None
    tags: Tuple[str, ...] = ()
    routing_score: float = 0.0


_MIN_INITIAL_ENERGY: float = 1e-5
DEFAULT_WARN_SIMILAR_THRESHOLD: float = 0.78
PENDING_TRACE_WARNING_THRESHOLD: int = 20
_DEFAULT_WARN_SIMILAR_TOP_K: int = 3
_MAX_WARN_SIMILAR_TOP_K: int = 50
_SIMILAR_PREVIEW_CHARS: int = 120
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def _has_meaningful_token(text: str) -> bool:
    """Return True if `text` contains at least one Unicode letter or digit."""
    return any(ch.isalnum() for ch in text)


def _validate_content(content: object, *, label: str = "Memory content") -> str:
    if not isinstance(content, str):
        raise TypeError(f"{label} must be a str, got {type(content).__name__}")
    if "\x00" in content:
        raise ValueError(f"{label} must not contain null bytes ('\\x00')")
    if not content or not content.strip():
        raise ValueError(f"{label} must not be empty")
    if not _has_meaningful_token(content):
        raise ValueError(
            f"{label} must contain at least one letter or digit (punctuation/symbol-only memories are rejected)"
        )
    return content


def _validate_created_at(created_at: object | None) -> str:
    if created_at is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not isinstance(created_at, str):
        raise TypeError(f"created_at must be a str or None, got {type(created_at).__name__}")
    return _validate_iso_timestamp(created_at, field_name="created_at")


def _validate_similarity_threshold(value: object | None, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number in (0.0, 1.0], got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} is out of range: {value!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"{field_name} must be finite and in (0.0, 1.0], got {value!r}")
    return val


def _validate_dedupe_threshold(dedupe_threshold: object | None) -> float | None:
    return _validate_similarity_threshold(dedupe_threshold, field_name="dedupe_threshold")


def _validate_warn_similar_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= _MAX_WARN_SIMILAR_TOP_K):
        raise ValueError(f"warn_similar_top_k must be an int in [1, {_MAX_WARN_SIMILAR_TOP_K}], got {top_k!r}")
    return top_k


def _format_content_preview(text: str, max_chars: int = _SIMILAR_PREVIEW_CHARS) -> str:
    collapsed = " ".join(_CTRL_CHARS_RE.sub(" ", text).split())
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3] + "..."
    return collapsed


def _format_pending_trace_warning(count: int, max_traces: int) -> str:
    return (
        f"{count} unsettled pending recall traces accumulated "
        f"(warning threshold: {PENDING_TRACE_WARNING_THRESHOLD}, FIFO cap: {max_traces}). "
        "Settle used recalls with 'ahs feedback <recall_id> --adopted <id>', discard single probes with "
        "'ahs feedback <recall_id> --dismiss', or clear all with 'ahs trace clear' "
        "(use '--read-only' for test probes; never loop '--none' for cleanup)."
    )


def _prepare_unit_vector(raw_vec: object, expected_dim: int | None) -> np.ndarray:
    """Coerce an embedding vector to a finite, unit-normalized 1D float32 array and verify dimension."""
    arr = np.asarray(raw_vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D embedding vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains non-finite values (NaN or Inf)")
    if expected_dim is not None and int(arr.shape[0]) != expected_dim:
        raise ValueError(f"Embedding vector dim ({arr.shape[0]}) does not match swarm dim ({expected_dim})")
    n = float(np.linalg.norm(arr.astype(np.float64, copy=False)))
    if n < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / n).astype(np.float32, copy=False)


def _validate_memory_id(memory_id: object) -> str:
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValueError("memory_id must be a non-empty string")
    if memory_id != memory_id.strip():
        raise ValueError("memory_id must not have leading or trailing whitespace")
    if _has_control_chars(memory_id):
        raise ValueError("memory_id must not contain control characters or null bytes")
    return memory_id


def _validate_new_memory_id(memory_id: object) -> str:
    mid = _validate_memory_id(memory_id)
    if "#clone" in mid:
        raise ValueError("memory_id must not contain reserved delimiter '#clone'")
    return mid


def _cell_lifecycle(cell: Any) -> str:
    if cell.state == CellState.ACTIVE:
        return "active"
    return "quarantined" if cell.rejection_count >= 2 else "dormant"


@dataclass
class RecallResult:
    """Result returned by `LivingMemory.recall()`, carrying the trace for credit settlement."""

    query: str
    memories: List[MemoryHit]
    trace: QueryTrace
    read_only: bool = False
    recall_id: str | None = None
    since: str | None = None
    until: str | None = None
    tags: Tuple[str, ...] = ()
    exclude_tags: Tuple[str, ...] = ()
    _persisted: bool = field(default=False, repr=False, compare=False)
    _dismissed: bool = field(default=False, repr=False, compare=False)

    @property
    def ids(self) -> List[str]:
        return [m.memory_id for m in self.memories]

    @property
    def origin_ids(self) -> List[str]:
        return [m.origin_id for m in self.memories]

    @property
    def contents(self) -> List[str]:
        return [m.content for m in self.memories]

    @property
    def germinated_ids(self) -> List[str]:
        return [m.memory_id for m in self.memories if m.germinated_from_spore]

    def format_context(self) -> str:
        """Render recalled memories as clean citation-ready prompt context."""
        if not self.memories:
            return ""
        return "\n\n".join(f"[{m.memory_id}] {m.content}" for m in self.memories)

    def __len__(self) -> int:
        return len(self.memories)

    def __iter__(self) -> Iterator[MemoryHit]:
        return iter(self.memories)


class LivingMemory:
    """Self-evolving, zero-write-LLM long-term memory for AI agents.

    Example:
        >>> from ahs import LivingMemory
        >>> mem = LivingMemory()
        >>> mem.remember("API v1 rate limit is 60 req/min.", memory_id="rate_v1")
        'rate_v1'
        >>> mem.remember("API v2 rate limit is 300 req/min.", memory_id="rate_v2")
        'rate_v2'
        >>> hits = mem.recall("What is the current API rate limit?")
        >>> mem.feedback(hits, adopted=["rate_v2"])
        >>> mem.sleep()
    """

    def __init__(
        self,
        *,
        embedder: Embedder | str | None = None,
        embed_model: str | None = None,
        embed_url: str | None = None,
        mode: MemoryMode | str | None = None,
        swarm: AlluvialHolobiontSwarm | None = None,
        spore_index: SporeIndex | None = None,
        store: SwarmSnapshotStore | str | Path | None = None,
        auto_save: bool = False,
        dim: int | None = None,
        max_pending_traces: int = 64,
    ) -> None:
        if swarm is not None and mode is not None:
            raise ValueError("Cannot specify both 'swarm' and 'mode'")
        if swarm is not None and spore_index is not None:
            raise ValueError("Cannot specify both 'swarm' and 'spore_index'; pass spore_index to AlluvialHolobiontSwarm")
        if isinstance(max_pending_traces, bool) or not isinstance(max_pending_traces, int) or max_pending_traces < 1:
            raise ValueError(f"max_pending_traces must be an int >= 1, got {max_pending_traces!r}")
        self.embedder: Embedder = _resolve_embedder(
            embedder,
            dim=dim,
            model=embed_model,
            base_url=embed_url,
        )
        if swarm is not None:
            self.swarm: AlluvialHolobiontSwarm = swarm
            self._mode_profile = resolve_mode_profile(getattr(swarm, "mode", "agent"))
        else:
            self._mode_profile = resolve_mode_profile(mode)
            self.swarm = _default_swarm_for_embedder(
                self.embedder,
                mode=self._mode_profile.name,
                spore_index=spore_index,
            )
        self.swarm._avoid_blas_threads = has_inprocess_threadpool(self.embedder)
        if self.swarm._dim is not None:
            if hasattr(self.embedder, "_dim"):
                known_dim = getattr(self.embedder, "_dim")
                if known_dim is None:
                    setattr(self.embedder, "_dim", self.swarm._dim)
                elif int(known_dim) != self.swarm._dim:
                    raise ValueError(
                        f"Embedder dim ({known_dim}) does not match swarm dim ({self.swarm._dim})"
                    )
            elif self.embedder.dim != self.swarm._dim:
                raise ValueError(
                    f"Embedder dim ({self.embedder.dim}) does not match swarm dim ({self.swarm._dim})"
                )
        if isinstance(store, (str, Path)):
            self.store: SwarmSnapshotStore | None = SwarmSnapshotStore(store)
        else:
            self.store = store
        self.auto_save: bool = auto_save
        self.max_pending_traces: int = max_pending_traces
        self._id_seq: int = len(self.swarm.cells)
        self._pending_traces: "OrderedDict[str, RecallResult]" = OrderedDict()
        self._persisted_trace_ids: Set[str] = set()
        self._deferred_settled_trace_ids: Set[str] = set()
        self._store_rev: int | None = None
        self.last_remember_deduplicated: bool = False
        self.last_remember_dedupe_exact: bool = False
        self.last_remember_dedupe_similarity: float | None = None
        self.last_remember_dedupe_match: Dict[str, Any] | None = None
        self.last_remember_similar_memories: List[Dict[str, Any]] = []
        self.last_remember_deduplicated_count: int = 0
        self.last_remember_many_details: List[Dict[str, Any]] = []

    @property
    def mode(self) -> str:
        """Active workload preset mode ('agent', 'wiki', 'strict', or 'news')."""
        return getattr(self.swarm, "mode", self._mode_profile.name)

    def _known_ids_unlocked(self) -> Set[str]:
        known: Set[str] = set(self.swarm.cells.keys())
        for c in self.swarm.cells.values():
            if c.origin_id:
                known.add(c.origin_id)
        if self.store is not None and self.store.vault_meta_path.exists():
            vault_meta = json.loads(self.store.vault_meta_path.read_text(encoding="utf-8"))
            known.update(str(k) for k in vault_meta.get("origins", {}).keys())
        return known

    def _known_ids(self) -> Set[str]:
        return self._known_ids_unlocked()

    def _sync_from_store_unlocked(self) -> bool:
        """Reload `self.swarm` from disk if another process advanced `state_rev`."""
        if not self._store_supports_pending_traces():
            return False
        assert isinstance(self.store, SwarmSnapshotStore)
        if not self.store.exists():
            return False
        disk_rev = self.store._read_state_rev_unlocked()
        if self._store_rev is not None and disk_rev == self._store_rev:
            return False
        self._reload_from_store_unlocked()
        return True

    def _reload_from_store_unlocked(self) -> None:
        """Unconditionally reload `self.swarm` from disk (caller holds store lock)."""
        assert isinstance(self.store, SwarmSnapshotStore)
        fresh = self.store._load_unlocked(spore_index=self.swarm._spore_index_backend)
        fresh._avoid_blas_threads = has_inprocess_threadpool(self.embedder)
        self.swarm = fresh
        self._mode_profile = resolve_mode_profile(fresh.mode)
        self._store_rev = self.store.last_loaded_rev
        self._id_seq = max(self._id_seq, len(self.swarm.cells))
        # Evict cached persisted traces whose proposals point at pre-reload KnowledgeCell instances
        for rid in list(self._pending_traces.keys()):
            if rid in self._persisted_trace_ids:
                self._pending_traces.pop(rid, None)
                self._persisted_trace_ids.discard(rid)

    def _safe_rollback_from_store_unlocked(self) -> None:
        """Best-effort reload on save failure without masking the original exception."""
        if not self._store_supports_pending_traces():
            return
        assert isinstance(self.store, SwarmSnapshotStore)
        if not self.store.exists():
            return
        try:
            self._reload_from_store_unlocked()
        except Exception:
            pass

    def _rebind_trace_to_live_swarm(self, trace: QueryTrace) -> QueryTrace:
        """Ensure every proposal's `cell` points at the current `self.swarm.cells[cell_id]`."""
        rebound: List[QueryHopProposal] = []
        for p in trace.proposals:
            live = self.swarm.cells.get(p.cell.cell_id)
            if live is None:
                raise ValueError(f"Trace references unknown cell {p.cell.cell_id!r}")
            rebound.append(
                QueryHopProposal(
                    cell=live,
                    hop_query=p.hop_query,
                    pre_receptor=p.pre_receptor,
                    cos_align=p.cos_align,
                    proposed_payout=p.proposed_payout,
                    germinated_from_spore=p.germinated_from_spore,
                    routing_score=p.routing_score,
                )
            )
        rebound_allowed = trace.allowed_cell_ids
        if trace.since is not None or trace.until is not None or trace.tags or trace.exclude_tags:
            since_dt = None
            until_dt = None
            if trace.since is not None or trace.until is not None:
                _, _, since_dt, until_dt = _parse_temporal_bounds(trace.since, trace.until)
            rebound_allowed = frozenset(
                cid
                for cid, c in self.swarm.cells.items()
                if _cell_matches_temporal_bounds(c, since_dt, until_dt)
                and _cell_matches_tags(c, trace.tags, trace.exclude_tags)
            )
        return QueryTrace(
            initial_pulse=trace.initial_pulse,
            proposals=rebound,
            read_only=trace.read_only,
            settled=trace.settled,
            hops_executed=trace.hops_executed,
            spore_bank_scans=trace.spore_bank_scans,
            allowed_cell_ids=rebound_allowed,
            since=trace.since,
            until=trace.until,
            tags=trace.tags,
            exclude_tags=trace.exclude_tags,
        )

    def _next_memory_id(self, reserved: Set[str]) -> str:
        seq = self._id_seq
        while True:
            seq += 1
            candidate = f"mem_{seq:04d}"
            if candidate not in reserved:
                self._id_seq = seq
                return candidate

    def _maybe_persist(self, *, full: bool, auto_save: bool | None) -> None:
        should_save = self.auto_save if auto_save is None else auto_save
        if not should_save or self.store is None:
            return
        if full or not self.store.exists():
            self.store.save(self.swarm)
        else:
            self.store.save_state_only(self.swarm)

    def _build_dedupe_index(
        self,
        *,
        include_retired: bool = False,
    ) -> Tuple[Dict[str, List[str]], List[str], np.ndarray]:
        """Build an O(1) normalized-text map and contiguous core matrix over candidate cells."""
        self.swarm._ensure_cache()
        norm_map: Dict[str, List[str]] = {}
        ids: List[str] = []
        if not include_retired:
            for c in self.swarm._active_cells:
                norm_key = " ".join(c.content.split())
                norm_map.setdefault(norm_key, []).append(c.cell_id)
                ids.append(c.cell_id)
            return norm_map, ids, self.swarm._active_cores

        # Include ACTIVE first (so exact ties prefer active over retired), then SPORE cells
        all_cells = list(self.swarm._active_cells) + list(self.swarm._spore_cells)
        for c in all_cells:
            norm_key = " ".join(c.content.split())
            norm_map.setdefault(norm_key, []).append(c.cell_id)
            ids.append(c.cell_id)
        if not all_cells:
            dim = self.swarm._dim or 0
            return norm_map, ids, np.empty((0, dim), dtype=np.float32)
        if self.swarm._spore_cores.shape[0] == 0:
            return norm_map, ids, self.swarm._active_cores
        if self.swarm._active_cores.shape[0] == 0:
            return norm_map, ids, self.swarm._spore_cores
        return norm_map, ids, np.vstack([self.swarm._active_cores, self.swarm._spore_cores])

    def _pick_canonical_exact_id(self, bucket: Sequence[str]) -> str:
        """Select representative exact-match ID: ACTIVE canonical > ACTIVE > SPORE canonical > first."""
        best_cid = bucket[0]
        best_key: Tuple[int, int] = (2, 2)
        for cid in bucket:
            cell = self.swarm.cells.get(cid)
            if cell is None:
                continue
            oid = cell.origin_id or cid
            key = (0 if cell.state == CellState.ACTIVE else 1, 0 if cid == oid else 1)
            if key < best_key:
                best_key = key
                best_cid = cid
                if key == (0, 0):
                    break
        return best_cid

    @staticmethod
    def _build_dedupe_match(
        cell: Any,
        *,
        similarity: float,
        exact: bool,
        intra_batch: bool | None = None,
    ) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "memory_id": cell.cell_id,
            "origin_id": cell.origin_id or cell.cell_id,
            "similarity": round(float(similarity), 6),
            "exact": bool(exact),
            "lifecycle": _cell_lifecycle(cell),
            "created_at": cell.created_at,
            "tags": list(cell.tags),
            "superseded_by": cell.superseded_by,
            "content_length": len(cell.content),
            "content_preview": _format_content_preview(cell.content),
        }
        if intra_batch is not None:
            rec["intra_batch"] = bool(intra_batch)
        return rec

    def _find_duplicate_cell(
        self,
        content: str,
        unit_vec: np.ndarray,
        threshold: float | None,
        *,
        exact_only: bool = False,
        include_retired: bool = False,
        dedupe_index: Tuple[Dict[str, List[str]], List[str], np.ndarray] | None = None,
    ) -> Tuple[str, bool, float] | None:
        """Find an existing cell matching by exact normalized text or (unless `exact_only`) core cosine >= threshold."""
        norm_map, cand_ids, cand_cores = (
            self._build_dedupe_index(include_retired=include_retired)
            if dedupe_index is None
            else dedupe_index
        )
        norm_text = " ".join(content.split())
        exact_bucket = norm_map.get(norm_text)
        if exact_bucket:
            return self._pick_canonical_exact_id(exact_bucket), True, 1.0
        if exact_only or threshold is None or not cand_ids or cand_cores.shape[0] == 0:
            return None
        sims = self.swarm._matvec(cand_cores, unit_vec)
        best_idx = int(np.argmax(sims))
        best_sim = min(1.0, max(-1.0, float(sims[best_idx])))
        if best_sim >= threshold:
            return cand_ids[best_idx], False, best_sim
        return None

    def _rank_similar_hits(
        self,
        raw_hits: Sequence[Tuple[str, float, bool]],
        *,
        top_k: int,
        include_intra_batch_field: bool = False,
        required_tags: Tuple[str, ...] = (),
    ) -> List[Dict[str, Any]]:
        """Deduplicate sibling `#clone` hits by origin_id and return top-k advisory records."""
        if not raw_hits:
            return []
        by_origin: Dict[str, Tuple[Tuple[int, int, float, str], Dict[str, Any]]] = {}
        for cid, sim_raw, is_intra in raw_hits:
            cell = self.swarm.cells.get(cid)
            if cell is None:
                continue
            if required_tags and not _cell_matches_tags(cell, required_tags, ()):
                continue
            sim = min(1.0, max(-1.0, float(sim_raw)))
            oid = cell.origin_id or cell.cell_id
            lifecycle = _cell_lifecycle(cell)
            # Representative preference within an origin: ACTIVE > SPORE, canonical ID > #cloneN, higher sim, lex ID
            rep_key = (
                0 if lifecycle == "active" else 1,
                0 if cell.cell_id == oid else 1,
                -sim,
                cell.cell_id,
            )
            record: Dict[str, Any] = {
                "memory_id": cell.cell_id,
                "similarity": round(sim, 6),
                "lifecycle": lifecycle,
                "created_at": cell.created_at,
                "tags": list(cell.tags),
                "superseded_by": cell.superseded_by,
                "content_preview": _format_content_preview(cell.content),
            }
            if include_intra_batch_field:
                record["intra_batch"] = bool(is_intra)
            prev = by_origin.get(oid)
            if prev is None or rep_key < prev[0]:
                by_origin[oid] = (rep_key, record)
        ordered = sorted(
            (rec for _, rec in by_origin.values()),
            key=lambda r: (-float(r["similarity"]), 0 if r["lifecycle"] == "active" else 1, str(r["memory_id"])),
        )
        return ordered[:top_k]

    def _find_similar_cells(
        self,
        unit_vec: np.ndarray,
        threshold: float,
        *,
        content: str | None = None,
        top_k: int = _DEFAULT_WARN_SIMILAR_TOP_K,
        include_retired: bool = False,
        required_tags: Tuple[str, ...] = (),
        dedupe_index: Tuple[Dict[str, List[str]], List[str], np.ndarray] | None = None,
    ) -> List[Dict[str, Any]]:
        """Find top-k existing cells with exact normalized text or core cosine >= threshold (non-destructive advisory)."""
        norm_map, cand_ids, cand_cores = (
            self._build_dedupe_index(include_retired=include_retired)
            if dedupe_index is None
            else dedupe_index
        )
        raw_hits: List[Tuple[str, float, bool]] = []
        exact_ids: Set[str] = set()
        if content is not None:
            norm_text = " ".join(content.split())
            for exact_hit in norm_map.get(norm_text, ()):
                raw_hits.append((exact_hit, 1.0, False))
                exact_ids.add(exact_hit)
        if cand_ids and cand_cores.shape[0] > 0:
            sims = self.swarm._matvec(cand_cores, unit_vec)
            hit_idxs = np.flatnonzero(sims >= threshold)
            for i in hit_idxs:
                cid = cand_ids[int(i)]
                if cid not in exact_ids:
                    raw_hits.append((cid, float(sims[int(i)]), False))
        if not raw_hits:
            return []
        return self._rank_similar_hits(
            raw_hits,
            top_k=top_k,
            include_intra_batch_field=False,
            required_tags=required_tags,
        )

    def remember(
        self,
        content: str,
        *,
        memory_id: str | None = None,
        initial_energy: float = 0.85,
        created_at: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        dedupe_threshold: float | None = None,
        dedupe_exact_only: bool = False,
        dedupe_include_retired: bool = False,
        warn_similar_threshold: float | None = None,
        warn_similar_top_k: int = _DEFAULT_WARN_SIMILAR_TOP_K,
        warn_similar_include_retired: bool = False,
        warn_similar_tags: Sequence[str] | Set[str] | None = None,
        auto_save: bool | None = None,
    ) -> str:
        """Store a new atomic memory with zero write-time LLM calls.

        AHS origins are immutable: to revise an existing fact, store the updated
        version under a new `memory_id` (or use `supersede()` to replace an old ID atomically).
        Pass `dedupe_threshold` (e.g. `0.95`) or `dedupe_exact_only=True` to return an existing
        `memory_id` instead of creating a duplicate (recording rich match metadata in
        `self.last_remember_dedupe_match`).
        Pass `warn_similar_threshold` (e.g. `0.78`) to save non-destructively while recording
        top close matches in `self.last_remember_similar_memories`.
        Returns the assigned (or deduplicated existing) `memory_id`.
        """
        self.last_remember_deduplicated = False
        self.last_remember_dedupe_exact = False
        self.last_remember_dedupe_similarity = None
        self.last_remember_dedupe_match = None
        self.last_remember_similar_memories = []
        _validate_content(content)
        if memory_id is not None:
            memory_id = _validate_new_memory_id(memory_id)
        ts = _validate_created_at(created_at)
        norm_tags = _normalize_tags(tags, field_name="tags")
        dedupe_th = _validate_dedupe_threshold(dedupe_threshold)
        if not isinstance(dedupe_exact_only, bool):
            raise TypeError(f"dedupe_exact_only must be a bool, got {type(dedupe_exact_only).__name__}")
        if dedupe_exact_only and dedupe_th is not None:
            raise ValueError("Cannot combine dedupe_exact_only=True with dedupe_threshold")
        dedupe_active = dedupe_th is not None or dedupe_exact_only
        if not isinstance(dedupe_include_retired, bool):
            raise TypeError(f"dedupe_include_retired must be a bool, got {type(dedupe_include_retired).__name__}")
        if dedupe_include_retired and not dedupe_active:
            raise ValueError("dedupe_include_retired=True requires dedupe_threshold or dedupe_exact_only=True")
        warn_th = _validate_similarity_threshold(warn_similar_threshold, field_name="warn_similar_threshold")
        warn_k = _validate_warn_similar_top_k(warn_similar_top_k)
        if not isinstance(warn_similar_include_retired, bool):
            raise TypeError(
                f"warn_similar_include_retired must be a bool, got {type(warn_similar_include_retired).__name__}"
            )
        if warn_similar_include_retired and warn_th is None:
            raise ValueError("warn_similar_include_retired=True requires warn_similar_threshold to be set")
        warn_tags = _normalize_tags(warn_similar_tags, field_name="warn_similar_tags")
        if warn_tags and warn_th is None:
            raise ValueError("warn_similar_tags requires warn_similar_threshold to be set")
        if isinstance(initial_energy, bool) or not isinstance(initial_energy, (int, float)):
            raise ValueError(f"initial_energy must be a finite number, got {initial_energy!r}")
        try:
            e_val = float(initial_energy)
        except OverflowError as exc:
            raise ValueError(f"initial_energy is out of range: {initial_energy!r}") from exc
        if not math.isfinite(e_val) or not (_MIN_INITIAL_ENERGY <= e_val <= self.swarm.max_energy):
            raise ValueError(
                f"initial_energy must be finite and in [{_MIN_INITIAL_ENERGY}, {self.swarm.max_energy}], got {initial_energy!r}"
            )

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            vec = self.embedder.embed_documents([content])[0]
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                if e_val > self.swarm.max_energy:
                    raise ValueError(
                        f"initial_energy must be finite and in [{_MIN_INITIAL_ENERGY}, {self.swarm.max_energy}], got {initial_energy!r}"
                    )
                unit_vec = _prepare_unit_vector(vec, self.swarm._dim)
                reserved = self._known_ids_unlocked()
                shared_idx: Tuple[Dict[str, List[str]], List[str], np.ndarray] | None = None
                if dedupe_active:
                    shared_idx = self._build_dedupe_index(include_retired=dedupe_include_retired)
                    dup_match = self._find_duplicate_cell(
                        content,
                        unit_vec,
                        dedupe_th,
                        exact_only=dedupe_exact_only,
                        include_retired=dedupe_include_retired,
                        dedupe_index=shared_idx,
                    )
                    if dup_match is not None:
                        dup_id, is_exact, dup_sim = dup_match
                        if memory_id is not None and memory_id in reserved and memory_id != dup_id:
                            raise ValueError(
                                f"memory_id {memory_id!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                            )
                        dup_cell = self.swarm.cells.get(dup_id)
                        self.last_remember_deduplicated = True
                        self.last_remember_dedupe_exact = is_exact
                        self.last_remember_dedupe_similarity = dup_sim
                        self.last_remember_dedupe_match = (
                            self._build_dedupe_match(dup_cell, similarity=dup_sim, exact=is_exact)
                            if dup_cell is not None
                            else None
                        )
                        return dup_id
                similar_hits: List[Dict[str, Any]] = []
                if warn_th is not None:
                    warn_idx = (
                        shared_idx
                        if (shared_idx is not None and dedupe_include_retired == warn_similar_include_retired)
                        else None
                    )
                    similar_hits = self._find_similar_cells(
                        unit_vec,
                        warn_th,
                        content=content,
                        top_k=warn_k,
                        include_retired=warn_similar_include_retired,
                        required_tags=warn_tags,
                        dedupe_index=warn_idx,
                    )
                prev_seq = self._id_seq
                if memory_id is None:
                    mid = self._next_memory_id(reserved)
                else:
                    if memory_id in reserved:
                        raise ValueError(
                            f"memory_id {memory_id!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                        )
                    mid = memory_id
                had_store = self.store.exists()
                try:
                    self.swarm.release_document(
                        mid,
                        content,
                        unit_vec,
                        initial_energy=e_val,
                        created_at=ts,
                        tags=norm_tags,
                    )
                    self._store_rev = self.store._save_full_transactional_unlocked(self.swarm)
                except BaseException:
                    self._id_seq = prev_seq
                    self.last_remember_dedupe_match = None
                    self.last_remember_similar_memories = []
                    if had_store:
                        self._safe_rollback_from_store_unlocked()
                    else:
                        self.swarm.cells.pop(mid, None)
                        self.swarm._cache_dirty = True
                    raise
                self.last_remember_similar_memories = similar_hits
            return mid

        vec = self.embedder.embed_documents([content])[0]
        unit_vec = _prepare_unit_vector(vec, self.swarm._dim)
        reserved = self._known_ids()
        shared_idx = None
        if dedupe_active:
            shared_idx = self._build_dedupe_index(include_retired=dedupe_include_retired)
            dup_match = self._find_duplicate_cell(
                content,
                unit_vec,
                dedupe_th,
                exact_only=dedupe_exact_only,
                include_retired=dedupe_include_retired,
                dedupe_index=shared_idx,
            )
            if dup_match is not None:
                dup_id, is_exact, dup_sim = dup_match
                if memory_id is not None and memory_id in reserved and memory_id != dup_id:
                    raise ValueError(
                        f"memory_id {memory_id!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                    )
                dup_cell = self.swarm.cells.get(dup_id)
                self.last_remember_deduplicated = True
                self.last_remember_dedupe_exact = is_exact
                self.last_remember_dedupe_similarity = dup_sim
                self.last_remember_dedupe_match = (
                    self._build_dedupe_match(dup_cell, similarity=dup_sim, exact=is_exact)
                    if dup_cell is not None
                    else None
                )
                return dup_id
        similar_hits = []
        if warn_th is not None:
            warn_idx = (
                shared_idx
                if (shared_idx is not None and dedupe_include_retired == warn_similar_include_retired)
                else None
            )
            similar_hits = self._find_similar_cells(
                unit_vec,
                warn_th,
                content=content,
                top_k=warn_k,
                include_retired=warn_similar_include_retired,
                required_tags=warn_tags,
                dedupe_index=warn_idx,
            )

        prev_seq = self._id_seq
        if memory_id is None:
            mid = self._next_memory_id(reserved)
        else:
            mid = memory_id
            if mid in reserved:
                raise ValueError(
                    f"memory_id {mid!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                )
        try:
            self.swarm.release_document(
                mid,
                content,
                unit_vec,
                initial_energy=e_val,
                created_at=ts,
                tags=norm_tags,
            )
            self._maybe_persist(full=True, auto_save=auto_save)
        except BaseException:
            self._id_seq = prev_seq
            self.last_remember_dedupe_match = None
            self.last_remember_similar_memories = []
            self.swarm.cells.pop(mid, None)
            self.swarm._cache_dirty = True
            raise
        self.last_remember_similar_memories = similar_hits
        return mid

    def remember_many(
        self,
        items: Sequence[str | tuple[str, str] | tuple[str | None, str, Sequence[str] | Set[str] | None]],
        *,
        initial_energy: float = 0.85,
        created_at: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        dedupe_threshold: float | None = None,
        dedupe_exact_only: bool = False,
        dedupe_include_retired: bool = False,
        warn_similar_threshold: float | None = None,
        warn_similar_top_k: int = _DEFAULT_WARN_SIMILAR_TOP_K,
        warn_similar_include_retired: bool = False,
        warn_similar_tags: Sequence[str] | Set[str] | None = None,
        auto_save: bool | None = None,
    ) -> List[str]:
        """Batch-store memories as strings, `(memory_id, content)` 2-tuples, or `(memory_id, content, tags)` 3-tuples."""
        self.last_remember_deduplicated_count = 0
        self.last_remember_many_details = []
        if isinstance(items, (str, bytes)):
            raise TypeError(
                "items must be a sequence of memory strings or (memory_id, content[, tags]) tuples, not a bare str"
            )
        ts = _validate_created_at(created_at)
        batch_tags = _normalize_tags(tags, field_name="tags")
        dedupe_th = _validate_dedupe_threshold(dedupe_threshold)
        if not isinstance(dedupe_exact_only, bool):
            raise TypeError(f"dedupe_exact_only must be a bool, got {type(dedupe_exact_only).__name__}")
        if dedupe_exact_only and dedupe_th is not None:
            raise ValueError("Cannot combine dedupe_exact_only=True with dedupe_threshold")
        dedupe_active = dedupe_th is not None or dedupe_exact_only
        if not isinstance(dedupe_include_retired, bool):
            raise TypeError(f"dedupe_include_retired must be a bool, got {type(dedupe_include_retired).__name__}")
        if dedupe_include_retired and not dedupe_active:
            raise ValueError("dedupe_include_retired=True requires dedupe_threshold or dedupe_exact_only=True")
        warn_th = _validate_similarity_threshold(warn_similar_threshold, field_name="warn_similar_threshold")
        warn_k = _validate_warn_similar_top_k(warn_similar_top_k)
        if not isinstance(warn_similar_include_retired, bool):
            raise TypeError(
                f"warn_similar_include_retired must be a bool, got {type(warn_similar_include_retired).__name__}"
            )
        if warn_similar_include_retired and warn_th is None:
            raise ValueError("warn_similar_include_retired=True requires warn_similar_threshold to be set")
        warn_tags = _normalize_tags(warn_similar_tags, field_name="warn_similar_tags")
        if warn_tags and warn_th is None:
            raise ValueError("warn_similar_tags requires warn_similar_threshold to be set")
        if isinstance(initial_energy, bool) or not isinstance(initial_energy, (int, float)):
            raise ValueError(f"initial_energy must be a finite number, got {initial_energy!r}")
        try:
            e_val = float(initial_energy)
        except OverflowError as exc:
            raise ValueError(f"initial_energy is out of range: {initial_energy!r}") from exc
        if not math.isfinite(e_val) or not (_MIN_INITIAL_ENERGY <= e_val <= self.swarm.max_energy):
            raise ValueError(
                f"initial_energy must be finite and in [{_MIN_INITIAL_ENERGY}, {self.swarm.max_energy}], got {initial_energy!r}"
            )
        if not items:
            return []

        parsed_entries: List[Tuple[str | None, str, Tuple[str, ...]]] = []
        seen_explicit: Set[str] = set()
        for entry in items:
            if isinstance(entry, tuple):
                if len(entry) == 2:
                    raw_mid, text = entry
                    item_tags_raw = None
                elif len(entry) == 3:
                    raw_mid, text, item_tags_raw = entry
                else:
                    raise ValueError(
                        f"Expected (memory_id, content) or (memory_id, content, tags) tuple, got length {len(entry)}"
                    )
                if raw_mid is None:
                    mid = None
                else:
                    mid = _validate_new_memory_id(raw_mid)
                    if mid in seen_explicit:
                        raise ValueError(
                            f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                        )
                    seen_explicit.add(mid)
                extra_tags = _normalize_tags(item_tags_raw, field_name="tags")
                merged_tags = (
                    _normalize_tags(list(batch_tags) + list(extra_tags), field_name="tags")
                    if (batch_tags and extra_tags)
                    else (extra_tags or batch_tags)
                )
            else:
                mid = None
                text = entry
                merged_tags = batch_tags
            _validate_content(text, label=f"Memory content for {mid!r}" if mid is not None else "Memory content")
            parsed_entries.append((mid, text, merged_tags))

        def _filter_and_release_unlocked(raw_vecs: Sequence[object]) -> List[str]:
            if len(raw_vecs) != len(parsed_entries):
                raise ValueError(f"Embedder returned {len(raw_vecs)} vectors for {len(parsed_entries)} items")
            batch_dim = self.swarm._dim
            unit_vecs: List[np.ndarray] = []
            for rv in raw_vecs:
                uv = _prepare_unit_vector(rv, batch_dim)
                if batch_dim is None:
                    batch_dim = int(uv.shape[0])
                unit_vecs.append(uv)

            reserved = self._known_ids_unlocked()
            # Pre-reserve all explicit IDs in this batch so earlier auto-IDs never collide with later explicit IDs
            auto_reserved = set(reserved) | seen_explicit
            next_seq = self._id_seq
            out_ids: List[str] = []
            to_release: List[Tuple[str, str, np.ndarray]] = []
            to_release_tags: List[Tuple[str, ...]] = []
            accepted_norm_map: Dict[str, List[str]] = {}
            accepted_ids: List[str] = []
            need_cosine_buf = dedupe_th is not None or warn_th is not None
            accepted_buf = (
                np.empty((len(unit_vecs), batch_dim), dtype=np.float32)
                if (need_cosine_buf and batch_dim is not None)
                else None
            )
            accepted_count = 0
            deduped_count = 0
            details: List[Dict[str, Any]] = []
            pending_similar_raw: List[List[Tuple[str, float, bool]]] = []

            if dedupe_active:
                norm_map, cand_ids, cand_cores = self._build_dedupe_index(include_retired=dedupe_include_retired)
                if dedupe_th is not None and cand_ids and cand_cores.shape[0] > 0:
                    if self.swarm._avoid_blas_threads:
                        all_sims = np.vstack([self.swarm._matvec(cand_cores, uv) for uv in unit_vecs])
                    else:
                        all_sims = np.vstack(unit_vecs) @ cand_cores.T
                else:
                    all_sims = None
            else:
                norm_map, cand_ids, all_sims = {}, [], None

            if warn_th is not None:
                if (
                    dedupe_th is not None
                    and dedupe_include_retired == warn_similar_include_retired
                ):
                    warn_norm_map, warn_cand_ids, warn_all_sims = norm_map, cand_ids, all_sims
                else:
                    warn_norm_map, warn_cand_ids, warn_cand_cores = self._build_dedupe_index(
                        include_retired=warn_similar_include_retired
                    )
                    if warn_cand_ids and warn_cand_cores.shape[0] > 0:
                        if self.swarm._avoid_blas_threads:
                            warn_all_sims = np.vstack([self.swarm._matvec(warn_cand_cores, uv) for uv in unit_vecs])
                        else:
                            warn_all_sims = np.vstack(unit_vecs) @ warn_cand_cores.T
                    else:
                        warn_all_sims = None
            else:
                warn_norm_map, warn_cand_ids, warn_all_sims = {}, [], None

            for idx, (mid, text, item_tags) in enumerate(parsed_entries):
                uv = unit_vecs[idx]
                b_sims_cached: np.ndarray | None = None
                if dedupe_active:
                    norm_text = " ".join(text.split())
                    dup_id: str | None = None
                    dup_exact = False
                    dup_sim: float | None = None
                    dup_intra_batch = False

                    # Sequential-consistency priority: exact store -> exact intra-batch -> best cosine (if not exact_only)
                    exact_store_bucket = norm_map.get(norm_text)
                    if exact_store_bucket:
                        dup_id = self._pick_canonical_exact_id(exact_store_bucket)
                        dup_exact = True
                        dup_sim = 1.0
                        dup_intra_batch = False
                    else:
                        exact_batch_bucket = accepted_norm_map.get(norm_text)
                        if exact_batch_bucket:
                            dup_id = exact_batch_bucket[0]
                            dup_exact = True
                            dup_sim = 1.0
                            dup_intra_batch = True
                        elif dedupe_th is not None:
                            store_cand_id: str | None = None
                            store_cand_sim: float = -2.0
                            if all_sims is not None:
                                row = all_sims[idx]
                                best_i = int(np.argmax(row))
                                s_sim = min(1.0, max(-1.0, float(row[best_i])))
                                if s_sim >= dedupe_th:
                                    store_cand_id = cand_ids[best_i]
                                    store_cand_sim = s_sim

                            batch_cand_id: str | None = None
                            batch_cand_sim: float = -2.0
                            if accepted_buf is not None and accepted_count > 0:
                                b_sims_cached = self.swarm._matvec(accepted_buf[:accepted_count], uv)
                                best_b = int(np.argmax(b_sims_cached))
                                b_sim = min(1.0, max(-1.0, float(b_sims_cached[best_b])))
                                if b_sim >= dedupe_th:
                                    batch_cand_id = accepted_ids[best_b]
                                    batch_cand_sim = b_sim

                            if store_cand_id is not None and (
                                batch_cand_id is None or store_cand_sim >= batch_cand_sim
                            ):
                                dup_id = store_cand_id
                                dup_exact = False
                                dup_sim = store_cand_sim
                                dup_intra_batch = False
                            elif batch_cand_id is not None:
                                dup_id = batch_cand_id
                                dup_exact = False
                                dup_sim = batch_cand_sim
                                dup_intra_batch = True

                    if dup_id is not None:
                        if mid is not None and mid in reserved and mid != dup_id:
                            raise ValueError(
                                f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                            )
                        out_ids.append(dup_id)
                        deduped_count += 1
                        details.append(
                            {
                                "index": idx,
                                "memory_id": dup_id,
                                "deduplicated": True,
                                "dedupe_exact": dup_exact,
                                "dedupe_similarity": round(float(dup_sim), 6) if dup_sim is not None else None,
                                "dedupe_match": None,
                                "intra_batch": dup_intra_batch,
                                "lifecycle": "active",
                                "created_at": None,
                                "tags": [],
                                "similar_memories": [],
                            }
                        )
                        pending_similar_raw.append([])
                        continue

                if mid is not None:
                    if mid in reserved:
                        raise ValueError(
                            f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                        )
                    assigned = mid
                else:
                    while True:
                        next_seq += 1
                        assigned = f"mem_{next_seq:04d}"
                        if assigned not in auto_reserved:
                            break

                item_sim_raw: List[Tuple[str, float, bool]] = []
                if warn_th is not None:
                    norm_text_warn = " ".join(text.split())
                    exact_warn_ids: Set[str] = set()
                    for w_exact_store in warn_norm_map.get(norm_text_warn, ()):
                        item_sim_raw.append((w_exact_store, 1.0, False))
                        exact_warn_ids.add(w_exact_store)
                    for w_exact_batch in accepted_norm_map.get(norm_text_warn, ()):
                        if w_exact_batch not in exact_warn_ids:
                            item_sim_raw.append((w_exact_batch, 1.0, True))
                            exact_warn_ids.add(w_exact_batch)
                    if warn_all_sims is not None:
                        w_row = warn_all_sims[idx]
                        w_hits = np.flatnonzero(w_row >= warn_th)
                        for wi in w_hits:
                            wcid = warn_cand_ids[int(wi)]
                            if wcid not in exact_warn_ids:
                                item_sim_raw.append((wcid, float(w_row[int(wi)]), False))
                    if accepted_buf is not None and accepted_count > 0:
                        b_vec_sims = (
                            b_sims_cached
                            if b_sims_cached is not None
                            else self.swarm._matvec(accepted_buf[:accepted_count], uv)
                        )
                        wb_hits = np.flatnonzero(b_vec_sims >= warn_th)
                        for bi in wb_hits:
                            bcid = accepted_ids[int(bi)]
                            if bcid not in exact_warn_ids:
                                item_sim_raw.append((bcid, float(b_vec_sims[int(bi)]), True))

                reserved.add(assigned)
                auto_reserved.add(assigned)
                out_ids.append(assigned)
                to_release.append((assigned, text, uv))
                to_release_tags.append(item_tags)
                details.append(
                    {
                        "index": idx,
                        "memory_id": assigned,
                        "deduplicated": False,
                        "dedupe_exact": False,
                        "dedupe_similarity": None,
                        "dedupe_match": None,
                        "intra_batch": False,
                        "lifecycle": "active",
                        "created_at": ts,
                        "tags": list(item_tags),
                        "similar_memories": [],
                    }
                )
                pending_similar_raw.append(item_sim_raw)
                if dedupe_active or warn_th is not None:
                    norm_text_acc = " ".join(text.split())
                    accepted_norm_map.setdefault(norm_text_acc, []).append(assigned)
                    accepted_ids.append(assigned)
                    if accepted_buf is not None:
                        accepted_buf[accepted_count] = uv
                        accepted_count += 1

            if to_release:
                self.swarm.release_documents_batch(
                    to_release,
                    initial_energy=e_val,
                    created_at=ts,
                    tags_list=to_release_tags,
                )
            for entry, raw_hits in zip(details, pending_similar_raw):
                cell = self.swarm.cells.get(str(entry["memory_id"]))
                if cell is not None:
                    entry["lifecycle"] = _cell_lifecycle(cell)
                    entry["created_at"] = cell.created_at
                    entry["tags"] = list(cell.tags)
                    if entry["deduplicated"]:
                        entry["dedupe_match"] = self._build_dedupe_match(
                            cell,
                            similarity=1.0 if entry["dedupe_similarity"] is None else float(entry["dedupe_similarity"]),
                            exact=bool(entry["dedupe_exact"]),
                            intra_batch=bool(entry["intra_batch"]),
                        )
                if raw_hits:
                    entry["similar_memories"] = self._rank_similar_hits(
                        raw_hits,
                        top_k=warn_k,
                        include_intra_batch_field=True,
                        required_tags=warn_tags,
                    )
            self._id_seq = next_seq
            self.last_remember_deduplicated_count = deduped_count
            self.last_remember_many_details = details
            return out_ids

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            texts = [text for _, text, _ in parsed_entries]
            vecs = self.embedder.embed_documents(texts)
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                if e_val > self.swarm.max_energy:
                    raise ValueError(
                        f"initial_energy must be finite and in [{_MIN_INITIAL_ENERGY}, {self.swarm.max_energy}], got {initial_energy!r}"
                    )
                had_store = self.store.exists()
                prev_cells = set(self.swarm.cells.keys()) if not had_store else None
                prev_seq = self._id_seq
                try:
                    ids = _filter_and_release_unlocked(vecs)
                    if len(ids) > self.last_remember_deduplicated_count:
                        self._store_rev = self.store._save_full_transactional_unlocked(self.swarm)
                except BaseException:
                    self._id_seq = prev_seq
                    self.last_remember_deduplicated_count = 0
                    self.last_remember_many_details = []
                    if had_store:
                        self._safe_rollback_from_store_unlocked()
                    elif prev_cells is not None:
                        for cid in list(self.swarm.cells.keys()):
                            if cid not in prev_cells:
                                self.swarm.cells.pop(cid, None)
                        self.swarm._cache_dirty = True
                    raise
            return ids

        texts = [text for _, text, _ in parsed_entries]
        vecs = self.embedder.embed_documents(texts)
        prev_cells = set(self.swarm.cells.keys())
        prev_seq = self._id_seq
        try:
            ids = _filter_and_release_unlocked(vecs)
            if len(ids) > self.last_remember_deduplicated_count:
                self._maybe_persist(full=True, auto_save=auto_save)
        except BaseException:
            self._id_seq = prev_seq
            self.last_remember_deduplicated_count = 0
            self.last_remember_many_details = []
            for cid in list(self.swarm.cells.keys()):
                if cid not in prev_cells:
                    self.swarm.cells.pop(cid, None)
            self.swarm._cache_dirty = True
            raise
        return ids

    def supersede(
        self,
        old_memory_id: str | Sequence[str],
        new_content: str,
        *,
        new_memory_id: str | None = None,
        initial_energy: float = 0.85,
        created_at: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        quarantine_old: bool = True,
        allow_retired_old: bool = False,
        auto_save: bool | None = None,
    ) -> Dict[str, Any]:
        """Atomically store a revised memory and retire one or more `old_memory_id`(s) (plus active sibling clones).

        When `tags=None`, inherits the deduplicated union of tags from `old_memory_id`(s) (capped at 32).
        Pass `tags=[]` to explicitly clear inherited tags, or pass explicit tags to replace them.
        """
        if isinstance(old_memory_id, str):
            old_mids: List[str] = [_validate_memory_id(old_memory_id)]
        elif isinstance(old_memory_id, (bytes, bytearray)) or not isinstance(old_memory_id, Sequence):
            raise TypeError(
                f"old_memory_id must be a str or non-empty Sequence[str], got {type(old_memory_id).__name__}"
            )
        else:
            if len(old_memory_id) == 0:
                raise ValueError("old_memory_id sequence must not be empty")
            old_mids = []
            seen_old: Set[str] = set()
            for item in old_memory_id:
                if not isinstance(item, str):
                    raise TypeError(f"old_memory_id elements must be str, got {type(item).__name__}")
                mid = _validate_memory_id(item)
                if mid not in seen_old:
                    seen_old.add(mid)
                    old_mids.append(mid)

        if not isinstance(quarantine_old, bool):
            raise TypeError(f"quarantine_old must be a bool, got {type(quarantine_old).__name__}")
        if not isinstance(allow_retired_old, bool):
            raise TypeError(f"allow_retired_old must be a bool, got {type(allow_retired_old).__name__}")

        _validate_content(new_content, label="Replacement content")
        if new_memory_id is not None:
            new_memory_id = _validate_new_memory_id(new_memory_id)
            if new_memory_id in set(old_mids):
                raise ValueError(
                    f"new_memory_id ({new_memory_id!r}) must differ from old_memory_id; AHS origins are immutable"
                )
        ts = _validate_created_at(created_at)
        explicit_tags: Tuple[str, ...] | None = (
            _normalize_tags(tags, field_name="tags") if tags is not None else None
        )
        if isinstance(initial_energy, bool) or not isinstance(initial_energy, (int, float)):
            raise ValueError(f"initial_energy must be a finite number, got {initial_energy!r}")
        try:
            e_val = float(initial_energy)
        except OverflowError as exc:
            raise ValueError(f"initial_energy is out of range: {initial_energy!r}") from exc
        if not math.isfinite(e_val) or not (1e-5 <= e_val <= self.swarm.max_energy):
            raise ValueError(f"initial_energy must be finite and in [1e-5, {self.swarm.max_energy}], got {initial_energy!r}")

        def _collect_retire_targets() -> List[str]:
            missing = [mid for mid in old_mids if mid not in self.swarm.cells]
            if missing:
                if len(old_mids) == 1:
                    raise KeyError(f"Unknown memory_id {missing[0]!r}")
                raise KeyError(f"Unknown memory_id(s): {missing}")
            if not allow_retired_old:
                for mid in old_mids:
                    old_cell = self.swarm.cells[mid]
                    if old_cell.state != CellState.ACTIVE:
                        raise ValueError(
                            f"memory_id {mid!r} is already retired ({old_cell.state.value}); "
                            "pass allow_retired_old=True to supersede an already-retired memory"
                        )
            target_origins: Set[str] = {
                (self.swarm.cells[mid].origin_id or self.swarm.cells[mid].cell_id) for mid in old_mids
            }
            targets: List[str] = list(old_mids)
            seen_targets: Set[str] = set(old_mids)
            for cid, c in self.swarm.cells.items():
                if (
                    cid not in seen_targets
                    and c.state == CellState.ACTIVE
                    and (c.origin_id or c.cell_id) in target_origins
                ):
                    targets.append(cid)
                    seen_targets.add(cid)
            return targets

        def _resolve_new_tags() -> Tuple[str, ...]:
            if explicit_tags is not None:
                return explicit_tags
            inherited: List[str] = []
            seen_t: Set[str] = set()
            for mid in old_mids:
                cell = self.swarm.cells.get(mid)
                if cell is None:
                    continue
                for t in cell.tags:
                    if t not in seen_t:
                        seen_t.add(t)
                        inherited.append(t)
                        if len(inherited) >= MAX_TAGS_PER_CELL:
                            return tuple(inherited)
            return tuple(inherited)

        def _snapshot_cells(
            target_ids: Sequence[str],
        ) -> Tuple[Dict[str, Tuple[Any, ...]], List[Tuple[str, str, float]]]:
            target_set = set(target_ids)
            snaps: Dict[str, Tuple[Any, ...]] = {}
            for cid in target_ids:
                c = self.swarm.cells[cid]
                snaps[cid] = (
                    c.state,
                    c.energy,
                    c.delta_energy,
                    c.motility,
                    c.rejection_count,
                    c.adoption_count,
                    c.dormant_sleep_cycles,
                    c.shear_strain,
                    None if c.home_query_vec is None else c.home_query_vec.copy(),
                    c.home_core_affinity,
                    None if c.mean_shear_vec is None else c.mean_shear_vec.copy(),
                    None if c.strain_dipole is None else c.strain_dipole.copy(),
                    dict(c.tubes),
                    c.receptor_vec.copy(),
                    c.superseded_by,
                )
            incoming: List[Tuple[str, str, float]] = []
            for cid, c in self.swarm.cells.items():
                if cid in target_set:
                    continue
                for tid in target_set:
                    if tid in c.tubes:
                        incoming.append((cid, tid, c.tubes[tid]))
            return snaps, incoming

        def _restore_cells(
            snapshot: Tuple[Dict[str, Tuple[Any, ...]], List[Tuple[str, str, float]]],
        ) -> None:
            snaps, incoming = snapshot
            for cid, (st, en, de, mot, rej, adp, dsc, ss, hqv, hca, msv, sd, tubes, rvec, sup_by) in snaps.items():
                c = self.swarm.cells.get(cid)
                if c is not None:
                    c.state = st
                    c.energy = en
                    c.delta_energy = de
                    c.motility = mot
                    c.rejection_count = rej
                    c.adoption_count = adp
                    c.dormant_sleep_cycles = dsc
                    c.shear_strain = ss
                    c.home_query_vec = hqv
                    c.home_core_affinity = hca
                    c.mean_shear_vec = msv
                    c.strain_dipole = sd
                    c.tubes = tubes
                    c.receptor_vec = rvec
                    c.superseded_by = sup_by
            for cid, tid, weight in incoming:
                c = self.swarm.cells.get(cid)
                if c is not None:
                    c.tubes[tid] = weight
            if self.swarm._spore_index_backend is not None:
                for cid, snap in snaps.items():
                    if snap[0] == CellState.ACTIVE:
                        self.swarm._spore_index_backend.remove(cid)
            self.swarm._cache_dirty = True

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            # Fast pre-embedder validation to avoid wasting embedding API/ONNX calls on invalid IDs
            if self.store.exists():
                with self.store._file_lock(exclusive=False):
                    self._sync_from_store_unlocked()
                    _collect_retire_targets()
                    if e_val > self.swarm.max_energy:
                        raise ValueError(
                            f"initial_energy must be finite and in [1e-5, {self.swarm.max_energy}], got {initial_energy!r}"
                        )
                    if new_memory_id is not None and new_memory_id in self._known_ids_unlocked():
                        raise ValueError(
                            f"memory_id {new_memory_id!r} already exists; AHS memories are immutable origins "
                            "(use retire(..., superseded_by=...) to link an already-stored revision)"
                        )
            else:
                _collect_retire_targets()
                if new_memory_id is not None and new_memory_id in self._known_ids_unlocked():
                    raise ValueError(
                        f"memory_id {new_memory_id!r} already exists; AHS memories are immutable origins "
                        "(use retire(..., superseded_by=...) to link an already-stored revision)"
                    )
            vec = self.embedder.embed_documents([new_content])[0]
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                unit_vec = _prepare_unit_vector(vec, self.swarm._dim)
                retire_targets = _collect_retire_targets()
                new_tags = _resolve_new_tags()
                if e_val > self.swarm.max_energy:
                    raise ValueError(
                        f"initial_energy must be finite and in [1e-5, {self.swarm.max_energy}], got {initial_energy!r}"
                    )
                reserved = self._known_ids_unlocked()
                prev_seq = self._id_seq
                if new_memory_id is None:
                    new_mid = self._next_memory_id(reserved)
                else:
                    if new_memory_id in reserved:
                        raise ValueError(
                            f"memory_id {new_memory_id!r} already exists; AHS memories are immutable origins "
                            "(use retire(..., superseded_by=...) to link an already-stored revision)"
                        )
                    new_mid = new_memory_id
                target_snaps = _snapshot_cells(retire_targets)
                try:
                    self.swarm.release_document(
                        new_mid,
                        new_content,
                        unit_vec,
                        initial_energy=e_val,
                        created_at=ts,
                        tags=new_tags,
                    )
                    self._apply_retire_unlocked(
                        retire_targets,
                        quarantine=quarantine_old,
                        superseded_by=new_mid if quarantine_old else None,
                        include_clones=False,
                    )
                    self._store_rev = self.store._save_full_transactional_unlocked(self.swarm)
                except BaseException:
                    self._id_seq = prev_seq
                    self.swarm.cells.pop(new_mid, None)
                    _restore_cells(target_snaps)
                    raise
                return {
                    "superseded_id": old_mids[0],
                    "superseded_ids": list(old_mids),
                    "retired_ids": retire_targets,
                    "memory_id": new_mid,
                    "created_at": ts,
                    "tags": list(new_tags),
                    "quarantined_old": bool(quarantine_old),
                    "mode": self.mode,
                    "status": self._compute_status_unlocked(),
                }

        retire_targets = _collect_retire_targets()
        new_tags = _resolve_new_tags()
        reserved = self._known_ids()
        if new_memory_id is not None and new_memory_id in reserved:
            raise ValueError(
                f"memory_id {new_memory_id!r} already exists; AHS memories are immutable origins "
                "(use retire(..., superseded_by=...) to link an already-stored revision)"
            )
        vec = self.embedder.embed_documents([new_content])[0]
        unit_vec = _prepare_unit_vector(vec, self.swarm._dim)
        prev_seq = self._id_seq
        new_mid = self._next_memory_id(reserved) if new_memory_id is None else new_memory_id
        target_snaps = _snapshot_cells(retire_targets)
        try:
            self.swarm.release_document(
                new_mid,
                new_content,
                unit_vec,
                initial_energy=e_val,
                created_at=ts,
                tags=new_tags,
            )
            self._apply_retire_unlocked(
                retire_targets,
                quarantine=quarantine_old,
                superseded_by=new_mid if quarantine_old else None,
                include_clones=False,
            )
            self._maybe_persist(full=True, auto_save=auto_save)
        except BaseException:
            self._id_seq = prev_seq
            self.swarm.cells.pop(new_mid, None)
            _restore_cells(target_snaps)
            raise
        return {
            "superseded_id": old_mids[0],
            "superseded_ids": list(old_mids),
            "retired_ids": retire_targets,
            "memory_id": new_mid,
            "created_at": ts,
            "tags": list(new_tags),
            "quarantined_old": bool(quarantine_old),
            "mode": self.mode,
            "status": self._compute_status_unlocked(),
        }

    def _store_supports_pending_traces(self) -> bool:
        return isinstance(self.store, SwarmSnapshotStore)

    @staticmethod
    def _build_recall_result(
        query: str,
        trace: QueryTrace,
        *,
        read_only: bool = False,
        recall_id: str | None = None,
        persisted: bool = False,
    ) -> RecallResult:
        hits = [
            MemoryHit(
                memory_id=p.cell.cell_id,
                origin_id=p.cell.origin_id or p.cell.cell_id,
                content=p.cell.content,
                score=float(p.cos_align),
                energy=float(p.cell.energy),
                hop=idx,
                germinated_from_spore=bool(p.germinated_from_spore),
                created_at=p.cell.created_at,
                tags=p.cell.tags,
                routing_score=float(p.routing_score),
            )
            for idx, p in enumerate(trace.proposals)
        ]
        return RecallResult(
            query=query,
            memories=hits,
            trace=trace,
            read_only=read_only,
            recall_id=recall_id,
            since=trace.since,
            until=trace.until,
            tags=trace.tags,
            exclude_tags=trace.exclude_tags,
            _persisted=persisted,
        )

    def _cache_pending_trace(self, rid: str, result: RecallResult, *, persisted: bool) -> None:
        result.recall_id = rid
        result._persisted = persisted
        self._pending_traces[rid] = result
        if persisted:
            self._persisted_trace_ids.add(rid)
        while len(self._pending_traces) > self.max_pending_traces:
            evicted_id, _ = self._pending_traces.popitem(last=False)
            self._persisted_trace_ids.discard(evicted_id)

    def get_pending_trace(self, recall_id: str) -> RecallResult | None:
        """Look up an unsettled recall trace by `recall_id` (memory cache first, then persisted store)."""
        if not isinstance(recall_id, str) or not recall_id.strip():
            return None
        rid = recall_id.strip()
        if rid in self._deferred_settled_trace_ids:
            return None

        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if self.store.exists() or self.store.pending_traces_path.exists():
                with self.store._file_lock(exclusive=False):
                    self._sync_from_store_unlocked()
                    cached = self._pending_traces.get(rid)
                    if cached is not None:
                        if cached.trace.settled:
                            self._pending_traces.pop(rid, None)
                            self._persisted_trace_ids.discard(rid)
                            return None
                        if cached._persisted or rid in self._persisted_trace_ids:
                            if not self.store._has_pending_trace_unlocked(rid):
                                self._pending_traces.pop(rid, None)
                                self._persisted_trace_ids.discard(rid)
                                return None
                        return RecallResult(
                            query=cached.query,
                            memories=list(cached.memories),
                            trace=cached.trace,
                            read_only=cached.read_only,
                            recall_id=cached.recall_id,
                            since=cached.since,
                            until=cached.until,
                            tags=cached.tags,
                            exclude_tags=cached.exclude_tags,
                            _persisted=cached._persisted,
                        )
                    loaded = (
                        self.store._load_pending_trace_unlocked(rid, self.swarm)
                        if self.store.pending_traces_path.exists()
                        else None
                    )
                    if loaded is not None:
                        query, trace = loaded
                        return self._build_recall_result(
                            query,
                            trace,
                            read_only=False,
                            recall_id=rid,
                            persisted=True,
                        )
                return None

        cached = self._pending_traces.get(rid)
        if cached is not None:
            if cached.trace.settled:
                self._pending_traces.pop(rid, None)
                self._persisted_trace_ids.discard(rid)
                return None
            return RecallResult(
                query=cached.query,
                memories=list(cached.memories),
                trace=cached.trace,
                read_only=cached.read_only,
                recall_id=cached.recall_id,
                since=cached.since,
                until=cached.until,
                tags=cached.tags,
                exclude_tags=cached.exclude_tags,
                _persisted=cached._persisted,
            )
        return None

    def _pending_trace_count_unlocked(self) -> int:
        """Return unsettled pending trace count (caller holds store lock if backed by SwarmSnapshotStore)."""
        mem_only = {
            rid
            for rid, res in self._pending_traces.items()
            if not res.trace.settled
            and not res._persisted
            and rid not in self._persisted_trace_ids
            and rid not in self._deferred_settled_trace_ids
        }
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            disk_ids = set(self.store._list_pending_trace_ids_unlocked()) - self._deferred_settled_trace_ids
            return len(disk_ids | mem_only)
        return len(
            {
                rid
                for rid, res in self._pending_traces.items()
                if not res.trace.settled and rid not in self._deferred_settled_trace_ids
            }
        )

    def pending_trace_count(self) -> int:
        """Return the number of unsettled pending recall traces (in-memory + persisted store)."""
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if self.store.pending_traces_path.exists():
                with self.store._file_lock(exclusive=False):
                    return self._pending_trace_count_unlocked()
        return self._pending_trace_count_unlocked()

    def recall(
        self,
        query: str,
        *,
        top_k: int = 3,
        budget: float = 1.15,
        read_only: bool = False,
        since: str | None = None,
        until: str | None = None,
        tz: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        exclude_tags: Sequence[str] | Set[str] | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
        auto_save: bool | None = None,
    ) -> RecallResult:
        """Retrieve a complementary set of memories via residual multi-hop routing."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if "\x00" in query:
            raise ValueError("Query must not contain null bytes ('\\x00')")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be >= 1")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)):
            raise ValueError(f"budget must be finite and >= 0.0, got {budget!r}")
        try:
            budget_val = float(budget)
        except OverflowError as exc:
            raise ValueError(f"budget is out of range: {budget!r}") from exc
        if not math.isfinite(budget_val) or budget_val < 0.0:
            raise ValueError(f"budget must be finite and >= 0.0, got {budget!r}")
        norm_since, norm_until, since_dt, until_dt = _parse_temporal_bounds(since, until, tz=tz)
        norm_tags = _normalize_tags(tags, field_name="tags")
        norm_exclude_tags = _normalize_tags(exclude_tags, field_name="exclude_tags")
        norm_rw, norm_rhl = _validate_recency_params(recency_weight, recency_half_life_days)
        has_filter = since_dt is not None or until_dt is not None or bool(norm_tags) or bool(norm_exclude_tags)

        def _empty_result(allowed: frozenset[str] | None = None) -> RecallResult:
            empty_dim = self.swarm._dim or getattr(self.embedder, "_dim", None) or 1
            empty_trace = QueryTrace(
                initial_pulse=QueryPulse(np.zeros(empty_dim, dtype=np.float32), budget=budget_val),
                proposals=[],
                read_only=read_only,
                settled=False,
                hops_executed=0,
                spore_bank_scans=0,
                allowed_cell_ids=allowed,
                since=norm_since,
                until=norm_until,
                tags=norm_tags,
                exclude_tags=norm_exclude_tags,
            )
            return RecallResult(
                query=query,
                memories=[],
                trace=empty_trace,
                read_only=read_only,
                recall_id=None,
                since=norm_since,
                until=norm_until,
                tags=norm_tags,
                exclude_tags=norm_exclude_tags,
            )

        if not query.strip() or not _has_meaningful_token(query):
            return _empty_result()

        def _compute_allowed_ids() -> frozenset[str] | None:
            if not has_filter:
                return None
            return frozenset(
                cid
                for cid, c in self.swarm.cells.items()
                if _cell_matches_temporal_bounds(c, since_dt, until_dt)
                and _cell_matches_tags(c, norm_tags, norm_exclude_tags)
            )

        should_save = self.auto_save if auto_save is None else auto_save

        # Pre-embedder zero-match fast path when temporal/tag filters exclude all cells
        if has_filter:
            if (read_only or should_save) and self._store_supports_pending_traces():
                assert isinstance(self.store, SwarmSnapshotStore)
                if self.store.exists():
                    with self.store._file_lock(exclusive=False):
                        self._sync_from_store_unlocked()
            pre_allowed = _compute_allowed_ids()
            if pre_allowed is not None and len(pre_allowed) == 0:
                return _empty_result(allowed=pre_allowed)

        q_vec = self.embedder.embed_query(query)

        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if read_only:
                if self.store.exists():
                    with self.store._file_lock(exclusive=False):
                        self._sync_from_store_unlocked()
                allowed_ids = _compute_allowed_ids()
                trace = self.swarm.propose_chain(
                    QueryPulse(q_vec, budget=budget_val),
                    max_hops=top_k,
                    read_only=True,
                    allowed_cell_ids=allowed_ids,
                    recency_weight=norm_rw,
                    recency_half_life_days=norm_rhl,
                )
                trace.since = norm_since
                trace.until = norm_until
                trace.tags = norm_tags
                trace.exclude_tags = norm_exclude_tags
                return self._build_recall_result(query, trace, read_only=True, recall_id=None, persisted=False)

            if should_save:
                with self.store._file_lock(exclusive=True):
                    self._sync_from_store_unlocked()
                    allowed_ids = _compute_allowed_ids()
                    trace = self.swarm.propose_chain(
                        QueryPulse(q_vec, budget=budget_val),
                        max_hops=top_k,
                        read_only=False,
                        allowed_cell_ids=allowed_ids,
                        recency_weight=norm_rw,
                        recency_half_life_days=norm_rhl,
                    )
                    trace.since = norm_since
                    trace.until = norm_until
                    trace.tags = norm_tags
                    trace.exclude_tags = norm_exclude_tags
                    germinated = any(p.germinated_from_spore for p in trace.proposals)
                    has_hits = len(trace.proposals) > 0
                    rid = f"rc_{secrets.token_hex(6)}" if has_hits else None
                    try:
                        if has_hits or germinated:
                            if not self.store.exists():
                                self.store._sync_vault_unlocked(self.swarm)
                                self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                            elif germinated:
                                self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                        if rid is not None:
                            self.store._save_pending_trace_unlocked(
                                rid,
                                query,
                                trace,
                                max_traces=self.max_pending_traces,
                            )
                    except BaseException:
                        self._safe_rollback_from_store_unlocked()
                        raise
                result = self._build_recall_result(
                    query,
                    trace,
                    read_only=False,
                    recall_id=rid,
                    persisted=rid is not None,
                )
                if rid is not None:
                    self._cache_pending_trace(rid, result, persisted=True)
                return result

        allowed_ids = _compute_allowed_ids()
        trace = self.swarm.propose_chain(
            QueryPulse(q_vec, budget=budget_val),
            max_hops=top_k,
            read_only=read_only,
            allowed_cell_ids=allowed_ids,
            recency_weight=norm_rw,
            recency_half_life_days=norm_rhl,
        )
        trace.since = norm_since
        trace.until = norm_until
        trace.tags = norm_tags
        trace.exclude_tags = norm_exclude_tags
        if not read_only and any(p.germinated_from_spore for p in trace.proposals):
            self._maybe_persist(full=False, auto_save=auto_save)
        result = self._build_recall_result(query, trace, read_only=read_only, recall_id=None, persisted=False)
        if not read_only and len(result) > 0:
            rid = f"rc_{secrets.token_hex(6)}"
            self._cache_pending_trace(rid, result, persisted=False)
        return result

    def feedback(
        self,
        result: RecallResult | QueryTrace | str,
        adopted: Sequence[str] | Set[str] | Mapping[str, float],
        *,
        rejection_penalty: float | None = None,
        auto_save: bool | None = None,
    ) -> Dict[str, float]:
        """Settle post-answer credit assignment (rewards helpful memories, culls stale/noise cells).

        `result` may be a `RecallResult`, a `QueryTrace`, or a `recall_id` string (including one
        persisted to disk by an earlier process or before an MCP server restart).

        `adopted` may be either:
          - A sequence/set of helpful `memory_id`s (or `origin_id`s): marked `1.0`, unchosen trace cells `0.0`.
          - A mapping `{memory_id: weight}` with continuous citation weights in `[0.0, 2.0]`
            (also matches speciated daughter clones by `origin_id`).
        """
        recall_id: str | None = None
        require_disk_claim = False
        if isinstance(result, str):
            rid = result.strip()
            if not rid:
                raise ValueError("recall_id must be a non-empty string")
            resolved = self.get_pending_trace(rid)
            if resolved is None:
                raise KeyError(f"Unknown or already-settled recall_id {rid!r}")
            recall_id = rid
            require_disk_claim = bool(
                self._store_supports_pending_traces()
                and (resolved._persisted or rid in self._persisted_trace_ids or rid not in self._pending_traces)
            )
            trace = resolved.trace
        elif isinstance(result, RecallResult):
            if result.read_only or result.trace.read_only:
                raise ValueError("Cannot settle feedback on a read_only recall result")
            recall_id = result.recall_id
            require_disk_claim = bool(
                recall_id is not None
                and self._store_supports_pending_traces()
                and (result._persisted or recall_id in self._persisted_trace_ids)
            )
            trace = result.trace
        elif isinstance(result, QueryTrace):
            if result.read_only:
                raise ValueError("Cannot settle feedback on a read_only QueryTrace")
            trace = result
        else:
            raise TypeError(
                f"result must be a RecallResult, QueryTrace, or recall_id str, got {type(result).__name__}"
            )

        if isinstance(adopted, (str, bytes)):
            raise TypeError(
                "adopted must be a sequence/set of memory IDs or a {memory_id: weight} mapping, not a bare str"
            )
        if isinstance(result, RecallResult) and (result._dismissed or result.trace.settled):
            raise ValueError("Cannot settle feedback on an already-settled or dismissed recall result")
        if trace.settled:
            raise ValueError("QueryTrace has already been settled")
        if not trace.proposals and recall_id is None:
            trace.settled = True
            return {}

        if isinstance(adopted, Mapping):
            raw_weights: Dict[str, float] = {}
            for k, v in adopted.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"Adoption weight for {k!r} must be a finite number, got {v!r}")
                try:
                    fv = float(v)
                except OverflowError as exc:
                    raise ValueError(f"Adoption weight for {k!r} is out of range: {v!r}") from exc
                if not math.isfinite(fv) or not (0.0 <= fv <= 2.0):
                    raise ValueError(f"Adoption weight for {k!r} must be finite and in [0.0, 2.0], got {v!r}")
                raw_weights[str(k)] = fv
            adopted_mapping: Dict[str, float] | None = raw_weights
            adopted_set: Set[str] | None = None
        else:
            adopted_mapping = None
            adopted_set = {str(x) for x in adopted}

        eff_penalty_raw = (
            resolve_mode_profile(self.mode).default_rejection_penalty
            if rejection_penalty is None
            else rejection_penalty
        )
        if isinstance(eff_penalty_raw, bool) or not isinstance(eff_penalty_raw, (int, float)):
            raise ValueError(f"rejection_penalty must be finite and >= 0.0, got {eff_penalty_raw!r}")
        try:
            eff_penalty = float(eff_penalty_raw)
        except OverflowError as exc:
            raise ValueError(f"rejection_penalty is out of range: {eff_penalty_raw!r}") from exc
        if not math.isfinite(eff_penalty) or eff_penalty < 0.0:
            raise ValueError(f"rejection_penalty must be finite and >= 0.0, got {eff_penalty_raw!r}")

        def _build_weights(active_trace: QueryTrace) -> Dict[str, float]:
            if adopted_mapping is not None:
                weights = dict(adopted_mapping)
                for prop in active_trace.proposals:
                    cid = prop.cell.cell_id
                    oid = prop.cell.origin_id or cid
                    if cid not in weights and oid in adopted_mapping:
                        weights[cid] = adopted_mapping[oid]
                return weights
            assert adopted_set is not None
            weights = {}
            for prop in active_trace.proposals:
                cid = prop.cell.cell_id
                oid = prop.cell.origin_id or cid
                weights[cid] = 1.0 if (cid in adopted_set or oid in adopted_set) else 0.0
            return weights

        should_save = self.auto_save if auto_save is None else auto_save

        # Transactional disk-backed settlement (eliminates cross-process lost updates & replay)
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            with self.store._file_lock(exclusive=True):
                reloaded = self._sync_from_store_unlocked()
                active_trace = trace
                if require_disk_claim and recall_id is not None:
                    loaded_disk = self.store._load_pending_trace_unlocked(recall_id, self.swarm)
                    if loaded_disk is None:
                        self._pending_traces.pop(recall_id, None)
                        self._persisted_trace_ids.discard(recall_id)
                        raise KeyError(f"Unknown or already-settled recall_id {recall_id!r}")
                    _, active_trace = loaded_disk
                elif reloaded:
                    active_trace = self._rebind_trace_to_live_swarm(trace)

                eff_penalty_synced = (
                    resolve_mode_profile(self.mode).default_rejection_penalty
                    if rejection_penalty is None
                    else eff_penalty
                )
                payouts = self.swarm.settle_feedback(
                    active_trace,
                    adoption_weights=_build_weights(active_trace),
                    rejection_penalty=eff_penalty_synced,
                )
                try:
                    if not self.store.exists():
                        self.store._sync_vault_unlocked(self.swarm)
                    # Record tombstone atomically inside cells.json so even a subsequent
                    # failure deleting pending_traces.npz can NEVER permit double-settlement.
                    self._store_rev = self.store._save_state_only_unlocked(
                        self.swarm,
                        record_settled_trace_ids=[recall_id] if recall_id is not None else None,
                    )
                except BaseException:
                    # Roll back in-memory swarm to match uncommitted disk state
                    self._safe_rollback_from_store_unlocked()
                    raise

                # State + tombstone are durably committed; clean up pending_traces.npz best-effort
                if recall_id is not None:
                    try:
                        self.store._delete_pending_trace_unlocked(recall_id)
                    except OSError:
                        pass
                    trace.settled = True
                    self._pending_traces.pop(recall_id, None)
                    self._persisted_trace_ids.discard(recall_id)
                    self._deferred_settled_trace_ids.discard(recall_id)
            return payouts

        # In-memory / auto_save=False / custom-store settlement
        try:
            payouts = self.swarm.settle_feedback(
                trace,
                adoption_weights=_build_weights(trace),
                rejection_penalty=eff_penalty,
            )
            if not should_save and recall_id is not None and require_disk_claim:
                # Defer disk deletion until `save()` commits the mutated state (prevents trace loss)
                self._deferred_settled_trace_ids.add(recall_id)
            else:
                self._maybe_persist(full=False, auto_save=auto_save)
        finally:
            if recall_id is not None and trace.settled:
                self._pending_traces.pop(recall_id, None)
                self._persisted_trace_ids.discard(recall_id)
        return payouts

    def sleep(self, dt: float = 1.0, *, auto_save: bool | None = None) -> Dict[str, int]:
        """Run metabolic crowding rent, sporulation, immune amnesty, and sleep bypass replay."""
        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                self.swarm.step_metabolism(dt=dt)
                bypasses = self.swarm.run_sleep_replay()
                try:
                    if not self.store.exists():
                        self.store._sync_vault_unlocked(self.swarm)
                    self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                except BaseException:
                    self._safe_rollback_from_store_unlocked()
                    raise
                stats = self._compute_status_unlocked()
                stats["bypasses_created"] = bypasses
                stats["amnestied_spores"] = self.swarm.last_sleep_amnestied
                return stats

        self.swarm.step_metabolism(dt=dt)
        bypasses = self.swarm.run_sleep_replay()
        self._maybe_persist(full=False, auto_save=auto_save)
        stats = self._compute_status_unlocked()
        stats["bypasses_created"] = bypasses
        stats["amnestied_spores"] = self.swarm.last_sleep_amnestied
        return stats

    def _compute_status_unlocked(self) -> Dict[str, int]:
        active = 0
        spores = 0
        quarantined = 0
        clones = 0
        tubes = 0
        origins: Set[str] = set()
        for c in self.swarm.cells.values():
            origins.add(c.origin_id or c.cell_id)
            if c.generation > 0 and "#" in c.cell_id:
                clones += 1
            if c.state == CellState.ACTIVE:
                active += 1
                tubes += len(c.tubes)
            else:
                spores += 1
                if c.rejection_count >= 2:
                    quarantined += 1
        return {
            "unique_origins": len(origins),
            "total_cells": len(self.swarm.cells),
            "active_cells": active,
            "dormant_spores": spores,
            "quarantined_spores": quarantined,
            "specialized_clones": clones,
            "mycelial_tubes": tubes,
        }

    def status(self) -> Dict[str, Any]:
        """Return swarm health metrics (active cells, spores, quarantined spores, clones, tubes, warnings)."""
        pending_count: int | None = None
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if self.store.exists() or self.store.pending_traces_path.exists():
                with self.store._file_lock(exclusive=False):
                    if self.store.exists():
                        self._sync_from_store_unlocked()
                    try:
                        pending_count = self._pending_trace_count_unlocked()
                    except ValueError:
                        pending_count = None
            else:
                pending_count = self._pending_trace_count_unlocked()
        else:
            pending_count = self._pending_trace_count_unlocked()

        metrics: Dict[str, Any] = dict(self._compute_status_unlocked())
        warnings_list: List[str] = []
        if pending_count is not None and pending_count >= PENDING_TRACE_WARNING_THRESHOLD:
            warnings_list.append(_format_pending_trace_warning(pending_count, self.max_pending_traces))
        metrics["warnings"] = warnings_list
        return metrics

    def dismiss_trace(self, recall_id: str) -> bool:
        """Discard a pending `recall_id` with ZERO feedback signal (no reward, no penalty, no strikes).

        When backed by a `SwarmSnapshotStore`, removes the persisted trace entry immediately
        regardless of `auto_save` without mutating swarm cell state.
        """
        if not isinstance(recall_id, str) or not recall_id.strip():
            raise ValueError("recall_id must be a non-empty string")
        rid = recall_id.strip()
        if rid in self._deferred_settled_trace_ids:
            return False

        cached = self._pending_traces.get(rid)
        was_persisted = rid in self._persisted_trace_ids or (cached is not None and cached._persisted)
        need_disk = self._store_supports_pending_traces() and (was_persisted or cached is None)

        removed_disk = False
        if need_disk:
            assert isinstance(self.store, SwarmSnapshotStore)
            # Perform disk deletion BEFORE mutating in-memory caches so errors preserve consistency
            removed_disk = self.store.delete_pending_trace(rid)

        removed_mem = False
        popped = self._pending_traces.pop(rid, None)
        if popped is not None and not popped.trace.settled and not popped._dismissed:
            popped._dismissed = True
            popped.trace.settled = True
            removed_mem = True
        self._persisted_trace_ids.discard(rid)

        if was_persisted and self._store_supports_pending_traces():
            return removed_disk
        return removed_disk or removed_mem

    def clear_pending_traces(self) -> int:
        """Discard all unsettled pending recall traces with ZERO feedback signal.

        When backed by a `SwarmSnapshotStore`, removes the persisted pending-trace archive
        immediately regardless of `auto_save` without mutating swarm cell state.
        """
        disk_cleared = 0
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            # Perform disk cleanup BEFORE mutating in-memory caches so errors preserve consistency
            disk_cleared = self.store.clear_pending_traces(
                exclude_ids=set(self._deferred_settled_trace_ids)
            )

        mem_only_count = 0
        for rid, res in list(self._pending_traces.items()):
            is_mem_only = (
                not res.trace.settled
                and not res._dismissed
                and not res._persisted
                and rid not in self._persisted_trace_ids
                and rid not in self._deferred_settled_trace_ids
            )
            if is_mem_only:
                mem_only_count += 1
            res._dismissed = True
            res.trace.settled = True
        self._pending_traces.clear()
        self._persisted_trace_ids.clear()
        return disk_cleared + mem_only_count

    def list_pending_traces(self) -> List[Dict[str, Any]]:
        """Return summaries of all unsettled pending recall traces (disk + memory-only)."""
        summaries: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            for item in self.store.list_pending_trace_summaries():
                rid = str(item["recall_id"])
                if rid in self._deferred_settled_trace_ids:
                    continue
                summaries.append(item)
                seen.add(rid)
        for rid, res in self._pending_traces.items():
            if (
                rid in seen
                or res.trace.settled
                or res._persisted
                or rid in self._persisted_trace_ids
                or rid in self._deferred_settled_trace_ids
            ):
                continue
            summaries.append(
                {
                    "recall_id": rid,
                    "query": res.query,
                    "created_at": None,
                    "memory_ids": list(res.ids),
                }
            )
            seen.add(rid)
        return summaries

    def list_memories(
        self,
        *,
        state: str = "all",
        since: str | None = None,
        until: str | None = None,
        tz: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        exclude_tags: Sequence[str] | Set[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """Inspect memories filtered by lifecycle state, ISO-8601 `since`/`until` bounds, and optional tags."""
        valid_states = ("all", "active", "spores", "dormant", "quarantined")
        if not isinstance(state, str) or state.strip().lower() not in valid_states:
            raise ValueError(f"state must be one of {valid_states}, got {state!r}")
        filt = state.strip().lower()

        _, _, since_dt, until_dt = _parse_temporal_bounds(since, until, tz=tz)
        norm_tags = _normalize_tags(tags, field_name="tags")
        norm_exclude_tags = _normalize_tags(exclude_tags, field_name="exclude_tags")

        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if self.store.exists():
                with self.store._file_lock(exclusive=False):
                    self._sync_from_store_unlocked()

        rows: List[Dict[str, Any]] = []
        for cid in sorted(self.swarm.cells.keys()):
            c = self.swarm.cells[cid]
            lifecycle = _cell_lifecycle(c)

            if filt == "active" and lifecycle != "active":
                continue
            if filt == "spores" and c.state != CellState.SPORE:
                continue
            if filt == "dormant" and lifecycle != "dormant":
                continue
            if filt == "quarantined" and lifecycle != "quarantined":
                continue

            if not _cell_matches_temporal_bounds(c, since_dt, until_dt):
                continue
            if not _cell_matches_tags(c, norm_tags, norm_exclude_tags):
                continue

            rows.append(
                {
                    "memory_id": c.cell_id,
                    "origin_id": c.origin_id or c.cell_id,
                    "state": c.state.value,
                    "lifecycle": lifecycle,
                    "energy": round(float(c.energy), 6),
                    "rejection_count": int(c.rejection_count),
                    "adoption_count": int(c.adoption_count),
                    "dormant_sleep_cycles": int(c.dormant_sleep_cycles),
                    "generation": int(c.generation),
                    "tubes": len(c.tubes) if c.state == CellState.ACTIVE else 0,
                    "created_at": c.created_at,
                    "tags": list(c.tags),
                    "superseded_by": c.superseded_by,
                    "content": c.content,
                }
            )
        return rows

    def _apply_revive_unlocked(
        self,
        memory_ids: Sequence[str],
        *,
        initial_energy: float,
        reset_receptor: bool,
    ) -> List[Dict[str, Any]]:
        deduped: List[str] = []
        seen: Set[str] = set()
        for raw_id in memory_ids:
            mid = _validate_memory_id(raw_id)
            if mid not in seen:
                seen.add(mid)
                deduped.append(mid)

        # Pre-validate existence and ActiveCloneCapInv across the entire batch before mutating
        missing = [mid for mid in deduped if mid not in self.swarm.cells]
        if missing:
            raise KeyError(f"Unknown memory_id(s): {missing}")

        active_per_origin: Dict[str, int] = {}
        for c in self.swarm.cells.values():
            if c.state == CellState.ACTIVE:
                oid = c.origin_id or c.cell_id
                active_per_origin[oid] = active_per_origin.get(oid, 0) + 1

        planned_add_per_origin: Dict[str, int] = {}
        for mid in deduped:
            cell = self.swarm.cells[mid]
            if cell.state == CellState.SPORE:
                oid = cell.origin_id or cell.cell_id
                planned_add_per_origin[oid] = planned_add_per_origin.get(oid, 0) + 1
                if active_per_origin.get(oid, 0) + planned_add_per_origin[oid] > self.swarm.max_clones_per_doc:
                    raise ValueError(
                        f"Cannot revive {mid!r}: origin {oid!r} would exceed max_clones_per_doc "
                        f"({self.swarm.max_clones_per_doc})"
                    )

        energy_val = min(float(initial_energy), self.swarm.max_energy)
        results: List[Dict[str, Any]] = []
        for mid in deduped:
            cell = self.swarm.cells[mid]
            prev_state = cell.state.value
            was_spore = cell.state == CellState.SPORE

            cell.state = CellState.ACTIVE
            if not was_spore and not reset_receptor:
                cell.energy = min(max(float(cell.energy), energy_val), self.swarm.max_energy)
                cell.delta_energy = min(max(float(cell.delta_energy), energy_val), 1.5 * self.swarm.max_energy)
            else:
                cell.energy = energy_val
                cell.delta_energy = energy_val
            cell.motility = 1.0
            cell.rejection_count = 0
            cell.dormant_sleep_cycles = 0
            cell.superseded_by = None
            cell.shear_strain = 0.0
            cell.mean_shear_vec = np.zeros(cell.dim, dtype=np.float32)
            cell.strain_dipole = np.zeros(cell.dim, dtype=np.float32)
            if reset_receptor:
                cell.receptor_vec = cell.core_vec.copy()
                cell.home_query_vec = None
                cell.home_core_affinity = -1.0
                cell.adoption_count = 0

            if not self.swarm._cache_dirty:
                if was_spore:
                    self.swarm._soa_remove_spore(mid)
                    self.swarm._soa_add_active(cell)
                else:
                    idx = self.swarm._active_index.get(mid)
                    if idx is not None:
                        self.swarm._active_receptors[idx] = cell.receptor_vec
                    else:
                        self.swarm._cache_dirty = True

            results.append(
                {
                    "memory_id": cell.cell_id,
                    "origin_id": cell.origin_id or cell.cell_id,
                    "previous_state": prev_state,
                    "state": cell.state.value,
                    "energy": round(float(cell.energy), 6),
                    "rejection_count": int(cell.rejection_count),
                }
            )
        return results

    def revive_many(
        self,
        memory_ids: Sequence[str],
        *,
        initial_energy: float = 0.85,
        reset_receptor: bool = True,
        auto_save: bool | None = None,
    ) -> List[Dict[str, Any]]:
        """Atomically revive one or more dormant/quarantined memories back to ACTIVE."""
        if isinstance(memory_ids, (str, bytes)):
            raise TypeError("memory_ids must be a sequence of memory ID strings, not a bare str")
        if not memory_ids:
            raise ValueError("memory_ids must not be empty")
        if isinstance(initial_energy, bool) or not isinstance(initial_energy, (int, float)):
            raise ValueError(f"initial_energy must be a finite number, got {initial_energy!r}")
        try:
            e_val = float(initial_energy)
        except OverflowError as exc:
            raise ValueError(f"initial_energy is out of range: {initial_energy!r}") from exc
        if not math.isfinite(e_val) or not (1e-5 <= e_val <= self.swarm.max_energy):
            raise ValueError(f"initial_energy must be finite and in [1e-5, {self.swarm.max_energy}], got {initial_energy!r}")

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                if e_val > self.swarm.max_energy:
                    raise ValueError(
                        f"initial_energy must be finite and in [1e-5, {self.swarm.max_energy}], got {initial_energy!r}"
                    )
                res = self._apply_revive_unlocked(
                    memory_ids,
                    initial_energy=e_val,
                    reset_receptor=reset_receptor,
                )
                try:
                    if not self.store.exists():
                        self.store._sync_vault_unlocked(self.swarm)
                    self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                except BaseException:
                    self._safe_rollback_from_store_unlocked()
                    raise
                return res

        res = self._apply_revive_unlocked(
            memory_ids,
            initial_energy=e_val,
            reset_receptor=reset_receptor,
        )
        self._maybe_persist(full=False, auto_save=auto_save)
        return res

    def revive(
        self,
        memory_id: str,
        *,
        initial_energy: float = 0.85,
        reset_receptor: bool = True,
        auto_save: bool | None = None,
    ) -> Dict[str, Any]:
        """Revive a dormant or immune-quarantined memory back to ACTIVE (`rejection_count=0`)."""
        return self.revive_many(
            [memory_id],
            initial_energy=initial_energy,
            reset_receptor=reset_receptor,
            auto_save=auto_save,
        )[0]

    def _apply_retire_unlocked(
        self,
        memory_ids: Sequence[str],
        *,
        quarantine: bool,
        superseded_by: str | None = None,
        include_clones: bool = False,
    ) -> List[Dict[str, Any]]:
        deduped: List[str] = []
        seen: Set[str] = set()
        for raw_id in memory_ids:
            mid = _validate_memory_id(raw_id)
            if mid not in seen:
                seen.add(mid)
                deduped.append(mid)

        missing = [mid for mid in deduped if mid not in self.swarm.cells]
        if missing:
            raise KeyError(f"Unknown memory_id(s): {missing}")

        norm_sup_by: str | None = None
        if superseded_by is not None:
            norm_sup_by = _validate_memory_id(superseded_by)
            if not quarantine:
                raise ValueError("superseded_by requires quarantine=True")
            target_cell = self.swarm.cells.get(norm_sup_by)
            if target_cell is None:
                raise KeyError(f"Unknown superseded_by memory_id {norm_sup_by!r}")
            if target_cell.state != CellState.ACTIVE:
                raise ValueError(
                    f"superseded_by target {norm_sup_by!r} must be ACTIVE (got {target_cell.state.value})"
                )

        targets = list(deduped)
        if include_clones:
            target_origins: Set[str] = {
                (self.swarm.cells[mid].origin_id or self.swarm.cells[mid].cell_id) for mid in deduped
            }
            seen_t = set(targets)
            for cid, c in self.swarm.cells.items():
                if (
                    cid not in seen_t
                    and c.state == CellState.ACTIVE
                    and (c.origin_id or c.cell_id) in target_origins
                ):
                    targets.append(cid)
                    seen_t.add(cid)

        if norm_sup_by is not None and norm_sup_by in set(targets):
            raise ValueError(f"memory_id {norm_sup_by!r} cannot supersede itself")

        retired_ids: Set[str] = set()
        results: List[Dict[str, Any]] = []
        for mid in targets:
            cell = self.swarm.cells[mid]
            prev_state = cell.state.value
            self.swarm._sporulate_cell(cell)
            cell.rejection_count = max(cell.rejection_count, 3) if quarantine else 0
            cell.dormant_sleep_cycles = 0
            if norm_sup_by is not None:
                cell.superseded_by = norm_sup_by
            elif not quarantine:
                cell.superseded_by = None
            retired_ids.add(mid)
            results.append(
                {
                    "memory_id": cell.cell_id,
                    "origin_id": cell.origin_id or cell.cell_id,
                    "previous_state": prev_state,
                    "state": cell.state.value,
                    "quarantined": bool(quarantine),
                    "rejection_count": int(cell.rejection_count),
                    "superseded_by": cell.superseded_by,
                }
            )
        if retired_ids:
            self.swarm._purge_incoming_tubes(retired_ids)
        return results

    def retire_many(
        self,
        memory_ids: Sequence[str],
        *,
        quarantine: bool = True,
        superseded_by: str | None = None,
        include_clones: bool | None = None,
        auto_save: bool | None = None,
    ) -> List[Dict[str, Any]]:
        """Atomically retire one or more memories to SPORE (quarantined by default so they won't wake).

        Pass `superseded_by=<active_memory_id>` to link retired memories to an already-stored
        canonical revision (requires `quarantine=True`; defaults `include_clones=True` to sweep
        active sibling `#clone`s of retired origins).
        """
        if isinstance(memory_ids, (str, bytes)):
            raise TypeError("memory_ids must be a sequence of memory ID strings, not a bare str")
        if not memory_ids:
            raise ValueError("memory_ids must not be empty")
        if not isinstance(quarantine, bool):
            raise TypeError(f"quarantine must be a bool, got {type(quarantine).__name__}")
        if include_clones is not None and not isinstance(include_clones, bool):
            raise TypeError(f"include_clones must be a bool or None, got {type(include_clones).__name__}")
        if superseded_by is not None:
            _validate_memory_id(superseded_by)
            if not quarantine:
                raise ValueError("superseded_by requires quarantine=True")
        eff_include_clones = (superseded_by is not None) if include_clones is None else include_clones

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                res = self._apply_retire_unlocked(
                    memory_ids,
                    quarantine=quarantine,
                    superseded_by=superseded_by,
                    include_clones=eff_include_clones,
                )
                try:
                    if not self.store.exists():
                        self.store._sync_vault_unlocked(self.swarm)
                    self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                except BaseException:
                    self._safe_rollback_from_store_unlocked()
                    raise
                return res

        res = self._apply_retire_unlocked(
            memory_ids,
            quarantine=quarantine,
            superseded_by=superseded_by,
            include_clones=eff_include_clones,
        )
        self._maybe_persist(full=False, auto_save=auto_save)
        return res

    def retire(
        self,
        memory_id: str,
        *,
        quarantine: bool = True,
        superseded_by: str | None = None,
        include_clones: bool | None = None,
        auto_save: bool | None = None,
    ) -> Dict[str, Any]:
        """Retire a memory to SPORE (`quarantine=True` sets `rejection_count>=3`; `False` keeps it wakeable).

        Optionally link to an already-stored active revision via `superseded_by`.
        """
        return self.retire_many(
            [memory_id],
            quarantine=quarantine,
            superseded_by=superseded_by,
            include_clones=include_clones,
            auto_save=auto_save,
        )[0]

    def save(self, path: str | Path | None = None) -> Path:
        """Persist immutable Vault + lightweight dynamic State snapshot (and pending traces) to disk."""
        if path is not None:
            store = SwarmSnapshotStore(path)
            if self.store is None:
                self.store = store
        elif self.store is not None:
            store = self.store
        else:
            raise ValueError("Provide a snapshot path or initialize LivingMemory with store=...")

        is_primary_store = (
            isinstance(self.store, SwarmSnapshotStore)
            and store.root_dir.resolve() == self.store.root_dir.resolve()
        )
        if isinstance(store, SwarmSnapshotStore):
            with store._file_lock(exclusive=True):
                store._sync_vault_unlocked(self.swarm)
                deferred = sorted(self._deferred_settled_trace_ids) if is_primary_store else []
                rev = store._save_state_only_unlocked(
                    self.swarm,
                    record_settled_trace_ids=deferred or None,
                )
                batch: List[Tuple[str, str, QueryTrace]] = []
                for rid, res in self._pending_traces.items():
                    if res.trace.settled or res.read_only:
                        continue
                    if is_primary_store and (res._persisted or rid in self._persisted_trace_ids):
                        continue
                    batch.append((rid, res.query, res.trace))
                if batch or deferred:
                    store._save_pending_traces_batch_unlocked(
                        batch,
                        delete_ids=set(deferred) if deferred else None,
                        max_traces=self.max_pending_traces,
                    )
                if is_primary_store:
                    self._store_rev = rev
                    self._deferred_settled_trace_ids.clear()
                    for rid, _, _ in batch:
                        if rid in self._pending_traces:
                            self._pending_traces[rid]._persisted = True
                            self._persisted_trace_ids.add(rid)
        else:
            store.save(self.swarm)
        return store.root_dir

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        embedder: Embedder | str | None = None,
        embed_model: str | None = None,
        embed_url: str | None = None,
        spore_index: SporeIndex | None = None,
        auto_save: bool = False,
        dim: int | None = None,
        max_pending_traces: int = 64,
    ) -> "LivingMemory":
        """Load an existing two-tier AHS snapshot from disk.

        Note: snapshots store vectors and swarm state, not embedder credentials/provider names.
        When reloading a store created with a cloud or local neural embedder, pass the matching
        `embedder` (e.g., `LivingMemory.load(path, embedder="ollama", embed_model="bge-m3")`).
        """
        if dim is not None and dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        store = SwarmSnapshotStore(path)
        if not store.exists():
            raise FileNotFoundError(f"No LivingMemory snapshot found at {store.root_dir}")
        swarm = store.load(spore_index=spore_index)
        inferred_dim = swarm._dim
        if inferred_dim is None and store.vault_meta_path.exists():
            vault_meta = json.loads(store.vault_meta_path.read_text(encoding="utf-8"))
            raw_dim = int(vault_meta.get("dim") or 0)
            inferred_dim = raw_dim if raw_dim > 0 else None
        if dim is not None and inferred_dim is not None and dim != inferred_dim:
            raise ValueError(
                f"Requested dim ({dim}) does not match stored snapshot dim ({inferred_dim})"
            )
        if embedder is None and swarm.germination_threshold >= 0.40:
            warnings.warn(
                "Loaded snapshot uses dense-neural thresholds (germination_threshold >= 0.40) "
                "but no embedder was provided; defaulting to LocalHashingEmbedder. "
                "Pass embedder='openai' / 'gemini' / 'ollama' / 'fastembed' / 'hf' or your custom Embedder.",
                UserWarning,
                stacklevel=2,
            )
        resolved_dim = inferred_dim if inferred_dim is not None else dim
        emb = _resolve_embedder(embedder, dim=resolved_dim, model=embed_model, base_url=embed_url)
        loaded_mem = cls(
            embedder=emb,
            swarm=swarm,
            store=store,
            auto_save=auto_save,
            max_pending_traces=max_pending_traces,
        )
        loaded_mem._store_rev = store.last_loaded_rev
        return loaded_mem

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        embedder: Embedder | str | None = None,
        embed_model: str | None = None,
        embed_url: str | None = None,
        mode: MemoryMode | str | None = None,
        spore_index: SporeIndex | None = None,
        auto_save: bool = True,
        dim: int | None = None,
        max_pending_traces: int = 64,
    ) -> "LivingMemory":
        """Open an existing snapshot or initialize a new persistent memory store.

        Pass the matching `embedder` when re-opening a cloud or local neural-embedder store.
        """
        store = SwarmSnapshotStore(path)
        if store.exists():
            loaded = cls.load(
                path,
                embedder=embedder,
                embed_model=embed_model,
                embed_url=embed_url,
                spore_index=spore_index,
                auto_save=auto_save,
                dim=dim,
                max_pending_traces=max_pending_traces,
            )
            if mode is not None:
                requested = resolve_mode_profile(mode).name
                if requested != loaded.mode:
                    warnings.warn(
                        f"Opened existing snapshot with saved mode={loaded.mode!r}, ignoring requested mode={requested!r}.",
                        UserWarning,
                        stacklevel=2,
                    )
            return loaded
        return cls(
            embedder=embedder,
            embed_model=embed_model,
            embed_url=embed_url,
            mode=mode,
            spore_index=spore_index,
            store=store,
            auto_save=auto_save,
            dim=dim,
            max_pending_traces=max_pending_traces,
        )


# Public ergonomic alias requested for agentic frameworks
AgentMemory = LivingMemory
