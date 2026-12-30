"""High-level Agent Long-Term Memory facade (`LivingMemory` / `AgentMemory`).

Provides a 5-line Python API over `AlluvialHolobiontSwarm` and `SwarmSnapshotStore`:
    remember() -> recall() -> feedback() -> sleep() -> save() / load()
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import secrets
from typing import Dict, Iterator, List, Mapping, Sequence, Set, Tuple
import warnings

from .embeddings import Embedder, resolve_embedder
from .index import SporeIndex
from .models import CellState, QueryHopProposal, QueryPulse, QueryTrace
from .pipeline import _default_swarm_for_embedder
from .presets import MemoryMode, resolve_mode_profile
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


def _validate_memory_id(memory_id: object) -> str:
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValueError("memory_id must be a non-empty string")
    if memory_id != memory_id.strip():
        raise ValueError("memory_id must not have leading or trailing whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in memory_id):
        raise ValueError("memory_id must not contain control characters or null bytes")
    return memory_id


@dataclass
class RecallResult:
    """Result returned by `LivingMemory.recall()`, carrying the trace for credit settlement."""

    query: str
    memories: List[MemoryHit]
    trace: QueryTrace
    read_only: bool = False
    recall_id: str | None = None
    _persisted: bool = field(default=False, repr=False, compare=False)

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

    @property
    def mode(self) -> str:
        """Active workload preset mode ('agent', 'wiki', or 'strict')."""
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
                )
            )
        return QueryTrace(
            initial_pulse=trace.initial_pulse,
            proposals=rebound,
            read_only=trace.read_only,
            settled=trace.settled,
            hops_executed=trace.hops_executed,
            spore_bank_scans=trace.spore_bank_scans,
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

    def remember(
        self,
        content: str,
        *,
        memory_id: str | None = None,
        initial_energy: float = 0.85,
        auto_save: bool | None = None,
    ) -> str:
        """Store a new atomic memory with zero write-time LLM calls.

        AHS origins are immutable: to revise an existing fact, store the updated
        version under a new `memory_id` so the immune system can supersede the old cell.
        Returns the assigned `memory_id`.
        """
        if not content or not content.strip():
            raise ValueError("Memory content must not be empty")
        if memory_id is not None:
            memory_id = _validate_memory_id(memory_id)

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            # Fail fast on obvious duplicate before paying embedding cost
            if memory_id is not None and memory_id in self._known_ids():
                raise ValueError(
                    f"memory_id {memory_id!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                )
            vec = self.embedder.embed_documents([content])[0]
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                reserved = self._known_ids_unlocked()
                if memory_id is None:
                    mid = self._next_memory_id(reserved)
                else:
                    if memory_id in reserved:
                        raise ValueError(
                            f"memory_id {memory_id!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                        )
                    mid = memory_id
                self.swarm.release_document(mid, content, vec, initial_energy=initial_energy)
                try:
                    self.store._sync_vault_unlocked(self.swarm)
                    self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                except BaseException:
                    self._safe_rollback_from_store_unlocked()
                    raise
            return mid

        reserved = self._known_ids()
        if memory_id is None:
            mid = self._next_memory_id(reserved)
        else:
            mid = memory_id
            if mid in reserved:
                raise ValueError(
                    f"memory_id {mid!r} already exists; AHS memories are immutable origins—use a new memory_id for revisions"
                )
        vec = self.embedder.embed_documents([content])[0]
        self.swarm.release_document(mid, content, vec, initial_energy=initial_energy)
        self._maybe_persist(full=True, auto_save=auto_save)
        return mid

    def remember_many(
        self,
        items: Sequence[str | tuple[str, str]],
        *,
        initial_energy: float = 0.85,
        auto_save: bool | None = None,
    ) -> List[str]:
        """Batch-store memories as `(memory_id, content)` tuples or plain `content` strings."""
        if isinstance(items, (str, bytes)):
            raise TypeError(
                "items must be a sequence of memory strings or (memory_id, content) tuples, not a bare str"
            )
        if not items:
            return []

        parsed_entries: List[Tuple[str | None, str]] = []
        seen_explicit: Set[str] = set()
        for entry in items:
            if isinstance(entry, tuple):
                if len(entry) != 2:
                    raise ValueError(f"Expected (memory_id, content) 2-tuple, got length {len(entry)}")
                raw_mid, text = entry
                mid = _validate_memory_id(raw_mid)
                if mid in seen_explicit:
                    raise ValueError(
                        f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                    )
                seen_explicit.add(mid)
            else:
                mid = None
                text = entry
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Memory content for {mid!r} must not be empty")
            parsed_entries.append((mid, text))

        should_save = self.auto_save if auto_save is None else auto_save
        if should_save and self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            pre_reserved = self._known_ids()
            for mid, _ in parsed_entries:
                if mid is not None and mid in pre_reserved:
                    raise ValueError(
                        f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                    )
            texts = [text for _, text in parsed_entries]
            vecs = self.embedder.embed_documents(texts)
            with self.store._file_lock(exclusive=True):
                self._sync_from_store_unlocked()
                reserved = self._known_ids_unlocked()
                next_seq = self._id_seq
                ids: List[str] = []
                for mid, _ in parsed_entries:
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
                            if assigned not in reserved:
                                break
                    reserved.add(assigned)
                    ids.append(assigned)
                self._id_seq = next_seq
                batch = [(ids[i], texts[i], vecs[i]) for i in range(len(ids))]
                self.swarm.release_documents_batch(batch, initial_energy=initial_energy)
                try:
                    self.store._sync_vault_unlocked(self.swarm)
                    self._store_rev = self.store._save_state_only_unlocked(self.swarm)
                except BaseException:
                    self._safe_rollback_from_store_unlocked()
                    raise
            return ids

        ids = []
        texts = []
        reserved = self._known_ids()
        next_seq = self._id_seq
        for mid, text in parsed_entries:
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
                    if assigned not in reserved:
                        break
            reserved.add(assigned)
            ids.append(assigned)
            texts.append(text)

        self._id_seq = next_seq
        vecs = self.embedder.embed_documents(texts)
        batch = [(ids[i], texts[i], vecs[i]) for i in range(len(ids))]
        self.swarm.release_documents_batch(batch, initial_energy=initial_energy)
        self._maybe_persist(full=True, auto_save=auto_save)
        return ids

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
            )
            for idx, p in enumerate(trace.proposals)
        ]
        return RecallResult(
            query=query,
            memories=hits,
            trace=trace,
            read_only=read_only,
            recall_id=recall_id,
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
                _persisted=cached._persisted,
            )
        return None

    def pending_trace_count(self) -> int:
        """Return the number of unsettled pending recall traces (in-memory + persisted store)."""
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
            disk_ids = set(self.store.list_pending_trace_ids()) - self._deferred_settled_trace_ids
            return len(disk_ids | mem_only)
        return len(
            {
                rid
                for rid, res in self._pending_traces.items()
                if not res.trace.settled and rid not in self._deferred_settled_trace_ids
            }
        )

    def recall(
        self,
        query: str,
        *,
        top_k: int = 3,
        budget: float = 1.15,
        read_only: bool = False,
        auto_save: bool | None = None,
    ) -> RecallResult:
        """Retrieve a complementary set of memories via residual multi-hop routing."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be >= 1")
        q_vec = self.embedder.embed_query(query)
        should_save = self.auto_save if auto_save is None else auto_save

        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if read_only:
                if self.store.exists():
                    with self.store._file_lock(exclusive=False):
                        self._sync_from_store_unlocked()
                trace = self.swarm.propose_chain(
                    QueryPulse(q_vec, budget=budget),
                    max_hops=top_k,
                    read_only=True,
                )
                return self._build_recall_result(query, trace, read_only=True, recall_id=None, persisted=False)

            if should_save:
                with self.store._file_lock(exclusive=True):
                    self._sync_from_store_unlocked()
                    trace = self.swarm.propose_chain(
                        QueryPulse(q_vec, budget=budget),
                        max_hops=top_k,
                        read_only=False,
                    )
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

        trace = self.swarm.propose_chain(
            QueryPulse(q_vec, budget=budget),
            max_hops=top_k,
            read_only=read_only,
        )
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
        return {
            "unique_origins": len(origins),
            "total_cells": len(self.swarm.cells),
            "active_cells": active,
            "dormant_spores": spores,
            "specialized_clones": clones,
            "mycelial_tubes": tubes,
        }

    def status(self) -> Dict[str, int]:
        """Return swarm health metrics (active cells, dormant spores, clones, mycelial tubes)."""
        if self._store_supports_pending_traces():
            assert isinstance(self.store, SwarmSnapshotStore)
            if self.store.exists():
                with self.store._file_lock(exclusive=False):
                    self._sync_from_store_unlocked()
        return self._compute_status_unlocked()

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
