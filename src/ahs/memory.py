"""High-level Agent Long-Term Memory facade (`LivingMemory` / `AgentMemory`).

Provides a 5-line Python API over `AlluvialHolobiontSwarm` and `SwarmSnapshotStore`:
    remember() -> recall() -> feedback() -> sleep() -> save() / load()
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Sequence, Set
import warnings

from .embeddings import Embedder, resolve_embedder
from .index import SporeIndex
from .models import CellState, QueryPulse, QueryTrace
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


@dataclass
class RecallResult:
    """Result returned by `LivingMemory.recall()`, carrying the trace for credit settlement."""

    query: str
    memories: List[MemoryHit]
    trace: QueryTrace
    read_only: bool = False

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
    ) -> None:
        if swarm is not None and mode is not None:
            raise ValueError("Cannot specify both 'swarm' and 'mode'")
        if swarm is not None and spore_index is not None:
            raise ValueError("Cannot specify both 'swarm' and 'spore_index'; pass spore_index to AlluvialHolobiontSwarm")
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
        self._id_seq: int = len(self.swarm.cells)

    @property
    def mode(self) -> str:
        """Active workload preset mode ('agent', 'wiki', or 'strict')."""
        return getattr(self.swarm, "mode", self._mode_profile.name)

    def _known_ids(self) -> Set[str]:
        known: Set[str] = set(self.swarm.cells.keys())
        for c in self.swarm.cells.values():
            if c.origin_id:
                known.add(c.origin_id)
        if self.store is not None and self.store.vault_meta_path.exists():
            vault_meta = json.loads(self.store.vault_meta_path.read_text(encoding="utf-8"))
            known.update(str(k) for k in vault_meta.get("origins", {}).keys())
        return known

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
        reserved = self._known_ids()
        if memory_id is None:
            mid = self._next_memory_id(reserved)
        else:
            if not isinstance(memory_id, str) or not memory_id.strip():
                raise ValueError("memory_id must be a non-empty string")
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

        ids: List[str] = []
        texts: List[str] = []
        reserved: Set[str] = self._known_ids()
        next_seq = self._id_seq
        for entry in items:
            if isinstance(entry, tuple):
                if len(entry) != 2:
                    raise ValueError(f"Expected (memory_id, content) 2-tuple, got length {len(entry)}")
                mid, text = entry
                if not isinstance(mid, str) or not mid.strip():
                    raise ValueError("memory_id must be a non-empty string")
                if mid in reserved:
                    raise ValueError(
                        f"memory_id {mid!r} already exists or is duplicated; AHS memories are immutable origins"
                    )
            else:
                text = entry
                while True:
                    next_seq += 1
                    mid = f"mem_{next_seq:04d}"
                    if mid not in reserved:
                        break
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Memory content for {mid!r} must not be empty")
            reserved.add(mid)
            ids.append(mid)
            texts.append(text)

        self._id_seq = next_seq
        vecs = self.embedder.embed_documents(texts)
        batch = [(ids[i], texts[i], vecs[i]) for i in range(len(ids))]
        self.swarm.release_documents_batch(batch, initial_energy=initial_energy)
        self._maybe_persist(full=True, auto_save=auto_save)
        return ids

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
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        q_vec = self.embedder.embed_query(query)
        trace = self.swarm.propose_chain(
            QueryPulse(q_vec, budget=budget),
            max_hops=top_k,
            read_only=read_only,
        )
        if not read_only and any(p.germinated_from_spore for p in trace.proposals):
            self._maybe_persist(full=False, auto_save=auto_save)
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
        return RecallResult(query=query, memories=hits, trace=trace, read_only=read_only)

    def feedback(
        self,
        result: RecallResult | QueryTrace,
        adopted: Sequence[str] | Set[str] | Mapping[str, float],
        *,
        rejection_penalty: float | None = None,
        auto_save: bool | None = None,
    ) -> Dict[str, float]:
        """Settle post-answer credit assignment (rewards helpful memories, culls stale/noise cells).

        `adopted` may be either:
          - A sequence/set of helpful `memory_id`s (or `origin_id`s): marked `1.0`, unchosen trace cells `0.0`.
          - A mapping `{memory_id: weight}` with continuous citation weights in `[0.0, 1.0]`
            (also matches speciated daughter clones by `origin_id`).
        """
        if isinstance(result, RecallResult):
            if result.read_only or result.trace.read_only:
                raise ValueError("Cannot settle feedback on a read_only recall result")
            trace = result.trace
        else:
            if result.read_only:
                raise ValueError("Cannot settle feedback on a read_only QueryTrace")
            trace = result

        if isinstance(adopted, (str, bytes)):
            raise TypeError(
                "adopted must be a sequence/set of memory IDs or a {memory_id: weight} mapping, not a bare str"
            )

        if isinstance(adopted, Mapping):
            raw_weights = {str(k): float(v) for k, v in adopted.items()}
            weights = dict(raw_weights)
            for prop in trace.proposals:
                cid = prop.cell.cell_id
                oid = prop.cell.origin_id or cid
                if cid not in weights and oid in raw_weights:
                    weights[cid] = raw_weights[oid]
        else:
            adopted_set = {str(x) for x in adopted}
            weights = {}
            for prop in trace.proposals:
                cid = prop.cell.cell_id
                oid = prop.cell.origin_id or cid
                weights[cid] = 1.0 if (cid in adopted_set or oid in adopted_set) else 0.0

        eff_penalty = (
            resolve_mode_profile(self.mode).default_rejection_penalty
            if rejection_penalty is None
            else rejection_penalty
        )
        payouts = self.swarm.settle_feedback(
            trace,
            adoption_weights=weights,
            rejection_penalty=eff_penalty,
        )
        self._maybe_persist(full=False, auto_save=auto_save)
        return payouts

    def sleep(self, dt: float = 1.0, *, auto_save: bool | None = None) -> Dict[str, int]:
        """Run metabolic crowding rent, sporulation, immune amnesty, and sleep bypass replay."""
        self.swarm.step_metabolism(dt=dt)
        bypasses = self.swarm.run_sleep_replay()
        self._maybe_persist(full=False, auto_save=auto_save)
        stats = self.status()
        stats["bypasses_created"] = bypasses
        stats["amnestied_spores"] = self.swarm.last_sleep_amnestied
        return stats

    def status(self) -> Dict[str, int]:
        """Return swarm health metrics (active cells, dormant spores, clones, mycelial tubes)."""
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

    def save(self, path: str | Path | None = None) -> Path:
        """Persist immutable Vault + lightweight dynamic State snapshot to disk."""
        if path is not None:
            store = SwarmSnapshotStore(path)
            if self.store is None:
                self.store = store
        elif self.store is not None:
            store = self.store
        else:
            raise ValueError("Provide a snapshot path or initialize LivingMemory with store=...")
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
        return cls(embedder=emb, swarm=swarm, store=store, auto_save=auto_save)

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
        )


# Public ergonomic alias requested for agentic frameworks
AgentMemory = LivingMemory
