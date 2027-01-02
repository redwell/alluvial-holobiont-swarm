"""End-to-end RAG pipeline uniting chunking, embeddings, AHS routing, and credit assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Sequence, Set
import warnings

from .chunker import MarkdownChunker
from .embeddings import Embedder, GeminiEmbedder, LocalHashingEmbedder, OpenAIEmbedder
from .index import SporeIndex
from .llm import ExtractiveCitationGenerator, LLMGenerator
from .models import (
    CellState,
    KnowledgeCell,
    QueryPulse,
    QueryTrace,
    _cell_matches_tags,
    _normalize_tags,
    _validate_iso_timestamp,
    _validate_recency_params,
)
from .presets import (
    MemoryMode,
    build_swarm_for_mode,
    has_inprocess_threadpool,
    is_dense_neural_embedder,
    resolve_mode_profile,
)
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm


def _is_dense_neural_embedder(embedder: Embedder) -> bool:
    """Detect dense neural embedders (including CachedEmbedder wrappers) that exhibit anisotropic cones."""
    return is_dense_neural_embedder(embedder)


def _default_swarm_for_embedder(
    embedder: Embedder,
    *,
    mode: MemoryMode | str | None = None,
    spore_index: SporeIndex | None = None,
) -> AlluvialHolobiontSwarm:
    return build_swarm_for_mode(embedder, mode=mode, spore_index=spore_index)


@dataclass
class RAGResponse:
    """Transparent RAG execution result exposing swarm routing & credit-assignment feedback."""

    question: str
    answer: str
    candidate_cells: List[KnowledgeCell]
    citations: Dict[str, float] = field(default_factory=dict)
    settled_payouts: Dict[str, float] = field(default_factory=dict)
    germinated_ids: List[str] = field(default_factory=list)
    top_score: float = 0.0
    settled: bool = True
    settlement_skipped_reason: str | None = None

    @property
    def adopted_cell_ids(self) -> List[str]:
        return [cid for cid, w in self.citations.items() if w > 0.05]

    @property
    def rejected_free_rider_ids(self) -> List[str]:
        return [cid for cid, w in self.citations.items() if w <= 0.05]


def _validate_doc_id(doc_id: object) -> str:
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if doc_id != doc_id.strip():
        raise ValueError("doc_id must not have leading or trailing whitespace")
    if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in doc_id):
        raise ValueError("doc_id must not contain control characters or null bytes")
    if "#clone" in doc_id:
        raise ValueError("doc_id must not contain reserved delimiter '#clone'")
    return doc_id


def _validate_doc_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"Document text must be a str, got {type(text).__name__}")
    if "\x00" in text:
        raise ValueError("Document text must not contain null bytes ('\\x00')")
    return text


class AHSRAGPipeline:
    """High-level Swarm Knowledge Management RAG pipeline."""

    def __init__(
        self,
        swarm: AlluvialHolobiontSwarm | None = None,
        embedder: Embedder | None = None,
        generator: LLMGenerator | None = None,
        chunker: MarkdownChunker | None = None,
        store: SwarmSnapshotStore | None = None,
        *,
        mode: MemoryMode | str | None = None,
        spore_index: SporeIndex | None = None,
    ) -> None:
        if swarm is not None and mode is not None:
            raise ValueError("Cannot specify both 'swarm' and 'mode'; configure mode on the swarm directly")
        if swarm is not None and spore_index is not None:
            raise ValueError("Cannot specify both 'swarm' and 'spore_index'; pass spore_index to AlluvialHolobiontSwarm")
        self.embedder = embedder or LocalHashingEmbedder(dim=256)
        self.swarm = swarm or _default_swarm_for_embedder(
            self.embedder,
            mode=mode,
            spore_index=spore_index,
        )
        self.swarm._avoid_blas_threads = has_inprocess_threadpool(self.embedder)
        self.generator = generator or ExtractiveCitationGenerator()
        self.chunker = chunker or MarkdownChunker(max_chars=500, overlap_chars=60)
        self.store = store

    @classmethod
    def open_or_create(
        cls,
        store_dir: str | Path,
        *,
        embedder: Embedder | None = None,
        generator: LLMGenerator | None = None,
        chunker: MarkdownChunker | None = None,
        mode: MemoryMode | str | None = None,
        spore_index: SporeIndex | None = None,
    ) -> "AHSRAGPipeline":
        store = SwarmSnapshotStore(store_dir)
        emb = embedder or LocalHashingEmbedder(dim=256)
        if store.exists():
            swarm = store.load(spore_index=spore_index)
            if mode is not None:
                requested = resolve_mode_profile(mode).name
                if requested != swarm.mode:
                    warnings.warn(
                        f"Opened existing snapshot with saved mode={swarm.mode!r}, ignoring requested mode={requested!r}.",
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            swarm = _default_swarm_for_embedder(emb, mode=mode, spore_index=spore_index)
        return cls(swarm=swarm, embedder=emb, generator=generator, chunker=chunker, store=store)

    def ingest_document(
        self,
        doc_id: str,
        text: str,
        *,
        initial_energy: float = 0.85,
        created_at: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        persist: bool = True,
    ) -> List[KnowledgeCell]:
        doc_id = _validate_doc_id(doc_id)
        text = _validate_doc_text(text)
        ts = _validate_iso_timestamp(created_at, field_name="created_at") if created_at is not None else None
        norm_tags = _normalize_tags(tags, field_name="tags")
        chunks = self.chunker.chunk_document(doc_id, text)
        if not chunks:
            return []
        vecs = self.embedder.embed_documents([c.content for c in chunks])
        items = [(c.chunk_id, c.content, vecs[idx]) for idx, c in enumerate(chunks)]
        created = self.swarm.release_documents_batch(
            items,
            initial_energy=initial_energy,
            created_at=ts,
            tags_list=[norm_tags] * len(items) if norm_tags else None,
        )
        if persist and self.store is not None:
            self.store.save(self.swarm)
        return created

    def ingest_path(
        self,
        path: str | Path,
        *,
        extensions: tuple[str, ...] = (".md", ".txt"),
        initial_energy: float = 0.85,
        created_at: str | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        persist: bool = True,
    ) -> List[KnowledgeCell]:
        ts = _validate_iso_timestamp(created_at, field_name="created_at") if created_at is not None else None
        norm_tags = _normalize_tags(tags, field_name="tags")
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")

        files: List[Path] = []
        if target.is_file():
            files.append(target)
        else:
            for p in sorted(target.rglob("*")):
                if p.is_file() and p.suffix.lower() in extensions:
                    files.append(p)

        base = target if target.is_dir() else target.parent
        loaded_docs: List[tuple[str, str]] = []
        for f in files:
            rel_id = _validate_doc_id(str(f.relative_to(base)) if f != target else f.name)
            text = _validate_doc_text(f.read_text(encoding="utf-8"))
            loaded_docs.append((rel_id, text))

        all_created: List[KnowledgeCell] = []
        for rel_id, text in loaded_docs:
            created = self.ingest_document(
                rel_id,
                text,
                initial_energy=initial_energy,
                created_at=ts,
                tags=norm_tags,
                persist=False,
            )
            all_created.extend(created)

        if persist and self.store is not None and all_created:
            self.store.save(self.swarm)
        return all_created

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        budget: float = 1.15,
        settle_credit: bool = True,
        min_confidence: float | None = None,
        rejection_penalty: float | None = None,
        tags: Sequence[str] | Set[str] | None = None,
        exclude_tags: Sequence[str] | Set[str] | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
        persist_state: bool = True,
    ) -> RAGResponse:
        if not isinstance(question, str):
            raise TypeError(f"question must be a str, got {type(question).__name__}")
        if "\x00" in question:
            raise ValueError("Question must not contain null bytes ('\\x00')")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
        if not isinstance(settle_credit, bool):
            raise TypeError(f"settle_credit must be a bool, got {type(settle_credit).__name__}")
        norm_tags = _normalize_tags(tags, field_name="tags")
        norm_exclude_tags = _normalize_tags(exclude_tags, field_name="exclude_tags")
        norm_rw, norm_rhl = _validate_recency_params(recency_weight, recency_half_life_days)
        min_conf_val: float | None = None
        if min_confidence is not None:
            if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)):
                raise ValueError(f"min_confidence must be a finite number in [0.0, 1.0], got {min_confidence!r}")
            try:
                min_conf_val = float(min_confidence)
            except OverflowError as exc:
                raise ValueError(f"min_confidence is out of range: {min_confidence!r}") from exc
            if not math.isfinite(min_conf_val) or not (0.0 <= min_conf_val <= 1.0):
                raise ValueError(f"min_confidence must be finite and in [0.0, 1.0], got {min_confidence!r}")

        allowed_ids: frozenset[str] | None = None
        if norm_tags or norm_exclude_tags:
            allowed_ids = frozenset(
                cid
                for cid, c in self.swarm.cells.items()
                if _cell_matches_tags(c, norm_tags, norm_exclude_tags)
            )
        if allowed_ids is not None and len(allowed_ids) == 0:
            import numpy as np

            empty_dim = self.swarm._dim or getattr(self.embedder, "_dim", None) or 1
            trace = QueryTrace(
                initial_pulse=QueryPulse(np.zeros(empty_dim, dtype=np.float32), budget=budget),
                proposals=[],
                read_only=not settle_credit,
                allowed_cell_ids=allowed_ids,
                tags=norm_tags,
                exclude_tags=norm_exclude_tags,
            )
        else:
            q_vec = self.embedder.embed_query(question)
            trace = self.swarm.propose_chain(
                QueryPulse(q_vec, budget=budget),
                max_hops=top_k,
                read_only=not settle_credit,
                allowed_cell_ids=allowed_ids,
                recency_weight=norm_rw,
                recency_half_life_days=norm_rhl,
            )
            trace.tags = norm_tags
            trace.exclude_tags = norm_exclude_tags
        top_score = float(trace.proposals[0].cos_align) if trace.proposals else 0.0
        low_confidence = bool(
            settle_credit and trace.proposals and min_conf_val is not None and top_score < min_conf_val
        )

        def _revert_transient_germinations() -> None:
            for p in trace.proposals:
                if p.germinated_from_spore:
                    self.swarm._sporulate_cell(p.cell)

        # Revert transient spore germination BEFORE invoking generator.generate() on low-confidence
        # queries so a failing LLM call can never leak unverified spores as ACTIVE.
        if low_confidence:
            _revert_transient_germinations()

        try:
            citation_result = self.generator.generate(question, trace.cells)
        except BaseException:
            if settle_credit and not low_confidence:
                _revert_transient_germinations()
            raise

        germinated_ids = (
            [p.cell.cell_id for p in trace.proposals if p.germinated_from_spore]
            if (settle_credit and not low_confidence)
            else []
        )
        settled_payouts: Dict[str, float] = {}
        settled = False
        settlement_skipped_reason: str | None = None

        if not settle_credit:
            settlement_skipped_reason = "disabled"
        elif not trace.proposals:
            settlement_skipped_reason = "no_candidates"
        elif low_confidence:
            assert min_conf_val is not None
            settlement_skipped_reason = f"low_confidence ({top_score:.3f} < {min_conf_val:.3f})"
        else:
            eff_penalty = (
                resolve_mode_profile(getattr(self.swarm, "mode", "agent")).default_rejection_penalty
                if rejection_penalty is None
                else rejection_penalty
            )
            settled_payouts = self.swarm.settle_feedback(
                trace,
                citation_result.citations,
                rejection_penalty=eff_penalty,
            )
            settled = True
            if persist_state and self.store is not None:
                # Fast state-only checkpoint (unless speciation added new cells with existing origins, still zero new origins!)
                if not self.store.exists():
                    self.store.save(self.swarm)
                else:
                    self.store.save_state_only(self.swarm)

        return RAGResponse(
            question=question,
            answer=citation_result.answer,
            candidate_cells=trace.cells,
            citations=citation_result.citations,
            settled_payouts=settled_payouts,
            germinated_ids=germinated_ids,
            top_score=top_score,
            settled=settled,
            settlement_skipped_reason=settlement_skipped_reason,
        )

    def sleep_and_metabolize(self, dt: float = 1.0, persist_state: bool = True) -> Dict[str, int]:
        self.swarm.step_metabolism(dt=dt)
        bypasses = self.swarm.run_sleep_replay()
        if persist_state and self.store is not None and self.store.exists():
            self.store.save_state_only(self.swarm)
        stats = self.status()
        stats["bypasses_created"] = bypasses
        stats["amnestied_spores"] = self.swarm.last_sleep_amnestied
        return stats

    def status(self) -> Dict[str, int]:
        active = 0
        spores = 0
        clones = 0
        tubes = 0
        origins: set[str] = set()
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
