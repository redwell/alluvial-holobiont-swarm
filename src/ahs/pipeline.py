"""End-to-end RAG pipeline uniting chunking, embeddings, AHS routing, and credit assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .chunker import MarkdownChunker
from .embeddings import Embedder, GeminiEmbedder, LocalHashingEmbedder, OpenAIEmbedder
from .llm import ExtractiveCitationGenerator, LLMGenerator
from .models import CellState, KnowledgeCell, QueryPulse
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm


def _is_dense_neural_embedder(embedder: Embedder) -> bool:
    """Detect dense neural embedders (including CachedEmbedder wrappers) that exhibit anisotropic cones."""
    target: object = embedder
    while hasattr(target, "inner"):
        target = getattr(target, "inner")
    return isinstance(target, (OpenAIEmbedder, GeminiEmbedder))


def _default_swarm_for_embedder(embedder: Embedder) -> AlluvialHolobiontSwarm:
    if _is_dense_neural_embedder(embedder):
        # Step 1 Out-of-Sample calibrated defaults for anisotropic dense neural embedding spaces (OpenAI / Gemini)
        return AlluvialHolobiontSwarm(
            canopy_absorption_threshold=0.28,
            germination_threshold=0.44,
            residual_damping=0.35,
            budget_decay=0.90,
            cone_preserving=True,
        )
    return AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.12,
        germination_threshold=0.15,
        residual_damping=1.0,
        budget_decay=0.65,
        cone_preserving=True,
    )


@dataclass
class RAGResponse:
    """Transparent RAG execution result exposing swarm routing & credit-assignment feedback."""

    question: str
    answer: str
    candidate_cells: List[KnowledgeCell]
    citations: Dict[str, float] = field(default_factory=dict)
    settled_payouts: Dict[str, float] = field(default_factory=dict)
    germinated_ids: List[str] = field(default_factory=list)

    @property
    def adopted_cell_ids(self) -> List[str]:
        return [cid for cid, w in self.citations.items() if w > 0.05]

    @property
    def rejected_free_rider_ids(self) -> List[str]:
        return [cid for cid, w in self.citations.items() if w <= 0.05]


class AHSRAGPipeline:
    """High-level Swarm Knowledge Management RAG pipeline."""

    def __init__(
        self,
        swarm: AlluvialHolobiontSwarm | None = None,
        embedder: Embedder | None = None,
        generator: LLMGenerator | None = None,
        chunker: MarkdownChunker | None = None,
        store: SwarmSnapshotStore | None = None,
    ) -> None:
        self.embedder = embedder or LocalHashingEmbedder(dim=256)
        self.swarm = swarm or _default_swarm_for_embedder(self.embedder)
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
    ) -> "AHSRAGPipeline":
        store = SwarmSnapshotStore(store_dir)
        emb = embedder or LocalHashingEmbedder(dim=256)
        if store.exists():
            swarm = store.load()
        else:
            swarm = _default_swarm_for_embedder(emb)
        return cls(swarm=swarm, embedder=emb, generator=generator, chunker=chunker, store=store)

    def ingest_document(
        self,
        doc_id: str,
        text: str,
        *,
        initial_energy: float = 0.85,
        persist: bool = True,
    ) -> List[KnowledgeCell]:
        chunks = self.chunker.chunk_document(doc_id, text)
        if not chunks:
            return []
        vecs = self.embedder.embed_texts([c.content for c in chunks])
        items = [(c.chunk_id, c.content, vecs[idx]) for idx, c in enumerate(chunks)]
        created = self.swarm.release_documents_batch(items, initial_energy=initial_energy)
        if persist and self.store is not None:
            self.store.save(self.swarm)
        return created

    def ingest_path(
        self,
        path: str | Path,
        *,
        extensions: tuple[str, ...] = (".md", ".txt"),
        initial_energy: float = 0.85,
        persist: bool = True,
    ) -> List[KnowledgeCell]:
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

        all_created: List[KnowledgeCell] = []
        base = target if target.is_dir() else target.parent
        for f in files:
            rel_id = str(f.relative_to(base)) if f != target else f.name
            text = f.read_text(encoding="utf-8")
            created = self.ingest_document(rel_id, text, initial_energy=initial_energy, persist=False)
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
        persist_state: bool = True,
    ) -> RAGResponse:
        q_vec = self.embedder.embed_query(question)
        trace = self.swarm.propose_chain(QueryPulse(q_vec, budget=budget), max_hops=top_k)
        germinated_ids = [p.cell.cell_id for p in trace.proposals if p.germinated_from_spore]

        citation_result = self.generator.generate(question, trace.cells)
        settled_payouts: Dict[str, float] = {}
        if settle_credit and trace.proposals:
            settled_payouts = self.swarm.settle_feedback(trace, citation_result.citations)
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
        )

    def sleep_and_metabolize(self, dt: float = 1.0, persist_state: bool = True) -> Dict[str, int]:
        self.swarm.step_metabolism(dt=dt)
        bypasses = self.swarm.run_sleep_replay()
        if persist_state and self.store is not None and self.store.exists():
            self.store.save_state_only(self.swarm)
        stats = self.status()
        stats["bypasses_created"] = bypasses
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
