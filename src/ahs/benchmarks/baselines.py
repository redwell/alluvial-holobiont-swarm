"""Baseline RAG retrievers for comparative evaluation against AHS."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, List, Tuple

import numpy as np

from ..models import Vector, VectorLike, normalize


class BaseRetriever(ABC):
    """Unified benchmark interface for dynamic document ingestion and top-k retrieval."""

    name: str

    @abstractmethod
    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        """Ingest a single document fragment."""

    def ingest_batch(
        self,
        items: Iterable[Tuple[str, str, VectorLike]],
        timestamp: int = 0,
    ) -> None:
        for doc_id, content, vec in items:
            self.ingest(doc_id, content, vec, timestamp=timestamp)

    @abstractmethod
    def retrieve(self, query_vec: VectorLike, top_k: int = 3, timestamp: int = 0) -> List[str]:
        """Return up to top_k document origin IDs."""

    def step_maintenance(self, timestamp: int = 0) -> None:
        """Optional periodic maintenance hook (no-op for static baselines)."""

    @property
    @abstractmethod
    def active_search_pool_size(self) -> int:
        """Number of candidate entries actively scanned during normal queries."""


class StaticTopKRAG(BaseRetriever):
    """Standard static vector DB retrieval using cosine similarity top-k."""

    name = "Static Top-K Vector RAG"

    def __init__(self) -> None:
        self._doc_ids: List[str] = []
        self._vecs: List[Vector] = []
        self._mat: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dirty: bool = True

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        self._doc_ids.append(doc_id)
        self._vecs.append(normalize(vec))
        self._dirty = True

    def _ensure_matrix(self) -> None:
        if self._dirty:
            self._mat = (
                np.vstack(self._vecs).astype(np.float32, copy=False)
                if self._vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._dirty = False

    def retrieve(self, query_vec: VectorLike, top_k: int = 3, timestamp: int = 0) -> List[str]:
        if not self._doc_ids:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        sims = self._mat @ q
        k = min(top_k, len(self._doc_ids))
        top_idx = np.argsort(-sims)[:k]
        return [self._doc_ids[int(i)] for i in top_idx]

    @property
    def active_search_pool_size(self) -> int:
        return len(self._doc_ids)


class RecencyWeightedRAG(BaseRetriever):
    """Vector similarity blended with exponential time-decay recency bonus.

    Common production heuristic for handling document revisions, at the cost
    of susceptibility to fresh noise logs and forgetting old foundational runbooks.
    """

    name = "Recency-Weighted RAG"

    def __init__(self, recency_weight: float = 0.25, decay_rate: float = 0.015) -> None:
        self.recency_weight = recency_weight
        self.decay_rate = decay_rate
        self._doc_ids: List[str] = []
        self._vecs: List[Vector] = []
        self._timestamps: List[int] = []
        self._mat: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._ts_arr: np.ndarray = np.empty((0,), dtype=np.float32)
        self._dirty: bool = True

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        self._doc_ids.append(doc_id)
        self._vecs.append(normalize(vec))
        self._timestamps.append(timestamp)
        self._dirty = True

    def _ensure_matrix(self) -> None:
        if self._dirty:
            if self._vecs:
                self._mat = np.vstack(self._vecs).astype(np.float32, copy=False)
                self._ts_arr = np.asarray(self._timestamps, dtype=np.float32)
            else:
                self._mat = np.empty((0, 0), dtype=np.float32)
                self._ts_arr = np.empty((0,), dtype=np.float32)
            self._dirty = False

    def retrieve(self, query_vec: VectorLike, top_k: int = 3, timestamp: int = 0) -> List[str]:
        if not self._doc_ids:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        sims = self._mat @ q
        ages = np.maximum(0.0, float(timestamp) - self._ts_arr)
        freshness = np.exp(-self.decay_rate * ages)
        scores = (1.0 - self.recency_weight) * sims + self.recency_weight * freshness
        k = min(top_k, len(self._doc_ids))
        top_idx = np.argsort(-scores)[:k]
        return [self._doc_ids[int(i)] for i in top_idx]

    @property
    def active_search_pool_size(self) -> int:
        return len(self._doc_ids)


class StaticGraphMMRRAG(BaseRetriever):
    """Static similarity-graph neighbor expansion + Maximal Marginal Relevance (MMR).

    Combines 1-hop static entity/chunk similarity graph propagation with MMR
    diversity penalty to reduce redundant chunks, but still relies on frozen
    initial coordinates without usage-driven receptor drift or metabolic pruning.
    """

    name = "Static Graph + MMR RAG"

    def __init__(
        self,
        mmr_lambda: float = 0.65,
        edge_threshold: float = 0.35,
        graph_boost: float = 0.15,
    ) -> None:
        self.mmr_lambda = mmr_lambda
        self.edge_threshold = edge_threshold
        self.graph_boost = graph_boost
        self._doc_ids: List[str] = []
        self._vecs: List[Vector] = []
        self._neighbors: Dict[int, List[Tuple[int, float]]] = {}
        self._mat: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dirty: bool = True

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        u = normalize(vec)
        new_idx = len(self._doc_ids)
        self._neighbors[new_idx] = []

        if self._vecs:
            self._ensure_matrix()
            sims = self._mat @ u
            # Link static edges in complementary/moderate similarity band [edge_threshold, 0.85]
            hit_indices = np.flatnonzero((sims >= self.edge_threshold) & (sims <= 0.85))
            if hit_indices.size > 8:
                hit_indices = hit_indices[np.argsort(-sims[hit_indices])[:8]]
            for idx_val in hit_indices:
                j = int(idx_val)
                w = float(sims[j])
                self._neighbors[new_idx].append((j, w))
                self._neighbors[j].append((new_idx, w))

        self._doc_ids.append(doc_id)
        self._vecs.append(u)
        self._dirty = True

    def _ensure_matrix(self) -> None:
        if self._dirty:
            self._mat = (
                np.vstack(self._vecs).astype(np.float32, copy=False)
                if self._vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._dirty = False

    def retrieve(self, query_vec: VectorLike, top_k: int = 3, timestamp: int = 0) -> List[str]:
        if not self._doc_ids:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        base_sims = self._mat @ q

        selected: List[int] = []
        k = min(top_k, len(self._doc_ids))

        for _ in range(k):
            scores = self.mmr_lambda * base_sims.copy()
            if selected:
                # 1-hop static graph propagation from already selected seeds
                for s_idx in selected:
                    for nb_idx, edge_w in self._neighbors.get(s_idx, ()):
                        scores[nb_idx] += self.graph_boost * edge_w

                # MMR redundancy penalty against already selected vectors
                sel_mat = self._mat[selected]
                redundancy = np.max(self._mat @ sel_mat.T, axis=1)
                scores -= (1.0 - self.mmr_lambda) * np.maximum(0.0, redundancy)
                for s_idx in selected:
                    scores[s_idx] = -1e9

            best_idx = int(np.argmax(scores))
            selected.append(best_idx)

        return [self._doc_ids[i] for i in selected]

    @property
    def active_search_pool_size(self) -> int:
        return len(self._doc_ids)
