"""Baseline RAG retrievers for comparative evaluation against AHS."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from ..models import Vector, VectorLike, normalize


_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+")


def _tokenize_bm25(text: str) -> List[str]:
    """Multilingual zero-dependency tokenizer (ASCII alphanumeric words + CJK character bigrams)."""
    lowered = text.lower()
    tokens: List[str] = _ASCII_TOKEN_RE.findall(lowered)
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


def _validate_finite_positive(name: str, value: float, *, allow_zero: bool = False) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    return fval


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
    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        """Return up to top_k document origin IDs without mutating retriever state."""

    def record_access(self, doc_ids: Sequence[str], timestamp: int = 0) -> None:
        """Optional online-traffic access hook for stateful memory baselines (no-op in read_only eval)."""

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

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        if not self._doc_ids or top_k <= 0:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        sims = self._mat @ q
        k = min(top_k, len(self._doc_ids))
        top_idx = np.argsort(-sims, kind="stable")[:k]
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
        self.recency_weight = _validate_finite_positive("recency_weight", recency_weight, allow_zero=True)
        if self.recency_weight > 1.0:
            raise ValueError(f"recency_weight must be in [0, 1], got {recency_weight!r}")
        self.decay_rate = _validate_finite_positive("decay_rate", decay_rate, allow_zero=True)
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

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        if not self._doc_ids or top_k <= 0:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        sims = self._mat @ q
        ages = np.maximum(0.0, float(timestamp) - self._ts_arr)
        freshness = np.exp(-self.decay_rate * ages)
        scores = (1.0 - self.recency_weight) * sims + self.recency_weight * freshness
        k = min(top_k, len(self._doc_ids))
        top_idx = np.argsort(-scores, kind="stable")[:k]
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

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        if not self._doc_ids or top_k <= 0:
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


class BM25HybridRAG(BaseRetriever):
    """Sparse Okapi BM25 + Dense Vector Reciprocal Rank Fusion (RRF) hybrid retriever."""

    name = "BM25 + Dense Hybrid (RRF)"

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        rrf_pool: int = 60,
    ) -> None:
        self.k1 = _validate_finite_positive("k1", k1)
        self.b = _validate_finite_positive("b", b, allow_zero=True)
        if self.b > 1.0:
            raise ValueError(f"b must be in [0, 1], got {b!r}")
        if int(rrf_k) <= 0:
            raise ValueError(f"rrf_k must be > 0, got {rrf_k!r}")
        if int(rrf_pool) <= 0:
            raise ValueError(f"rrf_pool must be > 0, got {rrf_pool!r}")
        self.rrf_k = int(rrf_k)
        self.rrf_pool = int(rrf_pool)

        self._doc_ids: List[str] = []
        self._doc_texts: List[str] = []
        self._vecs: List[Vector] = []
        self._doc_lens: List[int] = []
        self._total_len: int = 0
        self._postings: Dict[str, List[Tuple[int, int]]] = {}
        self._mat: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dirty: bool = True

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        idx = len(self._doc_ids)
        self._doc_ids.append(doc_id)
        self._doc_texts.append(content)
        self._vecs.append(normalize(vec))

        toks = _tokenize_bm25(content)
        self._doc_lens.append(len(toks))
        self._total_len += len(toks)
        tf_counts = Counter(toks)
        for term, tf in tf_counts.items():
            self._postings.setdefault(term, []).append((idx, tf))
        self._dirty = True

    def _ensure_matrix(self) -> None:
        if self._dirty:
            self._mat = (
                np.vstack(self._vecs).astype(np.float32, copy=False)
                if self._vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._dirty = False

    def _bm25_scores(self, query_text: str) -> Dict[int, float]:
        n_docs = len(self._doc_ids)
        if n_docs == 0:
            return {}
        q_terms = _tokenize_bm25(query_text)
        if not q_terms:
            return {}
        avgdl = max(1.0, self._total_len / float(n_docs))
        scores: Dict[int, float] = {}
        # Deduplicate query terms with query-term frequency weighting (standard Okapi BM25)
        for term, qtf in Counter(q_terms).items():
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            if idf <= 0.0:
                continue
            for doc_idx, tf in postings:
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                contrib = qtf * idf * ((tf * (self.k1 + 1.0)) / denom)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib
        return scores

    def retrieve_indices_with_scores(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[Tuple[int, float]]:
        n_docs = len(self._doc_ids)
        if n_docs == 0 or top_k <= 0:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        dense_sims = self._mat @ q

        pool = min(n_docs, max(self.rrf_pool, top_k * 4))
        dense_top = np.argsort(-dense_sims, kind="stable")[:pool]

        rrf_scores: Dict[int, float] = {}
        for rank_0, idx_val in enumerate(dense_top):
            i = int(idx_val)
            rrf_scores[i] = rrf_scores.get(i, 0.0) + (1.0 / (self.rrf_k + rank_0 + 1))

        if query_text:
            bm25 = self._bm25_scores(query_text)
            if bm25:
                bm25_sorted = sorted(bm25.items(), key=lambda kv: (-kv[1], kv[0]))[:pool]
                for rank_0, (doc_idx, _) in enumerate(bm25_sorted):
                    rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (self.rrf_k + rank_0 + 1))

        ranked = sorted(
            rrf_scores.items(),
            key=lambda kv: (-kv[1], -float(dense_sims[kv[0]]), kv[0]),
        )
        return ranked[: min(top_k, len(ranked))]

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        ranked = self.retrieve_indices_with_scores(
            query_vec, top_k=top_k, timestamp=timestamp, query_text=query_text
        )
        return [self._doc_ids[idx] for idx, _ in ranked]

    def get_doc_text(self, idx: int) -> str:
        return self._doc_texts[idx]

    def get_doc_id(self, idx: int) -> str:
        return self._doc_ids[idx]

    @property
    def active_search_pool_size(self) -> int:
        return len(self._doc_ids)


class CrossEncoderReranker(ABC):
    """Cross-encoder relevance scorer over (query_text, doc_text) pairs."""

    model_name: str

    @abstractmethod
    def score_pairs(self, query_text: str, doc_texts: Sequence[str]) -> List[float]:
        """Return relevance scores aligned 1:1 with doc_texts (higher is more relevant)."""

    @property
    def estimated_ms_per_pair(self) -> float | None:
        """Optional true uncached inference latency per (query, doc) pair in milliseconds."""
        return None


class LexicalOverlapReranker(CrossEncoderReranker):
    """Deterministic zero-dependency reranker for offline unit tests (penalizes empty/TBD stubs)."""

    model_name = "offline-lexical-reranker"
    _STUB_RE = re.compile(r"\b(?:tbd|todo|wip|placeholder|coming soon|under construction)\b", re.IGNORECASE)

    def score_pairs(self, query_text: str, doc_texts: Sequence[str]) -> List[float]:
        q_toks = set(_tokenize_bm25(query_text))
        out: List[float] = []
        for doc in doc_texts:
            d_toks = _tokenize_bm25(doc)
            if not d_toks or not q_toks:
                out.append(0.0)
                continue
            d_set = set(d_toks)
            overlap = len(q_toks & d_set) / float(len(q_toks))
            len_bonus = min(1.0, len(d_toks) / 30.0)
            stub_pen = 0.5 if (len(doc) < 180 and self._STUB_RE.search(doc)) else 0.0
            out.append(float(overlap * (0.4 + 0.6 * len_bonus) - stub_pen))
        return out


class CachedCrossEncoderReranker(CrossEncoderReranker):
    """Disk-backed atomic JSON cache for Cross-Encoder scores (e.g., Colab GPU BAAI/bge-reranker-v2-m3).

    Supports both live GPU computation (`inner != None`) and deterministic offline replay (`inner=None`).
    Also records true uncached GPU latency (`measured_ms_per_pair`) so benchmark reports never
    understate cross-encoder inference cost via disk-cache timings.
    """

    def __init__(
        self,
        cache_path: str | Path,
        *,
        model_name: str,
        inner: CrossEncoderReranker | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.model_name = model_name
        self.inner = inner
        self._scores: Dict[str, float] = {}
        self.measured_ms_per_pair: float | None = None
        self.measured_total_pairs: int = 0
        self.measured_total_ms: float = 0.0
        self.measured_device: str = ""
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._load_cache()

    @property
    def estimated_ms_per_pair(self) -> float | None:
        if self.measured_ms_per_pair is not None:
            return self.measured_ms_per_pair
        if self.inner is not None:
            return self.inner.estimated_ms_per_pair
        return None

    def _pair_key(self, query_text: str, doc_text: str) -> str:
        sig = json.dumps([self.model_name, query_text, doc_text], ensure_ascii=False)
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        saved_model = payload.get("model_name")
        if saved_model != self.model_name:
            raise ValueError(
                f"Reranker cache model mismatch at {self.cache_path}: "
                f"expected '{self.model_name}', found '{saved_model}'"
            )
        raw_scores = payload.get("scores", {})
        if isinstance(raw_scores, dict):
            loaded: Dict[str, float] = {}
            for k, v in raw_scores.items():
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite reranker score in {self.cache_path} for key {k!r}: {v!r}")
                loaded[str(k)] = fv
            self._scores = loaded
        ms_pair = payload.get("measured_ms_per_pair")
        if isinstance(ms_pair, (int, float)) and math.isfinite(float(ms_pair)) and float(ms_pair) >= 0.0:
            self.measured_ms_per_pair = float(ms_pair)
        tot_pairs = payload.get("measured_total_pairs")
        tot_ms = payload.get("measured_total_ms")
        if (
            isinstance(tot_pairs, int)
            and tot_pairs > 0
            and isinstance(tot_ms, (int, float))
            and math.isfinite(float(tot_ms))
            and float(tot_ms) >= 0.0
        ):
            self.measured_total_pairs = tot_pairs
            self.measured_total_ms = float(tot_ms)
        elif self.measured_ms_per_pair is not None and self._scores:
            # Backward-compatible estimate for caches saved before measured_total_pairs was tracked
            self.measured_total_pairs = len(self._scores)
            self.measured_total_ms = self.measured_ms_per_pair * self.measured_total_pairs
        dev = payload.get("measured_device")
        if isinstance(dev, str):
            self.measured_device = dev

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.cache_path.parent,
            prefix=f".{self.cache_path.stem}_",
            suffix=".json",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            payload: Dict[str, object] = {
                "model_name": self.model_name,
                "measured_ms_per_pair": self.measured_ms_per_pair,
                "measured_total_pairs": self.measured_total_pairs,
                "measured_total_ms": self.measured_total_ms,
                "measured_device": self.measured_device,
                "scores": self._scores,
            }
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def score_pairs(self, query_text: str, doc_texts: Sequence[str]) -> List[float]:
        if not doc_texts:
            return []
        keys = [self._pair_key(query_text, d) for d in doc_texts]
        missing_idx: List[int] = []
        missing_docs: List[str] = []
        seen_missing: Dict[str, int] = {}
        for i, (k, d) in enumerate(zip(keys, doc_texts)):
            if k in self._scores:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                if k not in seen_missing:
                    seen_missing[k] = len(missing_docs)
                    missing_docs.append(d)
                    missing_idx.append(i)

        if missing_docs:
            if self.inner is None:
                raise RuntimeError(
                    f"Reranker cache miss ({len(missing_docs)} pairs) for '{self.model_name}' "
                    f"at {self.cache_path} with inner=None. Precompute scores on GPU first."
                )
            t0 = time.perf_counter()
            computed = self.inner.score_pairs(query_text, missing_docs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if len(computed) != len(missing_docs):
                raise RuntimeError(
                    f"Inner reranker returned {len(computed)} scores for {len(missing_docs)} docs"
                )
            for idx_orig, sc in zip(missing_idx, computed):
                fsc = float(sc)
                if not math.isfinite(fsc):
                    raise ValueError(
                        f"Inner reranker '{self.model_name}' returned non-finite score {sc!r}"
                    )
                self._scores[keys[idx_orig]] = fsc
            self.measured_total_pairs += len(missing_docs)
            self.measured_total_ms += max(0.0, dt_ms)
            self.measured_ms_per_pair = self.measured_total_ms / float(self.measured_total_pairs)
            if hasattr(self.inner, "device_name"):
                self.measured_device = str(getattr(self.inner, "device_name"))
            self.save_cache()

        return [self._scores[k] for k in keys]


class HybridCrossEncoderRAG(BaseRetriever):
    """Modern SOTA 2-stage RAG: BM25 + Dense Hybrid (RRF) followed by Cross-Encoder Reranking."""

    def __init__(
        self,
        reranker: CrossEncoderReranker,
        *,
        candidate_pool: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        rrf_pool: int = 60,
    ) -> None:
        if int(candidate_pool) <= 0:
            raise ValueError(f"candidate_pool must be > 0, got {candidate_pool!r}")
        self.reranker = reranker
        self.candidate_pool = int(candidate_pool)
        self.stage1 = BM25HybridRAG(k1=k1, b=b, rrf_k=rrf_k, rrf_pool=max(rrf_pool, self.candidate_pool))
        self.name = f"Hybrid + Cross-Encoder ({reranker.model_name})"
        self.last_rerank_candidates: int = 0

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        self.stage1.ingest(doc_id, content, vec, timestamp=timestamp)

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        if top_k <= 0 or self.stage1.active_search_pool_size == 0:
            self.last_rerank_candidates = 0
            return []
        pool_k = max(top_k, self.candidate_pool)
        stage1_ranked = self.stage1.retrieve_indices_with_scores(
            query_vec, top_k=pool_k, timestamp=timestamp, query_text=query_text
        )
        if not query_text:
            self.last_rerank_candidates = 0
            return [self.stage1.get_doc_id(idx) for idx, _ in stage1_ranked[:top_k]]

        cand_indices = [idx for idx, _ in stage1_ranked]
        cand_texts = [self.stage1.get_doc_text(idx) for idx in cand_indices]
        self.last_rerank_candidates = len(cand_texts)
        scores = self.reranker.score_pairs(query_text, cand_texts)
        order = sorted(
            range(len(cand_indices)),
            key=lambda pos: (-float(scores[pos]), pos),
        )
        return [self.stage1.get_doc_id(cand_indices[pos]) for pos in order[:top_k]]

    @property
    def active_search_pool_size(self) -> int:
        return self.stage1.active_search_pool_size


class MemoryBankRAG(BaseRetriever):
    """Ebbinghaus forgetting-curve agent memory baseline (MemoryBank-style, Zhong et al. 2024).

    Tracks per-document memory strength S_i and last-access timestamp t_i.
    Retention decays exponentially via R_i(t) = exp(-max(0, t - t_i) / S_i),
    while online retrieval access increments S_i += strength_step and refreshes t_i = t.
    All documents receive uniform initial strength S_0 (zero oracle privilege).
    """

    name = "MemoryBank (Ebbinghaus)"

    def __init__(
        self,
        *,
        retention_weight: float = 0.25,
        init_strength: float = 25.0,
        strength_step: float = 15.0,
        prune_threshold: float | None = None,
    ) -> None:
        self.retention_weight = _validate_finite_positive("retention_weight", retention_weight, allow_zero=True)
        if self.retention_weight > 1.0:
            raise ValueError(f"retention_weight must be in [0, 1], got {retention_weight!r}")
        self.init_strength = _validate_finite_positive("init_strength", init_strength)
        self.strength_step = _validate_finite_positive("strength_step", strength_step, allow_zero=True)
        if prune_threshold is not None:
            p = _validate_finite_positive("prune_threshold", prune_threshold, allow_zero=True)
            if p >= 1.0:
                raise ValueError(f"prune_threshold must be in [0, 1), got {prune_threshold!r}")
            self.prune_threshold: float | None = p
        else:
            self.prune_threshold = None

        self._doc_ids: List[str] = []
        self._id_to_indices: Dict[str, List[int]] = {}
        self._vecs: List[Vector] = []
        self._last_access: List[float] = []
        self._strength: List[float] = []
        self._mat: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dirty: bool = True
        self._last_timestamp: float = 0.0

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        idx = len(self._doc_ids)
        self._doc_ids.append(doc_id)
        self._id_to_indices.setdefault(doc_id, []).append(idx)
        self._vecs.append(normalize(vec))
        self._last_access.append(float(timestamp))
        self._strength.append(float(self.init_strength))
        self._last_timestamp = max(self._last_timestamp, float(timestamp))
        self._dirty = True

    def record_access(self, doc_ids: Sequence[str], timestamp: int = 0) -> None:
        ts = float(timestamp)
        self._last_timestamp = max(self._last_timestamp, ts)
        for did in set(doc_ids):
            for idx in self._id_to_indices.get(did, ()):
                self._last_access[idx] = max(self._last_access[idx], ts)
                self._strength[idx] += self.strength_step

    def _ensure_matrix(self) -> None:
        if self._dirty:
            self._mat = (
                np.vstack(self._vecs).astype(np.float32, copy=False)
                if self._vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._dirty = False

    def _retention_array(self, timestamp: float) -> np.ndarray:
        last_arr = np.asarray(self._last_access, dtype=np.float32)
        str_arr = np.asarray(self._strength, dtype=np.float32)
        ages = np.maximum(0.0, np.float32(timestamp) - last_arr)
        return np.exp(-ages / str_arr)

    def retrieve(
        self,
        query_vec: VectorLike,
        top_k: int = 3,
        timestamp: int = 0,
        query_text: str | None = None,
    ) -> List[str]:
        if not self._doc_ids or top_k <= 0:
            return []
        self._ensure_matrix()
        q = normalize(query_vec)
        sims = self._mat @ q
        ret = self._retention_array(float(timestamp))
        scores = (1.0 - self.retention_weight) * sims + self.retention_weight * ret
        if self.prune_threshold is not None:
            scores = np.where(ret >= self.prune_threshold, scores, -1e9)
            valid = int(np.sum(ret >= self.prune_threshold))
            k = min(top_k, valid)
            if k <= 0:
                return []
        else:
            k = min(top_k, len(self._doc_ids))
        top_idx = np.argsort(-scores, kind="stable")[:k]
        return [self._doc_ids[int(i)] for i in top_idx]

    @property
    def active_search_pool_size(self) -> int:
        if not self._doc_ids:
            return 0
        if self.prune_threshold is None:
            return len(self._doc_ids)
        ret = self._retention_array(self._last_timestamp)
        return int(np.sum(ret >= self.prune_threshold))
