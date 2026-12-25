"""Real-world Cold-Start evaluation, Out-of-Sample calibration, and ablation suite (Bench Step 1/4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Dict, List, Sequence

import numpy as np

from ..embeddings import Embedder
from ..models import CellState, QueryPulse, normalize
from ..swarm import AlluvialHolobiontSwarm
from .baselines import BaseRetriever, StaticGraphMMRRAG, StaticTopKRAG
from .datasets import RetrievalDataset


def _dedup_preserve_order(items: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _positive_qrels(relevant: Dict[str, int]) -> Dict[str, int]:
    return {did: score for did, score in relevant.items() if score > 0}


def recall_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = _dedup_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in deduped if doc_id in pos)
    return hits / len(pos)


def capped_recall_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    """Recall normalized by min(k, |relevant|) so queries with >k redundant positives stay in [0, 1]."""
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = _dedup_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in deduped if doc_id in pos)
    return hits / min(k, len(pos))


def hit_rate_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = _dedup_preserve_order(retrieved)[:k]
    return 1.0 if any(doc_id in pos for doc_id in deduped) else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = _dedup_preserve_order(retrieved)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(deduped, start=1):
        rel = pos.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted(pos.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = _dedup_preserve_order(retrieved)[:k]
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in pos:
            return 1.0 / rank
    return 0.0


def _mean_and_sem(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, 0.0
    sem = float(np.std(arr, ddof=1) / math.sqrt(arr.size))
    return mean, sem


@dataclass
class SimilarityProfile:
    """Empirical cosine similarity distribution & anisotropy measured on a calibration split."""

    calibration_source: str
    corpus_cone_norm: float
    pos_p10: float
    pos_median: float
    pos_p90: float
    hard_neg_p90: float
    random_neg_p95: float
    random_neg_p99: float
    recommended_canopy_threshold: float
    recommended_germination_threshold: float


@dataclass
class ColdStartModelResult:
    model_name: str
    hit_rate_at_5: float
    recall_at_5: float
    capped_recall_at_5: float
    ndcg_at_5: float
    mrr_at_5: float
    recall_at_10: float
    recall_at_10_sem: float
    ndcg_at_10: float
    ndcg_at_10_sem: float
    avg_returned_at_10: float
    avg_latency_ms: float


@dataclass
class MultihopTradeoffRow:
    config_name: str
    role_coverage_at_3: float
    full_team_rate: float


@dataclass
class Step1DatasetReport:
    dataset_name: str
    evaluation_mode: str
    language: str
    num_docs: int
    num_queries: int
    embedding_dim: int
    similarity_profile: SimilarityProfile
    results: List[ColdStartModelResult]
    rerank_results: List[ColdStartModelResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def profile_similarity_distribution(
    doc_ids: Sequence[str],
    doc_mat: np.ndarray,
    qids: Sequence[str],
    query_mat: np.ndarray,
    qrels: Dict[str, Dict[str, int]] | None,
    *,
    calibration_source: str = "calibration_split",
) -> SimilarityProfile:
    """Compute full background/hard-neg/positive similarity percentiles without biased striding.

    When `qrels` is None (unsupervised calibration), thresholds are derived purely from query-corpus
    background percentiles (`bg_p95`, `bg_p99`) without touching any ground-truth labels.
    """
    doc_idx = {did: idx for idx, did in enumerate(doc_ids)}
    cone_norm = float(np.linalg.norm(np.mean(doc_mat, axis=0))) if doc_mat.shape[0] > 0 else 0.0

    pos_sims: List[float] = []
    hard_neg_sims: List[float] = []
    bg_neg_chunks: List[np.ndarray] = []

    sim_matrix = query_mat @ doc_mat.T  # (Q, D)
    for qi, qid in enumerate(qids):
        row = sim_matrix[qi]
        pos_rels = _positive_qrels(qrels.get(qid, {})) if qrels is not None else {}
        rel_indices = {doc_idx[did] for did in pos_rels if did in doc_idx}
        for idx in rel_indices:
            pos_sims.append(float(row[idx]))

        neg_mask = np.ones(len(doc_ids), dtype=bool)
        for idx in rel_indices:
            neg_mask[idx] = False
        neg_scores = row[neg_mask]
        if neg_scores.size > 0:
            k_top = min(10, neg_scores.size)
            top_neg = np.partition(neg_scores, neg_scores.size - k_top)[-k_top:]
            hard_neg_sims.extend(float(v) for v in top_neg)
            bg_neg_chunks.append(neg_scores)

    bg_all = np.concatenate(bg_neg_chunks) if bg_neg_chunks else np.asarray([0.1], dtype=np.float32)
    hneg_arr = np.asarray(hard_neg_sims, dtype=np.float32) if hard_neg_sims else np.asarray([0.2], dtype=np.float32)

    bg_p95 = float(np.percentile(bg_all, 95))
    bg_p99 = float(np.percentile(bg_all, 99))
    hneg_p90 = float(np.percentile(hneg_arr, 90))

    if pos_sims:
        pos_arr = np.asarray(pos_sims, dtype=np.float32)
        pos_p10 = float(np.percentile(pos_arr, 10))
        pos_med = float(np.percentile(pos_arr, 50))
        pos_p90 = float(np.percentile(pos_arr, 90))
        # Canopy threshold stays comfortably below pos_p10 & bg_p95 so multi-hop active chains aren't cut prematurely
        rec_canopy = round(max(0.15, min(bg_p95 * 0.80, pos_p10 * 0.80)), 3)
    else:
        # Unsupervised fallback: derive thresholds solely from corpus background & query top-1 distribution
        top1_scores = np.max(sim_matrix, axis=1) if sim_matrix.size > 0 else np.asarray([0.5], dtype=np.float32)
        pos_p10 = float(np.percentile(top1_scores, 10))
        pos_med = float(np.percentile(top1_scores, 50))
        pos_p90 = float(np.percentile(top1_scores, 90))
        rec_canopy = round(max(0.15, bg_p95 * 0.80), 3)

    # Germination threshold MUST sit at or above bg_p99 (and >= bg_p95 + 0.05) to block false-positive spore blooms!
    rec_germ = math.ceil(max(rec_canopy + 0.08, bg_p99, bg_p95 + 0.05) * 1000.0) / 1000.0

    return SimilarityProfile(
        calibration_source=calibration_source,
        corpus_cone_norm=round(cone_norm, 4),
        pos_p10=round(pos_p10, 4),
        pos_median=round(pos_med, 4),
        pos_p90=round(pos_p90, 4),
        hard_neg_p90=round(hneg_p90, 4),
        random_neg_p95=round(bg_p95, 4),
        random_neg_p99=round(bg_p99, 4),
        recommended_canopy_threshold=rec_canopy,
        recommended_germination_threshold=rec_germ,
    )


class AHSColdStartAdapter(BaseRetriever):
    """Evaluates AHS in cold-start mode (`propose_chain` without cross-query state mutation)."""

    def __init__(
        self,
        name: str,
        *,
        canopy_threshold: float = 0.18,
        germination_threshold: float = 0.42,
        residual_damping: float = 1.0,
        budget_decay: float = 0.65,
        cone_preserving: bool = True,
        global_cone_axis: np.ndarray | None = None,
        initial_budget: float = 1.15,
    ) -> None:
        self.name = name
        self.initial_budget = initial_budget
        self.swarm = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=canopy_threshold,
            germination_threshold=germination_threshold,
            residual_damping=residual_damping,
            budget_decay=budget_decay,
            cone_preserving=cone_preserving,
            global_cone_axis=global_cone_axis,
        )

    def ingest(self, doc_id: str, content: str, vec: np.ndarray, timestamp: int = 0) -> None:
        self.swarm.release_document(doc_id, content, vec)

    def ingest_batch(self, items, timestamp: int = 0) -> None:  # type: ignore[override]
        self.swarm.release_documents_batch(items)

    def retrieve(self, query_vec: np.ndarray, top_k: int = 10, timestamp: int = 0) -> List[str]:
        trace = self.swarm.propose_chain(
            QueryPulse(query_vec, budget=self.initial_budget),
            max_hops=top_k,
            read_only=True,
        )
        return [c.origin_id or c.cell_id for c in trace.cells]

    @property
    def active_search_pool_size(self) -> int:
        return sum(1 for c in self.swarm.cells.values() if c.state == CellState.ACTIVE)


def _build_ablation_retrievers(sp: SimilarityProfile, *, include_ablations: bool = True) -> List[BaseRetriever]:
    retrievers: List[BaseRetriever] = [
        StaticTopKRAG(),
        StaticGraphMMRRAG(mmr_lambda=0.75, edge_threshold=0.45, graph_boost=0.10),
        AHSColdStartAdapter(
            "AHS [1. Legacy Default: cone=Off, ρ=1.0, dec=0.65, θ=0.18]",
            canopy_threshold=0.18,
            germination_threshold=0.35,
            residual_damping=1.0,
            budget_decay=0.65,
            cone_preserving=False,
            initial_budget=1.15,
        ),
    ]
    if include_ablations:
        retrievers.extend(
            [
                AHSColdStartAdapter(
                    "AHS [2. Budget Only: cone=Off, ρ=1.0, dec=0.90, θ=0.18]",
                    canopy_threshold=0.18,
                    germination_threshold=0.35,
                    residual_damping=1.0,
                    budget_decay=0.90,
                    cone_preserving=False,
                    initial_budget=1.50,
                ),
                AHSColdStartAdapter(
                    f"AHS [3. Threshold Only: cone=Off, ρ=1.0, dec=0.65, θ={sp.recommended_canopy_threshold}]",
                    canopy_threshold=sp.recommended_canopy_threshold,
                    germination_threshold=sp.recommended_germination_threshold,
                    residual_damping=1.0,
                    budget_decay=0.65,
                    cone_preserving=False,
                    initial_budget=1.15,
                ),
                AHSColdStartAdapter(
                    f"AHS [4. Cone-Tangent GS: cone=On, γ=0.50, dec=0.90, θ={sp.recommended_canopy_threshold}]",
                    canopy_threshold=sp.recommended_canopy_threshold,
                    germination_threshold=sp.recommended_germination_threshold,
                    residual_damping=0.50,
                    budget_decay=0.90,
                    cone_preserving=True,
                    initial_budget=1.50,
                ),
                AHSColdStartAdapter(
                    f"AHS [5. Cone-Tangent GS: cone=On, γ=0.35, dec=0.90, θ={sp.recommended_canopy_threshold}]",
                    canopy_threshold=sp.recommended_canopy_threshold,
                    germination_threshold=sp.recommended_germination_threshold,
                    residual_damping=0.35,
                    budget_decay=0.90,
                    cone_preserving=True,
                    initial_budget=1.50,
                ),
            ]
        )
    return retrievers


def _evaluate_retriever_on_queries(
    retriever: BaseRetriever,
    qids: Sequence[str],
    query_mat: np.ndarray,
    qrels: Dict[str, Dict[str, int]],
) -> ColdStartModelResult:
    h5_list: List[float] = []
    r5_list: List[float] = []
    cr5_list: List[float] = []
    n5_list: List[float] = []
    m5_list: List[float] = []
    r10_list: List[float] = []
    n10_list: List[float] = []
    ret_counts: List[int] = []

    t0 = time.perf_counter()
    for qi, qid in enumerate(qids):
        picked = retriever.retrieve(query_mat[qi], top_k=10, timestamp=1)
        rels = qrels[qid]
        h5_list.append(hit_rate_at_k(picked, rels, 5))
        r5_list.append(recall_at_k(picked, rels, 5))
        cr5_list.append(capped_recall_at_k(picked, rels, 5))
        n5_list.append(ndcg_at_k(picked, rels, 5))
        m5_list.append(mrr_at_k(picked, rels, 5))
        r10_list.append(recall_at_k(picked, rels, 10))
        n10_list.append(ndcg_at_k(picked, rels, 10))
        ret_counts.append(len(picked))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(qids))

    r10_mean, r10_sem = _mean_and_sem(r10_list)
    n10_mean, n10_sem = _mean_and_sem(n10_list)

    return ColdStartModelResult(
        model_name=retriever.name,
        hit_rate_at_5=float(np.mean(h5_list)),
        recall_at_5=float(np.mean(r5_list)),
        capped_recall_at_5=float(np.mean(cr5_list)),
        ndcg_at_5=float(np.mean(n5_list)),
        mrr_at_5=float(np.mean(m5_list)),
        recall_at_10=r10_mean,
        recall_at_10_sem=r10_sem,
        ndcg_at_10=n10_mean,
        ndcg_at_10_sem=n10_sem,
        avg_returned_at_10=float(np.mean(ret_counts)),
        avg_latency_ms=elapsed_ms,
    )


def _evaluate_per_query_reranking(
    dataset: RetrievalDataset,
    doc_vec_map: Dict[str, np.ndarray],
    qids: Sequence[str],
    query_mat: np.ndarray,
    sim_profile: SimilarityProfile,
) -> List[ColdStartModelResult]:
    """Official JQaRA-style per-query candidate pool reranking (e.g., 100 candidates per query)."""
    templates = [
        ("Static Top-K Vector RAG", lambda: StaticTopKRAG()),
        ("Static Graph + MMR RAG", lambda: StaticGraphMMRRAG(mmr_lambda=0.75, edge_threshold=0.45, graph_boost=0.10)),
        (
            f"AHS [4. Cone-Tangent GS: γ=0.50, θ={sim_profile.recommended_canopy_threshold}]",
            lambda: AHSColdStartAdapter(
                f"AHS [4. Cone-Tangent GS: γ=0.50, θ={sim_profile.recommended_canopy_threshold}]",
                canopy_threshold=sim_profile.recommended_canopy_threshold,
                germination_threshold=sim_profile.recommended_germination_threshold,
                residual_damping=0.50,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
        (
            f"AHS [5. Cone-Tangent GS: γ=0.35, θ={sim_profile.recommended_canopy_threshold}]",
            lambda: AHSColdStartAdapter(
                f"AHS [5. Cone-Tangent GS: γ=0.35, θ={sim_profile.recommended_canopy_threshold}]",
                canopy_threshold=sim_profile.recommended_canopy_threshold,
                germination_threshold=sim_profile.recommended_germination_threshold,
                residual_damping=0.35,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
    ]

    results: List[ColdStartModelResult] = []
    for model_name, factory in templates:
        h5_list, r5_list, cr5_list, n5_list, m5_list, r10_list, n10_list, ret_counts = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        total_ms = 0.0
        for qi, qid in enumerate(qids):
            pool_ids = dataset.candidate_pools.get(qid, [])
            if not pool_ids:
                continue
            r = factory()
            r.ingest_batch([(pid, dataset.corpus[pid], doc_vec_map[pid]) for pid in pool_ids], timestamp=0)
            t0 = time.perf_counter()
            picked = r.retrieve(query_mat[qi], top_k=10, timestamp=1)
            total_ms += (time.perf_counter() - t0) * 1000.0
            rels = dataset.qrels[qid]
            h5_list.append(hit_rate_at_k(picked, rels, 5))
            r5_list.append(recall_at_k(picked, rels, 5))
            cr5_list.append(capped_recall_at_k(picked, rels, 5))
            n5_list.append(ndcg_at_k(picked, rels, 5))
            m5_list.append(mrr_at_k(picked, rels, 5))
            r10_list.append(recall_at_k(picked, rels, 10))
            n10_list.append(ndcg_at_k(picked, rels, 10))
            ret_counts.append(len(picked))

        r10_mean, r10_sem = _mean_and_sem(r10_list)
        n10_mean, n10_sem = _mean_and_sem(n10_list)
        results.append(
            ColdStartModelResult(
                model_name=model_name,
                hit_rate_at_5=float(np.mean(h5_list)),
                recall_at_5=float(np.mean(r5_list)),
                capped_recall_at_5=float(np.mean(cr5_list)),
                ndcg_at_5=float(np.mean(n5_list)),
                mrr_at_5=float(np.mean(m5_list)),
                recall_at_10=r10_mean,
                recall_at_10_sem=r10_sem,
                ndcg_at_10=n10_mean,
                ndcg_at_10_sem=n10_sem,
                avg_returned_at_10=float(np.mean(ret_counts)),
                avg_latency_ms=total_ms / max(1, len(h5_list)),
            )
        )
    return results


def evaluate_cold_start_dataset(
    dataset: RetrievalDataset,
    embedder: Embedder,
    *,
    calibration_dataset: RetrievalDataset | None = None,
    include_ablations: bool = True,
) -> Step1DatasetReport:
    """Evaluate Cold-Start parity with strict Out-of-Sample calibration (zero test-qrel leakage)."""
    doc_ids = list(dataset.corpus.keys())
    doc_mat = embedder.embed_documents([dataset.corpus[did] for did in doc_ids])
    qids = list(dataset.queries.keys())
    query_mat = embedder.embed_queries([dataset.queries[qid] for qid in qids])

    if calibration_dataset is not None:
        cal_doc_ids = list(calibration_dataset.corpus.keys())
        cal_doc_mat = embedder.embed_documents([calibration_dataset.corpus[did] for did in cal_doc_ids])
        cal_qids = list(calibration_dataset.queries.keys())
        cal_q_mat = embedder.embed_queries([calibration_dataset.queries[qid] for qid in cal_qids])
        sim_profile = profile_similarity_distribution(
            cal_doc_ids,
            cal_doc_mat,
            cal_qids,
            cal_q_mat,
            calibration_dataset.qrels,
            calibration_source=f"Out-of-Sample ({calibration_dataset.name})",
        )
    else:
        # Strict leakage prevention: when no external dev/train split is supplied, calibrate unsupervised (qrels=None)
        sim_profile = profile_similarity_distribution(
            doc_ids,
            doc_mat,
            qids,
            query_mat,
            qrels=None,
            calibration_source="Unsupervised (no qrels used)",
        )

    retrievers = _build_ablation_retrievers(sim_profile, include_ablations=include_ablations)
    batch_items = [(did, dataset.corpus[did], doc_mat[idx]) for idx, did in enumerate(doc_ids)]
    results: List[ColdStartModelResult] = []

    for r in retrievers:
        r.ingest_batch(batch_items, timestamp=0)
        results.append(_evaluate_retriever_on_queries(r, qids, query_mat, dataset.qrels))

    rerank_results: List[ColdStartModelResult] = []
    if dataset.candidate_pools:
        doc_vec_map = {did: doc_mat[idx] for idx, did in enumerate(doc_ids)}
        rerank_results = _evaluate_per_query_reranking(dataset, doc_vec_map, qids, query_mat, sim_profile)

    return Step1DatasetReport(
        dataset_name=dataset.name,
        evaluation_mode="Pooled Open-Corpus" + (" + Official Per-Query Rerank" if rerank_results else ""),
        language=dataset.language,
        num_docs=len(doc_ids),
        num_queries=len(qids),
        embedding_dim=embedder.dim,
        similarity_profile=sim_profile,
        results=results,
        rerank_results=rerank_results,
    )


def evaluate_anisotropic_multihop_tradeoff(cone_weight: float = 0.55, seed: int = 2026) -> List[MultihopTradeoffRow]:
    """Verify that Cone-Preserving Tangent GS retains 100% 3-role multi-hop assembly inside an anisotropic cone."""
    rng = np.random.default_rng(seed)
    dim = 64
    mat = rng.normal(size=(dim, dim)).astype(np.float64)
    q_orth, _ = np.linalg.qr(mat)
    basis = q_orth.astype(np.float32)

    cone = basis[0]
    tan_scale = math.sqrt(max(0.0, 1.0 - cone_weight * cone_weight))
    n_domains = 6

    def to_cone(v_tan: np.ndarray) -> np.ndarray:
        return normalize(cone_weight * cone + tan_scale * normalize(v_tan))

    role_map: Dict[str, tuple[int, str]] = {}
    corpus: List[tuple[str, str, np.ndarray]] = []
    queries: List[tuple[int, np.ndarray]] = []

    for dom in range(n_domains):
        u_c = basis[1 + dom * 3]
        u_i = basis[1 + dom * 3 + 1]
        u_e = basis[1 + dom * 3 + 2]
        for dup in range(6):
            did = f"d{dom}_c{dup}"
            jitter = 0.02 * rng.normal(size=dim).astype(np.float32)
            corpus.append((did, "concept", to_cone(u_c + jitter)))
            role_map[did] = (dom, "concept")
        corpus.append((f"d{dom}_impl", "impl", to_cone(0.96 * u_i + 0.14 * u_c)))
        corpus.append((f"d{dom}_exc", "exc", to_cone(0.95 * u_e + 0.16 * u_i)))
        role_map[f"d{dom}_impl"] = (dom, "impl")
        role_map[f"d{dom}_exc"] = (dom, "exc")
        queries.append((dom, to_cone(0.76 * u_c + 0.50 * u_i + 0.41 * u_e)))

    configs: List[tuple[str, BaseRetriever]] = [
        ("Static Top-K Vector RAG", StaticTopKRAG()),
        (
            "Old Linear Blend (cone=Off, ρ=0.15)",
            AHSColdStartAdapter(
                "old_rho_015",
                canopy_threshold=0.25,
                residual_damping=0.15,
                budget_decay=0.92,
                cone_preserving=False,
                initial_budget=1.50,
            ),
        ),
        (
            "Cone-Tangent GS (cone=On, γ=0.35)",
            AHSColdStartAdapter(
                "cone_035",
                canopy_threshold=0.25,
                residual_damping=0.35,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
        (
            "Cone-Tangent GS (cone=On, γ=0.50)",
            AHSColdStartAdapter(
                "cone_050",
                canopy_threshold=0.25,
                residual_damping=0.50,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
    ]

    rows: List[MultihopTradeoffRow] = []
    for label, r in configs:
        r.ingest_batch(corpus, timestamp=0)
        covs: List[float] = []
        full = 0
        for dom, q_vec in queries:
            picked = r.retrieve(q_vec, top_k=3, timestamp=1)
            roles = {role_map[d][1] for d in picked if d in role_map and role_map[d][0] == dom}
            covs.append(len(roles) / 3.0)
            if len(roles) == 3:
                full += 1
        rows.append(
            MultihopTradeoffRow(
                config_name=label,
                role_coverage_at_3=float(np.mean(covs)),
                full_team_rate=full / len(queries),
            )
        )
    return rows


def _format_results_table(results: Sequence[ColdStartModelResult]) -> List[str]:
    lines = [
        "| Model | Hit@5 | CappedR@5 | Recall@5 | nDCG@5 | MRR@5 | Recall@10 (±SEM) | nDCG@10 (±SEM) | AvgRet | Latency (ms/q) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in results:
        is_main = "Cone-Tangent GS" in m.model_name
        b = "**" if is_main else ""
        lines.append(
            f"| {b}{m.model_name}{b} "
            f"| {b}{m.hit_rate_at_5 * 100:.1f}%{b} "
            f"| {b}{m.capped_recall_at_5 * 100:.1f}%{b} "
            f"| {m.recall_at_5 * 100:.1f}% "
            f"| {b}{m.ndcg_at_5 * 100:.1f}%{b} "
            f"| {b}{m.mrr_at_5 * 100:.1f}%{b} "
            f"| {b}{m.recall_at_10 * 100:.1f}%{b} (±{m.recall_at_10_sem * 100:.1f}) "
            f"| {b}{m.ndcg_at_10 * 100:.1f}%{b} (±{m.ndcg_at_10_sem * 100:.1f}) "
            f"| {m.avg_returned_at_10:.1f} "
            f"| {m.avg_latency_ms:.2f} |"
        )
    return lines


def format_step1_markdown(
    reports: Sequence[Step1DatasetReport],
    *,
    multihop_rows: Sequence[MultihopTradeoffRow] | None = None,
    cache_stats: Dict[str, int] | None = None,
) -> str:
    lines: List[str] = [
        "# Bench Step 1/4: 実データ コールドスタート検証・Out-of-Sample較正・アブレーションレポート",
        "",
        "- **Embedding Model**: OpenAI `text-embedding-3-small` (`1536`-dim, モデル検証付き `.npz` ディスクキャッシュ)",
    ]
    if cache_stats:
        lines.append(
            f"- **Cache Telemetry**: hits=`{cache_stats.get('hits', 0)}`, "
            f"misses=`{cache_stats.get('misses', 0)}`, api_batches=`{cache_stats.get('api_calls', 0)}`"
        )
    lines.append("")

    for rep in reports:
        sp = rep.similarity_profile
        lines.extend(
            [
                f"## Dataset: `{rep.dataset_name}` (`lang={rep.language}`, `docs={rep.num_docs}`, `queries={rep.num_queries}`)",
                "",
                f"### Out-of-Sample 類似度分布プロファイル（較正元: `{sp.calibration_source}`）",
                f"- コーパス異方性コーン強度 `||mean_doc||`: **`{sp.corpus_cone_norm:.4f}`**",
                f"- 正解類似度: **p10 = `{sp.pos_p10:.4f}`**, **median = `{sp.pos_median:.4f}`**, **p90 = `{sp.pos_p90:.4f}`**",
                f"- 負例類似度: Hard-Neg p90 = `{sp.hard_neg_p90:.4f}`, **Background p95 = `{sp.random_neg_p95:.4f}`**, **p99 = `{sp.random_neg_p99:.4f}`**",
                f"- 較正閾値（リークなし）: `canopy_absorption_threshold = {sp.recommended_canopy_threshold}`, "
                f"`germination_threshold = {sp.recommended_germination_threshold}` (`>= bg_p99` 保証)",
                "",
                "### 1. Open-Corpus 検索精度 & 1変数アブレーション",
                "",
            ]
        )
        lines.extend(_format_results_table(rep.results))
        lines.append("")

        if rep.rerank_results:
            lines.extend(
                [
                    "### 2. 公式プロトコル準拠：Per-Query 100候補リランキング比較",
                    "",
                ]
            )
            lines.extend(_format_results_table(rep.rerank_results))
            lines.append("")

    if multihop_rows:
        lines.extend(
            [
                "## 異方性コーン（共通軸強度 `0.55`）下でのマルチホップ補完トレードオフ検証",
                "",
                "| Configuration | Role Coverage@3 | Full 3/3 Team Rate |",
                "| :--- | :---: | :---: |",
            ]
        )
        for row in multihop_rows:
            b = "**" if "Cone-Tangent" in row.config_name else ""
            lines.append(
                f"| {b}{row.config_name}{b} "
                f"| {b}{row.role_coverage_at_3 * 100:.1f}%{b} "
                f"| {b}{row.full_team_rate * 100:.1f}%{b} |"
            )
        lines.append("")

    return "\n".join(lines)
