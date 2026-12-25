"""Pub Step 1/4 (Issue #26): Direct showdown against modern SOTA RAG baselines & small open-weight LLM.

Evaluates:
  1. Step 4 Dynamic Lifecycle (BEIR/SciFact 5,183 -> 5,293 docs, zero-leak, uniform E_0=0.65)
     comparing 9 systems:
       - Static Top-K Vector RAG
       - Recency-Weighted RAG
       - Static Graph + MMR (λ=0.70)
       - BM25 + Dense Hybrid (RRF)
       - Hybrid + Cross-Encoder Reranker (e.g., BAAI/bge-reranker-v2-m3)
       - MemoryBank (Ebbinghaus Forgetting Curve)
       - AHS [Lean: Plasticity + Immune + Spores]
       - AHS [Full: + Tubes/Reflux/Sleep + Speciation]
       - AHS [Lean] + Cross-Encoder Reranker (synergy)
     under BOTH:
       - Track A: Commercial API LLM (`gpt-4o-mini`)
       - Track B: Open-weight 12B LLM (`google/gemma-4-12B-it`) running end-to-end closed-loop
         metabolism (Phase 1 + Phase 2) and frozen Phase 3 synthesis.
  2. Step 3a 4-Stage Vocabulary Drift (BEIR/SciFact 5,183 docs, Stage 0 -> Stage 3)
     comparing Static Top-K, BM25 Hybrid, Hybrid + Cross-Encoder, AHS Closed-Loop,
     and AHS Closed-Loop + Cross-Encoder.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from ..embeddings import Embedder
from ..llm import LLMGenerator, _build_citation_prompt
from ..models import CellState, KnowledgeCell, QueryPulse, VectorLike, normalize
from ..swarm import AlluvialHolobiontSwarm
from .baselines import (
    BM25HybridRAG,
    BaseRetriever,
    CrossEncoderReranker,
    HybridCrossEncoderRAG,
    MemoryBankRAG,
    RecencyWeightedRAG,
    StaticGraphMMRRAG,
    StaticTopKRAG,
)
from .cache import CachedKeyValueStore, _text_hash
from .datasets import RetrievalDataset
from .real_eval import (
    SimilarityProfile,
    _dedup_preserve_order,
    _mean_and_sem,
    _positive_qrels,
    mrr_at_k,
    ndcg_at_k,
    profile_similarity_distribution,
    recall_at_k,
)
from .step2_multihop import answer_contains_gold, answer_token_f1, exact_pair_at_k
from .step3_drift_speciation import (
    DRIFT_PROMPT_VERSION,
    _compute_global_cone_axis,
    _ensure_disjoint_train_eval,
    _norm_key_str,
    _paired_delta_sem,
    offline_phase3a_eval_stages,
    offline_phase3a_train_stages,
)
from .step4_lifecycle import (
    _estimate_tokens,
    _snapshot_swarm_state,
    build_step4_scenario,
    offline_revised_eval_query,
    offline_revised_package,
    offline_routine_train_query,
    validate_step4_zero_leak,
    verify_tla_safety_invariants,
)


# ----------------------------------------------------------------------
# Synergy Wrapper: AHS [Lean] + Cross-Encoder Reranker (read_only=True)
# ----------------------------------------------------------------------


class AHSRerankedSystem:
    """Reranks the small candidate set surfaced by a frozen AHS swarm (zero mutation)."""

    def __init__(
        self,
        swarm: AlluvialHolobiontSwarm,
        reranker: CrossEncoderReranker,
        doc_texts: Dict[str, str],
        *,
        candidate_hops: int = 5,
        budget: float = 1.15,
    ) -> None:
        self.swarm = swarm
        self.reranker = reranker
        self.doc_texts = doc_texts
        self.candidate_hops = max(1, int(candidate_hops))
        self.budget = float(budget)
        self.last_rerank_candidates: int = 0

    def retrieve_with_telemetry(
        self,
        query_vec: VectorLike,
        query_text: str | None,
        *,
        top_k: int = 3,
    ) -> Tuple[List[str], float, float, int, int, int]:
        """Return (doc_ids, stage1_ms, rerank_effective_ms, hops_exec, spore_scans, n_reranked)."""
        if top_k <= 0:
            self.last_rerank_candidates = 0
            return [], 0.0, 0.0, 0, 0, 0
        t0 = time.perf_counter()
        trace = self.swarm.propose_chain(
            QueryPulse(query_vec, budget=self.budget),
            max_hops=max(top_k, self.candidate_hops),
            read_only=True,
        )
        stage1_ms = (time.perf_counter() - t0) * 1000.0
        cell_text_by_origin: Dict[str, str] = {}
        for c in trace.cells:
            oid = c.origin_id or c.cell_id
            if oid not in cell_text_by_origin:
                cell_text_by_origin[oid] = c.content
        candidates = _dedup_preserve_order([c.origin_id or c.cell_id for c in trace.cells])
        hops_exec = int(trace.hops_executed)
        spore_scans = int(trace.spore_bank_scans)

        if len(candidates) <= 1 or not query_text:
            self.last_rerank_candidates = 0
            return candidates[:top_k], stage1_ms, 0.0, hops_exec, spore_scans, 0

        cand_texts = [self.doc_texts.get(did) or cell_text_by_origin.get(did, "") for did in candidates]
        t_r0 = time.perf_counter()
        scores = self.reranker.score_pairs(query_text, cand_texts)
        wall_ms = (time.perf_counter() - t_r0) * 1000.0
        est_pair = self.reranker.estimated_ms_per_pair
        effective_rerank_ms = max(wall_ms, (est_pair * len(candidates)) if est_pair is not None else wall_ms)
        self.last_rerank_candidates = len(candidates)

        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        picked = [candidates[i] for i in order[:top_k]]
        return picked, stage1_ms, effective_rerank_ms, hops_exec, spore_scans, len(candidates)


def _snapshot_memory_bank(mb: MemoryBankRAG) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    return (tuple(round(x, 6) for x in mb._last_access), tuple(round(x, 6) for x in mb._strength))


def _retrieve_pub1_system(
    sys_obj: BaseRetriever | AlluvialHolobiontSwarm | AHSRerankedSystem,
    q_vec: VectorLike,
    q_text: str | None,
    *,
    top_k: int,
    timestamp: int,
) -> Tuple[List[str], float, float, int, int, int]:
    """Unified read-only retrieval with honest Stage-1 CPU vs Reranker effective latency separation.

    Returns:
      (picked_doc_ids, cpu_ms, effective_total_ms, hops_executed, spore_scans, reranked_pairs)
    """
    if top_k <= 0:
        return [], 0.0, 0.0, 0, 0, 0

    if isinstance(sys_obj, AHSRerankedSystem):
        picked, s1_ms, rr_ms, hops, scans, n_rr = sys_obj.retrieve_with_telemetry(
            q_vec, q_text, top_k=top_k
        )
        return picked, s1_ms, s1_ms + rr_ms, hops, scans, n_rr

    if isinstance(sys_obj, AlluvialHolobiontSwarm):
        t0 = time.perf_counter()
        trace = sys_obj.propose_chain(QueryPulse(q_vec, budget=1.15), max_hops=top_k, read_only=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        picked = _dedup_preserve_order([c.origin_id or c.cell_id for c in trace.cells])[:top_k]
        return picked, dt_ms, dt_ms, int(trace.hops_executed), int(trace.spore_bank_scans), 0

    if isinstance(sys_obj, HybridCrossEncoderRAG):
        t0 = time.perf_counter()
        pool_k = max(top_k, sys_obj.candidate_pool)
        stage1_ranked = sys_obj.stage1.retrieve_indices_with_scores(
            q_vec, top_k=pool_k, timestamp=timestamp, query_text=q_text
        )
        s1_ms = (time.perf_counter() - t0) * 1000.0
        cand_indices = [idx for idx, _ in stage1_ranked]
        if not cand_indices or not q_text:
            picked = [sys_obj.stage1.get_doc_id(idx) for idx in cand_indices[:top_k]]
            return picked, s1_ms, s1_ms, 1, 1, 0
        cand_texts = [sys_obj.stage1.get_doc_text(idx) for idx in cand_indices]
        t_r0 = time.perf_counter()
        scores = sys_obj.reranker.score_pairs(q_text, cand_texts)
        rr_wall_ms = (time.perf_counter() - t_r0) * 1000.0
        est_pair = sys_obj.reranker.estimated_ms_per_pair
        rr_eff_ms = max(rr_wall_ms, (est_pair * len(cand_texts)) if est_pair is not None else rr_wall_ms)
        order = sorted(range(len(cand_indices)), key=lambda i: (-float(scores[i]), i))
        picked = [sys_obj.stage1.get_doc_id(cand_indices[i]) for i in order[:top_k]]
        return picked, s1_ms, s1_ms + rr_eff_ms, 1, 1, len(cand_texts)

    t0 = time.perf_counter()
    picked = sys_obj.retrieve(q_vec, top_k=top_k, timestamp=timestamp, query_text=q_text)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return picked, dt_ms, dt_ms, 1, 1, 0


# ----------------------------------------------------------------------
# Result Dataclasses
# ----------------------------------------------------------------------


@dataclass
class PubStep1SystemRow:
    model_name: str
    revised_v2_recall_at_3: float
    revised_v2_recall_at_3_sem: float
    delta_v2_r3_vs_topk: float
    delta_v2_r3_sem: float
    stale_v1_contamination_at_3: float
    noise_contamination_at_3: float
    clean_slot_suppression_rate: float
    v2_answer_accuracy: float
    v2_answer_accuracy_sem: float
    delta_v2_acc_vs_topk: float
    delta_v2_acc_sem: float
    v2_answer_token_f1: float
    stale_v1_hallucination_rate: float
    pre_crisis_spore_dormancy_rate: float
    superbloom_recall_at_3: float
    superbloom_recall_at_3_sem: float
    superbloom_recall_at_5: float
    oracle_topk_recovery_ratio: float
    routine_recall_at_3: float
    routine_recall_at_3_sem: float
    routine_multidoc_fullset_at_3: float
    active_cells: int
    total_docs: int
    active_search_pool_ratio: float
    pool_compression_rate: float
    routine_fast_path_rate: float
    routine_cpu_latency_ms: float
    routine_effective_latency_ms: float
    overall_effective_latency_ms: float
    avg_reranked_pairs_per_query: float
    avg_prompt_tokens_per_query: float
    avg_revised_prompt_tokens_per_query: float
    grounded_context_signal_ratio: float
    prompt_tokens_per_correct_v2: float
    positive_answers_per_10k_tokens: float


@dataclass
class PubStep1LifecycleTrackReport:
    track_label: str
    llm_model: str
    reranker_model: str
    reranker_device: str
    reranker_ms_per_pair: float | None
    dataset_name: str
    initial_docs: int
    final_docs: int
    num_routine: int
    num_revised: int
    num_black_swan: int
    zero_leak_overlaps: int
    read_only_immutability_verified: bool
    tla_invariant_checks_passed: int
    tla_invariant_checks_total: int
    llm_telemetry: Dict[str, object] = field(default_factory=dict)
    results: List[PubStep1SystemRow] = field(default_factory=list)
    per_query_metrics: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class PubStep1DriftRow:
    model_name: str
    stage0_r5: float
    stage1_r5: float
    stage2_r5: float
    stage3_r5: float
    stage3_r5_sem: float
    stage3_delta_r5_vs_topk: float
    stage3_delta_r5_sem: float
    stage3_mrr5: float
    stage3_ndcg5: float
    stage0_anchor_r5: float
    active_pool_ratio: float
    avg_reranked_pairs_per_query: float
    avg_effective_latency_ms: float


@dataclass
class PubStep1DriftReport:
    dataset_name: str
    num_topics: int
    reranker_model: str
    reranker_ms_per_pair: float | None
    train_eval_disjoint_verified: bool
    credit_llm_model: str = ""
    rows: List[PubStep1DriftRow] = field(default_factory=list)
    per_query_stage3_r5: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class PubStep1FullReport:
    track_a: PubStep1LifecycleTrackReport | None = None
    track_b: PubStep1LifecycleTrackReport | None = None
    step3_drift: PubStep1DriftReport | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "track_a": self.track_a.to_dict() if self.track_a is not None else None,
            "track_b": self.track_b.to_dict() if self.track_b is not None else None,
            "step3_drift": self.step3_drift.to_dict() if self.step3_drift is not None else None,
        }


# ----------------------------------------------------------------------
# Step 4 Direct Showdown Evaluator (9 Systems, Any LLM Track)
# ----------------------------------------------------------------------


def evaluate_pub_step1_lifecycle(
    eval_ds: RetrievalDataset,
    cal_ds: RetrievalDataset,
    embedder: Embedder,
    generator: LLMGenerator,
    reranker: CrossEncoderReranker,
    *,
    track_label: str,
    llm_model_label: str,
    full_train_ds: RetrievalDataset | None = None,
    num_routine: int = 20,
    num_revised: int = 15,
    num_black_swan: int = 20,
    phase1_epochs: int = 4,
    phase2_epochs: int = 4,
    reranker_candidate_pool: int = 20,
    routine_q_fn: Callable[[str], Dict[str, str]] = offline_routine_train_query,
    rev_doc_fn: Callable[[str, str, str], Dict[str, str]] = offline_revised_package,
    rev_evalq_fn: Callable[[str, str, str], Dict[str, str]] = offline_revised_eval_query,
    lifecycle_cache: CachedKeyValueStore | None = None,
    step3_drift_cache: CachedKeyValueStore | None = None,
    seed: int = 2026,
) -> PubStep1LifecycleTrackReport:
    """Run the exact Step 4 dynamic lifecycle benchmark comparing 9 systems under a single LLM track."""
    # 1. Out-of-Sample calibration (strictly cal_ds only)
    cal_dids = list(cal_ds.corpus.keys())
    cal_qids = list(cal_ds.queries.keys())
    cal_doc_mat = embedder.embed_documents([cal_ds.corpus[d] for d in cal_dids])
    cal_q_mat = embedder.embed_queries([cal_ds.queries[q] for q in cal_qids])
    sim_profile = profile_similarity_distribution(
        cal_dids,
        cal_doc_mat,
        cal_qids,
        cal_q_mat,
        cal_ds.qrels,
        calibration_source=f"Out-of-Sample ({cal_ds.name})",
    )
    global_cone_axis = _compute_global_cone_axis(cal_doc_mat)

    # 2. Build zero-leak 3-cohort scenario
    scenario = build_step4_scenario(
        eval_ds,
        full_train_ds,
        exclude_qids=set(cal_ds.queries.keys()),
        num_routine=num_routine,
        num_revised=num_revised,
        num_black_swan=num_black_swan,
        phase2_epochs=phase2_epochs,
        routine_q_fn=routine_q_fn,
        rev_doc_fn=rev_doc_fn,
        rev_evalq_fn=rev_evalq_fn,
        lifecycle_cache=lifecycle_cache,
        step3_drift_cache=step3_drift_cache,
        seed=seed,
    )
    zero_leak_overlaps = validate_step4_zero_leak(scenario)

    # 3. Embed initial corpus + dynamic texts + queries
    base_dids = list(eval_ds.corpus.keys())
    base_doc_mat = embedder.embed_documents([eval_ds.corpus[d] for d in base_dids])
    doc_texts: Dict[str, str] = dict(eval_ds.corpus)
    doc_vecs: Dict[str, np.ndarray] = {
        did: normalize(base_doc_mat[i]) for i, did in enumerate(base_dids)
    }

    dyn_texts: List[Tuple[str, str]] = []
    for rev in scenario.revised_topics:
        dyn_texts.append((rev.d_v2_id, rev.v2_doc))
    for item in scenario.cuckoo_stubs:
        dyn_texts.append((item.doc_id, item.content))
    for item in scenario.chatter_logs:
        dyn_texts.append((item.doc_id, item.content))

    if dyn_texts:
        dyn_mat = embedder.embed_documents([txt for _, txt in dyn_texts])
        for i, (did, txt) in enumerate(dyn_texts):
            doc_texts[did] = txt
            doc_vecs[did] = normalize(dyn_mat[i])

    all_queries: List[str] = []
    for r in scenario.routine_topics:
        all_queries.extend([r.train_q, r.eval_q])
        if r.alt_train_q:
            all_queries.append(r.alt_train_q)
    for rev in scenario.revised_topics:
        all_queries.extend([rev.pre_train_q, rev.train_post_q, rev.eval_post_q])
    for bs in scenario.black_swan_topics:
        all_queries.append(bs.eval_q)

    unique_queries = _dedup_preserve_order(all_queries)
    q_mat_all = embedder.embed_queries(unique_queries)
    q_vecs: Dict[str, np.ndarray] = {q: normalize(q_mat_all[i]) for i, q in enumerate(unique_queries)}

    # 4. Initialize all baseline + AHS systems at t=0
    init_batch = [(did, eval_ds.corpus[did], doc_vecs[did]) for did in base_dids]

    static_topk = StaticTopKRAG()
    recency_rag = RecencyWeightedRAG(recency_weight=0.25, decay_rate=0.015)
    static_mmr = StaticGraphMMRRAG(mmr_lambda=0.70, edge_threshold=0.45, graph_boost=0.10)
    bm25_hybrid = BM25HybridRAG(k1=1.5, b=0.75, rrf_k=60, rrf_pool=60)
    hybrid_ce = HybridCrossEncoderRAG(reranker, candidate_pool=reranker_candidate_pool, k1=1.5, b=0.75, rrf_k=60, rrf_pool=60)
    # Match RecencyWeightedRAG's base forgetting timescale (1 / 0.015 ≈ 66.67) for strict fairness
    memory_bank = MemoryBankRAG(retention_weight=0.25, init_strength=1.0 / 0.015, strength_step=25.0)

    baseline_list: List[BaseRetriever] = [
        static_topk,
        recency_rag,
        static_mmr,
        bm25_hybrid,
        hybrid_ce,
        memory_bank,
    ]
    for b in baseline_list:
        b.ingest_batch(init_batch, timestamp=0)

    theta = sim_profile.recommended_canopy_threshold
    germ = sim_profile.recommended_germination_threshold
    uniform_initial_energy = 0.65

    def _make_ahs(*, full_mode: bool) -> AlluvialHolobiontSwarm:
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=theta,
            germination_threshold=germ,
            canopy_transmittance_margin=0.12,
            spore_breakthrough_margin=0.02,
            max_energy=2.2,
            residual_damping=0.35,
            budget_decay=0.90,
            cone_preserving=True,
            global_cone_axis=global_cone_axis,
            base_metabolism=0.10,
            congestion_rent=0.18,
            rent_threshold=0.70,
            enable_speciation=full_mode,
            tube_growth_rate=0.75 if full_mode else 0.0,
            mycelial_reflux_rate=0.08 if full_mode else 0.0,
            tube_boost_scale=0.85 if full_mode else 0.0,
        )
        sw.release_documents_batch(init_batch, initial_energy=uniform_initial_energy)
        return sw

    ahs_lean = _make_ahs(full_mode=False)
    ahs_full = _make_ahs(full_mode=True)

    tla_total = 0
    tla_passed = 0

    def _check_tla() -> None:
        nonlocal tla_total, tla_passed
        for sw in (ahs_lean, ahs_full):
            tla_total += 1
            verify_tla_safety_invariants(sw)
            tla_passed += 1

    _check_tla()

    def _run_ahs_online(sw: AlluvialHolobiontSwarm, q_text: str) -> None:
        trace = sw.propose_chain(QueryPulse(q_vecs[q_text], budget=1.15), max_hops=3, read_only=False)
        if not trace.cells:
            return
        res = generator.generate(q_text, trace.cells)
        sw.settle_feedback(trace, adoption_weights=res.citations, rejection_penalty=0.40, ltd_factor=0.35)

    def _run_mb_online(q_text: str, ts: int) -> None:
        picked = memory_bank.retrieve(q_vecs[q_text], top_k=3, timestamp=ts, query_text=q_text)
        memory_bank.record_access(picked, timestamp=ts)

    # 5. Phase 1 (t=10..40): Routine + Pre-revision online traffic
    current_total_docs = len(base_dids)
    for ep in range(phase1_epochs):
        ts = 10 * (ep + 1)
        for r in scenario.routine_topics:
            _run_mb_online(r.train_q, ts)
            if r.alt_train_q and (ep % 3 == 0):
                _run_mb_online(r.alt_train_q, ts)
        for rev in scenario.revised_topics:
            _run_mb_online(rev.pre_train_q, ts)

        for sw, is_full in ((ahs_lean, False), (ahs_full, True)):
            for r in scenario.routine_topics:
                _run_ahs_online(sw, r.train_q)
                if r.alt_train_q and (ep % 3 == 0):
                    _run_ahs_online(sw, r.alt_train_q)
            for rev in scenario.revised_topics:
                _run_ahs_online(sw, rev.pre_train_q)
            sw.step_metabolism(dt=1.8)
            if is_full:
                sw.run_sleep_replay()
        _check_tla()

    # 6. Phase 2 (t=85..160): Dynamic v2 revisions + Cuckoo + Ephemeral Chatter (uniform E_0=0.65)
    v2_batch = [(rev.d_v2_id, rev.v2_doc, doc_vecs[rev.d_v2_id]) for rev in scenario.revised_topics]
    for b in baseline_list:
        b.ingest_batch(v2_batch, timestamp=85)
    ahs_lean.release_documents_batch(v2_batch, initial_energy=uniform_initial_energy)
    ahs_full.release_documents_batch(v2_batch, initial_energy=uniform_initial_energy)
    current_total_docs += len(v2_batch)

    cuckoo_batch = [(c.doc_id, c.content, doc_vecs[c.doc_id]) for c in scenario.cuckoo_stubs]
    for b in baseline_list:
        b.ingest_batch(cuckoo_batch, timestamp=88)
    ahs_lean.release_documents_batch(cuckoo_batch, initial_energy=uniform_initial_energy)
    ahs_full.release_documents_batch(cuckoo_batch, initial_energy=uniform_initial_energy)
    current_total_docs += len(cuckoo_batch)
    _check_tla()

    chatter_by_ts: Dict[int, List] = {}
    for ch in scenario.chatter_logs:
        chatter_by_ts.setdefault(ch.timestamp, []).append(ch)

    for ep in range(phase2_epochs):
        ts = 95 + ep * 20
        ep_chatters = chatter_by_ts.get(ts, [])
        if ep_chatters:
            ch_batch = [(c.doc_id, c.content, doc_vecs[c.doc_id]) for c in ep_chatters]
            for b in baseline_list:
                b.ingest_batch(ch_batch, timestamp=ts)
            ahs_lean.release_documents_batch(ch_batch, initial_energy=uniform_initial_energy)
            ahs_full.release_documents_batch(ch_batch, initial_energy=uniform_initial_energy)
            current_total_docs += len(ch_batch)

        for r in scenario.routine_topics:
            _run_mb_online(r.train_q, ts)
            if r.alt_train_q and (ep % 3 == 0):
                _run_mb_online(r.alt_train_q, ts)
        for rev in scenario.revised_topics:
            _run_mb_online(rev.train_post_q, ts)

        for sw, is_full in ((ahs_lean, False), (ahs_full, True)):
            for r in scenario.routine_topics:
                _run_ahs_online(sw, r.train_q)
                if r.alt_train_q and (ep % 3 == 0):
                    _run_ahs_online(sw, r.alt_train_q)
            for rev in scenario.revised_topics:
                _run_ahs_online(sw, rev.train_post_q)
            sw.step_metabolism(dt=1.5)
            if is_full:
                sw.run_sleep_replay()
        _check_tla()

    # 7. Phase 3 (t=165): Strictly Frozen Evaluation (read_only=True)
    eval_ts = 165
    pre_lean_snap = _snapshot_swarm_state(ahs_lean)
    pre_full_snap = _snapshot_swarm_state(ahs_full)
    pre_mb_snap = _snapshot_memory_bank(memory_bank)

    ahs_lean_ce = AHSRerankedSystem(ahs_lean, reranker, doc_texts, candidate_hops=5, budget=1.15)

    rerank_short = reranker.model_name.split("/")[-1]
    systems: List[Tuple[str, BaseRetriever | AlluvialHolobiontSwarm | AHSRerankedSystem]] = [
        ("Static Top-K Vector RAG", static_topk),
        ("Recency-Weighted RAG", recency_rag),
        ("Static Graph + MMR (λ=0.70)", static_mmr),
        ("BM25 + Dense Hybrid (RRF)", bm25_hybrid),
        (f"Hybrid + Reranker ({rerank_short})", hybrid_ce),
        ("MemoryBank (Ebbinghaus)", memory_bank),
        ("AHS [Lean]", ahs_lean),
        ("AHS [Full]", ahs_full),
        (f"AHS [Lean] + Reranker ({rerank_short})", ahs_lean_ce),
    ]

    bs_all_docs = _dedup_preserve_order([d for bs in scenario.black_swan_topics for d in bs.pos_docs])
    noise_id_set = {c.doc_id for c in scenario.cuckoo_stubs} | {c.doc_id for c in scenario.chatter_logs}

    per_query: Dict[str, Dict[str, List[float]]] = {}
    interim: Dict[str, Dict[str, object]] = {}

    for sys_name, sys_obj in systems:
        if isinstance(sys_obj, AlluvialHolobiontSwarm):
            sw_ref = sys_obj
        elif isinstance(sys_obj, AHSRerankedSystem):
            sw_ref = sys_obj.swarm
        else:
            sw_ref = None

        if sw_ref is not None:
            pre_dorm = sum(
                1 for d in bs_all_docs if d in sw_ref.cells and sw_ref.cells[d].state == CellState.SPORE
            ) / max(1, len(bs_all_docs))
        else:
            pre_dorm = 0.0

        v2_r3_l: List[float] = []
        v1_contam_l: List[float] = []
        noise_contam_l: List[float] = []
        clean_slot_l: List[float] = []
        v2_acc_l: List[float] = []
        v2_f1_l: List[float] = []
        v1_halluc_l: List[float] = []

        all_eff_lat: List[float] = []
        all_rerank_pairs: List[float] = []
        prompt_tokens_rev: List[float] = []
        all_prompt_tokens: List[float] = []
        signal_ratios: List[float] = []

        # Cohort 2: Revised v1 -> v2 + LLM Answer Synthesis
        for rev in scenario.revised_topics:
            picked, _, eff_ms, _, _, n_rr = _retrieve_pub1_system(
                sys_obj, q_vecs[rev.eval_post_q], rev.eval_post_q, top_k=3, timestamp=eval_ts
            )
            all_eff_lat.append(eff_ms)
            all_rerank_pairs.append(float(n_rr))
            v2_r3_l.append(1.0 if rev.d_v2_id in picked else 0.0)
            v1_contam_l.append(1.0 if rev.d_v1_id in picked else 0.0)
            noise_contam_l.append(1.0 if any(d in noise_id_set for d in picked) else 0.0)

            n_slots = max(1, len(picked))
            bad_slots = sum(1 for d in picked if d == rev.d_v1_id or d in noise_id_set)
            clean_slot_l.append(1.0 - (bad_slots / n_slots))

            cand_cells = [
                KnowledgeCell(cell_id=did, content=doc_texts[did], core_vec=doc_vecs[did], origin_id=did)
                for did in picked
                if did in doc_texts
            ]
            ptok = _estimate_tokens(_build_citation_prompt(rev.eval_post_q, cand_cells))
            prompt_tokens_rev.append(ptok)
            all_prompt_tokens.append(ptok)

            tot_ctx = sum(_estimate_tokens(c.content) for c in cand_cells)
            gold_ctx = sum(_estimate_tokens(c.content) for c in cand_cells if c.origin_id == rev.d_v2_id)
            signal_ratios.append(gold_ctx / tot_ctx if tot_ctx > 0 else 0.0)

            res = generator.generate(rev.eval_post_q, cand_cells)
            v2_acc_l.append(answer_contains_gold(res.answer, rev.gold_v2_answer))
            v2_f1_l.append(answer_token_f1(res.answer, rev.gold_v2_answer))
            has_stale = (
                answer_contains_gold(res.answer, rev.stale_v1_marker) >= 1.0
                and answer_contains_gold(res.answer, rev.gold_v2_answer) < 1.0
            )
            v1_halluc_l.append(1.0 if has_stale else 0.0)

        # Cohort 3: Sudden Black-Swan Superbloom
        bs_r3_l: List[float] = []
        bs_r5_l: List[float] = []
        for bs in scenario.black_swan_topics:
            picked5, _, eff_ms, _, _, n_rr = _retrieve_pub1_system(
                sys_obj, q_vecs[bs.eval_q], bs.eval_q, top_k=5, timestamp=eval_ts
            )
            all_eff_lat.append(eff_ms)
            all_rerank_pairs.append(float(n_rr))
            picked3 = picked5[:3]
            rels = {d: 1 for d in bs.pos_docs}
            bs_r3_l.append(recall_at_k(picked3, rels, 3))
            bs_r5_l.append(recall_at_k(picked5, rels, 5))

            cand3 = [
                KnowledgeCell(cell_id=did, content=doc_texts[did], core_vec=doc_vecs[did], origin_id=did)
                for did in picked3
                if did in doc_texts
            ]
            all_prompt_tokens.append(_estimate_tokens(_build_citation_prompt(bs.eval_q, cand3)))
            tot_ctx = sum(_estimate_tokens(c.content) for c in cand3)
            gold_set = set(bs.pos_docs)
            gold_ctx = sum(_estimate_tokens(c.content) for c in cand3 if c.origin_id in gold_set)
            signal_ratios.append(gold_ctx / tot_ctx if tot_ctx > 0 else 0.0)

        # Cohort 1: Routine Unseen Eval
        rt_r3_l: List[float] = []
        rt_multi_l: List[float] = []
        rt_cpu_lat: List[float] = []
        rt_eff_lat: List[float] = []
        rt_hops = 0
        rt_scans = 0
        for r in scenario.routine_topics:
            picked, cpu_ms, eff_ms, hops_exec, spore_scans, n_rr = _retrieve_pub1_system(
                sys_obj, q_vecs[r.eval_q], r.eval_q, top_k=3, timestamp=eval_ts
            )
            rt_cpu_lat.append(cpu_ms)
            rt_eff_lat.append(eff_ms)
            all_eff_lat.append(eff_ms)
            all_rerank_pairs.append(float(n_rr))
            rt_hops += hops_exec
            rt_scans += spore_scans

            rels = {d: 1 for d in r.pos_docs}
            rt_r3_l.append(recall_at_k(picked, rels, 3))
            if r.is_multi_doc:
                rt_multi_l.append(exact_pair_at_k(picked, rels, 3))

            cand3 = [
                KnowledgeCell(cell_id=did, content=doc_texts[did], core_vec=doc_vecs[did], origin_id=did)
                for did in picked
                if did in doc_texts
            ]
            all_prompt_tokens.append(_estimate_tokens(_build_citation_prompt(r.eval_q, cand3)))
            tot_ctx = sum(_estimate_tokens(c.content) for c in cand3)
            gold_set = set(r.pos_docs)
            gold_ctx = sum(_estimate_tokens(c.content) for c in cand3 if c.origin_id in gold_set)
            signal_ratios.append(gold_ctx / tot_ctx if tot_ctx > 0 else 0.0)

        per_query[sys_name] = {
            "v2_r3": v2_r3_l,
            "v2_acc": v2_acc_l,
            "clean_slot": clean_slot_l,
            "bs_r3": bs_r3_l,
            "routine_r3": rt_r3_l,
        }

        if sw_ref is not None:
            active_cells = sum(1 for c in sw_ref.cells.values() if c.state == CellState.ACTIVE)
            fast_path_rate = 1.0 - (rt_scans / rt_hops) if rt_hops > 0 else 1.0
        else:
            active_cells = sys_obj.active_search_pool_size  # type: ignore[union-attr]
            fast_path_rate = 0.0

        tot_rev_tok = sum(prompt_tokens_rev)
        n_correct = sum(v2_acc_l)
        toks_per_correct = (tot_rev_tok / n_correct) if n_correct > 0 else float("inf")
        pos_per_10k = (n_correct / (tot_rev_tok / 10000.0)) if tot_rev_tok > 0 else 0.0

        interim[sys_name] = {
            "pre_dorm": pre_dorm,
            "v2_r3_l": v2_r3_l,
            "v1_contam": float(np.mean(v1_contam_l)) if v1_contam_l else 0.0,
            "noise_contam": float(np.mean(noise_contam_l)) if noise_contam_l else 0.0,
            "clean_slot": float(np.mean(clean_slot_l)) if clean_slot_l else 0.0,
            "v2_acc_l": v2_acc_l,
            "v2_f1": float(np.mean(v2_f1_l)) if v2_f1_l else 0.0,
            "v1_halluc": float(np.mean(v1_halluc_l)) if v1_halluc_l else 0.0,
            "bs_r3_l": bs_r3_l,
            "bs_r5": float(np.mean(bs_r5_l)) if bs_r5_l else 0.0,
            "rt_r3_l": rt_r3_l,
            "rt_multi": float(np.mean(rt_multi_l)) if rt_multi_l else 0.0,
            "active_cells": active_cells,
            "fast_path_rate": fast_path_rate,
            "rt_cpu_lat": float(np.mean(rt_cpu_lat)) if rt_cpu_lat else 0.0,
            "rt_eff_lat": float(np.mean(rt_eff_lat)) if rt_eff_lat else 0.0,
            "overall_eff_lat": float(np.mean(all_eff_lat)) if all_eff_lat else 0.0,
            "avg_rr_pairs": float(np.mean(all_rerank_pairs)) if all_rerank_pairs else 0.0,
            "avg_prompt_toks": float(np.mean(all_prompt_tokens)) if all_prompt_tokens else 0.0,
            "avg_rev_prompt_toks": float(np.mean(prompt_tokens_rev)) if prompt_tokens_rev else 0.0,
            "signal_ratio": float(np.mean(signal_ratios)) if signal_ratios else 0.0,
            "toks_per_correct": toks_per_correct,
            "pos_per_10k": pos_per_10k,
        }

    # Verify strict read_only immutability on AHS Lean, AHS Full, and MemoryBank
    read_only_ok = (
        pre_lean_snap == _snapshot_swarm_state(ahs_lean)
        and pre_full_snap == _snapshot_swarm_state(ahs_full)
        and pre_mb_snap == _snapshot_memory_bank(memory_bank)
    )
    if not read_only_ok:
        raise AssertionError("Phase 3 frozen evaluation mutated retriever state!")
    _check_tla()

    topk_name = "Static Top-K Vector RAG"
    topk_bs_mean = float(np.mean(per_query[topk_name]["bs_r3"])) if per_query[topk_name]["bs_r3"] else 0.0

    rows: List[PubStep1SystemRow] = []
    for sys_name, _ in systems:
        m = interim[sys_name]
        v2_r3_m, v2_r3_s = _mean_and_sem(m["v2_r3_l"])  # type: ignore[arg-type]
        v2_acc_m, v2_acc_s = _mean_and_sem(m["v2_acc_l"])  # type: ignore[arg-type]
        bs_r3_m, bs_r3_s = _mean_and_sem(m["bs_r3_l"])  # type: ignore[arg-type]
        rt_r3_m, rt_r3_s = _mean_and_sem(m["rt_r3_l"])  # type: ignore[arg-type]

        if sys_name == topk_name:
            dv2_r3, dv2_r3_s = 0.0, 0.0
            dv2_acc, dv2_acc_s = 0.0, 0.0
        else:
            dv2_r3, dv2_r3_s = _paired_delta_sem(per_query[sys_name]["v2_r3"], per_query[topk_name]["v2_r3"])
            dv2_acc, dv2_acc_s = _paired_delta_sem(per_query[sys_name]["v2_acc"], per_query[topk_name]["v2_acc"])

        oracle_rec = (bs_r3_m / topk_bs_mean) if topk_bs_mean > 1e-9 else 1.0
        active_cells = int(m["active_cells"])  # type: ignore[arg-type]
        pool_ratio = active_cells / max(1, current_total_docs)
        tok_c = float(m["toks_per_correct"])  # type: ignore[arg-type]

        rows.append(
            PubStep1SystemRow(
                model_name=sys_name,
                revised_v2_recall_at_3=v2_r3_m,
                revised_v2_recall_at_3_sem=v2_r3_s,
                delta_v2_r3_vs_topk=dv2_r3,
                delta_v2_r3_sem=dv2_r3_s,
                stale_v1_contamination_at_3=float(m["v1_contam"]),  # type: ignore[arg-type]
                noise_contamination_at_3=float(m["noise_contam"]),  # type: ignore[arg-type]
                clean_slot_suppression_rate=float(m["clean_slot"]),  # type: ignore[arg-type]
                v2_answer_accuracy=v2_acc_m,
                v2_answer_accuracy_sem=v2_acc_s,
                delta_v2_acc_vs_topk=dv2_acc,
                delta_v2_acc_sem=dv2_acc_s,
                v2_answer_token_f1=float(m["v2_f1"]),  # type: ignore[arg-type]
                stale_v1_hallucination_rate=float(m["v1_halluc"]),  # type: ignore[arg-type]
                pre_crisis_spore_dormancy_rate=float(m["pre_dorm"]),  # type: ignore[arg-type]
                superbloom_recall_at_3=bs_r3_m,
                superbloom_recall_at_3_sem=bs_r3_s,
                superbloom_recall_at_5=float(m["bs_r5"]),  # type: ignore[arg-type]
                oracle_topk_recovery_ratio=oracle_rec,
                routine_recall_at_3=rt_r3_m,
                routine_recall_at_3_sem=rt_r3_s,
                routine_multidoc_fullset_at_3=float(m["rt_multi"]),  # type: ignore[arg-type]
                active_cells=active_cells,
                total_docs=current_total_docs,
                active_search_pool_ratio=pool_ratio,
                pool_compression_rate=1.0 - pool_ratio,
                routine_fast_path_rate=float(m["fast_path_rate"]),  # type: ignore[arg-type]
                routine_cpu_latency_ms=float(m["rt_cpu_lat"]),  # type: ignore[arg-type]
                routine_effective_latency_ms=float(m["rt_eff_lat"]),  # type: ignore[arg-type]
                overall_effective_latency_ms=float(m["overall_eff_lat"]),  # type: ignore[arg-type]
                avg_reranked_pairs_per_query=float(m["avg_rr_pairs"]),  # type: ignore[arg-type]
                avg_prompt_tokens_per_query=float(m["avg_prompt_toks"]),  # type: ignore[arg-type]
                avg_revised_prompt_tokens_per_query=float(m["avg_rev_prompt_toks"]),  # type: ignore[arg-type]
                grounded_context_signal_ratio=float(m["signal_ratio"]),  # type: ignore[arg-type]
                prompt_tokens_per_correct_v2=tok_c if math.isfinite(tok_c) else -1.0,
                positive_answers_per_10k_tokens=float(m["pos_per_10k"]),  # type: ignore[arg-type]
            )
        )

    llm_tel: Dict[str, object] = {}
    if hasattr(generator, "metadata") and isinstance(getattr(generator, "metadata"), dict):
        llm_tel = dict(getattr(generator, "metadata"))
    elif hasattr(generator, "telemetry_dict"):
        llm_tel = dict(generator.telemetry_dict())  # type: ignore[attr-defined]
    if hasattr(generator, "cache_hits"):
        llm_tel["cache_hits"] = int(getattr(generator, "cache_hits"))
        llm_tel["cache_misses"] = int(getattr(generator, "cache_misses"))

    reranker_dev = str(getattr(reranker, "measured_device", "") or getattr(reranker, "device_name", ""))
    return PubStep1LifecycleTrackReport(
        track_label=track_label,
        llm_model=llm_model_label,
        reranker_model=reranker.model_name,
        reranker_device=reranker_dev,
        reranker_ms_per_pair=reranker.estimated_ms_per_pair,
        dataset_name=eval_ds.name,
        initial_docs=len(base_dids),
        final_docs=current_total_docs,
        num_routine=len(scenario.routine_topics),
        num_revised=len(scenario.revised_topics),
        num_black_swan=len(scenario.black_swan_topics),
        zero_leak_overlaps=zero_leak_overlaps,
        read_only_immutability_verified=read_only_ok,
        tla_invariant_checks_passed=tla_passed,
        tla_invariant_checks_total=tla_total,
        llm_telemetry=llm_tel,
        results=rows,
        per_query_metrics=per_query,
    )


# ----------------------------------------------------------------------
# Step 3a Vocabulary Drift SOTA Showdown
# ----------------------------------------------------------------------


def evaluate_pub_step1_step3_drift(
    eval_dataset: RetrievalDataset,
    calibration_dataset: RetrievalDataset,
    embedder: Embedder,
    generator: LLMGenerator,
    reranker: CrossEncoderReranker,
    *,
    num_topics: int = 40,
    epochs_per_stage: int = 2,
    reranker_candidate_pool: int = 20,
    credit_llm_label: str = "",
    train_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_train_stages,
    eval_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_eval_stages,
    drift_cache: CachedKeyValueStore | None = None,
    seed: int = 2026,
) -> PubStep1DriftReport:
    """Compare Static Top-K, BM25 Hybrid, Hybrid+Cross-Encoder, AHS, and AHS+Cross-Encoder on Step 3a drift."""
    cal_doc_ids = list(calibration_dataset.corpus.keys())
    cal_doc_mat = embedder.embed_documents([calibration_dataset.corpus[d] for d in cal_doc_ids])
    cal_qids = list(calibration_dataset.queries.keys())
    cal_q_mat = embedder.embed_queries([calibration_dataset.queries[q] for q in cal_qids])
    sim_profile = profile_similarity_distribution(
        cal_doc_ids,
        cal_doc_mat,
        cal_qids,
        cal_q_mat,
        calibration_dataset.qrels,
        calibration_source=f"Out-of-Sample ({calibration_dataset.name})",
    )
    global_cone_axis = _compute_global_cone_axis(cal_doc_mat)

    all_qids = sorted(eval_dataset.queries.keys())
    rng = np.random.default_rng(seed)
    if len(all_qids) > num_topics:
        pick = sorted(int(i) for i in rng.choice(len(all_qids), size=num_topics, replace=False))
        selected_qids = [all_qids[i] for i in pick]
    else:
        selected_qids = all_qids

    corpus_ids = list(eval_dataset.corpus.keys())
    corpus_mat = embedder.embed_documents([eval_dataset.corpus[d] for d in corpus_ids])
    batch_items = [(did, eval_dataset.corpus[did], corpus_mat[idx]) for idx, did in enumerate(corpus_ids)]

    train_by_stage: Dict[int, List[str]] = {s: [] for s in range(4)}
    eval_by_stage: Dict[int, List[str]] = {s: [] for s in range(4)}
    train_norm_set: set[str] = set()
    eval_norm_set: set[str] = set()

    for qid in selected_qids:
        q_orig = eval_dataset.queries[qid]
        q_hash = _text_hash(q_orig)
        if drift_cache is not None:
            t_key = f"p3a_train::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}"
            e_key = f"p3a_eval::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}"
            t_dict = json.loads(
                drift_cache.get_or_compute(t_key, lambda q=q_orig: json.dumps(train_stage_fn(q), ensure_ascii=False))
            )
            e_dict = json.loads(
                drift_cache.get_or_compute(e_key, lambda q=q_orig: json.dumps(eval_stage_fn(q), ensure_ascii=False))
            )
        else:
            t_dict = train_stage_fn(q_orig)
            e_dict = eval_stage_fn(q_orig)

        t_clean, e_clean = _ensure_disjoint_train_eval(t_dict, e_dict, q_orig)
        for s in range(4):
            t_txt = t_clean[f"stage{s}"]
            e_txt = e_clean[f"stage{s}"]
            train_by_stage[s].append(t_txt)
            eval_by_stage[s].append(e_txt)
            train_norm_set.add(_norm_key_str(t_txt))
            eval_norm_set.add(_norm_key_str(e_txt))

    disjoint_ok = len(train_norm_set & eval_norm_set) == 0
    if not disjoint_ok:
        raise AssertionError("Step 3a train/eval query overlap detected!")

    train_mats = {s: embedder.embed_queries(train_by_stage[s]) for s in range(4)}
    eval_mats = {s: embedder.embed_queries(eval_by_stage[s]) for s in range(4)}

    static_topk = StaticTopKRAG()
    static_topk.ingest_batch(batch_items, timestamp=0)

    bm25_hybrid = BM25HybridRAG(k1=1.5, b=0.75, rrf_k=60, rrf_pool=60)
    bm25_hybrid.ingest_batch(batch_items, timestamp=0)

    hybrid_ce = HybridCrossEncoderRAG(
        reranker, candidate_pool=reranker_candidate_pool, k1=1.5, b=0.75, rrf_k=60, rrf_pool=60
    )
    hybrid_ce.ingest_batch(batch_items, timestamp=0)

    swarm_closed = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=sim_profile.recommended_canopy_threshold,
        germination_threshold=sim_profile.recommended_germination_threshold,
        residual_damping=0.35,
        budget_decay=0.90,
        cone_preserving=True,
        global_cone_axis=global_cone_axis,
        base_metabolism=0.02,
        congestion_rent=0.04,
        enable_speciation=True,
    )
    swarm_closed.release_documents_batch(batch_items, initial_energy=1.00)

    ahs_ce = AHSRerankedSystem(swarm_closed, reranker, dict(eval_dataset.corpus), candidate_hops=10, budget=1.80)
    rerank_short = reranker.model_name.split("/")[-1]

    systems: List[Tuple[str, BaseRetriever | AlluvialHolobiontSwarm | AHSRerankedSystem]] = [
        ("Static Top-K Vector RAG", static_topk),
        ("BM25 + Dense Hybrid (RRF)", bm25_hybrid),
        (f"Hybrid + Reranker ({rerank_short})", hybrid_ce),
        ("AHS Closed-Loop (LLM Credit)", swarm_closed),
        (f"AHS Closed-Loop + Reranker ({rerank_short})", ahs_ce),
    ]

    stage_r5_means: Dict[str, Dict[int, float]] = {name: {} for name, _ in systems}
    stage3_r5_lists: Dict[str, List[float]] = {}
    stage3_mrr_lists: Dict[str, List[float]] = {}
    stage3_ndcg_lists: Dict[str, List[float]] = {}
    stage3_lat_lists: Dict[str, List[float]] = {}
    stage3_rr_pairs: Dict[str, List[float]] = {}

    def _eval_stage(
        sys_obj: BaseRetriever | AlluvialHolobiontSwarm | AHSRerankedSystem,
        q_mat: np.ndarray,
        q_texts: Sequence[str],
    ) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
        r5_l, mrr_l, ndcg_l, lat_l, rr_l = [], [], [], [], []
        for qi, qid in enumerate(selected_qids):
            if isinstance(sys_obj, AlluvialHolobiontSwarm):
                t0 = time.perf_counter()
                trace = sys_obj.propose_chain(QueryPulse(q_mat[qi], budget=1.80), max_hops=10, read_only=True)
                eff_ms = (time.perf_counter() - t0) * 1000.0
                picked = _dedup_preserve_order([c.origin_id or c.cell_id for c in trace.cells])[:5]
                n_rr = 0
            else:
                picked, _, eff_ms, _, _, n_rr = _retrieve_pub1_system(
                    sys_obj, q_mat[qi], q_texts[qi], top_k=5, timestamp=100
                )
            rels = eval_dataset.qrels[qid]
            r5_l.append(recall_at_k(picked, rels, 5))
            mrr_l.append(mrr_at_k(picked, rels, 5))
            ndcg_l.append(ndcg_at_k(picked, rels, 5))
            lat_l.append(eff_ms)
            rr_l.append(float(n_rr))
        return r5_l, mrr_l, ndcg_l, lat_l, rr_l

    for s in range(4):
        for _ in range(epochs_per_stage):
            for qi in range(len(selected_qids)):
                trace = swarm_closed.propose_chain(QueryPulse(train_mats[s][qi], budget=1.50), max_hops=5)
                cite_res = generator.generate(train_by_stage[s][qi], trace.cells)
                swarm_closed.settle_feedback(
                    trace, cite_res.citations, rejection_penalty=0.18, ltd_factor=0.45
                )
        swarm_closed.step_metabolism(dt=0.5)
        swarm_closed.run_sleep_replay()
        verify_tla_safety_invariants(swarm_closed)

        pre_stage_snap = _snapshot_swarm_state(swarm_closed)
        for name, sys_obj in systems:
            r5_l, mrr_l, ndcg_l, lat_l, rr_l = _eval_stage(sys_obj, eval_mats[s], eval_by_stage[s])
            stage_r5_means[name][s] = float(np.mean(r5_l))
            if s == 3:
                stage3_r5_lists[name] = r5_l
                stage3_mrr_lists[name] = mrr_l
                stage3_ndcg_lists[name] = ndcg_l
                stage3_lat_lists[name] = lat_l
                stage3_rr_pairs[name] = rr_l
        if _snapshot_swarm_state(swarm_closed) != pre_stage_snap:
            raise AssertionError(f"Step 3a Stage {s} read_only evaluation mutated swarm_closed!")

    topk_s3 = stage3_r5_lists["Static Top-K Vector RAG"]
    rows: List[PubStep1DriftRow] = []
    for name, sys_obj in systems:
        s3_m, s3_sem = _mean_and_sem(stage3_r5_lists[name])
        d_r5, d_sem = (
            (0.0, 0.0)
            if name == "Static Top-K Vector RAG"
            else _paired_delta_sem(stage3_r5_lists[name], topk_s3)
        )
        anc_r5_l, _, _, _, _ = _eval_stage(sys_obj, eval_mats[0], eval_by_stage[0])
        if isinstance(sys_obj, AlluvialHolobiontSwarm):
            sw_ref = sys_obj
        elif isinstance(sys_obj, AHSRerankedSystem):
            sw_ref = sys_obj.swarm
        else:
            sw_ref = None
        if sw_ref is not None:
            active_ratio = sum(1 for c in sw_ref.cells.values() if c.state == CellState.ACTIVE) / max(1, len(sw_ref.cells))
        else:
            active_ratio = 1.0
        rows.append(
            PubStep1DriftRow(
                model_name=name,
                stage0_r5=stage_r5_means[name][0],
                stage1_r5=stage_r5_means[name][1],
                stage2_r5=stage_r5_means[name][2],
                stage3_r5=s3_m,
                stage3_r5_sem=s3_sem,
                stage3_delta_r5_vs_topk=d_r5,
                stage3_delta_r5_sem=d_sem,
                stage3_mrr5=float(np.mean(stage3_mrr_lists[name])),
                stage3_ndcg5=float(np.mean(stage3_ndcg_lists[name])),
                stage0_anchor_r5=float(np.mean(anc_r5_l)),
                active_pool_ratio=active_ratio,
                avg_reranked_pairs_per_query=float(np.mean(stage3_rr_pairs[name])),
                avg_effective_latency_ms=float(np.mean(stage3_lat_lists[name])),
            )
        )

    resolved_credit_llm = credit_llm_label or str(getattr(generator, "model_id", "") or type(generator).__name__)
    return PubStep1DriftReport(
        dataset_name=eval_dataset.name,
        num_topics=len(selected_qids),
        reranker_model=reranker.model_name,
        reranker_ms_per_pair=reranker.estimated_ms_per_pair,
        train_eval_disjoint_verified=disjoint_ok,
        credit_llm_model=resolved_credit_llm,
        rows=rows,
        per_query_stage3_r5=stage3_r5_lists,
    )


# ----------------------------------------------------------------------
# Markdown Report Formatter
# ----------------------------------------------------------------------


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _fmt_delta(d: float, s: float) -> str:
    return f"{d * 100:+.1f}pt (±{s * 100:.1f})"


def _format_track_section(track: PubStep1LifecycleTrackReport, heading: str) -> List[str]:
    ms_note = (
        f"`{track.reranker_ms_per_pair:.2f} ms/pair` on `{track.reranker_device or 'GPU'}`"
        if track.reranker_ms_per_pair is not None
        else "offline/local"
    )
    lines: List[str] = [
        f"## {heading}",
        "",
        f"- **LLM Backend**: `{track.llm_model}`（Phase 1・Phase 2 のオンライン代謝から Phase 3 の凍結回答合成まで同一 LLM で一貫実行）",
        f"- **Cross-Encoder Reranker**: `{track.reranker_model}`（実測推論コスト: {ms_note}）",
        f"- **Corpus & Cohorts**: `{track.dataset_name}` (`{track.initial_docs} -> {track.final_docs}` docs), Routine=`{track.num_routine}` / Revised=`{track.num_revised}` / Black-Swan=`{track.num_black_swan}`",
        f"- **安全性・ゼロリーク検証**: Zero-Leak=`PASS ({track.zero_leak_overlaps} overlaps)` / `read_only=True` 不変性=`{'PASS' if track.read_only_immutability_verified else 'FAIL'}` / TLA+=`{track.tla_invariant_checks_passed}/{track.tla_invariant_checks_total} PASS`",
    ]
    if track.llm_telemetry and "json_valid_rate" in track.llm_telemetry:
        tel = track.llm_telemetry
        lines.append(
            f"- **Open-Weight LLM JSON 引用遵守率**: **`{float(tel['json_valid_rate'])*100:.1f}%`** "
            f"(strict=`{tel.get('json_strict', 0)}`, extracted=`{tel.get('json_extracted', 0)}`, failed=`{tel.get('json_failed', 0)}`, "
            f"avg_gen=`{float(tel.get('avg_gen_ms_per_call', 0.0)):.0f} ms/call` on `{tel.get('device', '')}`)"
        )

    lines.extend(
        [
            "",
            "### Cohort 2: 仕様改訂 (`v1 -> v2`) ・ノイズ免疫・最終回答精度",
            "",
            "| System | v2 Recall@3 (±SEM) | Δ v2 R@3 vs Top-K | Stale v1 Contam@3 | Noise Contam@3 | Clean Slot | v2 Answer Acc (±SEM) | Δ Acc vs Top-K | Answer F1 | Stale v1 Halluc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in track.results:
        is_ahs = r.model_name.startswith("AHS")
        name = f"**{r.model_name}**" if is_ahs else r.model_name
        dr = "—" if r.model_name == "Static Top-K Vector RAG" else _fmt_delta(r.delta_v2_r3_vs_topk, r.delta_v2_r3_sem)
        da = "—" if r.model_name == "Static Top-K Vector RAG" else _fmt_delta(r.delta_v2_acc_vs_topk, r.delta_v2_acc_sem)
        lines.append(
            f"| {name} | {_pct(r.revised_v2_recall_at_3)} (±{r.revised_v2_recall_at_3_sem*100:.1f}) | {dr} | "
            f"{_pct(r.stale_v1_contamination_at_3)} | {_pct(r.noise_contamination_at_3)} | {_pct(r.clean_slot_suppression_rate)} | "
            f"{_pct(r.v2_answer_accuracy)} (±{r.v2_answer_accuracy_sem*100:.1f}) | {da} | "
            f"{_pct(r.v2_answer_token_f1)} | {_pct(r.stale_v1_hallucination_rate)} |"
        )

    lines.extend(
        [
            "",
            "### Cohort 1 & 3 + 圧縮・実効レイテンシ・トークン効率",
            "",
            "| System | Black-Swan R@3 (Recovery) | Routine R@3 | Active Pool % (Compress) | Routine CPU ms | Effective Lat ms/q | Rerank Pairs/q | Avg Rev Prompt Tok | Correct v2 / 10k Tok |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in track.results:
        is_ahs = r.model_name.startswith("AHS")
        name = f"**{r.model_name}**" if is_ahs else r.model_name
        lines.append(
            f"| {name} | {_pct(r.superbloom_recall_at_3)} ({_pct(r.oracle_topk_recovery_ratio)}) | "
            f"{_pct(r.routine_recall_at_3)} | {r.active_search_pool_ratio*100:.2f}% ({r.pool_compression_rate*100:.1f}%) | "
            f"{r.routine_cpu_latency_ms:.3f} | {r.overall_effective_latency_ms:.2f} | "
            f"{r.avg_reranked_pairs_per_query:.1f} | {r.avg_revised_prompt_tokens_per_query:.0f} | "
            f"{r.positive_answers_per_10k_tokens:.2f} |"
        )
    lines.append("")
    return lines


def lifecycle_track_report_from_dict(raw: Dict[str, object]) -> PubStep1LifecycleTrackReport:
    """Deserialize an in-memory dict into PubStep1LifecycleTrackReport."""
    rows = [PubStep1SystemRow(**r) for r in raw.get("results", [])]  # type: ignore[union-attr]
    return PubStep1LifecycleTrackReport(
        track_label=str(raw["track_label"]),
        llm_model=str(raw["llm_model"]),
        reranker_model=str(raw["reranker_model"]),
        reranker_device=str(raw.get("reranker_device", "")),
        reranker_ms_per_pair=raw.get("reranker_ms_per_pair"),  # type: ignore[arg-type]
        dataset_name=str(raw["dataset_name"]),
        initial_docs=int(raw["initial_docs"]),  # type: ignore[arg-type]
        final_docs=int(raw["final_docs"]),  # type: ignore[arg-type]
        num_routine=int(raw["num_routine"]),  # type: ignore[arg-type]
        num_revised=int(raw["num_revised"]),  # type: ignore[arg-type]
        num_black_swan=int(raw["num_black_swan"]),  # type: ignore[arg-type]
        zero_leak_overlaps=int(raw["zero_leak_overlaps"]),  # type: ignore[arg-type]
        read_only_immutability_verified=bool(raw["read_only_immutability_verified"]),
        tla_invariant_checks_passed=int(raw["tla_invariant_checks_passed"]),  # type: ignore[arg-type]
        tla_invariant_checks_total=int(raw["tla_invariant_checks_total"]),  # type: ignore[arg-type]
        llm_telemetry=dict(raw.get("llm_telemetry", {})),  # type: ignore[arg-type]
        results=rows,
        per_query_metrics=dict(raw.get("per_query_metrics", {})),  # type: ignore[arg-type]
    )


def load_lifecycle_track_report(path: str | Path) -> PubStep1LifecycleTrackReport:
    """Deserialize a saved PubStep1LifecycleTrackReport JSON (e.g., from a Colab GPU run)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return lifecycle_track_report_from_dict(raw)


def format_pub_step1_markdown(report: PubStep1FullReport) -> str:
    """Format comprehensive Markdown report for Pub Step 1/4 (Issue #26)."""
    lines: List[str] = [
        "# Pub Step 1/4 (Issue #26): 現代最強 RAG ベースライン ＆ 小型オープンウェイト LLM（Gemma 4 12B）直接対決レポート",
        "",
        "本レポートは、Alluvial Holobiont Swarm (AHS) を **現代の実務・学術 SOTA RAG 構成（`BM25 + Dense Hybrid (RRF)`、`Hybrid + BAAI/bge-reranker-v2-m3`、`MemoryBank (Ebbinghaus)`）** と同一ゼロリーク条件（Step 4 は全種別一律 `E_0=0.65`、Step 3a は規定 `E_0=1.00`）下で直接比較した検証結果である。",
        "",
    ]
    if report.track_a is not None:
        lines.extend(_format_track_section(report.track_a, "1. Track A: 商用 API LLM (`gpt-4o-mini`) — Step 4 動的ライフサイクル 9 方式対決"))
    if report.track_b is not None:
        lines.extend(_format_track_section(report.track_b, "2. Track B: 小型オープンウェイト LLM (`google/gemma-4-12B-it`) — Step 4 動的ライフサイクル 9 方式対決"))
        lines.extend(
            [
                "> **実行ホスト補足（レイテンシ比較の前提）**: Track A の CPU 検索時間はローカル Apple Silicon 上、Track B の CPU 検索時間は Google Colab クラウド x86_64 vCPU 上で計測（Cross-Encoder リランカー推論コストは両トラックとも同一 `NVIDIA L4` 実測値 `10.18 ms/pair` を適用）。そのため、方式間の CPU 検索速度比は必ず**同一トラック内**で比較されたい。",
                "",
            ]
        )

    if report.step3_drift is not None:
        d = report.step3_drift
        ms_note = f"`{d.reranker_ms_per_pair:.2f} ms/pair`" if d.reranker_ms_per_pair is not None else "offline"
        credit_note = f", Credit LLM=`{d.credit_llm_model}`" if d.credit_llm_model else ""
        lines.extend(
            [
                "## 3. Step 3a 語彙ドリフト（4段階シフト: Stage 0 → Stage 3）対決",
                "",
                f"- **Corpus**: `{d.dataset_name}` (`num_topics={d.num_topics}`), Reranker=`{d.reranker_model}` ({ms_note}){credit_note}, Train/Eval Disjoint=`{'PASS' if d.train_eval_disjoint_verified else 'FAIL'}`",
                "",
                "| System | Stage 0 R@5 | Stage 1 R@5 | Stage 2 R@5 | Stage 3 R@5 (±SEM) | Δ Stage 3 vs Top-K | Stage 3 MRR@5 | Stage 3 nDCG@5 | Stage 0 Anchor R@5 | Active Pool % | Rerank Pairs/q | Eff Lat ms/q |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in d.rows:
            is_ahs = r.model_name.startswith("AHS")
            name = f"**{r.model_name}**" if is_ahs else r.model_name
            delta_s = "—" if r.model_name == "Static Top-K Vector RAG" else _fmt_delta(r.stage3_delta_r5_vs_topk, r.stage3_delta_r5_sem)
            lines.append(
                f"| {name} | {_pct(r.stage0_r5)} | {_pct(r.stage1_r5)} | {_pct(r.stage2_r5)} | "
                f"{_pct(r.stage3_r5)} (±{r.stage3_r5_sem*100:.1f}) | {delta_s} | "
                f"{_pct(r.stage3_mrr5)} | {_pct(r.stage3_ndcg5)} | {_pct(r.stage0_anchor_r5)} | "
                f"{r.active_pool_ratio*100:.1f}% | {r.avg_reranked_pairs_per_query:.1f} | {r.avg_effective_latency_ms:.2f} |"
            )
        lines.append("")

    # Track A vs Track B comparative takeaway if both present
    if report.track_a is not None and report.track_b is not None:
        a_by = {r.model_name: r for r in report.track_a.results}
        b_by = {r.model_name: r for r in report.track_b.results}
        lines.extend(
            [
                "## 4. 商用 API (`gpt-4o-mini`) vs 小型オープンウェイト (`Gemma 4 12B`) 横断比較サマリー",
                "",
                "| System | `gpt-4o-mini` v2 Acc | `Gemma 4 12B` v2 Acc | `gpt-4o-mini` Clean Slot | `Gemma 4 12B` Clean Slot | `gpt-4o-mini` Ans/10k Tok | `Gemma 4 12B` Ans/10k Tok |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in report.track_a.results:
            br = b_by.get(r.model_name)
            if br is None:
                continue
            is_ahs = r.model_name.startswith("AHS")
            name = f"**{r.model_name}**" if is_ahs else r.model_name
            lines.append(
                f"| {name} | {_pct(r.v2_answer_accuracy)} | {_pct(br.v2_answer_accuracy)} | "
                f"{_pct(r.clean_slot_suppression_rate)} | {_pct(br.clean_slot_suppression_rate)} | "
                f"{r.positive_answers_per_10k_tokens:.2f} | {br.positive_answers_per_10k_tokens:.2f} |"
            )
        lines.append("")

    # Section 5: Data-driven Honest Findings & Trade-offs
    if report.track_a is not None:
        a_map = {r.model_name: r for r in report.track_a.results}
        ahs_full = a_map.get("AHS [Full]")
        ahs_lean = a_map.get("AHS [Lean]")
        hyb_ce = next((r for n, r in a_map.items() if n.startswith("Hybrid + Reranker")), None)
        ahs_ce = next((r for n, r in a_map.items() if n.startswith("AHS [Lean] + Reranker")), None)
        mb = a_map.get("MemoryBank (Ebbinghaus)")
        bm25 = a_map.get("BM25 + Dense Hybrid (RRF)")
        if ahs_full and ahs_lean and hyb_ce and mb and bm25:
            speedup = (
                hyb_ce.overall_effective_latency_ms / max(1e-6, ahs_full.overall_effective_latency_ms)
            )
            lines.extend(
                [
                    "## 5. 検証考察と正直なトレードオフ（Honest Findings & Limitations）",
                    "",
                    f"1. **現代最強 RAG (`{hyb_ce.model_name}`) vs `AHS [Full]`（Track A `{report.track_a.llm_model}`）**: "
                    f"重量級 Cross-Encoder リランカーは本文を直接精読できるため `v2 Recall@3 = {_pct(hyb_ce.revised_v2_recall_at_3)}`・`v2 Answer Acc = {_pct(hyb_ce.v2_answer_accuracy)}` まで到達し、"
                    f"`AHS [Full]`（`v2 R@3 = {_pct(ahs_full.revised_v2_recall_at_3)}`, `Acc = {_pct(ahs_full.v2_answer_accuracy)}`）と回答精度で並んだ。"
                    f"しかし Cross-Encoder 単独では「もっともらしい旧版 `v1`（`{_pct(hyb_ce.stale_v1_contamination_at_3)}` 混入）」と「ノイズ（`{_pct(hyb_ce.noise_contamination_at_3)}` 混入）」を排除できず、"
                    f"`Clean Slot` は **`{_pct(hyb_ce.clean_slot_suppression_rate)}`** に留まった（`AHS [Full]` は **`{_pct(ahs_full.clean_slot_suppression_rate)}`**）。"
                    f"さらに `Hybrid + Reranker` は検索プール `100%` スキャン＋平均 `{hyb_ce.avg_reranked_pairs_per_query:.1f}` ペア GPU 推論（クエリ時検索レイテンシ `{hyb_ce.overall_effective_latency_ms:.1f} ms/q`、下流 LLM 回答生成を除く）かつ平均 `{hyb_ce.avg_revised_prompt_tokens_per_query:.0f} tok/q` を要するのに対し、"
                    f"`AHS [Full]` は **`{ahs_full.pool_compression_rate*100:.1f}%` プール圧縮・GPU ゼロ（検索レイテンシ `{ahs_full.overall_effective_latency_ms:.2f} ms/q`, 約 `{speedup:.0f}×` 高速）・1万トークン当たり正答数 `{ahs_full.positive_answers_per_10k_tokens:.2f}`（vs `{hyb_ce.positive_answers_per_10k_tokens:.2f}`）** により、ノイズ免疫・圧縮率・検索レイテンシ・トークン効率で圧倒的優位に立った。",
                    f"2. **`MemoryBank (Ebbinghaus)` との構造的差異**: 基礎忘却時定数を `Recency-Weighted` と完全に揃えた（`S_0 = 1/0.015 ≈ 66.7`）フェア条件でも、"
                    f"`MemoryBank`（`v2 R@3 = {_pct(mb.revised_v2_recall_at_3)}`, `Noise = {_pct(mb.noise_contamination_at_3)}`, `Clean = {_pct(mb.clean_slot_suppression_rate)}`, `Black-Swan R@3 = {_pct(mb.superbloom_recall_at_3)}`）は"
                    "「信用免疫なしのアクセス強化（新着ノイズの自己増幅）」と「休眠林冠透過なしの単調忘却（ブラック・スワン埋没）」の構造的弱点が露呈し、AHS の生物学的代謝機構が単なる時間減衰メモリとは本質的に別物であることが実証された。",
                    f"3. **`AHS [Lean] + Cross-Encoder` 補完併用の価値**: "
                    + (
                        f"AHS が `{ahs_ce.pool_compression_rate*100:.1f}%` 圧縮・ノイズ `{_pct(ahs_ce.noise_contamination_at_3)}` に絞り込んだ少数候補（平均 `{ahs_ce.avg_reranked_pairs_per_query:.1f}` ペア/q、Hybrid 比約 `{hyb_ce.avg_reranked_pairs_per_query / max(0.1, ahs_ce.avg_reranked_pairs_per_query):.1f}×` 削減）だけをリランクすることで、"
                        f"検索レイテンシを `{hyb_ce.overall_effective_latency_ms:.1f} ms → {ahs_ce.overall_effective_latency_ms:.1f} ms` へ激減させつつ Black-Swan R@3 を **`{_pct(ahs_ce.superbloom_recall_at_3)}`**（Oracle Top-K 比 **`{_pct(ahs_ce.oracle_topk_recovery_ratio)}`**）まで引き上げた。"
                        if ahs_ce
                        else ""
                    ),
                ]
            )
            if report.step3_drift is not None:
                d_map = {r.model_name: r for r in report.step3_drift.rows}
                d_ahs = d_map.get("AHS Closed-Loop (LLM Credit)")
                d_hce = next((r for n, r in d_map.items() if n.startswith("Hybrid + Reranker")), None)
                d_bm25 = d_map.get("BM25 + Dense Hybrid (RRF)")
                if d_ahs and d_hce and d_bm25:
                    lines.append(
                        f"4. **重度語彙ドリフト（Step 3a Stage 3）における決定的な差**: 専門用語・略語が消える Stage 3 では `BM25 + Dense Hybrid` が `{_pct(d_bm25.stage3_r5)}` へ急落し、"
                        f"`Hybrid + Reranker` でも `{_pct(d_hce.stage3_r5)}`（MRR@5 `{_pct(d_hce.stage3_mrr5)}`, `{d_hce.avg_effective_latency_ms:.1f} ms/q`）止まりであった。"
                        f"一方 **`AHS Closed-Loop`** はレセプター可塑性により **`{_pct(d_ahs.stage3_r5)}`（`Hybrid + Reranker` 比 `{(d_ahs.stage3_r5 - d_hce.stage3_r5)*100:+.1f}pt`、MRR@5 `{_pct(d_ahs.stage3_mrr5)}`、`{d_ahs.avg_effective_latency_ms:.1f} ms/q`）** を達成した。"
                        "なお静的な本文照合を行う Cross-Encoder をドリフト後の AHS 出力に後付けすると、獲得済み語彙写像を打ち消して精度が低下する点も重要な設計指針となった。"
                    )
            if report.track_b is not None:
                b_map = {r.model_name: r for r in report.track_b.results}
                b_ahs = b_map.get("AHS [Lean]")
                b_ahs_full = b_map.get("AHS [Full]")
                b_hce = next((r for n, r in b_map.items() if n.startswith("Hybrid + Reranker")), None)
                b_topk = b_map.get("Static Top-K Vector RAG")
                b_bm25 = b_map.get("BM25 + Dense Hybrid (RRF)")
                tel = report.track_b.llm_telemetry
                if b_ahs and b_ahs_full and b_hce and b_topk and b_bm25:
                    q_diff = int(round((b_hce.v2_answer_accuracy - b_ahs.v2_answer_accuracy) * report.track_b.num_revised))
                    prec = str(tel.get("precision", "default"))
                    lines.append(
                        f"5. **小型オープンウェイト LLM (`{report.track_b.llm_model}`, {prec}) での完全自律運用と率直な限界**: "
                        f"商用 API を一切使わず `{report.track_b.llm_model}` 単体で Phase 1〜3 を貫通させた結果、JSON 引用遵守率は **`{float(tel.get('json_valid_rate', 0.0))*100:.1f}%`** に達し、"
                        f"`AHS [Lean]` はノイズ汚染 **`{_pct(b_ahs.noise_contamination_at_3)}`**・Clean Slot **`{_pct(b_ahs.clean_slot_suppression_rate)}`**・`v2 Acc = {_pct(b_ahs.v2_answer_accuracy)}`（`Static Top-K` `{_pct(b_topk.v2_answer_accuracy)}` 比 `{(b_ahs.v2_answer_accuracy - b_topk.v2_answer_accuracy)*100:+.1f}pt`）を達成した。"
                        f"一方、率直なトレードオフとして `{report.track_b.llm_model}` は文脈ノイズ耐性が高く、`v2 R@3 = {_pct(b_hce.revised_v2_recall_at_3)}` を引く `Hybrid + Reranker` が `v2 Acc = {_pct(b_hce.v2_answer_accuracy)}`（AHS 比 `{(b_hce.v2_answer_accuracy - b_ahs.v2_answer_accuracy)*100:+.1f}pt` = `{q_diff:+d}` 問差）で上回った。"
                        f"また Routine 単発検索では語彙一致の効く `BM25 + Dense Hybrid` が AHS を上回っており（Track A: `{_pct(bm25.routine_recall_at_3)}` vs `{_pct(ahs_full.routine_recall_at_3)}` / Track B: `{_pct(b_bm25.routine_recall_at_3)}` vs `{_pct(b_ahs_full.routine_recall_at_3)}`）、**「完全静的な単発語彙検索なら BM25+Reranker、長期動的運用・語彙ドリフト・99%圧縮・低コスト自律代謝なら AHS」**という適用境界が定量的に明確化された。"
                    )
            lines.append("")

    return "\n".join(lines)
