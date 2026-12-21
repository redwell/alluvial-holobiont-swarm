"""Bench Step 2/4: HotpotQA multi-hop holobiont assembly, LLM credit assignment, and sleep bypass evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
import re
import time
from typing import Callable, Dict, List, Sequence
import urllib.request

import numpy as np

from ..embeddings import Embedder
from ..env import resolve_openai_api_key
from ..llm import LLMGenerator
from ..models import CellState, QueryPulse, normalize
from ..swarm import AlluvialHolobiontSwarm
from .baselines import BaseRetriever, StaticGraphMMRRAG, StaticTopKRAG
from .cache import CachedKeyValueStore
from .datasets import RetrievalDataset
from .real_eval import (
    AHSColdStartAdapter,
    SimilarityProfile,
    _dedup_preserve_order,
    _mean_and_sem,
    _positive_qrels,
    mrr_at_k,
    profile_similarity_distribution,
    recall_at_k,
)


def exact_pair_at_k(retrieved: Sequence[str], relevant: Dict[str, int], k: int) -> float:
    """Return 1.0 iff ALL positive supporting-fact documents are recovered within top-k."""
    pos = _positive_qrels(relevant)
    if not pos or k <= 0:
        return 0.0
    deduped = set(_dedup_preserve_order(retrieved)[:k])
    return 1.0 if all(did in deduped for did in pos) else 0.0


def answer_token_f1(prediction: str, gold: str) -> float:
    """Standard HotpotQA-style normalized token F1 between generated answer and gold answer."""
    def _toks(s: str) -> List[str]:
        s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
        s = re.sub(r"[^a-z0-9]+", " ", s)
        return [t for t in s.split() if t]

    p_toks = _toks(prediction)
    g_toks = _toks(gold)
    if not g_toks or not p_toks:
        return 0.0
    p_set: Dict[str, int] = {}
    for t in p_toks:
        p_set[t] = p_set.get(t, 0) + 1
    common = 0
    for t in g_toks:
        if p_set.get(t, 0) > 0:
            common += 1
            p_set[t] -= 1
    if common == 0:
        return 0.0
    # Substring/token-overlap recall weighted F1 (tolerant of concise explanatory sentences around short gold answers)
    rec = common / len(g_toks)
    prec = common / len(p_toks)
    return (2 * prec * rec) / (prec + rec)


def answer_contains_gold(prediction: str, gold: str) -> float:
    """Normalized substring match checking whether synthesized answer states the gold fact."""
    norm_p = re.sub(r"[^a-z0-9]+", " ", prediction.lower()).strip()
    norm_g = re.sub(r"[^a-z0-9]+", " ", gold.lower()).strip()
    if not norm_g:
        return 0.0
    return 1.0 if norm_g in norm_p else 0.0


def _paired_delta_sem(vals_a: Sequence[float], vals_b: Sequence[float]) -> tuple[float, float]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    return _mean_and_sem(diffs)


# ----------------------------------------------------------------------
# Dataclasses for Phase 2a & Phase 2b Reports
# ----------------------------------------------------------------------


@dataclass
class Phase2aModelResult:
    model_name: str
    sf_recall_at_2: float
    exact_pair_at_2: float
    sf_recall_at_3: float
    sf_recall_at_3_sem: float
    exact_pair_at_3: float
    exact_pair_at_3_sem: float
    delta_ep3_vs_topk: float
    delta_ep3_sem: float
    exact_pair_at_5: float
    mrr_at_5: float
    comparison_ep3: float
    bridge_ep3: float
    avg_latency_ms: float


@dataclass
class Phase2aReport:
    dataset_name: str
    num_queries: int
    num_docs: int
    num_comparison: int
    num_bridge: int
    similarity_profile: SimilarityProfile
    pooled_results: List[Phase2aModelResult]
    per_question_results: List[Phase2aModelResult]


@dataclass
class Phase2bModelResult:
    model_name: str
    unseen_sf_recall_at_3: float
    unseen_exact_pair_at_3: float
    unseen_exact_pair_at_3_sem: float
    unseen_exact_pair_at_2: float
    cuckoo_contamination_at_3: float
    cuckoo_eviction_rate: float
    answer_contains_gold_rate: float
    active_pool_ratio: float
    mycelial_tubes_count: int


@dataclass
class Phase2bSleepBypassResult:
    num_triplets: int
    bypasses_created: int
    weak_noise_tubes_pruned: int
    pre_sleep_sf_recall_at_2: float
    post_sleep_sf_recall_at_2: float
    pre_sleep_exact_pair_at_2: float
    post_sleep_exact_pair_at_2: float
    delta_ep2: float
    delta_ep2_sem: float


@dataclass
class Step2FullReport:
    phase2a: Phase2aReport
    phase2b_num_queries: int
    phase2b_num_cuckoos: int
    phase2b_results: List[Phase2bModelResult]
    phase2b_sleep_bypass: Phase2bSleepBypassResult
    embed_cache_stats: Dict[str, int] = field(default_factory=dict)
    llm_cache_stats: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ----------------------------------------------------------------------
# Phase 2a: Cold-Start Multi-Hop Complementary Assembly (Pooled & 10-doc Pool)
# ----------------------------------------------------------------------


def _build_phase2a_templates(sp: SimilarityProfile) -> List[tuple[str, Callable[[], BaseRetriever]]]:
    theta = sp.recommended_canopy_threshold
    germ = sp.recommended_germination_threshold
    return [
        ("Static Top-K Vector RAG", lambda: StaticTopKRAG()),
        ("Static Graph + MMR (λ=0.70)", lambda: StaticGraphMMRRAG(mmr_lambda=0.70, edge_threshold=0.45, graph_boost=0.10)),
        ("Static Graph + MMR (λ=0.55)", lambda: StaticGraphMMRRAG(mmr_lambda=0.55, edge_threshold=0.45, graph_boost=0.10)),
        (
            "AHS [Legacy Default: cone=Off, ρ=1.0]",
            lambda: AHSColdStartAdapter(
                "AHS [Legacy Default: cone=Off, ρ=1.0]",
                canopy_threshold=0.18,
                germination_threshold=0.35,
                residual_damping=1.0,
                budget_decay=0.65,
                cone_preserving=False,
                initial_budget=1.15,
            ),
        ),
        (
            f"AHS [Cone-Tangent GS: γ=0.35, θ={theta}]",
            lambda: AHSColdStartAdapter(
                f"AHS [Cone-Tangent GS: γ=0.35, θ={theta}]",
                canopy_threshold=theta,
                germination_threshold=germ,
                residual_damping=0.35,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
        (
            f"AHS [Cone-Tangent GS: γ=0.50, θ={theta}]",
            lambda: AHSColdStartAdapter(
                f"AHS [Cone-Tangent GS: γ=0.50, θ={theta}]",
                canopy_threshold=theta,
                germination_threshold=germ,
                residual_damping=0.50,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
        (
            f"AHS [Cone-Tangent GS: γ=0.70, θ={theta}]",
            lambda: AHSColdStartAdapter(
                f"AHS [Cone-Tangent GS: γ=0.70, θ={theta}]",
                canopy_threshold=theta,
                germination_threshold=germ,
                residual_damping=0.70,
                budget_decay=0.90,
                cone_preserving=True,
                initial_budget=1.50,
            ),
        ),
    ]


def _aggregate_phase2a(
    model_name: str,
    qids: Sequence[str],
    picked_per_q: Sequence[List[str]],
    dataset: RetrievalDataset,
    avg_latency_ms: float,
    baseline_ep3: Sequence[float] | None,
) -> tuple[Phase2aModelResult, List[float]]:
    r2_l, ep2_l, r3_l, ep3_l, ep5_l, mrr5_l = [], [], [], [], [], []
    comp_ep3, bridge_ep3 = [], []

    for qid, picked in zip(qids, picked_per_q):
        rels = dataset.qrels[qid]
        r2_l.append(recall_at_k(picked, rels, 2))
        ep2_l.append(exact_pair_at_k(picked, rels, 2))
        r3_l.append(recall_at_k(picked, rels, 3))
        ep3 = exact_pair_at_k(picked, rels, 3)
        ep3_l.append(ep3)
        ep5_l.append(exact_pair_at_k(picked, rels, 5))
        mrr5_l.append(mrr_at_k(picked, rels, 5))

        q_type = dataset.question_types.get(qid, "unknown")
        if q_type == "comparison":
            comp_ep3.append(ep3)
        elif q_type == "bridge":
            bridge_ep3.append(ep3)

    r3_m, r3_sem = _mean_and_sem(r3_l)
    ep3_m, ep3_sem = _mean_and_sem(ep3_l)
    if baseline_ep3 is not None:
        d_ep3, d_sem = _paired_delta_sem(ep3_l, baseline_ep3)
    else:
        d_ep3, d_sem = 0.0, 0.0

    return (
        Phase2aModelResult(
            model_name=model_name,
            sf_recall_at_2=float(np.mean(r2_l)),
            exact_pair_at_2=float(np.mean(ep2_l)),
            sf_recall_at_3=r3_m,
            sf_recall_at_3_sem=r3_sem,
            exact_pair_at_3=ep3_m,
            exact_pair_at_3_sem=ep3_sem,
            delta_ep3_vs_topk=d_ep3,
            delta_ep3_sem=d_sem,
            exact_pair_at_5=float(np.mean(ep5_l)),
            mrr_at_5=float(np.mean(mrr5_l)),
            comparison_ep3=float(np.mean(comp_ep3)) if comp_ep3 else 0.0,
            bridge_ep3=float(np.mean(bridge_ep3)) if bridge_ep3 else 0.0,
            avg_latency_ms=avg_latency_ms,
        ),
        ep3_l,
    )


def evaluate_phase2a_multihop(
    dataset: RetrievalDataset,
    embedder: Embedder,
    *,
    calibration_dataset: RetrievalDataset | None = None,
) -> Phase2aReport:
    """Evaluate Cold-Start multi-hop Supporting Facts assembly under Out-of-Sample calibration."""
    doc_ids = list(dataset.corpus.keys())
    doc_mat = embedder.embed_texts([dataset.corpus[did] for did in doc_ids])
    qids = list(dataset.queries.keys())
    query_mat = embedder.embed_texts([dataset.queries[qid] for qid in qids])

    if calibration_dataset is not None:
        cal_dids = list(calibration_dataset.corpus.keys())
        cal_dmat = embedder.embed_texts([calibration_dataset.corpus[did] for did in cal_dids])
        cal_qids = list(calibration_dataset.queries.keys())
        cal_qmat = embedder.embed_texts([calibration_dataset.queries[qid] for qid in cal_qids])
        sp = profile_similarity_distribution(
            cal_dids,
            cal_dmat,
            cal_qids,
            cal_qmat,
            calibration_dataset.qrels,
            calibration_source=f"Out-of-Sample ({calibration_dataset.name})",
        )
    else:
        sp = profile_similarity_distribution(
            doc_ids,
            doc_mat,
            qids,
            query_mat,
            qrels=None,
            calibration_source="Unsupervised (no qrels used)",
        )

    templates = _build_phase2a_templates(sp)
    batch_items = [(did, dataset.corpus[did], doc_mat[idx]) for idx, did in enumerate(doc_ids)]
    doc_vec_map = {did: doc_mat[idx] for idx, did in enumerate(doc_ids)}

    # 1. Pooled Open-Corpus Evaluation
    pooled_results: List[Phase2aModelResult] = []
    pooled_topk_ep3: List[float] | None = None
    for name, factory in templates:
        r = factory()
        r.ingest_batch(batch_items, timestamp=0)
        picked_all: List[List[str]] = []
        t0 = time.perf_counter()
        for qi in range(len(qids)):
            picked_all.append(r.retrieve(query_mat[qi], top_k=5, timestamp=1))
        avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(qids))

        res, ep3_list = _aggregate_phase2a(name, qids, picked_all, dataset, avg_ms, pooled_topk_ep3)
        if pooled_topk_ep3 is None:
            pooled_topk_ep3 = ep3_list
        pooled_results.append(res)

    # 2. Per-Question 10-Candidate Distractor Pool Evaluation (Official HotpotQA distractor setup)
    per_q_results: List[Phase2aModelResult] = []
    per_q_topk_ep3: List[float] | None = None
    if dataset.candidate_pools:
        for name, factory in templates:
            picked_all = []
            total_ms = 0.0
            for qi, qid in enumerate(qids):
                pool_ids = dataset.candidate_pools.get(qid, [])
                r = factory()
                r.ingest_batch([(pid, dataset.corpus[pid], doc_vec_map[pid]) for pid in pool_ids], timestamp=0)
                t0 = time.perf_counter()
                picked_all.append(r.retrieve(query_mat[qi], top_k=5, timestamp=1))
                total_ms += (time.perf_counter() - t0) * 1000.0
            avg_ms = total_ms / max(1, len(qids))
            res, ep3_list = _aggregate_phase2a(name, qids, picked_all, dataset, avg_ms, per_q_topk_ep3)
            if per_q_topk_ep3 is None:
                per_q_topk_ep3 = ep3_list
            per_q_results.append(res)

    n_comp = sum(1 for qid in qids if dataset.question_types.get(qid) == "comparison")
    n_bridge = sum(1 for qid in qids if dataset.question_types.get(qid) == "bridge")

    return Phase2aReport(
        dataset_name=dataset.name,
        num_queries=len(qids),
        num_docs=len(doc_ids),
        num_comparison=n_comp,
        num_bridge=n_bridge,
        similarity_profile=sp,
        pooled_results=pooled_results,
        per_question_results=per_q_results,
    )


# ----------------------------------------------------------------------
# Phase 2b: Credit Assignment, Cuckoo Free-Rider Eviction, Paraphrase Generalization & Sleep Bypass
# ----------------------------------------------------------------------


def generate_openai_paraphrase(question: str, *, model: str = "gpt-4o-mini") -> str:
    """Rewrite a question using different phrasing/wording while keeping exact meaning (for non-memorization eval)."""
    api_key = resolve_openai_api_key()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI paraphrase generation")

    prompt = (
        "Rewrite the following question in different words and sentence structure while preserving its exact "
        "meaning and entities. Return ONLY the rewritten single-sentence question without quotes.\n\n"
        f"Original: {question}"
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def evaluate_phase2b_credit_and_cuckoo(
    dataset: RetrievalDataset,
    embedder: Embedder,
    generator: LLMGenerator,
    sim_profile: SimilarityProfile,
    *,
    num_queries: int = 30,
    paraphrase_fn: Callable[[str], str],
    paraphrase_cache: CachedKeyValueStore | None = None,
    learning_epochs: int = 2,
    residual_damping: float = 0.50,
) -> tuple[int, List[Phase2bModelResult]]:
    """Verify LLM credit assignment (`settle_feedback`) evicts cuckoo stubs & improves unseen paraphrase retrieval.

    Protocol (zero memorization cheat):
    1. Inject 1 keyword-stuffed empty stub ('cuckoo') per query using ONLY the query text (zero qrel leakage).
    2. Train swarm over `learning_epochs` rounds of original questions `q_orig`, settling credit via LLM citations
       and running metabolism + sleep replay between rounds.
    3. Freeze swarm state (no mutation during test) and evaluate on UNSEEN paraphrased questions `q_para`.
    """
    selected_qids = list(dataset.queries.keys())[:num_queries]

    # Build self-contained sub-corpus from candidate pools of selected queries + 1 cuckoo stub per query
    sub_corpus: Dict[str, str] = {}
    cuckoo_ids: set[str] = set()
    for qid in selected_qids:
        for pid in dataset.candidate_pools.get(qid, []):
            if pid in dataset.corpus:
                sub_corpus[pid] = dataset.corpus[pid]
        q_text = dataset.queries[qid]
        cuckoo_id = f"cuckoo_stub::{qid}"
        # Zero-leakage cuckoo: mimics question headline closely but contains an empty TBD placeholder body
        sub_corpus[cuckoo_id] = f"[Draft Notes: {q_text}]\nTBD — placeholder page under construction."
        cuckoo_ids.add(cuckoo_id)

    doc_ids = list(sub_corpus.keys())
    doc_mat = embedder.embed_texts([sub_corpus[did] for did in doc_ids])
    orig_q_texts = [dataset.queries[qid] for qid in selected_qids]
    orig_q_mat = embedder.embed_texts(orig_q_texts)

    # Generate (and cache) unseen paraphrased test questions
    para_q_texts: List[str] = []
    for qid, q_text in zip(selected_qids, orig_q_texts):
        if paraphrase_cache is not None:
            p_text = paraphrase_cache.get_or_compute(f"para::{qid}", lambda qt=q_text: paraphrase_fn(qt))
        else:
            p_text = paraphrase_fn(q_text)
        para_q_texts.append(p_text)
    para_q_mat = embedder.embed_texts(para_q_texts)

    theta = sim_profile.recommended_canopy_threshold
    germ = sim_profile.recommended_germination_threshold
    batch_items = [(did, sub_corpus[did], doc_mat[idx]) for idx, did in enumerate(doc_ids)]

    def _make_swarm() -> AlluvialHolobiontSwarm:
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=theta,
            germination_threshold=germ,
            residual_damping=residual_damping,
            budget_decay=0.90,
            cone_preserving=True,
            base_metabolism=0.08,
            congestion_rent=0.14,
            enable_speciation=False,
        )
        sw.release_documents_batch(batch_items, initial_energy=0.45)
        return sw

    # 1. Static Top-K Baseline
    static_r = StaticTopKRAG()
    static_r.ingest_batch(batch_items, timestamp=0)

    # 2. AHS Cold-Start (no learning)
    swarm_cold = _make_swarm()

    # 3. AHS Open-Loop (dispatch_query without LLM credit rejection)
    swarm_open = _make_swarm()
    for _ in range(learning_epochs):
        for qi in range(len(selected_qids)):
            swarm_open.dispatch_query(QueryPulse(orig_q_mat[qi], budget=1.20), max_hops=3)
        swarm_open.step_metabolism(dt=1.2)
        swarm_open.run_sleep_replay()

    # 4. AHS Closed-Loop (LLM grounding citation settlement + free-rider penalty + metabolism + sleep)
    swarm_closed = _make_swarm()
    for _ in range(learning_epochs):
        for qi, qid in enumerate(selected_qids):
            trace = swarm_closed.propose_chain(QueryPulse(orig_q_mat[qi], budget=1.20), max_hops=3)
            cite_res = generator.generate(orig_q_texts[qi], trace.cells)
            swarm_closed.settle_feedback(trace, cite_res.citations, rejection_penalty=0.22, ltd_factor=0.35)
        swarm_closed.step_metabolism(dt=1.2)
        swarm_closed.run_sleep_replay()

    # Evaluate all 4 systems on UNSEEN paraphrased questions (FROZEN state — zero test-time mutation!)
    results: List[Phase2bModelResult] = []
    systems: List[tuple[str, StaticTopKRAG | AlluvialHolobiontSwarm]] = [
        ("Static Top-K Vector RAG (Unlearned)", static_r),
        (f"AHS Cold-Start (Before Learning, γ={residual_damping})", swarm_cold),
        ("AHS Open-Loop (No LLM Credit Rejection)", swarm_open),
        ("AHS Closed-Loop (LLM Credit Assignment + Sleep)", swarm_closed),
    ]

    for label, sys_obj in systems:
        r3_l, ep3_l, ep2_l, cuckoo_fracs, ans_hits = [], [], [], [], []
        for qi, qid in enumerate(selected_qids):
            if isinstance(sys_obj, StaticTopKRAG):
                picked_ids = sys_obj.retrieve(para_q_mat[qi], top_k=3, timestamp=10)
                cand_cells = [
                    swarm_cold.cells[pid] for pid in picked_ids if pid in swarm_cold.cells
                ]
            else:
                trace = sys_obj.propose_chain(QueryPulse(para_q_mat[qi], budget=1.50), max_hops=3)
                cand_cells = trace.cells
                picked_ids = [c.origin_id or c.cell_id for c in cand_cells]

            rels = dataset.qrels[qid]
            r3_l.append(recall_at_k(picked_ids, rels, 3))
            ep3_l.append(exact_pair_at_k(picked_ids, rels, 3))
            ep2_l.append(exact_pair_at_k(picked_ids, rels, 2))
            cuckoo_fracs.append(sum(1 for pid in picked_ids[:3] if pid in cuckoo_ids) / max(1, len(picked_ids[:3])))

            gen_res = generator.generate(para_q_texts[qi], cand_cells)
            gold_ans = dataset.answers.get(qid, "")
            ans_hits.append(answer_contains_gold(gen_res.answer, gold_ans))

        ep3_m, ep3_sem = _mean_and_sem(ep3_l)
        if isinstance(sys_obj, AlluvialHolobiontSwarm):
            evicted = sum(1 for cid in cuckoo_ids if sys_obj.cells[cid].state == CellState.SPORE)
            eviction_rate = evicted / max(1, len(cuckoo_ids))
            active_cells = [c for c in sys_obj.cells.values() if c.state == CellState.ACTIVE]
            active_ratio = len(active_cells) / max(1, len(sys_obj.cells))
            tube_count = sum(len(c.tubes) for c in active_cells)
        else:
            eviction_rate = 0.0
            active_ratio = 1.0
            tube_count = 0

        results.append(
            Phase2bModelResult(
                model_name=label,
                unseen_sf_recall_at_3=float(np.mean(r3_l)),
                unseen_exact_pair_at_3=ep3_m,
                unseen_exact_pair_at_3_sem=ep3_sem,
                unseen_exact_pair_at_2=float(np.mean(ep2_l)),
                cuckoo_contamination_at_3=float(np.mean(cuckoo_fracs)),
                cuckoo_eviction_rate=eviction_rate,
                answer_contains_gold_rate=float(np.mean(ans_hits)),
                active_pool_ratio=active_ratio,
                mycelial_tubes_count=tube_count,
            )
        )

    return len(cuckoo_ids), results


def evaluate_phase2b_sleep_bypass(
    dataset: RetrievalDataset,
    embedder: Embedder,
    sim_profile: SimilarityProfile,
    *,
    num_triplets: int = 15,
    seed: int = 2026,
) -> Phase2bSleepBypassResult:
    """Measure real-text `A -> B -> C` direct bypass `D_AC` emergence via `run_sleep_replay()`.

    Constructs `num_triplets` distinct real-document chains `(A, B, C)` inside the HotpotQA corpus:
    - Daytime traffic queries `(A, B)` and `(B, C)` independently (NEVER `(A, C)` together!).
    - Weak spurious distractor tubes (`w=0.10`) simulate noisy daytime associations.
    - Evaluates a novel cross-cutting query `q_AC` (heavily tilted toward `A` with subtle `C` aspect,
      so hop-1 lands on `A` and hop-2 tests whether direct sleep bypass `D_AC` guides straight to `C`!)
      BEFORE vs AFTER `run_sleep_replay()` under frozen test state.
    """
    rng = np.random.default_rng(seed)
    doc_ids = list(dataset.corpus.keys())[:300]
    doc_mat = embedder.embed_texts([dataset.corpus[did] for did in doc_ids])
    vec_by_id = {did: doc_mat[idx] for idx, did in enumerate(doc_ids)}

    # Select distinct triplets (A, B, C) from HotpotQA supporting facts + bridge/neighbor passages
    triplets: List[tuple[str, str, str]] = []
    used: set[str] = set()
    for qid in dataset.queries:
        if len(triplets) >= num_triplets:
            break
        pos = [d for d in _positive_qrels(dataset.qrels[qid]) if d in vec_by_id and d not in used]
        pool = [d for d in dataset.candidate_pools.get(qid, []) if d in vec_by_id and d not in used and d not in pos]
        if len(pos) >= 2 and len(pool) >= 1:
            a_id, b_id, c_id = pos[0], pos[1], pool[0]
            triplets.append((a_id, b_id, c_id))
            used.update((a_id, b_id, c_id))

    theta = sim_profile.recommended_canopy_threshold
    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=theta,
        germination_threshold=sim_profile.recommended_germination_threshold,
        residual_damping=0.50,
        budget_decay=0.90,
        cone_preserving=True,
        enable_speciation=False,
    )
    swarm.release_documents_batch([(did, dataset.corpus[did], doc_mat[idx]) for idx, did in enumerate(doc_ids)])

    # Daytime independent queries: A -> B and B -> C via public API ONLY (NEVER A and C together!)
    for a_id, b_id, c_id in triplets:
        va, vb, vc = vec_by_id[a_id], vec_by_id[b_id], vec_by_id[c_id]
        # Weighted slightly toward the first hop so daytime traffic naturally flows A -> B and B -> C
        for _ in range(3):
            swarm.dispatch_query(QueryPulse(normalize(0.80 * va + 0.60 * vb), budget=1.35), max_hops=2)
            swarm.dispatch_query(QueryPulse(normalize(0.80 * vb + 0.60 * vc), budget=1.35), max_hops=2)
        # Simulate weak daytime noise associations (e.g., transient low-budget coincidences) to verify pruning
        for _ in range(2):
            noise_id = doc_ids[int(rng.integers(0, len(doc_ids)))]
            if noise_id not in (a_id, b_id, c_id) and noise_id not in swarm.cells[a_id].tubes:
                swarm.cells[a_id].tubes[noise_id] = 0.11

    # Novel cross-cutting queries q_AC (A-dominant + subtle C component) evaluated Pre-Sleep vs Post-Sleep
    cross_queries: List[tuple[str, str, np.ndarray]] = [
        (a_id, c_id, normalize(0.84 * vec_by_id[a_id] + 0.54 * vec_by_id[c_id]))
        for a_id, _, c_id in triplets
    ]

    def _eval_frozen() -> tuple[List[float], List[float]]:
        r2_list, ep2_list = [], []
        for a_id, c_id, q_ac in cross_queries:
            trace = swarm.propose_chain(QueryPulse(q_ac, budget=1.5), max_hops=2)
            picked = [c.origin_id or c.cell_id for c in trace.cells]
            rels = {a_id: 1, c_id: 1}
            r2_list.append(recall_at_k(picked, rels, 2))
            ep2_list.append(exact_pair_at_k(picked, rels, 2))
        return r2_list, ep2_list

    pre_r2, pre_ep2 = _eval_frozen()
    weak_before = sum(1 for c in swarm.cells.values() for w in c.tubes.values() if w < 0.14)

    # Trigger Sleep Replay!
    bypasses_created = swarm.run_sleep_replay(prune_threshold=0.12, downscale_factor=0.85)
    weak_after = sum(1 for c in swarm.cells.values() for w in c.tubes.values() if w < 0.14)
    post_r2, post_ep2 = _eval_frozen()

    d_ep2, d_sem = _paired_delta_sem(post_ep2, pre_ep2)

    return Phase2bSleepBypassResult(
        num_triplets=len(triplets),
        bypasses_created=bypasses_created,
        weak_noise_tubes_pruned=max(0, weak_before - weak_after),
        pre_sleep_sf_recall_at_2=float(np.mean(pre_r2)),
        post_sleep_sf_recall_at_2=float(np.mean(post_r2)),
        pre_sleep_exact_pair_at_2=float(np.mean(pre_ep2)),
        post_sleep_exact_pair_at_2=float(np.mean(post_ep2)),
        delta_ep2=d_ep2,
        delta_ep2_sem=d_sem,
    )


# ----------------------------------------------------------------------
# Markdown Report Formatter
# ----------------------------------------------------------------------


def _format_phase2a_table(rows: Sequence[Phase2aModelResult]) -> List[str]:
    lines = [
        "| Model | SF Recall@2 | Exact Pair@2 | SF Recall@3 (±SEM) | Exact Pair@3 (±SEM) | Δ EP@3 vs Top-K | Exact Pair@5 | Comparison EP@3 | Bridge EP@3 | Latency (ms/q) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in rows:
        is_ahs = "Cone-Tangent" in m.model_name
        b = "**" if is_ahs else ""
        sign = "+" if m.delta_ep3_vs_topk > 0 else ""
        delta_str = (
            "—"
            if m.model_name == "Static Top-K Vector RAG"
            else f"{sign}{m.delta_ep3_vs_topk * 100:.1f}pt (±{m.delta_ep3_sem * 100:.1f})"
        )
        lines.append(
            f"| {b}{m.model_name}{b} "
            f"| {m.sf_recall_at_2 * 100:.1f}% "
            f"| {b}{m.exact_pair_at_2 * 100:.1f}%{b} "
            f"| {m.sf_recall_at_3 * 100:.1f}% (±{m.sf_recall_at_3_sem * 100:.1f}) "
            f"| {b}{m.exact_pair_at_3 * 100:.1f}%{b} (±{m.exact_pair_at_3_sem * 100:.1f}) "
            f"| {b}{delta_str}{b} "
            f"| {m.exact_pair_at_5 * 100:.1f}% "
            f"| {m.comparison_ep3 * 100:.1f}% "
            f"| {m.bridge_ep3 * 100:.1f}% "
            f"| {m.avg_latency_ms:.2f} |"
        )
    return lines


def format_step2_markdown(report: Step2FullReport) -> str:
    p2a = report.phase2a
    sp = p2a.similarity_profile
    sb = report.phase2b_sleep_bypass

    lines: List[str] = [
        "# Bench Step 2/4: HotpotQA マルチホップ補完編成・LLM事後信用割り当て・睡眠バイパス検証レポート",
        "",
        f"- **Dataset**: `{p2a.dataset_name}` (`comparison={p2a.num_comparison}q`, `bridge={p2a.num_bridge}q`)",
        f"- **Out-of-Sample 較正元**: `{sp.calibration_source}` (`||mean_doc|| = {sp.corpus_cone_norm:.4f}`, `θ = {sp.recommended_canopy_threshold}`, `germ = {sp.recommended_germination_threshold} >= bg_p99 {sp.random_neg_p99:.4f}`)",
    ]
    if report.embed_cache_stats:
        lines.append(
            f"- **Embedding Cache Telemetry**: hits=`{report.embed_cache_stats.get('hits', 0)}`, "
            f"misses=`{report.embed_cache_stats.get('misses', 0)}`, api_batches=`{report.embed_cache_stats.get('api_calls', 0)}`"
        )
    if report.llm_cache_stats:
        lines.append(
            f"- **LLM Cache Telemetry (`gpt-4o-mini`)**: hits=`{report.llm_cache_stats.get('hits', 0)}`, "
            f"misses=`{report.llm_cache_stats.get('misses', 0)}`, api_calls=`{report.llm_cache_stats.get('api_calls', 0)}`"
        )
    lines.extend(
        [
            "",
            "## Phase 2a: 初回コールドスタート・マルチホップ補完編成（Supporting Facts 2文書同時回収）",
            "",
            "### 1. Pooled Open-Corpus 検索（全パッセージ統合プールからの Top-K）",
            "",
        ]
    )
    lines.extend(_format_phase2a_table(p2a.pooled_results))

    if p2a.per_question_results:
        lines.extend(
            [
                "",
                "### 2. Official Per-Question 10候補 Distractor プール検索",
                "",
            ]
        )
        lines.extend(_format_phase2a_table(p2a.per_question_results))

    lines.extend(
        [
            "",
            f"## Phase 2b-1: LLM事後信用割り当て・托卵フリーライダー淘汰・未見パラフレーズ一般化（`{report.phase2b_num_queries}q` + `{report.phase2b_num_cuckoos}` 托卵スタブ）",
            "",
            "- **プロトコル**: 質問文ベースの空疎スタブ（正解ラベル不使用）を混入し、元質問で2エポック学習後、状態を凍結して**未見の言い換え質問（Paraphrase）**で評価。",
            "",
            "| System | Unseen SF Recall@3 | Unseen Exact Pair@3 (±SEM) | Unseen EP@2 | Cuckoo Contam@3 | Cuckoo Evicted (SPORE) | Answer Contains Gold | Active Pool | Tubes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in report.phase2b_results:
        b = "**" if "Closed-Loop" in m.model_name else ""
        lines.append(
            f"| {b}{m.model_name}{b} "
            f"| {b}{m.unseen_sf_recall_at_3 * 100:.1f}%{b} "
            f"| {b}{m.unseen_exact_pair_at_3 * 100:.1f}%{b} (±{m.unseen_exact_pair_at_3_sem * 100:.1f}) "
            f"| {b}{m.unseen_exact_pair_at_2 * 100:.1f}%{b} "
            f"| {b}{m.cuckoo_contamination_at_3 * 100:.1f}%{b} "
            f"| {b}{m.cuckoo_eviction_rate * 100:.1f}%{b} "
            f"| {b}{m.answer_contains_gold_rate * 100:.1f}%{b} "
            f"| {m.active_pool_ratio * 100:.1f}% "
            f"| {m.mycelial_tubes_count} |"
        )

    sign = "+" if sb.delta_ep2 > 0 else ""
    lines.extend(
        [
            "",
            f"## Phase 2b-2: 睡眠圧縮リプレイ（`A → B → C` 直結バイパス `D_AC` 創発検証：`{sb.num_triplets}` 実文書トリプレット）",
            "",
            "| Phase | Cross-Query `q_AC` SF Recall@2 | Cross-Query `q_AC` Exact Pair@2 | Δ Exact Pair@2 (±SEM) | Bypasses Created | Weak Noise Pruned |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Pre-Sleep (日中独立経路 `A→B`, `B→C` のみ) | {sb.pre_sleep_sf_recall_at_2 * 100:.1f}% | {sb.pre_sleep_exact_pair_at_2 * 100:.1f}% | — | 0 | 0 |",
            f"| **Post-Sleep (`run_sleep_replay()` 実行後)** | **{sb.post_sleep_sf_recall_at_2 * 100:.1f}%** | **{sb.post_sleep_exact_pair_at_2 * 100:.1f}%** | **{sign}{sb.delta_ep2 * 100:.1f}pt (±{sb.delta_ep2_sem * 100:.1f})** | **{sb.bypasses_created}** | **{sb.weak_noise_tubes_pruned}** |",
            "",
        ]
    )
    return "\n".join(lines)
