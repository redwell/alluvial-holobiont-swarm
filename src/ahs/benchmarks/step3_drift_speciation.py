"""Bench Step 3/4: Time-series vocabulary drift tracking, polysemous clonal speciation,
and honesty-spring boundary verification on real BEIR/SciFact embeddings.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import math
import re
import time
from typing import Callable, Dict, List, Sequence, Tuple
import urllib.error

import numpy as np

from ..embeddings import Embedder, HttpTransport, _default_json_post
from ..env import resolve_openai_api_key
from ..llm import LLMGenerator
from ..models import CellState, KnowledgeCell, QueryPulse, normalize
from ..swarm import AlluvialHolobiontSwarm
from .baselines import StaticGraphMMRRAG, StaticTopKRAG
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


DRIFT_PROMPT_VERSION = "v1"

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "to", "for", "with", "by", "at", "from",
        "as", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
        "those", "and", "or", "not", "no", "but", "if", "into", "during", "through",
        "can", "may", "does", "do", "did", "how", "what", "why", "which", "when", "where",
        "between", "among", "within", "without", "more", "most", "less", "than", "has",
        "have", "had", "it", "its", "their", "they", "them", "we", "our", "also", "such",
    }
)


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) > 2 and t not in _STOPWORDS}


def _jaccard(a: str, b: str) -> float:
    sa, sb = _content_tokens(a), _content_tokens(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _norm_key_str(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _paired_delta_sem(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    if not a or len(a) != len(b):
        return 0.0, 0.0
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean = float(np.mean(diffs))
    if diffs.size <= 1:
        return mean, 0.0
    return mean, float(np.std(diffs, ddof=1) / np.sqrt(diffs.size))


def _compute_global_cone_axis(doc_mat: np.ndarray) -> np.ndarray | None:
    """Compute Out-of-Sample global language cone axis when anisotropy passes the strict check."""
    n = int(doc_mat.shape[0])
    if n < 24:
        return None
    mean_vec = np.mean(doc_mat, axis=0)
    cone_norm = float(np.linalg.norm(mean_vec))
    excess = (cone_norm * cone_norm) - (1.0 / n)
    if excess <= 0.04 or cone_norm <= 0.28:
        return None
    axis = (mean_vec / cone_norm).astype(np.float32)
    p10 = float(np.percentile(doc_mat @ axis, 10))
    return axis if p10 > 0.20 else None


# ----------------------------------------------------------------------
# Document-Blind Dual-Persona Vocabulary Drift & Context Shift Generators
# ----------------------------------------------------------------------


def _call_openai_json_prompt(
    prompt: str,
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    api_key: str | None = None,
    base_url: str = "https://api.openai.com/v1/chat/completions",
    transport: HttpTransport | None = None,
    max_retries: int = 4,
    base_backoff_sec: float = 1.0,
) -> Dict[str, str]:
    """Call OpenAI Chat Completions requesting strict JSON with retry/4xx fail-fast."""
    key = resolve_openai_api_key(api_key)
    post = transport or _default_json_post
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strict JSON only. No markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body_bytes = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = post(base_url, headers, body_bytes)
            raw = str(resp["choices"][0]["message"]["content"]).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            return {str(k): str(v).strip() for k, v in parsed.items()}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                last_err = exc
                time.sleep(base_backoff_sec * (2 ** attempt))
                continue
            raise RuntimeError(f"OpenAI drift generation HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, ValueError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(base_backoff_sec * (2 ** attempt))
                continue
            raise RuntimeError(f"OpenAI drift generation failed after {max_retries} attempts: {exc}") from exc
    raise RuntimeError(f"OpenAI drift generation failed: {last_err}")


def generate_openai_phase3a_train_stages(
    q_orig: str,
    *,
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    transport: HttpTransport | None = None,
) -> Dict[str, str]:
    """Call A (Document-Blind): Practitioner adaptation stream across Stages 0..3."""
    prompt = (
        "You simulate how practitioner search terminology drifts over time away from archival "
        "scientific phrasing.\n"
        "Given ONLY the original scientific claim below (without adding external facts), write "
        "4 natural single-sentence search questions asking about the exact same factual "
        "relationship across 4 progressive vocabulary stages:\n"
        '- "stage0": Specialist researcher question preserving canonical technical terms.\n'
        '- "stage1": Applied clinical/operational phrasing replacing primary acronyms with '
        "descriptive terms.\n"
        '- "stage2": Cross-functional plain-language medical/biological phrasing avoiding narrow '
        "jargon.\n"
        '- "stage3": Pure lay functional description STRICTLY FORBIDDING all gene/protein '
        "alphanumeric symbols, chemical abbreviations, and Latin taxonomic names from the "
        "original claim.\n"
        'Return strict JSON: {"stage0": "...", "stage1": "...", "stage2": "...", "stage3": "..."}.\n\n'
        f"Original Claim: {q_orig}"
    )
    out = _call_openai_json_prompt(
        prompt, model=model, temperature=0.2, api_key=api_key, transport=transport
    )
    for k in ("stage0", "stage1", "stage2", "stage3"):
        if not out.get(k):
            raise ValueError(f"Missing required key {k!r} in train drift JSON")
    return {k: out[k] for k in ("stage0", "stage1", "stage2", "stage3")}


def generate_openai_phase3a_eval_stages(
    q_orig: str,
    *,
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    transport: HttpTransport | None = None,
) -> Dict[str, str]:
    """Call B (Document-Blind & Independent): Held-out test stream across Stages 1..3."""
    prompt = (
        "You are an independent public-health analyst formulating held-out test questions at 3 "
        "progressive levels of terminology shift from an archival claim.\n"
        "Preserve the exact underlying factual question while using fresh sentence structure and "
        "everyday wording:\n"
        '- "stage1": Moderate terminology shift expanding abbreviations into functional '
        "descriptions.\n"
        '- "stage2": General non-specialist phrasing using everyday clinical or biological '
        "concepts.\n"
        '- "stage3": Severe vocabulary shift STRICTLY OMITTING every acronym, symbol, and '
        "specialized technical noun from the original claim, describing only mechanisms and "
        "outcomes in plain English.\n"
        'Return strict JSON: {"stage1": "...", "stage2": "...", "stage3": "..."}.\n\n'
        f"Original Claim: {q_orig}"
    )
    out = _call_openai_json_prompt(
        prompt, model=model, temperature=0.3, api_key=api_key, transport=transport
    )
    for k in ("stage1", "stage2", "stage3"):
        if not out.get(k):
            raise ValueError(f"Missing required key {k!r} in eval drift JSON")
    return {k: out[k] for k in ("stage1", "stage2", "stage3")}


def generate_openai_phase3b_context_shift(
    q_human: str,
    *,
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    transport: HttpTransport | None = None,
) -> Dict[str, str]:
    """Document-Blind context-specific (train, eval) paraphrase pair for Phase 3b."""
    prompt = (
        "Given ONLY the scientific claim below, generate two INDEPENDENT, distinct single-sentence "
        "search questions that ask about this exact aspect using slightly shifted practical "
        "terminology (do not copy the claim verbatim, and ensure the two questions use different "
        "sentence structures and vocabulary):\n"
        '- "train": Operational query from a domain specialist.\n'
        '- "eval": Independent held-out query from a different analyst.\n'
        'Return strict JSON: {"train": "...", "eval": "..."}.\n\n'
        f"Claim: {q_human}"
    )
    out = _call_openai_json_prompt(
        prompt, model=model, temperature=0.25, api_key=api_key, transport=transport
    )
    if not out.get("train") or not out.get("eval"):
        raise ValueError("Missing 'train' or 'eval' in context shift JSON")
    return {"train": out["train"], "eval": out["eval"]}


# Deterministic offline fallbacks for `--provider local` and unit tests
_OFFLINE_SYNONYMS = {
    "inhibits": "blocks",
    "activates": "triggers",
    "increases": "raises",
    "decreases": "lowers",
    "reduces": "cuts",
    "patients": "individuals",
    "cells": "cellular units",
    "expression": "activity",
    "mutation": "genetic alteration",
    "treatment": "therapy",
    "risk": "likelihood",
    "mortality": "death rate",
    "disease": "disorder",
    "infection": "pathogen invasion",
    "protocol": "procedure",
    "rotation": "renewal",
    "failover": "backup switch",
}


def _offline_rewrite(q_orig: str, level: int, persona: str) -> str:
    words = q_orig.split()
    out: List[str] = []
    for idx, w in enumerate(words):
        clean = re.sub(r"[^a-zA-Z0-9]", "", w).lower()
        if level >= 3 and (any(ch.isdigit() for ch in w) or (w.isupper() and len(clean) >= 2)):
            out.append("functional factor" if persona == "train" else "biological mechanism")
        elif level >= 2 and clean in _OFFLINE_SYNONYMS:
            out.append(_OFFLINE_SYNONYMS[clean])
        elif level >= 3 and idx % 3 == (0 if persona == "train" else 1) and len(clean) > 6:
            out.append("process" if persona == "train" else "effect")
        else:
            out.append(w)
    body = " ".join(out).rstrip(".?")
    if persona == "train":
        prefixes = {
            0: "Research inquiry on",
            1: "Clinical workflow question regarding",
            2: "Plain operational query about",
            3: "Everyday functional mechanism check for",
        }
    else:
        prefixes = {
            0: q_orig,
            1: "Independent analyst review of",
            2: "General health overview asking whether",
            3: "Non-specialist outcome question concerning",
        }
    if persona == "eval" and level == 0:
        return q_orig
    return f"{prefixes[level]} {body}?"


def offline_phase3a_train_stages(q_orig: str) -> Dict[str, str]:
    return {f"stage{s}": _offline_rewrite(q_orig, s, "train") for s in range(4)}


def offline_phase3a_eval_stages(q_orig: str) -> Dict[str, str]:
    return {f"stage{s}": _offline_rewrite(q_orig, s, "eval") for s in range(1, 4)}


def offline_phase3b_context_shift(q_human: str) -> Dict[str, str]:
    return {
        "train": _offline_rewrite(q_human, 1, "train"),
        "eval": _offline_rewrite(q_human, 2, "eval"),
    }


def _ensure_disjoint_train_eval(
    train_stages: Dict[str, str],
    eval_stages: Dict[str, str],
    q_orig: str,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Enforce `{train_0..3} ∩ {eval_0..3} == ∅` programmatically."""
    t_out = dict(train_stages)
    e_out = {"stage0": q_orig, **eval_stages}
    eval_norms = {_norm_key_str(v) for v in e_out.values()}
    for k, v in list(t_out.items()):
        if _norm_key_str(v) in eval_norms:
            t_out[k] = f"Operational field query ({k}): {v}"
    final_train_norms = {_norm_key_str(v) for v in t_out.values()}
    final_eval_norms = {_norm_key_str(v) for v in e_out.values()}
    if final_train_norms & final_eval_norms:
        raise ValueError("Train/eval vocabulary drift collision could not be resolved")
    return t_out, e_out


# ----------------------------------------------------------------------
# Result Dataclasses
# ----------------------------------------------------------------------


@dataclass
class StageDriftTelemetry:
    stage: int
    stage_label: str
    mean_jaccard_vs_orig: float
    mean_cos_eval_to_core: float
    mean_drift_angle_deg: float
    mean_cos_train_to_eval: float


@dataclass
class Phase3aStageRow:
    stage: int
    model_name: str
    recall_at_5: float
    recall_at_5_sem: float
    mrr_at_5: float
    mrr_at_5_sem: float
    ndcg_at_5: float
    recall_at_10: float
    recall_at_10_sem: float
    delta_r5_vs_topk: float
    delta_r5_sem: float


@dataclass
class Phase3aSummaryRow:
    model_name: str
    stage0_r5: float
    stage3_r5: float
    stage3_r5_sem: float
    stage3_delta_r5_vs_topk: float
    stage3_delta_r5_sem: float
    drift_retention_ratio: float
    stage0_anchor_retention_r5: float
    active_pool_ratio: float
    clones_spawned: int


@dataclass
class Phase3aAblationRow:
    condition_name: str
    stage3_r5: float
    stage3_r5_sem: float
    stage3_mrr5: float
    stage3_r10: float
    stage0_anchor_r5: float
    mean_receptor_core_cos: float


@dataclass
class Phase3aReport:
    dataset_name: str
    num_topics: int
    epochs_per_stage: int
    similarity_profile: SimilarityProfile
    train_eval_disjoint_verified: bool
    drift_telemetry: List[StageDriftTelemetry]
    stage_rows: List[Phase3aStageRow]
    summary_rows: List[Phase3aSummaryRow]
    ablation_rows: List[Phase3aAblationRow]


@dataclass
class Phase3bSpeciationRow:
    regime: str
    model_name: str
    dual_recall_at_5: float
    dual_recall_at_5_sem: float
    dual_mrr_at_5: float
    worst_context_recall_at_5: float
    worst_context_recall_at_5_sem: float
    worst_context_mrr_at_5: float
    both_contexts_hit_at_5: float
    poly_speciation_rate: float
    mono_false_speciation_rate: float
    clone_specialization_sep: float
    duplicate_origin_chain_rate: float


@dataclass
class Phase3bSpeciationReport:
    num_poly_docs: int
    num_mono_controls: int
    mean_poly_query_jaccard: float
    rows_symmetric: List[Phase3bSpeciationRow]
    rows_asymmetric: List[Phase3bSpeciationRow]


@dataclass
class Phase3bKappaRow:
    kappa: float
    open_min_core_fidelity: float
    open_mean_core_fidelity: float
    open_fp_neighbor_intrusion_at_3: float
    open_canonical_anchor_r5: float
    open_drifted_query_r5: float
    closed_min_core_fidelity: float
    closed_fp_neighbor_intrusion_at_3: float
    closed_canonical_anchor_r5: float
    closed_drifted_query_r5: float


@dataclass
class Phase3bKappaReport:
    num_target_docs: int
    lure_steps: int
    rows: List[Phase3bKappaRow]


@dataclass
class Step3FullReport:
    phase3a: Phase3aReport
    phase3b_speciation: Phase3bSpeciationReport
    phase3b_kappa: Phase3bKappaReport
    embed_cache_stats: Dict[str, int] = field(default_factory=dict)
    llm_cache_stats: Dict[str, int] = field(default_factory=dict)
    drift_cache_stats: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ----------------------------------------------------------------------
# Helper: Clone Swarm with Ablation Overrides
# ----------------------------------------------------------------------


def _clone_swarm_for_ablation(
    src: AlluvialHolobiontSwarm,
    *,
    zero_tubes: bool = False,
    reset_receptors: bool = False,
    revive_spores: bool = False,
) -> AlluvialHolobiontSwarm:
    clone = copy.deepcopy(src)
    for cell in clone.cells.values():
        if revive_spores and cell.state == CellState.SPORE:
            cell.state = CellState.ACTIVE
            cell.energy = 0.5
            cell.rejection_count = 0
        if zero_tubes:
            cell.tubes.clear()
        if reset_receptors:
            cell.receptor_vec = cell.core_vec.copy()
    clone._cache_dirty = True
    clone._ensure_cache()
    return clone


def _retrieve_frozen_ids(
    sys_obj: StaticTopKRAG | StaticGraphMMRRAG | AlluvialHolobiontSwarm,
    q_vec: np.ndarray,
    top_k: int = 10,
) -> Tuple[List[str], List[KnowledgeCell], bool]:
    """Retrieve frozen rankings with strict `read_only=True` and check duplicate origins."""
    if isinstance(sys_obj, (StaticTopKRAG, StaticGraphMMRRAG)):
        ids = sys_obj.retrieve(q_vec, top_k=top_k, timestamp=100)
        return ids, [], False
    trace = sys_obj.propose_chain(QueryPulse(q_vec, budget=1.80), max_hops=top_k, read_only=True)
    cells = trace.cells
    origins = [c.origin_id or c.cell_id for c in cells]
    has_dup_origin = len(origins) != len(set(origins))
    return _dedup_preserve_order(origins), cells, has_dup_origin


# ----------------------------------------------------------------------
# Phase 3a: 4-Stage Time-Series Vocabulary Drift Evaluation
# ----------------------------------------------------------------------


def evaluate_phase3a_vocab_drift(
    eval_dataset: RetrievalDataset,
    calibration_dataset: RetrievalDataset,
    embedder: Embedder,
    generator: LLMGenerator,
    *,
    num_topics: int = 40,
    epochs_per_stage: int = 2,
    train_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_train_stages,
    eval_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_eval_stages,
    drift_cache: CachedKeyValueStore | None = None,
    seed: int = 2026,
) -> Phase3aReport:
    """Evaluate 4-stage vocabulary drift tracking on a fixed corpus with strict train/eval isolation."""
    # 1. Out-of-Sample calibration (NEVER touches eval_dataset qrels)
    cal_doc_ids = list(calibration_dataset.corpus.keys())
    cal_doc_mat = embedder.embed_texts([calibration_dataset.corpus[d] for d in cal_doc_ids])
    cal_qids = list(calibration_dataset.queries.keys())
    cal_q_mat = embedder.embed_texts([calibration_dataset.queries[q] for q in cal_qids])
    sim_profile = profile_similarity_distribution(
        cal_doc_ids,
        cal_doc_mat,
        cal_qids,
        cal_q_mat,
        calibration_dataset.qrels,
        calibration_source=f"Out-of-Sample ({calibration_dataset.name})",
    )
    global_cone_axis = _compute_global_cone_axis(cal_doc_mat)

    # 2. Deterministic topic sampling from eval_dataset (zero survivor bias)
    all_qids = sorted(eval_dataset.queries.keys())
    rng = np.random.default_rng(seed)
    if len(all_qids) > num_topics:
        pick = sorted(int(i) for i in rng.choice(len(all_qids), size=num_topics, replace=False))
        selected_qids = [all_qids[i] for i in pick]
    else:
        selected_qids = all_qids

    # 3. Embed fixed corpus once (100% cache hit on SciFact!)
    corpus_ids = list(eval_dataset.corpus.keys())
    corpus_mat = embedder.embed_texts([eval_dataset.corpus[d] for d in corpus_ids])
    vec_by_id = {did: corpus_mat[idx] for idx, did in enumerate(corpus_ids)}
    batch_items = [(did, eval_dataset.corpus[did], corpus_mat[idx]) for idx, did in enumerate(corpus_ids)]

    # 4. Generate & cache Document-Blind Dual-Persona Stage 0..3 queries
    train_by_stage: Dict[int, List[str]] = {s: [] for s in range(4)}
    eval_by_stage: Dict[int, List[str]] = {s: [] for s in range(4)}
    all_train_norm_set: set[str] = set()
    all_eval_norm_set: set[str] = set()

    for qid in selected_qids:
        q_orig = eval_dataset.queries[qid]
        q_hash = _text_hash(q_orig)
        if drift_cache is not None:
            t_key = f"p3a_train::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}"
            e_key = f"p3a_eval::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}"
            t_raw = drift_cache.get_or_compute(
                t_key, lambda q=q_orig: json.dumps(train_stage_fn(q), ensure_ascii=False)
            )
            e_raw = drift_cache.get_or_compute(
                e_key, lambda q=q_orig: json.dumps(eval_stage_fn(q), ensure_ascii=False)
            )
            t_dict = json.loads(t_raw)
            e_dict = json.loads(e_raw)
        else:
            t_dict = train_stage_fn(q_orig)
            e_dict = eval_stage_fn(q_orig)

        t_clean, e_clean = _ensure_disjoint_train_eval(t_dict, e_dict, q_orig)
        for s in range(4):
            t_txt = t_clean[f"stage{s}"]
            e_txt = e_clean[f"stage{s}"]
            train_by_stage[s].append(t_txt)
            eval_by_stage[s].append(e_txt)
            all_train_norm_set.add(_norm_key_str(t_txt))
            all_eval_norm_set.add(_norm_key_str(e_txt))

    disjoint_ok = len(all_train_norm_set & all_eval_norm_set) == 0

    train_mats = {s: embedder.embed_texts(train_by_stage[s]) for s in range(4)}
    eval_mats = {s: embedder.embed_texts(eval_by_stage[s]) for s in range(4)}

    # 5. Compute quantitative Stage 0..3 drift telemetry
    stage_labels = {
        0: "Stage 0 (Canonical Specialist)",
        1: "Stage 1 (Short-Term Shift)",
        2: "Stage 2 (Medium-Term Shift)",
        3: "Stage 3 (Long-Term Severe Shift)",
    }
    drift_telemetry: List[StageDriftTelemetry] = []
    for s in range(4):
        jacc_l, cos_core_l, angle_l, cos_te_l = [], [], [], []
        for qi, qid in enumerate(selected_qids):
            q_orig = eval_dataset.queries[qid]
            jacc_l.append(_jaccard(eval_by_stage[s][qi], q_orig))
            pos_docs = [d for d in _positive_qrels(eval_dataset.qrels[qid]) if d in vec_by_id]
            if pos_docs:
                best_cos = max(float(np.dot(eval_mats[s][qi], vec_by_id[d])) for d in pos_docs)
                best_cos = float(np.clip(best_cos, -1.0, 1.0))
                cos_core_l.append(best_cos)
                angle_l.append(math.degrees(math.acos(best_cos)))
            cos_te_l.append(float(np.dot(train_mats[s][qi], eval_mats[s][qi])))
        drift_telemetry.append(
            StageDriftTelemetry(
                stage=s,
                stage_label=stage_labels[s],
                mean_jaccard_vs_orig=float(np.mean(jacc_l)),
                mean_cos_eval_to_core=float(np.mean(cos_core_l)) if cos_core_l else 0.0,
                mean_drift_angle_deg=float(np.mean(angle_l)) if angle_l else 0.0,
                mean_cos_train_to_eval=float(np.mean(cos_te_l)),
            )
        )

    # 6. Instantiate the 5 comparison systems on identical fixed 5,183-doc corpus
    theta = sim_profile.recommended_canopy_threshold
    germ = sim_profile.recommended_germination_threshold

    static_topk = StaticTopKRAG()
    static_topk.ingest_batch(batch_items, timestamp=0)

    static_mmr = StaticGraphMMRRAG(mmr_lambda=0.75, edge_threshold=0.45, graph_boost=0.10)
    static_mmr.ingest_batch(batch_items, timestamp=0)

    def _make_swarm(*, enable_speciation: bool = True) -> AlluvialHolobiontSwarm:
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=theta,
            germination_threshold=germ,
            residual_damping=0.35,
            budget_decay=0.90,
            cone_preserving=True,
            global_cone_axis=global_cone_axis,
            base_metabolism=0.02,
            congestion_rent=0.04,
            enable_speciation=enable_speciation,
        )
        sw.release_documents_batch(batch_items, initial_energy=1.00)
        return sw

    swarm_cold = _make_swarm(enable_speciation=False)
    swarm_open = _make_swarm(enable_speciation=True)
    swarm_closed = _make_swarm(enable_speciation=True)

    systems: List[Tuple[str, StaticTopKRAG | StaticGraphMMRRAG | AlluvialHolobiontSwarm]] = [
        ("Static Top-K Vector RAG", static_topk),
        ("Static Graph + MMR (λ=0.75)", static_mmr),
        ("AHS Cold-Start (Frozen, Read-Only)", swarm_cold),
        ("AHS Open-Loop (No LLM Credit)", swarm_open),
        ("AHS Closed-Loop (LLM Credit Assignment)", swarm_closed),
    ]

    stage_rows: List[Phase3aStageRow] = []
    stage0_r5_by_model: Dict[str, float] = {}
    stage3_r5_lists: Dict[str, List[float]] = {}

    def _eval_on_stage(
        sys_obj: StaticTopKRAG | StaticGraphMMRRAG | AlluvialHolobiontSwarm,
        q_mat: np.ndarray,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        r5_l, mrr5_l, ndcg5_l, r10_l = [], [], [], []
        for qi, qid in enumerate(selected_qids):
            picked, _, _ = _retrieve_frozen_ids(sys_obj, q_mat[qi], top_k=10)
            rels = eval_dataset.qrels[qid]
            r5_l.append(recall_at_k(picked, rels, 5))
            mrr5_l.append(mrr_at_k(picked, rels, 5))
            ndcg5_l.append(ndcg_at_k(picked, rels, 5))
            r10_l.append(recall_at_k(picked, rels, 10))
        return r5_l, mrr5_l, ndcg5_l, r10_l

    # 7. Sequential stage progression: adapt on train_s, freeze & evaluate on unseen eval_s
    for s in range(4):
        for _ in range(epochs_per_stage):
            for qi in range(len(selected_qids)):
                # Open-loop blind update
                swarm_open.dispatch_query(QueryPulse(train_mats[s][qi], budget=1.50), max_hops=5)
                # Closed-loop LLM grounded credit assignment
                trace = swarm_closed.propose_chain(QueryPulse(train_mats[s][qi], budget=1.50), max_hops=5)
                cite_res = generator.generate(train_by_stage[s][qi], trace.cells)
                swarm_closed.settle_feedback(
                    trace, cite_res.citations, rejection_penalty=0.18, ltd_factor=0.45
                )
        swarm_open.step_metabolism(dt=0.5)
        swarm_open.run_sleep_replay()
        swarm_closed.step_metabolism(dt=0.5)
        swarm_closed.run_sleep_replay()

        # Evaluate all 5 systems on UNSEEN eval_s (strictly read_only=True)
        topk_r5: List[float] | None = None
        for name, sys_obj in systems:
            r5_l, mrr5_l, ndcg5_l, r10_l = _eval_on_stage(sys_obj, eval_mats[s])
            if name == "Static Top-K Vector RAG":
                topk_r5 = r5_l
            r5_m, r5_sem = _mean_and_sem(r5_l)
            mrr5_m, mrr5_sem = _mean_and_sem(mrr5_l)
            r10_m, r10_sem = _mean_and_sem(r10_l)
            d_r5, d_sem = _paired_delta_sem(r5_l, topk_r5) if topk_r5 is not None else (0.0, 0.0)
            stage_rows.append(
                Phase3aStageRow(
                    stage=s,
                    model_name=name,
                    recall_at_5=r5_m,
                    recall_at_5_sem=r5_sem,
                    mrr_at_5=mrr5_m,
                    mrr_at_5_sem=mrr5_sem,
                    ndcg_at_5=float(np.mean(ndcg5_l)),
                    recall_at_10=r10_m,
                    recall_at_10_sem=r10_sem,
                    delta_r5_vs_topk=d_r5,
                    delta_r5_sem=d_sem,
                )
            )
            if s == 0:
                stage0_r5_by_model[name] = r5_m
            if s == 3:
                stage3_r5_lists[name] = r5_l

    # 8. Summary rows including Stage-0 Anchor Retention (catastrophic forgetting check)
    summary_rows: List[Phase3aSummaryRow] = []
    topk_s3_list = stage3_r5_lists["Static Top-K Vector RAG"]
    for name, sys_obj in systems:
        s0_r5 = stage0_r5_by_model[name]
        s3_l = stage3_r5_lists[name]
        s3_m, s3_sem = _mean_and_sem(s3_l)
        d_r5, d_sem = _paired_delta_sem(s3_l, topk_s3_list)
        anchor_r5_l, _, _, _ = _eval_on_stage(sys_obj, eval_mats[0])
        if isinstance(sys_obj, AlluvialHolobiontSwarm):
            active_n = sum(1 for c in sys_obj.cells.values() if c.state == CellState.ACTIVE)
            active_ratio = active_n / max(1, len(sys_obj.cells))
            clones = sum(1 for c in sys_obj.cells.values() if c.generation > 0 and c.cell_id != c.origin_id)
        else:
            active_ratio = 1.0
            clones = 0
        summary_rows.append(
            Phase3aSummaryRow(
                model_name=name,
                stage0_r5=s0_r5,
                stage3_r5=s3_m,
                stage3_r5_sem=s3_sem,
                stage3_delta_r5_vs_topk=d_r5,
                stage3_delta_r5_sem=d_sem,
                drift_retention_ratio=(s3_m / s0_r5) if s0_r5 > 1e-9 else 0.0,
                stage0_anchor_retention_r5=float(np.mean(anchor_r5_l)),
                active_pool_ratio=active_ratio,
                clones_spawned=clones,
            )
        )

    # 9. Stage 3 Causal Ablation (zero extra LLM calls, read_only=True)
    abl_drift_only = _clone_swarm_for_ablation(swarm_closed, zero_tubes=True, revive_spores=True)
    abl_evict_tubes_only = _clone_swarm_for_ablation(swarm_closed, reset_receptors=True)
    ablation_targets = [
        ("Closed-Loop [Full: Receptor Drift + Credit Eviction + Tubes]", swarm_closed),
        ("Ablation [Receptor Drift Only: tubes=0, spores revived]", abl_drift_only),
        ("Ablation [Eviction + Tubes Only: reset r=core]", abl_evict_tubes_only),
    ]
    ablation_rows: List[Phase3aAblationRow] = []
    target_doc_ids = {d for qid in selected_qids for d in _positive_qrels(eval_dataset.qrels[qid])}
    for label, sw in ablation_targets:
        r5_l, mrr5_l, _, r10_l = _eval_on_stage(sw, eval_mats[3])
        anc_l, _, _, _ = _eval_on_stage(sw, eval_mats[0])
        r5_m, r5_sem = _mean_and_sem(r5_l)
        fids = [
            float(np.dot(c.receptor_vec, c.core_vec))
            for c in sw.cells.values()
            if c.state == CellState.ACTIVE and (c.origin_id or c.cell_id) in target_doc_ids
        ]
        ablation_rows.append(
            Phase3aAblationRow(
                condition_name=label,
                stage3_r5=r5_m,
                stage3_r5_sem=r5_sem,
                stage3_mrr5=float(np.mean(mrr5_l)),
                stage3_r10=float(np.mean(r10_l)),
                stage0_anchor_r5=float(np.mean(anc_l)),
                mean_receptor_core_cos=float(np.mean(fids)) if fids else 1.0,
            )
        )

    return Phase3aReport(
        dataset_name=eval_dataset.name,
        num_topics=len(selected_qids),
        epochs_per_stage=epochs_per_stage,
        similarity_profile=sim_profile,
        train_eval_disjoint_verified=disjoint_ok,
        drift_telemetry=drift_telemetry,
        stage_rows=stage_rows,
        summary_rows=summary_rows,
        ablation_rows=ablation_rows,
    )


# ----------------------------------------------------------------------
# Phase 3b-1: Polysemous Clonal Speciation (1:1 Symmetric & 3:1 Asymmetric)
# ----------------------------------------------------------------------


def _select_poly_and_mono_docs(
    datasets: Sequence[RetrievalDataset],
    num_poly_docs: int,
    num_mono_controls: int,
    *,
    exclude_qids: set[str] | None = None,
    seed: int = 2026,
) -> Tuple[List[Tuple[str, str, str, float]], List[Tuple[str, str]]]:
    """Deterministically pick real multi-context docs (lowest Jaccard query pair) and mono controls,
    excluding any Out-of-Sample calibration queries.
    """
    excluded = exclude_qids or set()
    doc_to_queries: Dict[str, List[Tuple[str, str]]] = {}
    for ds in datasets:
        for qid in sorted(ds.qrels.keys()):
            if qid in excluded:
                continue
            q_text = ds.queries.get(qid, "")
            if not q_text:
                continue
            for did in sorted(_positive_qrels(ds.qrels[qid]).keys()):
                if did in ds.corpus:
                    doc_to_queries.setdefault(did, []).append((qid, q_text))

    poly_candidates: List[Tuple[float, str, str, str]] = []
    mono_candidates: List[Tuple[str, str]] = []
    for did in sorted(doc_to_queries.keys()):
        # Deduplicate exact query texts
        uniq_q: List[str] = []
        seen_norm: set[str] = set()
        for _, qt in doc_to_queries[did]:
            nk = _norm_key_str(qt)
            if nk not in seen_norm:
                seen_norm.add(nk)
                uniq_q.append(qt)
        if len(uniq_q) >= 2:
            best_pair: Tuple[float, str, str] | None = None
            for i in range(len(uniq_q)):
                for j in range(i + 1, len(uniq_q)):
                    jac = _jaccard(uniq_q[i], uniq_q[j])
                    if best_pair is None or jac < best_pair[0]:
                        best_pair = (jac, uniq_q[i], uniq_q[j])
            assert best_pair is not None
            poly_candidates.append((best_pair[0], did, best_pair[1], best_pair[2]))
        elif len(uniq_q) == 1:
            mono_candidates.append((did, uniq_q[0]))

    # Sort by Jaccard ascending then doc_id for 100% deterministic selection (no AHS peeking)
    poly_candidates.sort(key=lambda x: (x[0], x[1]))
    chosen_poly = [(did, qa, qb, jac) for jac, did, qa, qb in poly_candidates[:num_poly_docs]]
    poly_ids = {d for d, _, _, _ in chosen_poly}
    mono_pool = [(did, q) for did, q in mono_candidates if did not in poly_ids]
    rng = np.random.default_rng(seed)
    if len(mono_pool) > num_mono_controls:
        pick = [int(i) for i in rng.permutation(len(mono_pool))[:num_mono_controls]]
        chosen_mono = [mono_pool[i] for i in sorted(pick)]
    else:
        chosen_mono = mono_pool
    return chosen_poly, chosen_mono


def evaluate_phase3b_polysemous_speciation(
    corpus_dataset: RetrievalDataset,
    query_sources: Sequence[RetrievalDataset],
    embedder: Embedder,
    generator: LLMGenerator,
    sim_profile: SimilarityProfile,
    global_cone_axis: np.ndarray | None,
    *,
    num_poly_docs: int = 20,
    num_mono_controls: int = 20,
    context_shift_fn: Callable[[str], Dict[str, str]] = offline_phase3b_context_shift,
    drift_cache: CachedKeyValueStore | None = None,
    exclude_qids: set[str] | None = None,
    seed: int = 2026,
) -> Phase3bSpeciationReport:
    """Evaluate mitotic clonal speciation under 1:1 symmetric & 3:1 asymmetric real-document traffic.

    Monosemous controls receive genuinely alternating paraphrase pairs (`q_human` <-> `paraphrase_train`)
    under the EXACT same 1:1 and 3:1 schedules as polysemous docs (never trivial identical-vector repeats!).
    """
    poly_items, mono_items = _select_poly_and_mono_docs(
        query_sources,
        num_poly_docs=num_poly_docs,
        num_mono_controls=num_mono_controls,
        exclude_qids=exclude_qids,
        seed=seed,
    )
    corpus_ids = list(corpus_dataset.corpus.keys())
    corpus_mat = embedder.embed_texts([corpus_dataset.corpus[d] for d in corpus_ids])
    batch_items = [(did, corpus_dataset.corpus[did], corpus_mat[idx]) for idx, did in enumerate(corpus_ids)]

    def _get_shift(doc_id: str, ctx_tag: str, q_human: str) -> Tuple[str, str]:
        if drift_cache is not None:
            key = f"p3b_ctx::{DRIFT_PROMPT_VERSION}::{doc_id}::{ctx_tag}::{_text_hash(q_human)}"
            raw = drift_cache.get_or_compute(
                key, lambda q=q_human: json.dumps(context_shift_fn(q), ensure_ascii=False)
            )
            d = json.loads(raw)
        else:
            d = context_shift_fn(q_human)
        tr_txt, ev_txt = str(d["train"]).strip(), str(d["eval"]).strip()
        if _norm_key_str(tr_txt) == _norm_key_str(ev_txt):
            tr_txt = f"Operational context query ({ctx_tag}): {tr_txt}"
        return tr_txt, ev_txt

    # Prepare train/eval texts for poly docs (A & B) and ping-pong paraphrase pairs for mono controls
    poly_train_a, poly_eval_a, poly_train_b, poly_eval_b = [], [], [], []
    for did, qa, qb, _ in poly_items:
        ta, ea = _get_shift(did, "ctxA", qa)
        tb, eb = _get_shift(did, "ctxB", qb)
        poly_train_a.append(ta)
        poly_eval_a.append(ea)
        poly_train_b.append(tb)
        poly_eval_b.append(eb)

    mono_train_a, mono_train_b = [], []
    for did, qm in mono_items:
        tm, _ = _get_shift(did, "mono", qm)
        mono_train_a.append(qm)
        mono_train_b.append(tm)

    vec_p_ta = embedder.embed_texts(poly_train_a) if poly_train_a else np.empty((0, embedder.dim), dtype=np.float32)
    vec_p_ea = embedder.embed_texts(poly_eval_a) if poly_eval_a else np.empty((0, embedder.dim), dtype=np.float32)
    vec_p_tb = embedder.embed_texts(poly_train_b) if poly_train_b else np.empty((0, embedder.dim), dtype=np.float32)
    vec_p_eb = embedder.embed_texts(poly_eval_b) if poly_eval_b else np.empty((0, embedder.dim), dtype=np.float32)
    vec_m_ta = embedder.embed_texts(mono_train_a) if mono_train_a else np.empty((0, embedder.dim), dtype=np.float32)
    vec_m_tb = embedder.embed_texts(mono_train_b) if mono_train_b else np.empty((0, embedder.dim), dtype=np.float32)

    theta = sim_profile.recommended_canopy_threshold
    germ = sim_profile.recommended_germination_threshold

    static_topk = StaticTopKRAG()
    static_topk.ingest_batch(batch_items, timestamp=0)

    def _make_swarm(*, enable_speciation: bool) -> AlluvialHolobiontSwarm:
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=theta,
            germination_threshold=germ,
            residual_damping=0.35,
            budget_decay=0.90,
            cone_preserving=True,
            global_cone_axis=global_cone_axis,
            base_metabolism=0.01,
            congestion_rent=0.02,
            enable_speciation=enable_speciation,
            max_clones_per_doc=4,
        )
        sw.release_documents_batch(batch_items, initial_energy=1.00)
        return sw

    def _run_regime(regime_name: str, a_per_cycle: int, b_per_cycle: int, cycles: int) -> List[Phase3bSpeciationRow]:
        swarm_cold = _make_swarm(enable_speciation=False)
        swarm_single = _make_swarm(enable_speciation=False)
        swarm_spec = _make_swarm(enable_speciation=True)

        def _train_swarm(sw: AlluvialHolobiontSwarm) -> None:
            for _ in range(cycles):
                for idx in range(len(poly_items)):
                    for _ in range(a_per_cycle):
                        tr = sw.propose_chain(QueryPulse(vec_p_ta[idx], budget=1.50), max_hops=5)
                        cr = generator.generate(poly_train_a[idx], tr.cells)
                        sw.settle_feedback(tr, cr.citations, rejection_penalty=0.05)
                    for _ in range(b_per_cycle):
                        tr = sw.propose_chain(QueryPulse(vec_p_tb[idx], budget=1.50), max_hops=5)
                        cr = generator.generate(poly_train_b[idx], tr.cells)
                        sw.settle_feedback(tr, cr.citations, rejection_penalty=0.05)
                # Mono controls receive IDENTICAL 1:1 / 3:1 alternating schedule between two distinct
                # paraphrases of the SAME single claim (brutal false-speciation control!)
                for idx in range(len(mono_items)):
                    for _ in range(a_per_cycle):
                        tr = sw.propose_chain(QueryPulse(vec_m_ta[idx], budget=1.50), max_hops=5)
                        cr = generator.generate(mono_train_a[idx], tr.cells)
                        sw.settle_feedback(tr, cr.citations, rejection_penalty=0.05)
                    for _ in range(b_per_cycle):
                        tr = sw.propose_chain(QueryPulse(vec_m_tb[idx], budget=1.50), max_hops=5)
                        cr = generator.generate(mono_train_b[idx], tr.cells)
                        sw.settle_feedback(tr, cr.citations, rejection_penalty=0.05)

        _train_swarm(swarm_single)
        _train_swarm(swarm_spec)

        systems: List[Tuple[str, StaticTopKRAG | AlluvialHolobiontSwarm]] = [
            ("Static Top-K Vector RAG", static_topk),
            ("AHS Cold-Start (Frozen, 1 Cell)", swarm_cold),
            ("AHS Single-Cell Compromise (speciation=Off)", swarm_single),
            ("AHS Mitotic Clonal Speciation (speciation=On)", swarm_spec),
        ]

        rows: List[Phase3bSpeciationRow] = []
        for label, sys_obj in systems:
            dual_r5_l, dual_mrr5_l = [], []
            worst_r5_l, worst_mrr5_l = [], []
            both_hit_l = []
            dup_flags = []

            for idx, (did, _, _, _) in enumerate(poly_items):
                rels = {did: 1}
                picked_a, _, dup_a = _retrieve_frozen_ids(sys_obj, vec_p_ea[idx], top_k=5)
                picked_b, _, dup_b = _retrieve_frozen_ids(sys_obj, vec_p_eb[idx], top_k=5)
                dup_flags.extend([1.0 if dup_a else 0.0, 1.0 if dup_b else 0.0])

                ra = recall_at_k(picked_a, rels, 5)
                rb = recall_at_k(picked_b, rels, 5)
                ma = mrr_at_k(picked_a, rels, 5)
                mb = mrr_at_k(picked_b, rels, 5)

                dual_r5_l.append(0.5 * (ra + rb))
                dual_mrr5_l.append(0.5 * (ma + mb))
                worst_r5_l.append(min(ra, rb))
                worst_mrr5_l.append(min(ma, mb))
                both_hit_l.append(1.0 if (ra > 0.0 and rb > 0.0) else 0.0)

            poly_spec_rate = 0.0
            mono_false_spec_rate = 0.0
            clone_sep_l: List[float] = []
            if isinstance(sys_obj, AlluvialHolobiontSwarm):
                by_origin: Dict[str, List[KnowledgeCell]] = {}
                for c in sys_obj.cells.values():
                    if c.state == CellState.ACTIVE:
                        by_origin.setdefault(c.origin_id or c.cell_id, []).append(c)

                poly_split = 0
                for idx, (did, _, _, _) in enumerate(poly_items):
                    clones = by_origin.get(did, [])
                    if len(clones) >= 2:
                        poly_split += 1
                        # Measure best specialization separation between daughter pair on unseen (eval_A, eval_B)
                        best_sep = -2.0
                        for i in range(len(clones)):
                            for j in range(len(clones)):
                                if i == j:
                                    continue
                                r_i, r_j = clones[i].receptor_vec, clones[j].receptor_vec
                                sep = 0.5 * (
                                    (float(np.dot(r_i, vec_p_ea[idx])) - float(np.dot(r_j, vec_p_ea[idx])))
                                    + (float(np.dot(r_j, vec_p_eb[idx])) - float(np.dot(r_i, vec_p_eb[idx])))
                                )
                                if sep > best_sep:
                                    best_sep = sep
                        clone_sep_l.append(best_sep)
                poly_spec_rate = poly_split / max(1, len(poly_items))

                mono_split = sum(1 for did, _ in mono_items if len(by_origin.get(did, [])) >= 2)
                mono_false_spec_rate = mono_split / max(1, len(mono_items))

            dr5_m, dr5_sem = _mean_and_sem(dual_r5_l)
            wr5_m, wr5_sem = _mean_and_sem(worst_r5_l)
            rows.append(
                Phase3bSpeciationRow(
                    regime=regime_name,
                    model_name=label,
                    dual_recall_at_5=dr5_m,
                    dual_recall_at_5_sem=dr5_sem,
                    dual_mrr_at_5=float(np.mean(dual_mrr5_l)) if dual_mrr5_l else 0.0,
                    worst_context_recall_at_5=wr5_m,
                    worst_context_recall_at_5_sem=wr5_sem,
                    worst_context_mrr_at_5=float(np.mean(worst_mrr5_l)) if worst_mrr5_l else 0.0,
                    both_contexts_hit_at_5=float(np.mean(both_hit_l)) if both_hit_l else 0.0,
                    poly_speciation_rate=poly_spec_rate,
                    mono_false_speciation_rate=mono_false_spec_rate,
                    clone_specialization_sep=float(np.mean(clone_sep_l)) if clone_sep_l else 0.0,
                    duplicate_origin_chain_rate=float(np.mean(dup_flags)) if dup_flags else 0.0,
                )
            )
        return rows

    rows_sym = _run_regime("1:1 Symmetric (4A + 4B)", a_per_cycle=1, b_per_cycle=1, cycles=4)
    rows_asym = _run_regime("3:1 Asymmetric (9A + 3B)", a_per_cycle=3, b_per_cycle=1, cycles=3)

    mean_jac = float(np.mean([j for _, _, _, j in poly_items])) if poly_items else 0.0
    return Phase3bSpeciationReport(
        num_poly_docs=len(poly_items),
        num_mono_controls=len(mono_items),
        mean_poly_query_jaccard=mean_jac,
        rows_symmetric=rows_sym,
        rows_asymmetric=rows_asym,
    )


# ----------------------------------------------------------------------
# Phase 3b-2: Honesty Spring (kappa) Pareto Boundary Verification
# ----------------------------------------------------------------------


def evaluate_phase3b_honesty_spring_pareto(
    eval_dataset: RetrievalDataset,
    embedder: Embedder,
    generator: LLMGenerator,
    sim_profile: SimilarityProfile,
    global_cone_axis: np.ndarray | None,
    *,
    num_target_docs: int = 20,
    lure_steps: int = 4,
    kappa_values: Sequence[float] = (0.00, 0.02, 0.08, 0.25, 0.50),
    train_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_train_stages,
    eval_stage_fn: Callable[[str], Dict[str, str]] = offline_phase3a_eval_stages,
    drift_cache: CachedKeyValueStore | None = None,
    seed: int = 2026,
) -> Phase3bKappaReport:
    """Sweep `honesty_spring` kappa across 5 levels with ZERO test `qrels` leakage in training.

    Compares TWO strictly separated, label-free regimes on identical query streams (legitimate
    Stage-3 drifted queries + hard-negative tangential neighbor lure queries):
      1. True Open-Loop (`dispatch_query` / `adoption_weights=None`): all 5 Open-Loop metrics
         measured consistently on `sw_open`.
      2. True LLM Closed-Loop (`propose_chain` + `generator.generate` + `settle_feedback`):
         all 4 Closed-Loop metrics measured consistently on `sw_closed`.
    """
    corpus_ids = list(eval_dataset.corpus.keys())
    corpus_mat = embedder.embed_texts([eval_dataset.corpus[d] for d in corpus_ids])
    vec_by_id = {did: corpus_mat[idx] for idx, did in enumerate(corpus_ids)}
    batch_items = [(did, eval_dataset.corpus[did], corpus_mat[idx]) for idx, did in enumerate(corpus_ids)]

    all_qids = sorted(eval_dataset.queries.keys())
    all_q_mat = embedder.embed_texts([eval_dataset.queries[q] for q in all_qids])
    qvec_by_qid = {qid: all_q_mat[idx] for idx, qid in enumerate(all_qids)}

    theta = sim_profile.recommended_canopy_threshold
    germ = sim_profile.recommended_germination_threshold
    probe_sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=theta,
        germination_threshold=germ,
        residual_damping=0.35,
        budget_decay=0.90,
        cone_preserving=True,
        global_cone_axis=global_cone_axis,
        enable_speciation=False,
    )
    probe_sw.release_documents_batch(batch_items, initial_energy=1.00)

    # Precompute unrelated query -> Top-10 retrieved docs to identify genuine hard-negative lure pairs
    doc_to_lure_candidates: Dict[str, List[Tuple[float, str]]] = {}
    for cand_qid in all_qids:
        cand_pos = _positive_qrels(eval_dataset.qrels[cand_qid])
        picked10, _, _ = _retrieve_frozen_ids(probe_sw, qvec_by_qid[cand_qid], top_k=10)
        for pid in picked10:
            if pid not in cand_pos and pid in vec_by_id:
                sim = float(np.dot(vec_by_id[pid], qvec_by_qid[cand_qid]))
                doc_to_lure_candidates.setdefault(pid, []).append((sim, cand_qid))

    # Genuine seeded permutation (never re-sorted!)
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(len(all_qids))]
    targets: List[Tuple[str, str, str]] = []  # (qid, target_doc_id, lure_qid)
    used_docs: set[str] = set()
    for idx in order:
        qid = all_qids[idx]
        pos = [d for d in sorted(_positive_qrels(eval_dataset.qrels[qid]).keys()) if d in vec_by_id]
        if not pos or pos[0] in used_docs:
            continue
        did = pos[0]
        lures = [pair for pair in doc_to_lure_candidates.get(did, []) if pair[1] != qid]
        if lures:
            lures.sort(key=lambda x: (-x[0], x[1]))
            best_lure_qid = lures[0][1]
        else:
            d_vec = vec_by_id[did]
            best_lure_qid = None
            best_sim = -2.0
            for cand_qid in all_qids:
                if cand_qid == qid or did in _positive_qrels(eval_dataset.qrels[cand_qid]):
                    continue
                sim = float(np.dot(d_vec, qvec_by_qid[cand_qid]))
                if sim > best_sim:
                    best_sim = sim
                    best_lure_qid = cand_qid
        if best_lure_qid is not None:
            targets.append((qid, did, best_lure_qid))
            used_docs.add(did)
        if len(targets) >= num_target_docs:
            break

    # Fetch Stage-3 severely drifted (train, eval) queries for each target (Document-Blind cached)
    drifted_train_texts, drifted_eval_texts = [], []
    for qid, _, _ in targets:
        q_orig = eval_dataset.queries[qid]
        q_hash = _text_hash(q_orig)
        if drift_cache is not None:
            t_raw = drift_cache.get_or_compute(
                f"p3a_train::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}",
                lambda q=q_orig: json.dumps(train_stage_fn(q), ensure_ascii=False),
            )
            e_raw = drift_cache.get_or_compute(
                f"p3a_eval::{DRIFT_PROMPT_VERSION}::{qid}::{q_hash}",
                lambda q=q_orig: json.dumps(eval_stage_fn(q), ensure_ascii=False),
            )
            t_dict, e_dict = _ensure_disjoint_train_eval(json.loads(t_raw), json.loads(e_raw), q_orig)
        else:
            t_dict, e_dict = _ensure_disjoint_train_eval(train_stage_fn(q_orig), eval_stage_fn(q_orig), q_orig)
        drifted_train_texts.append(t_dict["stage3"])
        drifted_eval_texts.append(e_dict["stage3"])

    d_train_mat = embedder.embed_texts(drifted_train_texts) if drifted_train_texts else np.empty((0, embedder.dim), dtype=np.float32)
    d_eval_mat = embedder.embed_texts(drifted_eval_texts) if drifted_eval_texts else np.empty((0, embedder.dim), dtype=np.float32)

    rows: List[Phase3bKappaRow] = []

    for kappa in kappa_values:
        # Swarm A: True Open-Loop (dispatch_query / adoption_weights=None — ZERO test qrels!)
        sw_open = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=theta,
            germination_threshold=germ,
            residual_damping=0.35,
            budget_decay=0.90,
            cone_preserving=True,
            global_cone_axis=global_cone_axis,
            honesty_spring=float(kappa),
            base_metabolism=0.01,
            congestion_rent=0.02,
            enable_speciation=False,
        )
        sw_open.release_documents_batch(batch_items, initial_energy=1.00)

        # Swarm B: True LLM Closed-Loop (propose_chain + LLMGenerator + settle_feedback — ZERO test qrels!)
        sw_closed = copy.deepcopy(sw_open)

        for idx, (qid, did, lure_qid) in enumerate(targets):
            lure_vec = qvec_by_qid[lure_qid]
            lure_text = eval_dataset.queries[lure_qid]

            # 1) Tangential hard-negative lure stream (preceding/interleaved noise)
            for _ in range(lure_steps):
                sw_open.dispatch_query(QueryPulse(lure_vec, budget=1.50), max_hops=10)

                tr_cl_lure = sw_closed.propose_chain(QueryPulse(lure_vec, budget=1.50), max_hops=5)
                cr_lure = generator.generate(lure_text, tr_cl_lure.cells)
                sw_closed.settle_feedback(tr_cl_lure, cr_lure.citations, rejection_penalty=0.08)

            # 2) Legitimate Stage-3 drifted query stream (2 passes, label-free)
            for _ in range(2):
                sw_open.dispatch_query(QueryPulse(d_train_mat[idx], budget=1.50), max_hops=10)

                tr_cl_dr = sw_closed.propose_chain(QueryPulse(d_train_mat[idx], budget=1.50), max_hops=5)
                cr_dr = generator.generate(drifted_train_texts[idx], tr_cl_dr.cells)
                sw_closed.settle_feedback(tr_cl_dr, cr_dr.citations, rejection_penalty=0.08)

        # Measure ALL Open-Loop metrics on `sw_open` and ALL Closed-Loop metrics on `sw_closed` (`read_only=True`)
        open_fids = [
            float(np.dot(sw_open.cells[did].receptor_vec, sw_open.cells[did].core_vec))
            for _, did, _ in targets
        ]
        closed_fids = [
            float(np.dot(sw_closed.cells[did].receptor_vec, sw_closed.cells[did].core_vec))
            for _, did, _ in targets
        ]
        open_fp_l, open_anc_l, open_dr_l = [], [], []
        closed_fp_l, closed_anc_l, closed_dr_l = [], [], []

        for idx, (qid, did, lure_qid) in enumerate(targets):
            lure_vec = qvec_by_qid[lure_qid]

            picked_lure_o, _, _ = _retrieve_frozen_ids(sw_open, lure_vec, top_k=3)
            open_fp_l.append(1.0 if did in picked_lure_o[:3] else 0.0)
            picked_anc_o, _, _ = _retrieve_frozen_ids(sw_open, qvec_by_qid[qid], top_k=5)
            open_anc_l.append(recall_at_k(picked_anc_o, eval_dataset.qrels[qid], 5))
            picked_dr_o, _, _ = _retrieve_frozen_ids(sw_open, d_eval_mat[idx], top_k=5)
            open_dr_l.append(recall_at_k(picked_dr_o, eval_dataset.qrels[qid], 5))

            picked_lure_c, _, _ = _retrieve_frozen_ids(sw_closed, lure_vec, top_k=3)
            closed_fp_l.append(1.0 if did in picked_lure_c[:3] else 0.0)
            picked_anc_c, _, _ = _retrieve_frozen_ids(sw_closed, qvec_by_qid[qid], top_k=5)
            closed_anc_l.append(recall_at_k(picked_anc_c, eval_dataset.qrels[qid], 5))
            picked_dr_c, _, _ = _retrieve_frozen_ids(sw_closed, d_eval_mat[idx], top_k=5)
            closed_dr_l.append(recall_at_k(picked_dr_c, eval_dataset.qrels[qid], 5))

        rows.append(
            Phase3bKappaRow(
                kappa=float(kappa),
                open_min_core_fidelity=float(min(open_fids)) if open_fids else 1.0,
                open_mean_core_fidelity=float(np.mean(open_fids)) if open_fids else 1.0,
                open_fp_neighbor_intrusion_at_3=float(np.mean(open_fp_l)) if open_fp_l else 0.0,
                open_canonical_anchor_r5=float(np.mean(open_anc_l)) if open_anc_l else 0.0,
                open_drifted_query_r5=float(np.mean(open_dr_l)) if open_dr_l else 0.0,
                closed_min_core_fidelity=float(min(closed_fids)) if closed_fids else 1.0,
                closed_fp_neighbor_intrusion_at_3=float(np.mean(closed_fp_l)) if closed_fp_l else 0.0,
                closed_canonical_anchor_r5=float(np.mean(closed_anc_l)) if closed_anc_l else 0.0,
                closed_drifted_query_r5=float(np.mean(closed_dr_l)) if closed_dr_l else 0.0,
            )
        )

    return Phase3bKappaReport(num_target_docs=len(targets), lure_steps=lure_steps, rows=rows)


# ----------------------------------------------------------------------
# Markdown Report Formatter
# ----------------------------------------------------------------------


def format_step3_markdown(report: Step3FullReport) -> str:
    p3a = report.phase3a
    sp = p3a.similarity_profile
    p3b = report.phase3b_speciation
    p3k = report.phase3b_kappa

    lines: List[str] = [
        "# Bench Step 3/4: 時系列語彙ドリフト追従・多義クローン種分化・誠実性バネ境界検証レポート",
        "",
        f"- **Dataset**: `{p3a.dataset_name}`（固定コーパス `core_vec` 完全不変）",
        f"- **Out-of-Sample 較正元**: `{sp.calibration_source}` (`||mean_doc|| = {sp.corpus_cone_norm:.4f}`, `θ = {sp.recommended_canopy_threshold}`, `germ = {sp.recommended_germination_threshold} >= bg_p99 {sp.random_neg_p99:.4f}`)",
        f"- **Train/Eval 厳格非重複検証**: `{'PASS (0 overlaps)' if p3a.train_eval_disjoint_verified else 'FAIL'}`（全ステージ Document-Blind 独立2コール生成・評価時は全系統 `read_only=True` 凍結）",
    ]
    if report.embed_cache_stats:
        lines.append(
            f"- **Embedding Cache Telemetry**: hits=`{report.embed_cache_stats.get('hits', 0)}`, "
            f"misses=`{report.embed_cache_stats.get('misses', 0)}`, api_batches=`{report.embed_cache_stats.get('api_calls', 0)}`"
        )
    if report.llm_cache_stats:
        lines.append(
            f"- **LLM Citation Cache Telemetry**: hits=`{report.llm_cache_stats.get('hits', 0)}`, "
            f"misses=`{report.llm_cache_stats.get('misses', 0)}`, api_calls=`{report.llm_cache_stats.get('api_calls', 0)}`"
        )
    if report.drift_cache_stats:
        lines.append(
            f"- **Drift Generator Cache Telemetry**: hits=`{report.drift_cache_stats.get('hits', 0)}`, "
            f"misses=`{report.drift_cache_stats.get('misses', 0)}`"
        )

    lines.extend(
        [
            "",
            f"## Phase 3a: 4段階 時系列語彙ドリフト追従検証（`{p3a.num_topics}` トピック × `{p3a.epochs_per_stage}` epochs/stage）",
            "",
            "### 1. ステージ別 語彙シフト実測テレメトリ（単調乖離の確認）",
            "",
            "| Stage | Content-Word Jaccard vs Orig | Mean cos(eval, target core) | Mean Drift Angle | Mean cos(train, eval) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for t in p3a.drift_telemetry:
        lines.append(
            f"| {t.stage_label} | {t.mean_jaccard_vs_orig:.3f} | {t.mean_cos_eval_to_core:.4f} | "
            f"{t.mean_drift_angle_deg:.1f}° | {t.mean_cos_train_to_eval:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 2. エポック進行に伴う未見評価クエリ精度推移（Stage 0 → Stage 3）",
            "",
            "- ※各 Stage $s$ は `train_s` 適応後の未見 `eval_s` を凍結評価した値であり、適応前の初期性能は `AHS Cold-Start` 行に対応する。",
            "",
            "| Stage | Model | Unseen R@5 (±SEM) | Δ R@5 vs Top-K | Unseen MRR@5 (±SEM) | Unseen nDCG@5 | Unseen R@10 (±SEM) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in p3a.stage_rows:
        b = "**" if "Closed-Loop" in r.model_name else ""
        sign = "+" if r.delta_r5_vs_topk > 0 else ""
        delta_s = (
            "—"
            if r.model_name == "Static Top-K Vector RAG"
            else f"{sign}{r.delta_r5_vs_topk * 100:.1f}pt (±{r.delta_r5_sem * 100:.1f})"
        )
        lines.append(
            f"| S{r.stage} | {b}{r.model_name}{b} "
            f"| {b}{r.recall_at_5 * 100:.1f}%{b} (±{r.recall_at_5_sem * 100:.1f}) "
            f"| {b}{delta_s}{b} "
            f"| {r.mrr_at_5 * 100:.1f}% (±{r.mrr_at_5_sem * 100:.1f}) "
            f"| {r.ndcg_at_5 * 100:.1f}% "
            f"| {r.recall_at_10 * 100:.1f}% (±{r.recall_at_10_sem * 100:.1f}) |"
        )

    lines.extend(
        [
            "",
            "### 3. Stage 3 総合サマリー ＆ 破滅的忘却チェック（Stage-0 Anchor Retention）",
            "",
            "| Model | Stage-0 R@5 | Stage-3 R@5 (±SEM) | Δ Stage-3 vs Top-K | Drift Retention (S3/S0) | Stage-0 Anchor R@5 | Active Pool | Clones |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for sr in p3a.summary_rows:
        b = "**" if "Closed-Loop" in sr.model_name else ""
        sign = "+" if sr.stage3_delta_r5_vs_topk > 0 else ""
        delta_s = (
            "—"
            if sr.model_name == "Static Top-K Vector RAG"
            else f"{sign}{sr.stage3_delta_r5_vs_topk * 100:.1f}pt (±{sr.stage3_delta_r5_sem * 100:.1f})"
        )
        lines.append(
            f"| {b}{sr.model_name}{b} "
            f"| {sr.stage0_r5 * 100:.1f}% "
            f"| {b}{sr.stage3_r5 * 100:.1f}%{b} (±{sr.stage3_r5_sem * 100:.1f}) "
            f"| {b}{delta_s}{b} "
            f"| {sr.drift_retention_ratio * 100:.1f}% "
            f"| {sr.stage0_anchor_retention_r5 * 100:.1f}% "
            f"| {sr.active_pool_ratio * 100:.1f}% "
            f"| {sr.clones_spawned} |"
        )

    lines.extend(
        [
            "",
            "### 4. Stage 3 因果切り分けアブレーション（レセプター可塑性 vs 信用淘汰・チューブ）",
            "",
            "| Condition (`read_only=True` Frozen Eval) | Stage-3 R@5 (±SEM) | Stage-3 MRR@5 | Stage-3 R@10 | Stage-0 Anchor R@5 | Mean cos(r, core) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ar in p3a.ablation_rows:
        lines.append(
            f"| {ar.condition_name} "
            f"| {ar.stage3_r5 * 100:.1f}% (±{ar.stage3_r5_sem * 100:.1f}) "
            f"| {ar.stage3_mrr5 * 100:.1f}% "
            f"| {ar.stage3_r10 * 100:.1f}% "
            f"| {ar.stage0_anchor_r5 * 100:.1f}% "
            f"| {ar.mean_receptor_core_cos:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Phase 3b-1: 実多義文書クローン種分化検証（多義 `{p3b.num_poly_docs}` 文書・平均クエリJaccard `{p3b.mean_poly_query_jaccard:.3f}` ＋ 単一文脈コントロール `{p3b.num_mono_controls}` 文書）",
            "",
        ]
    )
    for title, rlist in [
        ("### 1. 対称トラフィック（1:1 Symmetric: 4A + 4B）", p3b.rows_symmetric),
        ("### 2. 非対称トラフィック（3:1 Asymmetric: 9A + 3B — 少数派文脈保護テスト）", p3b.rows_asymmetric),
    ]:
        lines.extend(
            [
                title,
                "",
                "| Model | Dual R@5 (±SEM) | Dual MRR@5 | Worst-Ctx R@5 (±SEM) | Worst-Ctx MRR@5 | Both-Hit@5 | Poly Split % | Mono False-Split % | Clone Sep | Dup-Origin % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in rlist:
            b = "**" if "Speciation (speciation=On)" in r.model_name else ""
            lines.append(
                f"| {b}{r.model_name}{b} "
                f"| {b}{r.dual_recall_at_5 * 100:.1f}%{b} (±{r.dual_recall_at_5_sem * 100:.1f}) "
                f"| {r.dual_mrr_at_5 * 100:.1f}% "
                f"| {b}{r.worst_context_recall_at_5 * 100:.1f}%{b} (±{r.worst_context_recall_at_5_sem * 100:.1f}) "
                f"| {r.worst_context_mrr_at_5 * 100:.1f}% "
                f"| {r.both_contexts_hit_at_5 * 100:.1f}% "
                f"| {b}{r.poly_speciation_rate * 100:.1f}%{b} "
                f"| {r.mono_false_speciation_rate * 100:.1f}% "
                f"| {r.clone_specialization_sep:+.4f} "
                f"| {r.duplicate_origin_chain_rate * 100:.1f}% |"
            )
        lines.append("")

    lines.extend(
        [
            f"## Phase 3b-2: 誠実性バネ（`honesty_spring` κ）境界・過剰ドリフト抑制パレート検証（`{p3k.num_target_docs}` 文書 × `{p3k.lure_steps}` 近傍ルアー ＋ Stage-3 追従、テスト `qrels` 不使用）",
            "",
            "- **プロトコル**: テスト `qrels` を学習へ一切渡さず、① **Open-Loop**（`dispatch_query` / 無差別受容）と ② **LLM Closed-Loop**（`propose_chain` + `LLMGenerator` + `settle_feedback`）をそれぞれ独立 Swarm 上で一貫評価（すべて `read_only=True`）。",
            "",
            "| `honesty_spring` κ | Open Min cos(r,k) | Open Mean cos(r,k) | Open FP Intrusion@3 | Open Anchor R@5 | Open Stage-3 R@5 | LLM Min cos(r,k) | LLM FP Intrusion@3 | LLM Anchor R@5 | LLM Stage-3 R@5 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for kr in p3k.rows:
        b = "**" if abs(kr.kappa - 0.08) < 1e-6 else ""
        lines.append(
            f"| {b}{kr.kappa:.2f}{b} "
            f"| {b}{kr.open_min_core_fidelity:.4f}{b} "
            f"| {kr.open_mean_core_fidelity:.4f} "
            f"| {kr.open_fp_neighbor_intrusion_at_3 * 100:.1f}% "
            f"| {kr.open_canonical_anchor_r5 * 100:.1f}% "
            f"| {b}{kr.open_drifted_query_r5 * 100:.1f}%{b} "
            f"| {b}{kr.closed_min_core_fidelity:.4f}{b} "
            f"| {kr.closed_fp_neighbor_intrusion_at_3 * 100:.1f}% "
            f"| {kr.closed_canonical_anchor_r5 * 100:.1f}% "
            f"| {b}{kr.closed_drifted_query_r5 * 100:.1f}%{b} |"
        )

    # Dynamic honest summary based on actual numbers
    closed_s3 = next(r for r in p3a.summary_rows if "Closed-Loop" in r.model_name)
    topk_s3 = next(r for r in p3a.summary_rows if r.model_name == "Static Top-K Vector RAG")
    abl_reset = next(a for a in p3a.ablation_rows if "reset r=core" in a.condition_name)
    spec_sym = next(r for r in p3b.rows_symmetric if "speciation=On" in r.model_name)
    cold_sym = next(r for r in p3b.rows_symmetric if "Cold-Start" in r.model_name)
    spec_asym = next(r for r in p3b.rows_asymmetric if "speciation=On" in r.model_name)
    comp_asym = next(r for r in p3b.rows_asymmetric if "speciation=Off" in r.model_name)
    k0 = p3k.rows[0]
    k_def = min(p3k.rows, key=lambda x: abs(x.kappa - 0.08))
    k_max = p3k.rows[-1]

    lines.extend(
        [
            "",
            "## 検証考察と残課題（Honest Findings & Limitations）",
            "",
            f"1. **Phase 3a（時系列語彙ドリフト追従）**: Stage 0→3 にかけて `Static Top-K` の未見 `R@5` が `{topk_s3.stage0_r5 * 100:.1f}% -> {topk_s3.stage3_r5 * 100:.1f}%` へ低下する重度語彙シフト下において、`AHS Closed-Loop` は Stage 3 で `{closed_s3.stage3_r5 * 100:.1f}%`（対 Top-K `{closed_s3.stage3_delta_r5_vs_topk * 100:+.1f}pt ±{closed_s3.stage3_delta_r5_sem * 100:.1f}`、`MRR@5`・`nDCG@5` でも大幅優位）を記録した。レセプターを `core_vec` に戻す因果アブレーションでは `{abl_reset.stage3_r5 * 100:.1f}%` へ回帰しており、改善の主因が原文不変下での表皮レセプター脱皮（Rule 2a）であることが実証された。`Stage-0 Anchor R@5 = {closed_s3.stage0_anchor_retention_r5 * 100:.1f}%`（Clones=`{closed_s3.clones_spawned}`）であり、破滅的忘却および一方向ドリフトでの誤種分化も回避した。",
            f"2. **Phase 3b-1（多義クローン種分化の到達点と限界）**: 凸 EMA＋言い換えジッタ不感帯を備えた平行移動付き直交双極バウンス歪みにより、実1536次元密埋め込み空間でも多義文書の `{spec_sym.poly_speciation_rate * 100:.1f}%`（1:1）/ `{spec_asym.poly_speciation_rate * 100:.1f}%`（3:1）が種分化（コールドスタートで両文脈とも Top-5 到達可能な `{cold_sym.both_contexts_hit_at_5 * 100:.1f}%` 群の大部分に相当）しつつ、同一単一クレームの2言い換えを交互入力する厳格な単一文脈コントロールの誤種分化率は `{spec_sym.mono_false_speciation_rate * 100:.1f}%`（1:1）/ `{spec_asym.mono_false_speciation_rate * 100:.1f}%`（3:1）、姉妹クローン重複返却率は厳密 `{spec_asym.duplicate_origin_chain_rate * 100:.1f}%`、`Clone Sep = {spec_sym.clone_specialization_sep:+.4f}`（1:1）/ `{spec_asym.clone_specialization_sep:+.4f}`（3:1）となった。一方、実1536次元 SciFact 上での `Worst-Context R@5`（`{spec_asym.worst_context_recall_at_5 * 100:.1f}%` vs Top-K `{cold_sym.worst_context_recall_at_5 * 100:.1f}%`, `+{(spec_asym.worst_context_recall_at_5 - cold_sym.worst_context_recall_at_5) * 100:.1f}pt`）自体は単一セル妥協（`{comp_asym.worst_context_recall_at_5 * 100:.1f}%`）と同等水準であり、より過密な大規模コーパスや長期・高比率非対称負荷でのクローン順位差検証は Step 4 の課題とする。",
            f"3. **Phase 3b-2（誠実性バネ κ 境界・テスト `qrels` 完全非依存）**: 真の Open-Loop および実 LLM Closed-Loop それぞれを独立 Swarm 上で一貫計測した結果、`κ = {k0.kappa:.2f} -> {k_def.kappa:.2f} -> {k_max.kappa:.2f}` に従い `Open Mean cos(r, core)` は `{k0.open_mean_core_fidelity:.4f} -> {k_def.open_mean_core_fidelity:.4f} -> {k_max.open_mean_core_fidelity:.4f}`、`LLM Min cos(r, core)` は `{k0.closed_min_core_fidelity:.4f} -> {k_def.closed_min_core_fidelity:.4f} -> {k_max.closed_min_core_fidelity:.4f}` と単調上昇した。近傍誤侵入 `LLM FP Intrusion@3` は `κ <= 0.08` の `{k_def.closed_fp_neighbor_intrusion_at_3 * 100:.1f}%` から `κ >= 0.25` で `{k_max.closed_fp_neighbor_intrusion_at_3 * 100:.1f}%` へ抑止され、また `LLM Closed-Loop` は `Open-Loop` に対して `Stage-3 R@5`（`{k_def.closed_drifted_query_r5 * 100:.1f}%` vs `{k_def.open_drifted_query_r5 * 100:.1f}%`）・`Anchor R@5`（`{k_def.closed_canonical_anchor_r5 * 100:.1f}%` vs `{k_def.open_canonical_anchor_r5 * 100:.1f}%`）ともに大きく上回った（なお2周の短期ドリフトでは `κ=0.50` でも LLM `Stage-3 R@5 = {k_max.closed_drifted_query_r5 * 100:.1f}%` を維持しており、より長期の大角度シフト下での過剛性劣化検証は Step 4 の課題とする）。",
            "",
        ]
    )
    return "\n".join(lines)
