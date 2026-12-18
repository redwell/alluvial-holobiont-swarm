"""Time-series benchmark scenarios and 4 core metrics for Issue #2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..models import CellState, QueryPulse, Vector, VectorLike, normalize
from ..swarm import AlluvialHolobiontSwarm
from .baselines import (
    BaseRetriever,
    RecencyWeightedRAG,
    StaticGraphMMRRAG,
    StaticTopKRAG,
)


class AHSRetrieverAdapter(BaseRetriever):
    """Wraps AlluvialHolobiontSwarm behind the unified benchmark retriever interface."""

    name = "Alluvial Holobiont Swarm (AHS)"

    def __init__(self, **swarm_kwargs: float | int | bool) -> None:
        defaults: Dict[str, float | int | bool] = {
            "drift_lr": 0.36,
            "gause_repulsion": 0.22,
            "honesty_spring": 0.04,
            "base_metabolism": 0.055,
            "congestion_rent": 0.22,
            "canopy_absorption_threshold": 0.36,
            "germination_threshold": 0.38,
            "max_germinate_per_pulse": 4,
        }
        defaults.update(swarm_kwargs)
        self.swarm = AlluvialHolobiontSwarm(**defaults)  # type: ignore[arg-type]

    def ingest(self, doc_id: str, content: str, vec: VectorLike, timestamp: int = 0) -> None:
        self.swarm.release_document(doc_id, content, vec, initial_energy=0.72)

    def ingest_batch(
        self,
        items: Sequence[Tuple[str, str, VectorLike]],
        timestamp: int = 0,
    ) -> None:
        self.swarm.release_documents_batch(items, initial_energy=0.72)

    def retrieve(self, query_vec: VectorLike, top_k: int = 3, timestamp: int = 0) -> List[str]:
        chain = self.swarm.dispatch_query(QueryPulse(query_vec, budget=1.15), max_hops=top_k)
        return [c.origin_id or c.cell_id for c in chain]

    def step_maintenance(self, timestamp: int = 0, dt: float = 2.2) -> None:
        self.swarm.step_metabolism(dt=dt)
        if timestamp % 10 == 0:
            self.swarm.run_sleep_replay()

    @property
    def active_search_pool_size(self) -> int:
        return sum(1 for c in self.swarm.cells.values() if c.state == CellState.ACTIVE)


@dataclass
class ModelMetrics:
    model_name: str
    # Metric 1: Complementary role coverage ("Concept + Impl + Exception")
    holobiont_coverage: float
    full_holobiont_rate: float
    # Metric 2: Progressive + shock query drift adaptation
    post_drift_recall: float
    drift_recovery_queries: int | None  # Epochs after shock to reach >= 0.85 recall
    # Metric 3: Dynamic revision & noise influx resistance
    stale_noise_suppression: float
    revised_v2_accuracy: float
    # Metric 4: Long-dormant black-swan recovery after 300 steps
    superbloom_recall: float
    # Efficiency metric: fraction of total corpus actively scanned at end of lifecycle
    active_pool_ratio: float
    drift_curve: List[float] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        return 0.25 * (
            self.holobiont_coverage
            + self.post_drift_recall
            + self.stale_noise_suppression
            + self.superbloom_recall
        )


@dataclass
class BenchmarkReport:
    seed: int
    dim: int
    drift_epoch_angles_deg: List[float]
    models: List[ModelMetrics]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _orthonormal_basis(rng: np.random.Generator, dim: int) -> np.ndarray:
    mat = rng.normal(size=(dim, dim)).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    return q.astype(np.float32)


def _make_retrievers() -> List[BaseRetriever]:
    return [
        StaticTopKRAG(),
        RecencyWeightedRAG(recency_weight=0.38, decay_rate=0.020),
        StaticGraphMMRRAG(mmr_lambda=0.68, edge_threshold=0.35, graph_boost=0.14),
        AHSRetrieverAdapter(),
    ]


# ----------------------------------------------------------------------
# Scenario 1: Holobiont Complementary Team Formation under Redundancy
# ----------------------------------------------------------------------


def evaluate_holobiont_coverage(
    retrievers: Sequence[BaseRetriever],
    seed: int = 2026,
    dim: int = 64,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    basis = _orthonormal_basis(rng, dim)
    n_domains = 6

    role_map: Dict[str, Tuple[int, str]] = {}
    corpus: List[Tuple[str, str, Vector]] = []

    for dom in range(n_domains):
        u_concept = basis[dom * 3]
        u_impl = basis[dom * 3 + 1]
        u_exc = basis[dom * 3 + 2]

        # 6 near-duplicate FAQ/summary chunks crowding the dominant "concept" axis
        for dup in range(6):
            noise = 0.015 * rng.normal(size=dim).astype(np.float32)
            doc_id = f"dom{dom}_concept_{dup}"
            corpus.append((doc_id, f"Domain {dom} concept copy {dup}", normalize(u_concept + noise)))
            role_map[doc_id] = (dom, "concept")

        # 1 implementation doc & 1 edge-case exception doc
        impl_id = f"dom{dom}_impl"
        exc_id = f"dom{dom}_exc"
        corpus.append((impl_id, f"Domain {dom} implementation", normalize(0.96 * u_impl + 0.16 * u_concept)))
        corpus.append((exc_id, f"Domain {dom} exception rule", normalize(0.95 * u_exc + 0.18 * u_impl)))
        role_map[impl_id] = (dom, "impl")
        role_map[exc_id] = (dom, "exc")

    for r in retrievers:
        r.ingest_batch(corpus, timestamp=0)

    # Warm-up 3 cycles per domain (simulating routine traffic where AHS forms symbiotic tubes & sheds duplicates)
    for step in range(3):
        for dom in range(n_domains):
            u_concept, u_impl, u_exc = basis[dom * 3], basis[dom * 3 + 1], basis[dom * 3 + 2]
            q = normalize(0.76 * u_concept + 0.50 * u_impl + 0.41 * u_exc + 0.02 * rng.normal(size=dim))
            for r in retrievers:
                r.retrieve(q, top_k=3, timestamp=step + 1)
        for r in retrievers:
            r.step_maintenance(timestamp=(step + 1) * 5)

    # Evaluation queries across all domains (4 trials per domain)
    results: Dict[str, Tuple[float, float]] = {}
    eval_queries: List[Tuple[int, Vector]] = []
    for _ in range(4):
        for dom in range(n_domains):
            u_concept, u_impl, u_exc = basis[dom * 3], basis[dom * 3 + 1], basis[dom * 3 + 2]
            q = normalize(0.76 * u_concept + 0.50 * u_impl + 0.41 * u_exc + 0.02 * rng.normal(size=dim))
            eval_queries.append((dom, q))

    for r in retrievers:
        coverages: List[float] = []
        full_hits = 0
        for dom, q in eval_queries:
            picked = r.retrieve(q, top_k=3, timestamp=20)
            roles = {
                role_map[d_id][1]
                for d_id in picked
                if d_id in role_map and role_map[d_id][0] == dom
            }
            cov = len(roles) / 3.0
            coverages.append(cov)
            if len(roles) == 3:
                full_hits += 1
        results[r.name] = (float(np.mean(coverages)), full_hits / len(eval_queries))

    return results


# ----------------------------------------------------------------------
# Scenario 2: Progressive & Shock Query Drift with Lexical Collision
# ----------------------------------------------------------------------


def evaluate_query_drift(
    retrievers: Sequence[BaseRetriever],
    seed: int = 2027,
    dim: int = 64,
) -> Tuple[List[float], Dict[str, Tuple[float, int | None, List[float]]]]:
    """Simulate terminology drift up to 84 deg in a corpus with competing homonym distractors."""
    rng = np.random.default_rng(seed)
    basis = _orthonormal_basis(rng, dim)
    n_topics = 8

    # Old vocabulary axes: 0..7, New drifted vocabulary axes: 8..15
    corpus: List[Tuple[str, str, Vector]] = []
    for t in range(n_topics):
        corpus.append((f"topic_{t}", f"Foundational doc {t}", basis[t]))

    # 64 distractor docs from other departments that partially share emerging buzzwords (semantic collision ~0.34)
    for t in range(n_topics):
        v_new = basis[n_topics + t]
        for k in range(8):
            ortho_noise = basis[16 + ((t * 8 + k) % 48)]
            jitter = 0.15 * rng.normal(size=dim).astype(np.float32)
            d_vec = normalize(0.35 * v_new + 0.92 * ortho_noise + jitter)
            corpus.append((f"distractor_{t}_{k}", f"Unrelated dept note {t}-{k}", d_vec))

    for r in retrievers:
        r.ingest_batch(corpus, timestamp=0)

    # Gradual drift (0 -> 22 -> 42 -> 60 deg with routine traffic), then sudden terminology shift shock to 82 deg!
    angles_deg = [0.0, 22.0, 42.0, 60.0, 82.0, 82.0, 82.0, 82.0, 82.0, 82.0]
    shock_epoch_idx = 4

    epoch_curves: Dict[str, List[float]] = {r.name: [] for r in retrievers}
    recovery_queries: Dict[str, int | None] = {r.name: None for r in retrievers}

    for ep_idx, deg in enumerate(angles_deg):
        rad = np.deg2rad(deg)
        # 2 queries per topic per epoch (identical query stream fed to all retrievers)
        ep_queries: List[Tuple[int, Vector]] = []
        for _ in range(2):
            for t in range(n_topics):
                v_old = basis[t]
                v_new = basis[n_topics + t]
                q_vec = normalize(
                    np.cos(rad) * v_old
                    + np.sin(rad) * v_new
                    + 0.02 * rng.normal(size=dim).astype(np.float32)
                )
                ep_queries.append((t, q_vec))

        for r in retrievers:
            hits = 0
            for t, q_vec in ep_queries:
                picked = r.retrieve(q_vec, top_k=3, timestamp=ep_idx + 1)
                if f"topic_{t}" in picked:
                    hits += 1
            recall = hits / len(ep_queries)
            epoch_curves[r.name].append(recall)

            if ep_idx >= shock_epoch_idx and recovery_queries[r.name] is None and recall >= 0.85:
                recovery_queries[r.name] = ep_idx - shock_epoch_idx + 1

    out: Dict[str, Tuple[float, int | None, List[float]]] = {}
    for r in retrievers:
        curve = epoch_curves[r.name]
        post_drift_recall = float(np.mean(curve[-3:]))
        out[r.name] = (post_drift_recall, recovery_queries[r.name], curve)

    return angles_deg, out


# ----------------------------------------------------------------------
# Scenario 3: 300-Step Lifecycle (Spec Revision, Noise Influx & Black-Swan Superbloom)
# ----------------------------------------------------------------------


def evaluate_lifecycle_revision_and_superbloom(
    retrievers: Sequence[BaseRetriever],
    seed: int = 2028,
    dim: int = 64,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Run a single 300-step continuous lifecycle testing conflicting demands simultaneously:

    - Replacing deprecated v1 specs with closely related v2 specs (sharing 80% topic vocabulary!)
      so naive Top-K grabs `[v2, v1]` instead of `[v2, complementary_guide]`.
    - Shedding 120 incoming shallow Slack/chat logs that tempt Recency-Weighted RAG.
    - Awakening 300-step-old dormant black-swan incident runbooks via canopy-gap superbloom.
    """
    rng = np.random.default_rng(seed)
    basis = _orthonormal_basis(rng, dim)

    n_daily_topics = 6
    n_legacy_incidents = 4

    initial_docs: List[Tuple[str, str, Vector]] = []
    stale_or_noise_ids: set[str] = set()
    legacy_pair_ids: Dict[int, set[str]] = {k: set() for k in range(n_legacy_incidents)}

    # Precompute v1 and v2 spec vectors: they share the main topic axis (cos 34 deg ~ 0.83 similarity!)
    rev_angle = np.deg2rad(34.0)

    for m in range(n_daily_topics):
        v1_id = f"daily{m}_v1"
        comp_id = f"daily{m}_comp"
        initial_docs.append((v1_id, f"Topic {m} Spec v1 (deprecated)", basis[m]))
        initial_docs.append((comp_id, f"Topic {m} Operations Guide", basis[12 + m]))
        stale_or_noise_ids.add(v1_id)

    for k in range(n_legacy_incidents):
        sym_id = f"legacy{k}_symptom"
        act_id = f"legacy{k}_action"
        u_sym = basis[24 + 2 * k]
        u_act = basis[24 + 2 * k + 1]
        initial_docs.append((sym_id, f"2021 Incident {k} Diagnosis", u_sym))
        initial_docs.append((act_id, f"2021 Incident {k} Recovery Command", normalize(0.92 * u_act + 0.22 * u_sym)))
        legacy_pair_ids[k] = {sym_id, act_id}

    total_ingested = len(initial_docs)
    for r in retrievers:
        r.ingest_batch(initial_docs, timestamp=0)

    noise_counter = 0
    for t in range(1, 301):
        # At t = 120: Release v2 revised specs!
        if t == 120:
            v2_batch: List[Tuple[str, str, Vector]] = []
            for m in range(n_daily_topics):
                v2_vec = normalize(np.cos(rev_angle) * basis[m] + np.sin(rev_angle) * basis[6 + m])
                v2_batch.append((f"daily{m}_v2", f"Topic {m} Spec v2 (current)", v2_vec))
            total_ingested += len(v2_batch)
            for r in retrievers:
                r.ingest_batch(v2_batch, timestamp=t)

        # From t = 125..297: Continuous influx of ephemeral incident/chat chatter right up to t=300
        if 125 <= t <= 297 and t % 4 == 1:
            noise_batch: List[Tuple[str, str, Vector]] = []
            for _ in range(3):
                # Casual chat mentioning a daily or legacy keyword without real substance (~0.52 cosine overlap)
                anchor_axis = basis[int(rng.integers(0, 32))]
                ortho_bg = basis[32 + int(rng.integers(0, 32))]
                jitter = 0.16 * rng.normal(size=dim).astype(np.float32)
                n_vec = normalize(0.50 * anchor_axis + 0.86 * ortho_bg + jitter)
                n_id = f"ephemeral_noise_{noise_counter}"
                noise_counter += 1
                noise_batch.append((n_id, "Ephemeral Slack chatter", n_vec))
                stale_or_noise_ids.add(n_id)
            total_ingested += len(noise_batch)
            for r in retrievers:
                r.ingest_batch(noise_batch, timestamp=t)

        # Routine daily queries (3 queries per step across daily business topics, ZERO on legacy incidents)
        for _ in range(3):
            m = int(rng.integers(0, n_daily_topics))
            if t < 120:
                spec_vec = basis[m]
            else:
                spec_vec = np.cos(rev_angle) * basis[m] + np.sin(rev_angle) * basis[6 + m]
            # Notice primary spec weight (0.84) > secondary guide weight (0.54):
            # Since v1 · spec_vec = cos(34°) = 0.83, naive Top-2 similarity ranks v1 (0.70) ABOVE comp_guide (0.54)!
            q_daily = normalize(0.84 * spec_vec + 0.54 * basis[12 + m] + 0.02 * rng.normal(size=dim))
            for r in retrievers:
                r.retrieve(q_daily, top_k=2, timestamp=t)

        # Periodic swarm metabolism & sleep every 5 steps
        if t % 5 == 0:
            for r in retrievers:
                r.step_maintenance(timestamp=t)

    # ------------------------------------------------------------------
    # Evaluation at t = 300
    # ------------------------------------------------------------------
    daily_eval_queries: List[Tuple[int, Vector]] = []
    for _ in range(4):
        for m in range(n_daily_topics):
            spec_vec = np.cos(rev_angle) * basis[m] + np.sin(rev_angle) * basis[6 + m]
            q = normalize(0.84 * spec_vec + 0.54 * basis[12 + m] + 0.02 * rng.normal(size=dim))
            daily_eval_queries.append((m, q))

    black_swan_queries: List[Tuple[int, Vector]] = []
    for k in range(n_legacy_incidents):
        u_sym = basis[24 + 2 * k]
        u_act = basis[24 + 2 * k + 1]
        q_crisis = normalize(0.76 * u_sym + 0.65 * u_act + 0.02 * rng.normal(size=dim))
        black_swan_queries.append((k, q_crisis))

    metrics_out: Dict[str, Tuple[float, float, float, float]] = {}
    for r in retrievers:
        active_ratio = r.active_search_pool_size / max(1, total_ingested)

        clean_slots = 0
        total_slots = 0
        v2_and_guide_hits = 0
        for m, q in daily_eval_queries:
            picked = r.retrieve(q, top_k=2, timestamp=300)
            for doc_id in picked:
                total_slots += 1
                if doc_id not in stale_or_noise_ids:
                    clean_slots += 1
            if f"daily{m}_v2" in picked and f"daily{m}_comp" in picked:
                v2_and_guide_hits += 1

        suppression_rate = clean_slots / max(1, total_slots)
        v2_accuracy = v2_and_guide_hits / len(daily_eval_queries)

        legacy_found = 0
        legacy_total = 0
        for k, q_crisis in black_swan_queries:
            picked = r.retrieve(q_crisis, top_k=2, timestamp=300)
            target_set = legacy_pair_ids[k]
            legacy_found += len(target_set.intersection(picked))
            legacy_total += len(target_set)

        superbloom_recall = legacy_found / max(1, legacy_total)
        metrics_out[r.name] = (suppression_rate, v2_accuracy, superbloom_recall, active_ratio)

    return metrics_out


# ----------------------------------------------------------------------
# Full Suite Runner & Report Formatter
# ----------------------------------------------------------------------


def run_full_benchmark(seed: int = 2026, dim: int = 64) -> BenchmarkReport:
    r_s1 = _make_retrievers()
    s1 = evaluate_holobiont_coverage(r_s1, seed=seed, dim=dim)

    r_s2 = _make_retrievers()
    angles, s2 = evaluate_query_drift(r_s2, seed=seed + 1, dim=dim)

    r_s3 = _make_retrievers()
    s3 = evaluate_lifecycle_revision_and_superbloom(r_s3, seed=seed + 2, dim=dim)

    model_metrics: List[ModelMetrics] = []
    for r in r_s1:
        name = r.name
        holo_cov, full_holo = s1[name]
        drift_rec, rec_q, curve = s2[name]
        supp, v2_acc, bloom, pool_ratio = s3[name]
        model_metrics.append(
            ModelMetrics(
                model_name=name,
                holobiont_coverage=holo_cov,
                full_holobiont_rate=full_holo,
                post_drift_recall=drift_rec,
                drift_recovery_queries=rec_q,
                stale_noise_suppression=supp,
                revised_v2_accuracy=v2_acc,
                superbloom_recall=bloom,
                active_pool_ratio=pool_ratio,
                drift_curve=curve,
            )
        )

    return BenchmarkReport(
        seed=seed,
        dim=dim,
        drift_epoch_angles_deg=angles,
        models=model_metrics,
    )


def format_markdown_report(report: BenchmarkReport) -> str:
    lines: List[str] = [
        "# Query-Drift & Dynamic Document Influx Benchmark Report",
        "",
        f"- **Embedding Dimension**: `{report.dim}` | **Base Seed**: `{report.seed}`",
        "- **Evaluated Scenarios**:",
        "  1. **Holobiont Complementary Team Formation** (6 redundant concept copies vs `Concept + Impl + Exception` assembly)",
        "  2. **Progressive & Shock Query Drift** (terminology shifts up to `82°` amidst 64 competing homonym distractors)",
        "  3. **300-Step Dynamic Lifecycle** (`v1 -> v2` spec revision with 83% lexical overlap + `132` ephemeral Slack noise logs + `300`-step dormant Black-Swan crisis)",
        "",
        "## 1. Core 4-Metric Summary",
        "",
        "| Retriever Model | ① Holobiont Coverage (Full 3/3) | ② Post-Drift Recall@3 (Recovery) | ③ Stale & Noise Suppression (v2+Guide) | ④ Superbloom Recall (t=300) | Composite Score | Active Search Pool |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in report.models:
        rec_str = f"{m.drift_recovery_queries} ep" if m.drift_recovery_queries is not None else "Unrecovered"
        is_ahs = "AHS" in m.model_name
        prefix = "**" if is_ahs else ""
        lines.append(
            f"| {prefix}{m.model_name}{prefix} "
            f"| {prefix}{m.holobiont_coverage * 100:.1f}%{prefix} ({m.full_holobiont_rate * 100:.0f}%) "
            f"| {prefix}{m.post_drift_recall * 100:.1f}%{prefix} ({rec_str}) "
            f"| {prefix}{m.stale_noise_suppression * 100:.1f}%{prefix} ({m.revised_v2_accuracy * 100:.0f}%) "
            f"| {prefix}{m.superbloom_recall * 100:.1f}%{prefix} "
            f"| {prefix}{m.composite_score * 100:.1f}%{prefix} "
            f"| {m.active_pool_ratio * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Query-Drift Recall Trajectory by Epoch",
            "",
            "| Epoch (Drift Angle) | " + " | ".join(m.model_name for m in report.models) + " |",
            "| :--- | " + " | ".join(":---:" for _ in report.models) + " |",
        ]
    )

    for ep_idx, angle in enumerate(report.drift_epoch_angles_deg):
        tag = " *(Shock)*" if ep_idx == 4 else ""
        vals = " | ".join(f"{m.drift_curve[ep_idx] * 100:.1f}%" for m in report.models)
        lines.append(f"| Ep {ep_idx + 1:02d} (`{angle:.0f}°`){tag} | {vals} |")

    return "\n".join(lines) + "\n"
