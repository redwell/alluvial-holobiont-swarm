"""50,000-query endurance, O(1) SoA speedup (isotropic + anisotropic cone), and mode benchmark (v0.5.0).

Zero external API keys required; runs purely on CPU with NumPy.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from ahs import AlluvialHolobiontSwarm, CellState, ExactNumPySporeIndex, MODE_PROFILES, QueryPulse
from ahs.models import normalize


def _make_clustered_corpus(
    n_docs: int,
    n_topics: int,
    dim: int,
    *,
    anisotropic: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    topic_centers = rng.normal(size=(n_topics, dim)).astype(np.float32)
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)
    if anisotropic:
        cone_axis = normalize(rng.normal(size=dim).astype(np.float32))
        topic_centers = 0.65 * cone_axis[np.newaxis, :] + 0.76 * topic_centers
        topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)
    doc_topics = rng.integers(0, n_topics, size=n_docs)
    noise = rng.normal(scale=0.14, size=(n_docs, dim)).astype(np.float32)
    docs = topic_centers[doc_topics] + noise
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    return topic_centers, doc_topics, docs


def bench_50k_zipf_endurance(n_docs: int = 2000, n_queries: int = 50_000, dim: int = 256) -> Dict[str, object]:
    """Run 50,000 consecutive Zipf-distributed queries + settlement + periodic sleep."""
    n_topics = 100
    topic_centers, doc_topics, docs = _make_clustered_corpus(
        n_docs, n_topics, dim, anisotropic=True, seed=42
    )
    rng = np.random.default_rng(123)

    ranks = np.arange(1, n_topics + 1, dtype=np.float64)
    probs = 1.0 / (ranks ** 1.25)
    probs /= probs.sum()

    wiki_cfg = dict(MODE_PROFILES["wiki"].swarm_overrides)
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.28,
        germination_threshold=0.44,
        residual_damping=0.35,
        budget_decay=0.90,
        cone_preserving=True,
        spore_index=ExactNumPySporeIndex(),
        **wiki_cfg,
    )
    sw.release_documents_batch([(f"d{i}", f"topic {doc_topics[i]} doc {i}", docs[i]) for i in range(n_docs)])
    sw._ensure_cache()

    for _ in range(40):
        sw.step_metabolism(dt=1.0)

    q_topics = rng.choice(n_topics, size=n_queries, p=probs)
    q_noise = rng.normal(scale=0.06, size=(n_queries, dim)).astype(np.float32)
    queries = topic_centers[q_topics] + q_noise
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    recall_ms: List[float] = []
    e2e_ms: List[float] = []
    germinations = 0
    spore_scans = 0
    t_start = time.perf_counter()

    for i in range(n_queries):
        t0 = time.perf_counter()
        tr = sw.propose_chain(QueryPulse(queries[i]), max_hops=3)
        t_rec = time.perf_counter()
        recall_ms.append((t_rec - t0) * 1000.0)
        spore_scans += tr.spore_bank_scans
        if tr.proposals:
            germinations += sum(1 for p in tr.proposals if p.germinated_from_spore)
            gt_topic = f"topic {q_topics[i]} "
            weights = {
                p.cell.cell_id: (1.0 if p.cell.content.startswith(gt_topic) else 0.0)
                for p in tr.proposals
            }
            sw.settle_feedback(
                tr,
                adoption_weights=weights,
                rejection_penalty=MODE_PROFILES["wiki"].default_rejection_penalty,
            )
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

        if (i + 1) % 2500 == 0:
            sw.step_metabolism(dt=1.0)
            sw.run_sleep_replay()

    total_sec = time.perf_counter() - t_start
    rec_arr = np.asarray(recall_ms, dtype=np.float64)
    e2e_arr = np.asarray(e2e_ms, dtype=np.float64)
    active_count = sum(1 for c in sw.cells.values() if c.state == CellState.ACTIVE)
    spore_count = sum(1 for c in sw.cells.values() if c.state == CellState.SPORE)

    return {
        "n_docs": n_docs,
        "n_queries": n_queries,
        "dim": dim,
        "anisotropic_cone": sw._active_cone_axis is not None,
        "total_wall_sec": round(total_sec, 3),
        "qps_end_to_end": round(n_queries / total_sec, 1),
        "recall_p50_ms": round(float(np.percentile(rec_arr, 50)), 4),
        "recall_p99_ms": round(float(np.percentile(rec_arr, 99)), 4),
        "e2e_p50_ms": round(float(np.percentile(e2e_arr, 50)), 4),
        "e2e_p99_ms": round(float(np.percentile(e2e_arr, 99)), 4),
        "cache_rebuilds": sw._cache_rebuilds,
        "total_cells": len(sw.cells),
        "active_cells": active_count,
        "dormant_spores": spore_count,
        "compression_pct": round(100.0 * spore_count / max(1, len(sw.cells)), 2),
        "germinations": germinations,
        "spore_bank_scans": spore_scans,
    }


def bench_long_tail_soa_speedup(
    n_docs: int = 5000,
    n_events: int = 400,
    dim: int = 512,
    *,
    anisotropic: bool = True,
) -> Dict[str, object]:
    """Compare O(1) incremental SoA vs v0.4 full np.vstack rebuild on long-tail germinations."""
    rng = np.random.default_rng(77)
    vecs = rng.normal(size=(n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    if anisotropic:
        cone = normalize(rng.normal(size=dim).astype(np.float32))
        vecs = 0.65 * cone[np.newaxis, :] + 0.76 * vecs
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # 1. Incremental O(1) SoA (v0.5.0)
    sw_inc = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.35,
        cone_preserving=True,
    )
    sw_inc.release_documents_batch([(f"d{i}", f"doc {i}", vecs[i]) for i in range(n_docs)])
    sw_inc._ensure_cache()
    for i in range(250, n_docs):
        sw_inc._sporulate_cell(sw_inc.cells[f"d{i}"])
    sw_inc._ensure_cache()
    rebuilds_before = sw_inc._cache_rebuilds

    inc_ids: List[str] = []
    t0 = time.perf_counter()
    for k in range(n_events):
        idx = 250 + (k * 7) % (n_docs - 250)
        tr = sw_inc.propose_chain(QueryPulse(vecs[idx]), max_hops=1)
        inc_ids.append(tr.proposals[0].cell.cell_id if tr.proposals else "")
        if tr.proposals:
            sw_inc.settle_feedback(tr, adoption_weights={tr.proposals[0].cell.cell_id: 0.0})
    inc_sec = time.perf_counter() - t0
    inc_rebuilds = sw_inc._cache_rebuilds - rebuilds_before

    # 2. Simulated v0.4.0 full _cache_dirty = True rebuild on every germination/sporulation
    sw_old = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.35,
        cone_preserving=True,
    )
    sw_old.release_documents_batch([(f"d{i}", f"doc {i}", vecs[i]) for i in range(n_docs)])
    sw_old._ensure_cache()
    for i in range(250, n_docs):
        sw_old._sporulate_cell(sw_old.cells[f"d{i}"])
    sw_old._ensure_cache()

    old_ids: List[str] = []
    t1 = time.perf_counter()
    for k in range(n_events):
        idx = 250 + (k * 7) % (n_docs - 250)
        tr = sw_old.propose_chain(QueryPulse(vecs[idx]), max_hops=1)
        old_ids.append(tr.proposals[0].cell.cell_id if tr.proposals else "")
        sw_old._cache_dirty = True
        sw_old._ensure_cache()
        if tr.proposals:
            sw_old.settle_feedback(tr, adoption_weights={tr.proposals[0].cell.cell_id: 0.0})
            sw_old._cache_dirty = True
            sw_old._ensure_cache()
    old_sec = time.perf_counter() - t1

    assert inc_ids == old_ids, "Incremental SoA must return identical retrieval decisions to full rebuild"

    return {
        "n_docs": n_docs,
        "dim": dim,
        "anisotropic_cone": anisotropic,
        "n_long_tail_events": n_events,
        "v05_incremental_sec": round(inc_sec, 4),
        "v04_full_rebuild_sec": round(old_sec, 4),
        "speedup_x": round(old_sec / max(1e-9, inc_sec), 2),
        "v05_extra_cache_rebuilds": inc_rebuilds,
        "exact_decision_parity": inc_ids == old_ids,
    }


def bench_rare_doc_amnesty_across_modes(dim: int = 128) -> Dict[str, object]:
    """Compare real MODE_PROFILES ('agent', 'wiki', 'strict') on rare-doc amnesty & spam blocking."""
    rng = np.random.default_rng(314)
    n_rare = 20
    n_spam = 20
    rare_vecs = [normalize(rng.normal(size=dim).astype(np.float32)) for _ in range(n_rare)]
    spam_vecs = [normalize(rng.normal(size=dim).astype(np.float32)) for _ in range(n_spam)]
    spam_bait = [
        normalize(0.45 * v + 0.89 * normalize(rng.normal(size=dim).astype(np.float32)))
        for v in spam_vecs
    ]

    out: Dict[str, object] = {}
    for name, profile in MODE_PROFILES.items():
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=0.20,
            germination_threshold=0.25,
            spore_index=ExactNumPySporeIndex(),
            **dict(profile.swarm_overrides),
        )
        for i, v in enumerate(rare_vecs):
            c = sw.release_document(f"rare_{i}", f"rare doc {i}", v)
            c.rejection_count = 2
            sw._sporulate_cell(c)
        for i, v in enumerate(spam_vecs):
            c = sw.release_document(f"spam_{i}", f"spam doc {i}", v)
            c.rejection_count = 2
            sw._sporulate_cell(c)

        for _ in range(12):
            sw.step_metabolism(dt=1.0)

        rare_recovered = 0
        for i, v in enumerate(rare_vecs):
            tr = sw.propose_chain(QueryPulse(v), max_hops=1, read_only=True)
            if any(c.cell_id == f"rare_{i}" for c in tr.cells):
                rare_recovered += 1

        spam_blocked = 0
        for i, q in enumerate(spam_bait):
            tr = sw.propose_chain(QueryPulse(q), max_hops=1, read_only=True)
            if not any(c.cell_id == f"spam_{i}" for c in tr.cells):
                spam_blocked += 1

        out[name] = {
            "rare_recovery_pct": round(100.0 * rare_recovered / n_rare, 1),
            "spam_blocked_pct": round(100.0 * spam_blocked / n_spam, 1),
        }
    return out


def main() -> None:
    print("Running 50,000-query Zipf endurance benchmark (anisotropic cone + wiki mode + SporeIndex)...")
    r_50k = bench_50k_zipf_endurance()
    print(json.dumps(r_50k, indent=2))

    print("\nRunning long-tail O(1) SoA vs v0.4 full rebuild benchmark (anisotropic cone, 5,000 docs)...")
    r_soa = bench_long_tail_soa_speedup()
    print(json.dumps(r_soa, indent=2))

    print("\nRunning rare-doc amnesty & spam blocking mode comparison (real MODE_PROFILES)...")
    r_modes = bench_rare_doc_amnesty_across_modes()
    print(json.dumps(r_modes, indent=2))

    out_path = Path("docs/v05_scale_and_modes_benchmark.json")
    out_path.write_text(
        json.dumps(
            {
                "zipf_50k_endurance": r_50k,
                "long_tail_soa_speedup": r_soa,
                "mode_amnesty_comparison": r_modes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
