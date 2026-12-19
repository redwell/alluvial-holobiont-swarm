"""Tests for Bench Step 1/4: Embedding disk cache, IR metrics, and anisotropic cold-start parity."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from ahs.benchmarks import (
    CachedEmbedder,
    RetrievalDataset,
    evaluate_cold_start_dataset,
    format_step1_markdown,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from ahs.embeddings import CallbackEmbedder, LocalHashingEmbedder


def test_cached_embedder_persists_and_avoids_duplicate_api_calls(tmp_path: Path) -> None:
    call_count = 0
    inner_hash = LocalHashingEmbedder(dim=32)

    def counting_fn(texts: Sequence[str]) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return inner_hash.embed_texts(texts)

    inner = CallbackEmbedder(dim=32, fn=counting_fn)
    cache_file = tmp_path / "emb_cache.npz"

    c1 = CachedEmbedder(inner, cache_file, batch_size=2)
    v1 = c1.embed_texts(["alpha", "beta", "gamma", "alpha"])  # 3 unique texts -> 2 batches
    assert v1.shape == (4, 32)
    assert c1.api_calls == 2
    assert call_count == 2
    assert cache_file.exists()

    # Second instance loaded from disk must produce identical vectors with ZERO API calls
    c2 = CachedEmbedder(inner, cache_file, batch_size=2)
    v2 = c2.embed_texts(["alpha", "beta", "gamma", "alpha"])
    np.testing.assert_allclose(v1, v2, atol=1e-6)
    assert c2.api_calls == 0
    assert c2.cache_hits == 4
    assert c2.cache_misses == 0
    assert call_count == 2

    # Adding 1 new text triggers exactly 1 incremental API call for only the unseen text
    v3 = c2.embed_texts(["beta", "delta"])
    assert v3.shape == (2, 32)
    assert c2.api_calls == 1
    assert call_count == 3


def test_ir_metrics_math() -> None:
    qrels = {"d1": 1, "d3": 2}
    retrieved = ["d2", "d3", "d1", "d4"]

    assert recall_at_k(retrieved, qrels, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, qrels, 3) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, qrels, 5) == pytest.approx(0.5)
    assert 0.5 < ndcg_at_k(retrieved, qrels, 3) < 1.0
    assert ndcg_at_k(["d3", "d1"], qrels, 2) == pytest.approx(1.0)


def test_anchor_preserving_refraction_recovers_cold_start_recall_in_anisotropic_space() -> None:
    """In narrow anisotropic cones (like dense neural embeddings), anchor-preserving refraction prevents early cutoff."""
    rng = np.random.default_rng(7)
    dim = 64
    cone_axis = np.zeros(dim, dtype=np.float32)
    cone_axis[0] = 1.0

    # Build an anisotropic synthetic corpus where all docs share strong common cone component (~0.55)
    vec_map: dict[str, np.ndarray] = {}
    corpus: dict[str, str] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}

    for q_idx in range(6):
        topic = np.zeros(dim, dtype=np.float32)
        topic[1 + q_idx] = 1.0
        q_text = f"query_{q_idx}"
        queries[f"q{q_idx}"] = q_text
        vec_map[q_text] = 0.60 * cone_axis + 0.80 * topic
        qrels[f"q{q_idx}"] = {}

        # 4 closely-related positive docs per query in the anisotropic cone
        for p_idx in range(4):
            d_id = f"pos_{q_idx}_{p_idx}"
            d_text = f"doc_{d_id}"
            jitter = 0.08 * rng.normal(size=dim).astype(np.float32)
            corpus[d_id] = d_text
            vec_map[d_text] = 0.60 * cone_axis + 0.78 * topic + jitter
            qrels[f"q{q_idx}"][d_id] = 1

    for n_idx in range(40):
        d_id = f"neg_{n_idx}"
        d_text = f"doc_{d_id}"
        bg = np.zeros(dim, dtype=np.float32)
        bg[10 + (n_idx % 50)] = 1.0
        corpus[d_id] = d_text
        vec_map[d_text] = 0.65 * cone_axis + 0.75 * bg

    dataset = RetrievalDataset(name="AnisotropicTest", language="en", corpus=corpus, queries=queries, qrels=qrels)
    embedder = CallbackEmbedder(dim=dim, fn=lambda texts: np.vstack([vec_map[t] for t in texts]))

    report = evaluate_cold_start_dataset(dataset, embedder)
    by_name = {r.model_name: r for r in report.results}

    default_ahs = next(v for k, v in by_name.items() if "Default" in k)
    parity_ahs = next(v for k, v in by_name.items() if "Parity" in k)
    static_topk = by_name["Static Top-K Vector RAG"]

    # Anchor-preserving calibration must substantially lift Recall & nDCG and match Static Top-K parity
    assert parity_ahs.recall_at_5 > default_ahs.recall_at_5 + 0.15
    assert parity_ahs.recall_at_10 > default_ahs.recall_at_10 + 0.10
    assert parity_ahs.ndcg_at_10 > default_ahs.ndcg_at_10 + 0.10
    assert parity_ahs.recall_at_5 >= static_topk.recall_at_5 - 0.05

    md = format_step1_markdown([report], cache_stats={"hits": 10, "misses": 0, "api_calls": 0})
    assert "AnisotropicTest" in md
    assert "api_batches=`0`" in md
