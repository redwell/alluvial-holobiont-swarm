"""Comprehensive tests for Bench Step 1/4 review fixes (cache safety, loaders, metrics, Cone-Tangent GS)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Sequence
import urllib.error

import numpy as np
import pytest

from ahs import AHSRAGPipeline, OpenAIEmbedder
from ahs.benchmarks import (
    CachedEmbedder,
    RetrievalDataset,
    capped_recall_at_k,
    evaluate_anisotropic_multihop_tradeoff,
    evaluate_cold_start_dataset,
    format_step1_markdown,
    hit_rate_at_k,
    load_beir_scifact,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from ahs.benchmarks.datasets import _parse_jqara_rows
from ahs.embeddings import CallbackEmbedder, LocalHashingEmbedder


def test_cached_embedder_persists_model_id_and_blocks_cross_model_contamination(tmp_path: Path) -> None:
    call_count = 0
    inner_hash = LocalHashingEmbedder(dim=32)

    def counting_fn(texts: Sequence[str]) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return inner_hash.embed_texts(texts)

    inner = CallbackEmbedder(dim=32, fn=counting_fn)
    inner.model = "embed-model-v1"  # type: ignore[attr-defined]
    cache_file = tmp_path / "emb_cache.npz"

    c1 = CachedEmbedder(inner, cache_file, batch_size=2)
    # 3 unique texts + 1 duplicate inside the same call
    v1 = c1.embed_texts(["alpha", "beta", "gamma", "alpha"])
    assert v1.shape == (4, 32)
    assert c1.api_calls == 2
    assert c1.cache_misses == 3
    assert c1.cache_hits == 1

    # Second instance with same model hits disk with ZERO API calls
    c2 = CachedEmbedder(inner, cache_file, batch_size=2)
    v2 = c2.embed_texts(["alpha", "beta", "gamma", "alpha"])
    np.testing.assert_allclose(v1, v2, atol=1e-6)
    assert c2.api_calls == 0
    assert c2.cache_hits == 4
    assert c2.cache_misses == 0

    # Same dimension (32) but DIFFERENT model name must fail fast to prevent silent vector-space corruption
    other_model = CallbackEmbedder(dim=32, fn=counting_fn)
    other_model.model = "embed-model-v2"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="Cache model mismatch"):
        CachedEmbedder(other_model, cache_file)


def test_cached_embedder_flushes_partial_batches_and_fails_fast_on_400(tmp_path: Path) -> None:
    inner_hash = LocalHashingEmbedder(dim=16)
    attempts = 0

    def flaky_fn(texts: Sequence[str]) -> np.ndarray:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return inner_hash.embed_texts(texts)
        raise urllib.error.HTTPError(
            url="https://api.example/embed",
            code=400,
            msg="Bad Request",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": "token limit exceeded"}'),
        )

    inner = CallbackEmbedder(dim=16, fn=flaky_fn)
    cache_file = tmp_path / "partial.npz"
    cached = CachedEmbedder(inner, cache_file, batch_size=2, max_retries=3)

    with pytest.raises(RuntimeError, match="HTTP 400.*token limit exceeded"):
        cached.embed_texts(["doc1", "doc2", "doc3", "doc4"])

    # HTTP 400 must fail fast without retrying (only 2 total calls: batch 1 ok, batch 2 immediate 400)
    assert attempts == 2
    # Batch 1 paid vectors must be flushed to disk via try...finally
    assert cache_file.exists()
    reloaded = CachedEmbedder(CallbackEmbedder(dim=16, fn=inner_hash.embed_texts), cache_file)
    reloaded.embed_texts(["doc1", "doc2"])
    assert reloaded.api_calls == 0
    assert reloaded.cache_hits == 2


def test_ir_metrics_handle_zero_labels_and_duplicate_retrieved_ids() -> None:
    qrels = {"d1": 1, "d2": 0, "d3": 2, "d4": 0}
    # Duplicated positive d3 should NOT inflate recall or DCG
    retrieved = ["d3", "d3", "d2", "d1", "d4"]

    assert recall_at_k(retrieved, qrels, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, qrels, 3) == pytest.approx(1.0)
    assert capped_recall_at_k(retrieved, qrels, 1) == pytest.approx(1.0)
    assert hit_rate_at_k(["d2", "d4"], qrels, 2) == pytest.approx(0.0)
    assert hit_rate_at_k(retrieved, qrels, 2) == pytest.approx(1.0)
    assert mrr_at_k(["d2", "d3", "d3"], qrels, 3) == pytest.approx(0.5)
    assert ndcg_at_k(["d3", "d1"], qrels, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["d3", "d3"], qrels, 2) < 1.0


def test_dataset_loaders_local_fixtures_scifact_and_jqara_boundary_truncation(tmp_path: Path) -> None:
    # 1. Local SciFact fixture supporting train/test splits and full/subsampled corpus
    sf_dir = tmp_path / "scifact"
    (sf_dir / "qrels").mkdir(parents=True)
    (sf_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"_id": f"d{i}", "title": f"T{i}", "text": f"Body {i}"}) for i in range(6)) + "\n",
        encoding="utf-8",
    )
    (sf_dir / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "Train query"}) + "\n"
        + json.dumps({"_id": "q2", "text": "Test query"}) + "\n",
        encoding="utf-8",
    )
    (sf_dir / "qrels" / "train.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td0\t1\n", encoding="utf-8")
    (sf_dir / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq2\td1\t1\n", encoding="utf-8")

    train_ds = load_beir_scifact(tmp_path, split="train", max_queries=None, max_docs=None)
    test_ds = load_beir_scifact(tmp_path, split="test", max_queries=None, max_docs=3)
    assert len(train_ds.corpus) == 6 and list(train_ds.queries.keys()) == ["q1"]
    assert len(test_ds.corpus) == 3 and "d1" in test_ds.corpus and list(test_ds.queries.keys()) == ["q2"]

    # 2. JQaRA parser must discard a truncated trailing query even if its partial prefix contains label=1!
    rows = [
        {"q_id": "qA", "passage_row_id": "p1", "title": "A1", "text": "pos", "question": "QA?", "label": 1},
        {"q_id": "qA", "passage_row_id": "p2", "title": "A2", "text": "neg", "question": "QA?", "label": 0},
        # Trailing incomplete query qB cut off mid-stream
        {"q_id": "qB", "passage_row_id": "p3", "title": "B1", "text": "pos", "question": "QB?", "label": 1},
    ]
    parsed_incomplete = _parse_jqara_rows(rows, split="test", max_queries=5, is_complete=False)
    assert list(parsed_incomplete.queries.keys()) == ["qA"]
    assert parsed_incomplete.candidate_pools["qA"] == ["p1", "p2"]


def test_cone_preserving_tangent_gs_achieves_both_single_hop_parity_and_multihop_100pct() -> None:
    """Verify Cone-Preserving Tangent GS resolves anisotropic early cutoff WITHOUT sacrificing 3-role multi-hop."""
    rng = np.random.default_rng(7)
    dim = 64
    cone_axis = np.zeros(dim, dtype=np.float32)
    cone_axis[0] = 1.0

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

    # Unsupervised calibration (no qrels leakage!) must place germination_threshold >= bg_p99
    report = evaluate_cold_start_dataset(dataset, embedder, calibration_dataset=None)
    assert report.similarity_profile.recommended_germination_threshold >= report.similarity_profile.random_neg_p99
    assert "Unsupervised" in report.similarity_profile.calibration_source

    by_name = {r.model_name: r for r in report.results}
    legacy = next(v for k, v in by_name.items() if "Legacy Default" in k)
    cone_gs = next(v for k, v in by_name.items() if "γ=0.50" in k)
    static_topk = by_name["Static Top-K Vector RAG"]

    assert cone_gs.recall_at_10 > legacy.recall_at_10 + 0.10
    assert cone_gs.recall_at_5 >= static_topk.recall_at_5 - 0.05

    # Part 2: Anisotropic multi-hop 3-role assembly tradeoff verification
    tradeoff = evaluate_anisotropic_multihop_tradeoff(cone_weight=0.55)
    by_cfg = {row.config_name: row for row in tradeoff}
    old_blend = by_cfg["Old Linear Blend (cone=Off, ρ=0.15)"]
    cone_050 = by_cfg["Cone-Tangent GS (cone=On, γ=0.50)"]

    assert old_blend.full_team_rate == 0.0
    assert cone_050.full_team_rate == 1.0
    assert cone_050.role_coverage_at_3 == pytest.approx(1.0)

    md = format_step1_markdown([report], multihop_rows=tradeoff, cache_stats={"hits": 10, "misses": 0, "api_calls": 0})
    assert "Cone-Tangent GS" in md
    assert "api_batches=`0`" in md


def test_ahs_rag_pipeline_auto_selects_dense_calibrated_profile_for_openai(tmp_path: Path) -> None:
    oa = OpenAIEmbedder(dim=1536, api_key="sk-dummy")
    wrapped = CachedEmbedder(oa, tmp_path / "oa.npz")
    pipe = AHSRAGPipeline(embedder=wrapped)

    assert pipe.swarm.cone_preserving is True
    assert pipe.swarm.canopy_absorption_threshold >= 0.25
    assert pipe.swarm.germination_threshold >= 0.42
    assert pipe.swarm.residual_damping == pytest.approx(0.35)
    assert pipe.swarm.budget_decay == pytest.approx(0.90)
