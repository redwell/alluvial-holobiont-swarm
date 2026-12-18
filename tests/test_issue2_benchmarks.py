"""Regression and reproducibility tests for Issue #2 benchmark suite."""

from __future__ import annotations

from ahs.benchmarks import (
    AHSRetrieverAdapter,
    RecencyWeightedRAG,
    StaticGraphMMRRAG,
    StaticTopKRAG,
    format_markdown_report,
    run_full_benchmark,
)


def test_benchmark_reproducibility_and_ahs_dominance() -> None:
    report_a = run_full_benchmark(seed=2026, dim=64)
    report_b = run_full_benchmark(seed=2026, dim=64)

    by_name_a = {m.model_name: m for m in report_a.models}
    by_name_b = {m.model_name: m for m in report_b.models}
    assert set(by_name_a.keys()) == set(by_name_b.keys())

    for name, m_a in by_name_a.items():
        m_b = by_name_b[name]
        assert m_a.composite_score == m_b.composite_score
        assert m_a.drift_curve == m_b.drift_curve

    ahs = by_name_a[AHSRetrieverAdapter.name]
    static_topk = by_name_a[StaticTopKRAG.name]
    recency = by_name_a[RecencyWeightedRAG.name]
    graph_mmr = by_name_a[StaticGraphMMRRAG.name]

    # Verify AHS achieves strong performance across all 4 conflicting axes simultaneously
    assert ahs.holobiont_coverage >= 0.85
    assert ahs.post_drift_recall >= 0.85
    assert ahs.drift_recovery_queries == 1
    assert ahs.stale_noise_suppression >= 0.95
    assert ahs.superbloom_recall >= 0.95

    # Verify AHS compresses active search pool via sporulation metabolism (< 50% of ingested docs)
    assert ahs.active_pool_ratio < 0.50
    assert static_topk.active_pool_ratio == 1.0

    # Verify AHS outperforms every static/heuristic baseline on overall composite score
    assert ahs.composite_score > static_topk.composite_score
    assert ahs.composite_score > recency.composite_score
    assert ahs.composite_score > graph_mmr.composite_score

    md = format_markdown_report(report_a)
    assert "Alluvial Holobiont Swarm (AHS)" in md
    assert "Core 4-Metric Summary" in md
