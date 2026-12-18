"""Benchmark suite comparing Alluvial Holobiont Swarm against RAG baselines."""

from .baselines import (
    BaseRetriever,
    RecencyWeightedRAG,
    StaticGraphMMRRAG,
    StaticTopKRAG,
)
from .suite import (
    AHSRetrieverAdapter,
    BenchmarkReport,
    ModelMetrics,
    format_markdown_report,
    run_full_benchmark,
)

__all__ = [
    "AHSRetrieverAdapter",
    "BaseRetriever",
    "BenchmarkReport",
    "ModelMetrics",
    "RecencyWeightedRAG",
    "StaticGraphMMRRAG",
    "StaticTopKRAG",
    "format_markdown_report",
    "run_full_benchmark",
]
