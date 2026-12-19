"""Benchmark suite comparing Alluvial Holobiont Swarm against RAG baselines."""

from .baselines import (
    BaseRetriever,
    RecencyWeightedRAG,
    StaticGraphMMRRAG,
    StaticTopKRAG,
)
from .cache import CachedEmbedder
from .datasets import RetrievalDataset, load_beir_scifact, load_jqara
from .real_eval import (
    AHSColdStartAdapter,
    ColdStartModelResult,
    SimilarityProfile,
    Step1DatasetReport,
    evaluate_cold_start_dataset,
    format_step1_markdown,
    mrr_at_k,
    ndcg_at_k,
    profile_similarity_distribution,
    recall_at_k,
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
