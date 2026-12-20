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
    MultihopTradeoffRow,
    SimilarityProfile,
    Step1DatasetReport,
    capped_recall_at_k,
    evaluate_anisotropic_multihop_tradeoff,
    evaluate_cold_start_dataset,
    format_step1_markdown,
    hit_rate_at_k,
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
    "AHSColdStartAdapter",
    "AHSRetrieverAdapter",
    "BaseRetriever",
    "BenchmarkReport",
    "CachedEmbedder",
    "ColdStartModelResult",
    "ModelMetrics",
    "MultihopTradeoffRow",
    "RecencyWeightedRAG",
    "RetrievalDataset",
    "SimilarityProfile",
    "StaticGraphMMRRAG",
    "StaticTopKRAG",
    "Step1DatasetReport",
    "capped_recall_at_k",
    "evaluate_anisotropic_multihop_tradeoff",
    "evaluate_cold_start_dataset",
    "format_markdown_report",
    "format_step1_markdown",
    "hit_rate_at_k",
    "load_beir_scifact",
    "load_jqara",
    "mrr_at_k",
    "ndcg_at_k",
    "profile_similarity_distribution",
    "recall_at_k",
    "run_full_benchmark",
]
