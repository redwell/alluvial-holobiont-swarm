"""Alluvial Holobiont Swarm (AHS) — Self-Evolving Agent Memory & Dynamic RAG Engine."""

from .chunker import MarkdownChunker, TextChunk
from .embeddings import (
    CallbackEmbedder,
    Embedder,
    GeminiEmbedder,
    LocalHashingEmbedder,
    OpenAIEmbedder,
)
from .llm import (
    CitationResult,
    ExtractiveCitationGenerator,
    GeminiChatGenerator,
    LLMGenerator,
    OpenAIChatGenerator,
)
from .memory import AgentMemory, LivingMemory, MemoryHit, RecallResult
from .models import CellState, KnowledgeCell, QueryHopProposal, QueryPulse, QueryTrace
from .pipeline import AHSRAGPipeline, RAGResponse
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm

__version__ = "0.4.0"

__all__ = [
    "AHSRAGPipeline",
    "AgentMemory",
    "AlluvialHolobiontSwarm",
    "CallbackEmbedder",
    "CellState",
    "CitationResult",
    "Embedder",
    "ExtractiveCitationGenerator",
    "GeminiChatGenerator",
    "GeminiEmbedder",
    "KnowledgeCell",
    "LLMGenerator",
    "LivingMemory",
    "LocalHashingEmbedder",
    "MarkdownChunker",
    "MemoryHit",
    "OpenAIChatGenerator",
    "OpenAIEmbedder",
    "QueryHopProposal",
    "QueryPulse",
    "QueryTrace",
    "RAGResponse",
    "RecallResult",
    "SwarmSnapshotStore",
    "TextChunk",
    "__version__",
]
