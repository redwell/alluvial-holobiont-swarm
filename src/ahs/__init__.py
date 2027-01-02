"""Alluvial Holobiont Swarm (AHS) — Self-Evolving Agent Memory & Dynamic RAG Engine."""

from .chunker import MarkdownChunker, TextChunk
from .embeddings import (
    VALID_EMBEDDER_PROVIDERS,
    CallbackEmbedder,
    Embedder,
    FastEmbedEmbedder,
    GeminiEmbedder,
    LocalHashingEmbedder,
    OllamaEmbedder,
    OpenAICompatEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    infer_model_prefixes,
    resolve_embedder,
)
from .index import ExactNumPySporeIndex, SporeIndex
from .llm import (
    CitationResult,
    ExtractiveCitationGenerator,
    GeminiChatGenerator,
    LLMGenerator,
    OpenAIChatGenerator,
)
from .mcp_server import AHSMCPServer
from .memory import (
    DEFAULT_WARN_SIMILAR_THRESHOLD,
    PENDING_TRACE_WARNING_THRESHOLD,
    AgentMemory,
    LivingMemory,
    MemoryHit,
    RecallResult,
)
from .models import CellState, KnowledgeCell, MAX_TAGS_PER_CELL, QueryHopProposal, QueryPulse, QueryTrace
from .pipeline import AHSRAGPipeline, RAGResponse
from .presets import MODE_PROFILES, VALID_MODES, MemoryMode, ModeProfile, resolve_mode_profile
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm

__version__ = "0.13.0"

__all__ = [
    "AHSMCPServer",
    "AHSRAGPipeline",
    "AgentMemory",
    "AlluvialHolobiontSwarm",
    "CallbackEmbedder",
    "CellState",
    "CitationResult",
    "DEFAULT_WARN_SIMILAR_THRESHOLD",
    "Embedder",
    "ExactNumPySporeIndex",
    "ExtractiveCitationGenerator",
    "FastEmbedEmbedder",
    "GeminiChatGenerator",
    "GeminiEmbedder",
    "KnowledgeCell",
    "LLMGenerator",
    "LivingMemory",
    "LocalHashingEmbedder",
    "MAX_TAGS_PER_CELL",
    "MODE_PROFILES",
    "MarkdownChunker",
    "MemoryHit",
    "MemoryMode",
    "ModeProfile",
    "OllamaEmbedder",
    "OpenAIChatGenerator",
    "OpenAICompatEmbedder",
    "OpenAIEmbedder",
    "PENDING_TRACE_WARNING_THRESHOLD",
    "QueryHopProposal",
    "QueryPulse",
    "QueryTrace",
    "RAGResponse",
    "RecallResult",
    "SentenceTransformerEmbedder",
    "SporeIndex",
    "SwarmSnapshotStore",
    "TextChunk",
    "VALID_EMBEDDER_PROVIDERS",
    "VALID_MODES",
    "infer_model_prefixes",
    "resolve_embedder",
    "resolve_mode_profile",
    "__version__",
]
