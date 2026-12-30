"""Alluvial Holobiont Swarm (AHS) — Self-Evolving Agent Memory & Dynamic RAG Engine."""

from .chunker import MarkdownChunker, TextChunk
from .embeddings import (
    CallbackEmbedder,
    Embedder,
    GeminiEmbedder,
    LocalHashingEmbedder,
    OpenAIEmbedder,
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
from .memory import AgentMemory, LivingMemory, MemoryHit, RecallResult
from .models import CellState, KnowledgeCell, QueryHopProposal, QueryPulse, QueryTrace
from .pipeline import AHSRAGPipeline, RAGResponse
from .presets import MODE_PROFILES, VALID_MODES, MemoryMode, ModeProfile, resolve_mode_profile
from .storage import SwarmSnapshotStore
from .swarm import AlluvialHolobiontSwarm

__version__ = "0.6.0"

__all__ = [
    "AHSMCPServer",
    "AHSRAGPipeline",
    "AgentMemory",
    "AlluvialHolobiontSwarm",
    "CallbackEmbedder",
    "CellState",
    "CitationResult",
    "Embedder",
    "ExactNumPySporeIndex",
    "ExtractiveCitationGenerator",
    "GeminiChatGenerator",
    "GeminiEmbedder",
    "KnowledgeCell",
    "LLMGenerator",
    "LivingMemory",
    "LocalHashingEmbedder",
    "MODE_PROFILES",
    "MarkdownChunker",
    "MemoryHit",
    "MemoryMode",
    "ModeProfile",
    "OpenAIChatGenerator",
    "OpenAIEmbedder",
    "QueryHopProposal",
    "QueryPulse",
    "QueryTrace",
    "RAGResponse",
    "RecallResult",
    "SporeIndex",
    "SwarmSnapshotStore",
    "TextChunk",
    "VALID_MODES",
    "resolve_mode_profile",
    "__version__",
]
