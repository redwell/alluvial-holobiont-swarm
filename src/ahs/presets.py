"""Workload preset modes (`agent`, `wiki`, `strict`, `news`) for AHS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Mapping, Tuple

from .embeddings import Embedder, GeminiEmbedder, OpenAIEmbedder
from .index import SporeIndex
from .swarm import AlluvialHolobiontSwarm

MemoryMode = Literal["agent", "wiki", "strict", "news"]
VALID_MODES: Tuple[MemoryMode, ...] = ("agent", "wiki", "strict", "news")


@dataclass(frozen=True)
class ModeProfile:
    """Named parameter preset tuning AHS physics for a target operational workload."""

    name: MemoryMode
    description: str
    swarm_overrides: Mapping[str, Any]
    default_rejection_penalty: float


MODE_PROFILES: Dict[MemoryMode, ModeProfile] = {
    "agent": ModeProfile(
        name="agent",
        description=(
            "Default lean AI-agent long-term memory: aggressive clutter eviction, "
            "adaptive vocabulary drift, and adaptive hop early-stopping."
        ),
        swarm_overrides={
            "adaptive_hop_stopping": True,
            "amnesty_sleep_cycles": 0,
        },
        default_rejection_penalty=0.25,
    ),
    "wiki": ModeProfile(
        name="wiki",
        description=(
            "Long-lived Wiki / FAQ / SOP RAG: stronger source fidelity, gentler drift and "
            "metabolism, plus time-decayed immune amnesty (10 sleep cycles) to prevent "
            "permanent quarantine of unseen rare docs."
        ),
        swarm_overrides={
            "drift_lr": 0.18,
            "honesty_spring": 0.16,
            "base_metabolism": 0.03,
            "amnesty_sleep_cycles": 10,
            "probation_breakthrough_margin": 0.25,
            "adaptive_hop_stopping": True,
        },
        default_rejection_penalty=0.18,
    ),
    "strict": ModeProfile(
        name="strict",
        description=(
            "Recall-first audit / legal / incident runbook mode: full multi-hop retrieval "
            "(no early-stopping), high source fidelity, low archive breakthrough bar, and "
            "fast probation amnesty (5 sleep cycles)."
        ),
        swarm_overrides={
            "drift_lr": 0.12,
            "honesty_spring": 0.22,
            "base_metabolism": 0.02,
            "adaptive_hop_stopping": False,
            "spore_breakthrough_margin": 0.0,
            "amnesty_sleep_cycles": 5,
            "probation_breakthrough_margin": 0.15,
        },
        default_rejection_penalty=0.10,
    ),
    "news": ModeProfile(
        name="news",
        description=(
            "Daily briefing / news / evolving feed RAG: wiki-grade source fidelity and "
            "immune amnesty paired with semantic-gated recency ranking (weight=0.20, "
            "half-life=21 days) so fresher follow-ups naturally surface ahead of older items."
        ),
        swarm_overrides={
            "drift_lr": 0.18,
            "honesty_spring": 0.16,
            "base_metabolism": 0.03,
            "amnesty_sleep_cycles": 10,
            "probation_breakthrough_margin": 0.25,
            "adaptive_hop_stopping": True,
            "recency_weight": 0.20,
            "recency_half_life_days": 21.0,
        },
        default_rejection_penalty=0.18,
    ),
}


def resolve_mode_profile(mode: str | None) -> ModeProfile:
    """Resolve a mode name (case-insensitive; None -> 'agent') to its `ModeProfile`."""
    if mode is None:
        return MODE_PROFILES["agent"]
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a string ({', '.join(VALID_MODES)}) or None, got {type(mode).__name__}")
    key = mode.strip().lower()
    if key not in MODE_PROFILES:
        valid = ", ".join(repr(m) for m in VALID_MODES)
        raise ValueError(f"Unknown mode {mode!r}. Expected one of: {valid}")
    return MODE_PROFILES[key]  # type: ignore[index]


def is_dense_neural_embedder(embedder: Embedder) -> bool:
    """Detect dense neural embedders (including CachedEmbedder wrappers) that exhibit anisotropic cones."""
    target: object = embedder
    seen: set[int] = set()
    while hasattr(target, "inner") and id(target) not in seen:
        seen.add(id(target))
        target = getattr(target, "inner")
    if bool(getattr(target, "is_dense_neural", False)):
        return True
    return isinstance(target, (OpenAIEmbedder, GeminiEmbedder))


def has_inprocess_threadpool(embedder: Embedder) -> bool:
    """Detect in-process threaded neural embedders (e.g., ONNX Runtime / PyTorch) that can contend with OpenBLAS."""
    target: object = embedder
    seen: set[int] = set()
    while hasattr(target, "inner") and id(target) not in seen:
        seen.add(id(target))
        target = getattr(target, "inner")
    return bool(getattr(target, "has_inprocess_threads", False))


def build_swarm_for_mode(
    embedder: Embedder,
    mode: str | None = "agent",
    *,
    spore_index: SporeIndex | None = None,
) -> AlluvialHolobiontSwarm:
    """Construct an embedder-calibrated `AlluvialHolobiontSwarm` configured for `mode`."""
    profile = resolve_mode_profile(mode)
    if is_dense_neural_embedder(embedder):
        # Out-of-Sample calibrated defaults for anisotropic dense neural embedding spaces
        kwargs: Dict[str, Any] = {
            "canopy_absorption_threshold": 0.28,
            "germination_threshold": 0.44,
            "residual_damping": 0.35,
            "budget_decay": 0.90,
            "cone_preserving": True,
        }
    else:
        kwargs = {
            "canopy_absorption_threshold": 0.12,
            "germination_threshold": 0.15,
            "residual_damping": 1.0,
            "budget_decay": 0.65,
            "cone_preserving": True,
        }
    kwargs.update(profile.swarm_overrides)
    if spore_index is not None:
        kwargs["spore_index"] = spore_index
    swarm = AlluvialHolobiontSwarm(**kwargs)
    swarm.mode = profile.name
    swarm._avoid_blas_threads = has_inprocess_threadpool(embedder)
    return swarm
