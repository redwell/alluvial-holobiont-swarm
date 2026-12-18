"""Data structures for Alluvial Holobiont Swarm cells and demand pulses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List


Vector = List[float]


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(v: Vector) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Vector) -> Vector:
    n = norm(v)
    if n < 1e-12:
        return [0.0 for _ in v]
    return [x / n for x in v]


class CellState(str, Enum):
    ACTIVE = "ACTIVE"
    SPORE = "SPORE"


@dataclass
class KnowledgeCell:
    """Autonomous document fragment governed purely by local rules."""

    cell_id: str
    content: str
    core_vec: Vector
    receptor_vec: Vector = field(default_factory=list)
    motility: float = 1.0
    energy: float = 1.0
    state: CellState = CellState.ACTIVE
    tubes: Dict[str, float] = field(default_factory=dict)
    delta_energy: float = 0.0

    def __post_init__(self) -> None:
        self.core_vec = normalize(self.core_vec)
        if not self.receptor_vec:
            self.receptor_vec = list(self.core_vec)
        else:
            self.receptor_vec = normalize(self.receptor_vec)


@dataclass
class QueryPulse:
    """Demand current carrying an intent vector and attention bounty."""

    vec: Vector
    budget: float = 1.0

    def __post_init__(self) -> None:
        self.vec = normalize(self.vec)
