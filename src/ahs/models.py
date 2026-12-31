"""Data structures for Alluvial Holobiont Swarm cells and demand pulses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray


Vector: TypeAlias = NDArray[np.float32]
VectorLike: TypeAlias = Sequence[float] | NDArray[np.floating]


def as_float_vector(v: VectorLike) -> Vector:
    arr = np.asarray(v, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D vector, got shape {arr.shape}")
    return arr


def dot(a: VectorLike, b: VectorLike) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return float(np.dot(va, vb))


def norm(v: VectorLike) -> float:
    arr = np.asarray(v, dtype=np.float32)
    return float(np.linalg.norm(arr))


def normalize(v: VectorLike) -> Vector:
    arr = as_float_vector(v)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / n).astype(np.float32, copy=False)


class CellState(str, Enum):
    ACTIVE = "ACTIVE"
    SPORE = "SPORE"


@dataclass
class KnowledgeCell:
    """Autonomous document fragment governed purely by local rules.

    `core_vec` (k_i) is made read-only after normalization to guarantee
    hallucination-free immutability of the source document representation,
    while `receptor_vec` (r_i) plastically adapts to drifting queries.
    """

    cell_id: str
    content: str
    core_vec: VectorLike
    receptor_vec: VectorLike | None = None
    origin_id: str | None = None
    generation: int = 0
    motility: float = 1.0
    energy: float = 1.0
    state: CellState = CellState.ACTIVE
    tubes: Dict[str, float] = field(default_factory=dict)
    delta_energy: float = 0.0
    shear_strain: float = 0.0
    rejection_count: int = 0
    adoption_count: int = 0
    home_query_vec: Vector | None = None
    home_core_affinity: float = -1.0
    dormant_sleep_cycles: int = 0
    mean_shear_vec: Vector | None = None
    strain_dipole: Vector | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        core = normalize(self.core_vec).copy()
        core.flags.writeable = False
        self.core_vec = core

        if self.receptor_vec is None or len(self.receptor_vec) == 0:
            self.receptor_vec = core.copy()
        else:
            self.receptor_vec = normalize(self.receptor_vec).copy()

        if self.origin_id is None:
            self.origin_id = self.cell_id

        dim = core.shape[0]
        if self.home_query_vec is not None and len(self.home_query_vec) > 0:
            hq = as_float_vector(self.home_query_vec)
            if float(np.linalg.norm(hq)) > 1e-6:
                self.home_query_vec = normalize(hq).copy()
            else:
                self.home_query_vec = None
        else:
            self.home_query_vec = None

        if self.home_query_vec is None:
            self.home_core_affinity = -1.0
        else:
            aff = float(self.home_core_affinity)
            self.home_core_affinity = max(-1.0, min(1.0, aff)) if np.isfinite(aff) else -1.0

        raw_cycles = self.dormant_sleep_cycles
        if isinstance(raw_cycles, bool) or not isinstance(raw_cycles, int):
            raise TypeError(f"dormant_sleep_cycles must be an int, got {type(raw_cycles).__name__}")
        self.dormant_sleep_cycles = (
            max(0, raw_cycles)
            if (self.state == CellState.SPORE and self.rejection_count >= 2)
            else 0
        )

        if self.mean_shear_vec is None:
            self.mean_shear_vec = np.zeros(dim, dtype=np.float32)
        else:
            self.mean_shear_vec = as_float_vector(self.mean_shear_vec).copy()

        if self.strain_dipole is None:
            self.strain_dipole = np.zeros(dim, dtype=np.float32)
        else:
            self.strain_dipole = as_float_vector(self.strain_dipole).copy()

    @property
    def dim(self) -> int:
        return int(self.core_vec.shape[0])


@dataclass
class QueryPulse:
    """Demand current carrying an intent vector and attention bounty."""

    vec: VectorLike
    budget: float = 1.0

    def __post_init__(self) -> None:
        self.vec = normalize(self.vec)


@dataclass
class QueryHopProposal:
    """Candidate hop proposed during phase-1 swarm routing prior to credit settlement."""

    cell: KnowledgeCell
    hop_query: Vector
    pre_receptor: Vector
    cos_align: float
    proposed_payout: float
    germinated_from_spore: bool = False


@dataclass
class QueryTrace:
    """Two-phase routing trace connecting swarm retrieval to post-LLM credit assignment."""

    initial_pulse: QueryPulse
    proposals: list[QueryHopProposal] = field(default_factory=list)
    read_only: bool = False
    settled: bool = False
    hops_executed: int = 0
    spore_bank_scans: int = 0

    @property
    def cells(self) -> list[KnowledgeCell]:
        return [p.cell for p in self.proposals]

