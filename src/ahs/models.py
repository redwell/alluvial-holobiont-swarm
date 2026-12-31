"""Data structures for Alluvial Holobiont Swarm cells and demand pulses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import re
from typing import Dict, Sequence, Tuple, TypeAlias

import numpy as np
from numpy.typing import NDArray


Vector: TypeAlias = NDArray[np.float32]
VectorLike: TypeAlias = Sequence[float] | NDArray[np.floating]

_ISO_DATE_OR_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?)?$"
)


def _has_control_chars(text: str) -> bool:
    """Return True if `text` contains ASCII C0 (0x00-0x1F), DEL (0x7F), or C1 (0x80-0x9F) control chars."""
    return any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in text)


def _parse_iso_timestamp(ts: str, *, end_of_day: bool = False) -> datetime:
    """Parse a validated ISO-8601 date (`YYYY-MM-DD`) or datetime string into timezone-aware UTC datetime."""
    try:
        if len(ts) == 10:
            dt = datetime.fromisoformat(ts)
            if end_of_day:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            return dt.replace(tzinfo=timezone.utc)
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid or out-of-range ISO-8601 timestamp: {ts!r}") from exc


def _validate_iso_timestamp(value: object, *, field_name: str = "created_at") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    ts = value.strip()
    if not ts or len(ts) > 64 or _has_control_chars(ts):
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 string (<= 64 chars) with no control characters")
    if not _ISO_DATE_OR_DATETIME_RE.match(ts):
        raise ValueError(
            f"{field_name} must be a valid ISO-8601 date or datetime (e.g. '2026-12-31' or '2026-12-31T09:00:00Z'), got {value!r}"
        )
    try:
        _parse_iso_timestamp(ts)
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"{field_name} is not a valid calendar ISO-8601 date/datetime: {value!r}"
        ) from exc
    return ts


def _parse_temporal_bounds(
    since: object | None,
    until: object | None,
) -> Tuple[str | None, str | None, datetime | None, datetime | None]:
    """Validate optional ISO-8601 `since`/`until` bounds and return normalized strings and UTC datetimes."""
    norm_since = _validate_iso_timestamp(since, field_name="since") if since is not None else None
    norm_until = _validate_iso_timestamp(until, field_name="until") if until is not None else None
    since_dt = _parse_iso_timestamp(norm_since, end_of_day=False) if norm_since is not None else None
    until_dt = _parse_iso_timestamp(norm_until, end_of_day=True) if norm_until is not None else None
    if since_dt is not None and until_dt is not None and since_dt > until_dt:
        raise ValueError(f"since ({since!r}) must be <= until ({until!r})")
    return norm_since, norm_until, since_dt, until_dt


def _cell_matches_temporal_bounds(
    cell: "KnowledgeCell",
    since_dt: datetime | None,
    until_dt: datetime | None,
) -> bool:
    """Return True if `cell.created_at` falls within `[since_dt, until_dt]` (UTC)."""
    if since_dt is None and until_dt is None:
        return True
    if not isinstance(cell.created_at, str):
        return False
    ts = cell.created_at.strip()
    if not ts or not _ISO_DATE_OR_DATETIME_RE.match(ts):
        return False
    try:
        cell_dt = _parse_iso_timestamp(ts, end_of_day=False)
    except (ValueError, OverflowError):
        return False
    if since_dt is not None and cell_dt < since_dt:
        return False
    if until_dt is not None and cell_dt > until_dt:
        return False
    return True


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
    allowed_cell_ids: frozenset[str] | None = None
    since: str | None = None
    until: str | None = None

    @property
    def cells(self) -> list[KnowledgeCell]:
        return [p.cell for p in self.proposals]

