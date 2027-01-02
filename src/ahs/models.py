"""Data structures for Alluvial Holobiont Swarm cells and demand pulses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import math
import re
from typing import Dict, Iterable, Sequence, Tuple, TypeAlias
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from numpy.typing import NDArray


Vector: TypeAlias = NDArray[np.float32]
VectorLike: TypeAlias = Sequence[float] | NDArray[np.floating]

_ISO_DATE_OR_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?)?$"
)
_FIXED_OFFSET_TZ_RE = re.compile(r"^([+-])([01]\d|2[0-3]):?([0-5]\d)$")

MAX_TAGS_PER_CELL = 32
MAX_TAG_LENGTH = 64


def _has_control_chars(text: str) -> bool:
    """Return True if `text` contains ASCII C0 (0x00-0x1F), DEL (0x7F), or C1 (0x80-0x9F) control chars."""
    return any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in text)


def _normalize_tags(
    tags: Iterable[str] | None,
    *,
    field_name: str = "tags",
    max_tags: int = MAX_TAGS_PER_CELL,
) -> Tuple[str, ...]:
    """Validate and normalize an iterable of tag strings to deduplicated lowercase tuples."""
    if tags is None:
        return ()
    if isinstance(tags, (str, bytes, bytearray)):
        raise TypeError(f"{field_name} must be a sequence or set of tag strings, not {type(tags).__name__}")
    try:
        items = list(tags)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable of strings, got {type(tags).__name__}") from exc
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"Each element of {field_name} must be a str, got {type(item).__name__}")
        cleaned = item.strip().lower()
        if not cleaned:
            raise ValueError(f"{field_name} must not contain empty or whitespace-only tags")
        if len(cleaned) > MAX_TAG_LENGTH:
            raise ValueError(f"Each tag in {field_name} must be <= {MAX_TAG_LENGTH} chars, got {len(cleaned)}")
        if _has_control_chars(cleaned):
            raise ValueError(f"{field_name} must not contain control characters or null bytes")
        if "," in cleaned:
            raise ValueError(f"Tags in {field_name} must not contain commas (got {item!r})")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
            if len(out) > max_tags:
                raise ValueError(f"{field_name} supports at most {max_tags} unique tags")
    return tuple(out)


def _parse_cell_epoch(created_at: str | None) -> float:
    """Parse an ISO-8601 `created_at` string to UTC POSIX seconds, or NaN if absent/unparseable."""
    if not isinstance(created_at, str):
        return math.nan
    ts = created_at.strip()
    if not ts or not _ISO_DATE_OR_DATETIME_RE.match(ts):
        return math.nan
    try:
        return float(_parse_iso_timestamp(ts, end_of_day=False).timestamp())
    except (ValueError, OverflowError):
        return math.nan


def _cell_matches_tags(
    cell: "KnowledgeCell",
    required_tags: Tuple[str, ...],
    excluded_tags: Tuple[str, ...],
) -> bool:
    """Return True if `cell.tags` satisfies all `required_tags` (AND) and none of `excluded_tags` (NOT)."""
    if required_tags:
        if not cell.tags:
            return False
        for t in required_tags:
            if t not in cell.tags:
                return False
    if excluded_tags and cell.tags:
        for t in excluded_tags:
            if t in cell.tags:
                return False
    return True


def _validate_recency_params(
    recency_weight: float | None,
    recency_half_life_days: float | None,
) -> Tuple[float | None, float | None]:
    """Validate optional recency weighting parameters."""
    norm_w: float | None = None
    if recency_weight is not None:
        if isinstance(recency_weight, bool) or not isinstance(recency_weight, (int, float)):
            raise TypeError(f"recency_weight must be a finite float in [0.0, 2.0], got {type(recency_weight).__name__}")
        w = float(recency_weight)
        if not math.isfinite(w) or not (0.0 <= w <= 2.0):
            raise ValueError(f"recency_weight must be finite and in [0.0, 2.0], got {recency_weight!r}")
        norm_w = w
    norm_hl: float | None = None
    if recency_half_life_days is not None:
        if isinstance(recency_half_life_days, bool) or not isinstance(recency_half_life_days, (int, float)):
            raise TypeError(
                f"recency_half_life_days must be a finite float in (0.0, 36500.0], got {type(recency_half_life_days).__name__}"
            )
        hl = float(recency_half_life_days)
        if not math.isfinite(hl) or not (0.0 < hl <= 36500.0):
            raise ValueError(
                f"recency_half_life_days must be finite and in (0.0, 36500.0], got {recency_half_life_days!r}"
            )
        norm_hl = hl
    return norm_w, norm_hl


def _resolve_timezone(tz: object | None) -> timezone | ZoneInfo:
    """Resolve `None`, 'UTC'/'Z', fixed offset ('+09:00', '-0500'), or IANA timezone ('Asia/Tokyo')."""
    if tz is None:
        return timezone.utc
    if not isinstance(tz, str):
        raise TypeError(f"tz must be a str or None, got {type(tz).__name__}")
    cleaned = tz.strip()
    if not cleaned or len(cleaned) > 64 or _has_control_chars(cleaned):
        raise ValueError("tz must be a non-empty timezone name or UTC offset (<= 64 chars) with no control characters")
    if cleaned.upper() in ("UTC", "Z"):
        return timezone.utc
    m = _FIXED_OFFSET_TZ_RE.match(cleaned)
    if m is not None:
        sign = 1 if m.group(1) == "+" else -1
        hours = int(m.group(2))
        minutes = int(m.group(3))
        if hours == 0 and minutes == 0:
            return timezone.utc
        return timezone(timedelta(hours=sign * hours, minutes=sign * minutes))
    if cleaned.startswith("/") or ".." in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid timezone name: {tz!r}")
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(
            f"Invalid or unavailable timezone {tz!r}. Expected 'UTC', 'Z', a fixed offset like '+09:00' "
            "or '-05:00', or a valid IANA timezone like 'Asia/Tokyo' (if system tzdata is missing in a "
            "minimal container or Windows environment, use a fixed offset like '+09:00' or install 'tzdata')."
        ) from exc


def _parse_iso_timestamp(
    ts: str,
    *,
    end_of_day: bool = False,
    default_tz: timezone | ZoneInfo = timezone.utc,
) -> datetime:
    """Parse a validated ISO-8601 date (`YYYY-MM-DD`) or datetime string into timezone-aware UTC datetime."""
    try:
        if len(ts) == 10:
            dt = datetime.fromisoformat(ts)
            if end_of_day:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999, fold=1)
            return dt.replace(tzinfo=default_tz).astimezone(timezone.utc)
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=default_tz).astimezone(timezone.utc)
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
    *,
    tz: object | None = None,
) -> Tuple[str | None, str | None, datetime | None, datetime | None]:
    """Validate optional ISO-8601 `since`/`until` bounds (with optional `tz` for bare/naive dates) and return canonical strings + UTC datetimes."""
    tzinfo = _resolve_timezone(tz)

    def _localize_and_canonicalize(raw_ts: str, *, end_of_day: bool) -> Tuple[str, datetime]:
        if tz is None:
            return raw_ts, _parse_iso_timestamp(raw_ts, end_of_day=end_of_day, default_tz=timezone.utc)
        try:
            dt = datetime.fromisoformat(raw_ts)
            if dt.tzinfo is not None:
                return raw_ts, dt.astimezone(timezone.utc)
            if len(raw_ts) == 10 and end_of_day:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999, fold=1)
            local_dt = dt.replace(tzinfo=tzinfo)
            utc_dt = local_dt.astimezone(timezone.utc)
            offset = local_dt.utcoffset()
            if offset is not None and (offset.total_seconds() % 60 == 0):
                iso_str = local_dt.isoformat()
                if offset == timedelta(0) and iso_str.endswith("+00:00"):
                    iso_str = iso_str[:-6] + "Z"
            else:
                iso_str = utc_dt.isoformat().replace("+00:00", "Z")
            return iso_str, utc_dt
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid or out-of-range ISO-8601 timestamp: {raw_ts!r}") from exc

    norm_since: str | None = None
    since_dt: datetime | None = None
    if since is not None:
        validated_since = _validate_iso_timestamp(since, field_name="since")
        norm_since, since_dt = _localize_and_canonicalize(validated_since, end_of_day=False)

    norm_until: str | None = None
    until_dt: datetime | None = None
    if until is not None:
        validated_until = _validate_iso_timestamp(until, field_name="until")
        norm_until, until_dt = _localize_and_canonicalize(validated_until, end_of_day=True)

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
    tags: Tuple[str, ...] = ()
    superseded_by: str | None = None
    _created_epoch: float = field(default=math.nan, init=False, repr=False, compare=False)
    _created_epoch_src: str | None = field(default=None, init=False, repr=False, compare=False)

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

        self.tags = _normalize_tags(self.tags)
        if self.superseded_by is not None:
            if not isinstance(self.superseded_by, str):
                raise TypeError(f"superseded_by must be a str or None, got {type(self.superseded_by).__name__}")
            cleaned_sup = self.superseded_by.strip()
            if (
                not cleaned_sup
                or self.state != CellState.SPORE
                or cleaned_sup == self.cell_id
                or _has_control_chars(cleaned_sup)
            ):
                self.superseded_by = None
            else:
                self.superseded_by = cleaned_sup

        self._created_epoch_src = self.created_at
        self._created_epoch = _parse_cell_epoch(self.created_at)

    def created_epoch(self) -> float:
        """Return cached UTC POSIX seconds for `created_at` (refreshing if mutated)."""
        if self._created_epoch_src != self.created_at:
            self._created_epoch = _parse_cell_epoch(self.created_at)
            self._created_epoch_src = self.created_at
        return self._created_epoch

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
    routing_score: float = 0.0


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
    tags: Tuple[str, ...] = ()
    exclude_tags: Tuple[str, ...] = ()

    @property
    def cells(self) -> list[KnowledgeCell]:
        return [p.cell for p in self.proposals]

