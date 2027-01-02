"""Two-tier persistence separating the immutable Document Vault from lightweight Cell State."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np

from .index import SporeIndex
from .models import (
    CellState,
    KnowledgeCell,
    QueryHopProposal,
    QueryPulse,
    QueryTrace,
    _cell_matches_tags,
    _cell_matches_temporal_bounds,
    _normalize_tags,
    _parse_temporal_bounds,
)
from .presets import resolve_mode_profile
from .swarm import AlluvialHolobiontSwarm


_CONFIG_KEYS = (
    "drift_lr",
    "gause_repulsion",
    "gause_threshold",
    "honesty_spring",
    "enable_speciation",
    "split_energy_threshold",
    "split_strain_threshold",
    "split_separation",
    "strain_ema_decay",
    "max_clones_per_doc",
    "tube_gamma",
    "tube_half_flux",
    "tube_growth_rate",
    "tube_decay",
    "min_tube_weight",
    "max_tube_capacity",
    "max_tubes_per_cell",
    "mycelial_reflux_rate",
    "tube_boost_scale",
    "base_metabolism",
    "congestion_rent",
    "rent_threshold",
    "canopy_absorption_threshold",
    "canopy_transmittance_margin",
    "canopy_vitality_ratio",
    "spore_breakthrough_margin",
    "probation_breakthrough_margin",
    "competitive_displacement",
    "displacement_threshold",
    "immune_niche_overlap",
    "home_epitope_threshold",
    "max_energy",
    "germination_threshold",
    "max_germinate_per_pulse",
    "residual_damping",
    "budget_decay",
    "cone_preserving",
    "adaptive_hop_stopping",
    "hop_stop_ratio",
    "hop_stop_saturation_margin",
    "hop_stop_adapt_margin",
    "hop_stop_maturity_ratio",
    "hop_stop_max_active_ratio",
    "amnesty_sleep_cycles",
    "recency_weight",
    "recency_half_life_days",
)


_MAX_PENDING_ARCHIVE_BYTES = 64 * 1024 * 1024  # 64 MiB cap against crafted archives
_MAX_PENDING_QUERY_CHARS = 4096
_MAX_SETTLED_TOMBSTONES = 256
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def _is_real_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _read_text_with_fstat(path: Path) -> Tuple[str, Tuple[int, int, int, int, int]]:
    """Read UTF-8 text and its exact `fstat` signature from a single open file descriptor."""
    fd = os.open(path, os.O_RDONLY)
    owns_fd = True
    try:
        st = os.fstat(fd)
        sig = (int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))
        fh = os.fdopen(fd, "r", encoding="utf-8")
        owns_fd = False
        with fh:
            text = fh.read()
        return text, sig
    finally:
        if owns_fd:
            os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: object) -> Tuple[int, int, int, int, int] | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
            fh.flush()
            os.fsync(fh.fileno())
            st = os.fstat(fh.fileno())
            sig = (int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))
        os.replace(tmp, path)
        return sig
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".npz")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class SwarmSnapshotStore:
    """Persists AHS in two physically decoupled tiers:

    1. `vault/` (Write-once / append-only immutable raw text & read-only `core_vec` per `origin_id`).
       Shared across all daughter clones without duplicating source text.
    2. `state/` (High-frequency lightweight epistemic state: `receptor_vec`, `energy`, `tubes`,
       `state`, and bipolar strain vectors). Can be checkpointed alone with zero Vault I/O.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.vault_dir = self.root_dir / "vault"
        self.state_dir = self.root_dir / "state"

        self.vault_meta_path = self.vault_dir / "origins.json"
        self.vault_cores_path = self.vault_dir / "cores.npz"
        self.state_meta_path = self.state_dir / "cells.json"
        self.state_vecs_path = self.state_dir / "receptors.npz"
        self.pending_traces_path = self.state_dir / "pending_traces.npz"
        self._lock_path = self.root_dir / ".ahs.lock"

        self._known_vault_origins: set[str] | None = None
        self.last_loaded_rev: int = 0
        self._cache_lock = threading.Lock()
        self._state_header_cache: Tuple[Tuple[int, int, int, int, int], int, Tuple[str, ...]] | None = None

    @staticmethod
    def _stat_sig_from_stat(st: os.stat_result) -> Tuple[int, int, int, int, int]:
        return (int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))

    def _read_state_header_unlocked(self) -> Tuple[int, List[str]]:
        """Read `(state_rev, settled_trace_ids)` from `state/cells.json`, using atomic fd+stat cache."""
        if not self.state_meta_path.exists():
            with self._cache_lock:
                self._state_header_cache = None
            return 0, []
        try:
            st = self.state_meta_path.stat()
            sig = self._stat_sig_from_stat(st)
        except OSError:
            sig = None
        if sig is not None:
            with self._cache_lock:
                cached = self._state_header_cache
            if cached is not None and cached[0] == sig:
                return cached[1], list(cached[2])

        try:
            raw_text, f_sig = _read_text_with_fstat(self.state_meta_path)
            payload = json.loads(raw_text, parse_constant=_reject_json_constant)
        except Exception as exc:
            with self._cache_lock:
                self._state_header_cache = None
            raise ValueError(f"Corrupted AHS state metadata at {self.state_meta_path}: {exc}") from exc
        if not isinstance(payload, dict):
            with self._cache_lock:
                self._state_header_cache = None
            raise ValueError(f"Corrupted AHS state metadata at {self.state_meta_path}: expected JSON object")
        raw_rev = payload.get("state_rev", 0)
        rev = int(raw_rev) if _is_real_int(raw_rev) and raw_rev >= 0 else 0
        raw_settled = payload.get("settled_trace_ids", [])
        settled = tuple(
            str(x) for x in raw_settled if isinstance(x, str) and x
        ) if isinstance(raw_settled, list) else ()
        with self._cache_lock:
            self._state_header_cache = (f_sig, rev, settled)
        return rev, list(settled)

    def _read_state_rev_unlocked(self) -> int:
        rev, _ = self._read_state_header_unlocked()
        return rev

    def _read_settled_tombstones_unlocked(self) -> List[str]:
        _, settled = self._read_state_header_unlocked()
        return settled

    @contextmanager
    def _file_lock(self, *, exclusive: bool = True) -> Iterator[None]:
        """Advisory cross-process lock protecting concurrent reads/writes on shared stores."""
        if fcntl is None:  # pragma: no cover - Windows fallback
            yield
            return
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def exists(self) -> bool:
        return self.vault_meta_path.exists() and self.state_meta_path.exists()

    def _load_known_origins(self) -> set[str]:
        if self._known_vault_origins is not None:
            return self._known_vault_origins
        if self.vault_meta_path.exists():
            data = json.loads(self.vault_meta_path.read_text(encoding="utf-8"))
            self._known_vault_origins = set(data.get("origins", {}).keys())
        else:
            self._known_vault_origins = set()
        return self._known_vault_origins

    def sync_vault(self, swarm: AlluvialHolobiontSwarm) -> int:
        """Write immutable origin texts and core vectors only if new origins were added."""
        with self._file_lock(exclusive=True):
            return self._sync_vault_unlocked(swarm)

    def _sync_vault_unlocked(self, swarm: AlluvialHolobiontSwarm) -> int:
        known = self._load_known_origins()

        # Gather unique origins currently present in swarm
        current_origins: Dict[str, KnowledgeCell] = {}
        for cell in swarm.cells.values():
            oid = cell.origin_id or cell.cell_id
            if oid not in current_origins:
                current_origins[oid] = cell

        new_oids = [oid for oid in current_origins if oid not in known]
        if not new_oids and self.vault_meta_path.exists() and self.vault_cores_path.exists():
            return 0

        # Merge with existing vault if any (so evicted origins remain recoverable if needed)
        existing_texts: Dict[str, str] = {}
        existing_vecs: Dict[str, np.ndarray] = {}
        if self.vault_meta_path.exists() and self.vault_cores_path.exists():
            meta = json.loads(self.vault_meta_path.read_text(encoding="utf-8"))
            existing_texts.update(meta.get("origins", {}))
            with np.load(self.vault_cores_path, allow_pickle=False) as npz:
                saved_ids = list(npz["origin_ids"])
                saved_mat = npz["cores"]
                for idx, oid in enumerate(saved_ids):
                    existing_vecs[str(oid)] = saved_mat[idx]

        for oid, rep_cell in current_origins.items():
            if oid not in existing_texts:
                existing_texts[oid] = rep_cell.content
                existing_vecs[oid] = rep_cell.core_vec

        ordered_ids = sorted(existing_texts.keys())
        dim = swarm._dim or (existing_vecs[ordered_ids[0]].shape[0] if ordered_ids else 0)
        if ordered_ids:
            core_mat = np.vstack([existing_vecs[oid] for oid in ordered_ids]).astype(np.float32, copy=False)
        else:
            core_mat = np.empty((0, dim), dtype=np.float32)

        max_id_len = max((len(oid) for oid in ordered_ids), default=1)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.vault_meta_path, {"dim": dim, "origins": existing_texts})
        _atomic_savez(
            self.vault_cores_path,
            origin_ids=np.asarray(ordered_ids, dtype=f"U{max_id_len}"),
            cores=core_mat,
        )

        self._known_vault_origins = set(ordered_ids)
        return len(new_oids)

    def save_state_only(self, swarm: AlluvialHolobiontSwarm) -> None:
        """Checkpoint lightweight dynamic cell states (`r_i, E_i, D_ij, state`) without touching Vault."""
        with self._file_lock(exclusive=True):
            self._save_state_only_unlocked(swarm)

    def _save_state_only_unlocked(
        self,
        swarm: AlluvialHolobiontSwarm,
        *,
        record_settled_trace_ids: List[str] | None = None,
    ) -> int:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        prev_rev, prev_settled = self._read_state_header_unlocked()
        next_rev = prev_rev + 1
        settled_tombstones = list(prev_settled)
        if record_settled_trace_ids:
            existing_set = set(settled_tombstones)
            for rid in record_settled_trace_ids:
                if rid and rid not in existing_set:
                    settled_tombstones.append(rid)
                    existing_set.add(rid)
            if len(settled_tombstones) > _MAX_SETTLED_TOMBSTONES:
                settled_tombstones = settled_tombstones[-_MAX_SETTLED_TOMBSTONES:]

        cells_ordered: List[KnowledgeCell] = list(swarm.cells.values())
        dim = swarm._dim or 0

        config_dict = {k: getattr(swarm, k) for k in _CONFIG_KEYS}
        cells_meta = [
            {
                "cell_id": c.cell_id,
                "origin_id": c.origin_id or c.cell_id,
                "generation": c.generation,
                "motility": round(float(c.motility), 6),
                "energy": round(float(c.energy), 6),
                "state": c.state.value,
                "tubes": {tid: round(float(w), 6) for tid, w in c.tubes.items()},
                "delta_energy": round(float(c.delta_energy), 6),
                "shear_strain": round(float(c.shear_strain), 6),
                "rejection_count": int(c.rejection_count),
                "adoption_count": int(c.adoption_count),
                "home_core_affinity": round(float(c.home_core_affinity), 6),
                "dormant_sleep_cycles": int(c.dormant_sleep_cycles),
                "created_at": c.created_at,
                "tags": list(c.tags),
                "superseded_by": c.superseded_by,
            }
            for c in cells_ordered
        ]

        if cells_ordered:
            receptors = np.vstack([c.receptor_vec for c in cells_ordered]).astype(np.float32, copy=False)
            mean_shears = np.vstack([c.mean_shear_vec for c in cells_ordered]).astype(np.float32, copy=False)  # type: ignore[misc]
            dipoles = np.vstack([c.strain_dipole for c in cells_ordered]).astype(np.float32, copy=False)  # type: ignore[misc]
            home_queries = np.vstack(
                [
                    c.home_query_vec if c.home_query_vec is not None else np.zeros(dim, dtype=np.float32)
                    for c in cells_ordered
                ]
            ).astype(np.float32, copy=False)
        else:
            receptors = np.empty((0, dim), dtype=np.float32)
            mean_shears = np.empty((0, dim), dtype=np.float32)
            dipoles = np.empty((0, dim), dtype=np.float32)
            home_queries = np.empty((0, dim), dtype=np.float32)

        save_kwargs: Dict[str, np.ndarray] = {
            "receptors": receptors,
            "mean_shears": mean_shears,
            "dipoles": dipoles,
            "home_queries": home_queries,
        }
        if swarm._explicit_cone_axis is not None:
            save_kwargs["explicit_cone_axis"] = np.asarray(swarm._explicit_cone_axis, dtype=np.float32)
        # Write vectors before metadata so `cells.json` acts as the atomic commit point
        _atomic_savez(self.state_vecs_path, **save_kwargs)
        written_sig = _atomic_write_json(
            self.state_meta_path,
            {
                "dim": dim,
                "state_rev": next_rev,
                "settled_trace_ids": settled_tombstones,
                "mode": getattr(swarm, "mode", "agent"),
                "config": config_dict,
                "clone_seq": swarm._clone_seq,
                "cells": cells_meta,
            },
        )
        self.last_loaded_rev = next_rev
        with self._cache_lock:
            self._state_header_cache = (
                (written_sig, next_rev, tuple(settled_tombstones)) if written_sig is not None else None
            )
        return next_rev

    def _save_full_transactional_unlocked(self, swarm: AlluvialHolobiontSwarm) -> int:
        """Sync Vault and save State, rolling back Vault files if State persistence fails."""
        prev_meta = self.vault_meta_path.read_bytes() if self.vault_meta_path.exists() else None
        prev_cores = self.vault_cores_path.read_bytes() if self.vault_cores_path.exists() else None
        added = self._sync_vault_unlocked(swarm)
        try:
            return self._save_state_only_unlocked(swarm)
        except BaseException:
            if added > 0 or prev_meta is None or prev_cores is None:
                try:
                    if prev_meta is not None:
                        _atomic_write_bytes(self.vault_meta_path, prev_meta)
                    else:
                        self.vault_meta_path.unlink(missing_ok=True)
                    if prev_cores is not None:
                        _atomic_write_bytes(self.vault_cores_path, prev_cores)
                    else:
                        self.vault_cores_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._known_vault_origins = None
            raise

    def save(self, swarm: AlluvialHolobiontSwarm) -> int:
        """Sync any newly added origins to Vault, then checkpoint the lightweight state tier."""
        with self._file_lock(exclusive=True):
            added_to_vault = self._sync_vault_unlocked(swarm)
            self._save_state_only_unlocked(swarm)
            return added_to_vault

    def load(self, *, spore_index: SporeIndex | None = None) -> AlluvialHolobiontSwarm:
        """Reconstruct a full AlluvialHolobiontSwarm by joining immutable Vault + latest State."""
        if not self.exists():
            raise FileNotFoundError(f"No AHS snapshot found at {self.root_dir}")
        with self._file_lock(exclusive=False):
            return self._load_unlocked(spore_index=spore_index)

    def _load_unlocked(self, *, spore_index: SporeIndex | None = None) -> AlluvialHolobiontSwarm:
        if not self.exists():
            raise FileNotFoundError(f"No AHS snapshot found at {self.root_dir}")

        try:
            vault_meta = json.loads(
                self.vault_meta_path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            origins_text: Dict[str, str] = vault_meta["origins"]
            if not isinstance(origins_text, dict):
                raise ValueError("vault origins must be a JSON object")

            origin_cores: Dict[str, np.ndarray] = {}
            with np.load(self.vault_cores_path, allow_pickle=False) as v_npz:
                oids = list(v_npz["origin_ids"])
                c_mat = v_npz["cores"]
                for idx, oid in enumerate(oids):
                    vec = c_mat[idx].astype(np.float32, copy=True)
                    vec.flags.writeable = False
                    origin_cores[str(oid)] = vec

            state_raw_text, state_sig = _read_text_with_fstat(self.state_meta_path)
            state_payload = json.loads(state_raw_text, parse_constant=_reject_json_constant)
            if not isinstance(state_payload, dict):
                raise ValueError("state cells.json must be a JSON object")
            raw_rev = state_payload.get("state_rev", 0)
            loaded_rev = int(raw_rev) if _is_real_int(raw_rev) and raw_rev >= 0 else 0
            raw_settled = state_payload.get("settled_trace_ids", [])
            loaded_settled = tuple(
                str(x) for x in raw_settled if isinstance(x, str) and x
            ) if isinstance(raw_settled, list) else ()
            raw_cfg = state_payload.get("config", {})
            filtered_cfg = {k: raw_cfg[k] for k in _CONFIG_KEYS if k in raw_cfg} if isinstance(raw_cfg, dict) else {}
            if spore_index is not None:
                filtered_cfg["spore_index"] = spore_index
            swarm = AlluvialHolobiontSwarm(**filtered_cfg)
            swarm.mode = resolve_mode_profile(state_payload.get("mode")).name
            swarm._dim = state_payload.get("dim") or vault_meta.get("dim") or None
            swarm._clone_seq = {str(k): int(v) for k, v in state_payload.get("clone_seq", {}).items()}

            with np.load(self.state_vecs_path, allow_pickle=False) as s_npz:
                receptors = s_npz["receptors"]
                mean_shears = s_npz["mean_shears"]
                dipoles = s_npz["dipoles"]
                home_queries = s_npz["home_queries"] if "home_queries" in s_npz.files else None
                if home_queries is not None and home_queries.shape != receptors.shape:
                    raise ValueError(
                        f"home_queries shape {home_queries.shape} != receptors shape {receptors.shape}"
                    )
                if "explicit_cone_axis" in s_npz.files and s_npz["explicit_cone_axis"].size > 0:
                    axis = np.asarray(s_npz["explicit_cone_axis"], dtype=np.float32).copy()
                    swarm._validate_dim(int(axis.shape[0]))
                    swarm._explicit_cone_axis = axis

            spore_ids: set[str] = set()
            for idx, c_meta in enumerate(state_payload.get("cells", [])):
                oid = str(c_meta["origin_id"])
                c_state = CellState(c_meta["state"])
                rej_count = max(0, int(c_meta.get("rejection_count", 0)))
                raw_energy = float(c_meta.get("energy", 0.0))
                raw_delta = float(c_meta.get("delta_energy", 0.0))
                raw_adopt = max(0, int(c_meta.get("adoption_count", 0)))
                raw_haff = float(c_meta.get("home_core_affinity", -1.0))
                # Enforce SporePurityInv and ActiveChronicOffenderInv on legacy/corrupted snapshots
                is_spore = (
                    c_state == CellState.SPORE
                    or rej_count >= 3
                    or not math.isfinite(raw_energy)
                    or raw_energy <= 0.0
                )
                eff_state = CellState.SPORE if is_spore else CellState.ACTIVE
                eff_energy = 0.0 if is_spore else min(raw_energy, swarm.max_energy)
                eff_delta = 0.0 if (is_spore or not math.isfinite(raw_delta)) else max(0.0, raw_delta)
                eff_hq = (
                    None
                    if (is_spore or home_queries is None or (raw_adopt == 0 and raw_haff == -1.0))
                    else home_queries[idx]
                )
                eff_haff = -1.0 if (is_spore or eff_hq is None or not math.isfinite(raw_haff)) else raw_haff
                raw_dormant = c_meta.get("dormant_sleep_cycles", 0)
                if raw_dormant is None or isinstance(raw_dormant, bool) or not isinstance(raw_dormant, int):
                    eff_dormant = 0
                else:
                    eff_dormant = max(0, raw_dormant) if (is_spore and rej_count >= 2) else 0
                raw_created_at = c_meta.get("created_at")
                if isinstance(raw_created_at, str):
                    cleaned_ts = _CTRL_CHARS_RE.sub("", raw_created_at).strip()[:64]
                    eff_created_at = cleaned_ts if cleaned_ts else None
                else:
                    eff_created_at = None
                raw_tags = c_meta.get("tags")
                if raw_tags is None:
                    eff_tags: Tuple[str, ...] = ()
                elif isinstance(raw_tags, list):
                    eff_tags = _normalize_tags(raw_tags, field_name="tags")
                else:
                    raise ValueError(f"tags must be a JSON list or null, got {type(raw_tags).__name__}")
                raw_sup_by = c_meta.get("superseded_by")
                if is_spore and isinstance(raw_sup_by, str):
                    cleaned_sup = _CTRL_CHARS_RE.sub("", raw_sup_by).strip()[:256]
                    eff_sup_by = cleaned_sup if (cleaned_sup and cleaned_sup != str(c_meta["cell_id"])) else None
                else:
                    eff_sup_by = None
                cell = KnowledgeCell(
                    cell_id=str(c_meta["cell_id"]),
                    content=origins_text[oid],
                    core_vec=origin_cores[oid],
                    receptor_vec=receptors[idx],
                    origin_id=oid,
                    generation=int(c_meta.get("generation", 0)),
                    motility=0.0 if is_spore else float(c_meta.get("motility", 1.0)),
                    energy=eff_energy,
                    state=eff_state,
                    tubes={} if is_spore else {str(k): float(w) for k, w in c_meta.get("tubes", {}).items()},
                    delta_energy=eff_delta,
                    shear_strain=0.0 if is_spore else float(c_meta.get("shear_strain", 0.0)),
                    rejection_count=rej_count,
                    adoption_count=0 if is_spore else raw_adopt,
                    home_query_vec=eff_hq,
                    home_core_affinity=eff_haff,
                    dormant_sleep_cycles=eff_dormant,
                    mean_shear_vec=None if is_spore else mean_shears[idx],
                    strain_dipole=None if is_spore else dipoles[idx],
                    created_at=eff_created_at,
                    tags=eff_tags,
                    superseded_by=eff_sup_by,
                )
                if is_spore:
                    spore_ids.add(cell.cell_id)
                swarm.cells[cell.cell_id] = cell
        except FileNotFoundError:
            with self._cache_lock:
                self._state_header_cache = None
            raise
        except Exception as exc:
            with self._cache_lock:
                self._state_header_cache = None
            raise ValueError(f"Corrupted snapshot at {self.root_dir}: {exc}") from exc

        if spore_ids:
            swarm._purge_incoming_tubes(spore_ids)

        # Enforce SupersededByDAGInv on legacy/corrupted snapshots:
        # 1. Only spores with rejection_count >= 1 can retain superseded_by, and target must exist in swarm.cells.
        for c in swarm.cells.values():
            if c.superseded_by is not None:
                if c.state != CellState.SPORE or c.rejection_count < 1 or c.superseded_by not in swarm.cells:
                    c.superseded_by = None
        # 2. Break any multi-hop cycles deterministically in O(N) without recursion.
        visit_state: Dict[str, int] = {}  # 1 = visiting, 2 = verified acyclic
        for cid in sorted(swarm.cells.keys()):
            if visit_state.get(cid) == 2:
                continue
            cur_id: str | None = cid
            path_set: set[str] = set()
            while cur_id is not None:
                if visit_state.get(cur_id, 0) == 2:
                    break
                cur_cell = swarm.cells[cur_id]
                nxt = cur_cell.superseded_by
                if nxt is None:
                    break
                if nxt in path_set or visit_state.get(nxt) == 1:
                    cur_cell.superseded_by = None
                    break
                visit_state[cur_id] = 1
                path_set.add(cur_id)
                cur_id = nxt
            for pid in path_set:
                visit_state[pid] = 2
            if cur_id is not None:
                visit_state[cur_id] = 2

        swarm._cache_dirty = True
        self._known_vault_origins = set(origins_text.keys())
        self.last_loaded_rev = loaded_rev
        with self._cache_lock:
            self._state_header_cache = (state_sig, loaded_rev, loaded_settled)
        return swarm

    # ------------------------------------------------------------------
    # Pending Recall Trace Persistence (cross-process & restart-safe)
    # ------------------------------------------------------------------

    def _read_pending_traces_raw_unlocked(
        self,
    ) -> Tuple[List[Dict[str, Any]], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Read and strictly validate the raw pending trace archive (`state/pending_traces.npz`)."""
        if not self.pending_traces_path.exists():
            return [], None, None, None
        try:
            archive_size = self.pending_traces_path.stat().st_size
            if archive_size > _MAX_PENDING_ARCHIVE_BYTES:
                raise ValueError(
                    f"archive exceeds {_MAX_PENDING_ARCHIVE_BYTES} bytes ({archive_size} bytes)"
                )
            with np.load(self.pending_traces_path, allow_pickle=False) as npz:
                raw_manifest_arr = npz["manifest"]
                if raw_manifest_arr.ndim != 1 or raw_manifest_arr.dtype != np.uint8:
                    raise ValueError(
                        f"manifest must be 1D uint8 array, got shape={raw_manifest_arr.shape}, dtype={raw_manifest_arr.dtype}"
                    )
                manifest = json.loads(
                    bytes(raw_manifest_arr.tobytes()).decode("utf-8"),
                    parse_constant=_reject_json_constant,
                )
                q0_mat = np.asarray(npz["q0"], dtype=np.float32).copy()
                hq_mat = np.asarray(npz["hop_queries"], dtype=np.float32).copy()
                pr_mat = np.asarray(npz["pre_receptors"], dtype=np.float32).copy()
        except Exception as exc:
            raise ValueError(
                f"Corrupted pending_traces archive at {self.pending_traces_path}: {exc}"
            ) from exc

        if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("traces"), list):
            raise ValueError(f"Corrupted pending_traces manifest at {self.pending_traces_path}")

        traces = manifest["traces"]
        if q0_mat.ndim != 2 or hq_mat.ndim != 2 or pr_mat.ndim != 2:
            raise ValueError(f"Corrupted pending_traces vector dimensions at {self.pending_traces_path}")
        if not (
            np.all(np.isfinite(q0_mat))
            and np.all(np.isfinite(hq_mat))
            and np.all(np.isfinite(pr_mat))
        ):
            raise ValueError(
                f"Corrupted pending_traces archive: non-finite vector values at {self.pending_traces_path}"
            )
        if not traces:
            if q0_mat.shape[0] != 0 or hq_mat.shape[0] != 0 or pr_mat.shape[0] != 0:
                raise ValueError(f"Corrupted pending_traces archive: non-empty matrices with empty trace list")
            return [], None, None, None

        manifest_dim = manifest.get("dim")
        if not _is_real_int(manifest_dim) or manifest_dim < 1 or q0_mat.shape[1] != manifest_dim:
            raise ValueError(
                f"Corrupted pending_traces archive: invalid dim {manifest_dim!r} vs q0 shape {q0_mat.shape}"
            )
        if q0_mat.shape[0] != len(traces):
            raise ValueError(
                f"Corrupted pending_traces archive: q0 rows ({q0_mat.shape[0]}) != traces ({len(traces)})"
            )
        if hq_mat.shape != pr_mat.shape or hq_mat.shape[1] != manifest_dim:
            raise ValueError(
                f"Corrupted pending_traces archive: mismatched vector shapes "
                f"q0={q0_mat.shape}, hop_queries={hq_mat.shape}, pre_receptors={pr_mat.shape}"
            )

        seen_ids: set[str] = set()
        for entry in traces:
            if not isinstance(entry, dict):
                raise ValueError(f"Corrupted pending_traces archive: trace entry must be dict")
            rid = entry.get("recall_id")
            if not isinstance(rid, str) or not rid or rid != rid.strip() or rid in seen_ids:
                raise ValueError(f"Corrupted pending_traces archive: invalid or duplicate recall_id {rid!r}")
            seen_ids.add(rid)
            q0_idx = entry.get("q0_idx")
            if not _is_real_int(q0_idx) or not (0 <= q0_idx < q0_mat.shape[0]):
                raise ValueError(f"Corrupted pending_traces archive: invalid q0_idx {q0_idx!r} for {rid!r}")
            raw_props = entry.get("proposals")
            if not isinstance(raw_props, list):
                raise ValueError(f"Corrupted pending_traces archive: proposals must be list for {rid!r}")
            for p in raw_props:
                if not isinstance(p, dict):
                    raise ValueError(f"Corrupted pending_traces archive: proposal must be dict for {rid!r}")
                v_idx = p.get("vec_idx")
                if not _is_real_int(v_idx) or not (0 <= v_idx < hq_mat.shape[0]):
                    raise ValueError(f"Corrupted pending_traces archive: invalid vec_idx {v_idx!r} for {rid!r}")

        return traces, q0_mat, hq_mat, pr_mat

    def _write_pending_traces_raw_unlocked(
        self,
        entries: List[Dict[str, Any]],
        q0_rows: List[np.ndarray],
        hq_rows: List[np.ndarray],
        pr_rows: List[np.ndarray],
        dim: int,
    ) -> None:
        if not entries:
            self.pending_traces_path.unlink(missing_ok=True)
            return

        q0_mat = np.vstack(q0_rows).astype(np.float32, copy=False)
        if hq_rows:
            hq_mat = np.vstack(hq_rows).astype(np.float32, copy=False)
            pr_mat = np.vstack(pr_rows).astype(np.float32, copy=False)
        else:
            hq_mat = np.empty((0, dim), dtype=np.float32)
            pr_mat = np.empty((0, dim), dtype=np.float32)

        manifest_bytes = json.dumps(
            {"version": 1, "dim": dim, "traces": entries},
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        manifest_arr = np.frombuffer(manifest_bytes, dtype=np.uint8).copy()

        self.state_dir.mkdir(parents=True, exist_ok=True)
        _atomic_savez(
            self.pending_traces_path,
            manifest=manifest_arr,
            q0=q0_mat,
            hop_queries=hq_mat,
            pre_receptors=pr_mat,
        )

    @staticmethod
    def _compact_pending_entries(
        entries: List[Dict[str, Any]],
        q0_mat: np.ndarray | None,
        hq_mat: np.ndarray | None,
        pr_mat: np.ndarray | None,
        *,
        exclude_ids: set[str] | None = None,
        expected_dim: int | None = None,
    ) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray], List[np.ndarray], int]:
        """Rebuild dense row lists and re-indexed manifest entries, raising on dimension mismatch."""
        if not entries or q0_mat is None or hq_mat is None or pr_mat is None:
            return [], [], [], [], expected_dim or 0

        dim = int(q0_mat.shape[1])
        if expected_dim is not None and dim != expected_dim:
            raise ValueError(
                f"Pending traces dim ({dim}) does not match trace dim ({expected_dim})"
            )

        excluded = exclude_ids or set()
        new_entries: List[Dict[str, Any]] = []
        new_q0: List[np.ndarray] = []
        new_hq: List[np.ndarray] = []
        new_pr: List[np.ndarray] = []

        for entry in entries:
            rid = str(entry["recall_id"])
            if rid in excluded:
                continue
            q0_idx = int(entry["q0_idx"])
            raw_props = entry["proposals"]

            reindexed_props: List[Dict[str, Any]] = []
            base_vec_idx = len(new_hq)
            for offset, p in enumerate(raw_props):
                v_idx = int(p["vec_idx"])
                p_copy = dict(p)
                p_copy["vec_idx"] = base_vec_idx + offset
                reindexed_props.append(p_copy)
                new_hq.append(hq_mat[v_idx])
                new_pr.append(pr_mat[v_idx])

            e_copy = dict(entry)
            e_copy["q0_idx"] = len(new_q0)
            e_copy["proposals"] = reindexed_props
            new_entries.append(e_copy)
            new_q0.append(q0_mat[q0_idx])

        return new_entries, new_q0, new_hq, new_pr, dim

    @staticmethod
    def _serialize_trace_record(
        recall_id: str,
        query: str,
        trace: QueryTrace,
    ) -> Tuple[Dict[str, Any], np.ndarray, List[np.ndarray], List[np.ndarray], int]:
        if not isinstance(recall_id, str) or not recall_id or recall_id != recall_id.strip():
            raise ValueError("recall_id must be a non-empty string with no surrounding whitespace")
        if trace.read_only:
            raise ValueError("Cannot persist a read_only QueryTrace")
        if trace.settled:
            raise ValueError("Cannot persist an already-settled QueryTrace")

        q0 = np.asarray(trace.initial_pulse.vec, dtype=np.float32)
        if q0.ndim != 1 or q0.size == 0 or not np.all(np.isfinite(q0)):
            raise ValueError("QueryTrace initial_pulse.vec must be a finite non-empty 1D vector")
        dim = int(q0.shape[0])
        budget = trace.initial_pulse.budget
        if not _is_finite_real(budget) or float(budget) < 0.0:
            raise ValueError(f"QueryTrace budget must be finite and >= 0.0, got {budget!r}")

        prop_records: List[Dict[str, Any]] = []
        prop_hqs: List[np.ndarray] = []
        prop_prs: List[np.ndarray] = []
        for prop in trace.proposals:
            hq = np.asarray(prop.hop_query, dtype=np.float32)
            pr = np.asarray(prop.pre_receptor, dtype=np.float32)
            if hq.shape != (dim,) or pr.shape != (dim,) or not (np.all(np.isfinite(hq)) and np.all(np.isfinite(pr))):
                raise ValueError(f"Proposal vectors for cell {prop.cell.cell_id!r} must be finite with shape ({dim},)")
            if not _is_finite_real(prop.cos_align) or not _is_finite_real(prop.proposed_payout):
                raise ValueError(f"Proposal scalars for cell {prop.cell.cell_id!r} must be finite")
            cos_align = float(prop.cos_align)
            payout = float(prop.proposed_payout)
            if not (-1.01 <= cos_align <= 1.01) or not (0.0 <= payout <= 1e6):
                raise ValueError(
                    f"Proposal scalars out of bounds for cell {prop.cell.cell_id!r}: cos={cos_align}, payout={payout}"
                )
            prop_records.append(
                {
                    "cell_id": str(prop.cell.cell_id),
                    "origin_id": str(prop.cell.origin_id or prop.cell.cell_id),
                    "cos_align": max(-1.0, min(1.0, cos_align)),
                    "proposed_payout": payout,
                    "germinated_from_spore": bool(prop.germinated_from_spore),
                    "vec_idx": len(prop_hqs),
                }
            )
            prop_hqs.append(hq)
            prop_prs.append(pr)

        q_preview = str(query)
        if len(q_preview) > _MAX_PENDING_QUERY_CHARS:
            q_preview = q_preview[:_MAX_PENDING_QUERY_CHARS]

        record: Dict[str, Any] = {
            "recall_id": recall_id,
            "query": q_preview,
            "budget": float(budget),
            "hops_executed": max(0, int(trace.hops_executed)),
            "spore_bank_scans": max(0, int(trace.spore_bank_scans)),
            "created_at": round(time.time(), 3),
            "q0_idx": 0,
            "proposals": prop_records,
        }
        if trace.since is not None or trace.until is not None:
            norm_since, norm_until, _, _ = _parse_temporal_bounds(trace.since, trace.until)
            if norm_since is not None:
                record["since"] = norm_since
            if norm_until is not None:
                record["until"] = norm_until
        if trace.tags:
            record["tags"] = list(_normalize_tags(trace.tags, field_name="tags"))
        if trace.exclude_tags:
            record["exclude_tags"] = list(_normalize_tags(trace.exclude_tags, field_name="exclude_tags"))
        return record, q0, prop_hqs, prop_prs, dim

    def _save_pending_traces_batch_unlocked(
        self,
        batch: List[Tuple[str, str, QueryTrace]],
        *,
        delete_ids: set[str] | None = None,
        max_traces: int = 64,
    ) -> None:
        if not _is_real_int(max_traces) or max_traces < 1:
            raise ValueError(f"max_traces must be an int >= 1, got {max_traces!r}")

        serialized: List[Tuple[Dict[str, Any], np.ndarray, List[np.ndarray], List[np.ndarray], int]] = []
        batch_dim: int | None = None
        batch_ids: set[str] = set()
        for rid, query, trace in batch:
            rec, q0, hqs, prs, dim = self._serialize_trace_record(rid, query, trace)
            if batch_dim is None:
                batch_dim = dim
            elif dim != batch_dim:
                raise ValueError(f"Batch pending traces have inconsistent dims: {batch_dim} vs {dim}")
            serialized.append((rec, q0, hqs, prs, dim))
            batch_ids.add(rid)

        raw_entries, raw_q0, raw_hq, raw_pr = self._read_pending_traces_raw_unlocked()
        tombstones = set(self._read_settled_tombstones_unlocked())
        exclude = batch_ids | tombstones | (delete_ids or set())
        entries, q0_rows, hq_rows, pr_rows, existing_dim = self._compact_pending_entries(
            raw_entries,
            raw_q0,
            raw_hq,
            raw_pr,
            exclude_ids=exclude,
            expected_dim=batch_dim,
        )
        eff_dim = batch_dim if batch_dim is not None else existing_dim

        # Append batch items (deduplicating if same rid appeared twice in batch: keep last)
        seen_batch: Dict[str, int] = {}
        for idx, (rec, _, _, _, _) in enumerate(serialized):
            seen_batch[str(rec["recall_id"])] = idx
        for idx, (rec, q0, hqs, prs, _) in enumerate(serialized):
            if seen_batch[str(rec["recall_id"])] != idx:
                continue
            if str(rec["recall_id"]) in (delete_ids or set()) or str(rec["recall_id"]) in tombstones:
                continue
            base_vec_idx = len(hq_rows)
            for p_rec in rec["proposals"]:
                p_rec["vec_idx"] += base_vec_idx
            rec["q0_idx"] = len(q0_rows)
            entries.append(rec)
            q0_rows.append(q0)
            hq_rows.extend(hqs)
            pr_rows.extend(prs)

        if len(entries) > max_traces:
            trimmed_entries = entries[-max_traces:]
            tmp_q0 = np.vstack(q0_rows).astype(np.float32, copy=False)
            tmp_hq = np.vstack(hq_rows).astype(np.float32, copy=False) if hq_rows else np.empty((0, eff_dim), dtype=np.float32)
            tmp_pr = np.vstack(pr_rows).astype(np.float32, copy=False) if pr_rows else np.empty((0, eff_dim), dtype=np.float32)
            entries, q0_rows, hq_rows, pr_rows, eff_dim = self._compact_pending_entries(
                trimmed_entries,
                tmp_q0,
                tmp_hq,
                tmp_pr,
                expected_dim=eff_dim,
            )

        self._write_pending_traces_raw_unlocked(entries, q0_rows, hq_rows, pr_rows, eff_dim)

    def _save_pending_trace_unlocked(
        self,
        recall_id: str,
        query: str,
        trace: QueryTrace,
        *,
        max_traces: int = 64,
    ) -> None:
        self._save_pending_traces_batch_unlocked(
            [(recall_id, query, trace)],
            max_traces=max_traces,
        )

    def save_pending_trace(
        self,
        recall_id: str,
        query: str,
        trace: QueryTrace,
        *,
        max_traces: int = 64,
    ) -> None:
        """Persist an unsettled recall trace atomically so another process can settle feedback."""
        with self._file_lock(exclusive=True):
            self._save_pending_trace_unlocked(recall_id, query, trace, max_traces=max_traces)

    def _load_pending_trace_unlocked(
        self,
        recall_id: str,
        swarm: AlluvialHolobiontSwarm,
    ) -> Tuple[str, QueryTrace] | None:
        if recall_id in self._read_settled_tombstones_unlocked():
            return None
        entries, q0_mat, hq_mat, pr_mat = self._read_pending_traces_raw_unlocked()
        if not entries or q0_mat is None or hq_mat is None or pr_mat is None:
            return None

        target: Dict[str, Any] | None = None
        for entry in entries:
            if entry.get("recall_id") == recall_id:
                target = entry
                break
        if target is None:
            return None

        q0_idx = int(target["q0_idx"])
        q0_vec = q0_mat[q0_idx].astype(np.float32, copy=True)
        if swarm._dim is not None and q0_vec.shape[0] != swarm._dim:
            raise ValueError(
                f"Pending trace {recall_id!r} dim ({q0_vec.shape[0]}) does not match swarm dim ({swarm._dim})"
            )

        raw_budget = target.get("budget", 1.0)
        if not _is_finite_real(raw_budget) or float(raw_budget) < 0.0:
            raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid budget {raw_budget!r}")
        budget = float(raw_budget)

        raw_query = target.get("query", "")
        if not isinstance(raw_query, str):
            raise ValueError(f"Corrupted pending trace {recall_id!r}: query must be a string")

        raw_hops = target.get("hops_executed", len(target["proposals"]))
        raw_scans = target.get("spore_bank_scans", 0)
        if not _is_real_int(raw_hops) or raw_hops < 0:
            raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid hops_executed {raw_hops!r}")
        if not _is_real_int(raw_scans) or raw_scans < 0:
            raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid spore_bank_scans {raw_scans!r}")

        proposals: List[QueryHopProposal] = []
        for p in target["proposals"]:
            cid = p.get("cell_id")
            if not isinstance(cid, str) or not cid:
                raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid cell_id {cid!r}")
            cell = swarm.cells.get(cid)
            if cell is None:
                raise ValueError(f"Pending trace {recall_id!r} references unknown cell {cid!r}")
            saved_oid = p.get("origin_id")
            if saved_oid is not None:
                expected_oid = cell.origin_id or cell.cell_id
                if not isinstance(saved_oid, str) or saved_oid != expected_oid:
                    raise ValueError(
                        f"Pending trace {recall_id!r} origin_id mismatch for {cid!r}: {saved_oid!r} != {expected_oid!r}"
                    )
            v_idx = int(p["vec_idx"])
            hq = hq_mat[v_idx].astype(np.float32, copy=True)
            pr = pr_mat[v_idx].astype(np.float32, copy=True)
            if hq.shape != (cell.dim,) or pr.shape != (cell.dim,):
                raise ValueError(f"Pending trace {recall_id!r} vector dim mismatch for cell {cid!r}")

            raw_cos = p.get("cos_align", 0.0)
            raw_payout = p.get("proposed_payout", 0.0)
            if not _is_finite_real(raw_cos) or not _is_finite_real(raw_payout):
                raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid proposal scalar values")
            cos_align = float(raw_cos)
            payout = float(raw_payout)
            if not (-1.01 <= cos_align <= 1.01) or not (0.0 <= payout <= 1e6):
                raise ValueError(f"Corrupted pending trace {recall_id!r}: proposal scalar out of bounds")
            raw_germ = p.get("germinated_from_spore", False)
            if not isinstance(raw_germ, bool):
                raise ValueError(f"Corrupted pending trace {recall_id!r}: germinated_from_spore must be bool")

            proposals.append(
                QueryHopProposal(
                    cell=cell,
                    hop_query=hq,
                    pre_receptor=pr,
                    cos_align=max(-1.0, min(1.0, cos_align)),
                    proposed_payout=payout,
                    germinated_from_spore=raw_germ,
                )
            )

        raw_since = target.get("since")
        raw_until = target.get("until")
        raw_tags = target.get("tags")
        raw_exclude_tags = target.get("exclude_tags")
        norm_since: str | None = None
        norm_until: str | None = None
        since_dt = None
        until_dt = None
        norm_tags: Tuple[str, ...] = ()
        norm_exclude_tags: Tuple[str, ...] = ()
        if raw_since is not None or raw_until is not None:
            try:
                norm_since, norm_until, since_dt, until_dt = _parse_temporal_bounds(raw_since, raw_until)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Corrupted pending trace {recall_id!r}: invalid temporal bounds ({exc})"
                ) from exc
        if raw_tags is not None:
            try:
                norm_tags = _normalize_tags(raw_tags, field_name="tags")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid tags ({exc})") from exc
        if raw_exclude_tags is not None:
            try:
                norm_exclude_tags = _normalize_tags(raw_exclude_tags, field_name="exclude_tags")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Corrupted pending trace {recall_id!r}: invalid exclude_tags ({exc})") from exc

        allowed_ids: frozenset[str] | None = None
        if since_dt is not None or until_dt is not None or norm_tags or norm_exclude_tags:
            allowed_ids = frozenset(
                cid
                for cid, c in swarm.cells.items()
                if _cell_matches_temporal_bounds(c, since_dt, until_dt)
                and _cell_matches_tags(c, norm_tags, norm_exclude_tags)
            )

        trace = QueryTrace(
            initial_pulse=QueryPulse(q0_vec, budget=budget),
            proposals=proposals,
            read_only=False,
            settled=False,
            hops_executed=raw_hops,
            spore_bank_scans=raw_scans,
            allowed_cell_ids=allowed_ids,
            since=norm_since,
            until=norm_until,
            tags=norm_tags,
            exclude_tags=norm_exclude_tags,
        )
        return raw_query, trace

    def load_pending_trace(
        self,
        recall_id: str,
        swarm: AlluvialHolobiontSwarm,
    ) -> Tuple[str, QueryTrace] | None:
        """Load a persisted pending recall trace bound to live cells in `swarm`."""
        if not self.pending_traces_path.exists():
            return None
        with self._file_lock(exclusive=False):
            return self._load_pending_trace_unlocked(recall_id, swarm)

    def _has_pending_trace_unlocked(self, recall_id: str) -> bool:
        if recall_id in self._read_settled_tombstones_unlocked():
            return False
        entries, _, _, _ = self._read_pending_traces_raw_unlocked()
        return any(e.get("recall_id") == recall_id for e in entries)

    def has_pending_trace(self, recall_id: str) -> bool:
        if not self.pending_traces_path.exists():
            return False
        with self._file_lock(exclusive=False):
            return self._has_pending_trace_unlocked(recall_id)

    def _delete_pending_trace_unlocked(self, recall_id: str) -> bool:
        entries, q0_mat, hq_mat, pr_mat = self._read_pending_traces_raw_unlocked()
        if not entries or q0_mat is None or hq_mat is None or pr_mat is None:
            return False
        tombstones = set(self._read_settled_tombstones_unlocked())
        in_archive = any(e.get("recall_id") == recall_id for e in entries)
        if not in_archive:
            return False
        existed_live = recall_id not in tombstones
        kept, q0_rows, hq_rows, pr_rows, dim = self._compact_pending_entries(
            entries,
            q0_mat,
            hq_mat,
            pr_mat,
            exclude_ids={recall_id} | tombstones,
        )
        self._write_pending_traces_raw_unlocked(kept, q0_rows, hq_rows, pr_rows, dim)
        return existed_live

    def delete_pending_trace(self, recall_id: str) -> bool:
        """Atomically remove a pending trace by `recall_id`. Returns True if an unsettled trace was removed."""
        if not self.pending_traces_path.exists():
            return False
        with self._file_lock(exclusive=True):
            return self._delete_pending_trace_unlocked(recall_id)

    def clear_pending_traces(self, *, exclude_ids: set[str] | None = None) -> int:
        """Remove all persisted pending traces without modifying swarm cell state.

        Returns the number of unsettled traces removed. Cleans up a corrupted `pending_traces.npz`
        archive safely while still surfacing `state/cells.json` corruption as `ValueError`.
        """
        if not self.pending_traces_path.exists():
            return 0
        with self._file_lock(exclusive=True):
            if not self.pending_traces_path.exists():
                return 0
            tombstones = set(self._read_settled_tombstones_unlocked())
            excluded = tombstones | (exclude_ids or set())
            count = 0
            try:
                entries, _, _, _ = self._read_pending_traces_raw_unlocked()
                count = sum(1 for e in entries if str(e["recall_id"]) not in excluded)
            except ValueError:
                count = 0
            self.pending_traces_path.unlink(missing_ok=True)
            return count

    def list_pending_trace_summaries(self) -> List[Dict[str, Any]]:
        """Return ordered summaries for unsettled pending recall traces persisted in the store."""
        if not self.pending_traces_path.exists():
            return []
        with self._file_lock(exclusive=False):
            tombstones = set(self._read_settled_tombstones_unlocked())
            entries, _, _, _ = self._read_pending_traces_raw_unlocked()
            summaries: List[Dict[str, Any]] = []
            for e in entries:
                rid = str(e["recall_id"])
                if rid in tombstones:
                    continue
                summaries.append(
                    {
                        "recall_id": rid,
                        "query": str(e.get("query", "")),
                        "created_at": e.get("created_at"),
                        "memory_ids": [str(p.get("cell_id", "")) for p in e.get("proposals", [])],
                    }
                )
            return summaries

    def _list_pending_trace_ids_unlocked(self) -> List[str]:
        """Return ordered pending `recall_id` tokens (caller holds store lock)."""
        if not self.pending_traces_path.exists():
            return []
        tombstones = set(self._read_settled_tombstones_unlocked())
        entries, _, _, _ = self._read_pending_traces_raw_unlocked()
        return [str(e["recall_id"]) for e in entries if str(e["recall_id"]) not in tombstones]

    def list_pending_trace_ids(self) -> List[str]:
        """Return ordered pending `recall_id` tokens currently persisted in the store."""
        if not self.pending_traces_path.exists():
            return []
        with self._file_lock(exclusive=False):
            return self._list_pending_trace_ids_unlocked()

    def count_pending_traces(self) -> int:
        return len(self.list_pending_trace_ids())
