"""Two-tier persistence separating the immutable Document Vault from lightweight Cell State."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Dict, Iterator, List

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np

from .index import SporeIndex
from .models import CellState, KnowledgeCell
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
)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".npz")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez(tmp, **arrays)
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
        self._lock_path = self.root_dir / ".ahs.lock"

        self._known_vault_origins: set[str] | None = None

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

    def _save_state_only_unlocked(self, swarm: AlluvialHolobiontSwarm) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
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
            }
            for c in cells_ordered
        ]

        _atomic_write_json(
            self.state_meta_path,
            {
                "dim": dim,
                "mode": getattr(swarm, "mode", "agent"),
                "config": config_dict,
                "clone_seq": swarm._clone_seq,
                "cells": cells_meta,
            },
        )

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
        _atomic_savez(self.state_vecs_path, **save_kwargs)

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

        vault_meta = json.loads(self.vault_meta_path.read_text(encoding="utf-8"))
        origins_text: Dict[str, str] = vault_meta["origins"]

        origin_cores: Dict[str, np.ndarray] = {}
        with np.load(self.vault_cores_path, allow_pickle=False) as v_npz:
            oids = list(v_npz["origin_ids"])
            c_mat = v_npz["cores"]
            for idx, oid in enumerate(oids):
                vec = c_mat[idx].astype(np.float32, copy=True)
                vec.flags.writeable = False
                origin_cores[str(oid)] = vec

        state_payload = json.loads(self.state_meta_path.read_text(encoding="utf-8"))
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
                    f"Corrupted snapshot: home_queries shape {home_queries.shape} != receptors shape {receptors.shape}"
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
            )
            if is_spore:
                spore_ids.add(cell.cell_id)
            swarm.cells[cell.cell_id] = cell

        if spore_ids:
            swarm._purge_incoming_tubes(spore_ids)

        swarm._cache_dirty = True
        self._known_vault_origins = set(origins_text.keys())
        return swarm
