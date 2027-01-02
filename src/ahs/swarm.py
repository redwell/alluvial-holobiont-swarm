"""Vectorized core engine implementing the 4 local rules of Alluvial Holobiont Swarm."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .index import SporeIndex
from .models import (
    CellState,
    KnowledgeCell,
    QueryHopProposal,
    QueryPulse,
    QueryTrace,
    Vector,
    VectorLike,
    _validate_recency_params,
    normalize,
)


class AlluvialHolobiontSwarm:
    """Decentralized swarm space backed by vectorized local matrix views.

    Maintains contiguous float32 matrix views of active receptors/cores and
    dormant spore cores so query dispatch, Gause competitive exclusion, and
    congestion-rent metabolism execute via BLAS matrix/vector operations
    without periodic global graph re-indexing.
    """

    def __init__(
        self,
        *,
        # Rule 2: Receptor plasticity forces
        drift_lr: float = 0.28,
        gause_repulsion: float = 0.16,
        gause_threshold: float = 0.75,
        honesty_spring: float = 0.08,
        # Rule 2b: Polysemous clonal speciation
        enable_speciation: bool = True,
        split_energy_threshold: float = 1.35,
        split_strain_threshold: float = 0.16,
        split_separation: float = 0.38,
        strain_ema_decay: float = 0.30,
        max_clones_per_doc: int = 4,
        # Rule 3a: Physarum superlinear tube dynamics & capacity constraint
        tube_gamma: float = 1.8,
        tube_half_flux: float = 0.32,
        tube_growth_rate: float = 0.75,
        tube_decay: float = 0.06,
        min_tube_weight: float = 0.05,
        max_tube_capacity: float = 3.0,
        max_tubes_per_cell: int = 16,
        mycelial_reflux_rate: float = 0.08,
        tube_boost_scale: float = 0.85,
        # Rule 3b: Metabolism, congestion rent & canopy-gap superbloom
        base_metabolism: float = 0.05,
        congestion_rent: float = 0.12,
        rent_threshold: float = 0.70,
        canopy_absorption_threshold: float = 0.18,
        canopy_transmittance_margin: float = 0.12,
        canopy_vitality_ratio: float = 0.85,
        spore_breakthrough_margin: float = 0.02,
        probation_breakthrough_margin: float = 0.35,
        competitive_displacement: float = 0.75,
        displacement_threshold: float = 0.82,
        immune_niche_overlap: float = 0.68,
        home_epitope_threshold: float = 0.82,
        max_energy: float = 3.0,
        germination_threshold: float = 0.35,
        max_germinate_per_pulse: int = 4,
        residual_damping: float = 1.0,
        budget_decay: float = 0.65,
        cone_preserving: bool = True,
        global_cone_axis: VectorLike | None = None,
        # Rule 1b: Adaptive hop early-stopping (mature canopy absorption saturation)
        adaptive_hop_stopping: bool = True,
        hop_stop_ratio: float = 0.85,
        hop_stop_saturation_margin: float = 0.05,
        hop_stop_adapt_margin: float = 0.04,
        hop_stop_maturity_ratio: float = 0.65,
        hop_stop_max_active_ratio: float = 0.50,
        # Rule 3c: Time-decayed immune amnesty for long-lived corpora (0 = disabled)
        amnesty_sleep_cycles: int = 0,
        # Opt-in semantic-gated recency ranking (0.0 = disabled / pure timeless semantics)
        recency_weight: float = 0.0,
        recency_half_life_days: float = 30.0,
        # Optional pluggable cold-archive (SPORE) ANN index backend
        spore_index: SporeIndex | None = None,
    ) -> None:
        self.cells: Dict[str, KnowledgeCell] = {}
        self._dim: int | None = None
        self._clone_seq: Dict[str, int] = {}

        # Rule parameters
        self.drift_lr = drift_lr
        self.gause_repulsion = gause_repulsion
        self.gause_threshold = gause_threshold
        self.honesty_spring = honesty_spring

        self.enable_speciation = enable_speciation
        self.split_energy_threshold = split_energy_threshold
        self.split_strain_threshold = split_strain_threshold
        self.split_separation = split_separation
        self.strain_ema_decay = strain_ema_decay
        self.max_clones_per_doc = max_clones_per_doc

        self.tube_gamma = tube_gamma
        self.tube_half_flux = tube_half_flux
        self.tube_growth_rate = tube_growth_rate
        self.tube_decay = tube_decay
        self.min_tube_weight = min_tube_weight
        self.max_tube_capacity = max_tube_capacity
        self.max_tubes_per_cell = max_tubes_per_cell
        self.mycelial_reflux_rate = mycelial_reflux_rate
        self.tube_boost_scale = tube_boost_scale

        self.base_metabolism = base_metabolism
        self.congestion_rent = congestion_rent
        self.rent_threshold = rent_threshold
        self.canopy_absorption_threshold = canopy_absorption_threshold
        self.canopy_transmittance_margin = max(0.0, canopy_transmittance_margin)
        if not math.isfinite(canopy_vitality_ratio) or not (0.0 <= canopy_vitality_ratio <= 1.0):
            raise ValueError(
                f"canopy_vitality_ratio must be finite and in [0.0, 1.0], got {canopy_vitality_ratio}"
            )
        self.canopy_vitality_ratio = float(canopy_vitality_ratio)
        self.spore_breakthrough_margin = max(0.0, spore_breakthrough_margin)
        if not math.isfinite(probation_breakthrough_margin) or probation_breakthrough_margin < 0.0:
            raise ValueError(
                "probation_breakthrough_margin must be finite and >= 0.0, "
                f"got {probation_breakthrough_margin}"
            )
        self.probation_breakthrough_margin = float(probation_breakthrough_margin)
        if not math.isfinite(competitive_displacement) or competitive_displacement < 0.0:
            raise ValueError(
                f"competitive_displacement must be finite and >= 0.0, got {competitive_displacement}"
            )
        self.competitive_displacement = float(competitive_displacement)
        if not math.isfinite(displacement_threshold) or not (0.0 <= displacement_threshold < 1.0):
            raise ValueError(
                f"displacement_threshold must be finite and in [0.0, 1.0), got {displacement_threshold}"
            )
        self.displacement_threshold = float(displacement_threshold)
        if not math.isfinite(immune_niche_overlap) or not (0.0 <= immune_niche_overlap <= 1.0):
            raise ValueError(
                f"immune_niche_overlap must be finite and in [0.0, 1.0], got {immune_niche_overlap}"
            )
        self.immune_niche_overlap = float(immune_niche_overlap)
        if not math.isfinite(home_epitope_threshold) or not (0.0 <= home_epitope_threshold <= 1.0):
            raise ValueError(
                f"home_epitope_threshold must be finite and in [0.0, 1.0], got {home_epitope_threshold}"
            )
        self.home_epitope_threshold = float(home_epitope_threshold)
        if not math.isfinite(max_energy) or max_energy <= 0.0:
            raise ValueError(f"max_energy must be finite and > 0, got {max_energy}")
        self.max_energy = float(max_energy)
        self.germination_threshold = germination_threshold
        self.max_germinate_per_pulse = max_germinate_per_pulse
        self.residual_damping = residual_damping
        self.budget_decay = budget_decay
        self.cone_preserving = cone_preserving
        self.adaptive_hop_stopping = bool(adaptive_hop_stopping)
        if not math.isfinite(hop_stop_ratio) or not (0.0 < hop_stop_ratio <= 1.0):
            raise ValueError(
                f"hop_stop_ratio must be finite and in (0.0, 1.0], got {hop_stop_ratio}"
            )
        self.hop_stop_ratio = float(hop_stop_ratio)
        if not math.isfinite(hop_stop_saturation_margin) or not (0.0 <= hop_stop_saturation_margin <= 1.0):
            raise ValueError(
                "hop_stop_saturation_margin must be finite and in [0.0, 1.0], "
                f"got {hop_stop_saturation_margin}"
            )
        self.hop_stop_saturation_margin = float(hop_stop_saturation_margin)
        if not math.isfinite(hop_stop_adapt_margin) or not (0.0 <= hop_stop_adapt_margin <= 1.0):
            raise ValueError(
                f"hop_stop_adapt_margin must be finite and in [0.0, 1.0], got {hop_stop_adapt_margin}"
            )
        self.hop_stop_adapt_margin = float(hop_stop_adapt_margin)
        if not math.isfinite(hop_stop_maturity_ratio) or not (0.0 <= hop_stop_maturity_ratio <= 1.0):
            raise ValueError(
                "hop_stop_maturity_ratio must be finite and in [0.0, 1.0], "
                f"got {hop_stop_maturity_ratio}"
            )
        self.hop_stop_maturity_ratio = float(hop_stop_maturity_ratio)
        if not math.isfinite(hop_stop_max_active_ratio) or not (0.0 < hop_stop_max_active_ratio <= 1.0):
            raise ValueError(
                "hop_stop_max_active_ratio must be finite and in (0.0, 1.0], "
                f"got {hop_stop_max_active_ratio}"
            )
        self.hop_stop_max_active_ratio = float(hop_stop_max_active_ratio)
        if isinstance(amnesty_sleep_cycles, bool) or not isinstance(amnesty_sleep_cycles, int) or amnesty_sleep_cycles < 0:
            raise ValueError(
                f"amnesty_sleep_cycles must be a non-negative integer, got {amnesty_sleep_cycles!r}"
            )
        self.amnesty_sleep_cycles = int(amnesty_sleep_cycles)
        if recency_weight is None:
            raise TypeError("recency_weight must be a finite float in [0.0, 2.0], got NoneType")
        if recency_half_life_days is None:
            raise TypeError("recency_half_life_days must be a finite float in (0.0, 36500.0], got NoneType")
        norm_rw, norm_rhl = _validate_recency_params(recency_weight, recency_half_life_days)
        self.recency_weight: float = float(norm_rw)  # type: ignore[arg-type]
        self.recency_half_life_days: float = float(norm_rhl)  # type: ignore[arg-type]
        if spore_index is not None and not isinstance(spore_index, SporeIndex):
            raise TypeError(
                f"spore_index must implement the SporeIndex protocol or be None, got {type(spore_index).__name__}"
            )
        self._spore_index_backend: SporeIndex | None = spore_index
        self._explicit_cone_axis: Vector | None = (
            normalize(global_cone_axis) if global_cone_axis is not None else None
        )
        if self._explicit_cone_axis is not None:
            self._validate_dim(int(self._explicit_cone_axis.shape[0]))
        self.last_sleep_pruned: int = 0
        self.last_sleep_amnestied: int = 0
        self.mode: str = "agent"
        self._avoid_blas_threads: bool = False

        # Vectorized Structure-of-Arrays (SoA) cache with O(1) incremental swap-remove buffers
        self._cache_dirty: bool = True
        self._cone_dirty: bool = True
        self._cache_rebuilds: int = 0
        self._active_cells: List[KnowledgeCell] = []
        self._active_index: Dict[str, int] = {}
        self._active_origin_to_indices: Dict[str, List[int]] = {}
        self._active_cores_buf: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._active_receptors_buf: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._active_epochs_buf: np.ndarray = np.empty((0,), dtype=np.float64)
        self._active_cores: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._active_receptors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._active_epochs: np.ndarray = np.empty((0,), dtype=np.float64)
        self._active_core_sum: np.ndarray = np.empty((0,), dtype=np.float64)
        self._active_cone_axis: Vector | None = None
        self._cone_verified_n: int = 0
        self._cone_verified_axis: Vector | None = None

        self._spore_cells: List[KnowledgeCell] = []
        self._spore_index: Dict[str, int] = {}
        self._spore_cores_buf: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._spore_epochs_buf: np.ndarray = np.empty((0,), dtype=np.float64)
        self._spore_cores: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._spore_epochs: np.ndarray = np.empty((0,), dtype=np.float64)

    # ------------------------------------------------------------------
    # Onboarding (O(1) zero-index release)
    # ------------------------------------------------------------------

    def release_document(
        self,
        cell_id: str,
        content: str,
        core_vec: VectorLike,
        initial_energy: float = 0.9,
        *,
        created_at: str | None = None,
        tags: Iterable[str] | None = None,
    ) -> KnowledgeCell:
        """O(1) zero-index onboarding: drop a high-motility cell into the plain."""
        initial_energy = max(0.0, min(initial_energy, self.max_energy))
        cell = KnowledgeCell(
            cell_id=cell_id,
            content=content,
            core_vec=core_vec,
            origin_id=cell_id,
            generation=0,
            motility=1.0,
            energy=initial_energy,
            state=CellState.ACTIVE,
            delta_energy=initial_energy,
            created_at=created_at,
            tags=tuple(tags) if tags is not None else (),
        )
        self._validate_dim(cell.dim)
        overwriting = cell_id in self.cells
        self.cells[cell_id] = cell
        if overwriting or self._cache_dirty:
            self._cache_dirty = True
        else:
            self._soa_add_active(cell)
        return cell

    def release_documents_batch(
        self,
        items: Iterable[Tuple[str, str, VectorLike]],
        initial_energy: float = 0.9,
        *,
        created_at: str | None = None,
        tags_list: Sequence[Tuple[str, ...]] | None = None,
    ) -> List[KnowledgeCell]:
        """Batch-release multiple documents atomically without intermediate matrix rebuilds."""
        created: List[KnowledgeCell] = []
        initial_energy = max(0.0, min(initial_energy, self.max_energy))
        expected_dim = self._dim
        for idx, (cell_id, content, core_vec) in enumerate(items):
            cell_tags = tags_list[idx] if tags_list is not None else ()
            cell = KnowledgeCell(
                cell_id=cell_id,
                content=content,
                core_vec=core_vec,
                origin_id=cell_id,
                generation=0,
                motility=1.0,
                energy=initial_energy,
                state=CellState.ACTIVE,
                delta_energy=initial_energy,
                created_at=created_at,
                tags=cell_tags,
            )
            if expected_dim is None:
                expected_dim = cell.dim
            elif expected_dim != cell.dim:
                raise ValueError(f"Vector dimension mismatch: swarm dim={expected_dim}, got {cell.dim}")
            created.append(cell)
        if created:
            self._dim = expected_dim
            for cell in created:
                self.cells[cell.cell_id] = cell
            self._cache_dirty = True
        return created

    _BLAS_SINGLE_THREAD_FLOATS: int = 24_576

    def _matvec(self, mat: np.ndarray, vec: Vector) -> np.ndarray:
        """Compute `mat @ vec`, slicing rows below OpenBLAS's multithreading cutoff (x86_64 & ARM64) when paired with an in-process neural threadpool."""
        out_dtype = np.result_type(mat.dtype, vec.dtype)
        if mat.shape[0] == 0:
            return np.empty((0,), dtype=out_dtype)
        if not self._avoid_blas_threads or mat.size <= self._BLAS_SINGLE_THREAD_FLOATS:
            return mat @ vec
        n_rows, n_cols = mat.shape
        step = max(1, self._BLAS_SINGLE_THREAD_FLOATS // max(1, n_cols))
        out = np.empty((n_rows,), dtype=out_dtype)
        for start in range(0, n_rows, step):
            end = min(start + step, n_rows)
            out[start:end] = mat[start:end] @ vec
        return out

    def _validate_dim(self, dim: int) -> None:
        if self._dim is None:
            self._dim = dim
        elif self._dim != dim:
            raise ValueError(f"Vector dimension mismatch: swarm dim={self._dim}, got {dim}")

    def _refresh_cone_axis(self, *, force_verify: bool = False) -> None:
        if not self._cone_dirty and not force_verify:
            return
        n_act = len(self._active_cells)
        if n_act == 0:
            self._active_cone_axis = None
            self._cone_verified_n = 0
            self._cone_verified_axis = None
        elif self._explicit_cone_axis is not None:
            self._active_cone_axis = self._explicit_cone_axis
            self._cone_verified_n = n_act
            self._cone_verified_axis = self._explicit_cone_axis
        elif n_act >= 24:
            mean_vec = (self._active_core_sum / float(n_act)).astype(np.float32, copy=False)
            cone_norm = float(np.linalg.norm(mean_vec))
            excess_anisotropy = (cone_norm * cone_norm) - (1.0 / n_act)
            if excess_anisotropy > 0.04 and cone_norm > 0.28:
                cand_axis = (mean_vec / cone_norm).astype(np.float32, copy=False)
                # Fast-path O(d) reuse when cone was already verified on a nearly identical active pool
                # and the mean axis shifted by < 0.001 cosine, avoiding O(N_active * dim) percentile scans
                # on every single germination/sporulation in anisotropic corpora.
                can_reuse = (
                    (not force_verify)
                    and self._active_cone_axis is not None
                    and self._cone_verified_axis is not None
                    and self._cone_verified_n >= 24
                    and abs(n_act - self._cone_verified_n) <= max(2, int(0.05 * self._cone_verified_n))
                    and float(np.dot(cand_axis, self._cone_verified_axis)) >= 0.999
                )
                if can_reuse:
                    self._active_cone_axis = cand_axis
                else:
                    # Verify it is a true global cone (even bottom-10% docs share strong positive projection)
                    p10_proj = float(np.percentile(self._matvec(self._active_cores, cand_axis), 10))
                    self._active_cone_axis = cand_axis if p10_proj > 0.20 else None
                    self._cone_verified_n = n_act
                    self._cone_verified_axis = cand_axis if self._active_cone_axis is not None else None
            else:
                self._active_cone_axis = None
                self._cone_verified_n = n_act
                self._cone_verified_axis = None
        else:
            self._active_cone_axis = None
            self._cone_verified_n = n_act
            self._cone_verified_axis = None
        self._cone_dirty = False

    def _grow_active_buffers(self, needed: int, dim: int) -> None:
        cur_cap = self._active_cores_buf.shape[0]
        if self._active_cores_buf.ndim == 2 and self._active_cores_buf.shape[1] == dim and cur_cap >= needed:
            return
        new_cap = max(16, cur_cap * 2, needed)
        new_cores = np.empty((new_cap, dim), dtype=np.float32)
        new_receptors = np.empty((new_cap, dim), dtype=np.float32)
        new_epochs = np.full((new_cap,), math.nan, dtype=np.float64)
        n = len(self._active_cells)
        if n > 0 and self._active_cores_buf.shape[1] == dim:
            new_cores[:n] = self._active_cores_buf[:n]
            new_receptors[:n] = self._active_receptors_buf[:n]
            if self._active_epochs_buf.shape[0] >= n:
                new_epochs[:n] = self._active_epochs_buf[:n]
        self._active_cores_buf = new_cores
        self._active_receptors_buf = new_receptors
        self._active_epochs_buf = new_epochs

    def _grow_spore_buffers(self, needed: int, dim: int) -> None:
        cur_cap = self._spore_cores_buf.shape[0]
        if self._spore_cores_buf.ndim == 2 and self._spore_cores_buf.shape[1] == dim and cur_cap >= needed:
            return
        new_cap = max(16, cur_cap * 2, needed)
        new_cores = np.empty((new_cap, dim), dtype=np.float32)
        new_epochs = np.full((new_cap,), math.nan, dtype=np.float64)
        n = len(self._spore_cells)
        if n > 0 and self._spore_cores_buf.shape[1] == dim:
            new_cores[:n] = self._spore_cores_buf[:n]
            if self._spore_epochs_buf.shape[0] >= n:
                new_epochs[:n] = self._spore_epochs_buf[:n]
        self._spore_cores_buf = new_cores
        self._spore_epochs_buf = new_epochs

    def _soa_add_active(self, cell: KnowledgeCell) -> None:
        if self._cache_dirty:
            return
        dim = self._dim or cell.dim
        if cell.cell_id in self._active_index:
            idx = self._active_index[cell.cell_id]
            self._active_receptors_buf[idx] = cell.receptor_vec
            self._active_epochs_buf[idx] = cell.created_epoch()
            return
        idx = len(self._active_cells)
        self._grow_active_buffers(idx + 1, dim)
        if self._active_core_sum.shape != (dim,):
            self._active_core_sum = np.zeros(dim, dtype=np.float64)
        self._active_cells.append(cell)
        self._active_index[cell.cell_id] = idx
        oid = cell.origin_id or cell.cell_id
        self._active_origin_to_indices.setdefault(oid, []).append(idx)
        self._active_cores_buf[idx] = cell.core_vec
        self._active_receptors_buf[idx] = cell.receptor_vec
        self._active_epochs_buf[idx] = cell.created_epoch()
        self._active_core_sum += cell.core_vec.astype(np.float64, copy=False)
        n = idx + 1
        self._active_cores = self._active_cores_buf[:n]
        self._active_receptors = self._active_receptors_buf[:n]
        self._active_epochs = self._active_epochs_buf[:n]
        self._cone_dirty = True

    def _soa_remove_active(self, cell_id: str) -> None:
        if self._cache_dirty:
            return
        idx = self._active_index.pop(cell_id, None)
        if idx is None:
            return
        removed = self._active_cells[idx]
        rem_oid = removed.origin_id or removed.cell_id
        rem_list = self._active_origin_to_indices.get(rem_oid)
        if rem_list is not None:
            rem_list.remove(idx)
            if not rem_list:
                del self._active_origin_to_indices[rem_oid]
        if self._active_core_sum.size > 0:
            self._active_core_sum -= removed.core_vec.astype(np.float64, copy=False)

        last_idx = len(self._active_cells) - 1
        if idx != last_idx:
            moved = self._active_cells[last_idx]
            self._active_cells[idx] = moved
            self._active_cores_buf[idx] = self._active_cores_buf[last_idx]
            self._active_receptors_buf[idx] = self._active_receptors_buf[last_idx]
            self._active_epochs_buf[idx] = self._active_epochs_buf[last_idx]
            self._active_index[moved.cell_id] = idx
            mov_oid = moved.origin_id or moved.cell_id
            mov_list = self._active_origin_to_indices.get(mov_oid)
            if mov_list is not None:
                pos = mov_list.index(last_idx)
                mov_list[pos] = idx
        self._active_cells.pop()
        if last_idx == 0 and self._active_core_sum.size > 0:
            self._active_core_sum.fill(0.0)
        self._active_cores = self._active_cores_buf[:last_idx]
        self._active_receptors = self._active_receptors_buf[:last_idx]
        self._active_epochs = self._active_epochs_buf[:last_idx]
        self._cone_dirty = True

    def _soa_add_spore(self, cell: KnowledgeCell) -> None:
        if self._cache_dirty:
            return
        dim = self._dim or cell.dim
        if cell.cell_id in self._spore_index:
            return
        idx = len(self._spore_cells)
        self._grow_spore_buffers(idx + 1, dim)
        self._spore_cells.append(cell)
        self._spore_index[cell.cell_id] = idx
        self._spore_cores_buf[idx] = cell.core_vec
        self._spore_epochs_buf[idx] = cell.created_epoch()
        self._spore_cores = self._spore_cores_buf[: idx + 1]
        self._spore_epochs = self._spore_epochs_buf[: idx + 1]
        if self._spore_index_backend is not None:
            self._spore_index_backend.add(cell.cell_id, cell.core_vec)

    def _soa_remove_spore(self, cell_id: str) -> None:
        if self._cache_dirty:
            return
        idx = self._spore_index.pop(cell_id, None)
        if idx is None:
            return
        last_idx = len(self._spore_cells) - 1
        if idx != last_idx:
            moved = self._spore_cells[last_idx]
            self._spore_cells[idx] = moved
            self._spore_cores_buf[idx] = self._spore_cores_buf[last_idx]
            self._spore_epochs_buf[idx] = self._spore_epochs_buf[last_idx]
            self._spore_index[moved.cell_id] = idx
        self._spore_cells.pop()
        self._spore_cores = self._spore_cores_buf[:last_idx]
        self._spore_epochs = self._spore_epochs_buf[:last_idx]
        if self._spore_index_backend is not None:
            self._spore_index_backend.remove(cell_id)

    def _ensure_cache(self) -> None:
        if not self._cache_dirty:
            self._refresh_cone_axis()
            return
        self._cache_rebuilds += 1
        dim = self._dim or 0
        active: List[KnowledgeCell] = []
        spores: List[KnowledgeCell] = []
        for c in self.cells.values():
            if c.state == CellState.ACTIVE:
                active.append(c)
            else:
                spores.append(c)

        self._active_cells = active
        self._active_index = {c.cell_id: idx for idx, c in enumerate(active)}
        origin_map: Dict[str, List[int]] = {}
        for idx, c in enumerate(active):
            oid = c.origin_id or c.cell_id
            origin_map.setdefault(oid, []).append(idx)
        self._active_origin_to_indices = origin_map

        n_act = len(active)
        if n_act > 0:
            cap_a = max(16, n_act)
            self._active_cores_buf = np.empty((cap_a, dim), dtype=np.float32)
            self._active_receptors_buf = np.empty((cap_a, dim), dtype=np.float32)
            self._active_epochs_buf = np.full((cap_a,), math.nan, dtype=np.float64)
            self._active_cores_buf[:n_act] = np.vstack([c.core_vec for c in active]).astype(np.float32, copy=False)
            self._active_receptors_buf[:n_act] = np.vstack([c.receptor_vec for c in active]).astype(np.float32, copy=False)
            self._active_epochs_buf[:n_act] = np.fromiter(
                (c.created_epoch() for c in active), dtype=np.float64, count=n_act
            )
            self._active_cores = self._active_cores_buf[:n_act]
            self._active_receptors = self._active_receptors_buf[:n_act]
            self._active_epochs = self._active_epochs_buf[:n_act]
            self._active_core_sum = np.sum(self._active_cores, axis=0, dtype=np.float64)
        else:
            self._active_cores_buf = np.empty((0, dim), dtype=np.float32)
            self._active_receptors_buf = np.empty((0, dim), dtype=np.float32)
            self._active_epochs_buf = np.empty((0,), dtype=np.float64)
            self._active_cores = self._active_cores_buf
            self._active_receptors = self._active_receptors_buf
            self._active_epochs = self._active_epochs_buf
            self._active_core_sum = np.zeros(dim, dtype=np.float64)

        self._spore_cells = spores
        self._spore_index = {c.cell_id: idx for idx, c in enumerate(spores)}
        n_sp = len(spores)
        if n_sp > 0:
            cap_s = max(16, n_sp)
            self._spore_cores_buf = np.empty((cap_s, dim), dtype=np.float32)
            self._spore_epochs_buf = np.full((cap_s,), math.nan, dtype=np.float64)
            self._spore_cores_buf[:n_sp] = np.vstack([c.core_vec for c in spores]).astype(np.float32, copy=False)
            self._spore_epochs_buf[:n_sp] = np.fromiter(
                (c.created_epoch() for c in spores), dtype=np.float64, count=n_sp
            )
            self._spore_cores = self._spore_cores_buf[:n_sp]
            self._spore_epochs = self._spore_epochs_buf[:n_sp]
        else:
            self._spore_cores_buf = np.empty((0, dim), dtype=np.float32)
            self._spore_epochs_buf = np.empty((0,), dtype=np.float64)
            self._spore_cores = self._spore_cores_buf
            self._spore_epochs = self._spore_epochs_buf

        if self._spore_index_backend is not None:
            self._spore_index_backend.rebuild([c.cell_id for c in spores], self._spore_cores)

        self._cache_dirty = False
        self._cone_dirty = True
        self._refresh_cone_axis(force_verify=True)

    # ------------------------------------------------------------------
    # Rule 1 & Rule 2: Vectorized Query Dispatch, Plasticity & Speciation
    # ------------------------------------------------------------------

    def _build_disallowed_active_mask(self, allowed_ids: frozenset[str]) -> np.ndarray:
        """Build a boolean mask over `self._active_cells` marking cells excluded by `allowed_ids`."""
        n_act = len(self._active_cells)
        if n_act == 0:
            return np.empty((0,), dtype=bool)
        if len(allowed_ids) < n_act:
            keep = np.zeros(n_act, dtype=bool)
            for cid in allowed_ids:
                idx = self._active_index.get(cid)
                if idx is not None:
                    keep[idx] = True
            return ~keep
        return np.fromiter((c.cell_id not in allowed_ids for c in self._active_cells), dtype=bool, count=n_act)

    def _has_allowed_spore(self, allowed_ids: frozenset[str] | None) -> bool:
        if not self._spore_cells:
            return False
        if allowed_ids is None:
            return True
        if len(allowed_ids) <= len(self._spore_index):
            return any(cid in self._spore_index for cid in allowed_ids)
        return any(c.cell_id in allowed_ids for c in self._spore_cells)

    def _compute_reference_epoch(
        self,
        allowed_ids: frozenset[str] | None,
        disallowed_active_mask: np.ndarray | None,
    ) -> float:
        """Compute deterministic corpus reference frontier `t_ref` (max finite epoch in candidate pool)."""
        t_ref = math.nan
        if self._active_epochs.size > 0:
            if disallowed_active_mask is not None:
                cand_act = self._active_epochs[~disallowed_active_mask]
            else:
                cand_act = self._active_epochs
            finite_act = cand_act[np.isfinite(cand_act)]
            if finite_act.size > 0:
                t_ref = float(np.max(finite_act))
        if self._spore_epochs.size > 0:
            if allowed_ids is not None:
                sp_vals = [
                    float(self._spore_epochs[self._spore_index[cid]])
                    for cid in allowed_ids
                    if cid in self._spore_index
                ]
                finite_sp = [v for v in sp_vals if math.isfinite(v)]
                if finite_sp:
                    sp_max = max(finite_sp)
                    t_ref = sp_max if (not math.isfinite(t_ref) or sp_max > t_ref) else t_ref
            else:
                finite_sp_arr = self._spore_epochs[np.isfinite(self._spore_epochs)]
                if finite_sp_arr.size > 0:
                    sp_max = float(np.max(finite_sp_arr))
                    t_ref = sp_max if (not math.isfinite(t_ref) or sp_max > t_ref) else t_ref
        return t_ref

    @staticmethod
    def _recency_multiplier_scalar(epoch: float, t_ref: float, weight: float, half_life_days: float) -> float:
        if weight <= 0.0 or not math.isfinite(t_ref) or not math.isfinite(epoch):
            return 1.0
        dt_days = max(0.0, (t_ref - epoch) / 86400.0)
        return 1.0 + weight * (2.0 ** (-dt_days / half_life_days))

    def propose_chain(
        self,
        pulse: QueryPulse,
        max_hops: int = 3,
        *,
        read_only: bool = False,
        adaptive_stop: bool | None = None,
        allowed_cell_ids: AbstractSet[str] | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
    ) -> QueryTrace:
        """Phase 1 of credit-assigned retrieval: propose complementary chain without premature rewards.

        When `read_only=True`, canopy-gap spore lookups never mutate spore `state` or `energy`,
        guaranteeing strict state immutability during frozen test evaluation.
        When `allowed_cell_ids` is provided, routing and spore percolation consider only cells in
        that allowlist without rebuilding cached SoA buffers.
        When `recency_weight > 0`, eligible candidates clearing semantic absorption/germination
        thresholds are ranked by `raw_score * (1 + recency_weight * 2^(-dt_days / half_life))`
        anchored deterministically to the candidate pool's latest `created_at` timestamp, while
        `cos_align` and downstream credit settlement remain strictly geometric.
        """
        norm_rw, norm_rhl = _validate_recency_params(recency_weight, recency_half_life_days)
        eff_rw = self.recency_weight if norm_rw is None else norm_rw
        eff_rhl = self.recency_half_life_days if norm_rhl is None else norm_rhl

        q0: Vector = np.asarray(pulse.vec, dtype=np.float32).copy()
        q: Vector = q0.copy()
        if self._dim is not None and q.shape[0] != self._dim:
            raise ValueError(f"Query dimension {q.shape[0]} does not match swarm dimension {self._dim}")

        allowed_frozen: frozenset[str] | None = (
            frozenset(allowed_cell_ids) if allowed_cell_ids is not None else None
        )
        if allowed_frozen is not None and len(allowed_frozen) == 0:
            return QueryTrace(
                initial_pulse=pulse,
                proposals=[],
                read_only=read_only,
                settled=False,
                hops_executed=0,
                spore_bank_scans=0,
                allowed_cell_ids=allowed_frozen,
            )

        budget = float(pulse.budget)
        proposals: List[QueryHopProposal] = []
        satisfied_basis: List[Vector] = []
        visited_cells: set[str] = set()
        visited_origins: set[str] = set()

        self._ensure_cache()
        disallowed_active_mask: np.ndarray | None = (
            self._build_disallowed_active_mask(allowed_frozen) if allowed_frozen is not None else None
        )
        t_ref = (
            self._compute_reference_epoch(allowed_frozen, disallowed_active_mask)
            if eff_rw > 0.0
            else math.nan
        )
        cone_axis: Vector | None = self._active_cone_axis if self.cone_preserving else None
        if cone_axis is not None:
            c0 = float(np.dot(q0, cone_axis))
            q0_tan = (q0 - c0 * cone_axis).astype(np.float32, copy=False)
        else:
            c0 = 0.0
            q0_tan = q0

        def _append_gs_basis(vec: Vector) -> None:
            cand = (vec - float(np.dot(vec, cone_axis)) * cone_axis) if cone_axis is not None else vec.copy()
            for b_vec in satisfied_basis:
                cand = cand - float(np.dot(cand, b_vec)) * b_vec
            b_norm = float(np.linalg.norm(cand))
            if b_norm > 1e-6:
                satisfied_basis.append((cand / b_norm).astype(np.float32, copy=False))

        opaque_th = self._opaque_threshold()
        use_adaptive_stop = self.adaptive_hop_stopping if adaptive_stop is None else bool(adaptive_stop)
        total_cells = len(self._active_cells) + len(self._spore_cells)
        canopy_differentiated = (
            total_cells > 0
            and (len(self._active_cells) / total_cells) <= self.hop_stop_max_active_ratio + 1e-12
        )
        gap_opened = False
        hop0_score = 0.0
        hop0_saturated = False
        hops_executed = 0
        spore_bank_scans = 0

        for hop_idx in range(max_hops):
            if budget < 0.08 or float(np.linalg.norm(q)) < 1e-6:
                break

            self._ensure_cache()
            if allowed_frozen is not None and (
                disallowed_active_mask is None or disallowed_active_mask.shape[0] != len(self._active_cells)
            ):
                disallowed_active_mask = self._build_disallowed_active_mask(allowed_frozen)
            prev_cell = proposals[-1].cell if proposals else None
            best_cell, best_raw_score, best_rank_score = self._select_best_active_cell(
                q=q,
                prev=prev_cell,
                visited_cells=visited_cells,
                visited_origins=visited_origins,
                disallowed_mask=disallowed_active_mask,
                recency_weight=eff_rw,
                recency_half_life_days=eff_rhl,
                t_ref=t_ref,
            )

            # Rule 1b: Adaptive Hop Early-Stopping (Mature Canopy Absorption Saturation)
            # Evaluated strictly on raw semantic score so recency never truncates multi-hop complements.
            if hop_idx >= 1 and hop0_saturated and not gap_opened:
                if best_cell is None:
                    break
                has_tube = prev_cell is not None and best_cell.cell_id in prev_cell.tubes
                if (
                    not has_tube
                    and best_raw_score < opaque_th
                    and best_raw_score < self.hop_stop_ratio * hop0_score
                ):
                    break
                if not has_tube:
                    hop0_saturated = False

            hops_executed += 1
            germinated_flag = False
            incumbent_permeable = best_cell is not None and (
                best_cell.rejection_count > 0
                or (
                    self.canopy_vitality_ratio > 0.0
                    and best_cell.energy > 0.0
                    and best_cell.delta_energy < self.canopy_vitality_ratio * best_cell.energy
                )
            )
            should_percolate = (best_cell is None) or (
                (hop_idx == 0 or gap_opened)
                and (best_raw_score < opaque_th or incumbent_permeable)
            )

            if should_percolate:
                if self._has_allowed_spore(allowed_frozen):
                    spore_bank_scans += 1
                    if best_cell is None:
                        min_resonance = self.germination_threshold
                        min_rank_score: float | None = None
                    elif eff_rw > 0.0 and math.isfinite(t_ref):
                        margin = 0.0 if best_cell.rejection_count > 0 else self.spore_breakthrough_margin
                        min_resonance = self.germination_threshold
                        min_rank_score = best_rank_score + margin
                    else:
                        margin = 0.0 if best_cell.rejection_count > 0 else self.spore_breakthrough_margin
                        min_resonance = max(self.germination_threshold, best_raw_score + margin)
                        min_rank_score = None
                    germinated = self._percolate_to_spores(
                        q,
                        budget,
                        visited_origins=visited_origins,
                        visited_cells=visited_cells,
                        min_resonance=min_resonance,
                        max_results=1,
                        mutate=not read_only,
                        allowed_cell_ids=allowed_frozen,
                        recency_weight=eff_rw,
                        recency_half_life_days=eff_rhl,
                        t_ref=t_ref,
                        min_rank_score=min_rank_score,
                    )
                else:
                    germinated = []
                if germinated:
                    best_cell = germinated[0]
                    germinated_flag = True
                    gap_opened = True
                    if not read_only:
                        self._ensure_cache()
                        if allowed_frozen is not None:
                            disallowed_active_mask = self._build_disallowed_active_mask(allowed_frozen)
                elif best_cell is None:
                    break

            pre_receptor = best_cell.receptor_vec.copy()
            cos_align = float(np.clip(np.dot(q, pre_receptor), -1.0, 1.0))
            receptor_absorption = max(0.0, cos_align)
            core_sufficiency = max(0.0, float(np.dot(q, best_cell.core_vec)))
            fidelity = max(0.25, float(np.dot(pre_receptor, best_cell.core_vec)))
            selected_routing_score = (
                core_sufficiency
                * self._recency_multiplier_scalar(best_cell.created_epoch(), t_ref, eff_rw, eff_rhl)
                if germinated_flag
                else best_rank_score
            )

            if hop_idx == 0:
                hop0_score = best_raw_score if not germinated_flag else core_sufficiency
                hop0_mature_and_thriving = (
                    best_cell.energy >= self.hop_stop_maturity_ratio * self.max_energy
                    and (
                        self.canopy_vitality_ratio <= 0.0
                        or best_cell.delta_energy >= self.canopy_vitality_ratio * best_cell.energy
                    )
                )
                hop0_saturated = (
                    use_adaptive_stop
                    and canopy_differentiated
                    and (not germinated_flag)
                    and (best_cell.rejection_count < 2)
                    and hop0_mature_and_thriving
                    and (hop0_score >= opaque_th + self.hop_stop_saturation_margin)
                    and ((receptor_absorption - core_sufficiency) >= self.hop_stop_adapt_margin)
                )

            effective_sufficiency = max(core_sufficiency, receptor_absorption * fidelity)
            proposed_payout = budget * max(0.2, effective_sufficiency)

            proposals.append(
                QueryHopProposal(
                    cell=best_cell,
                    hop_query=q.copy(),
                    pre_receptor=pre_receptor,
                    cos_align=cos_align,
                    proposed_payout=proposed_payout,
                    germinated_from_spore=germinated_flag,
                    routing_score=float(selected_routing_score),
                )
            )
            visited_cells.add(best_cell.cell_id)
            if best_cell.origin_id is not None:
                visited_origins.add(best_cell.origin_id)

            # Register satisfied immutable core into GS orthogonal basis (never let composite-drifted receptors erase complements)
            _append_gs_basis(best_cell.core_vec)

            if cone_axis is not None:
                # Cone-Preserving Tangent Gram-Schmidt:
                # Preserves the shared language cone axis while strictly orthogonalizing semantic
                # differences on the tangent hyperplane (scaled to q0_tan norm so residual topics aren't drowned).
                q_tan_res = q0_tan.copy()
                for b_vec in satisfied_basis:
                    q_tan_res = q_tan_res - float(np.dot(q_tan_res, b_vec)) * b_vec

                q0_tan_norm = float(np.linalg.norm(q0_tan))
                tan_res_norm = float(np.linalg.norm(q_tan_res))
                gamma = float(np.clip(self.residual_damping, 0.0, 1.0))
                if tan_res_norm > 0.08 and q0_tan_norm > 1e-6:
                    q_tan_res_scaled = q_tan_res * (q0_tan_norm / tan_res_norm)
                    blended = c0 * cone_axis + (1.0 - gamma) * q0_tan + gamma * q_tan_res_scaled
                else:
                    blended = c0 * cone_axis + (1.0 - gamma) * q0_tan + gamma * q_tan_res
                q = normalize(blended)
            else:
                # Isotropic space: pure orthogonal residual projection
                ortho_res = q.copy()
                if receptor_absorption > core_sufficiency:
                    ortho_res = ortho_res - receptor_absorption * pre_receptor
                for b_vec in satisfied_basis:
                    ortho_res = ortho_res - float(np.dot(ortho_res, b_vec)) * b_vec
                res_norm = float(np.linalg.norm(ortho_res))

                if self.residual_damping >= 0.999:
                    if res_norm < 0.15:
                        break
                    q = (ortho_res / res_norm).astype(np.float32, copy=False)
                else:
                    gamma = float(np.clip(self.residual_damping, 0.0, 1.0))
                    blended = (1.0 - gamma) * q0 + gamma * ortho_res
                    q = normalize(blended)
            budget *= self.budget_decay

        return QueryTrace(
            initial_pulse=pulse,
            proposals=proposals,
            read_only=read_only,
            hops_executed=hops_executed,
            spore_bank_scans=spore_bank_scans,
            allowed_cell_ids=allowed_frozen,
        )

    def _opaque_threshold(self) -> float:
        """Strong-claim / opaque-canopy threshold shared by transmittance and immune attribution."""
        return max(
            self.canopy_absorption_threshold,
            min(0.85, self.germination_threshold + self.canopy_transmittance_margin),
        )

    @staticmethod
    def _tangent_unit(vec: Vector, cone_axis: Vector | None) -> Vector:
        """Project a unit vector onto the hyperplane orthogonal to cone_axis and normalize."""
        if cone_axis is None:
            return normalize(vec)
        tan = vec - float(np.dot(vec, cone_axis)) * cone_axis
        tan_norm = float(np.linalg.norm(tan))
        if tan_norm > 1e-6:
            return (tan / tan_norm).astype(np.float32, copy=False)
        return normalize(vec)

    def _sporulate_cell(self, cell: KnowledgeCell) -> None:
        """Transition a cell to dormant SPORE while preserving SporePurityInv."""
        was_active = cell.state == CellState.ACTIVE
        cell.energy = 0.0
        cell.delta_energy = 0.0
        cell.motility = 0.0
        cell.state = CellState.SPORE
        cell.tubes.clear()
        cell.shear_strain = 0.0
        cell.adoption_count = 0
        cell.home_query_vec = None
        cell.home_core_affinity = -1.0
        cell.dormant_sleep_cycles = 0
        if cell.mean_shear_vec is not None:
            cell.mean_shear_vec = np.zeros(cell.dim, dtype=np.float32)
        if cell.strain_dipole is not None:
            cell.strain_dipole = np.zeros(cell.dim, dtype=np.float32)
        if not self._cache_dirty and was_active:
            self._soa_remove_active(cell.cell_id)
            self._soa_add_spore(cell)
        elif not self._cache_dirty and cell.cell_id not in self._spore_index:
            self._cache_dirty = True

    def _purge_incoming_tubes(self, dead_ids: set[str]) -> None:
        """Remove dangling incoming mycelial tubes pointing to newly sporulated cells."""
        if not dead_ids:
            return
        for other in self.cells.values():
            if other.tubes:
                for tid in list(other.tubes.keys()):
                    if tid in dead_ids:
                        del other.tubes[tid]

    def settle_feedback(
        self,
        trace: QueryTrace,
        adoption_weights: Mapping[str, float] | None = None,
        *,
        rejection_penalty: float = 0.08,
        ltd_factor: float = 0.45,
    ) -> Dict[str, float]:
        """Phase 2 of credit-assigned retrieval: reward adopted cells and penalize cuckoo free-riders."""
        if trace.read_only:
            raise ValueError("Cannot settle feedback on a read_only QueryTrace")
        if trace.settled:
            raise ValueError("QueryTrace has already been settled")
        if not math.isfinite(rejection_penalty) or rejection_penalty < 0.0:
            raise ValueError(
                f"rejection_penalty must be finite and >= 0.0, got {rejection_penalty}"
            )
        if not math.isfinite(ltd_factor) or not (0.0 <= ltd_factor <= 1.0):
            raise ValueError(f"ltd_factor must be finite and in [0.0, 1.0], got {ltd_factor}")
        trace.settled = True

        settled_payouts: Dict[str, float] = {}
        last_adopted_cell: KnowledgeCell | None = None
        last_adopted_payout: float = 0.0
        adopted_records: List[Tuple[KnowledgeCell, float]] = []
        adopted_origins: set[str] = set()
        newly_sporulated: set[str] = set()
        opaque_th = self._opaque_threshold()
        q0 = normalize(trace.initial_pulse.vec)
        self._ensure_cache()
        cone_axis = self._active_cone_axis if self.cone_preserving else None

        # Pre-pass: resolve per-hop adoption weights and adopted winner tangent niches
        prop_weights: List[float] = []
        trace_winners: List[KnowledgeCell] = []
        for prop in trace.proposals:
            cell = prop.cell
            if cell.state != CellState.ACTIVE:
                prop_weights.append(0.0)
                continue
            if adoption_weights is None:
                w = 1.0
            elif cell.cell_id in adoption_weights:
                w = float(adoption_weights[cell.cell_id])
            elif cell.origin_id and cell.origin_id in adoption_weights:
                w = float(adoption_weights[cell.origin_id])
            else:
                w = 0.0
            w = max(0.0, min(2.0, w))
            prop_weights.append(w)
            if w > 0.05:
                trace_winners.append(cell)

        winner_tans = [self._tangent_unit(w_cell.core_vec, cone_axis) for w_cell in trace_winners]

        for idx, (prop, weight) in enumerate(zip(trace.proposals, prop_weights)):
            cell = prop.cell
            # Guard against interleaved sporulation between propose_chain and settle_feedback
            if cell.state != CellState.ACTIVE:
                settled_payouts[cell.cell_id] = 0.0
                continue

            if weight > 0.05:
                cell.rejection_count = max(0, cell.rejection_count - 1)
                cell.adoption_count += 1
                q0_core = float(np.clip(np.dot(q0, cell.core_vec), -1.0, 1.0))
                if cell.home_query_vec is None or q0_core > cell.home_core_affinity + 0.03:
                    cell.home_query_vec = q0.copy()
                    cell.home_core_affinity = q0_core
                elif q0_core >= cell.home_core_affinity - 0.05:
                    cell.home_query_vec = normalize(0.7 * cell.home_query_vec + 0.3 * q0).copy()
                    cell.home_core_affinity = max(cell.home_core_affinity, q0_core)

                payout = weight * prop.proposed_payout
                cell.energy = min(cell.energy + payout, self.max_energy)
                cell.delta_energy = min(cell.delta_energy + payout, 1.5 * self.max_energy)

                shear = 1.0 - prop.cos_align
                cell.motility = min(1.0, cell.motility + 0.25 * shear)

                self._accumulate_bipolar_strain(cell, prop.hop_query, prop.cos_align, payout)
                self._update_receptor_vectorized(cell, prop.hop_query, payout)

                if last_adopted_cell is not None and last_adopted_cell.cell_id != cell.cell_id:
                    flux = math.sqrt(last_adopted_payout * payout)
                    self._reinforce_tube(last_adopted_cell, cell.cell_id, flux)

                last_adopted_cell = cell
                last_adopted_payout = payout
                adopted_records.append((cell, payout))
                adopted_origins.add(cell.origin_id or cell.cell_id)
                settled_payouts[cell.cell_id] = payout

                if self.enable_speciation:
                    self._maybe_speciate(cell)
            else:
                settled_payouts[cell.cell_id] = 0.0
                if idx > 0:
                    upstream = trace.proposals[idx - 1].cell
                    if cell.cell_id in upstream.tubes:
                        new_w = upstream.tubes[cell.cell_id] * ltd_factor
                        if new_w < self.min_tube_weight:
                            del upstream.tubes[cell.cell_id]
                        else:
                            upstream.tubes[cell.cell_id] = new_w

                # Adaptive immune attribution: penalize only genuine false claimants
                # (Hop-0 hijackers, failed spore breakthroughs, or cells claiming >= opaque_th
                # alignment to q0 or q_hop), sparing weak non-germinated Hop-1+ bystanders
                # from collateral eviction even when Hop 0 was a rejected cuckoo hijacker.
                q0_align = float(np.clip(np.dot(q0, prop.pre_receptor), -1.0, 1.0))
                claimant_align = max(prop.cos_align, q0_align)
                is_false_claimant = (
                    idx == 0
                    or prop.germinated_from_spore
                    or claimant_align >= opaque_th
                )
                if not is_false_claimant:
                    continue

                # Peripheral Immune Self-Tolerance (Issue #31):
                # 1. If a proven specialist is rejected on its OWN home epitope (e.g., an outdated v1
                #    whose spec changed), immediately revoke tolerance so immune eviction proceeds.
                # 2. Otherwise, a thriving proven specialist (adoption_count >= 1 and thriving vitality)
                #    pulled into an unrelated boilerplate query's off-niche candidate slot recoils its
                #    receptor back toward core_vec without incurring autoimmune friendly-fire strikes.
                on_home_epitope = (
                    cell.home_query_vec is not None
                    and float(np.clip(np.dot(q0, cell.home_query_vec), -1.0, 1.0)) >= self.home_epitope_threshold
                )
                if on_home_epitope and cell.adoption_count > 0:
                    cell.adoption_count = 0

                has_active_tolerance = (
                    cell.adoption_count >= 1
                    and cell.energy > 0.0
                    and (
                        self.canopy_vitality_ratio <= 0.0
                        or cell.delta_energy >= self.canopy_vitality_ratio * cell.energy
                    )
                )
                q0_core = float(np.clip(np.dot(q0, cell.core_vec), -1.0, 1.0))
                c_tan = self._tangent_unit(cell.core_vec, cone_axis)
                same_niche_as_winner = any(
                    float(np.dot(c_tan, wt)) >= self.immune_niche_overlap for wt in winner_tans
                )
                is_off_niche_specialist = (
                    (not prop.germinated_from_spore)
                    and has_active_tolerance
                    and (not on_home_epitope)
                    and (not same_niche_as_winner)
                    and (
                        (idx > 0 and len(trace_winners) > 0)
                        or (idx == 0 and len(trace_winners) == 0 and q0_core < opaque_th)
                    )
                )
                recoil_step = min(1.0, 2.5 * self.honesty_spring)
                if is_off_niche_specialist:
                    recoil = normalize(
                        cell.receptor_vec + recoil_step * (cell.core_vec - cell.receptor_vec)
                    )
                    cell.receptor_vec = recoil
                    self._ensure_cache()
                    c_idx = self._active_index.get(cell.cell_id)
                    if c_idx is not None:
                        self._active_receptors[c_idx] = recoil
                    continue

                cell.rejection_count += 1
                if prop.germinated_from_spore:
                    self._sporulate_cell(cell)
                    newly_sporulated.add(cell.cell_id)
                else:
                    recoil = normalize(
                        cell.receptor_vec + recoil_step * (cell.core_vec - cell.receptor_vec)
                    )
                    cell.receptor_vec = recoil
                    self._ensure_cache()
                    c_idx = self._active_index.get(cell.cell_id)
                    if c_idx is not None:
                        self._active_receptors[c_idx] = recoil

                    cell.energy -= rejection_penalty * cell.rejection_count
                    if cell.energy <= 0.0 or cell.rejection_count >= 3:
                        self._sporulate_cell(cell)
                        newly_sporulated.add(cell.cell_id)

        # Gause competitive niche displacement in energy space:
        # When a cell wins adoption, non-adopted active rivals occupying the exact same
        # semantic core niche (cos(core_rival, core_winner) > displacement_threshold)
        # yield energy without incurring false immune rejection strikes.
        if self.competitive_displacement > 0.0 and adopted_records:
            self._ensure_cache()
            if self._active_cells:
                denom = 1.0 - self.displacement_threshold
                for winner, payout in adopted_records:
                    if payout <= 0.0 or not self._active_cells:
                        continue
                    core_sims = self._matvec(self._active_cores, winner.core_vec)
                    rival_indices = np.flatnonzero(core_sims > self.displacement_threshold)
                    # Snapshot (rival, sim) before mutating active SoA via _sporulate_cell
                    rivals = [
                        (self._active_cells[int(r_idx)], float(core_sims[int(r_idx)]))
                        for r_idx in rival_indices
                    ]
                    for rival, sim_val in rivals:
                        if rival.state != CellState.ACTIVE:
                            continue
                        if trace.allowed_cell_ids is not None and rival.cell_id not in trace.allowed_cell_ids:
                            continue
                        if (rival.origin_id or rival.cell_id) in adopted_origins:
                            continue
                        overlap_frac = (sim_val - self.displacement_threshold) / denom
                        rival.energy -= self.competitive_displacement * overlap_frac * payout
                        if rival.energy <= 0.0:
                            self._sporulate_cell(rival)
                            newly_sporulated.add(rival.cell_id)

        if newly_sporulated:
            self._purge_incoming_tubes(newly_sporulated)

        return settled_payouts

    def dispatch_query(self, pulse: QueryPulse, max_hops: int = 3) -> List[KnowledgeCell]:
        """Single-call open-loop query dispatch (equivalent to propose_chain + full settlement)."""
        trace = self.propose_chain(pulse, max_hops=max_hops)
        self.settle_feedback(trace, adoption_weights=None)
        return trace.cells

    def _select_best_active_cell(
        self,
        q: Vector,
        prev: KnowledgeCell | None,
        visited_cells: set[str],
        visited_origins: set[str],
        disallowed_mask: np.ndarray | None = None,
        *,
        recency_weight: float = 0.0,
        recency_half_life_days: float = 30.0,
        t_ref: float = math.nan,
    ) -> Tuple[KnowledgeCell | None, float, float]:
        if not self._active_cells:
            return None, 0.0, 0.0

        # Single BLAS SGEMV pass over all active receptors and cores (row-sliced when avoiding BLAS/ONNX thread contention)
        receptor_matches = np.maximum(0.0, self._matvec(self._active_receptors, q))
        core_matches = np.maximum(0.0, self._matvec(self._active_cores, q))
        scores = 0.6 * receptor_matches + 0.4 * core_matches

        # Sparse O(degree) mycelial tube boost from previous hop
        # In anisotropic dense cones, apply tanh saturation so strong tubes cannot hijack narrow cosine bands.
        if prev is not None and prev.tubes:
            in_dense_cone = self.cone_preserving and self._active_cone_axis is not None
            for target_id, weight in prev.tubes.items():
                t_idx = self._active_index.get(target_id)
                if t_idx is not None:
                    gain = self.tube_boost_scale * math.tanh(weight) if in_dense_cone else weight
                    scores[t_idx] *= 1.0 + gain

        # Apply optional temporal/tag allowlist mask AFTER tube boosts so disallowed cells cannot bypass via tubes
        if disallowed_mask is not None:
            scores[disallowed_mask] = -1.0

        # O(hops) masking of already visited cells and sibling clones sharing the same origin document
        for cid in visited_cells:
            c_idx = self._active_index.get(cid)
            if c_idx is not None:
                scores[c_idx] = -1.0
        for oid in visited_origins:
            for c_idx in self._active_origin_to_indices.get(oid, ()):
                scores[c_idx] = -1.0

        if recency_weight <= 0.0 or not math.isfinite(t_ref):
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            if best_score < 0.0 or best_score <= self.canopy_absorption_threshold:
                return None, max(0.0, best_score), 0.0
            return self._active_cells[best_idx], best_score, best_score

        # Semantic-gated recency: only cells clearing raw canopy_absorption_threshold receive freshness boost
        eligible_idxs = np.flatnonzero(scores > self.canopy_absorption_threshold)
        if eligible_idxs.size == 0:
            best_raw = float(np.max(scores))
            return None, max(0.0, best_raw), 0.0
        elig_epochs = self._active_epochs[eligible_idxs]
        finite_mask = np.isfinite(elig_epochs)
        fresh = np.zeros(eligible_idxs.size, dtype=np.float64)
        if np.any(finite_mask):
            dt_days = np.maximum(0.0, (t_ref - elig_epochs[finite_mask]) / 86400.0)
            fresh[finite_mask] = np.power(2.0, -dt_days / recency_half_life_days)
        rank_vals = scores[eligible_idxs].astype(np.float64) * (1.0 + recency_weight * fresh)
        rel_best = int(np.argmax(rank_vals))
        best_idx = int(eligible_idxs[rel_best])
        return self._active_cells[best_idx], float(scores[best_idx]), float(rank_vals[rel_best])

    def _accumulate_bipolar_strain(
        self,
        cell: KnowledgeCell,
        q: Vector,
        cos_align: float,
        payout: float,
    ) -> None:
        """Detect true multi-context tearing via parallel-transported orthogonal bipolar bounce.

        In anisotropic dense cones, distinct contexts sharing a document still share a positive
        common drift axis (global cone + query/doc modality gap + honesty-spring lag). Projecting
        previous tangent moments onto T_r S^{d-1} and subtracting the local common axis mu_hat
        isolates pure opposing context pull (±v_diff) without false speciation on unidirectional
        vocabulary drift or high-cosine paraphrase jitter.
        """
        r = cell.receptor_vec
        # Recompute alignment against current receptor_vec so interleaved settlements stay strictly tangent
        cos_now = float(np.clip(np.dot(q, r), -1.0, 1.0))
        tangent = q - cos_now * r
        tan_norm = float(np.linalg.norm(tangent))
        decay = self.strain_ema_decay

        assert cell.mean_shear_vec is not None
        assert cell.strain_dipole is not None

        if tan_norm < 1e-6:
            cell.shear_strain *= 1.0 - decay
            cell.mean_shear_vec *= 1.0 - decay
            cell.strain_dipole *= 1.0 - decay
            return

        # 1. Parallel transport prior tangent moments onto current hyperplane T_r S^{d-1}
        s_tan = cell.mean_shear_vec - float(np.dot(cell.mean_shear_vec, r)) * r
        d_tan = cell.strain_dipole - float(np.dot(cell.strain_dipole, r)) * r
        s_norm = float(np.linalg.norm(s_tan))
        d_norm = float(np.linalg.norm(d_tan))

        # 2. Subtract local common forward drift axis to remove cone/modality/spring-lag bias
        long_tear = 0.0
        if s_norm > 1e-6:
            mu_hat = s_tan / s_norm
            p_par = float(np.dot(tangent, mu_hat))
            if p_par < 0.0:
                long_tear = -p_par
                dev = tangent
            else:
                dev = tangent - p_par * mu_hat
        else:
            dev = tangent

        # 3. Hookean quadratic elastic tear with paraphrase-jitter deadzone (0.14 suppresses
        #    same-context paraphrase ping-pong cos >= 0.80 while passing true polysemous pulls)
        dev_norm = float(np.linalg.norm(dev))
        trans_tear = 0.0
        if d_norm > 1e-6 and dev_norm > 1e-6:
            proj_dip = float(np.dot(dev, d_tan)) / d_norm
            if proj_dip < 0.0:
                raw_bounce = (-proj_dip) * max(dev_norm, d_norm)
                trans_tear = 1.80 * max(0.0, raw_bounce - 0.14)

        opposing_tear = max(long_tear, trans_tear)

        # Proper convex EMA (0 < alpha <= 0.5) prevents steady-state strain over-amplification
        alpha = min(0.50, max(0.20, decay * max(0.50, min(1.50, payout))))
        cell.shear_strain = (1.0 - alpha) * cell.shear_strain + alpha * opposing_tear

        # Update signed mean lateral pull on current tangent plane
        cell.mean_shear_vec = ((1.0 - decay) * s_tan + decay * tangent).astype(np.float32, copy=False)

        # Orient strain_dipole toward latest pull pole so opposing bounces reinforce true split axis
        aligned_prev = -d_tan if (d_norm > 1e-6 and float(np.dot(dev, d_tan)) < 0.0) else d_tan
        cell.strain_dipole = ((1.0 - decay) * aligned_prev + decay * dev).astype(np.float32, copy=False)

    def _update_receptor_vectorized(self, cell: KnowledgeCell, q: Vector, payout: float) -> None:
        """Rule 2: Vectorized 3-force receptor update with O(1) in-place SoA row sync."""
        self._ensure_cache()
        cell_idx = self._active_index.get(cell.cell_id)

        repulsion = np.zeros_like(cell.receptor_vec)
        if self._active_receptors.shape[0] > 1:
            overlaps = self._matvec(self._active_receptors, cell.receptor_vec)
            if cell_idx is not None:
                overlaps[cell_idx] = -1.0
            mask = overlaps > self.gause_threshold
            if np.any(mask):
                weights = (overlaps[mask] - self.gause_threshold)[:, np.newaxis]
                diffs = self._active_receptors[mask] - cell.receptor_vec
                repulsion = np.sum(weights * diffs, axis=0)

        updated = (
            cell.receptor_vec
            + self.drift_lr * payout * (q - cell.receptor_vec)
            - self.gause_repulsion * repulsion
            - self.honesty_spring * (cell.receptor_vec - cell.core_vec)
        )
        new_receptor = normalize(updated)
        cell.receptor_vec = new_receptor
        if cell_idx is not None:
            self._active_receptors[cell_idx] = new_receptor

    def _maybe_speciate(self, cell: KnowledgeCell) -> KnowledgeCell | None:
        """Rule 2b: Mitotic clonal speciation when high energy meets persistent bipolar strain."""
        if (
            cell.energy < self.split_energy_threshold
            or cell.shear_strain < self.split_strain_threshold
        ):
            return None

        assert cell.strain_dipole is not None
        dipole_norm = float(np.linalg.norm(cell.strain_dipole))
        if dipole_norm < 1e-5:
            return None

        origin = cell.origin_id or cell.cell_id
        active_siblings = sum(
            1
            for c in self.cells.values()
            if c.origin_id == origin and c.state == CellState.ACTIVE
        )
        if active_siblings >= self.max_clones_per_doc:
            return None

        axis = (cell.strain_dipole / dipole_norm).astype(np.float32)
        r_pos = normalize(cell.receptor_vec + self.split_separation * axis)
        r_neg = normalize(cell.receptor_vec - self.split_separation * axis)

        # Energy conservation: divide ATP equally and reset bipolar strain on both specialized daughter cells
        half_energy = 0.5 * cell.energy
        cell.energy = half_energy
        cell.delta_energy = half_energy
        cell.receptor_vec = r_pos
        cell.generation += 1
        cell.shear_strain = 0.0
        cell.mean_shear_vec = np.zeros(cell.dim, dtype=np.float32)
        cell.strain_dipole = np.zeros(cell.dim, dtype=np.float32)

        seq = self._clone_seq.get(origin, 0) + 1
        while f"{origin}#clone{seq}" in self.cells:
            seq += 1
        self._clone_seq[origin] = seq
        clone_id = f"{origin}#clone{seq}"

        # Partition outgoing mycelial tubes toward whichever daughter receptor aligns better with downstream partner
        parent_tubes: Dict[str, float] = {}
        clone_tubes: Dict[str, float] = {}
        for target_id, weight in cell.tubes.items():
            partner = self.cells.get(target_id)
            if partner is None:
                continue
            if float(np.dot(r_neg, partner.receptor_vec)) > float(np.dot(r_pos, partner.receptor_vec)):
                clone_tubes[target_id] = weight
            else:
                parent_tubes[target_id] = weight
        cell.tubes = parent_tubes

        clone = KnowledgeCell(
            cell_id=clone_id,
            content=cell.content,
            core_vec=cell.core_vec,
            receptor_vec=r_neg,
            origin_id=origin,
            generation=cell.generation,
            motility=max(0.6, cell.motility),
            energy=half_energy,
            state=CellState.ACTIVE,
            tubes=clone_tubes,
            delta_energy=half_energy,
            adoption_count=cell.adoption_count,
            home_query_vec=cell.home_query_vec.copy() if cell.home_query_vec is not None else None,
            home_core_affinity=cell.home_core_affinity,
            created_at=cell.created_at,
            tags=cell.tags,
        )
        self.cells[clone_id] = clone
        if not self._cache_dirty:
            p_idx = self._active_index.get(cell.cell_id)
            if p_idx is not None:
                self._active_receptors_buf[p_idx] = r_pos
            self._soa_add_active(clone)
        return clone

    # ------------------------------------------------------------------
    # Rule 3: Physarum Tube Capacity, Nutrient Reflux, Rent & Spores
    # ------------------------------------------------------------------

    def _reinforce_tube(self, source: KnowledgeCell, target_id: str, flux: float) -> None:
        """Superlinear Hill-type Physarum conductance growth with homeostatic capacity cap."""
        if flux <= 0.0 or source.cell_id == target_id or source.state != CellState.ACTIVE:
            return
        target = self.cells.get(target_id)
        if target is None or target.state != CellState.ACTIVE:
            return
        if source.origin_id and target.origin_id and source.origin_id == target.origin_id:
            return
        j_gamma = flux ** self.tube_gamma
        k_gamma = self.tube_half_flux ** self.tube_gamma
        delta_d = self.tube_growth_rate * (j_gamma / (k_gamma + j_gamma + 1e-12))
        source.tubes[target_id] = source.tubes.get(target_id, 0.0) + delta_d
        self._enforce_tube_capacity(source)

    def _enforce_tube_capacity(self, cell: KnowledgeCell) -> None:
        """Enforce max outgoing degree and total conductance budget sum_j D_ij <= C_max."""
        if not cell.tubes:
            return
        if len(cell.tubes) > self.max_tubes_per_cell:
            top_items = sorted(cell.tubes.items(), key=lambda kv: kv[1], reverse=True)[
                : self.max_tubes_per_cell
            ]
            cell.tubes = dict(top_items)

        total = sum(cell.tubes.values())
        if total > self.max_tube_capacity and total > 1e-12:
            scale = self.max_tube_capacity / total
            for k in cell.tubes:
                cell.tubes[k] *= scale

    def _percolate_to_spores(
        self,
        residual_q: Vector,
        leaked_budget: float,
        visited_origins: set[str] | None = None,
        visited_cells: set[str] | None = None,
        *,
        min_resonance: float | None = None,
        max_results: int | None = None,
        mutate: bool = True,
        allowed_cell_ids: AbstractSet[str] | None = None,
        recency_weight: float = 0.0,
        recency_half_life_days: float = 30.0,
        t_ref: float = math.nan,
        min_rank_score: float | None = None,
    ) -> List[KnowledgeCell]:
        """Rule 3b: Vectorized canopy-gap superbloom germination of dormant spores."""
        self._ensure_cache()
        if not self._spore_cells:
            return []
        if allowed_cell_ids is not None and len(allowed_cell_ids) == 0:
            return []

        threshold = self.germination_threshold if min_resonance is None else float(min_resonance)
        limit = self.max_germinate_per_pulse if max_results is None else max(1, int(max_results))
        use_recency = recency_weight > 0.0 and math.isfinite(t_ref)

        active_by_origin: Dict[str, int] = {
            oid: len(idxs) for oid, idxs in self._active_origin_to_indices.items()
        }

        def _select_from_candidates(
            candidates: Sequence[Tuple[KnowledgeCell, float, float]],
        ) -> List[KnowledgeCell]:
            selected: List[KnowledgeCell] = []
            seen_ids: set[str] = set()
            local_by_origin = dict(active_by_origin)
            for sp, raw_score, rank_score in candidates:
                if allowed_cell_ids is not None and sp.cell_id not in allowed_cell_ids:
                    continue
                if sp.cell_id in seen_ids:
                    continue
                seen_ids.add(sp.cell_id)
                if visited_cells and sp.cell_id in visited_cells:
                    continue
                if visited_origins and sp.origin_id in visited_origins:
                    continue
                oid = sp.origin_id or sp.cell_id
                if local_by_origin.get(oid, 0) >= self.max_clones_per_doc:
                    continue
                # Adaptive immune memory: quarantine spores repeatedly rejected by credit assignment
                if sp.rejection_count >= 2:
                    continue
                if sp.rejection_count == 1:
                    probation_th = min(0.99, self._opaque_threshold() + self.probation_breakthrough_margin)
                    if raw_score < probation_th:
                        continue
                if min_rank_score is not None and rank_score < min_rank_score:
                    continue
                selected.append(sp)
                local_by_origin[oid] = local_by_origin.get(oid, 0) + 1
                if len(selected) >= limit:
                    break
            return selected

        awakened: List[KnowledgeCell] = []
        if self._spore_index_backend is not None:
            n_spores = len(self._spore_cells)
            search_k = min(n_spores, max(limit * 16, 64))
            while True:
                hits = self._spore_index_backend.search(residual_q, threshold=threshold, top_k=search_k)
                candidates: List[Tuple[KnowledgeCell, float, float]] = []
                for cid, score in hits:
                    if allowed_cell_ids is not None and cid not in allowed_cell_ids:
                        continue
                    sp = self.cells.get(cid)
                    if sp is not None and sp.state == CellState.SPORE and score >= threshold:
                        raw_s = float(score)
                        rank_s = (
                            raw_s
                            * self._recency_multiplier_scalar(
                                sp.created_epoch(), t_ref, recency_weight, recency_half_life_days
                            )
                            if use_recency
                            else raw_s
                        )
                        candidates.append((sp, raw_s, rank_s))
                if use_recency and candidates:
                    candidates.sort(key=lambda item: -item[2])
                awakened = _select_from_candidates(candidates)
                if len(hits) < search_k or search_k >= n_spores:
                    break
                if len(awakened) >= limit:
                    if not use_recency:
                        break
                    # Check whether any unvisited ANN tail entry could still beat the weakest selected rank_score
                    tail_upper = float(hits[-1][1]) * (1.0 + recency_weight)
                    worst_sel = min(
                        (r for sp, _, r in candidates if sp in awakened),
                        default=0.0,
                    )
                    if tail_upper < worst_sel:
                        break
                search_k = min(n_spores, search_k * 4)
        else:
            if allowed_cell_ids is not None and len(allowed_cell_ids) < len(self._spore_cells) // 4:
                cand_idxs = sorted(
                    self._spore_index[cid] for cid in allowed_cell_ids if cid in self._spore_index
                )
                if not cand_idxs:
                    return []
                sub_res = self._matvec(self._spore_cores[cand_idxs], residual_q)
                sub_hits = np.flatnonzero(sub_res >= threshold)
                if sub_hits.size == 0:
                    return []
                if use_recency:
                    hit_global = [cand_idxs[int(pos)] for pos in sub_hits]
                    hit_epochs = self._spore_epochs[hit_global]
                    finite_m = np.isfinite(hit_epochs)
                    fresh = np.zeros(sub_hits.size, dtype=np.float64)
                    if np.any(finite_m):
                        dt_d = np.maximum(0.0, (t_ref - hit_epochs[finite_m]) / 86400.0)
                        fresh[finite_m] = np.power(2.0, -dt_d / recency_half_life_days)
                    rank_arr = sub_res[sub_hits].astype(np.float64) * (1.0 + recency_weight * fresh)
                    order_rel = np.argsort(-rank_arr, kind="stable")
                    candidates = [
                        (
                            self._spore_cells[hit_global[int(k)]],
                            float(sub_res[int(sub_hits[int(k)])]),
                            float(rank_arr[int(k)]),
                        )
                        for k in order_rel
                    ]
                else:
                    order = sub_hits[np.argsort(-sub_res[sub_hits], kind="stable")]
                    candidates = [
                        (self._spore_cells[cand_idxs[int(pos)]], float(sub_res[int(pos)]), float(sub_res[int(pos)]))
                        for pos in order
                    ]
                awakened = _select_from_candidates(candidates)
            else:
                resonances = self._matvec(self._spore_cores, residual_q)
                hit_indices = np.flatnonzero(resonances >= threshold)
                if hit_indices.size == 0:
                    return []
                if allowed_cell_ids is not None:
                    hit_indices = np.array(
                        [int(idx) for idx in hit_indices if self._spore_cells[int(idx)].cell_id in allowed_cell_ids],
                        dtype=np.intp,
                    )
                    if hit_indices.size == 0:
                        return []
                if use_recency:
                    hit_epochs = self._spore_epochs[hit_indices]
                    finite_m = np.isfinite(hit_epochs)
                    fresh = np.zeros(hit_indices.size, dtype=np.float64)
                    if np.any(finite_m):
                        dt_d = np.maximum(0.0, (t_ref - hit_epochs[finite_m]) / 86400.0)
                        fresh[finite_m] = np.power(2.0, -dt_d / recency_half_life_days)
                    rank_arr = resonances[hit_indices].astype(np.float64) * (1.0 + recency_weight * fresh)
                    order_rel = np.argsort(-rank_arr, kind="stable")
                    candidates = [
                        (
                            self._spore_cells[int(hit_indices[int(k)])],
                            float(resonances[int(hit_indices[int(k)])]),
                            float(rank_arr[int(k)]),
                        )
                        for k in order_rel
                    ]
                else:
                    order = hit_indices[np.argsort(-resonances[hit_indices], kind="stable")]
                    candidates = [
                        (self._spore_cells[int(idx)], float(resonances[int(idx)]), float(resonances[int(idx)]))
                        for idx in order
                    ]
                awakened = _select_from_candidates(candidates)

        if not awakened:
            return []

        if mutate:
            for sp in awakened:
                sp.state = CellState.ACTIVE
                sp.energy = min(self.max_energy, max(0.6, leaked_budget))
                sp.delta_energy = sp.energy
                sp.motility = 0.9
                sp.dormant_sleep_cycles = 0
                sp.superseded_by = None
            if not self._cache_dirty:
                for sp in awakened:
                    self._soa_remove_spore(sp.cell_id)
                    self._soa_add_active(sp)
        return awakened

    def step_metabolism(self, dt: float = 1.0, block_size: int = 1024) -> None:
        """Rule 3: Wood-Wide-Web nutrient reflux, Physarum decay, crowding rent, and optional immune amnesty.

        Note: `amnesty_sleep_cycles` counts discrete `step_metabolism()` invocations with `dt > 0`.
        """
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0.0, got {dt}")
        if dt == 0.0:
            self.last_sleep_amnestied = 0
            return
        self._ensure_cache()
        active = list(self._active_cells)
        newly_sporulated: set[str] = set()
        if active:
            # 1. Bounded Wood-Wide-Web nutrient reflux (energy-conserving for arbitrary dt) & tube decay
            decay_factor = max(0.0, 1.0 - self.tube_decay * dt)
            reflux_deltas: Dict[str, float] = {c.cell_id: 0.0 for c in active}
            for c in active:
                outgoing_fluxes: List[Tuple[KnowledgeCell, float]] = []
                for target_id, weight in list(c.tubes.items()):
                    partner = self.cells.get(target_id)
                    if partner is None or partner.state != CellState.ACTIVE:
                        del c.tubes[target_id]
                        continue
                    if c.energy > partner.energy:
                        raw_flux = self.mycelial_reflux_rate * dt * weight * (c.energy - partner.energy)
                        if raw_flux > 0.0:
                            outgoing_fluxes.append((partner, raw_flux))

                    new_w = weight * decay_factor
                    if new_w < self.min_tube_weight:
                        del c.tubes[target_id]
                    else:
                        c.tubes[target_id] = new_w

                if outgoing_fluxes and c.energy > 0.0:
                    total_out = sum(f for _, f in outgoing_fluxes)
                    max_give = 0.5 * c.energy
                    scale = (max_give / total_out) if total_out > max_give else 1.0
                    for partner, raw_flux in outgoing_fluxes:
                        actual_flux = raw_flux * scale
                        reflux_deltas[c.cell_id] -= actual_flux
                        reflux_deltas[partner.cell_id] += actual_flux

            for c in active:
                c.energy += reflux_deltas[c.cell_id]
                c.energy = min(c.energy, self.max_energy)

            # 2. Block-vectorized similarity crowding (avoids O(N^2) Python loops & bounds peak memory)
            n_active = len(active)
            crowding = np.zeros(n_active, dtype=np.float32)
            if n_active > 1:
                receptors = self._active_receptors
                for start in range(0, n_active, block_size):
                    end = min(n_active, start + block_size)
                    # (B, d) @ (d, N) -> (B, N)
                    sim_block = receptors[start:end] @ receptors.T
                    excess = np.maximum(0.0, sim_block - self.rent_threshold)
                    # Subtract self-similarity excess on the diagonal of this block
                    diag_excess = max(0.0, 1.0 - self.rent_threshold)
                    crowding[start:end] = np.sum(excess, axis=1) - diag_excess

            # 3. Apply metabolism + congestion rent -> transition starved cells to dormant SPORE
            for idx, c in enumerate(active):
                cost = dt * (self.base_metabolism + self.congestion_rent * max(0.0, float(crowding[idx])))
                c.energy -= cost
                c.motility *= 0.92 ** dt
                c.delta_energy *= 0.85 ** dt
                if c.energy <= 0.0:
                    self._sporulate_cell(c)
                    newly_sporulated.add(c.cell_id)

            if newly_sporulated:
                self._purge_incoming_tubes(newly_sporulated)

        # 4. Rule 3c: Optional time-decayed immune amnesty for long-lived corpora.
        #    Quarantined spores (rejection_count >= 2) that remain dormant for `amnesty_sleep_cycles`
        #    sleep ticks decay by 1 strike toward probation (floor=1, never 0), giving unseen rare docs
        #    a strict high-bar probation retry without ever letting quarantined spores wake directly.
        amnestied = 0
        if self.amnesty_sleep_cycles > 0 and dt > 0.0:
            for sp in self._spore_cells:
                if sp.cell_id in newly_sporulated or sp.rejection_count < 2:
                    continue
                sp.dormant_sleep_cycles += 1
                if sp.dormant_sleep_cycles >= self.amnesty_sleep_cycles:
                    sp.rejection_count = max(1, sp.rejection_count - 1)
                    sp.dormant_sleep_cycles = 0
                    amnestied += 1
        self.last_sleep_amnestied = amnestied

    # ------------------------------------------------------------------
    # Rule 4: Sleep Replay & Synaptic Homeostasis Pruning
    # ------------------------------------------------------------------

    def run_sleep_replay(
        self,
        prune_threshold: float = 0.12,
        downscale_factor: float = 0.85,
        replay_delta_threshold: float = 0.10,
    ) -> int:
        """Rule 4: Compress multi-hop paths A -> B -> C into direct bypasses A -> C and downscale weak tubes."""
        self._ensure_cache()
        active = self._active_cells
        pre_existing_edges: Dict[str, set[str]] = {c.cell_id: set(c.tubes.keys()) for c in active}
        proposed_bypasses: List[Tuple[KnowledgeCell, str]] = []

        for a in active:
            if a.delta_energy < replay_delta_threshold:
                continue
            new_bypasses: Dict[str, float] = {}
            for b_id, w_ab in a.tubes.items():
                b = self.cells.get(b_id)
                if b is None or b.state != CellState.ACTIVE or w_ab < 0.2:
                    continue
                for c_id, w_bc in b.tubes.items():
                    c = self.cells.get(c_id)
                    if (
                        c is None
                        or c.state != CellState.ACTIVE
                        or c_id == a.cell_id
                        or c.origin_id == a.origin_id
                        or w_bc < 0.2
                        or c_id in a.tubes
                    ):
                        continue
                    candidate_w = 0.5 * min(w_ab, w_bc)
                    # Only synthesize bypasses that will survive homeostatic downscaling (NoPhantomBypassInv)
                    if candidate_w * downscale_factor < prune_threshold:
                        continue
                    if candidate_w > new_bypasses.get(c_id, 0.0):
                        new_bypasses[c_id] = candidate_w

            for c_id, w_ac in new_bypasses.items():
                a.tubes[c_id] = w_ac
                proposed_bypasses.append((a, c_id))
            if new_bypasses:
                self._enforce_tube_capacity(a)

        # Synaptic homeostasis downscaling & dangling-edge purge
        pruned_count = 0
        for cell in active:
            orig_targets = pre_existing_edges[cell.cell_id]
            for target_id in list(cell.tubes.keys()):
                partner = self.cells.get(target_id)
                if partner is None or partner.state != CellState.ACTIVE:
                    del cell.tubes[target_id]
                    if target_id in orig_targets:
                        pruned_count += 1
                    continue
                cell.tubes[target_id] *= downscale_factor
                if cell.tubes[target_id] < prune_threshold:
                    del cell.tubes[target_id]
                    if target_id in orig_targets:
                        pruned_count += 1

        # Count only newly created bypasses that actually survived capacity enforcement & downscaling
        bypasses_created = sum(1 for a, c_id in proposed_bypasses if c_id in a.tubes)
        self.last_sleep_pruned = pruned_count
        return bypasses_created
