"""Unit and regression tests for Issue #23: Adaptive Hop Early-Stopping (Rule 1b).

Verifies:
1. In a differentiated canopy (`active_ratio <= hop_stop_max_active_ratio`), a mature,
   thriving, query-adapted Hop-0 specialist stops early when Hop 1+ falls below both
   `opaque_th` and `hop_stop_ratio * hop0_score` without a mycelial tube — with bit-exact
   `read_only=True` vs `read_only=False` parity, honest `hops_executed == 1`, and zero
   spurious spore scans.
2. Uncompressed pools (`active_ratio > hop_stop_max_active_ratio`), cold-start / unadapted
   cells (`r == k`), young saplings (`energy < maturity * max_energy`), senescent incumbents
   (`delta_energy < vitality * energy`), heavily distrusted incumbents (`rejection_count >= 2`),
   and crisis spore germinations (`gap_opened == True`) NEVER early-stop.
3. Multi-hop protection: learned Physarum mycelial tubes (including 3-hop `c0 -> c1 -> c2`),
   strong complementary matches (`score >= opaque_th`), non-cliff matches
   (`hop_stop_ratio * hop0_score <= score < opaque_th`), and clearing `hop0_saturated` when
   an unconnected active cell clears the stop bar at Hop 1 all bypass premature truncation.
4. Exact `rejection_count == 1` boundary interaction with Issue #22 `incumbent_permeable`,
   per-call `adaptive_stop=False` override, strict finite domain validation, and
   `SwarmSnapshotStore` round-trip + pre-Issue-#23 legacy backward-compatible loading.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.models import CellState, QueryPulse, normalize
from ahs.storage import SwarmSnapshotStore
from ahs.swarm import AlluvialHolobiontSwarm


def _unit(dim: int, pairs: list[tuple[int, float]]) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for idx, val in pairs:
        v[idx] = val
    return normalize(v)


def _make_adapted_specialist_swarm(
    *,
    max_energy: float = 2.2,
    adaptive_hop_stopping: bool = True,
    num_dormant_spores: int = 4,
    hop_stop_max_active_ratio: float = 0.50,
) -> tuple[AlluvialHolobiontSwarm, np.ndarray]:
    """Build a canopy-differentiated swarm with a mature, thriving, adapted Hop-0 specialist."""
    dim = 16
    q = _unit(dim, [(0, 1.0)])
    # Core cos=0.60 with q; adapted receptor cos=0.90 with q (adapt gain = +0.30 >= 0.04)
    # Combined score = 0.6*0.90 + 0.4*0.60 = 0.78 >= opaque_th(0.55) + 0.05 = 0.60
    h0_core = _unit(dim, [(0, 0.60), (1, 0.80)])
    h0_rec = _unit(dim, [(0, 0.90), (1, 0.436)])
    # Weak fillers: score < opaque_th (0.55) and < 0.85 * 0.78 (0.663)
    filler1 = _unit(dim, [(0, 0.35), (1, -0.45), (2, 0.82)])
    filler2 = _unit(dim, [(0, 0.32), (1, -0.40), (3, 0.858)])

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,  # opaque_th = 0.55
        canopy_vitality_ratio=0.85,
        max_energy=max_energy,
        residual_damping=0.35,
        cone_preserving=False,
        enable_speciation=False,
        adaptive_hop_stopping=adaptive_hop_stopping,
        hop_stop_ratio=0.85,
        hop_stop_saturation_margin=0.05,
        hop_stop_adapt_margin=0.04,
        hop_stop_maturity_ratio=0.65,
        hop_stop_max_active_ratio=hop_stop_max_active_ratio,
    )
    c0 = swarm.release_document("specialist", "Adapted specialist", h0_core, initial_energy=1.8)
    c0.receptor_vec = h0_rec.copy()
    c0.delta_energy = 2.0  # Mature (1.8 >= 0.65*2.2=1.43) and thriving (2.0 >= 0.85*1.8=1.53)
    swarm.release_document("filler1", "Weak filler 1", filler1, initial_energy=1.0)
    swarm.release_document("filler2", "Weak filler 2", filler2, initial_energy=1.0)
    # Seed dormant spores so active_ratio = 3 / (3 + 4) = 0.429 <= 0.50 (differentiated canopy)
    for k in range(num_dormant_spores):
        sp = swarm.release_document(
            f"dormant_{k}", f"Dormant spore {k}", _unit(dim, [(4 + (k % 10), 1.0)]), initial_energy=0.5
        )
        swarm._sporulate_cell(sp)
    swarm._cache_dirty = True
    return swarm, q


def test_mature_adapted_specialist_stops_early_with_honest_hops_and_read_only_parity() -> None:
    """Mature thriving adapted Hop-0 specialist stops at 1 hop with hops_executed == 1 and bit-exact read_only parity."""
    swarm, q = _make_adapted_specialist_swarm()

    tr_ro = swarm.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    tr_live = swarm.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=False)

    assert [p.cell.cell_id for p in tr_ro.proposals] == ["specialist"]
    assert [p.cell.cell_id for p in tr_live.proposals] == ["specialist"]
    # Aborted Hop-1 early-stop probe must NOT inflate hops_executed (MUST-2)
    assert tr_ro.hops_executed == 1
    assert tr_live.hops_executed == 1
    assert tr_ro.spore_bank_scans == 0
    assert tr_live.spore_bank_scans == 0

    # Disabling via per-call override retrieves the full 3-hop chain
    tr_full = swarm.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True, adaptive_stop=False)
    assert [p.cell.cell_id for p in tr_full.proposals] == ["specialist", "filler1", "filler2"]
    assert tr_full.hops_executed == 3
    verify_tla_safety_invariants(swarm)


def test_uncompressed_cold_sapling_senescent_distrusted_and_crisis_never_early_stop() -> None:
    """Uncompressed pools, cold-start, saplings, senescent, distrusted, and crisis Hop 0 must NOT early-stop."""
    # 0. Uncompressed pool (active_ratio = 3 / 4 = 0.75 > 0.50 -> no differentiated canopy)
    sw_uncomp, q = _make_adapted_specialist_swarm(num_dormant_spores=1)
    tr_uncomp = sw_uncomp.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert len(tr_uncomp.proposals) == 3

    # 1. Cold-start / unadapted (r == k -> adapt_gain == 0.0 < 0.04)
    sw_cold, q = _make_adapted_specialist_swarm()
    sw_cold.cells["specialist"].receptor_vec = sw_cold.cells["specialist"].core_vec.copy()
    sw_cold._cache_dirty = True
    tr_cold = sw_cold.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert len(tr_cold.proposals) == 3

    # 2. Young sapling (energy = 1.0 < 0.65 * 2.2 = 1.43)
    sw_sap, q = _make_adapted_specialist_swarm()
    sw_sap.cells["specialist"].energy = 1.0
    sw_sap.cells["specialist"].delta_energy = 1.2
    tr_sap = sw_sap.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert len(tr_sap.proposals) == 3

    # 3. Senescent incumbent (delta_energy < 0.85 * energy)
    sw_sen, q = _make_adapted_specialist_swarm()
    sw_sen.cells["specialist"].delta_energy = 1.0  # < 0.85 * 1.8 = 1.53
    tr_sen = sw_sen.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert len(tr_sen.proposals) == 3

    # 4. Heavily distrusted incumbent (rejection_count >= 2)
    sw_dis, q = _make_adapted_specialist_swarm()
    sw_dis.cells["specialist"].rejection_count = 2
    tr_dis = sw_dis.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert len(tr_dis.proposals) == 3

    # 5. Crisis spore germination (gap_opened == True)
    sw_cr, q = _make_adapted_specialist_swarm()
    sw_cr._sporulate_cell(sw_cr.cells["specialist"])
    sp_hit = sw_cr.release_document(
        "crisis_spore", "Crisis doc", _unit(16, [(0, 0.92), (5, 0.39)]), initial_energy=0.5
    )
    sw_cr._sporulate_cell(sp_hit)
    tr_cr = sw_cr.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert tr_cr.proposals[0].cell.cell_id == "crisis_spore"
    assert tr_cr.proposals[0].germinated_from_spore is True
    assert len(tr_cr.proposals) >= 2


def test_mycelial_tube_chains_strong_complements_and_non_cliff_ratio_bypass_early_stopping() -> None:
    """Learned tubes (2-hop & 3-hop), strong complements, and non-cliff matches bypass early-stopping."""
    # 1. 2-hop learned tube specialist -> filler1 preserves Hop 1, then prunes disconnected filler2
    sw_tube2, q = _make_adapted_specialist_swarm()
    sw_tube2.cells["specialist"].tubes["filler1"] = 0.80
    tr_tube2 = sw_tube2.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert [p.cell.cell_id for p in tr_tube2.proposals] == ["specialist", "filler1"]
    assert tr_tube2.hops_executed == 2

    # 2. 3-hop learned tube chain specialist -> filler1 -> filler2 preserves full 3-hop chain
    sw_tube3, q = _make_adapted_specialist_swarm()
    sw_tube3.cells["specialist"].tubes["filler1"] = 0.80
    sw_tube3.cells["filler1"].tubes["filler2"] = 0.70
    tr_tube3 = sw_tube3.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert [p.cell.cell_id for p in tr_tube3.proposals] == ["specialist", "filler1", "filler2"]
    assert tr_tube3.hops_executed == 3

    # 3. Strong unconnected Hop-1 doc (>= opaque_th) proves Hop 0 did not uniquely saturate the query
    #    and clears hop0_saturated so Hop 2 is not compared against raw hop0_score after orthogonalization
    sw_comp, q = _make_adapted_specialist_swarm()
    strong_comp = _unit(16, [(0, 0.72), (1, -0.55), (6, 0.42)])
    sw_comp.release_document("strong_comp", "Strong complement", strong_comp, initial_energy=1.5)
    # Add 1 more dormant spore so active_ratio = 4 / 9 <= 0.50
    sp_extra = sw_comp.release_document("dormant_extra", "Dormant", _unit(16, [(14, 1.0)]), initial_energy=0.5)
    sw_comp._sporulate_cell(sp_extra)
    tr_comp = sw_comp.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert [p.cell.cell_id for p in tr_comp.proposals] == ["specialist", "strong_comp", "filler1"]

    # 4. Non-cliff bypass: hop_stop_ratio * hop0_score <= best_score < opaque_th (0.55)
    dim = 16
    q_nc = _unit(dim, [(0, 1.0)])
    sw_nc = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,  # opaque_th = 0.55
        max_energy=2.2,
        residual_damping=0.0,  # Keep q fixed so exact cosines control Hop 1 cleanly
        cone_preserving=False,
        enable_speciation=False,
        hop_stop_ratio=0.85,
        hop_stop_saturation_margin=0.05,  # h0 must be >= 0.60
        hop_stop_adapt_margin=0.04,
        hop_stop_maturity_ratio=0.65,
        hop_stop_max_active_ratio=0.50,
    )
    # h0_core cos=0.54, h0_rec cos=0.66 -> score = 0.6*0.66 + 0.4*0.54 = 0.612 >= 0.60; 0.85*0.612 = 0.5202
    c_nc = sw_nc.release_document("h0", "H0", _unit(dim, [(0, 0.54), (1, 0.842)]), initial_energy=1.8)
    c_nc.receptor_vec = _unit(dim, [(0, 0.66), (1, 0.751)])
    c_nc.delta_energy = 2.0
    # h1 cos = 0.535 -> 0.5202 <= 0.535 < 0.55 (non-cliff match below opaque_th!)
    sw_nc.release_document("h1_noncliff", "H1 non-cliff", _unit(dim, [(0, 0.535), (2, 0.845)]), initial_energy=1.0)
    for k in range(3):
        sp = sw_nc.release_document(f"sp_{k}", "Spore", _unit(dim, [(5 + k, 1.0)]), initial_energy=0.5)
        sw_nc._sporulate_cell(sp)
    sw_nc._cache_dirty = True
    tr_nc = sw_nc.propose_chain(QueryPulse(q_nc, budget=1.15), max_hops=2, read_only=True)
    assert [p.cell.cell_id for p in tr_nc.proposals] == ["h0", "h1_noncliff"]


def test_rejection_count_one_boundary_and_saturated_hop0_skips_hop1_spore_scan() -> None:
    """Verify rejection_count == 1 boundary (permeable Hop 0 + saturated Hop 1 stop) and zero Hop-1 spore scan."""
    # 1. rejection_count == 1 opens canopy at Hop 0 (1 spore scan, no spore beats specialist)
    #    while still allowing Rule 1b (< 2) to stop weak Hop-1 fillers
    sw_r1, q = _make_adapted_specialist_swarm()
    sw_r1.cells["specialist"].rejection_count = 1
    tr_r1 = sw_r1.propose_chain(QueryPulse(q, budget=1.15), max_hops=3, read_only=True)
    assert [p.cell.cell_id for p in tr_r1.proposals] == ["specialist"]
    assert tr_r1.hops_executed == 1
    assert tr_r1.spore_bank_scans == 1  # Scanned once at Hop 0 due to incumbent_permeable

    # 2. Saturated Hop 0 with NO other active cell above canopy_absorption_threshold stops without Hop-1 spore scan
    dim = 16
    q0 = _unit(dim, [(0, 1.0)])
    sw_only = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,
        max_energy=2.2,
        cone_preserving=False,
        enable_speciation=False,
    )
    c0 = sw_only.release_document("only_active", "Only active specialist", _unit(dim, [(0, 0.60), (1, 0.80)]), initial_energy=1.9)
    c0.receptor_vec = _unit(dim, [(0, 0.90), (1, 0.436)])
    c0.delta_energy = 2.1
    sp = sw_only.release_document("dormant_ortho", "Dormant", _unit(dim, [(2, 1.0)]), initial_energy=0.5)
    sw_only._sporulate_cell(sp)
    sw_only._cache_dirty = True

    tr = sw_only.propose_chain(QueryPulse(q0, budget=1.15), max_hops=3, read_only=True)
    assert [p.cell.cell_id for p in tr.proposals] == ["only_active"]
    assert tr.hops_executed == 1
    assert tr.spore_bank_scans == 0


def test_issue23_parameter_validation_persistence_and_legacy_load(tmp_path: Path) -> None:
    """Invalid Rule 1b parameters raise ValueError; valid & pre-Issue-#23 legacy snapshots load cleanly."""
    for bad_kwargs in (
        {"hop_stop_ratio": 0.0},
        {"hop_stop_ratio": -0.2},
        {"hop_stop_ratio": 1.05},
        {"hop_stop_ratio": float("nan")},
        {"hop_stop_saturation_margin": -0.05},
        {"hop_stop_saturation_margin": 1.05},
        {"hop_stop_saturation_margin": float("inf")},
        {"hop_stop_adapt_margin": -0.01},
        {"hop_stop_adapt_margin": 1.1},
        {"hop_stop_adapt_margin": float("nan")},
        {"hop_stop_maturity_ratio": -0.1},
        {"hop_stop_maturity_ratio": 1.1},
        {"hop_stop_maturity_ratio": float("nan")},
        {"hop_stop_max_active_ratio": 0.0},
        {"hop_stop_max_active_ratio": -0.1},
        {"hop_stop_max_active_ratio": 1.05},
        {"hop_stop_max_active_ratio": float("nan")},
    ):
        with pytest.raises(ValueError):
            AlluvialHolobiontSwarm(**bad_kwargs)

    swarm = AlluvialHolobiontSwarm(
        adaptive_hop_stopping=False,
        hop_stop_ratio=0.78,
        hop_stop_saturation_margin=0.07,
        hop_stop_adapt_margin=0.06,
        hop_stop_maturity_ratio=0.70,
        hop_stop_max_active_ratio=0.40,
    )
    swarm.release_document("d1", "Doc 1", [1.0, 0.0, 0.0], initial_energy=1.0)
    store = SwarmSnapshotStore(tmp_path / "snap_i23")
    store.save(swarm)
    loaded = store.load()

    assert loaded.adaptive_hop_stopping is False
    assert loaded.hop_stop_ratio == pytest.approx(0.78)
    assert loaded.hop_stop_saturation_margin == pytest.approx(0.07)
    assert loaded.hop_stop_adapt_margin == pytest.approx(0.06)
    assert loaded.hop_stop_maturity_ratio == pytest.approx(0.70)
    assert loaded.hop_stop_max_active_ratio == pytest.approx(0.40)
    verify_tla_safety_invariants(loaded)

    # Legacy pre-Issue-#23 snapshot without any Rule 1b keys falls back cleanly to defaults
    meta = json.loads(store.state_meta_path.read_text(encoding="utf-8"))
    for key in (
        "adaptive_hop_stopping",
        "hop_stop_ratio",
        "hop_stop_saturation_margin",
        "hop_stop_adapt_margin",
        "hop_stop_maturity_ratio",
        "hop_stop_max_active_ratio",
    ):
        meta["config"].pop(key, None)
    store.state_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    legacy_loaded = store.load()
    assert legacy_loaded.adaptive_hop_stopping is True
    assert legacy_loaded.hop_stop_ratio == pytest.approx(0.85)
    assert legacy_loaded.hop_stop_saturation_margin == pytest.approx(0.05)
    assert legacy_loaded.hop_stop_adapt_margin == pytest.approx(0.04)
    assert legacy_loaded.hop_stop_maturity_ratio == pytest.approx(0.65)
    assert legacy_loaded.hop_stop_max_active_ratio == pytest.approx(0.50)
    verify_tla_safety_invariants(legacy_loaded)
