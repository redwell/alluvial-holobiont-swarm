"""Unit and lifecycle tests for Issue #22: Incumbent Canopy Lock-In Resolution.

Verifies:
1. Senescent incumbent canopy permeability (`delta_energy < canopy_vitality_ratio * energy`)
   vs thriving incumbent fast-path preservation (`spore_bank_scans == 0`).
2. Distrusted incumbent canopy permeability (`rejection_count > 0`) without extra incumbency margin.
3. Surgical immune attribution sparing weak Hop-1+ bystanders even when Hop 0 is a rejected cuckoo.
4. Gause competitive niche displacement in energy space (turning over near-duplicate stale `v1`
   without false immune quarantine, while immediately purging dangling incoming tubes and sparing
   co-adopted cells, same-origin clones, and distinct-topic cells).
5. Two-tier `SwarmSnapshotStore` round-trip persistence of Issue #22 parameters and spore purity.
"""

from __future__ import annotations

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


def test_senescent_incumbent_canopy_opens_for_superior_dormant_v2() -> None:
    """Thriving incumbent keeps fast-path closed; senescent incumbent opens canopy for superior v2 spore."""
    dim = 16
    # Calibrate cleanly so cos(q, v1) ~ 0.62 >= opaque 0.55 and cos(q, v2) ~ 0.76
    v1_vec = _unit(dim, [(0, 0.62), (1, 0.78)])
    v2_vec = _unit(dim, [(0, 0.76), (1, 0.65)])
    q_vec = _unit(dim, [(0, 1.0)])

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.29,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,  # opaque_th = 0.55
        canopy_vitality_ratio=0.85,
        spore_breakthrough_margin=0.02,
        cone_preserving=False,
        enable_speciation=False,
    )
    c_v1 = swarm.release_document("v1", "Legacy guideline v1", v1_vec, initial_energy=1.3)
    c_v2 = swarm.release_document("v2", "Revised guideline v2", v2_vec, initial_energy=0.65)
    swarm._sporulate_cell(c_v2)

    # 1. Thriving incumbent (delta_energy >= 0.85 * energy): canopy stays opaque, zero spore scan!
    c_v1.delta_energy = 1.6
    tr_fast = swarm.propose_chain(QueryPulse(q_vec, budget=1.1), max_hops=1, read_only=True)
    assert [p.cell.cell_id for p in tr_fast.proposals] == ["v1"]
    assert tr_fast.spore_bank_scans == 0
    assert c_v2.state == CellState.SPORE

    # 2. Senescent incumbent (delta_energy < 0.85 * energy): canopy thins, superior v2 breaks through!
    c_v1.delta_energy = 0.75
    tr_ro = swarm.propose_chain(QueryPulse(q_vec, budget=1.1), max_hops=1, read_only=True)
    assert [p.cell.cell_id for p in tr_ro.proposals] == ["v2"]
    assert tr_ro.proposals[0].germinated_from_spore is True
    assert tr_ro.spore_bank_scans == 1
    assert c_v2.state == CellState.SPORE  # read_only immutability preserved!
    assert c_v2.energy == 0.0
    assert c_v2.delta_energy == 0.0

    # Live germination matches read_only bit-for-bit and restores healthy vitality ratio (dE == E)
    tr_live = swarm.propose_chain(QueryPulse(q_vec, budget=1.1), max_hops=1, read_only=False)
    assert [p.cell.cell_id for p in tr_live.proposals] == ["v2"]
    assert tr_live.proposals[0].germinated_from_spore is True
    assert c_v2.state == CellState.ACTIVE
    assert c_v2.energy > 0.0
    assert c_v2.delta_energy == pytest.approx(c_v2.energy, abs=1e-6)
    verify_tla_safety_invariants(swarm)


def test_distrusted_incumbent_canopy_opens_without_incumbency_margin() -> None:
    """An incumbent with rejection_count > 0 opens its canopy even if delta_energy is high."""
    dim = 16
    q_vec = _unit(dim, [(0, 1.0)])
    v1_vec = _unit(dim, [(0, 0.60), (1, 0.80)])
    # v2 beats v1 by +0.008 (< spore_breakthrough_margin=0.02), which should still break through distrusted v1
    v2_vec = _unit(dim, [(0, 0.608), (2, 0.794)])

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.29,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,
        canopy_vitality_ratio=0.85,
        spore_breakthrough_margin=0.02,
        cone_preserving=False,
        enable_speciation=False,
    )
    c_v1 = swarm.release_document("v1", "Distrusted incumbent", v1_vec, initial_energy=1.2)
    c_v1.delta_energy = 2.0  # Still high flux, but flagged by immune rejection
    c_v1.rejection_count = 1
    c_v2 = swarm.release_document("v2", "Fresh clean spore", v2_vec, initial_energy=0.65)
    swarm._sporulate_cell(c_v2)

    tr = swarm.propose_chain(QueryPulse(q_vec, budget=1.1), max_hops=1, read_only=False)
    assert [p.cell.cell_id for p in tr.proposals] == ["v2"]
    assert tr.proposals[0].germinated_from_spore is True
    assert c_v2.state == CellState.ACTIVE
    verify_tla_safety_invariants(swarm)


def test_hop0_cuckoo_rejection_spares_weak_hop1_bystander() -> None:
    """When Hop 0 is a rejected cuckoo (no adopted cell), weak Hop-1 bystanders must not suffer false strikes."""
    dim = 16
    q_vec = _unit(dim, [(0, 1.0)])
    cuckoo_vec = _unit(dim, [(0, 0.82), (1, 0.57)])
    strong_false_vec = _unit(dim, [(0, 0.60), (2, 0.80)])  # >= opaque_th (0.55)
    weak_v2_vec = _unit(dim, [(0, 0.38), (3, 0.925)])  # < opaque_th (0.55)

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,  # opaque_th = 0.55
        residual_damping=0.0,  # Keep q fixed so alignments are exact
        cone_preserving=False,
        enable_speciation=False,
    )
    ck = swarm.release_document("cuckoo", "TBD stub", cuckoo_vec, initial_energy=0.65)
    sf = swarm.release_document("strong_false", "Strong wrong doc", strong_false_vec, initial_energy=0.65)
    wk = swarm.release_document("weak_v2", "Weak unrelated bystander", weak_v2_vec, initial_energy=0.65)

    tr = swarm.propose_chain(QueryPulse(q_vec, budget=1.0), max_hops=3, read_only=False)
    assert [p.cell.cell_id for p in tr.proposals] == ["cuckoo", "strong_false", "weak_v2"]

    # All 3 rejected (unanswered query due to Hop-0 cuckoo hijacking)
    swarm.settle_feedback(
        tr,
        adoption_weights={"cuckoo": 0.0, "strong_false": 0.0, "weak_v2": 0.0},
        rejection_penalty=0.40,
    )

    # Hop-0 cuckoo AND strong Hop-1 false claimant (>= opaque_th) ARE penalized
    assert ck.rejection_count == 1
    assert ck.energy == pytest.approx(0.25, abs=1e-6)
    assert sf.rejection_count == 1
    assert sf.energy == pytest.approx(0.25, abs=1e-6)

    # Weak Hop-2 bystander (< opaque_th, non-germinated) is SPARED from false strike & ATP drain!
    assert wk.rejection_count == 0
    assert wk.energy == pytest.approx(0.65, abs=1e-6)
    assert wk.state == CellState.ACTIVE
    verify_tla_safety_invariants(swarm)


def test_competitive_displacement_turns_over_stale_v1_without_false_quarantine() -> None:
    """Adopting v2 displaces high-core-cosine stale v1 cleanly without tainting v1.rejection_count."""
    dim = 16
    v2_vec = _unit(dim, [(0, 1.0)])
    # cos(v1, v2) = 0.96 > displacement_threshold (0.82)
    v1_vec = _unit(dim, [(0, 0.96), (1, 0.28)])
    # Co-adopted complementary doc (cos(co, v2) = 0.85 > 0.82, so it WOULD be displaced if not co-adopted!)
    co_vec = _unit(dim, [(0, 0.85), (2, 0.527)])
    # Distinct-topic doc (cos = 0.60 < 0.82) must be spared
    dist_vec = _unit(dim, [(0, 0.60), (3, 0.80)])
    # Upstream hub holding an active mycelial tube pointing into v1
    hub_vec = _unit(dim, [(4, 1.0)])

    swarm = AlluvialHolobiontSwarm(
        competitive_displacement=0.60,
        displacement_threshold=0.82,
        cone_preserving=False,
        enable_speciation=False,
    )
    c_v2 = swarm.release_document("v2", "Revised v2", v2_vec, initial_energy=0.8)
    c_v1 = swarm.release_document("v1", "Stale v1", v1_vec, initial_energy=0.35)
    c_co = swarm.release_document("co_doc", "Co-adopted complement", co_vec, initial_energy=0.8)
    c_dist = swarm.release_document("dist_doc", "Distinct topic", dist_vec, initial_energy=0.8)
    c_hub = swarm.release_document("hub", "Upstream hub", hub_vec, initial_energy=0.8)
    c_hub.tubes["v1"] = 0.75
    c_v1.tubes["dist_doc"] = 0.50

    # Add a same-origin clone of v2 to ensure sibling clones are never displaced by winner
    from ahs.models import KnowledgeCell

    clone = KnowledgeCell(
        cell_id="v2#clone1",
        content=c_v2.content,
        core_vec=c_v2.core_vec,
        receptor_vec=v2_vec,
        origin_id="v2",
        generation=1,
        energy=0.8,
        state=CellState.ACTIVE,
        delta_energy=0.8,
    )
    swarm.cells["v2#clone1"] = clone
    swarm._cache_dirty = True

    # Composite query: Hop 0 picks v2 (0.97), orthogonal residual (norm=0.243 >= 0.15 along axis 2)
    # unconditionally selects co_doc (0.436 > canopy_absorption_threshold=0.18) on Hop 1
    q_comp = _unit(dim, [(0, 0.97), (2, 0.243)])
    tr = swarm.propose_chain(QueryPulse(q_comp, budget=1.2), max_hops=2, read_only=False)
    proposed_origins = {p.cell.origin_id for p in tr.proposals}
    assert {"v2", "co_doc"}.issubset(proposed_origins), f"Expected both v2 and co_doc, got {proposed_origins}"
    weights = {p.cell.cell_id: (1.0 if p.cell.origin_id in {"v2", "co_doc"} else 0.0) for p in tr.proposals}

    dist_before = c_dist.energy
    clone_before = clone.energy
    co_before = c_co.energy

    swarm.settle_feedback(tr, adoption_weights=weights, rejection_penalty=0.0)

    # Stale v1 was displaced to SPORE without false immune quarantine, and hub->v1 tube purged!
    assert c_v1.state == CellState.SPORE
    assert c_v1.energy == 0.0
    assert c_v1.delta_energy == 0.0
    assert c_v1.rejection_count == 0
    assert not c_v1.tubes
    assert "v1" not in c_hub.tubes

    # Same-origin clone, distinct-topic cell, and co-adopted cell suffered ZERO displacement
    assert clone.energy == pytest.approx(clone_before, abs=1e-6)
    assert c_dist.energy == pytest.approx(dist_before, abs=1e-6)
    assert c_co.energy > co_before

    verify_tla_safety_invariants(swarm)


def test_snapshot_store_persists_issue22_config_and_spore_delta_energy(tmp_path: Path) -> None:
    """Two-tier persistence round-trips Issue #22 parameters and keeps SPORE delta_energy == 0."""
    swarm = AlluvialHolobiontSwarm(
        canopy_vitality_ratio=0.77,
        probation_breakthrough_margin=0.28,
        competitive_displacement=0.45,
        displacement_threshold=0.84,
    )
    c1 = swarm.release_document("a", "Doc A", [1.0, 0.0, 0.0], initial_energy=1.0)
    c2 = swarm.release_document("b", "Doc B", [0.0, 1.0, 0.0], initial_energy=0.6)
    c1.delta_energy = 1.4
    swarm._sporulate_cell(c2)

    store = SwarmSnapshotStore(tmp_path / "snap")
    store.save(swarm)
    loaded = store.load()

    assert loaded.canopy_vitality_ratio == pytest.approx(0.77)
    assert loaded.probation_breakthrough_margin == pytest.approx(0.28)
    assert loaded.competitive_displacement == pytest.approx(0.45)
    assert loaded.displacement_threshold == pytest.approx(0.84)
    assert loaded.cells["b"].state == CellState.SPORE
    assert loaded.cells["b"].energy == 0.0
    assert loaded.cells["b"].delta_energy == 0.0
    assert loaded.cells["a"].delta_energy == pytest.approx(1.4)
    verify_tla_safety_invariants(loaded)


def test_active_tcell_apoptosis_evicts_chronic_offender_despite_high_energy() -> None:
    """An active chronic false claimant hitting 3 net rejections is immediately evicted and quarantined."""
    dim = 16
    q_vec = _unit(dim, [(0, 1.0)])
    ck_vec = _unit(dim, [(0, 0.95), (1, 0.31)])
    hub_vec = _unit(dim, [(2, 1.0)])

    swarm = AlluvialHolobiontSwarm(max_energy=3.0, cone_preserving=False, enable_speciation=False)
    ck = swarm.release_document("cuckoo_rich", "Rich clickbait", ck_vec, initial_energy=3.0)
    hub = swarm.release_document("hub", "Hub", hub_vec, initial_energy=1.0)
    hub.tubes["cuckoo_rich"] = 0.6

    # Even with tiny rejection_penalty=0.05 and max energy=3.0, 3 consecutive rejections trigger apoptosis
    for step in range(3):
        tr = swarm.propose_chain(QueryPulse(q_vec, budget=1.0), max_hops=1, read_only=False)
        assert tr.proposals[0].cell.cell_id == "cuckoo_rich"
        swarm.settle_feedback(tr, adoption_weights={"cuckoo_rich": 0.0}, rejection_penalty=0.05)
        verify_tla_safety_invariants(swarm)
        if step < 2:
            assert ck.state == CellState.ACTIVE

    assert ck.state == CellState.SPORE
    assert ck.rejection_count == 3
    assert ck.energy == 0.0
    assert ck.delta_energy == 0.0
    assert "cuckoo_rich" not in hub.tubes

    # Once quarantined at r=3 >= 2, it can NEVER re-germinate even on an exact query match
    tr_after = swarm.propose_chain(QueryPulse(ck_vec, budget=1.2), max_hops=1, read_only=False)
    assert all(p.cell.cell_id != "cuckoo_rich" for p in tr_after.proposals)
    assert ck.state == CellState.SPORE
    verify_tla_safety_invariants(swarm)


def test_parameter_and_settle_validation_guards() -> None:
    """Invalid, non-finite, or out-of-range parameters raise ValueError instead of corrupting TypeOK."""
    for bad_kwargs in (
        {"canopy_vitality_ratio": -0.1},
        {"canopy_vitality_ratio": 1.05},
        {"canopy_vitality_ratio": float("nan")},
        {"canopy_vitality_ratio": float("inf")},
        {"probation_breakthrough_margin": -0.1},
        {"probation_breakthrough_margin": float("nan")},
        {"probation_breakthrough_margin": float("inf")},
        {"competitive_displacement": -0.2},
        {"competitive_displacement": float("nan")},
        {"competitive_displacement": float("inf")},
        {"displacement_threshold": -0.01},
        {"displacement_threshold": 1.0},
        {"displacement_threshold": float("nan")},
        {"max_energy": 0.0},
        {"max_energy": -1.0},
        {"max_energy": float("nan")},
        {"max_energy": float("inf")},
    ):
        with pytest.raises(ValueError):
            AlluvialHolobiontSwarm(**bad_kwargs)

    swarm = AlluvialHolobiontSwarm(cone_preserving=False, enable_speciation=False)
    swarm.release_document("d1", "Doc 1", [1.0, 0.0, 0.0], initial_energy=0.8)
    for bad_penalty, bad_ltd in (
        (-0.1, 0.45),
        (float("nan"), 0.45),
        (float("inf"), 0.45),
        (0.1, -0.1),
        (0.1, 1.1),
        (0.1, float("nan")),
    ):
        tr = swarm.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.0), max_hops=1, read_only=False)
        with pytest.raises(ValueError):
            swarm.settle_feedback(
                tr,
                adoption_weights={"d1": 0.0},
                rejection_penalty=bad_penalty,
                ltd_factor=bad_ltd,
            )
        # Invalid call must NOT consume trace.settled before validation
        assert tr.settled is False
    verify_tla_safety_invariants(swarm)


def test_multi_winner_competitive_displacement_rebuilds_soa_cache_cleanly() -> None:
    """Two adopted winners in one trace displace distinct overlapping rivals and rebuild SoA cache cleanly."""
    dim = 16
    a_new = _unit(dim, [(0, 1.0)])
    a_old = _unit(dim, [(0, 0.98), (1, 0.20)])
    b_new = _unit(dim, [(2, 1.0)])
    b_old = _unit(dim, [(2, 0.98), (3, 0.20)])
    q_ab = _unit(dim, [(0, 0.72), (2, 0.694)])

    swarm = AlluvialHolobiontSwarm(
        competitive_displacement=0.90,
        displacement_threshold=0.82,
        cone_preserving=False,
        enable_speciation=False,
    )
    swarm.release_document("a_new", "A v2", a_new, initial_energy=1.0)
    ca_old = swarm.release_document("a_old", "A v1", a_old, initial_energy=0.25)
    swarm.release_document("b_new", "B v2", b_new, initial_energy=1.0)
    cb_old = swarm.release_document("b_old", "B v1", b_old, initial_energy=0.25)

    tr = swarm.propose_chain(QueryPulse(q_ab, budget=1.2), max_hops=2, read_only=False)
    assert {p.cell.cell_id for p in tr.proposals} == {"a_new", "b_new"}

    swarm.settle_feedback(tr, adoption_weights={"a_new": 1.0, "b_new": 1.0})
    assert ca_old.state == CellState.SPORE
    assert cb_old.state == CellState.SPORE
    verify_tla_safety_invariants(swarm)

    # Subsequent propose_chain must rebuild SoA cache and see only active winners (no stale index mismatch)
    tr_next = swarm.propose_chain(QueryPulse(q_ab, budget=1.2), max_hops=2, read_only=True)
    assert {p.cell.cell_id for p in tr_next.proposals} == {"a_new", "b_new"}
    assert len(swarm._active_cells) == 2
    assert swarm._active_cores.shape[0] == 2


def test_snapshot_store_load_sanitizes_legacy_chronic_offender_to_quarantined_spore(tmp_path: Path) -> None:
    """Loading a legacy snapshot containing an ACTIVE cell with rejection_count >= 3 enforces ActiveChronicOffenderInv."""
    import json

    swarm = AlluvialHolobiontSwarm(cone_preserving=False, enable_speciation=False)
    hub = swarm.release_document("hub", "Healthy hub", [1.0, 0.0, 0.0], initial_energy=1.0)
    bad = swarm.release_document("legacy_bad", "Legacy 3-strike active cell", [0.0, 1.0, 0.0], initial_energy=0.9)
    hub.tubes["legacy_bad"] = 0.7
    bad.tubes["hub"] = 0.5

    store = SwarmSnapshotStore(tmp_path / "legacy_snap")
    store.save(swarm)

    # Simulate a pre-Issue-#22 persisted state where an ACTIVE cell had rejection_count = 3
    meta = json.loads(store.state_meta_path.read_text(encoding="utf-8"))
    for entry in meta["cells"]:
        if entry["cell_id"] == "legacy_bad":
            entry["state"] = "ACTIVE"
            entry["rejection_count"] = 3
            entry["energy"] = 0.9
            entry["delta_energy"] = 0.9
    store.state_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    loaded = store.load()
    loaded_bad = loaded.cells["legacy_bad"]
    assert loaded_bad.state == CellState.SPORE
    assert loaded_bad.energy == 0.0
    assert loaded_bad.delta_energy == 0.0
    assert loaded_bad.rejection_count == 3
    assert not loaded_bad.tubes
    assert "legacy_bad" not in loaded.cells["hub"].tubes
    assert float(np.linalg.norm(loaded_bad.mean_shear_vec)) == 0.0
    assert float(np.linalg.norm(loaded_bad.strain_dipole)) == 0.0
    verify_tla_safety_invariants(loaded)
