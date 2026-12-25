"""Unit, regression, persistence, and dense-manifold stress tests for Issue #31:
Peripheral Immune Self-Tolerance (Treg Shield) + Tangent Niche Conflict Detection.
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


def _make_cone_vec(cone: np.ndarray, tan_unit: np.ndarray, cone_weight: float = 0.65) -> np.ndarray:
    tan_weight = float(np.sqrt(max(0.0, 1.0 - cone_weight * cone_weight)))
    return normalize(cone_weight * cone + tan_weight * normalize(tan_unit))


def test_proven_thriving_specialist_resists_cross_topic_friendly_fire_and_recoils() -> None:
    """A proven thriving specialist pulled into unrelated boilerplate queries must NOT accumulate
    false strikes or die via autoimmune apoptosis, while recoiling its receptor toward core_vec."""
    dim = 32
    rng = np.random.default_rng(31)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)
    cone = basis[0]

    v_home = _make_cone_vec(cone, basis[1], cone_weight=0.72)
    v_other = _make_cone_vec(cone, basis[2], cone_weight=0.72)

    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        canopy_vitality_ratio=0.85,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw.release_document("v2_home", "Home revised spec", v_home, initial_energy=0.65)
    sw.release_document("v2_other", "Other revised spec", v_other, initial_energy=0.65)

    # 1. Prove v2_home on its own home query -> adoption_count >= 1 & thriving delta_energy
    q_home = normalize(0.92 * v_home + 0.08 * basis[3])
    tr_h = sw.propose_chain(QueryPulse(q_home, budget=1.15), max_hops=2)
    sw.settle_feedback(tr_h, adoption_weights={"v2_home": 1.0}, rejection_penalty=0.40)

    c_home = sw.cells["v2_home"]
    assert c_home.adoption_count == 1
    assert c_home.home_query_vec is not None
    assert c_home.rejection_count == 0
    # Pull receptor slightly away from core so we can observe honesty-spring recoil
    c_home.receptor_vec = normalize(0.85 * c_home.core_vec + 0.15 * v_other)
    sw._cache_dirty = True
    pre_core_align = float(np.dot(c_home.receptor_vec, c_home.core_vec))
    pre_energy = c_home.energy

    # 2. Fire 5 consecutive unrelated queries where v2_other wins Hop 0 and v2_home is dragged into Hop 1
    #    with q0_align >= opaque_th (0.52) via the shared boilerplate cone!
    for i in range(5):
        q_other = normalize(0.95 * v_other + 0.05 * basis[4 + i])
        tr = sw.propose_chain(QueryPulse(q_other, budget=1.15), max_hops=2)
        picked_ids = [c.cell_id for c in tr.cells]
        assert picked_ids == ["v2_other", "v2_home"]
        sw.settle_feedback(tr, adoption_weights={"v2_other": 1.0, "v2_home": 0.0}, rejection_penalty=0.40)

    # Must survive with 0 strikes, intact energy, ACTIVE state, and receptor recoiled closer to core_vec
    assert c_home.state == CellState.ACTIVE
    assert c_home.rejection_count == 0
    assert c_home.energy == pytest.approx(pre_energy)
    assert float(np.dot(c_home.receptor_vec, c_home.core_vec)) > pre_core_align
    verify_tla_safety_invariants(sw)


def test_unproven_cuckoo_gets_zero_tolerance_and_dies_in_three_strikes() -> None:
    """A never-adopted cuckoo/chatter stub (adoption_count == 0) receives zero peripheral tolerance
    and is decisively evicted and quarantined even when another cell wins the trace."""
    dim = 16
    rng = np.random.default_rng(32)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)
    cone = basis[0]

    v_winner = _make_cone_vec(cone, basis[1], cone_weight=0.72)
    v_cuckoo = _make_cone_vec(cone, basis[2], cone_weight=0.72)

    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw.release_document("winner", "Real answer", v_winner, initial_energy=1.5)
    sw.release_document("cuckoo", "TBD stub", v_cuckoo, initial_energy=2.0)

    for _ in range(3):
        if sw.cells["cuckoo"].state != CellState.ACTIVE:
            break
        tr = sw.propose_chain(QueryPulse(v_winner, budget=1.15), max_hops=2)
        sw.settle_feedback(tr, adoption_weights={"winner": 1.0, "cuckoo": 0.0}, rejection_penalty=0.10)

    ck = sw.cells["cuckoo"]
    assert ck.state == CellState.SPORE
    assert ck.rejection_count == 3
    assert ck.adoption_count == 0
    assert ck.home_query_vec is None
    assert ck.home_core_affinity == -1.0
    verify_tla_safety_invariants(sw)


def test_home_epitope_rejection_revokes_tolerance_and_same_niche_rival_still_takes_strikes() -> None:
    """Verify both revocation rules:
    (a) Rejecting a proven cell on its OWN home epitope revokes adoption_count -> 0 and strikes it.
    (b) Rejecting a proven cell sharing the SAME tangent niche as an adopted winner (>= immune_niche_overlap)
        bypasses tolerance and strikes it (preserving v1 -> v2 generational turnover)."""
    dim = 16
    rng = np.random.default_rng(33)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)
    cone = basis[0]

    v1 = _make_cone_vec(cone, basis[1], cone_weight=0.70)
    # v2 occupies the SAME tangent niche as v1 (tangent cosine ~0.95 >= 0.68)
    v2 = _make_cone_vec(cone, normalize(0.95 * basis[1] + 0.31 * basis[2]), cone_weight=0.70)

    # (a) Home-epitope revocation test
    sw_a = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw_a.release_document("stale_v1", "Old spec", v1, initial_energy=1.0)
    # Earn tolerance on home query v1
    tr1 = sw_a.propose_chain(QueryPulse(v1, budget=1.15), max_hops=1)
    sw_a.settle_feedback(tr1, adoption_weights={"stale_v1": 1.0}, rejection_penalty=0.35)
    assert sw_a.cells["stale_v1"].adoption_count == 1

    # Now get rejected on the SAME home epitope -> tolerance immediately revoked & strike applied!
    tr2 = sw_a.propose_chain(QueryPulse(v1, budget=1.15), max_hops=1)
    sw_a.settle_feedback(tr2, adoption_weights={"stale_v1": 0.0}, rejection_penalty=0.35)
    assert sw_a.cells["stale_v1"].adoption_count == 0
    assert sw_a.cells["stale_v1"].rejection_count == 1

    # (b) Same-niche rival test (even if query is drifted away from v1's old home_query_vec!)
    sw_b = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
        competitive_displacement=0.0,  # isolate immune strike path cleanly
    )
    sw_b.release_document("v1", "Old spec", v1, initial_energy=1.0)
    sw_b.release_document("v2", "New spec", v2, initial_energy=1.0)
    # Give v1 a distinct home_query_vec so on_home_epitope is False, while keeping high vitality
    sw_b.cells["v1"].adoption_count = 3
    sw_b.cells["v1"].delta_energy = sw_b.cells["v1"].energy
    sw_b.cells["v1"].home_query_vec = basis[5].copy()
    sw_b.cells["v1"].home_core_affinity = 0.50

    q_rev = normalize(0.96 * v2 + 0.04 * basis[3])
    tr_b = sw_b.propose_chain(QueryPulse(q_rev, budget=1.15), max_hops=2)
    assert [c.cell_id for c in tr_b.cells] == ["v2", "v1"]
    sw_b.settle_feedback(tr_b, adoption_weights={"v2": 1.0, "v1": 0.0}, rejection_penalty=0.35)
    assert sw_b.cells["v1"].rejection_count == 1
    verify_tla_safety_invariants(sw_b)


def test_senescent_specialist_loses_tolerance_and_germinated_spore_never_shielded() -> None:
    """Verify vitality gating (senescent cells lose tolerance) and 1-strike spore re-sporulation."""
    dim = 16
    rng = np.random.default_rng(34)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)
    cone = basis[0]

    v_win = _make_cone_vec(cone, basis[1], cone_weight=0.72)
    v_sen = _make_cone_vec(cone, basis[2], cone_weight=0.72)

    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        canopy_vitality_ratio=0.85,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw.release_document("win", "Winner", v_win, initial_energy=1.0)
    sw.release_document("senescent", "Aging cell", v_sen, initial_energy=1.0)
    # Mark senescent cell as previously adopted, but delta_energy decayed below 0.85 * energy
    sw.cells["senescent"].adoption_count = 2
    sw.cells["senescent"].delta_energy = 0.40
    sw.cells["senescent"].home_query_vec = v_sen.copy()
    sw.cells["senescent"].home_core_affinity = 0.90

    tr = sw.propose_chain(QueryPulse(v_win, budget=1.15), max_hops=2)
    assert [c.cell_id for c in tr.cells] == ["win", "senescent"]
    sw.settle_feedback(tr, adoption_weights={"win": 1.0, "senescent": 0.0}, rejection_penalty=0.30)
    assert sw.cells["senescent"].rejection_count == 1

    # Germinated spore (1-strike re-sporulation): never shielded even if rejected alongside a winner
    v_sp = _make_cone_vec(cone, basis[3], cone_weight=0.72)
    sw.release_document("dormant_sp", "Spore cell", v_sp, initial_energy=0.5)
    sw._sporulate_cell(sw.cells["dormant_sp"])
    assert sw.cells["dormant_sp"].state == CellState.SPORE
    # dot(v_sp, v_win) = 0.72^2 = 0.5184 < opaque_th (0.52), so canopy transmits and spore germinates
    tr_sp = sw.propose_chain(QueryPulse(v_sp, budget=1.15), max_hops=2)
    assert "dormant_sp" in {p.cell.cell_id for p in tr_sp.proposals if p.germinated_from_spore}
    sw.settle_feedback(
        tr_sp,
        adoption_weights={c.cell_id: (1.0 if c.cell_id == "win" else 0.0) for c in tr_sp.cells},
        rejection_penalty=0.30,
    )
    assert sw.cells["dormant_sp"].state == CellState.SPORE
    assert sw.cells["dormant_sp"].adoption_count == 0
    assert sw.cells["dormant_sp"].home_query_vec is None
    assert sw.cells["dormant_sp"].home_core_affinity == -1.0
    verify_tla_safety_invariants(sw)


def test_hop0_hijacker_never_shielded_when_later_hop_wins_and_gradual_forgiveness() -> None:
    """A previously adopted cell that hijacks Hop 0 in front of a genuine Hop-1 winner must
    still take an immune strike (preventing rogue super-spreader cuckoos from becoming immortal)."""
    dim = 16
    rng = np.random.default_rng(36)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)
    cone = basis[0]

    v_hijack = _make_cone_vec(cone, basis[1], cone_weight=0.72)
    v_real = _make_cone_vec(cone, basis[2], cone_weight=0.72)

    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        canopy_vitality_ratio=0.85,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw.release_document("hijacker", "Rogue stub", v_hijack, initial_energy=1.5)
    sw.release_document("real_ans", "Real answer", v_real, initial_energy=1.5)
    # Give hijacker prior adoption (e.g., 1 accidental LLM citation on another topic)
    sw.cells["hijacker"].adoption_count = 1
    sw.cells["hijacker"].delta_energy = sw.cells["hijacker"].energy
    sw.cells["hijacker"].home_query_vec = basis[5].copy()
    sw.cells["hijacker"].home_core_affinity = 0.80

    # Query aligns slightly higher with hijacker at Hop 0, while real_ans wins at Hop 1
    q_mixed = normalize(0.75 * v_hijack + 0.66 * v_real)
    tr = sw.propose_chain(QueryPulse(q_mixed, budget=1.15), max_hops=2)
    assert [c.cell_id for c in tr.cells] == ["hijacker", "real_ans"]
    sw.settle_feedback(tr, adoption_weights={"hijacker": 0.0, "real_ans": 1.0}, rejection_penalty=0.30)
    assert sw.cells["hijacker"].rejection_count == 1

    # Gradual forgiveness: 1 adoption decrements rejection_count by 1 (not instant reset from 2 -> 0)
    sw.cells["hijacker"].rejection_count = 2
    tr_ok = sw.propose_chain(QueryPulse(v_hijack, budget=1.15), max_hops=1)
    sw.settle_feedback(tr_ok, adoption_weights={"hijacker": 1.0}, rejection_penalty=0.30)
    assert sw.cells["hijacker"].rejection_count == 1

    # When no winner exists (trace_winners == []), Hop-0 specialist is shielded only if q0_core < opaque_th,
    # whereas an opaque canopy blocker (q0_core >= opaque_th) still takes an immune strike.
    sw_solo = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.40,
        canopy_transmittance_margin=0.12,
        canopy_vitality_ratio=0.85,
        cone_preserving=True,
        global_cone_axis=cone,
        max_energy=2.2,
        enable_speciation=False,
    )
    sw_solo.release_document("spec", "Specialist", v_hijack, initial_energy=1.5)
    sw_solo.cells["spec"].adoption_count = 2
    sw_solo.cells["spec"].delta_energy = 1.5
    sw_solo.cells["spec"].home_query_vec = basis[6].copy()
    sw_solo.cells["spec"].home_core_affinity = 0.90
    # Low core alignment (< opaque_th=0.52): off-niche Hop-0 recoil with 0 strikes
    q_far = normalize(0.45 * v_hijack + 0.893 * basis[7])
    tr_far = sw_solo.propose_chain(QueryPulse(q_far, budget=1.15), max_hops=1)
    assert [c.cell_id for c in tr_far.cells] == ["spec"]
    sw_solo.settle_feedback(tr_far, adoption_weights={"spec": 0.0}, rejection_penalty=0.30)
    assert sw_solo.cells["spec"].rejection_count == 0
    # High core alignment (>= opaque_th=0.52) with 0 winners: opaque canopy blocker takes a strike
    q_opaque = normalize(0.75 * v_hijack + 0.661 * basis[8])
    tr_opaque = sw_solo.propose_chain(QueryPulse(q_opaque, budget=1.15), max_hops=1)
    assert [c.cell_id for c in tr_opaque.cells] == ["spec"]
    sw_solo.settle_feedback(tr_opaque, adoption_weights={"spec": 0.0}, rejection_penalty=0.30)
    assert sw_solo.cells["spec"].rejection_count == 1
    verify_tla_safety_invariants(sw_solo)

    # Clonal speciation inherits peripheral tolerance metadata without vector aliasing
    sw_sp = AlluvialHolobiontSwarm(
        enable_speciation=True,
        split_strain_threshold=0.01,
        split_energy_threshold=0.5,
        max_energy=2.5,
    )
    sw_sp.release_document("parent", "Parent spec", basis[1], initial_energy=1.8)
    parent = sw_sp.cells["parent"]
    parent.adoption_count = 3
    parent.home_query_vec = basis[4].copy()
    parent.home_core_affinity = 0.88
    parent.shear_strain = 1.0
    parent.strain_dipole = basis[2].copy()
    daughter = sw_sp._maybe_speciate(parent)
    assert daughter is not None
    assert daughter.adoption_count == 3
    assert daughter.home_core_affinity == pytest.approx(0.88)
    assert daughter.home_query_vec is not None
    assert np.allclose(daughter.home_query_vec, parent.home_query_vec)
    assert daughter.home_query_vec is not parent.home_query_vec
    verify_tla_safety_invariants(sw_sp)
    verify_tla_safety_invariants(sw)


def test_snapshot_store_persists_issue31_fields_and_parameter_validation(tmp_path: Path) -> None:
    """Verify SwarmSnapshotStore persists & sanitizes Issue #31 tolerance fields and validates params."""
    with pytest.raises(ValueError, match="immune_niche_overlap"):
        AlluvialHolobiontSwarm(immune_niche_overlap=1.5)
    with pytest.raises(ValueError, match="home_epitope_threshold"):
        AlluvialHolobiontSwarm(home_epitope_threshold=-0.1)
    with pytest.raises(ValueError, match="immune_niche_overlap"):
        AlluvialHolobiontSwarm(immune_niche_overlap=float("nan"))

    dim = 12
    rng = np.random.default_rng(35)
    q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    basis = q_orth.astype(np.float32)

    sw = AlluvialHolobiontSwarm(
        immune_niche_overlap=0.71,
        home_epitope_threshold=0.84,
        enable_speciation=False,
    )
    sw.release_document("alive", "Live spec", basis[0], initial_energy=1.0)
    sw.release_document("dormant", "Spore spec", basis[1], initial_energy=0.5)
    tr = sw.propose_chain(QueryPulse(basis[0], budget=1.0), max_hops=1)
    sw.settle_feedback(tr, adoption_weights={"alive": 1.0})
    sw._sporulate_cell(sw.cells["dormant"])

    store = SwarmSnapshotStore(tmp_path / "snap")
    store.save(sw)
    loaded = store.load()
    assert loaded.immune_niche_overlap == pytest.approx(0.71)
    assert loaded.home_epitope_threshold == pytest.approx(0.84)
    assert loaded.cells["alive"].adoption_count == 1
    assert loaded.cells["alive"].home_query_vec is not None
    assert np.allclose(loaded.cells["alive"].home_query_vec, sw.cells["alive"].home_query_vec)
    assert loaded.cells["alive"].home_core_affinity == pytest.approx(sw.cells["alive"].home_core_affinity, abs=1e-5)
    assert loaded.cells["dormant"].adoption_count == 0
    assert loaded.cells["dormant"].home_query_vec is None
    assert loaded.cells["dormant"].home_core_affinity == -1.0
    verify_tla_safety_invariants(loaded)

    # True legacy snapshot without `home_queries` in receptors.npz, without Issue #31 config keys,
    # and without `adoption_count` / `home_core_affinity` in cells.json loads cleanly
    cells_meta = json.loads(store.state_meta_path.read_text(encoding="utf-8"))
    for c in cells_meta["cells"]:
        c.pop("adoption_count", None)
        c.pop("home_core_affinity", None)
    cells_meta["config"].pop("immune_niche_overlap", None)
    cells_meta["config"].pop("home_epitope_threshold", None)
    store.state_meta_path.write_text(json.dumps(cells_meta), encoding="utf-8")

    with np.load(store.state_vecs_path, allow_pickle=False) as old_npz:
        legacy_arrays = {k: old_npz[k].copy() for k in old_npz.files if k != "home_queries"}
    np.savez(store.state_vecs_path, **legacy_arrays)

    loaded_legacy = store.load()
    assert loaded_legacy.immune_niche_overlap == pytest.approx(0.68)
    assert loaded_legacy.home_epitope_threshold == pytest.approx(0.82)
    assert loaded_legacy.cells["alive"].adoption_count == 0
    assert loaded_legacy.cells["alive"].home_query_vec is None
    assert loaded_legacy.cells["alive"].home_core_affinity == -1.0
    verify_tla_safety_invariants(loaded_legacy)
