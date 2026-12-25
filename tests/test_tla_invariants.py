"""Regression and randomized invariant tests mirroring specs/AHS_Core.tla.

Directly replays every counterexample discovered by the TLA+ / TLC2 audit against
the real Python `AlluvialHolobiontSwarm` engine, then fuzzes interleaved operations
to confirm every TLA+ Safety and Action invariant holds at runtime.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from ahs.models import CellState, QueryPulse
from ahs.swarm import AlluvialHolobiontSwarm


def _assert_tla_safety_invariants(swarm: AlluvialHolobiontSwarm) -> None:
    """Assert every state invariant from `specs/AHS_Core.tla` on a live Python swarm."""
    active_by_origin: dict[str, int] = {}

    for cid, cell in swarm.cells.items():
        assert cell.energy >= 0.0, f"Negative energy on {cid}: {cell.energy}"
        assert cell.energy <= swarm.max_energy + 1e-6, f"Energy exceeds MAX_ENERGY on {cid}: {cell.energy} > {swarm.max_energy}"
        assert cell.rejection_count >= 0, f"Negative rejection_count on {cid}"
        assert cell.adoption_count >= 0, f"Negative adoption_count on {cid}"

        if cell.state == CellState.SPORE:
            # SporePurityInv: SPORE has zero energy, zero delta_energy, zero tolerance state, and zero tubes
            assert cell.energy == 0.0, f"SporePurityInv violated: SPORE {cid} has energy={cell.energy}"
            assert cell.delta_energy == 0.0, (
                f"SporePurityInv violated: SPORE {cid} has delta_energy={cell.delta_energy}"
            )
            assert cell.adoption_count == 0, f"SporePurityInv violated: SPORE {cid} has adoption_count={cell.adoption_count}"
            assert cell.home_query_vec is None, f"SporePurityInv violated: SPORE {cid} retains home_query_vec"
            assert cell.home_core_affinity == -1.0, (
                f"SporePurityInv violated: SPORE {cid} has home_core_affinity={cell.home_core_affinity}"
            )
            assert not cell.tubes, f"SporePurityInv violated: SPORE {cid} has outgoing tubes={cell.tubes}"
            for other_id, other in swarm.cells.items():
                assert cid not in other.tubes, (
                    f"SporePurityInv violated: {other_id} retains dangling tube to SPORE {cid}"
                )
        else:
            assert cell.rejection_count < 3, (
                f"ActiveChronicOffenderInv violated: ACTIVE {cid} has rejection_count={cell.rejection_count}"
            )
            oid = cell.origin_id or cid
            active_by_origin[oid] = active_by_origin.get(oid, 0) + 1

        # TubeCapacityAndDegreeInv + NoSelfOrSiblingLoopsInv
        assert len(cell.tubes) <= swarm.max_tubes_per_cell
        assert sum(cell.tubes.values()) <= swarm.max_tube_capacity + 1e-5
        for tid, weight in cell.tubes.items():
            assert weight > 0.0
            assert tid != cid, f"NoSelfOrSiblingLoopsInv violated: self-loop on {cid}"
            target = swarm.cells[tid]
            assert target.state == CellState.ACTIVE, f"Dangling tube {cid} -> SPORE {tid}"
            assert (cell.origin_id or cid) != (target.origin_id or tid), (
                f"NoSelfOrSiblingLoopsInv violated: sibling loop {cid} -> {tid}"
            )

    # ActiveCloneCapInv
    for oid, count in active_by_origin.items():
        assert count <= swarm.max_clones_per_doc, (
            f"ActiveCloneCapInv violated for origin {oid}: {count} > {swarm.max_clones_per_doc}"
        )


def test_tla_counterexample_1_interleaved_metabolism_before_settle_preserves_spore_purity() -> None:
    """Replays TLC counterexample: ProposeChain -> StepMetabolism (sporulates) -> SettleFeedback."""
    swarm = AlluvialHolobiontSwarm(base_metabolism=0.5)
    c1 = swarm.release_document("o1", "Doc 1", [1.0, 0.0, 0.0], initial_energy=0.4)
    swarm.release_document("o2", "Doc 2", [0.0, 1.0, 0.0], initial_energy=1.0)

    trace = swarm.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.0), max_hops=1)
    assert trace.cells[0].cell_id == "o1"

    # Interleaved metabolism starves o1 into SPORE before settle_feedback arrives
    swarm.step_metabolism(dt=1.0)
    assert c1.state == CellState.SPORE and c1.energy == 0.0

    # Delayed settlement must NOT corrupt SPORE purity (energy must stay 0.0)
    payouts = swarm.settle_feedback(trace, adoption_weights={"o1": 1.0})
    assert payouts["o1"] == 0.0
    assert c1.state == CellState.SPORE and c1.energy == 0.0
    _assert_tla_safety_invariants(swarm)

    # Settling the same trace twice or settling a read_only trace must raise ValueError
    with pytest.raises(ValueError, match="already been settled"):
        swarm.settle_feedback(trace, adoption_weights={"o1": 1.0})

    ro_trace = swarm.propose_chain(QueryPulse([0.0, 1.0, 0.0], budget=1.0), max_hops=1, read_only=True)
    with pytest.raises(ValueError, match="read_only"):
        swarm.settle_feedback(ro_trace, adoption_weights={"o2": 1.0})


def test_tla_counterexample_2_settle_eviction_purges_dangling_incoming_tubes() -> None:
    """Replays dangling incoming tube bug when a downstream cell is evicted in settle_feedback."""
    swarm = AlluvialHolobiontSwarm(base_metabolism=0.05)
    c1 = swarm.release_document("o1", "Doc 1", [1.0, 0.0, 0.0], initial_energy=1.0)
    c2 = swarm.release_document("o2", "Doc 2", [0.0, 1.0, 0.0], initial_energy=0.2)

    # First query builds an active tube o1 -> o2
    t1 = swarm.propose_chain(QueryPulse([0.8, 0.6, 0.0], budget=1.2), max_hops=2)
    swarm.settle_feedback(t1, adoption_weights={"o1": 1.0, "o2": 1.0})
    assert "o2" in c1.tubes

    # Second query rejects o2 strongly enough to evict it to SPORE immediately
    t2 = swarm.propose_chain(QueryPulse([0.8, 0.6, 0.0], budget=1.0), max_hops=2)
    swarm.settle_feedback(t2, adoption_weights={"o1": 1.0, "o2": 0.0}, rejection_penalty=5.0)
    assert c2.state == CellState.SPORE
    assert "o2" not in c1.tubes  # Immediately purged, not left dangling until step_metabolism!
    _assert_tla_safety_invariants(swarm)


def test_tla_counterexample_3_large_dt_reflux_never_creates_phantom_energy() -> None:
    """Replays reflux overshoot where large dt previously drove donor < 0 and created total energy."""
    swarm = AlluvialHolobiontSwarm(
        mycelial_reflux_rate=0.5,
        base_metabolism=0.01,
        congestion_rent=0.0,
        max_tube_capacity=3.0,
    )
    a = swarm.release_document("a", "Rich hub", [1.0, 0.0, 0.0], initial_energy=1.0)
    b = swarm.release_document("b", "Poor 1", [0.0, 1.0, 0.0], initial_energy=0.05)
    c = swarm.release_document("c", "Poor 2", [0.0, 0.0, 1.0], initial_energy=0.05)
    a.tubes["b"] = 1.5
    a.tubes["c"] = 1.5

    total_before = sum(cell.energy for cell in swarm.cells.values())
    swarm.step_metabolism(dt=10.0)
    total_after = sum(cell.energy for cell in swarm.cells.values())

    assert total_after <= total_before + 1e-9
    _assert_tla_safety_invariants(swarm)


def test_tla_counterexample_4_sleep_replay_never_counts_phantom_bypasses() -> None:
    """Replays phantom bypass bug where 0.5*min(w_ab, w_bc)*0.85 < prune_threshold was created & pruned in one call."""
    swarm = AlluvialHolobiontSwarm()
    a = swarm.release_document("a", "A", [1.0, 0.0, 0.0], initial_energy=1.0)
    b = swarm.release_document("b", "B", [0.0, 1.0, 0.0], initial_energy=1.0)
    swarm.release_document("c", "C", [0.0, 0.0, 1.0], initial_energy=1.0)

    # w_ab = 0.25, w_bc = 0.25 -> candidate_w = 0.125, but 0.125 * 0.85 = 0.10625 < 0.12!
    a.delta_energy = 1.0
    a.tubes["b"] = 0.25
    b.tubes["c"] = 0.25

    created = swarm.run_sleep_replay(prune_threshold=0.12, downscale_factor=0.85)
    assert created == 0
    assert "c" not in a.tubes
    assert swarm.last_sleep_pruned == 0  # Neither pre-existing edge (0.25*0.85=0.2125) was pruned!
    _assert_tla_safety_invariants(swarm)


def test_tla_counterexample_5_canopy_germination_respects_active_clone_cap() -> None:
    """Replays canopy-transmittance germination when an origin already has max_clones_per_doc active clones."""
    swarm = AlluvialHolobiontSwarm(
        max_clones_per_doc=2,
        canopy_transmittance_margin=0.25,
        spore_breakthrough_margin=0.05,
        split_strain_threshold=0.05,
        split_energy_threshold=1.10,
        drift_lr=0.60,
        honesty_spring=0.01,
        base_metabolism=0.35,
        congestion_rent=0.0,
        enable_speciation=True,
    )
    swarm.release_document("o1", "Polysemous doc", [1.0, 0.0, 0.0], initial_energy=1.0)

    # 1. Split o1 into o1 + o1#clone1 via opposing bipolar queries
    for q in ([0.6, 0.8, 0.0], [0.6, -0.8, 0.0]) * 4:
        tr = swarm.propose_chain(QueryPulse(q, budget=1.2), max_hops=1)
        swarm.settle_feedback(tr, adoption_weights={tr.proposals[0].cell.cell_id: 1.0})
        if "o1#clone1" in swarm.cells:
            break
    assert "o1#clone1" in swarm.cells

    # 2. Starve o1#clone1 naturally to SPORE (rejection_count=0) while keeping o1 active
    for _ in range(8):
        tr = swarm.propose_chain(QueryPulse(swarm.cells["o1"].receptor_vec, budget=1.0), max_hops=1)
        swarm.settle_feedback(tr, adoption_weights={"o1": 1.0})
        swarm.step_metabolism(dt=1.0)
        if swarm.cells["o1#clone1"].state == CellState.SPORE:
            break
    assert swarm.cells["o1#clone1"].state == CellState.SPORE
    assert swarm.cells["o1#clone1"].rejection_count == 0

    # 3. Drift o1 away from [1, 0, 0] and split again into o1 + o1#clone2 (2 == max_clones_per_doc active)
    for _ in range(4):
        tr = swarm.propose_chain(QueryPulse([0.0, -1.0, 0.0], budget=1.2), max_hops=1)
        if tr.proposals:
            swarm.settle_feedback(tr, adoption_weights={"o1": 1.0})
    for q in ([0.0, -0.8, 0.6], [0.0, -0.8, -0.6]) * 6:
        tr = swarm.propose_chain(QueryPulse(q, budget=1.2), max_hops=1)
        if tr.proposals:
            swarm.settle_feedback(tr, adoption_weights={"o1": 1.0})
        if "o1#clone2" in swarm.cells:
            break
    assert "o1#clone2" in swarm.cells
    _assert_tla_safety_invariants(swarm)

    # 4. Query along [1, 0, 0] triggers canopy transmittance; o1#clone1 must NOT germinate and breach 3 > 2
    ro_trace = swarm.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.2), max_hops=1, read_only=True)
    live_trace = swarm.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.2), max_hops=1, read_only=False)
    assert [p.cell.cell_id for p in ro_trace.proposals] == [p.cell.cell_id for p in live_trace.proposals]
    assert swarm.cells["o1#clone1"].state == CellState.SPORE
    _assert_tla_safety_invariants(swarm)


def test_tla_counterexample_6_competitive_displacement_purges_dangling_incoming_tubes() -> None:
    """Verify competitive niche displacement in settle_feedback preserves SporePurityInv & zero false quarantine."""
    swarm = AlluvialHolobiontSwarm(
        competitive_displacement=0.80,
        displacement_threshold=0.80,
        cone_preserving=False,
        enable_speciation=False,
    )
    c_v2 = swarm.release_document("v2", "Revised v2", [1.0, 0.0, 0.0], initial_energy=0.8)
    c_v1 = swarm.release_document("v1", "Stale v1", [0.98, 0.20, 0.0], initial_energy=0.3)
    c_hub = swarm.release_document("hub", "Hub", [0.0, 0.0, 1.0], initial_energy=1.0)
    c_hub.tubes["v1"] = 0.8
    c_v1.tubes["hub"] = 0.6

    tr = swarm.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.2), max_hops=1, read_only=False)
    assert tr.proposals[0].cell.cell_id == "v2"
    swarm.settle_feedback(tr, adoption_weights={"v2": 1.0})

    assert c_v2.state == CellState.ACTIVE
    assert c_v1.state == CellState.SPORE
    assert c_v1.energy == 0.0
    assert c_v1.delta_energy == 0.0
    assert c_v1.rejection_count == 0
    assert "v1" not in c_hub.tubes
    assert not c_v1.tubes
    _assert_tla_safety_invariants(swarm)


def test_tla_invariants_hold_under_randomized_interleaved_fuzzing() -> None:
    """Fuzzes 300 randomized interleaved AHS operations asserting all TLA+ Safety & Action properties."""
    rng = np.random.default_rng(2026)
    dim = 12
    swarm = AlluvialHolobiontSwarm(
        base_metabolism=0.08,
        congestion_rent=0.05,
        mycelial_reflux_rate=0.25,
        enable_speciation=True,
        max_clones_per_doc=3,
        max_tubes_per_cell=4,
        max_tube_capacity=2.5,
        germination_threshold=0.35,
    )

    for idx in range(5):
        vec = rng.normal(size=dim).astype(np.float32)
        swarm.release_document(f"doc_{idx}", f"Document {idx}", vec, initial_energy=0.9)
    # Seed a high-cosine near-duplicate rival pair (cos > 0.95) to exercise competitive displacement
    base_vec = swarm.cells["doc_0"].core_vec
    near_dup = base_vec + 0.15 * rng.normal(size=dim).astype(np.float32)
    swarm.release_document("doc_5_rival", "Near-duplicate rival of doc_0", near_dup, initial_energy=0.9)

    pending_trace = None
    for step in range(300):
        # Snapshot quarantined spores BEFORE step to check ImmuneQuarantineAction
        quarantined_before = {
            cid for cid, c in swarm.cells.items() if c.state == CellState.SPORE and c.rejection_count >= 2
        }
        total_energy_before = sum(c.energy for c in swarm.cells.values())

        op = int(rng.integers(0, 6))
        if op == 0:
            # Read-only query: must NEVER mutate state, energy, delta_energy, motility, rejects, or tubes
            snap = {
                cid: (c.state, c.energy, c.delta_energy, c.motility, c.rejection_count, dict(c.tubes))
                for cid, c in swarm.cells.items()
            }
            q_vec = rng.normal(size=dim).astype(np.float32)
            swarm.propose_chain(QueryPulse(q_vec, budget=1.2), max_hops=3, read_only=True)
            for cid, prev_state in snap.items():
                c = swarm.cells[cid]
                assert (c.state, c.energy, c.delta_energy, c.motility, c.rejection_count, dict(c.tubes)) == prev_state
        elif op in (1, 2) and pending_trace is None:
            q_vec = rng.normal(size=dim).astype(np.float32)
            pending_trace = swarm.propose_chain(QueryPulse(q_vec, budget=1.3), max_hops=3)
        elif op == 3 and pending_trace is not None:
            weights = {
                prop.cell.cell_id: (1.0 if rng.random() > 0.45 else 0.0)
                for prop in pending_trace.proposals
            }
            # Mix low and high rejection penalties so 3-strike active apoptosis fires even while energy > 0
            penalty = float(rng.choice([0.05, 0.35]))
            swarm.settle_feedback(pending_trace, adoption_weights=weights, rejection_penalty=penalty)
            pending_trace = None
        elif op == 4:
            dt = float(rng.choice([0.5, 1.0, 3.0]))
            swarm.step_metabolism(dt=dt)
            total_energy_after = sum(c.energy for c in swarm.cells.values())
            assert total_energy_after <= total_energy_before + 1e-6
        else:
            byp = swarm.run_sleep_replay()
            assert byp >= 0
            assert swarm.last_sleep_pruned >= 0

        # ImmuneQuarantineAction: quarantined spores must remain SPORE with energy 0.0
        for cid in quarantined_before:
            assert swarm.cells[cid].state == CellState.SPORE
            assert swarm.cells[cid].energy == 0.0

        _assert_tla_safety_invariants(swarm)
