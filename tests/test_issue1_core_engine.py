"""Comprehensive unit and parameter-sensitivity tests for Issue #1 core engine."""

from __future__ import annotations

import time
import numpy as np
import pytest

from ahs import AlluvialHolobiontSwarm, CellState, QueryPulse, models


def test_core_vector_is_strictly_read_only() -> None:
    swarm = AlluvialHolobiontSwarm()
    cell = swarm.release_document("immutable_doc", "Immutable source text", [1.0, 2.0, 3.0])

    assert not cell.core_vec.flags.writeable
    with pytest.raises(ValueError):
        cell.core_vec[0] = 0.5


def test_polysemous_clonal_speciation_vs_single_direction_drift() -> None:
    # 1. Polysemous cell pulled from two opposing contexts (+Y tech vs -Y legal) MUST speciate
    poly_swarm = AlluvialHolobiontSwarm(
        split_energy_threshold=1.3,
        split_strain_threshold=0.14,
        honesty_spring=0.05,
    )
    poly_swarm.release_document("auth_spec", "Token spec used by Engineering & Legal", [1.0, 0.0, 0.0])

    q_tech = QueryPulse([0.55, 0.835, 0.0], budget=0.8)
    q_legal = QueryPulse([0.55, -0.835, 0.0], budget=0.8)

    for step in range(8):
        poly_swarm.dispatch_query(q_tech if step % 2 == 0 else q_legal, max_hops=1)

    clones = [c for c in poly_swarm.cells.values() if c.origin_id == "auth_spec"]
    assert len(clones) >= 2, "Expected polysemous cell under opposing shear to speciate into clones"

    # Original core_vec remains identical across all daughter clones while receptors diverge along Y
    y_components = sorted(float(c.receptor_vec[1]) for c in clones)
    assert y_components[0] < -0.15, f"Expected negative-Y specialized clone, got {y_components}"
    assert y_components[-1] > 0.15, f"Expected positive-Y specialized clone, got {y_components}"
    for c in clones:
        np.testing.assert_allclose(c.core_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-6)

    # Single query chain must never return duplicate sibling clones of the same origin document
    chain = poly_swarm.dispatch_query(QueryPulse([1.0, 0.0, 0.0], budget=1.5), max_hops=3)
    origins = [c.origin_id for c in chain]
    assert len(origins) == len(set(origins))

    # 2. Control: Single-direction drift must NEVER trigger false clonal speciation
    mono_swarm = AlluvialHolobiontSwarm(
        split_energy_threshold=1.3,
        split_strain_threshold=0.14,
        honesty_spring=0.05,
    )
    mono_cell = mono_swarm.release_document("mono_doc", "Single drifting context", [1.0, 0.0, 0.0])
    for _ in range(12):
        mono_swarm.dispatch_query(q_tech, max_hops=1)

    assert mono_cell.energy > mono_swarm.split_energy_threshold
    assert mono_cell.shear_strain == pytest.approx(0.0, abs=1e-6)
    assert len(mono_swarm.cells) == 1


def test_physarum_superlinear_growth_and_capacity_constraint() -> None:
    swarm = AlluvialHolobiontSwarm(
        tube_gamma=2.0,
        tube_half_flux=0.5,
        tube_growth_rate=1.0,
        max_tube_capacity=2.0,
        max_tubes_per_cell=5,
    )
    hub = swarm.release_document("hub", "Upstream hub", [1.0, 0.0, 0.0])
    for idx in range(10):
        swarm.release_document(f"leaf_{idx}", f"Downstream {idx}", [0.0, 1.0, 0.0])

    # Superlinear property for small fluxes (J < K): doubling flux yields > 2x conductance gain
    swarm._reinforce_tube(hub, "leaf_0", flux=0.10)
    d_small = hub.tubes["leaf_0"]
    swarm._reinforce_tube(hub, "leaf_1", flux=0.20)
    d_double = hub.tubes["leaf_1"]
    assert d_double > 3.0 * d_small

    # Reinforce more targets than max_tubes_per_cell and exceed max_tube_capacity
    for idx in range(10):
        swarm._reinforce_tube(hub, f"leaf_{idx}", flux=0.8 + 0.05 * idx)

    assert len(hub.tubes) == 5
    assert sum(hub.tubes.values()) == pytest.approx(2.0, rel=1e-5)


def test_parameter_sensitivity_honesty_spring_kappa() -> None:
    """Higher honesty_spring (kappa) must keep receptor closer to immutable source core_vec."""
    drifted_q = QueryPulse([0.2, 0.98, 0.0], budget=1.0)

    loose = AlluvialHolobiontSwarm(honesty_spring=0.01, drift_lr=0.35, enable_speciation=False)
    strict = AlluvialHolobiontSwarm(honesty_spring=0.45, drift_lr=0.35, enable_speciation=False)

    c_loose = loose.release_document("d", "Doc", [1.0, 0.0, 0.0])
    c_strict = strict.release_document("d", "Doc", [1.0, 0.0, 0.0])

    for _ in range(10):
        loose.dispatch_query(drifted_q, max_hops=1)
        strict.dispatch_query(drifted_q, max_hops=1)

    fidelity_loose = models.dot(c_loose.receptor_vec, c_loose.core_vec)
    fidelity_strict = models.dot(c_strict.receptor_vec, c_strict.core_vec)
    assert fidelity_strict > fidelity_loose + 0.15


def test_parameter_sensitivity_gause_repulsion_beta() -> None:
    """Higher gause_repulsion (beta) must drive near-identical rivals apart (niche differentiation)."""
    no_repel = AlluvialHolobiontSwarm(
        gause_repulsion=0.0,
        gause_threshold=0.7,
        honesty_spring=0.02,
        enable_speciation=False,
    )
    strong_repel = AlluvialHolobiontSwarm(
        gause_repulsion=0.65,
        gause_threshold=0.7,
        honesty_spring=0.02,
        enable_speciation=False,
    )

    for s in (no_repel, strong_repel):
        s.release_document("r1", "Rival 1", [0.98, 0.20, 0.0])
        s.release_document("r2", "Rival 2", [0.98, -0.20, 0.0])

    q = QueryPulse([1.0, 0.0, 0.0], budget=1.0)
    for _ in range(6):
        no_repel.dispatch_query(q, max_hops=1)
        strong_repel.dispatch_query(q, max_hops=1)

    overlap_no_repel = models.dot(
        no_repel.cells["r1"].receptor_vec,
        no_repel.cells["r2"].receptor_vec,
    )
    overlap_strong_repel = models.dot(
        strong_repel.cells["r1"].receptor_vec,
        strong_repel.cells["r2"].receptor_vec,
    )
    assert overlap_strong_repel < overlap_no_repel - 0.05


def test_parameter_sensitivity_congestion_rent_gamma() -> None:
    """Crowded redundant clusters must pay higher rent and sporulate faster than isolated niche cells."""
    swarm = AlluvialHolobiontSwarm(
        base_metabolism=0.05,
        congestion_rent=0.20,
        rent_threshold=0.70,
    )
    # 8 redundant cells crowded around [1, 0, 0]
    for i in range(8):
        swarm.release_document(f"crowd_{i}", "Redundant FAQ", [1.0, 0.01 * i, 0.0], initial_energy=0.6)
    # 1 isolated specialist cell on [0, 0, 1]
    specialist = swarm.release_document("niche_1", "Unique runbook", [0.0, 0.0, 1.0], initial_energy=0.6)

    swarm.step_metabolism(dt=1.5)

    assert swarm.cells["crowd_0"].state == CellState.SPORE
    assert specialist.state == CellState.ACTIVE
    assert specialist.energy > 0.45


def test_vectorized_batch_scale_and_block_consistency() -> None:
    """Verify 4,000-cell vectorized dispatch & block-SGEMM metabolism equivalence and speed."""
    rng = np.random.default_rng(42)
    n_cells = 4000
    dim = 64
    raw_vecs = rng.normal(size=(n_cells, dim)).astype(np.float32)

    items = [(f"c_{i}", f"Chunk {i}", raw_vecs[i]) for i in range(n_cells)]

    s_small_block = AlluvialHolobiontSwarm()
    s_large_block = AlluvialHolobiontSwarm()
    s_small_block.release_documents_batch(items, initial_energy=0.8)
    s_large_block.release_documents_batch(items, initial_energy=0.8)

    t0 = time.perf_counter()
    for q_idx in range(10):
        q = QueryPulse(raw_vecs[q_idx * 13], budget=1.0)
        chain = s_small_block.dispatch_query(q, max_hops=3)
        s_large_block.dispatch_query(q, max_hops=3)
        assert len(chain) >= 1

    s_small_block.step_metabolism(block_size=128)
    s_large_block.step_metabolism(block_size=2048)
    elapsed = time.perf_counter() - t0

    # Should run in a fraction of a second via BLAS matrix operations
    assert elapsed < 1.5, f"Vectorized 4,000-cell run took unexpectedly long: {elapsed:.2f}s"

    energies_small = np.array([s_small_block.cells[f"c_{i}"].energy for i in range(n_cells)])
    energies_large = np.array([s_large_block.cells[f"c_{i}"].energy for i in range(n_cells)])
    np.testing.assert_allclose(energies_small, energies_large, rtol=1e-5, atol=1e-5)
