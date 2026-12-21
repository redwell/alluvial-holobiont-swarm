import pytest
import numpy as np
import math
import tempfile
from pathlib import Path

from ahs.models import Vector, QueryPulse, CellState
from ahs.swarm import AlluvialHolobiontSwarm
from ahs.storage import SwarmSnapshotStore
import sys
sys.path.append(str(Path(__file__).parent))
from test_tla_invariants import _assert_tla_safety_invariants

def test_step4_canopy_transmittance_and_selective_spore_germination():
    dim = 4
    swarm = AlluvialHolobiontSwarm(
        enable_speciation=True,
        canopy_absorption_threshold=0.291,
        canopy_transmittance_margin=0.12,
        spore_breakthrough_margin=0.01,
        germination_threshold=0.432,
        max_energy=3.0,
    )
    swarm._dim = dim

    # Add an active cell that acts as the canopy
    c1 = swarm.release_document("doc1", "Active Canopy", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    # Add a strong spore cell that matches the query
    c2 = swarm.release_document("doc2", "Dormant Match Strong", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    # Add a weaker bystander spore cell
    c3 = swarm.release_document("doc3", "Dormant Match Weak", np.array([0.0, 0.6, 0.8, 0.0], dtype=np.float32), initial_energy=0.9)
    
    swarm._sporulate_cell(c2)
    swarm._sporulate_cell(c3)
    swarm._cache_dirty = True

    # Query exactly matches doc2, and matches doc1 by ~0.42 (acting as background noise canopy)
    # doc3 matches by 0.6 (>= germination threshold, but weaker than doc2)
    q = np.array([0.42, 0.9, 0.1, 0.0], dtype=np.float32)
    q = q / np.linalg.norm(q)
    pulse = QueryPulse(vec=q, budget=1.15)

    trace = swarm.propose_chain(pulse, max_hops=1, read_only=False)
    
    assert c2.state == CellState.ACTIVE, "Spore should have germinated due to canopy transmittance"
    assert c3.state == CellState.SPORE, "Bystander weaker spore should NOT have germinated"
    assert c3.energy == 0.0, "Bystander weaker spore should not gain energy"
    assert trace.proposals[0].cell.cell_id == "doc2", "Trace should pick the newly germinated strong spore"

def test_step4_read_only_transmittance_does_not_mutate():
    dim = 4
    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.291,
        canopy_transmittance_margin=0.12,
        spore_breakthrough_margin=0.01,
        germination_threshold=0.432,
    )
    swarm._dim = dim
    c1 = swarm.release_document("doc1", "Active Canopy", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    c2 = swarm.release_document("doc2", "Dormant Match", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    swarm._sporulate_cell(c2)
    
    q = np.array([0.42, 0.9, 0.1, 0.0], dtype=np.float32)
    q = q / np.linalg.norm(q)
    pulse = QueryPulse(vec=q, budget=1.15)
    
    trace = swarm.propose_chain(pulse, max_hops=1, read_only=True)
    assert trace.proposals[0].cell.cell_id == "doc2"
    assert c2.state == CellState.SPORE
    assert c2.energy == 0.0

def test_step4_active_hijack_prevention():
    dim = 4
    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.5,
        canopy_transmittance_margin=0.2,
        spore_breakthrough_margin=0.01,
        germination_threshold=0.3,
    )
    swarm._dim = dim
    c1 = swarm.release_document("doc1", "Active Strong", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    c2 = swarm.release_document("doc2", "Dormant Weak", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), initial_energy=0.9)
    swarm._sporulate_cell(c2)

    # q heavily favors c1 (0.8), but c2 also qualifies for germination (0.6)
    q = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    q = q / np.linalg.norm(q)
    
    pulse = QueryPulse(vec=q, budget=1.0)
    trace = swarm.propose_chain(pulse, max_hops=1, read_only=False)
    
    # Active c1 should win, dormant c2 should remain asleep
    assert trace.proposals[0].cell.cell_id == "doc1"
    assert c2.state == CellState.SPORE
    assert c2.energy == 0.0
    
def test_step4_max_energy_homeostasis_full():
    dim = 2
    swarm = AlluvialHolobiontSwarm(max_energy=2.0)
    swarm._dim = dim
    
    # test release_document
    c1 = swarm.release_document("doc1", "Text", np.array([1.0, 0.0], dtype=np.float32), initial_energy=2.5)
    assert c1.energy <= 2.0 + 1e-6
    
    # test release_documents_batch
    batch = swarm.release_documents_batch([("doc2", "T2", np.array([0.0, 1.0], dtype=np.float32))], initial_energy=5.0)
    assert batch[0].energy <= 2.0 + 1e-6
    
    # test settle_feedback
    pulse = QueryPulse(vec=np.array([1.0, 0.0], dtype=np.float32), budget=2.0)
    trace = swarm.propose_chain(pulse, max_hops=1, read_only=False)
    swarm.settle_feedback(trace, adoption_weights={"doc1": 1.0})
    assert c1.energy <= 2.0 + 1e-6
    
    # test propose_chain (spore germination with high budget)
    swarm._sporulate_cell(c1)
    pulse = QueryPulse(vec=np.array([1.0, 0.0], dtype=np.float32), budget=4.5)
    trace = swarm.propose_chain(pulse, max_hops=1, read_only=False)
    assert c1.energy <= 2.0 + 1e-6
    
    # test snapshot max_energy cap
    with tempfile.TemporaryDirectory() as td:
        store = SwarmSnapshotStore(Path(td))
        # forcibly violate invariant
        c1.energy = 5.0 
        store.save(swarm)
        swarm2 = store.load()
        assert swarm2.cells["doc1"].energy <= 2.0 + 1e-6

def test_tla_invariants_under_dynamic_document_influx_and_superbloom_fuzzing():
    dim = 4
    swarm = AlluvialHolobiontSwarm(max_energy=3.0)
    swarm._dim = dim
    
    c1 = swarm.release_document("d1", "base", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 1.0)
    rng = np.random.default_rng(42)
    
    for step in range(50):
        if rng.random() < 0.2:
            vec = rng.normal(size=dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            swarm.release_document(f"dyn_{step}", "noise", vec, 1.0)
            _assert_tla_safety_invariants(swarm)
        
        vec = rng.normal(size=dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        budget = float(rng.uniform(0.5, 4.0)) # include budget > max_energy
        pulse = QueryPulse(vec=vec, budget=budget)
        
        trace = swarm.propose_chain(pulse, max_hops=2, read_only=False)
        _assert_tla_safety_invariants(swarm)
        
        if rng.random() < 0.5:
            weights = {p.cell.cell_id: float(rng.random()) for p in trace.proposals}
            swarm.settle_feedback(trace, adoption_weights=weights)
            _assert_tla_safety_invariants(swarm)
            
        swarm.step_metabolism(dt=1.0)
        _assert_tla_safety_invariants(swarm)
        
        swarm.run_sleep_replay()
        _assert_tla_safety_invariants(swarm)
