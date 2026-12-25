"""Public API tests for the 5-line `LivingMemory` / `AgentMemory` facade."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ahs
from ahs import AgentMemory, AlluvialHolobiontSwarm, LivingMemory, LocalHashingEmbedder, MemoryHit, RecallResult
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.models import CellState


def test_public_exports_and_alias() -> None:
    assert AgentMemory is LivingMemory
    assert isinstance(ahs.__version__, str) and ahs.__version__
    for name in ("LivingMemory", "AgentMemory", "MemoryHit", "RecallResult", "__version__"):
        assert name in ahs.__all__


def test_five_line_lifecycle_and_immune_culling() -> None:
    mem = LivingMemory()
    id1 = mem.remember("API rate limit v1: 60 requests per minute.", memory_id="rate_v1")
    id2 = mem.remember("API rate limit v2: 300 requests per minute.", memory_id="rate_v2")
    id_auto = mem.remember("PostgreSQL WAL archiving runs every 5 minutes.")
    assert id1 == "rate_v1"
    assert id2 == "rate_v2"
    assert id_auto.startswith("mem_")

    for _ in range(3):
        hits = mem.recall("What is the API rate limit?", top_k=3)
        assert isinstance(hits, RecallResult)
        assert len(hits) >= 1
        assert all(isinstance(h, MemoryHit) for h in hits)
        payouts = mem.feedback(hits, adopted=["rate_v2"])
        assert isinstance(payouts, dict)

    assert mem.swarm.cells["rate_v2"].state == CellState.ACTIVE
    assert mem.swarm.cells["rate_v1"].state == CellState.SPORE

    stats = mem.sleep(dt=1.0)
    assert "bypasses_created" in stats
    assert stats["unique_origins"] == 3
    assert stats["dormant_spores"] >= 1
    verify_tla_safety_invariants(mem.swarm)


def test_remember_many_recall_helpers_and_feedback_variants() -> None:
    mem = LivingMemory()
    ids = mem.remember_many(
        [
            ("k1", "Kubernetes ingress uses Envoy Gateway."),
            "Redis sentinel handles cache failover automatically.",
        ]
    )
    assert ids[0] == "k1"
    assert ids[1].startswith("mem_")

    hits = mem.recall("Kubernetes Envoy Gateway ingress", top_k=2)
    assert hits.ids == [h.memory_id for h in hits]
    assert hits.origin_ids == [h.origin_id for h in hits]
    assert hits.contents == [h.content for h in hits]
    assert isinstance(hits.germinated_ids, list)
    ctx = hits.format_context()
    assert "[k1]" in ctx

    # Continuous weight mapping
    payouts = mem.feedback(hits, adopted={"k1": 0.9})
    assert payouts.get("k1", 0.0) > 0.0

    # Set of IDs (also works with bare QueryTrace)
    hits2 = mem.recall("Redis sentinel failover", top_k=2)
    mem.feedback(hits2.trace, adopted={ids[1]})

    # Guardrails: read_only on both RecallResult and bare QueryTrace, bare str on feedback & remember_many
    ro_hits = mem.recall("Kubernetes", top_k=2, read_only=True)
    assert ro_hits.read_only is True
    assert ro_hits.trace.read_only is True
    with pytest.raises(ValueError, match="read_only"):
        mem.feedback(ro_hits, adopted=["k1"])
    with pytest.raises(ValueError, match="read_only"):
        mem.feedback(ro_hits.trace, adopted=["k1"])

    with pytest.raises(TypeError, match="bare str"):
        mem.feedback(hits, adopted="k1")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare str"):
        mem.remember_many("single string should not be sharded into characters")

    verify_tla_safety_invariants(mem.swarm)


def test_feedback_origin_id_matching_for_speciated_clones() -> None:
    """Both Sequence and Mapping `adopted` forms match speciated daughter clones by `origin_id`."""
    emb = LocalHashingEmbedder(dim=64)
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.05,
        germination_threshold=0.10,
        enable_speciation=True,
        split_strain_threshold=0.01,
        split_energy_threshold=0.5,
        max_energy=2.5,
    )
    mem = LivingMemory(embedder=emb, swarm=sw)
    mem.remember("Python async runtime event loop tuning guide.", memory_id="orig", initial_energy=1.8)
    parent = mem.swarm.cells["orig"]
    dipole = np.zeros(64, dtype=np.float32)
    dipole[0] = 1.0
    parent.shear_strain = 1.0
    parent.strain_dipole = dipole
    clone = mem.swarm._maybe_speciate(parent)
    assert clone is not None
    assert clone.cell_id != "orig" and clone.origin_id == "orig"

    # Sporulate parent so recall routes strictly to the daughter clone
    mem.swarm._sporulate_cell(parent)
    hits1 = mem.recall("Python async runtime event loop tuning", top_k=1)
    assert hits1.ids == [clone.cell_id]
    p1 = mem.feedback(hits1, adopted=["orig"])
    assert p1.get(clone.cell_id, 0.0) > 0.0
    assert clone.rejection_count == 0

    hits2 = mem.recall("Python async runtime event loop tuning", top_k=1)
    assert hits2.ids == [clone.cell_id]
    p2 = mem.feedback(hits2, adopted={"orig": 0.9})
    assert p2.get(clone.cell_id, 0.0) > 0.0
    assert clone.rejection_count == 0
    verify_tla_safety_invariants(mem.swarm)


def test_save_load_open_and_autosave_persistence(tmp_path: Path) -> None:
    snap = tmp_path / "mem_store"
    mem = LivingMemory.open(snap, embedder=LocalHashingEmbedder(dim=128), auto_save=True)
    mem.remember("Billing invoices are finalized on the 1st of each month.", memory_id="billing")
    hits = mem.recall("When are billing invoices finalized?", top_k=1)
    mem.feedback(hits, adopted=["billing"])
    mem.sleep()

    # Load infers dim=128 automatically when embedder is omitted
    reloaded = LivingMemory.load(snap)
    assert reloaded.embedder.dim == 128
    assert reloaded.status()["unique_origins"] == 1
    assert reloaded.swarm.cells["billing"].adoption_count == 1
    ro = reloaded.recall("billing invoices finalized", top_k=1, read_only=True)
    assert ro.ids == ["billing"]

    # Subsequent auto-generated IDs must not collide with loaded cells
    new_id = reloaded.remember("Support SLA response target is 15 minutes.")
    assert new_id not in {"billing"}
    reloaded.save()

    # Re-opening existing store loads persisted state
    reopened = LivingMemory.open(snap)
    assert reopened.status()["unique_origins"] == 2
    verify_tla_safety_invariants(reopened.swarm)

    # Dimension mismatches raise clear ValueError on load() and open()
    with pytest.raises(ValueError, match="dim"):
        LivingMemory.load(snap, embedder=LocalHashingEmbedder(dim=64))
    with pytest.raises(ValueError, match="dim"):
        LivingMemory.open(snap, dim=64)

    # Reloading a dense-neural-threshold snapshot without embedder emits UserWarning
    dense_snap = tmp_path / "dense_store"
    dense_sw = AlluvialHolobiontSwarm(germination_threshold=0.44, canopy_absorption_threshold=0.28)
    dense_mem = LivingMemory(embedder=LocalHashingEmbedder(dim=64), swarm=dense_sw)
    dense_mem.remember("Dense neural memory fact.", memory_id="d1")
    dense_mem.save(dense_snap)
    with pytest.warns(UserWarning, match="dense-neural"):
        LivingMemory.load(dense_snap)


def test_validation_errors_and_immutability_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown embedder provider"):
        LivingMemory(embedder="unsupported_backend")
    with pytest.raises(TypeError, match="embedder"):
        LivingMemory(embedder=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dim"):
        LivingMemory(dim=0)
    with pytest.raises(ValueError, match="dim"):
        LivingMemory(embedder="openai", dim=-5)
    with pytest.raises(ValueError, match="dim"):
        LivingMemory(embedder=LocalHashingEmbedder(dim=128), dim=256)

    mem = LivingMemory()
    with pytest.raises(ValueError, match="empty"):
        mem.remember("   ")
    with pytest.raises(ValueError, match="memory_id"):
        mem.remember("Valid content", memory_id="")
    with pytest.raises(ValueError, match="memory_id"):
        mem.remember("Valid content", memory_id="   ")

    # Duplicate memory_id protection (prevents silent Vault desync)
    mem.remember("Original fact v1.", memory_id="fact_1")
    with pytest.raises(ValueError, match="already exists"):
        mem.remember("Revised fact v2.", memory_id="fact_1")
    seq_before = mem._id_seq
    with pytest.raises(ValueError, match="already exists"):
        mem.remember_many(["Auto fact", ("fact_1", "Overwrite attempt")])
    assert mem._id_seq == seq_before  # failed batch must not mutate sequence state
    with pytest.raises(ValueError, match="duplicated"):
        mem.remember_many([("dup", "A"), ("dup", "B")])

    with pytest.raises(ValueError, match="top_k"):
        mem.recall("hello", top_k=0)
    with pytest.raises(ValueError, match="snapshot path"):
        mem.save()
    with pytest.raises(FileNotFoundError):
        LivingMemory.load(tmp_path / "does_not_exist")
