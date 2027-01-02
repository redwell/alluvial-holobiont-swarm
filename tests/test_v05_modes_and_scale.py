"""Tests for v0.5.0: Workload preset modes (#38), O(1) SoA cache, SporeIndex, and immune amnesty (#39)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import warnings

import numpy as np
import pytest

from ahs import (
    AHSRAGPipeline,
    AlluvialHolobiontSwarm,
    CellState,
    ExactNumPySporeIndex,
    LivingMemory,
    MODE_PROFILES,
    QueryPulse,
    SporeIndex,
    SwarmSnapshotStore,
    VALID_MODES,
)
from ahs.cli import main as cli_main
from ahs.models import normalize


def _unit_vec(seed: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize(rng.normal(size=dim).astype(np.float32))


def _assert_soa_matches_fresh_rebuild(swarm: AlluvialHolobiontSwarm) -> None:
    """Verify incremental SoA buffers match a fresh full rebuild within float32 tolerance."""
    swarm._ensure_cache()
    inc_active_ids = [c.cell_id for c in swarm._active_cells]
    inc_spore_ids = [c.cell_id for c in swarm._spore_cells]
    inc_active_cores = {c.cell_id: swarm._active_cores[i].copy() for i, c in enumerate(swarm._active_cells)}
    inc_active_receptors = {
        c.cell_id: swarm._active_receptors[i].copy() for i, c in enumerate(swarm._active_cells)
    }
    inc_active_epochs = {c.cell_id: float(swarm._active_epochs[i]) for i, c in enumerate(swarm._active_cells)}
    inc_spore_cores = {c.cell_id: swarm._spore_cores[i].copy() for i, c in enumerate(swarm._spore_cells)}
    inc_spore_epochs = {c.cell_id: float(swarm._spore_epochs[i]) for i, c in enumerate(swarm._spore_cells)}
    inc_origin_map = {
        oid: {swarm._active_cells[i].cell_id for i in idxs}
        for oid, idxs in swarm._active_origin_to_indices.items()
    }
    inc_cone = None if swarm._active_cone_axis is None else swarm._active_cone_axis.copy()

    # Check index bijection invariants before forced rebuild
    assert len(inc_active_ids) == len(set(inc_active_ids)) == len(swarm._active_index)
    assert len(inc_spore_ids) == len(set(inc_spore_ids)) == len(swarm._spore_index)
    for cid, idx in swarm._active_index.items():
        assert swarm._active_cells[idx].cell_id == cid
    for cid, idx in swarm._spore_index.items():
        assert swarm._spore_cells[idx].cell_id == cid

    # Force a clean rebuild and compare
    swarm._cache_dirty = True
    swarm._ensure_cache()

    ref_active_ids = [c.cell_id for c in swarm._active_cells]
    ref_spore_ids = [c.cell_id for c in swarm._spore_cells]
    assert set(inc_active_ids) == set(ref_active_ids)
    assert set(inc_spore_ids) == set(ref_spore_ids)

    for i, c in enumerate(swarm._active_cells):
        np.testing.assert_allclose(inc_active_cores[c.cell_id], swarm._active_cores[i], atol=1e-6)
        np.testing.assert_allclose(inc_active_receptors[c.cell_id], swarm._active_receptors[i], atol=1e-6)
        np.testing.assert_allclose(inc_active_epochs[c.cell_id], swarm._active_epochs[i], rtol=0, atol=0, equal_nan=True)
    for i, c in enumerate(swarm._spore_cells):
        np.testing.assert_allclose(inc_spore_cores[c.cell_id], swarm._spore_cores[i], atol=1e-6)
        np.testing.assert_allclose(inc_spore_epochs[c.cell_id], swarm._spore_epochs[i], rtol=0, atol=0, equal_nan=True)

    ref_origin_map = {
        oid: {swarm._active_cells[i].cell_id for i in idxs}
        for oid, idxs in swarm._active_origin_to_indices.items()
    }
    assert inc_origin_map == ref_origin_map
    if (ref_cone := swarm._active_cone_axis) is not None:
        assert inc_cone is not None
        np.testing.assert_allclose(inc_cone, ref_cone, atol=1e-5)
    else:
        assert inc_cone is None


# ---------------------------------------------------------------------------
# 1. Workload Preset Modes (#38)
# ---------------------------------------------------------------------------


def test_preset_modes_configure_distinct_physics() -> None:
    assert VALID_MODES == ("agent", "wiki", "strict", "news")
    assert set(MODE_PROFILES.keys()) == set(VALID_MODES)

    m_agent = LivingMemory()
    m_wiki = LivingMemory(mode="wiki")
    m_strict = LivingMemory(mode="strict")

    assert m_agent.mode == "agent"
    assert m_agent.swarm.adaptive_hop_stopping is True
    assert m_agent.swarm.amnesty_sleep_cycles == 0

    assert m_wiki.mode == "wiki"
    assert m_wiki.swarm.honesty_spring == pytest.approx(0.16)
    assert m_wiki.swarm.drift_lr == pytest.approx(0.18)
    assert m_wiki.swarm.base_metabolism == pytest.approx(0.03)
    assert m_wiki.swarm.amnesty_sleep_cycles == 10
    assert m_wiki.swarm.probation_breakthrough_margin == pytest.approx(0.25)

    assert m_strict.mode == "strict"
    assert m_strict.swarm.adaptive_hop_stopping is False
    assert m_strict.swarm.spore_breakthrough_margin == pytest.approx(0.0)
    assert m_strict.swarm.amnesty_sleep_cycles == 5
    assert m_strict.swarm.honesty_spring == pytest.approx(0.22)


def test_preset_mode_validation_and_conflicts() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        LivingMemory(mode="turbo")
    with pytest.raises(TypeError, match="mode must be a string"):
        LivingMemory(mode=123)  # type: ignore[arg-type]

    sw = AlluvialHolobiontSwarm()
    with pytest.raises(ValueError, match="both 'swarm' and 'mode'"):
        LivingMemory(swarm=sw, mode="wiki")
    with pytest.raises(ValueError, match="both 'swarm' and 'spore_index'"):
        LivingMemory(swarm=sw, spore_index=ExactNumPySporeIndex())


def test_mode_persistence_and_legacy_snapshot_compat(tmp_path: Path) -> None:
    store_dir = tmp_path / "wiki_store"
    mem = LivingMemory(mode="wiki", store=store_dir, auto_save=True)
    mem.remember("VPN certificate renewal happens every 90 days.", memory_id="vpn_cert")
    # Put cell into quarantined spore with dormant_sleep_cycles > 0 to verify round-trip
    cell = mem.swarm.cells["vpn_cert"]
    cell.rejection_count = 2
    mem.swarm._sporulate_cell(cell)
    cell.dormant_sleep_cycles = 4
    mem.save()

    reloaded = LivingMemory.load(store_dir)
    assert reloaded.mode == "wiki"
    assert reloaded.swarm.amnesty_sleep_cycles == 10
    assert reloaded.swarm.cells["vpn_cert"].dormant_sleep_cycles == 4

    # Re-opening with matching mode emits no warning; mismatched mode warns and honors saved mode
    with warnings.catch_warnings(record=True) as w_match:
        warnings.simplefilter("always")
        same = LivingMemory.open(store_dir, mode="wiki")
        assert same.mode == "wiki"
        assert len(w_match) == 0

    with pytest.warns(UserWarning, match="ignoring requested mode='strict'"):
        mismatch = LivingMemory.open(store_dir, mode="strict")
        assert mismatch.mode == "wiki"

    # Simulate legacy v0.4.0 snapshot (strip v0.5 fields)
    state_json = store_dir / "state" / "cells.json"
    payload = json.loads(state_json.read_text(encoding="utf-8"))
    payload.pop("mode", None)
    payload["config"].pop("amnesty_sleep_cycles", None)
    for c_meta in payload["cells"]:
        c_meta.pop("dormant_sleep_cycles", None)
    state_json.write_text(json.dumps(payload), encoding="utf-8")

    legacy = LivingMemory.load(store_dir)
    assert legacy.mode == "agent"
    assert legacy.swarm.amnesty_sleep_cycles == 0
    assert legacy.swarm.cells["vpn_cert"].dormant_sleep_cycles == 0


def test_cli_mode_flag_creates_and_persists_mode(tmp_path: Path) -> None:
    doc = tmp_path / "runbook.md"
    doc.write_text("# Incident Runbook\nRestart the queue worker if backlog exceeds 1000.\n", encoding="utf-8")
    store_dir = tmp_path / "cli_store"

    assert cli_main(["--store", str(store_dir), "--mode", "strict", "ingest", str(doc)]) == 0
    assert cli_main(["--store", str(store_dir), "sleep"]) == 0
    assert cli_main(["--store", str(store_dir), "status"]) == 0

    loaded = SwarmSnapshotStore(store_dir).load()
    assert loaded.mode == "strict"
    assert loaded.adaptive_hop_stopping is False
    assert loaded.amnesty_sleep_cycles == 5


# ---------------------------------------------------------------------------
# 2. Time-Decayed Immune Amnesty (#39)
# ---------------------------------------------------------------------------


def test_immune_amnesty_rescues_rare_doc_to_probation_never_zero() -> None:
    # Default agent mode (amnesty=0): quarantined spore stays permanently quarantined
    sw_agent = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.15,
        germination_threshold=0.20,
        amnesty_sleep_cycles=0,
    )
    v_rare = _unit_vec(101)
    c_a = sw_agent.release_document("rare", "disaster recovery steps", v_rare)
    c_a.rejection_count = 2
    sw_agent._sporulate_cell(c_a)
    for _ in range(25):
        sw_agent.step_metabolism(dt=1.0)
    assert c_a.rejection_count == 2
    tr_a = sw_agent.propose_chain(QueryPulse(v_rare), max_hops=1)
    assert tr_a.cells == []

    # Wiki-like amnesty (amnesty_sleep_cycles=4): decays 2 -> 1 (probation), NOT 0!
    sw_wiki = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.15,
        germination_threshold=0.20,
        probation_breakthrough_margin=0.25,
        amnesty_sleep_cycles=4,
    )
    c_w = sw_wiki.release_document("rare", "disaster recovery steps", v_rare)
    c_w.rejection_count = 2
    sw_wiki._sporulate_cell(c_w)

    # Even with 0 active cells, amnesty ticks progress cleanly (no total-starvation deadlock!)
    for step in range(3):
        sw_wiki.step_metabolism(dt=1.0)
        assert c_w.rejection_count == 2
        assert sw_wiki.last_sleep_amnestied == 0
        assert c_w.dormant_sleep_cycles == step + 1

    # 4th sleep cycle grants amnesty to probation (rejection_count = 1, still SPORE!)
    sw_wiki.step_metabolism(dt=1.0)
    assert sw_wiki.last_sleep_amnestied == 1
    assert c_w.state == CellState.SPORE
    assert c_w.energy == 0.0
    assert c_w.rejection_count == 1
    assert c_w.dormant_sleep_cycles == 0

    # Further sleep cycles never drop probation below 1 (AmnestyFloorAction!)
    for _ in range(10):
        sw_wiki.step_metabolism(dt=1.0)
    assert c_w.rejection_count == 1

    # Weak/mediocre query fails probation bar; exact rare query wakes it up!
    v_weak = normalize(0.35 * v_rare + 0.94 * _unit_vec(202))
    tr_weak = sw_wiki.propose_chain(QueryPulse(v_weak), max_hops=1)
    assert tr_weak.cells == []

    tr_exact = sw_wiki.propose_chain(QueryPulse(v_rare), max_hops=1)
    assert [c.cell_id for c in tr_exact.cells] == ["rare"]
    assert tr_exact.proposals[0].germinated_from_spore is True
    assert c_w.dormant_sleep_cycles == 0


def test_amnesty_does_not_tick_newly_sporulated_same_cycle_and_steps_by_one() -> None:
    sw = AlluvialHolobiontSwarm(amnesty_sleep_cycles=2, base_metabolism=1.0)
    v = _unit_vec(7)
    c = sw.release_document("c3", "chronic", v, initial_energy=0.5)
    c.rejection_count = 3
    # First sleep sporulates c; must NOT also increment dormant_sleep_cycles in the same tick
    sw.step_metabolism(dt=1.0)
    assert c.state == CellState.SPORE
    assert c.dormant_sleep_cycles == 0
    assert c.rejection_count == 3

    # 2 ticks -> 3 decays to 2 (still quarantined)
    sw.step_metabolism(dt=1.0)
    sw.step_metabolism(dt=1.0)
    assert c.rejection_count == 2
    assert sw.last_sleep_amnestied == 1

    # 2 more ticks -> 2 decays to 1 (probation)
    sw.step_metabolism(dt=1.0)
    sw.step_metabolism(dt=1.0)
    assert c.rejection_count == 1
    assert sw.last_sleep_amnestied == 1


# ---------------------------------------------------------------------------
# 3. O(1) Incremental SoA Buffer Parity & Zero-Rebuild Guarantee (#39)
# ---------------------------------------------------------------------------


def test_incremental_soa_zero_rebuilds_and_exact_parity() -> None:
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.15,
        germination_threshold=0.20,
        base_metabolism=0.18,
        amnesty_sleep_cycles=3,
    )
    dim = 32
    items = [(f"doc_{i}", f"content {i}", _unit_vec(i, dim)) for i in range(40)]
    sw.release_documents_batch(items, initial_energy=0.8)

    # First ensure_cache builds buffers once
    sw._ensure_cache()
    assert sw._cache_rebuilds == 1

    rng = np.random.default_rng(999)
    # Mix single releases, queries, settlements (adoptions + rejections + displacement), sleep, germinations
    for step in range(120):
        if step % 20 == 5:
            nid = f"late_{step}"
            sw.release_document(nid, f"late doc {step}", _unit_vec(1000 + step, dim))

        target_seed = int(rng.integers(0, 40))
        q = normalize(_unit_vec(target_seed, dim) + 0.1 * _unit_vec(5000 + step, dim))
        tr = sw.propose_chain(QueryPulse(q), max_hops=3)
        if tr.proposals:
            # Adopt first half of trials, reject some to trigger sporulation & germination
            if step % 3 == 0:
                weights = {tr.proposals[0].cell.cell_id: 1.0}
            else:
                weights = {p.cell.cell_id: 0.0 for p in tr.proposals}
            sw.settle_feedback(tr, adoption_weights=weights, rejection_penalty=0.35)

        if step % 8 == 7:
            sw.step_metabolism(dt=1.0)
            sw.run_sleep_replay()

    # Across 120 mixed lifecycle steps (releases, sporulations, germinations, sleep), ZERO full rebuilds!
    assert sw._cache_rebuilds == 1
    _assert_soa_matches_fresh_rebuild(sw)


# ---------------------------------------------------------------------------
# 4. Pluggable SporeIndex Backend (#39)
# ---------------------------------------------------------------------------


class _SpySporeIndex(ExactNumPySporeIndex):
    """Spy wrapper around ExactNumPySporeIndex recording incremental hook calls."""

    def __init__(self) -> None:
        super().__init__()
        self.rebuilds = 0
        self.adds: List[str] = []
        self.removes: List[str] = []
        self.searches = 0

    def rebuild(self, cell_ids: Sequence[str], cores: np.ndarray) -> None:
        self.rebuilds += 1
        super().rebuild(cell_ids, cores)

    def add(self, cell_id: str, core_vec: np.ndarray) -> None:
        self.adds.append(cell_id)
        super().add(cell_id, core_vec)

    def remove(self, cell_id: str) -> None:
        self.removes.append(cell_id)
        super().remove(cell_id)

    def search(self, query: np.ndarray, *, threshold: float, top_k: int) -> List[Tuple[str, float]]:
        self.searches += 1
        return super().search(query, threshold=threshold, top_k=top_k)


def test_pluggable_spore_index_matches_builtin_and_syncs_incrementally() -> None:
    spy = _SpySporeIndex()
    assert isinstance(spy, SporeIndex)

    mem_idx = LivingMemory(mode="wiki", spore_index=spy)
    mem_ref = LivingMemory(mode="wiki")

    docs = [
        ("alpha", "Kubernetes pod autoscaling HPA target CPU utilization"),
        ("beta", "PostgreSQL vacuum analyze autovacuum dead tuples"),
        ("gamma", "Disaster recovery regional failover DNS TTL runbook"),
    ]
    mem_idx.remember_many(docs)
    mem_ref.remember_many(docs)

    # Put all docs into dormant SPORE via sleep cycles
    for _ in range(40):
        mem_idx.sleep(dt=1.0)
        mem_ref.sleep(dt=1.0)

    assert len(spy) == 3
    assert set(spy.adds) == {"alpha", "beta", "gamma"}

    # Query rare doc -> must search spy index, germinate identically, and remove from spy index
    r_idx = mem_idx.recall("Disaster recovery regional failover DNS", top_k=1)
    r_ref = mem_ref.recall("Disaster recovery regional failover DNS", top_k=1)

    assert spy.searches >= 1
    assert r_idx.ids == r_ref.ids == ["gamma"]
    assert r_idx.germinated_ids == ["gamma"]
    assert "gamma" in spy.removes
    assert len(spy) == 2


# ---------------------------------------------------------------------------
# 5. Runtime Safety Invariant Fuzz with Amnesty Enabled
# ---------------------------------------------------------------------------


def test_runtime_tla_invariants_hold_under_amnesty_fuzz() -> None:
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.15,
        germination_threshold=0.20,
        amnesty_sleep_cycles=3,
        max_clones_per_doc=3,
        max_tubes_per_cell=4,
        max_tube_capacity=2.0,
    )
    dim = 16
    sw.release_documents_batch([(f"d{i}", f"text {i}", _unit_vec(i, dim)) for i in range(12)])
    rng = np.random.default_rng(2026)

    for step in range(300):
        q = _unit_vec(int(rng.integers(0, 12)), dim)
        tr = sw.propose_chain(QueryPulse(q), max_hops=2)
        if tr.proposals:
            w: Dict[str, float] = {}
            for p in tr.proposals:
                w[p.cell.cell_id] = 1.0 if rng.random() < 0.45 else 0.0
            sw.settle_feedback(tr, adoption_weights=w, rejection_penalty=0.30)

        if step % 4 == 3:
            # Snapshot quarantined spores before metabolism to verify AmnestyFloorAction
            pre_quar = {
                cid: c.rejection_count
                for cid, c in sw.cells.items()
                if c.state == CellState.SPORE and c.rejection_count >= 2
            }
            sw.step_metabolism(dt=1.0)
            for cid in pre_quar:
                c = sw.cells[cid]
                assert c.state == CellState.SPORE
                assert c.energy == 0.0
                assert c.rejection_count >= 1
            sw.run_sleep_replay()

        # Verify core TLA+ Safety invariants at every step
        origin_active: Dict[str, int] = {}
        for c in sw.cells.values():
            assert 0.0 <= c.energy <= sw.max_energy + 1e-6
            if c.state == CellState.SPORE:
                assert c.energy == 0.0
                assert c.adoption_count == 0
                assert c.tubes == {}
                for other in sw.cells.values():
                    assert c.cell_id not in other.tubes
            else:
                assert c.rejection_count < 3
                assert len(c.tubes) <= sw.max_tubes_per_cell
                assert sum(c.tubes.values()) <= sw.max_tube_capacity + 1e-5
                oid = c.origin_id or c.cell_id
                origin_active[oid] = origin_active.get(oid, 0) + 1
                for tid in c.tubes:
                    assert tid != c.cell_id
                    assert sw.cells[tid].origin_id != oid
        for cnt in origin_active.values():
            assert cnt <= sw.max_clones_per_doc


# ---------------------------------------------------------------------------
# 6. Adversarial Review Edge-Case Hardening (#1–#13)
# ---------------------------------------------------------------------------


def test_exact_numpy_spore_index_validation_and_edge_cases() -> None:
    idx = ExactNumPySporeIndex(initial_capacity=2)
    v1 = _unit_vec(1, 8)
    v2 = _unit_vec(2, 8)
    idx.add("a", v1)
    idx.add("b", v2)
    # Updating existing key with matching dim succeeds
    idx.add("a", v2)
    assert len(idx) == 2

    # Dimension mismatch on non-empty index MUST raise (never read uninitialized memory!)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        idx.add("c", _unit_vec(3, 16))
    with pytest.raises(ValueError, match="Dimension mismatch"):
        idx.add("a", _unit_vec(3, 16))
    with pytest.raises(ValueError, match="non-empty 1D"):
        idx.add("bad", np.array([0.5], dtype=np.float32)[:0])
    with pytest.raises(ValueError, match="non-empty 1D"):
        idx.add("bad2d", np.zeros((1, 8), dtype=np.float32))

    # Duplicate IDs or bad shapes in rebuild MUST raise
    with pytest.raises(ValueError, match="duplicate"):
        idx.rebuild(["x", "x"], np.vstack([v1, v2]))
    with pytest.raises(ValueError, match="2D array"):
        idx.rebuild(["x"], v1)
    with pytest.raises(ValueError, match="does not match"):
        idx.rebuild(["x"], np.vstack([v1, v2]))

    # Removing non-existent key is a safe no-op; top_k <= 0 returns []
    idx.remove("does_not_exist")
    assert idx.search(v1, threshold=0.0, top_k=0) == []
    assert idx.search(v1, threshold=0.0, top_k=-1) == []

    # Empty rebuild clears cleanly
    idx.rebuild([], np.empty((0, 8), dtype=np.float32))
    assert len(idx) == 0
    assert idx.search(v1, threshold=0.0, top_k=5) == []


def test_spore_index_expands_top_k_past_64_quarantined_spores() -> None:
    """Verify SporeIndex backend does not suffer top_k=64 starvation when >64 top spores are quarantined."""
    dim = 32
    q = _unit_vec(500, dim)
    idx = ExactNumPySporeIndex()
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.20,
        germination_threshold=0.30,
        spore_index=idx,
    )
    # 70 quarantined spores identical to q, plus 1 eligible spore slightly lower (~0.95)
    for i in range(70):
        c = sw.release_document(f"quar_{i}", f"bad {i}", q)
        c.rejection_count = 2
        sw._sporulate_cell(c)
    eligible_vec = normalize(0.95 * q + 0.31 * _unit_vec(501, dim))
    elig = sw.release_document("eligible_65", "real answer", eligible_vec)
    sw._sporulate_cell(elig)

    tr = sw.propose_chain(QueryPulse(q), max_hops=1)
    assert [c.cell_id for c in tr.cells] == ["eligible_65"]
    assert tr.proposals[0].germinated_from_spore is True


def test_step_metabolism_validates_dt() -> None:
    sw = AlluvialHolobiontSwarm(amnesty_sleep_cycles=2)
    c = sw.release_document("d1", "hello", _unit_vec(1, 16), initial_energy=1.0)
    for bad_dt in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="dt must be finite and >= 0.0"):
            sw.step_metabolism(dt=bad_dt)
    # dt == 0.0 is a clean no-op
    sw.step_metabolism(dt=0.0)
    assert c.energy == pytest.approx(1.0)
    assert sw.last_sleep_amnestied == 0


def test_release_documents_batch_is_atomic_on_error() -> None:
    sw = AlluvialHolobiontSwarm()
    sw.release_document("ok0", "base", _unit_vec(1, 8))
    sw._ensure_cache()
    assert sw._cache_dirty is False

    # Second item has mismatched dim (16 != 8) -> entire batch must roll back without partial mutation!
    with pytest.raises(ValueError, match="Vector dimension mismatch"):
        sw.release_documents_batch([("ok1", "good", _unit_vec(2, 8)), ("bad", "wrong", _unit_vec(3, 16))])

    assert "ok1" not in sw.cells
    assert "bad" not in sw.cells
    assert len(sw.cells) == 1
    _assert_soa_matches_fresh_rebuild(sw)


def test_anisotropic_cone_incremental_soa_parity() -> None:
    """Exercise anisotropic dense cone path in _refresh_cone_axis and _assert_soa_matches_fresh_rebuild."""
    dim = 32
    axis = _unit_vec(900, dim)
    rng = np.random.default_rng(42)
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.35,
        cone_preserving=True,
        spore_index=ExactNumPySporeIndex(),
    )
    items = []
    for i in range(40):
        noise_u = normalize(rng.normal(size=dim).astype(np.float32))
        v = normalize(0.75 * axis + 0.66 * noise_u)
        items.append((f"cone_{i}", f"cone doc {i}", v))
    sw.release_documents_batch(items)
    sw._ensure_cache()
    assert sw._active_cone_axis is not None
    assert sw._cache_rebuilds == 1

    # Sporulate & germinate inside anisotropic cone without triggering full rebuilds
    sw._sporulate_cell(sw.cells["cone_0"])
    sw._sporulate_cell(sw.cells["cone_1"])
    sw._ensure_cache()
    assert sw._active_cone_axis is not None
    assert sw._cache_rebuilds == 1
    _assert_soa_matches_fresh_rebuild(sw)


def test_pipeline_mode_penalties_and_corrupted_snapshot_mode(tmp_path: Path) -> None:
    # Verify AHSRAGPipeline.ask() enforces mode-specific default_rejection_penalty (0.25 vs 0.10)
    from ahs.llm import CitationResult

    class _RejectAllGenerator:
        def generate(self, question: str, cells: Sequence[object]) -> CitationResult:
            return CitationResult(answer="No citation.", citations={})

    p_agent = AHSRAGPipeline(mode="agent", generator=_RejectAllGenerator())  # type: ignore[arg-type]
    p_strict = AHSRAGPipeline(mode="strict", generator=_RejectAllGenerator())  # type: ignore[arg-type]
    c_a = p_agent.ingest_document("d1", "API timeout policy is 30 seconds.", initial_energy=1.0)[0]
    c_s = p_strict.ingest_document("d1", "API timeout policy is 30 seconds.", initial_energy=1.0)[0]
    p_agent.ask("API timeout policy", top_k=1)
    p_strict.ask("API timeout policy", top_k=1)
    assert c_a.energy == pytest.approx(0.75, abs=1e-5)
    assert c_s.energy == pytest.approx(0.90, abs=1e-5)

    # Also verify LivingMemory.feedback() mode default penalties (0.25 vs 0.10)
    m_agent = LivingMemory(mode="agent")
    m_strict = LivingMemory(mode="strict")
    m_agent.remember("API timeout policy is 30 seconds.", memory_id="d1", initial_energy=1.0)
    m_strict.remember("API timeout policy is 30 seconds.", memory_id="d1", initial_energy=1.0)
    r_a = m_agent.recall("API timeout policy", top_k=1)
    r_s = m_strict.recall("API timeout policy", top_k=1)
    m_agent.feedback(r_a, adopted=[])
    m_strict.feedback(r_s, adopted=[])
    assert m_agent.swarm.cells["d1"].energy == pytest.approx(0.75, abs=1e-5)
    assert m_strict.swarm.cells["d1"].energy == pytest.approx(0.90, abs=1e-5)

    # Verify AHSRAGPipeline.open_or_create warns on mismatched mode & validates invalid mode
    store_dir = tmp_path / "pipe_store"
    p = AHSRAGPipeline.open_or_create(store_dir, mode="wiki")
    p.ingest_document("r1", "Wiki runbook content.")
    with pytest.warns(UserWarning, match="ignoring requested mode='strict'"):
        p2 = AHSRAGPipeline.open_or_create(store_dir, mode="strict")
        assert p2.swarm.mode == "wiki"
    with pytest.raises(ValueError, match="Unknown mode"):
        AHSRAGPipeline.open_or_create(store_dir, mode="nonexistent")

    # Verify SwarmSnapshotStore.load normalizes uppercase mode, handles null, rejects garbage
    state_json = store_dir / "state" / "cells.json"
    payload = json.loads(state_json.read_text(encoding="utf-8"))
    payload["mode"] = "WIKI"
    payload["cells"][0]["dormant_sleep_cycles"] = None
    state_json.write_text(json.dumps(payload), encoding="utf-8")
    norm = SwarmSnapshotStore(store_dir).load()
    assert norm.mode == "wiki"

    payload["mode"] = None
    state_json.write_text(json.dumps(payload), encoding="utf-8")
    assert SwarmSnapshotStore(store_dir).load().mode == "agent"

    payload["mode"] = "invalid_mode"
    state_json.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown mode"):
        SwarmSnapshotStore(store_dir).load()

