"""Tests for v0.9.0 no-signal trace dismiss/clear, memory listing, and safe revive/retire lifecycle ops."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ahs import AHSMCPServer, AlluvialHolobiontSwarm, LivingMemory, LocalHashingEmbedder, SwarmSnapshotStore
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.cli import main as cli_main
from ahs.models import CellState


def _mcp_call(server: AHSMCPServer, name: str, arguments: dict | None = None) -> dict:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
    )
    assert isinstance(resp, dict) and "result" in resp
    return resp["result"]


def _mcp_payload(tool_result: dict) -> dict:
    return json.loads(tool_result["content"][0]["text"])


def test_dismiss_and_trace_clear_apply_zero_signal_and_zero_strikes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    # Non-existent store: trace list / clear / list MUST create zero files
    ghost = tmp_path / "ghost_v090"
    assert cli_main(["trace", "list", "--store", str(ghost), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"count": 0, "traces": []}
    assert cli_main(["trace", "clear", "--store", str(ghost), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"cleared": 0, "pending_recall_traces": 0}
    assert cli_main(["list", "--store", str(ghost), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0
    assert not ghost.exists()

    store_dir = tmp_path / "dismiss_store"
    assert cli_main(["remember", "S.6088 becomes law January 1 2027.", "--id", "mem_s6088", "--store", str(store_dir)]) == 0
    capsys.readouterr()

    # Run 5 test recalls and dismiss 1 individually + clear remaining 4 -> ZERO energy loss, ZERO strikes!
    rids = []
    for _ in range(5):
        assert cli_main(["recall", "S.6088 becomes law", "--top-k", "1", "--store", str(store_dir), "--json"]) == 0
        rids.append(json.loads(capsys.readouterr().out)["recall_id"])

    assert cli_main(["trace", "list", "--store", str(store_dir), "--json"]) == 0
    t_list = json.loads(capsys.readouterr().out)
    assert t_list["count"] == 5

    # Mutual exclusion guard MUST reject without dismissing the trace
    assert cli_main(["feedback", rids[0], "--dismiss", "--none", "--store", str(store_dir)]) == 1
    assert cli_main(["feedback", rids[0], "--dismiss", "--adopted", "mem_s6088", "--store", str(store_dir)]) == 1
    capsys.readouterr()

    # Fast-path verification: trace/dismiss/list/revive/retire MUST NOT call resolve_embedder
    monkeypatch.setenv("AHS_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import ahs.cli as cli_mod

    monkeypatch.setattr(cli_mod, "resolve_embedder", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not load embedder")))

    assert cli_main(["feedback", rids[0], "--dismiss", "--store", str(store_dir), "--json"]) == 0
    dis_out = json.loads(capsys.readouterr().out)
    assert dis_out == {"recall_id": rids[0], "dismissed": True, "pending_recall_traces": 4}

    # Dismissing the same ID twice fails cleanly
    assert cli_main(["feedback", rids[0], "--dismiss", "--store", str(store_dir)]) == 1
    capsys.readouterr()

    # Clear remaining 4 in bulk
    assert cli_main(["trace", "clear", "--store", str(store_dir), "--json"]) == 0
    clr_out = json.loads(capsys.readouterr().out)
    assert clr_out == {"cleared": 4, "pending_recall_traces": 0}

    # Verify mem_s6088 is 100% untouched (still ACTIVE, energy=0.85, rejection_count=0)
    reloaded = LivingMemory.load(store_dir)
    cell = reloaded.swarm.cells["mem_s6088"]
    assert cell.state == CellState.ACTIVE
    assert cell.rejection_count == 0
    assert cell.energy == pytest.approx(0.85, abs=1e-5)
    verify_tla_safety_invariants(reloaded.swarm)

    # trace clear also safely cleans up a corrupted pending_traces.npz
    SwarmSnapshotStore(store_dir).pending_traces_path.write_bytes(b"corrupted")
    assert cli_main(["trace", "clear", "--store", str(store_dir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pending_recall_traces"] == 0
    assert not SwarmSnapshotStore(store_dir).pending_traces_path.exists()


def test_muse_quarantine_incident_reproduction_and_safe_revive_retire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reproduce MUSE's exact 3x --none quarantine incident and recover cleanly with list/revive/retire."""
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    store_dir = tmp_path / "muse_store"
    assert cli_main(["remember", "S.6088 becomes law January 1 2027.", "--id", "mem_0003", "--store", str(store_dir)]) == 0
    assert cli_main(["remember", "BOJ and FOMC policy rate decision summary.", "--id", "mem_0009", "--store", str(store_dir)]) == 0
    assert cli_main(["remember", "S.6088 duplicate fact added later.", "--id", "mem_0016", "--store", str(store_dir)]) == 0
    capsys.readouterr()

    # Retire duplicate mem_0016 first so mem_0003 is sole S.6088 active memory
    assert cli_main(["retire", "mem_0016", "--store", str(store_dir), "--json"]) == 0
    ret_out = json.loads(capsys.readouterr().out)
    assert ret_out["retired"][0]["quarantined"] is True
    assert ret_out["retired"][0]["rejection_count"] == 3

    # Trigger 3x explicit --none rejections on mem_0003 -> immune quarantine!
    for _ in range(3):
        assert cli_main(["recall", "S.6088 becomes law January 1 2027", "--top-k", "1", "--store", str(store_dir), "--json"]) == 0
        rid = json.loads(capsys.readouterr().out)["recall_id"]
        assert cli_main(["feedback", rid, "--none", "--store", str(store_dir), "--json"]) == 0
        capsys.readouterr()

    # Status reports quarantined_spores == 2 (mem_0003 and mem_0016)
    assert cli_main(["status", "--json", "--store", str(store_dir)]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["quarantined_spores"] == 2
    assert st["active_cells"] == 1

    # `ahs list --state quarantined` makes hidden quarantined memories visible
    assert cli_main(["list", "--state", "quarantined", "--store", str(store_dir), "--json"]) == 0
    q_list = json.loads(capsys.readouterr().out)
    assert [m["memory_id"] for m in q_list["memories"]] == ["mem_0003", "mem_0016"]

    # Atomic batch validation: typo ID in revive fails without mutating valid IDs!
    assert cli_main(["revive", "mem_0003", "mem_nonexistent", "--store", str(store_dir)]) == 1
    assert "Unknown memory_id" in capsys.readouterr().err
    assert LivingMemory.load(store_dir).swarm.cells["mem_0003"].state == CellState.SPORE

    # Revive mem_0003 -> back to ACTIVE with rejection_count=0, energy=0.85, immediately recallable!
    assert cli_main(["revive", "mem_0003", "--store", str(store_dir), "--json"]) == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert rev_out["revived"][0]["state"] == "ACTIVE"
    assert rev_out["revived"][0]["rejection_count"] == 0
    assert rev_out["status"]["quarantined_spores"] == 1

    assert cli_main(["recall", "S.6088 becomes law January 1 2027", "--top-k", "1", "--read-only", "--store", str(store_dir), "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["memories"][0]["memory_id"] == "mem_0003"

    # Retire --dormant archives with rejection_count=0 (plain dormant, not quarantined)
    assert cli_main(["retire", "mem_0009", "--dormant", "--store", str(store_dir), "--json"]) == 0
    dorm_out = json.loads(capsys.readouterr().out)
    assert dorm_out["retired"][0]["quarantined"] is False
    assert dorm_out["retired"][0]["rejection_count"] == 0
    assert cli_main(["list", "--state", "dormant", "--store", str(store_dir), "--json"]) == 0
    assert [m["memory_id"] for m in json.loads(capsys.readouterr().out)["memories"]] == ["mem_0009"]

    verify_tla_safety_invariants(LivingMemory.load(store_dir).swarm)


def test_revive_respects_active_clone_cap_and_retire_purges_incoming_tubes() -> None:
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.05,
        germination_threshold=0.10,
        enable_speciation=True,
        split_strain_threshold=0.01,
        split_energy_threshold=0.5,
        max_clones_per_doc=2,
        max_energy=2.5,
    )
    mem = LivingMemory(embedder=LocalHashingEmbedder(dim=32), swarm=sw)
    mem.remember("Memory A about database replication.", memory_id="m_a", initial_energy=1.8)
    mem.remember("Memory B about connection pooling.", memory_id="m_b", initial_energy=1.5)

    # Create incoming tube m_b -> m_a, then retire m_a -> incoming tube MUST be purged!
    mem.swarm.cells["m_b"].tubes["m_a"] = 0.6
    mem.retire("m_a")
    assert "m_a" not in mem.swarm.cells["m_b"].tubes
    verify_tla_safety_invariants(mem.swarm)

    # Revive m_a, create 2 clones (one sporulated) -> reviving 3rd active sibling exceeds max_clones_per_doc=2!
    mem.revive("m_a", initial_energy=1.8)
    parent = mem.swarm.cells["m_a"]
    dipole = np.zeros(32, dtype=np.float32)
    dipole[0] = 1.0
    parent.shear_strain = 1.0
    parent.strain_dipole = dipole
    clone1 = mem.swarm._maybe_speciate(parent)
    assert clone1 is not None
    # Sporulate clone1, speciate clone2 so active count == 2 (parent + clone2)
    mem.retire(clone1.cell_id)
    parent.energy = 1.8
    parent.shear_strain = 1.0
    parent.strain_dipole = dipole.copy()
    clone2 = mem.swarm._maybe_speciate(parent)
    assert clone2 is not None
    assert mem.swarm.cells[clone1.cell_id].state == CellState.SPORE

    with pytest.raises(ValueError, match="max_clones_per_doc"):
        mem.revive(clone1.cell_id)
    assert mem.swarm.cells[clone1.cell_id].state == CellState.SPORE
    verify_tla_safety_invariants(mem.swarm)


def test_mcp_feedback_dismiss_and_quarantined_spores_status(tmp_path: Path) -> None:
    store_dir = tmp_path / "mcp_dismiss_store"
    mem = LivingMemory.open(store_dir, mode="agent", auto_save=True)
    srv = AHSMCPServer(mem, auto_sleep_every=1)

    assert _mcp_call(srv, "remember", {"content": "Critical portfolio fact.", "memory_id": "pf_1"})["isError"] is False
    rec = _mcp_call(srv, "recall", {"query": "Critical portfolio fact", "top_k": 1})
    rid = _mcp_payload(rec)["recall_id"]

    # Reject invalid combinations with dismiss: true
    assert _mcp_call(srv, "feedback", {"recall_id": rid, "dismiss": True, "adopted_ids": ["pf_1"]})["isError"] is True
    assert _mcp_call(srv, "feedback", {"recall_id": rid, "dismiss": True, "rejection_penalty": 0.1})["isError"] is True

    # Valid dismiss succeeds with zero signal and does NOT trigger auto_sleep
    dis = _mcp_call(srv, "feedback", {"recall_id": rid, "dismiss": True})
    assert dis["isError"] is False
    dis_payload = _mcp_payload(dis)
    assert dis_payload["dismissed"] is True
    assert dis_payload["pending_recall_traces"] == 0
    assert "auto_sleep" not in dis_payload
    assert mem.swarm.cells["pf_1"].rejection_count == 0
    assert mem.swarm.cells["pf_1"].energy == pytest.approx(0.85, abs=1e-5)

    # Dismissing again fails cleanly
    assert _mcp_call(srv, "feedback", {"recall_id": rid, "dismiss": True})["isError"] is True

    # Status exposes quarantined_spores
    mem.retire("pf_1", quarantine=True)
    st = _mcp_payload(_mcp_call(srv, "status", {}))
    assert st["quarantined_spores"] == 1

    # Low #4: dismiss:true rejects null adopted_ids; missing adopted_ids without dismiss returns param error
    rec2 = _mcp_call(srv, "recall", {"query": "Critical portfolio fact", "top_k": 1})
    assert _mcp_call(srv, "feedback", {"recall_id": "rc_unknown"})["isError"] is True
    assert "adopted_ids" in _mcp_call(srv, "feedback", {"recall_id": "rc_unknown"})["content"][0]["text"]
    mem.revive("pf_1")
    rec3 = _mcp_call(srv, "recall", {"query": "Critical portfolio fact", "top_k": 1})
    rid3 = _mcp_payload(rec3)["recall_id"]
    assert _mcp_call(srv, "feedback", {"recall_id": rid3, "dismiss": True, "adopted_ids": None})["isError"] is True
    assert _mcp_call(srv, "feedback", {"recall_id": rid3, "dismiss": "yes"})["isError"] is True
    assert _mcp_call(srv, "feedback", {"recall_id": rid3, "dismiss": True, "adopted_ids": []})["isError"] is False


def test_v090_audit_edge_cases_memory_only_dismiss_deferred_count_and_corrupt_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # M2: Dismissed/cleared memory-only RecallResult cannot be settled afterwards
    mem_only = LivingMemory()
    mem_only.remember("Memory-only fact.", memory_id="mo_1")
    res1 = mem_only.recall("Memory-only fact", top_k=1)
    assert res1.recall_id is not None
    assert mem_only.dismiss_trace(res1.recall_id) is True
    with pytest.raises(ValueError, match="dismissed|settled"):
        mem_only.feedback(res1, adopted=["mo_1"])
    with pytest.raises(ValueError, match="settled"):
        mem_only.feedback(res1.trace, adopted=["mo_1"])

    res2 = mem_only.recall("Memory-only fact", top_k=1)
    assert mem_only.clear_pending_traces() == 1
    with pytest.raises(ValueError, match="dismissed|settled"):
        mem_only.feedback(res2, adopted=["mo_1"])

    # M1 + M3: Disk failure preserves in-memory cache; deferred settled IDs excluded from clear count;
    # corrupted cells.json raises ValueError instead of silently wiping healthy pending_traces.npz
    store_dir = tmp_path / "m13_store"
    emb = LocalHashingEmbedder(dim=64)
    m1 = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    m1.remember("Fact with ESC \x1b[31mred\x1b[0m text.", memory_id="f1")
    r_a = m1.recall("Fact", top_k=1)
    r_b = m1.recall("Fact", top_k=1)
    assert r_a.recall_id and r_b.recall_id

    # Low #2: `ahs list` text output strips ANSI ESC characters
    assert cli_main(["list", "--store", str(store_dir)]) == 0
    list_text = capsys.readouterr().out
    assert "\x1b" not in list_text

    # M3(a): auto_save=False settles r_a into _deferred_settled_trace_ids -> clear_pending_traces counts only r_b (1)
    m2 = LivingMemory.load(store_dir, embedder=emb, auto_save=False)
    m2.feedback(r_a.recall_id, adopted=["f1"])
    assert m2.clear_pending_traces() == 1

    # M1: OSError during delete_pending_trace leaves in-memory cache intact
    r_c = m1.recall("Fact", top_k=1)
    assert r_c.recall_id is not None
    assert isinstance(m1.store, SwarmSnapshotStore)
    orig_del = m1.store.delete_pending_trace
    monkeypatch.setattr(m1.store, "delete_pending_trace", lambda _rid: (_ for _ in ()).throw(OSError("ro fs")))
    with pytest.raises(OSError, match="ro fs"):
        m1.dismiss_trace(r_c.recall_id)
    assert r_c.recall_id in m1._pending_traces
    monkeypatch.setattr(m1.store, "delete_pending_trace", orig_del)

    # M3(b) & M4: Corrupted cells.json MUST raise on clear_pending_traces (not silently delete healthy traces!)
    store = SwarmSnapshotStore(store_dir)
    store.state_meta_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        store.clear_pending_traces()
    assert store.pending_traces_path.exists()

    # Low #1: revive with --keep-receptor on thriving ACTIVE cell does not lower energy
    s2 = tmp_path / "active_revive"
    m_act = LivingMemory.open(s2, embedder=emb, auto_save=True)
    m_act.remember("Thriving active fact.", memory_id="th1", initial_energy=2.0)
    m_act.revive("th1", initial_energy=0.85, reset_receptor=False)
    assert m_act.swarm.cells["th1"].energy == pytest.approx(2.0, abs=1e-5)
    verify_tla_safety_invariants(m_act.swarm)

