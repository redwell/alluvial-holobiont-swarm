"""Comprehensive tests for v0.11.0: batch dedupe telemetry, temporal recall, multi-target supersede, and MCP curation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from ahs import (
    AHSMCPServer,
    AlluvialHolobiontSwarm,
    CallbackEmbedder,
    CellState,
    ExactNumPySporeIndex,
    LivingMemory,
    LocalHashingEmbedder,
)
from ahs import cli as ahs_cli
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.models import KnowledgeCell, QueryPulse


def _call_mcp(server: AHSMCPServer, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert resp is not None
    assert "result" in resp, f"Unexpected JSON-RPC error: {resp}"
    return resp["result"]


def test_v0110_batch_remember_many_telemetry_and_cli_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "batch_store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=128, auto_save=True)

    base_active = (
        "constantterm gln Lean4 formal proof verification passed 100 theorems "
        "covering algebra topology number theory and combinatorics in December 2026."
    )
    base_retired = (
        "Legacy quarterly guidance report for semiconductor NAND wafer utilization "
        "rates across fabrication facilities in Q3 2025 before the revision."
    )
    mem.remember(base_active, memory_id="gln active;id")
    mem.remember(base_retired, memory_id="old_nand")
    mem.retire("old_nand")

    # Non-dedupe batch still populates 1:1 details with deduplicated=False
    non_dedupe_ids = mem.remember_many(["Completely fresh note one.", "Completely fresh note two."])
    assert len(non_dedupe_ids) == 2
    assert len(mem.last_remember_many_details) == 2
    assert all(d["deduplicated"] is False and d["dedupe_similarity"] is None for d in mem.last_remember_many_details)

    # Empty batch resets details cleanly
    assert mem.remember_many([]) == []
    assert mem.last_remember_many_details == []
    assert mem.last_remember_deduplicated_count == 0

    # Mixed batch covering: new, exact store, near store, exact intra-batch, near intra-batch, retired store
    fresh_long = (
        "Distributed consensus raft leader election timeout tuning guidelines "
        "for multi-region kubernetes etcd clusters with high network jitter."
    )
    batch_items = [
        fresh_long,  # 0: new
        "  " + base_active + "  ",  # 1: exact store duplicate
        base_active + " Note: ok.",  # 2: near store duplicate
        fresh_long + "  ",  # 3: exact intra-batch duplicate
        fresh_long + " Addendum.",  # 4: near intra-batch duplicate
        base_retired + " Minor note.",  # 5: near retired store duplicate
    ]
    out_ids = mem.remember_many(batch_items, dedupe_threshold=0.90, dedupe_include_retired=True)
    details = mem.last_remember_many_details
    assert len(out_ids) == 6
    assert len(details) == 6
    assert mem.last_remember_deduplicated_count == 5

    # 0: new
    assert details[0]["index"] == 0
    assert details[0]["deduplicated"] is False
    assert details[0]["dedupe_exact"] is False
    assert details[0]["dedupe_similarity"] is None
    assert details[0]["intra_batch"] is False
    assert details[0]["lifecycle"] == "active"

    # 1: exact store
    assert details[1]["memory_id"] == "gln active;id"
    assert details[1]["deduplicated"] is True
    assert details[1]["dedupe_exact"] is True
    assert details[1]["dedupe_similarity"] == pytest.approx(1.0)
    assert details[1]["intra_batch"] is False
    assert details[1]["lifecycle"] == "active"

    # 2: near store
    assert details[2]["memory_id"] == "gln active;id"
    assert details[2]["deduplicated"] is True
    assert details[2]["dedupe_exact"] is False
    assert details[2]["dedupe_similarity"] is not None
    assert 0.90 <= details[2]["dedupe_similarity"] <= 1.0
    assert details[2]["intra_batch"] is False
    assert details[2]["lifecycle"] == "active"

    # 3: exact intra-batch
    assert details[3]["memory_id"] == out_ids[0]
    assert details[3]["deduplicated"] is True
    assert details[3]["dedupe_exact"] is True
    assert details[3]["dedupe_similarity"] == pytest.approx(1.0)
    assert details[3]["intra_batch"] is True

    # 4: near intra-batch
    assert details[4]["memory_id"] == out_ids[0]
    assert details[4]["deduplicated"] is True
    assert details[4]["dedupe_exact"] is False
    assert details[4]["intra_batch"] is True
    assert details[4]["dedupe_similarity"] is not None
    assert 0.90 <= details[4]["dedupe_similarity"] <= 1.0

    # 5: retired store match via dedupe_include_retired
    assert details[5]["memory_id"] == "old_nand"
    assert details[5]["deduplicated"] is True
    assert details[5]["dedupe_exact"] is False
    assert details[5]["lifecycle"] == "quarantined"

    # Rollback on disk ENOSPC clears last_remember_many_details
    assert mem.store is not None
    with monkeypatch.context() as mp:
        mp.setattr(
            mem.store,
            "_save_full_transactional_unlocked",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("ENOSPC")),
        )
        with pytest.raises(OSError, match="ENOSPC"):
            mem.remember_many(["Brand new memory that fails to persist."])
    assert mem.last_remember_many_details == []
    assert mem.last_remember_deduplicated_count == 0

    # Validation error also clears stale details
    mem.remember_many(["Keep details populated temporarily."])
    assert len(mem.last_remember_many_details) == 1
    with pytest.raises(ValueError):
        mem.remember_many(["bad\x00content"])
    assert mem.last_remember_many_details == []

    # CLI `ahs remember --lines -` JSON & human output (including shell-quoted active & retired hints)
    stdin_payload = "\n".join(
        [
            base_active,  # exact
            base_active + " Short addendum.",  # near active
            base_retired + " Short addendum.",  # near retired
        ]
    )
    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO(stdin_payload))
        rc_json = ahs_cli.main(
            [
                "remember",
                "-",
                "--lines",
                "--store",
                str(store_dir),
                "--provider",
                "local",
                "--dim",
                "128",
                "--dedupe-threshold",
                "0.90",
                "--dedupe-include-retired",
                "--json",
            ]
        )
    assert rc_json == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["deduplicated_count"] == 3
    assert cli_data["near_deduplicated_count"] == 2
    assert len(cli_data["items"]) == 3
    assert cli_data["items"][0]["dedupe_exact"] is True
    assert cli_data["items"][1]["dedupe_exact"] is False
    assert cli_data["items"][2]["lifecycle"] == "quarantined"

    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO(stdin_payload))
        rc_human = ahs_cli.main(
            [
                "remember",
                "-",
                "--lines",
                "--store",
                str(store_dir),
                "--provider",
                "local",
                "--dim",
                "128",
                "--dedupe-threshold",
                "0.90",
                "--dedupe-include-retired",
            ]
        )
    assert rc_human == 0
    human_out = capsys.readouterr().out
    assert "deduplicated=3, near=2" in human_out
    assert "line 2: DEDUPLICATED near -> gln active;id" in human_out
    assert "use: ahs supersede 'gln active;id'" in human_out
    assert "line 3: DEDUPLICATED near -> old_nand" in human_out
    assert "omit --dedupe-include-retired to store new revision" in human_out

    # >10 near-deduplicated lines truncates human hint list cleanly, and single-item retired near-dedupe uses retired hint
    twelve_lines = "\n".join(f"{base_active} note {i}." for i in range(12))
    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO(twelve_lines))
        rc_over = ahs_cli.main(
            [
                "remember",
                "-",
                "--lines",
                "--store",
                str(store_dir),
                "--provider",
                "local",
                "--dim",
                "128",
                "--dedupe-threshold",
                "0.90",
            ]
        )
    assert rc_over == 0
    over_out = capsys.readouterr().out
    assert "and 2 more near-deduplicated line(s)" in over_out

    rc_single_ret = ahs_cli.main(
        [
            "remember",
            base_retired + " Single addendum.",
            "--store",
            str(store_dir),
            "--provider",
            "local",
            "--dim",
            "128",
            "--dedupe-threshold",
            "0.90",
            "--dedupe-include-retired",
        ]
    )
    assert rc_single_ret == 0
    single_ret_out = capsys.readouterr().out
    assert "omit --dedupe-include-retired to store new revision" in single_ret_out
    assert "ahs supersede" not in single_ret_out


def test_v0110_temporal_recall_filtering_spores_gause_and_fastpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Deterministic orthogonal-ish callback embedder for exact Gause & spore verification
    def _embed(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "rate" in t:
                v[0] = 1.0
                if "v1" in t:
                    v[1] = 0.05
                elif "v2" in t:
                    v[1] = 0.08
            elif "spore_target" in t:
                v[2] = 1.0
            elif "decoy" in t:
                v[2] = 0.99
                v[3] = 0.14
            else:
                v[4] = 1.0
            v /= np.linalg.norm(v)
            out.append(v)
        return np.vstack(out)

    emb = CallbackEmbedder(dim=16, fn=_embed)
    store_dir = tmp_path / "temporal_store"
    mem = LivingMemory.open(store_dir, embedder=emb, auto_save=True)

    mem.remember("rate policy v1 old baseline", memory_id="rate_v1", created_at="2026-01-15T10:00:00Z", initial_energy=1.0)
    mem.remember("rate policy v2 latest update", memory_id="rate_v2", created_at="2026-12-25T10:00:00Z", initial_energy=1.0)
    mem.remember("jst morning report rate item", memory_id="jst_item", created_at="2026-12-31T08:00:00+09:00", initial_energy=0.8)
    mem.remember("legacy undated rate item", memory_id="undated", created_at="2026-06-01", initial_energy=0.8)
    mem.swarm.cells["undated"].created_at = None
    mem.save()

    # Validation errors name since / until cleanly
    with pytest.raises(ValueError, match="since"):
        mem.recall("rate", since="bad-date")
    with pytest.raises(TypeError, match="until"):
        mem.recall("rate", until=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="since"):
        mem.recall("rate", since="2026-12-31", until="2026-01-01")

    # Zero-match temporal fast path NEVER invokes embedder.embed_query!
    with monkeypatch.context() as mp:
        mp.setattr(mem.embedder, "embed_query", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not embed")))
        empty_res = mem.recall("rate policy", since="2027-01-01", until="2027-01-31", read_only=True)
    assert len(empty_res) == 0
    assert empty_res.since == "2027-01-01"
    assert empty_res.until == "2027-01-31"
    assert empty_res.recall_id is None

    # Bare YYYY-MM-DD is UTC: 2026-12-31T08:00:00+09:00 == 2026-12-30T23:00:00Z
    utc_30 = mem.recall("jst morning report rate", since="2026-12-30", until="2026-12-30", read_only=True)
    assert utc_30.ids == ["jst_item"]
    utc_31 = mem.recall("jst morning report rate", since="2026-12-31", until="2026-12-31", read_only=True)
    assert utc_31.ids == []
    jst_31 = mem.recall(
        "jst morning report rate",
        since="2026-12-31T00:00:00+09:00",
        until="2026-12-31T23:59:59+09:00",
        read_only=True,
    )
    assert jst_31.ids == ["jst_item"]

    # Zero SoA rebuilds during temporal recall & undated cell is excluded
    mem.swarm._ensure_cache()
    rebuilds_before = mem.swarm._cache_rebuilds
    res_old = mem.recall("rate policy", until="2026-06-30", read_only=False)
    assert mem.swarm._cache_rebuilds == rebuilds_before
    assert res_old.ids == ["rate_v1"]
    assert res_old.recall_id is not None

    # Cross-process feedback on temporal recall MUST NOT apply Gause displacement to out-of-window rate_v2!
    rate_v2_energy_before = mem.swarm.cells["rate_v2"].energy
    reloaded = LivingMemory.load(store_dir, embedder=emb, auto_save=True)
    reloaded.feedback(res_old.recall_id, adopted=["rate_v1"])
    assert reloaded.swarm.cells["rate_v2"].energy == pytest.approx(rate_v2_energy_before)
    verify_tla_safety_invariants(reloaded.swarm)

    # Speciated daughter clone inherits parent's created_at
    sw_spec = AlluvialHolobiontSwarm(split_energy_threshold=0.5, split_strain_threshold=0.1)
    parent = sw_spec.release_document("p1", "Polysemous doc", np.eye(1, 16, 0, dtype=np.float32)[0], initial_energy=1.5)
    parent.created_at = "2026-12-20T00:00:00Z"
    parent.shear_strain = 0.5
    parent.strain_dipole = np.eye(1, 16, 1, dtype=np.float32)[0]
    clone = sw_spec._maybe_speciate(parent)
    assert clone is not None
    assert clone.created_at == "2026-12-20T00:00:00Z"

    # Spore percolation parity between NumPy path and ExactNumPySporeIndex with >64 out-of-window decoy spores!
    for use_index in (False, True):
        sp_idx = ExactNumPySporeIndex() if use_index else None
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=0.12,
            germination_threshold=0.15,
            spore_index=sp_idx,
        )
        # 80 high-scoring decoy spores from 2025 (exceeds initial search_k=64!)
        decoy_vec = _embed(["decoy"])[0]
        for i in range(80):
            c = sw.release_document(f"decoy_{i:03d}", f"decoy {i}", decoy_vec, initial_energy=0.5)
            c.created_at = "2025-05-01"
            sw._sporulate_cell(c)
        # 1 in-window dormant spore from 2026-12-28
        target_vec = _embed(["spore_target"])[0]
        t_cell = sw.release_document("target_2026", "spore_target", target_vec, initial_energy=0.5)
        t_cell.created_at = "2026-12-28"
        sw._sporulate_cell(t_cell)

        sw._ensure_cache()
        rebuilds_pre = sw._cache_rebuilds
        allowed = frozenset({"target_2026"})
        # Query with decoy_vec so all 80 disallowed decoys rank #1-#80 (score 1.0) and target_2026 is #81 (0.99015),
        # genuinely forcing SporeIndex `search_k` expansion 64 -> 81!
        trace_live = sw.propose_chain(QueryPulse(decoy_vec, budget=1.15), max_hops=3, read_only=False, allowed_cell_ids=allowed)
        assert sw._cache_rebuilds == rebuilds_pre
        assert [p.cell.cell_id for p in trace_live.proposals] == ["target_2026"]
        assert trace_live.proposals[0].germinated_from_spore is True
        assert sw.cells["target_2026"].state == CellState.ACTIVE
        assert all(sw.cells[f"decoy_{i:03d}"].state == CellState.SPORE for i in range(80))
        verify_tla_safety_invariants(sw)

    # Temporal recall with auto_save=False MUST NOT sync from disk and wipe unstaged in-memory writes
    staged_mem = LivingMemory(embedder=emb, store=store_dir, auto_save=False)
    staged_mem.remember("rate policy staged in memory", memory_id="staged_only", created_at="2026-12-28")
    staged_res = staged_mem.recall("rate policy", since="2026-12-27", read_only=False)
    assert "staged_only" in staged_mem.swarm.cells
    assert staged_res.ids == ["staged_only"]

    # CLI `ahs recall --since/--until` pre-embedder zero-match & invalid date check
    cli_store = tmp_path / "cli_temporal_store"
    cmem = LivingMemory.open(cli_store, embedder="local", dim=64, auto_save=True)
    cmem.remember("Dec 25 Antigravity Desktop App v2.43 release notes.", memory_id="ag_243", created_at="2026-12-25")
    cmem.remember("Nov 10 Antigravity Desktop App v2.30 release notes.", memory_id="ag_230", created_at="2026-11-10")

    rc_hit = ahs_cli.main(
        [
            "recall",
            "Antigravity Desktop App release",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "64",
            "--since",
            "2026-12-20",
            "--read-only",
            "--json",
        ]
    )
    assert rc_hit == 0
    hit_payload = json.loads(capsys.readouterr().out)
    assert hit_payload["since"] == "2026-12-20"
    assert hit_payload["until"] is None
    assert [m["memory_id"] for m in hit_payload["memories"]] == ["ag_243"]

    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        rc_zero = ahs_cli.main(
            [
                "recall",
                "Antigravity",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--since",
                "2027-01-01",
                "--json",
            ]
        )
        assert rc_zero == 0
        z_payload = json.loads(capsys.readouterr().out)
        assert z_payload["count"] == 0
        assert z_payload["since"] == "2027-01-01"

        rc_bad = ahs_cli.main(
            ["recall", "Antigravity", "--store", str(cli_store), "--since", "2026-12-31", "--until", "2026-01-01"]
        )
        assert rc_bad == 1
        assert "since" in capsys.readouterr().err


def test_v0110_multi_target_supersede_python_cli_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "multi_sup_store"
    sp_idx = ExactNumPySporeIndex()
    mem = LivingMemory.open(store_dir, embedder="local", dim=64, spore_index=sp_idx, auto_save=True)
    mem.remember("Old draft A about release cadence.", memory_id="old_a")
    mem.remember("Duplicate draft B about release cadence.", memory_id="old_b")
    mem.remember("Peer memory C linking to old_a and old_b.", memory_id="peer_c")

    # Add a speciated clone of old_a and incoming tubes from peer_c
    ca = mem.swarm.cells["old_a"]
    clone_a = KnowledgeCell(
        cell_id="old_a#clone1",
        content=ca.content,
        core_vec=ca.core_vec.copy(),
        origin_id="old_a",
        generation=1,
        energy=0.75,
        state=CellState.ACTIVE,
        created_at=ca.created_at,
    )
    mem.swarm.cells[clone_a.cell_id] = clone_a
    mem.swarm.cells["peer_c"].tubes["old_a"] = 0.6
    mem.swarm.cells["peer_c"].tubes["old_b"] = 0.5
    mem.swarm._cache_dirty = True
    mem.save()

    # Input validation edge cases
    with pytest.raises(ValueError, match="empty"):
        mem.supersede([], "Consolidated text.")
    with pytest.raises(TypeError):
        mem.supersede(b"old_a", "Consolidated text.")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mem.supersede(["old_a", 123], "Consolidated text.")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must differ"):
        mem.supersede(["old_a", "old_b"], "Consolidated text.", new_memory_id="old_b")
    # Pre-embedder validation on should_save=True skips embed_documents on unknown target ID
    with monkeypatch.context() as mp:
        mp.setattr(mem.embedder, "embed_documents", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        with pytest.raises(KeyError, match="missing_z"):
            mem.supersede(["old_a", "missing_z"], "Consolidated text.")
    # old_a remained untouched after failed validation
    assert mem.swarm.cells["old_a"].state == CellState.ACTIVE

    # Atomic ENOSPC rollback preserves all targets, clones, incoming tubes, staged cells, and SporeIndex
    mem.remember("Staged auto_save=False memory.", memory_id="staged_x", auto_save=False)
    assert mem.store is not None
    with monkeypatch.context() as mp:
        mp.setattr(
            mem.store,
            "_save_full_transactional_unlocked",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("ENOSPC")),
        )
        with pytest.raises(OSError, match="ENOSPC"):
            mem.supersede(["old_a", "old_b"], "Consolidated text.", new_memory_id="new_v2")
    assert "new_v2" not in mem.swarm.cells
    assert "staged_x" in mem.swarm.cells
    assert mem.swarm.cells["old_a"].state == CellState.ACTIVE
    assert mem.swarm.cells["old_a#clone1"].state == CellState.ACTIVE
    assert mem.swarm.cells["old_b"].state == CellState.ACTIVE
    assert mem.swarm.cells["peer_c"].tubes == {"old_a": 0.6, "old_b": 0.5}
    assert len(sp_idx) == 0

    # Successful multi-target supersede (with duplicate in input list order-deduped)
    res = mem.supersede(["old_a", "old_b", "old_a"], "Final consolidated release cadence v2.", new_memory_id="new_v2")
    assert res["superseded_id"] == "old_a"
    assert res["superseded_ids"] == ["old_a", "old_b"]
    assert set(res["retired_ids"]) == {"old_a", "old_b", "old_a#clone1"}
    assert res["memory_id"] == "new_v2"
    assert mem.swarm.cells["old_a"].state == CellState.SPORE
    assert mem.swarm.cells["old_a#clone1"].state == CellState.SPORE
    assert mem.swarm.cells["old_b"].state == CellState.SPORE
    assert mem.swarm.cells["new_v2"].state == CellState.ACTIVE
    assert "old_a" not in mem.swarm.cells["peer_c"].tubes
    assert "old_b" not in mem.swarm.cells["peer_c"].tubes
    verify_tla_safety_invariants(mem.swarm)

    # CLI `--also-retire` works BEFORE positional content AND rejects unknown target pre-embedder
    cli_store = tmp_path / "cli_multi_sup"
    cmem = LivingMemory.open(cli_store, embedder="local", dim=64, auto_save=True)
    cmem.remember("CLI dup 1.", memory_id="c1")
    cmem.remember("CLI dup 2.", memory_id="c2")
    cmem.remember("CLI dup 3.", memory_id="c3")

    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        rc_bad = ahs_cli.main(
            ["supersede", "c1", "--also-retire", "nonexistent", "Merged text.", "--store", str(cli_store)]
        )
    assert rc_bad == 1
    assert "nonexistent" in capsys.readouterr().err

    rc_ok = ahs_cli.main(
        [
            "supersede",
            "c1",
            "--also-retire",
            "c2",
            "--also-retire",
            "c3",
            "Unified consolidated CLI fact.",
            "--id",
            "c_merged",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "64",
            "--json",
        ]
    )
    assert rc_ok == 0
    cli_sup = json.loads(capsys.readouterr().out)
    assert cli_sup["superseded_id"] == "c1"
    assert cli_sup["superseded_ids"] == ["c1", "c2", "c3"]
    assert cli_sup["memory_id"] == "c_merged"

    # MCP `remember` with `supersede_ids`
    mcp_store = tmp_path / "mcp_multi_sup"
    mmem = LivingMemory.open(mcp_store, embedder="local", dim=64, auto_save=True)
    mmem.remember("MCP old 1.", memory_id="m1")
    mmem.remember("MCP old 2.", memory_id="m2")
    server = AHSMCPServer(mmem)

    # Mutual exclusions & bounds
    assert _call_mcp(server, "remember", {"content": "x", "supersede_id": "m1", "supersede_ids": ["m2"]})["isError"] is True
    assert _call_mcp(server, "remember", {"content": "x", "supersede_ids": ["m1"], "dedupe_threshold": 0.95})["isError"] is True
    assert _call_mcp(server, "remember", {"content": "x", "supersede_ids": []})["isError"] is True
    assert _call_mcp(server, "remember", {"content": "x", "supersede_ids": [f"k{i}" for i in range(51)]})["isError"] is True
    assert _call_mcp(server, "remember", {"content": "x", "supersede_ids": ["m1", "no_such"]})["isError"] is True

    ok_mcp = _call_mcp(
        server,
        "remember",
        {"content": "MCP unified memory.", "memory_id": "m_new", "supersede_ids": ["m1", "m2"]},
    )
    assert ok_mcp.get("isError") is not True
    sc = ok_mcp["structuredContent"]
    assert sc["superseded_ids"] == ["m1", "m2"]
    assert sc["memory_id"] == "m_new"
    assert mmem.swarm.cells["m1"].state == CellState.SPORE
    assert mmem.swarm.cells["m2"].state == CellState.SPORE


def test_v0110_mcp_list_retire_and_temporal_recall(tmp_path: Path) -> None:
    store_dir = tmp_path / "mcp_curation"
    mem = LivingMemory.open(store_dir, embedder="local", dim=64, auto_save=True)
    mem.remember("Alpha note " + ("x" * 120), memory_id="a1", created_at="2026-12-20T00:00:00Z")
    mem.remember("Beta note on architecture", memory_id="b1", created_at="2026-12-25T00:00:00Z")
    mem.remember("Gamma note on deployment", memory_id="c1", created_at="2026-12-30T00:00:00Z")
    mem.remember("Delta note on testing", memory_id="d1", created_at="2026-12-31T00:00:00Z")

    # Configure auto_sleep_every=1 to verify `retire` does NOT trigger auto-sleep
    server = AHSMCPServer(mem, auto_sleep_every=1)

    # MCP `list`: pagination, truncation, date window, state filters
    page1 = _call_mcp(server, "list", {"limit": 2, "offset": 0, "max_content_chars": 40})
    assert page1.get("isError") is not True
    p1 = page1["structuredContent"]
    assert p1["total_matching"] == 4
    assert p1["count"] == 2
    assert p1["has_more"] is True
    assert p1["memories"][0]["memory_id"] == "a1"
    assert p1["memories"][0]["content_truncated"] is True
    assert len(p1["memories"][0]["content"]) == 40
    assert p1["memories"][0]["content"].endswith("...")
    assert p1["memories"][1]["content_truncated"] is False

    page2 = _call_mcp(server, "list", {"limit": 2, "offset": 2})
    p2 = page2["structuredContent"]
    assert p2["has_more"] is False
    assert [m["memory_id"] for m in p2["memories"]] == ["c1", "d1"]

    dated = _call_mcp(server, "list", {"since": "2026-12-25", "until": "2026-12-30"})
    assert [m["memory_id"] for m in dated["structuredContent"]["memories"]] == ["b1", "c1"]

    # Invalid list args return clean tool errors
    assert _call_mcp(server, "list", {"limit": 0})["isError"] is True
    assert _call_mcp(server, "list", {"limit": 201})["isError"] is True
    assert _call_mcp(server, "list", {"max_content_chars": 16})["isError"] is True
    assert _call_mcp(server, "list", {"state": "bogus"})["isError"] is True
    assert _call_mcp(server, "list", {"since": "2026-12-31", "until": "2026-12-01"})["isError"] is True
    assert _call_mcp(server, "list", {"unknown_key": 1})["isError"] is True

    # MCP `recall` with since / until
    rec_res = _call_mcp(
        server,
        "recall",
        {"query": "deployment architecture note", "since": "2026-12-29", "read_only": True},
    )
    assert rec_res.get("isError") is not True
    rc = rec_res["structuredContent"]
    assert rc["since"] == "2026-12-29"
    assert rc["until"] is None
    assert all(m["memory_id"] in {"c1", "d1"} for m in rc["memories"])
    assert _call_mcp(server, "recall", {"query": "deployment", "since": 123})["isError"] is True

    # MCP `retire`: validation, singular, batch, dormant vs quarantined, atomic unknown-ID failure
    assert _call_mcp(server, "retire", {})["isError"] is True
    assert _call_mcp(server, "retire", {"memory_id": "a1", "memory_ids": ["b1"]})["isError"] is True
    assert _call_mcp(server, "retire", {"memory_ids": []})["isError"] is True
    assert _call_mcp(server, "retire", {"memory_ids": [f"m{i}" for i in range(51)]})["isError"] is True
    assert _call_mcp(server, "retire", {"memory_id": "a1\x00"})["isError"] is True
    assert _call_mcp(server, "retire", {"memory_ids": ["a1", "missing_id"]})["isError"] is True
    assert mem.swarm.cells["a1"].state == CellState.ACTIVE  # atomic: a1 untouched on failure

    r_single = _call_mcp(server, "retire", {"memory_id": "a1", "quarantine": True})
    assert r_single.get("isError") is not True
    assert r_single["structuredContent"]["count"] == 1
    assert mem.swarm.cells["a1"].state == CellState.SPORE
    assert mem.swarm.cells["a1"].rejection_count >= 3
    assert server._feedback_count == 0  # retire did not increment feedback counter / auto-sleep

    r_batch = _call_mcp(server, "retire", {"memory_ids": ["b1", "c1"], "quarantine": False})
    assert r_batch.get("isError") is not True
    assert r_batch["structuredContent"]["count"] == 2
    assert mem.swarm.cells["b1"].rejection_count == 0
    assert mem.swarm.cells["c1"].rejection_count == 0

    q_list = _call_mcp(server, "list", {"state": "quarantined"})["structuredContent"]["memories"]
    d_list = _call_mcp(server, "list", {"state": "dormant"})["structuredContent"]["memories"]
    a_list = _call_mcp(server, "list", {"state": "active"})["structuredContent"]["memories"]
    assert [m["memory_id"] for m in q_list] == ["a1"]
    assert [m["memory_id"] for m in d_list] == ["b1", "c1"]
    assert [m["memory_id"] for m in a_list] == ["d1"]
    verify_tla_safety_invariants(mem.swarm)
