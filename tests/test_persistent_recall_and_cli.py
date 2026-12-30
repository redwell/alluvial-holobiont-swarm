"""Tests for v0.8.0 cross-process persistent recall_id traces and native agent CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ahs import AHSMCPServer, LivingMemory, LocalHashingEmbedder, SwarmSnapshotStore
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


def test_store_pending_traces_fifo_eviction_and_corruption_guards(tmp_path: Path) -> None:
    store_dir = tmp_path / "trace_store"
    mem = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True, max_pending_traces=2)
    mem.remember("Micron Q3 HBM guidance raised by 20 percent.", memory_id="mu_q3")
    mem.remember("Anthropic lockup expiration schedule details.", memory_id="anth_lock")

    r1 = mem.recall("Micron HBM guidance", top_k=2)
    r2 = mem.recall("Anthropic lockup", top_k=2)
    r3 = mem.recall("Micron HBM guidance", top_k=2)
    assert r1.recall_id and r2.recall_id and r3.recall_id

    store = SwarmSnapshotStore(store_dir)
    assert store.pending_traces_path.exists()
    # FIFO cap=2 evicted r1 and kept r2, r3
    assert store.list_pending_trace_ids() == [r2.recall_id, r3.recall_id]
    assert store.count_pending_traces() == 2

    # Deleting both removes the pending_traces.npz file cleanly
    assert store.delete_pending_trace(r2.recall_id) is True
    assert store.delete_pending_trace(r2.recall_id) is False
    assert store.delete_pending_trace(r3.recall_id) is True
    assert not store.pending_traces_path.exists()
    assert store.count_pending_traces() == 0

    # Corrupted archive fails loudly with ValueError
    store.state_dir.mkdir(parents=True, exist_ok=True)
    store.pending_traces_path.write_bytes(b"not a valid npz archive")
    with pytest.raises(ValueError, match="Corrupted pending_traces"):
        store.list_pending_trace_ids()


def test_cross_instance_feedback_settlement_and_interleaved_sleep(tmp_path: Path) -> None:
    store_dir = tmp_path / "cross_inst"

    # Instance 1: remember + recall (persists recall_id to disk)
    mem1 = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    mem1.remember("API v1 rate limit is 60 req/min.", memory_id="rate_v1")
    mem1.remember("API v2 rate limit is 300 req/min.", memory_id="rate_v2")
    res1 = mem1.recall("API rate limit", top_k=2)
    assert res1.recall_id is not None and res1.recall_id.startswith("rc_")
    rid1 = res1.recall_id

    # Instance 2 (fresh load): settles feedback using ONLY the string recall_id!
    mem2 = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    assert mem2.pending_trace_count() == 1
    payouts = mem2.feedback(rid1, adopted=["rate_v2"])
    assert payouts.get("rate_v2", 0.0) > 0.0
    assert mem2.pending_trace_count() == 0
    assert mem2.swarm.cells["rate_v2"].adoption_count == 1

    # Instance 1 still had rid1 in its in-memory cache; attempting to settle again MUST fail via disk claim!
    with pytest.raises(KeyError, match="Unknown or already-settled"):
        mem1.feedback(rid1, adopted=["rate_v2"])

    # Instance 2 also rejects double-settlement
    with pytest.raises(KeyError, match="Unknown or already-settled"):
        mem2.feedback(rid1, adopted=["rate_v2"])

    # Settling via RecallResult object ALSO deletes persisted trace on disk
    res2 = mem2.recall("API rate limit", top_k=2)
    assert res2.recall_id is not None
    mem2.feedback(res2, adopted=["rate_v2"])
    mem3 = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    with pytest.raises(KeyError, match="Unknown or already-settled"):
        mem3.feedback(res2.recall_id, adopted=["rate_v2"])

    # Interleaved sporulation between recall and cross-process feedback is handled safely
    res3 = mem3.recall("API rate limit", top_k=2)
    assert res3.recall_id is not None
    mem3.swarm._sporulate_cell(mem3.swarm.cells["rate_v1"])
    mem3.save()

    mem4 = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    p3 = mem4.feedback(res3.recall_id, adopted=["rate_v2"])
    assert p3.get("rate_v1", 0.0) == 0.0
    assert p3.get("rate_v2", 0.0) > 0.0
    verify_tla_safety_invariants(mem4.swarm)


def test_manual_save_flushes_pending_traces_for_auto_save_false(tmp_path: Path) -> None:
    store_dir = tmp_path / "manual_save_store"
    mem1 = LivingMemory(embedder=LocalHashingEmbedder(dim=64), store=store_dir, auto_save=False)
    mem1.remember("Backup runs nightly at 03:00 UTC.", memory_id="backup_sched")
    res = mem1.recall("When does backup run?", top_k=1)
    assert res.recall_id is not None
    mem1.save()

    mem2 = LivingMemory.load(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    payouts = mem2.feedback(res.recall_id, adopted=["backup_sched"])
    assert payouts["backup_sched"] > 0.0
    assert mem2.pending_trace_count() == 0


def test_mcp_server_restart_preserves_pending_recall_id(tmp_path: Path) -> None:
    store_dir = tmp_path / "mcp_restart_store"

    # MCP server #1: remember + recall, then exits/restarts
    mem1 = LivingMemory.open(store_dir, mode="wiki", auto_save=True)
    srv1 = AHSMCPServer(mem1)
    assert _mcp_call(srv1, "remember", {"content": "S.6088 semiconductor bill passed committee.", "memory_id": "mem_s6088"})["isError"] is False
    rec = _mcp_call(srv1, "recall", {"query": "S.6088 semiconductor bill", "top_k": 2})
    assert rec["isError"] is False
    rid = _mcp_payload(rec)["recall_id"]
    assert isinstance(rid, str) and rid.startswith("rc_")

    # MCP server #2 (simulating process restart on the same store)
    mem2 = LivingMemory.open(store_dir, auto_save=True)
    srv2 = AHSMCPServer(mem2)
    st_before = _mcp_payload(_mcp_call(srv2, "status", {}))
    assert st_before["pending_recall_traces"] == 1

    # Typo in adopted_ids MUST NOT consume the persisted trace
    bad_fb = _mcp_call(srv2, "feedback", {"recall_id": rid, "adopted_ids": ["mem_typo"]})
    assert bad_fb["isError"] is True
    assert _mcp_payload(_mcp_call(srv2, "status", {}))["pending_recall_traces"] == 1

    # Valid feedback across restart settles cleanly and deletes persisted trace
    good_fb = _mcp_call(srv2, "feedback", {"recall_id": rid, "adopted_ids": ["mem_s6088"]})
    assert good_fb["isError"] is False
    assert _mcp_payload(good_fb)["settled_payouts"]["mem_s6088"] > 0.0
    assert _mcp_payload(_mcp_call(srv2, "status", {}))["pending_recall_traces"] == 0

    # Second attempt fails cleanly
    dup_fb = _mcp_call(srv2, "feedback", {"recall_id": rid, "adopted_ids": ["mem_s6088"]})
    assert dup_fb["isError"] is True


def test_cli_remember_recall_feedback_flags_stdin_and_fastpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "cli_agent_store"
    monkeypatch.setenv("AHS_STORE", str(store_dir))
    monkeypatch.setenv("AHS_PROVIDER", "local")
    monkeypatch.delenv("AHS_EMBED_MODEL", raising=False)
    monkeypatch.delenv("AHS_EMBED_URL", raising=False)
    monkeypatch.delenv("AHS_MODE", raising=False)
    monkeypatch.delenv("AHS_DIM", raising=False)

    # 1. Remember via arg + remember via stdin ('-') + subparser trailing flags
    assert cli_main(["remember", "S.6088 passed senate committee vote.", "--id", "mem_s6088", "--json"]) == 0
    r1_out = json.loads(capsys.readouterr().out)
    assert r1_out["memory_id"] == "mem_s6088"

    monkeypatch.setattr(sys, "stdin", io.StringIO("SpaceX Colossus cluster pricing tier updated.\n"))
    assert cli_main(["remember", "-", "--id", "mem_colossus", "--store", str(store_dir), "--json"]) == 0
    r2_out = json.loads(capsys.readouterr().out)
    assert r2_out["memory_id"] == "mem_colossus"

    # 2. Read-only recall returns no recall_id
    assert cli_main(["recall", "S.6088 senate", "--top-k", "2", "--read-only", "--json"]) == 0
    ro_out = json.loads(capsys.readouterr().out)
    assert ro_out["recall_id"] is None and ro_out["count"] >= 1

    # 3. Normal recall issues persisted recall_id
    assert cli_main(["recall", "S.6088 senate committee", "--top-k", "2", "--json"]) == 0
    rec_out = json.loads(capsys.readouterr().out)
    rid = rec_out["recall_id"]
    assert isinstance(rid, str) and rid.startswith("rc_")

    # 4. Fast-path check: feedback/sleep/status MUST NOT call resolve_embedder (even if AHS_PROVIDER=openai!)
    monkeypatch.setenv("AHS_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import ahs.cli as cli_mod

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Non-embedding CLI commands must not resolve embedder")

    monkeypatch.setattr(cli_mod, "resolve_embedder", _boom)

    # Typo in --adopted fails without consuming recall_id
    assert cli_main(["feedback", rid, "--adopted", "mem_typo"]) == 1
    assert "not present" in capsys.readouterr().err

    # Missing --adopted/--weight/--none fails cleanly
    assert cli_main(["feedback", rid]) == 1
    assert "--adopted" in capsys.readouterr().err

    # Valid weighted feedback settles cleanly in fast-path!
    assert cli_main(["feedback", rid, "--weight", "mem_s6088=0.9", "--json"]) == 0
    fb_out = json.loads(capsys.readouterr().out)
    assert fb_out["settled_payouts"]["mem_s6088"] > 0.0

    # Double-settle fails cleanly
    assert cli_main(["feedback", rid, "--none"]) == 1
    assert "Unknown or already-settled" in capsys.readouterr().err

    # Sleep and status also run in fast-path
    assert cli_main(["sleep", "--dt", "1.0"]) == 0
    sl_out = json.loads(capsys.readouterr().out)
    assert "bypasses_created" in sl_out

    assert cli_main(["status"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["unique_origins"] == 2
    assert st_out["pending_recall_traces"] == 0


def test_cli_real_multiprocess_recall_then_feedback(tmp_path: Path) -> None:
    """End-to-end subprocess test matching real one-shot agent CLI usage (like MUSE)."""
    store_dir = tmp_path / "subproc_store"
    env = dict(os.environ)
    env["AHS_STORE"] = str(store_dir)
    env["AHS_PROVIDER"] = "local"
    env["AHS_MODE"] = "agent"
    env.pop("AHS_EMBED_MODEL", None)
    env.pop("AHS_EMBED_URL", None)

    def _run(*cli_args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "ahs.cli", *cli_args],
            env=env,
            text=True,
            capture_output=True,
            check=check,
        )

    # Process 1 & 2: store two facts
    p_rem1 = _run("remember", "Micron HBM3E sold out through 2026.", "--id", "mem_mu", "--json")
    assert json.loads(p_rem1.stdout)["memory_id"] == "mem_mu"
    p_rem2 = _run("remember", "Legacy 2021 DRAM oversupply report.", "--id", "mem_old", "--json")
    assert json.loads(p_rem2.stdout)["memory_id"] == "mem_old"

    # Process 3: recall in one-shot process
    p_rec = _run("recall", "Micron HBM3E supply", "--top-k", "2", "--json")
    rec_data = json.loads(p_rec.stdout)
    rid = rec_data["recall_id"]
    assert isinstance(rid, str) and rid.startswith("rc_")
    assert rec_data["memories"][0]["memory_id"] == "mem_mu"

    # Process 4: settle feedback in a completely separate process!
    p_fb = _run("feedback", rid, "--adopted", "mem_mu", "--json")
    fb_data = json.loads(p_fb.stdout)
    assert fb_data["recall_id"] == rid
    assert fb_data["settled_payouts"]["mem_mu"] > 0.0

    # Process 5: duplicate settlement in another process fails non-zero
    p_dup = _run("feedback", rid, "--adopted", "mem_mu", check=False)
    assert p_dup.returncode == 1
    assert "Unknown or already-settled" in p_dup.stderr

    # Process 6: status confirms state persisted and pending traces cleared
    p_st = _run("status")
    st_data = json.loads(p_st.stdout)
    assert st_data["unique_origins"] == 2
    assert st_data["pending_recall_traces"] == 0

    # Verify TLA+ invariants on persisted snapshot
    final_mem = LivingMemory.load(store_dir)
    assert final_mem.swarm.cells["mem_mu"].adoption_count == 1
    assert final_mem.swarm.cells["mem_mu"].state == CellState.ACTIVE
    verify_tla_safety_invariants(final_mem.swarm)


def test_c1_concurrent_writer_sync_prevents_lost_updates_and_id_collisions(tmp_path: Path) -> None:
    store_dir = tmp_path / "c1_sync_store"
    emb = LocalHashingEmbedder(dim=64)

    mem_a = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    mem_a.remember("API v1 rate limit is 60 req/min.", memory_id="rate_v1")
    mem_a.remember("API v2 rate limit is 300 req/min.", memory_id="rate_v2")
    res_a = mem_a.recall("API rate limit", top_k=2)
    assert res_a.recall_id is not None

    # External writer (e.g. CLI) adds new memories (auto-ID + explicit ID) while mem_a holds stale swarm
    mem_b = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    auto_b = mem_b.remember("Micron HBM3E supply guidance raised.")
    mem_b.remember("PostgreSQL WAL retention is 14 days.", memory_id="pg_wal")
    res_b = mem_b.recall("PostgreSQL WAL retention", top_k=2)
    assert res_b.recall_id is not None

    # mem_a settles its earlier recall_id -> MUST reload latest store first and preserve mem_b's writes!
    p_a = mem_a.feedback(res_a.recall_id, adopted=["rate_v2"])
    assert p_a["rate_v2"] > 0.0
    assert "pg_wal" in mem_a.swarm.cells and auto_b in mem_a.swarm.cells

    # mem_a auto-ID allocation MUST NOT collide with auto_b
    auto_a = mem_a.remember("Redis sentinel quorum is 2.")
    assert auto_a != auto_b

    # mem_b settles its recall_id -> MUST preserve mem_a's adoption AND auto_a!
    p_b = mem_b.feedback(res_b.recall_id, adopted=["pg_wal"])
    assert p_b["pg_wal"] > 0.0

    reloaded = LivingMemory.load(store_dir, embedder=emb)
    assert set(reloaded.swarm.cells.keys()) >= {"rate_v1", "rate_v2", "pg_wal", auto_a, auto_b}
    assert reloaded.swarm.cells["rate_v2"].adoption_count == 1
    assert reloaded.swarm.cells["pg_wal"].adoption_count == 1
    verify_tla_safety_invariants(reloaded.swarm)


def test_h1_h2_h3_autosave_false_get_pending_and_partial_failure_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir = tmp_path / "h123_store"
    emb = LocalHashingEmbedder(dim=64)

    mem1 = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    mem1.remember("Deployments require green CI checks.", memory_id="ci_rule")

    # H1: auto_save=False MUST NOT delete persisted trace until save() commits state
    r_h1 = mem1.recall("Deployments CI checks", top_k=1)
    assert r_h1.recall_id is not None
    mem2 = LivingMemory.load(store_dir, embedder=emb, auto_save=False)
    mem2.feedback(r_h1.recall_id, adopted=["ci_rule"])
    assert SwarmSnapshotStore(store_dir).has_pending_trace(r_h1.recall_id) is True
    assert mem2.pending_trace_count() == 0
    mem2.save()
    assert SwarmSnapshotStore(store_dir).has_pending_trace(r_h1.recall_id) is False
    assert LivingMemory.load(store_dir, embedder=emb).swarm.cells["ci_rule"].adoption_count == 1

    # H2: get_pending_trace(rid) -> feedback(result) MUST enforce disk claim against concurrent settlement
    r_h2 = mem1.recall("Deployments CI checks", top_k=1)
    assert r_h2.recall_id is not None
    mem_x = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    loaded_res = mem_x.get_pending_trace(r_h2.recall_id)
    assert loaded_res is not None
    mem1.feedback(r_h2.recall_id, adopted=["ci_rule"])
    with pytest.raises(KeyError, match="Unknown or already-settled"):
        mem_x.feedback(loaded_res, adopted=["ci_rule"])

    # H3 Scenario 1: ENOSPC during state save rolls back in-memory swarm and preserves trace for retry
    r_h3a = mem1.recall("Deployments CI checks", top_k=1)
    assert r_h3a.recall_id is not None
    adopt_before = mem1.swarm.cells["ci_rule"].adoption_count
    assert isinstance(mem1.store, SwarmSnapshotStore)
    orig_save_state = mem1.store._save_state_only_unlocked

    def _fail_save(*_args: object, **_kwargs: object) -> int:
        raise OSError("ENOSPC simulated")

    monkeypatch.setattr(mem1.store, "_save_state_only_unlocked", _fail_save)
    with pytest.raises(OSError, match="ENOSPC"):
        mem1.feedback(r_h3a.recall_id, adopted=["ci_rule"])
    assert mem1.swarm.cells["ci_rule"].adoption_count == adopt_before
    assert mem1.store.has_pending_trace(r_h3a.recall_id) is True

    # After disk recovers, retry succeeds cleanly!
    monkeypatch.setattr(mem1.store, "_save_state_only_unlocked", orig_save_state)
    assert mem1.feedback(r_h3a.recall_id, adopted=["ci_rule"])["ci_rule"] > 0.0

    # H3 Scenario 2: ENOSPC deleting pending_traces.npz after state commit NEVER permits replay (tombstone!)
    r_h3b = mem1.recall("Deployments CI checks", top_k=1)
    assert r_h3b.recall_id is not None

    def _fail_del(_rid: str) -> bool:
        raise OSError("ENOSPC on delete")

    monkeypatch.setattr(mem1.store, "_delete_pending_trace_unlocked", _fail_del)
    assert mem1.feedback(r_h3b.recall_id, adopted=["ci_rule"])["ci_rule"] > 0.0
    # Even though pending_traces.npz still contains the raw entry, tombstone blocks replay everywhere!
    fresh_store = SwarmSnapshotStore(store_dir)
    assert fresh_store.has_pending_trace(r_h3b.recall_id) is False
    assert r_h3b.recall_id not in fresh_store.list_pending_trace_ids()
    fresh_mem = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    with pytest.raises(KeyError, match="Unknown or already-settled"):
        fresh_mem.feedback(r_h3b.recall_id, adopted=["ci_rule"])


def test_h4_m3_m9_storage_dim_mismatch_corruption_and_export_save(tmp_path: Path) -> None:
    store_dir = tmp_path / "h4_store"
    mem64 = LivingMemory.open(store_dir, embedder=LocalHashingEmbedder(dim=64), auto_save=True)
    mem64.remember("Kubernetes pod disruption budget minimum 2.", memory_id="k8s_pdb")
    r64 = mem64.recall("Kubernetes pod disruption budget", top_k=1)
    assert r64.recall_id is not None

    # H4: Saving a 32-dim trace into a 64-dim pending_traces archive MUST raise and NOT wipe existing traces
    mem32 = LivingMemory(embedder=LocalHashingEmbedder(dim=32))
    mem32.remember("Other dim fact.", memory_id="d32")
    r32 = mem32.recall("Other dim fact", top_k=1)
    store = SwarmSnapshotStore(store_dir)
    with pytest.raises(ValueError, match="dim"):
        store.save_pending_trace("rc_mismatch", "q", r32.trace)
    assert store.list_pending_trace_ids() == [r64.recall_id]

    # M9: Exporting to another path copies unsettled pending traces in one batch
    export_dir = tmp_path / "exported_store"
    mem64.save(export_dir)
    assert SwarmSnapshotStore(export_dir).list_pending_trace_ids() == [r64.recall_id]

    # M3/M4: Corrupted manifest entry (invalid q0_idx) fails loudly instead of silently dropping
    bad_manifest = np.frombuffer(
        json.dumps(
            {
                "version": 1,
                "dim": 4,
                "traces": [
                    {"recall_id": "rc_bad", "query": "q", "budget": 1.0, "q0_idx": -1, "proposals": []}
                ],
            }
        ).encode("utf-8"),
        dtype=np.uint8,
    )
    np.savez(
        store.pending_traces_path,
        manifest=bad_manifest,
        q0=np.ones((1, 4), dtype=np.float32),
        hop_queries=np.empty((0, 4), dtype=np.float32),
        pre_receptors=np.empty((0, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="invalid q0_idx"):
        store.list_pending_trace_ids()


def test_h5_h6_m2_m5_m6_m7_cli_security_and_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    # H5: Empty --store "" and --ingest-root "" MUST be rejected (never expand to CWD)
    assert cli_main(["remember", "secret", "--store", ""]) == 1
    assert "--store" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc_store:
        cli_main(["mcp", "--store", ""])
    assert exc_store.value.code != 0
    with pytest.raises(SystemExit) as exc_root:
        cli_main(["mcp", "--ingest-root", ""])
    assert exc_root.value.code != 0
    capsys.readouterr()

    # M2: status & sleep on non-existent store MUST NOT create directory or .ahs.lock
    ghost = tmp_path / "ghost_store"
    assert cli_main(["status", "--store", str(ghost)]) == 0
    assert not ghost.exists()
    assert cli_main(["sleep", "--store", str(ghost)]) == 1
    assert not ghost.exists()
    capsys.readouterr()

    # H6: Explicit --env-file loads AHS_STORE before resolving options (and bad AHS_PROVIDER doesn't break status)
    env_store = tmp_path / "from_env_store"
    env_file = tmp_path / "custom.env"
    env_file.write_text(f"AHS_STORE={env_store}\n", encoding="utf-8")
    monkeypatch.setenv("AHS_PROVIDER", "invalid_provider_should_not_break_status")
    assert cli_main(["status", "--env-file", str(env_file)]) == 0
    st_env = json.loads(capsys.readouterr().out)
    assert st_env["store_path"] == str(env_store)
    monkeypatch.delenv("AHS_STORE", raising=False)
    monkeypatch.delenv("AHS_PROVIDER", raising=False)

    # M6: Null byte / surrounding whitespace rejected in --id; comma in --id works with --adopted; conflicting weights rejected
    s_m6 = tmp_path / "m6_store"
    assert cli_main(["remember", "bad null", "--id", "bad\x00id", "--store", str(s_m6)]) == 1
    assert cli_main(["remember", "bad pad", "--id", " padded ", "--store", str(s_m6)]) == 1
    capsys.readouterr()
    assert cli_main(["remember", "Comma ID memory works fine.", "--id", "a,b", "--store", str(s_m6), "--json"]) == 0
    capsys.readouterr()
    assert cli_main(["recall", "Comma ID memory", "--store", str(s_m6), "--json"]) == 0
    rid_comma = json.loads(capsys.readouterr().out)["recall_id"]
    assert cli_main(["feedback", rid_comma, "--adopted", "a,b", "--weight", "a,b=0.5", "--store", str(s_m6)]) == 1
    assert "Conflicting weights" in capsys.readouterr().err
    assert cli_main(["feedback", rid_comma, "--adopted", "a,b", "--store", str(s_m6), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["settled_payouts"]["a,b"] > 0.0

    # M5: Corrupted pending_traces.npz does NOT crash status (reports pending_traces_error)
    SwarmSnapshotStore(s_m6).pending_traces_path.write_bytes(b"corrupt")
    assert cli_main(["status", "--store", str(s_m6)]) == 0
    st_corrupt = json.loads(capsys.readouterr().out)
    assert st_corrupt["pending_recall_traces"] is None
    assert "pending_traces_error" in st_corrupt

    # M7: Custom dim=8 (< 16) store works in CLI fast-path (status, sleep, feedback) and checks --dim mismatch
    from ahs import CallbackEmbedder

    s_dim8 = tmp_path / "dim8_store"
    emb8 = CallbackEmbedder(
        dim=8,
        fn=lambda texts: [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts],
    )
    m8 = LivingMemory.open(s_dim8, embedder=emb8, auto_save=True)
    m8.remember("Small dimension custom embedder fact.", memory_id="d8_1")
    r8 = m8.recall("Small dimension", top_k=1)
    assert r8.recall_id is not None
    assert cli_main(["status", "--store", str(s_dim8)]) == 0
    assert json.loads(capsys.readouterr().out)["unique_origins"] == 1
    assert cli_main(["feedback", r8.recall_id, "--adopted", "d8_1", "--dim", "99", "--store", str(s_dim8)]) == 1
    assert "--dim" in capsys.readouterr().err
    assert cli_main(["feedback", r8.recall_id, "--adopted", "d8_1", "--store", str(s_dim8), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["settled_payouts"]["d8_1"] > 0.0
    assert cli_main(["sleep", "--store", str(s_dim8)]) == 0
    capsys.readouterr()


def test_v081_cli_status_sleep_json_flag_and_remember_lines_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    store_dir = tmp_path / "v081_store"

    # 1. --lines rejects --id and blank-only input BEFORE loading embedder
    assert cli_main(["remember", "--lines", "Fact A\nFact B", "--id", "bad", "--store", str(store_dir)]) == 1
    assert "Cannot combine --lines with --id" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n\n  \n"))
    assert cli_main(["remember", "--lines", "-", "--store", str(store_dir)]) == 1
    assert "No non-empty memory lines" in capsys.readouterr().err

    # 2. --lines from stdin skips blank lines and batch-stores all facts in one call
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO("Micron HBM3E supply sold out.\n\n  Anthropic lockup ends Q3.  \nS.6088 passed committee.\n"),
    )
    assert cli_main(["remember", "--lines", "-", "--store", str(store_dir), "--json"]) == 0
    batch_out = json.loads(capsys.readouterr().out)
    assert batch_out["count"] == 3
    assert len(batch_out["memory_ids"]) == 3
    assert batch_out["status"]["unique_origins"] == 3

    # 3. --lines human output also works with inline multiline string
    assert cli_main(["remember", "--lines", "Line four.\nLine five.", "--store", str(store_dir)]) == 0
    human_out = capsys.readouterr().out
    assert "Remembered 2 memories:" in human_out

    # 4. status --json and sleep --json are accepted cleanly
    assert cli_main(["status", "--json", "--store", str(store_dir)]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["unique_origins"] == 5

    assert cli_main(["sleep", "--json", "--dt", "0.5", "--store", str(store_dir)]) == 0
    sl_json = json.loads(capsys.readouterr().out)
    assert "bypasses_created" in sl_json


