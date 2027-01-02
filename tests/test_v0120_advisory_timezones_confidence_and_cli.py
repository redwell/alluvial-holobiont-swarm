"""Comprehensive tests for v0.12.0: non-destructive similar advisory, timezone bare dates, ask confidence guard & CLI polish."""

from __future__ import annotations

from datetime import timedelta
import io
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict
from zoneinfo import ZoneInfoNotFoundError

import numpy as np
import pytest

import ahs
from ahs import (
    AHSMCPServer,
    AHSRAGPipeline,
    CallbackEmbedder,
    CellState,
    DEFAULT_WARN_SIMILAR_THRESHOLD,
    FastEmbedEmbedder,
    LivingMemory,
    PENDING_TRACE_WARNING_THRESHOLD,
    __version__,
)
from ahs import cli as ahs_cli
from ahs import mcp_server as ahs_mcp
from ahs import models as ahs_models
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.models import KnowledgeCell, _parse_iso_timestamp, _parse_temporal_bounds, _resolve_timezone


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


def test_v0120_warn_similar_single_batch_cli_mcp_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Deterministic callback embedder yielding exact controllable cosines:
    #   base vs paraphrase_091 -> cos ~ 0.910 (above 0.78 warn, below 0.95 dedupe)
    #   base vs near_098       -> cos ~ 0.985 (above 0.95 dedupe)
    #   base vs unrelated      -> cos = 0.0
    def _embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "paraphrase_091" in t:
                v[0] = 0.91
                v[1] = float(np.sqrt(1.0 - 0.91**2))
            elif "near_098" in t:
                v[0] = 0.985
                v[1] = float(np.sqrt(1.0 - 0.985**2))
            elif "retired_base" in t:
                v[2] = 1.0
            elif "retired_para" in t:
                v[2] = 0.85
                v[3] = float(np.sqrt(1.0 - 0.85**2))
            elif "batch_a" in t:
                v[4] = 1.0
            elif "batch_b" in t:
                v[4] = 0.84
                v[5] = float(np.sqrt(1.0 - 0.84**2))
            elif "base_ant" in t:
                v[0] = 1.0
            else:
                v[6] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_embed)
    store_dir = tmp_path / "warn_store"
    mem = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    mem.remember("base_ant original lockup fact", memory_id="mem_ant", created_at="2026-12-15")
    mem.remember("retired_base legacy fact", memory_id="mem_ret", created_at="2026-12-10")
    mem.retire("mem_ret")

    # Add a speciated sibling clone of mem_ant to verify origin deduplication in similar_memories!
    orig = mem.swarm.cells["mem_ant"]
    clone = KnowledgeCell(
        cell_id="mem_ant#clone1",
        content=orig.content,
        core_vec=orig.core_vec.copy(),
        origin_id="mem_ant",
        generation=1,
        energy=0.7,
        state=CellState.ACTIVE,
        created_at=orig.created_at,
    )
    mem.swarm.cells[clone.cell_id] = clone
    mem.swarm._cache_dirty = True
    mem.save()

    # Validation: warn_similar_include_retired without threshold raises ValueError
    with pytest.raises(ValueError, match="warn_similar_include_retired"):
        mem.remember("unrelated text", warn_similar_include_retired=True)
    with pytest.raises(ValueError, match="warn_similar_threshold"):
        mem.remember("unrelated text", warn_similar_threshold=0.0)
    with pytest.raises(ValueError, match="warn_similar_top_k"):
        mem.remember("unrelated text", warn_similar_threshold=0.78, warn_similar_top_k=0)

    # 0.910 paraphrase with dedupe=0.95 + warn=0.78: SAVED (not blocked!) + reports mem_ant once (clone deduped!)
    new_id = mem.remember(
        "paraphrase_091 restated lockup summary",
        memory_id="mem_ant_new",
        dedupe_threshold=0.95,
        warn_similar_threshold=DEFAULT_WARN_SIMILAR_THRESHOLD,
        warn_similar_top_k=3,
    )
    assert new_id == "mem_ant_new"
    assert mem.last_remember_deduplicated is False
    assert len(mem.last_remember_similar_memories) == 1
    hit = mem.last_remember_similar_memories[0]
    assert hit["memory_id"] == "mem_ant"  # Canonical active ID selected over #clone1
    assert hit["similarity"] == pytest.approx(0.91, abs=1e-4)
    assert hit["lifecycle"] == "active"
    assert hit["created_at"] == "2026-12-15"
    assert "base_ant" in hit["content_preview"]

    # 0.985 near-dup triggers dedupe_threshold=0.95 -> deduplicated=True, similar_memories=[]
    dedup_id = mem.remember(
        "near_098 almost identical lockup fact",
        dedupe_threshold=0.95,
        warn_similar_threshold=0.78,
    )
    assert dedup_id == "mem_ant"
    assert mem.last_remember_deduplicated is True
    assert mem.last_remember_similar_memories == []

    # warn_similar_include_retired=False skips retired spores; True reports them with lifecycle="quarantined"
    mem.remember("retired_para one", memory_id="rp1", warn_similar_threshold=0.78, warn_similar_include_retired=False)
    assert mem.last_remember_similar_memories == []
    mem.remember("retired_para two", memory_id="rp2", warn_similar_threshold=0.78, warn_similar_include_retired=True)
    assert any(s["memory_id"] == "mem_ret" and s["lifecycle"] == "quarantined" for s in mem.last_remember_similar_memories)

    # remember_many with intra-batch + pre-existing store advisory (also test _avoid_blas_threads=True path)
    mem.swarm._avoid_blas_threads = True
    batch_ids = mem.remember_many(
        ["batch_a initial statement", "batch_b paraphrased statement", "paraphrase_091 batch item"],
        dedupe_threshold=0.95,
        warn_similar_threshold=0.78,
    )
    assert len(batch_ids) == 3
    details = mem.last_remember_many_details
    assert details[0]["similar_memories"] == []
    assert len(details[1]["similar_memories"]) == 1
    assert details[1]["similar_memories"][0]["memory_id"] == batch_ids[0]
    assert details[1]["similar_memories"][0]["intra_batch"] is True
    assert details[1]["similar_memories"][0]["similarity"] == pytest.approx(0.84, abs=1e-4)
    # Index 2 matches both mem_ant (cos 0.91) and mem_ant_new (cos 1.0 -> deduplicated by 0.95!)
    assert details[2]["deduplicated"] is True
    assert details[2]["similar_memories"] == []

    # Rollback on ENOSPC clears last_remember_similar_memories
    assert mem.store is not None
    with monkeypatch.context() as mp:
        mp.setattr(
            mem.store,
            "_save_full_transactional_unlocked",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("ENOSPC")),
        )
        with pytest.raises(OSError, match="ENOSPC"):
            mem.remember("paraphrase_091 rollback test", warn_similar_threshold=0.78)
    assert mem.last_remember_similar_memories == []

    # CLI argparse safety: `--warn-similar` placed BEFORE positional content does NOT swallow content!
    cli_store = tmp_path / "cli_warn_store"
    cmem = LivingMemory.open(cli_store, embedder="local", dim=128, auto_save=True)
    base_txt = (
        "Micron quarterly earnings HBM3E revenue growth memory supply constraints "
        "data center expansion forecast for 2027 fiscal period."
    )
    cmem.remember(base_txt, memory_id="mu;space id")

    rc_single = ahs_cli.main(
        [
            "remember",
            "--warn-similar-threshold",
            "0.60",
            base_txt + " Updated analyst commentary on margins and guidance.",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "128",
        ]
    )
    assert rc_single == 0
    out_single = capsys.readouterr().out
    assert "SIMILAR: mu;space id" in out_single
    assert "'ahs supersede 'mu;space id' ...'" in out_single or "ahs supersede 'mu;space id'" in out_single

    # `--warn-similar` boolean flag before positional content works cleanly on Python 3.11-3.13!
    rc_flag_before = ahs_cli.main(
        [
            "remember",
            "--warn-similar",
            "Completely distinct memory about Tokyo weather forecast.",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "128",
            "--json",
        ]
    )
    assert rc_flag_before == 0
    p_flag = json.loads(capsys.readouterr().out)
    assert p_flag["deduplicated"] is False
    assert isinstance(p_flag["similar_memories"], list)

    # CLI `--lines --warn-similar-threshold --json` exposes `similar_warnings_count` & per-item `similar_memories`
    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO(base_txt + " Extra analyst note on wafer pricing.\nFresh distinct item.\n"))
        rc_lines = ahs_cli.main(
            [
                "remember",
                "-",
                "--lines",
                "--warn-similar-threshold",
                "0.60",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "128",
                "--json",
            ]
        )
    assert rc_lines == 0
    p_lines = json.loads(capsys.readouterr().out)
    assert p_lines["similar_warnings_count"] == 1
    assert len(p_lines["items"][0]["similar_memories"]) >= 1
    assert p_lines["items"][1]["similar_memories"] == []

    # MCP `remember` with `warn_similar_threshold` & mutual exclusion with supersede_id/supersede_ids
    server = AHSMCPServer(mem)
    assert (
        _call_mcp(server, "remember", {"content": "x", "supersede_id": "mem_ant", "warn_similar_threshold": 0.78})[
            "isError"
        ]
        is True
    )
    assert (
        _call_mcp(server, "remember", {"content": "x", "supersede_ids": ["mem_ant"], "warn_similar_threshold": 0.78})[
            "isError"
        ]
        is True
    )
    mcp_ok = _call_mcp(
        server,
        "remember",
        {"content": "paraphrase_091 via mcp", "memory_id": "mcp_p1", "warn_similar_threshold": 0.78},
    )
    assert mcp_ok.get("isError") is not True
    sc = mcp_ok["structuredContent"]
    assert sc["memory_id"] == "mcp_p1"
    assert len(sc["similar_memories"]) >= 1
    assert sc["similar_memories"][0]["memory_id"] in {"mem_ant", "mem_ant_new"}


def test_v0120_timezone_bare_dates_fixed_offset_iana_dst_and_cross_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # _resolve_timezone coverage: None, UTC, Z, fixed offsets, IANA, invalid offsets, path traversal, missing tzdata
    assert _resolve_timezone(None).utcoffset(None).total_seconds() == 0  # type: ignore[union-attr]
    assert _resolve_timezone("UTC").utcoffset(None).total_seconds() == 0  # type: ignore[union-attr]
    assert _resolve_timezone("Z").utcoffset(None).total_seconds() == 0  # type: ignore[union-attr]
    assert _resolve_timezone("+09:00").utcoffset(None).total_seconds() == 9 * 3600  # type: ignore[union-attr]
    assert _resolve_timezone("+0900").utcoffset(None).total_seconds() == 9 * 3600  # type: ignore[union-attr]
    assert _resolve_timezone("-05:00").utcoffset(None).total_seconds() == -5 * 3600  # type: ignore[union-attr]
    assert _resolve_timezone("+09:30").utcoffset(None).total_seconds() == (9 * 60 + 30) * 60  # type: ignore[union-attr]
    assert _resolve_timezone("-0530").utcoffset(None).total_seconds() == -(5 * 60 + 30) * 60  # type: ignore[union-attr]
    assert _resolve_timezone("Asia/Tokyo") is not None
    assert _resolve_timezone("America/New_York") is not None

    for bad_tz in ("+24:00", "+09:60", "../UTC", "/etc/localtime", "Mars/Olympus_Mons", "", "UTC\x00"):
        with pytest.raises(ValueError):
            _resolve_timezone(bad_tz)
    with pytest.raises(TypeError):
        _resolve_timezone(9)  # type: ignore[arg-type]

    # Simulated missing tzdata raises descriptive ValueError (NOT KeyError/ZoneInfoNotFoundError) while +09:00 works
    with monkeypatch.context() as mp:
        mp.setattr(
            ahs_models,
            "ZoneInfo",
            lambda name: (_ for _ in ()).throw(ZoneInfoNotFoundError(name)),
        )
        with pytest.raises(ValueError, match=r"\+09:00.*tzdata"):
            _resolve_timezone("Asia/Tokyo")
        assert _resolve_timezone("+09:00").utcoffset(None).total_seconds() == 9 * 3600  # type: ignore[union-attr]

    # JST morning entry: 2026-12-31T08:00:00+09:00 == 2026-12-30T23:00:00Z
    store_dir = tmp_path / "tz_store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=64, auto_save=True)
    mem.remember("JST morning semiconductor briefing item.", memory_id="jst_am", created_at="2026-12-31T08:00:00+09:00")
    mem.remember("Old Dec 29 semiconductor briefing item.", memory_id="dec_29", created_at="2026-12-29T12:00:00+09:00")
    mem.remember("DST spring NY briefing item.", memory_id="ny_dst", created_at="2026-03-08T10:00:00-04:00")

    # Default UTC excludes 08:00 JST from bare 2026-12-31; tz="Asia/Tokyo" and tz="+09:00" include it!
    assert [r["memory_id"] for r in mem.list_memories(since="2026-12-31", until="2026-12-31")] == []
    assert [r["memory_id"] for r in mem.list_memories(since="2026-12-31", until="2026-12-31", tz="Asia/Tokyo")] == [
        "jst_am"
    ]
    assert [r["memory_id"] for r in mem.list_memories(since="2026-12-31", until="2026-12-31", tz="+09:00")] == [
        "jst_am"
    ]
    # Naive datetime localized in Asia/Tokyo
    assert [
        r["memory_id"]
        for r in mem.list_memories(since="2026-12-31T07:30:00", until="2026-12-31T08:30:00", tz="Asia/Tokyo")
    ] == ["jst_am"]
    # Explicit offset on since/until overrides tz
    assert [
        r["memory_id"]
        for r in mem.list_memories(since="2026-12-31T00:00:00Z", until="2026-12-31T23:59:59Z", tz="Asia/Tokyo")
    ] == []
    # DST transition day in America/New_York works cleanly
    assert [
        r["memory_id"]
        for r in mem.list_memories(since="2026-03-08", until="2026-03-08", tz="America/New_York")
    ] == ["ny_dst"]
    # Year 0001 underflow with +09:00 raises ValueError (never OverflowError)
    with pytest.raises(ValueError):
        mem.list_memories(since="0001-01-01", tz="+09:00")

    # Cross-process recall with tz="Asia/Tokyo" persists canonical +09:00 bounds in pending_traces.npz
    res_jst = mem.recall(
        "semiconductor briefing",
        since="2026-12-31",
        until="2026-12-31",
        tz="Asia/Tokyo",
        read_only=False,
    )
    assert res_jst.ids == ["jst_am"]
    assert res_jst.since == "2026-12-31T00:00:00+09:00"
    assert res_jst.until == "2026-12-31T23:59:59.999999+09:00"
    assert res_jst.recall_id is not None

    # Separate process with AHS_TZ unset settles feedback preserving exact JST window
    monkeypatch.delenv("AHS_TZ", raising=False)
    reloaded = LivingMemory.load(store_dir, embedder="local", dim=64, auto_save=True)
    reloaded.feedback(res_jst.recall_id, adopted=["jst_am"])
    verify_tla_safety_invariants(reloaded.swarm)

    # CLI `--tz` and `AHS_TZ` precedence + invalid `AHS_TZ` does NOT break `ahs status`!
    monkeypatch.setenv("AHS_TZ", "Asia/Tokyo")
    rc_list = ahs_cli.main(
        ["list", "--since", "2026-12-31", "--until", "2026-12-31", "--store", str(store_dir), "--json"]
    )
    assert rc_list == 0
    list_data = json.loads(capsys.readouterr().out)
    assert [m["memory_id"] for m in list_data["memories"]] == ["jst_am"]
    assert list_data["since"] == "2026-12-31T00:00:00+09:00"

    # Explicit --tz UTC overrides AHS_TZ=Asia/Tokyo (and hits pre-embedder zero-match fast path on recall!)
    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        rc_rec = ahs_cli.main(
            [
                "recall",
                "semiconductor briefing",
                "--since",
                "2026-12-31",
                "--until",
                "2026-12-31",
                "--tz",
                "UTC",
                "--store",
                str(store_dir),
                "--json",
            ]
        )
    assert rc_rec == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0

    # Invalid AHS_TZ does NOT break `ahs status`
    monkeypatch.setenv("AHS_TZ", "Invalid/Zone")
    rc_stat = ahs_cli.main(["status", "--store", str(store_dir)])
    assert rc_stat == 0
    assert "active_cells" in json.loads(capsys.readouterr().out)
    monkeypatch.delenv("AHS_TZ", raising=False)

    # MCP `default_tz` + per-call `tz` on `list` and `recall`
    server = AHSMCPServer(mem, default_tz="Asia/Tokyo")
    m_list = _call_mcp(server, "list", {"since": "2026-12-31", "until": "2026-12-31"})["structuredContent"]
    assert [m["memory_id"] for m in m_list["memories"]] == ["jst_am"]
    m_list_utc = _call_mcp(server, "list", {"since": "2026-12-31", "until": "2026-12-31", "tz": "UTC"})[
        "structuredContent"
    ]
    assert m_list_utc["count"] == 0
    m_rec = _call_mcp(
        server, "recall", {"query": "semiconductor briefing", "since": "2026-12-31", "read_only": True}
    )["structuredContent"]
    assert [m["memory_id"] for m in m_rec["memories"]] == ["jst_am"]
    assert _call_mcp(server, "recall", {"query": "semiconductor", "tz": "Bad/Zone"})["isError"] is True


def test_v0120_pipeline_ask_min_confidence_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "weak_query" in t:
                v[0] = 0.58
                v[1] = float(np.sqrt(1.0 - 0.58**2))
            elif "strong_query" in t or "doc_alpha" in t:
                v[0] = 1.0
            elif "spore_weak" in t:
                v[2] = 0.58
                v[3] = float(np.sqrt(1.0 - 0.58**2))
            elif "spore_doc" in t:
                v[2] = 1.0
            else:
                v[4] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_embed)
    store_dir = tmp_path / "ask_store"
    pipe = AHSRAGPipeline.open_or_create(store_dir, embedder=emb)
    pipe.ingest_document("doc_alpha", "doc_alpha policy states port 8443 is mandatory.", initial_energy=0.85)
    c_sp = pipe.ingest_document("spore_doc", "spore_doc archive note.", initial_energy=0.85)[0]
    pipe.swarm._sporulate_cell(c_sp)
    assert pipe.store is not None
    pipe.store.save(pipe.swarm)

    # Low-confidence query (top_score=0.58 < 0.75) skips settlement AND writes nothing to disk
    e_before = pipe.swarm.cells["doc_alpha::c0"].energy
    with monkeypatch.context() as mp:
        mp.setattr(pipe.store, "save_state_only", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no save")))
        resp_low = pipe.ask("weak_query about port", min_confidence=0.75)
    assert resp_low.settled is False
    assert resp_low.top_score == pytest.approx(0.58, abs=1e-3)
    assert resp_low.settlement_skipped_reason is not None
    assert resp_low.settlement_skipped_reason.startswith("low_confidence")
    assert resp_low.settled_payouts == {}
    assert pipe.swarm.cells["doc_alpha::c0"].energy == pytest.approx(e_before)

    # Low-confidence query that transiently wakes a spore reverts it back to SPORE!
    resp_sp_low = pipe.ask("spore_weak question", min_confidence=0.75)
    assert resp_sp_low.settled is False
    assert resp_sp_low.germinated_ids == []
    assert pipe.swarm.cells["spore_doc::c0"].state == CellState.SPORE

    # High-confidence query (top_score=1.0 >= 0.75) settles normally
    resp_hi = pipe.ask("strong_query about doc_alpha", min_confidence=0.75)
    assert resp_hi.settled is True
    assert resp_hi.settlement_skipped_reason is None
    assert resp_hi.top_score == pytest.approx(1.0, abs=1e-4)
    assert len(resp_hi.settled_payouts) >= 1

    # settle_credit=False reports settled=False, reason="disabled"
    resp_off = pipe.ask("strong_query about doc_alpha", settle_credit=False)
    assert resp_off.settled is False
    assert resp_off.settlement_skipped_reason == "disabled"

    # Empty store reports reason="no_candidates"
    empty_pipe = AHSRAGPipeline(embedder=emb)
    resp_empty = empty_pipe.ask("strong_query", min_confidence=0.5)
    assert resp_empty.settled is False
    assert resp_empty.settlement_skipped_reason == "no_candidates"

    # Invalid min_confidence rejected
    for bad_mc in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="min_confidence"):
            pipe.ask("strong_query", min_confidence=bad_mc)  # type: ignore[arg-type]

    # CLI `ahs ask --min-confidence`, `--no-settle`, `--json` & pre-embedder invalid flag check
    cli_store = tmp_path / "cli_ask_store"
    cmem = LivingMemory.open(cli_store, embedder="local", dim=64, auto_save=True)
    cmem.remember("Deployment uses port 8443 with mutual TLS.", memory_id="dep_1")

    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        rc_bad = ahs_cli.main(["ask", "port?", "--min-confidence", "1.5", "--store", str(cli_store)])
    assert rc_bad == 1
    assert "min-confidence" in capsys.readouterr().err

    rc_json = ahs_cli.main(
        [
            "ask",
            "Deployment port TLS",
            "--no-settle",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "64",
            "--json",
        ]
    )
    assert rc_json == 0
    ask_data = json.loads(capsys.readouterr().out)
    assert ask_data["settled"] is False
    assert ask_data["settlement_skipped_reason"] == "disabled"

    rc_human = ahs_cli.main(
        [
            "ask",
            "Deployment port TLS",
            "--min-confidence",
            "0.99",
            "--store",
            str(cli_store),
            "--provider",
            "local",
            "--dim",
            "64",
        ]
    )
    assert rc_human == 0
    human_ask = capsys.readouterr().out
    assert "[SKIPPED]" in human_ask
    assert "[UNSETTLED]" in human_ask


def test_v0120_version_warmup_and_pending_trace_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. --version / -V across ahs, ahs-mcp, and `ahs mcp` (in-process + subprocess, zero store creation)
    assert ahs_cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs {__version__}"
    assert ahs_cli.main(["-V"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs {__version__}"
    assert ahs_mcp.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs-mcp {__version__}"
    assert ahs_mcp.main(["-V"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs-mcp {__version__}"
    assert ahs_cli.main(["mcp", "--version"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs-mcp {__version__}"

    proc = subprocess.run(
        [sys.executable, "-m", "ahs.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"ahs {__version__}"

    # 2. `ahs warmup` works without creating `--store` directory
    nonexistent_store = tmp_path / "never_created_store"
    rc_wu = ahs_cli.main(["warmup", "--provider", "local", "--dim", "64", "--store", str(nonexistent_store), "--json"])
    assert rc_wu == 0
    wu_data = json.loads(capsys.readouterr().out)
    assert wu_data["provider"] == "local"
    assert wu_data["dim"] == 64
    assert wu_data["elapsed_ms"] >= 0.0
    assert not nonexistent_store.exists()

    # Mocked FastEmbed warmup reports cache_dir & model without network access
    class _FakeFastBackend:
        def query_embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.ones(8, dtype=np.float32) for _ in texts]

    fake_fe = FastEmbedEmbedder(
        model="google/embeddinggemma-300m",
        cache_dir=str(tmp_path / "fe_cache"),
        _model_instance=_FakeFastBackend(),
    )
    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: fake_fe)
        rc_fe = ahs_cli.main(["warmup", "--provider", "fastembed", "--store", str(nonexistent_store)])
    assert rc_fe == 0
    fe_out = capsys.readouterr().out
    assert "Warmed up fastembed" in fe_out
    assert "fe_cache" in fe_out
    assert not nonexistent_store.exists()

    # 3. Pending trace warning threshold (19 -> no warning; 20 -> warning in Python, CLI stdout+stderr, MCP; clear -> empty)
    assert PENDING_TRACE_WARNING_THRESHOLD == 20
    assert ahs.PENDING_TRACE_WARNING_THRESHOLD == 20
    warn_store = tmp_path / "pending_warn_store"
    mem = LivingMemory.open(warn_store, embedder="local", dim=64, auto_save=True)
    mem.remember("Kubernetes cluster networking policy and DNS settings.", memory_id="k8s_1")

    for _ in range(19):
        res = mem.recall("Kubernetes networking DNS", read_only=False)
        assert res.recall_id is not None
    assert mem.pending_trace_count() == 19
    assert mem.status()["warnings"] == []

    # 20th pending trace triggers warning
    mem.recall("Kubernetes networking DNS", read_only=False)
    assert mem.pending_trace_count() == 20
    st = mem.status()
    assert len(st["warnings"]) == 1
    assert "20 unsettled pending recall traces" in st["warnings"][0]
    assert "ahs trace clear" in st["warnings"][0]

    # CLI `ahs status` (without --json): pure JSON on stdout + Warning banner on stderr
    rc_st = ahs_cli.main(["status", "--store", str(warn_store)])
    assert rc_st == 0
    captured = capsys.readouterr()
    st_json = json.loads(captured.out)
    assert len(st_json["warnings"]) == 1
    assert "Warning:" in captured.err

    # CLI `ahs status --json`: pure JSON on stdout, silent stderr
    rc_st_j = ahs_cli.main(["status", "--store", str(warn_store), "--json"])
    assert rc_st_j == 0
    captured_j = capsys.readouterr()
    assert len(json.loads(captured_j.out)["warnings"]) == 1
    assert captured_j.err == ""

    # MCP `status` includes `warnings`
    server = AHSMCPServer(mem)
    mcp_st = _call_mcp(server, "status", {})["structuredContent"]
    assert len(mcp_st["warnings"]) == 1

    # Clearing traces clears warnings
    assert ahs_cli.main(["trace", "clear", "--store", str(warn_store)]) == 0
    capsys.readouterr()
    assert mem.status()["warnings"] == []


def test_v0120_audit_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. CLI --version / -V placement and unknown-arg rejection (audit finding #1)
    assert ahs_cli.main(["--version", "mcp"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs-mcp {__version__}"
    assert ahs_cli.main(["status", "--version"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs {__version__}"
    assert ahs_cli.main(["--version", "status"]) == 0
    assert capsys.readouterr().out.strip() == f"ahs {__version__}"
    with pytest.raises(SystemExit) as exc_info:
        ahs_cli.main(["--version", "--bogus"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    # 2. AHSRAGPipeline.ask reverts transient spore germination if generator.generate() raises (audit finding #2)
    def _spore_embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "spore_weak" in t:
                v[0] = 0.58
                v[1] = float(np.sqrt(1.0 - 0.58**2))
            elif "spore_strong" in t or "spore_doc" in t:
                v[0] = 1.0
            else:
                v[2] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_spore_embed)
    pipe = AHSRAGPipeline.open_or_create(tmp_path / "spore_rollback_store", embedder=emb)
    c_sp = pipe.ingest_document("spore_doc", "spore_doc archive note.", initial_energy=0.85)[0]
    pipe.swarm._sporulate_cell(c_sp)
    assert pipe.store is not None
    pipe.store.save(pipe.swarm)

    with monkeypatch.context() as mp:
        mp.setattr(
            pipe.generator,
            "generate",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("HTTP 503")),
        )
        # 2a. Low-confidence query raises from generator, spore MUST remain SPORE
        with pytest.raises(RuntimeError, match="HTTP 503"):
            pipe.ask("spore_weak question", min_confidence=0.75)
        assert pipe.swarm.cells["spore_doc::c0"].state == CellState.SPORE
        assert pipe.swarm.cells["spore_doc::c0"].energy == 0.0
        assert "spore_doc::c0" in pipe.swarm._spore_index
        assert "spore_doc::c0" not in pipe.swarm._active_index
        verify_tla_safety_invariants(pipe.swarm)

        # 2b. Normal-confidence query raises from generator, transiently germinated spore MUST revert to SPORE
        with pytest.raises(RuntimeError, match="HTTP 503"):
            pipe.ask("spore_strong question", min_confidence=0.75)
        assert pipe.swarm.cells["spore_doc::c0"].state == CellState.SPORE
        assert pipe.swarm.cells["spore_doc::c0"].energy == 0.0
        assert "spore_doc::c0" in pipe.swarm._spore_index
        assert "spore_doc::c0" not in pipe.swarm._active_index
        verify_tla_safety_invariants(pipe.swarm)

    # 3. Midnight-DST fold=1 continuity across fall-back & spring-forward days (audit finding #3)
    cairo_tz = _resolve_timezone("Africa/Cairo")
    _, _, _, end_cairo_prev = _parse_temporal_bounds("2026-10-29", "2026-10-29", tz="Africa/Cairo")
    _, _, start_cairo_next, _ = _parse_temporal_bounds("2026-10-30", "2026-10-30", tz="Africa/Cairo")
    assert end_cairo_prev is not None and start_cairo_next is not None
    assert start_cairo_next - end_cairo_prev == timedelta(microseconds=1)
    assert _parse_iso_timestamp("2026-10-29", end_of_day=True, default_tz=cairo_tz) == end_cairo_prev

    nuuk_tz = _resolve_timezone("America/Nuuk")
    _, _, _, end_nuuk_prev = _parse_temporal_bounds("2026-03-28", "2026-03-28", tz="America/Nuuk")
    _, _, start_nuuk_next, _ = _parse_temporal_bounds("2026-03-29", "2026-03-29", tz="America/Nuuk")
    assert end_nuuk_prev is not None and start_nuuk_next is not None
    assert start_nuuk_next - end_nuuk_prev == timedelta(microseconds=1)
    assert _parse_iso_timestamp("2026-03-28", end_of_day=True, default_tz=nuuk_tz) == end_nuuk_prev

    # 4. Exact normalized duplicate at warn_similar_threshold=1.0 even when float32 self-dot < 1.0 (audit finding #4)
    # Build three orthogonal vectors whose float32 unit self-dot is strictly < 1.0 (3 ones / sqrt(3))
    sub_a = np.zeros(16, dtype=np.float32)
    sub_a[:3] = 1.0
    sub_a = (sub_a / np.linalg.norm(sub_a)).astype(np.float32)
    sub_b = np.zeros(16, dtype=np.float32)
    sub_b[3:6] = 1.0
    sub_b = (sub_b / np.linalg.norm(sub_b)).astype(np.float32)
    sub_c = np.zeros(16, dtype=np.float32)
    sub_c[6:9] = 1.0
    sub_c = (sub_c / np.linalg.norm(sub_c)).astype(np.float32)
    assert float(np.dot(sub_a, sub_a)) < 1.0
    assert float(np.dot(sub_b, sub_b)) < 1.0
    assert float(np.dot(sub_c, sub_c)) < 1.0

    def _sub_unit_embed(texts: list[str]) -> np.ndarray:
        return np.vstack(
            [sub_b.copy() if "Brand new" in t else (sub_c.copy() if "Solo clone" in t else sub_a.copy()) for t in texts]
        )

    mem_exact = LivingMemory.open(tmp_path / "exact_warn_store", embedder=CallbackEmbedder(dim=16, fn=_sub_unit_embed))
    mem_exact.remember("Exact   policy   fact", memory_id="ex_1")
    mem_exact.remember("Exact policy fact", memory_id="ex_2", warn_similar_threshold=1.0)
    assert len(mem_exact.last_remember_similar_memories) == 1
    assert mem_exact.last_remember_similar_memories[0]["memory_id"] == "ex_1"
    assert mem_exact.last_remember_similar_memories[0]["similarity"] == 1.0

    # Also verify intra-batch (3 identical items) & multi-origin store exact duplicates at warn_similar_threshold=1.0
    # (force row-sliced _avoid_blas_threads=True too so float32 dot stays < 1.0 without BLAS FMA)
    mem_exact.swarm._avoid_blas_threads = True
    b_ids = mem_exact.remember_many(
        ["Brand new  item", "Brand new item", "Brand new item", "Exact policy fact"],
        warn_similar_threshold=1.0,
    )
    md = mem_exact.last_remember_many_details
    assert md[0]["similar_memories"] == []
    assert len(md[1]["similar_memories"]) == 1
    assert md[1]["similar_memories"][0]["memory_id"] == b_ids[0]
    assert md[1]["similar_memories"][0]["intra_batch"] is True
    assert md[1]["similar_memories"][0]["similarity"] == 1.0
    # 3rd identical intra-batch item reports BOTH earlier intra-batch origins
    assert {h["memory_id"] for h in md[2]["similar_memories"]} == {b_ids[0], b_ids[1]}
    assert all(h["intra_batch"] is True and h["similarity"] == 1.0 for h in md[2]["similar_memories"])
    # Store exact match reports BOTH ex_1 and ex_2 (not truncated to first bucket entry!)
    assert {h["memory_id"] for h in md[3]["similar_memories"]} == {"ex_1", "ex_2"}
    assert all(h["similarity"] == 1.0 for h in md[3]["similar_memories"])

    # Swap-removed `#clone1` ahead of canonical `solo_1` in `_active_cells` still selects canonical `solo_1`
    mem_exact.remember("Solo clone policy fact", memory_id="solo_1")
    solo_orig = mem_exact.swarm.cells["solo_1"]
    solo_clone = KnowledgeCell(
        cell_id="solo_1#clone1",
        content=solo_orig.content,
        core_vec=solo_orig.core_vec.copy(),
        origin_id="solo_1",
        generation=1,
        energy=0.8,
        state=CellState.ACTIVE,
        created_at=solo_orig.created_at,
    )
    mem_exact.swarm.cells[solo_clone.cell_id] = solo_clone
    mem_exact.swarm._cache_dirty = True
    mem_exact.swarm._ensure_cache()
    # Explicitly move `solo_1#clone1` ahead of `solo_1` in `_active_cells` (simulating `_soa_remove_active` swap)
    i_orig = next(i for i, c in enumerate(mem_exact.swarm._active_cells) if c.cell_id == "solo_1")
    i_clone = next(i for i, c in enumerate(mem_exact.swarm._active_cells) if c.cell_id == "solo_1#clone1")
    mem_exact.swarm._active_cells[i_orig], mem_exact.swarm._active_cells[i_clone] = (
        mem_exact.swarm._active_cells[i_clone],
        mem_exact.swarm._active_cells[i_orig],
    )
    mem_exact.swarm._active_cores[[i_orig, i_clone]] = mem_exact.swarm._active_cores[[i_clone, i_orig]]
    # Both dedupe_threshold=1.0 and warn_similar_threshold=1.0 must resolve canonical `solo_1` (not `solo_1#clone1`)
    assert mem_exact.remember("Solo clone policy fact", dedupe_threshold=1.0) == "solo_1"
    mem_exact.remember("Solo clone policy fact", memory_id="solo_2", warn_similar_threshold=1.0)
    warn_ids = [h["memory_id"] for h in mem_exact.last_remember_similar_memories]
    assert warn_ids == ["solo_1"]

    # Real LocalHashingEmbedder(dim=256) smoke check at warn_similar_threshold=1.0
    mem_local = LivingMemory.open(tmp_path / "exact_local_store", embedder="local", dim=256)
    for idx, tok in enumerate(("alpha", "bravo", "charlie", "delta", "echo")):
        s = f"Micron HBM3E guidance revision sample {tok} with telemetry."
        mem_local.remember(s, memory_id=f"loc_{idx}")
        mem_local.remember(s, memory_id=f"loc_{idx}_dup", warn_similar_threshold=1.0)
        assert any(
            h["memory_id"] == f"loc_{idx}" and h["similarity"] == 1.0 for h in mem_local.last_remember_similar_memories
        )

    # 5. MCP `remember` independent `warn_similar_include_retired` (audit finding #5)
    def _mcp_ret_embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            if "ret_base" in t:
                v[0] = 1.0
            elif "ret_para" in t:
                v[0] = 0.85
                v[1] = float(np.sqrt(1.0 - 0.85**2))
            else:
                v[2] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    mem_mcp = LivingMemory.open(tmp_path / "mcp_ret_store", embedder=CallbackEmbedder(dim=8, fn=_mcp_ret_embed))
    mem_mcp.remember("ret_base archived decision", memory_id="mem_ret")
    mem_mcp.retire("mem_ret")
    server = AHSMCPServer(mem_mcp)

    # Requires warn_similar_threshold
    assert _call_mcp(server, "remember", {"content": "ret_para x", "warn_similar_include_retired": True})["isError"] is True
    # Mutually exclusive with supersede_id / supersede_ids
    assert (
        _call_mcp(
            server,
            "remember",
            {"content": "ret_para x", "supersede_id": "mem_ret", "warn_similar_threshold": 0.78, "warn_similar_include_retired": True},
        )["isError"]
        is True
    )
    assert (
        _call_mcp(
            server,
            "remember",
            {"content": "ret_para x", "supersede_ids": ["mem_ret"], "warn_similar_threshold": 0.78, "warn_similar_include_retired": True},
        )["isError"]
        is True
    )
    # Decoupled from dedupe_include_retired: dedupe_include_retired=True does NOT leak retired spores into similar_memories
    r_decoupled = _call_mcp(
        server,
        "remember",
        {
            "content": "ret_para one",
            "memory_id": "rp_decoupled",
            "dedupe_threshold": 0.95,
            "dedupe_include_retired": True,
            "warn_similar_threshold": 0.78,
        },
    )
    assert r_decoupled.get("isError") is not True
    assert r_decoupled["structuredContent"]["similar_memories"] == []
    # Standalone warn_similar_include_retired=True (no dedupe_threshold) surfaces retired spore!
    r_with_ret = _call_mcp(
        server,
        "remember",
        {
            "content": "ret_para two",
            "memory_id": "rp_with_ret",
            "warn_similar_threshold": 0.78,
            "warn_similar_include_retired": True,
        },
    )
    assert r_with_ret.get("isError") is not True
    assert any(
        s["memory_id"] == "mem_ret" and s["lifecycle"] == "quarantined"
        for s in r_with_ret["structuredContent"]["similar_memories"]
    )
