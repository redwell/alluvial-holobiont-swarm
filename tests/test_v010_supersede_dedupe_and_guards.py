"""Tests for v0.10.0 input/punctuation guards, created_at metadata, supersede, dedupe, and stat cache."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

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


def test_input_type_errors_and_punctuation_symbol_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mem = LivingMemory()
    mem.remember("Antigravity v2.43 released on 2026-12-25.", memory_id="ag_v243")

    # Non-string inputs MUST raise TypeError (never AttributeError)
    with pytest.raises(TypeError, match="must be a str"):
        mem.remember(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str"):
        mem.remember(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str"):
        mem.recall(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str"):
        mem.recall(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str"):
        mem.remember_many([123])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be a str"):
        mem.remember_many([("id_bad", None)])  # type: ignore[list-item]

    # Punctuation / emoji-only memories are rejected (prevents neural hub attractors)
    for junk in ("!!!", "... --- ???", "😀🔥🚀"):
        with pytest.raises(ValueError, match="letter or digit"):
            mem.remember(junk)

    # Punctuation / emoji-only queries return empty RecallResult with zero hits and recall_id=None
    for junk_q in ("???", "😀", "   ", "!!!"):
        res = mem.recall(junk_q, top_k=3)
        assert len(res) == 0
        assert res.recall_id is None

    # CLI rejects punctuation-only memory BEFORE loading embedder
    monkeypatch.setenv("AHS_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import ahs.cli as cli_mod

    monkeypatch.setattr(cli_mod, "resolve_embedder", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should fail pre-embedder")))
    assert cli_main(["remember", "!!! ???", "--store", str(tmp_path / "s")]) == 1
    assert "letter or digit" in capsys.readouterr().err


def test_created_at_metadata_persistence_and_legacy_snapshot_compat(tmp_path: Path) -> None:
    store_dir = tmp_path / "ts_store"
    emb = LocalHashingEmbedder(dim=64)

    mem = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    m_auto = mem.remember("Lean proof verification status update.")
    m_explicit = mem.remember(
        "Antigravity v2.43 released with faster indexing.",
        memory_id="ag_v243",
        created_at="2026-12-25T09:00:00Z",
    )
    assert mem.swarm.cells[m_auto].created_at is not None and mem.swarm.cells[m_auto].created_at.endswith("Z")
    assert mem.swarm.cells[m_explicit].created_at == "2026-12-25T09:00:00Z"

    # Reload preserves created_at in cells, MemoryHit, and list_memories
    reloaded = LivingMemory.load(store_dir, embedder=emb)
    assert reloaded.swarm.cells["ag_v243"].created_at == "2026-12-25T09:00:00Z"
    hits = reloaded.recall("Antigravity v2.43 released", top_k=2, read_only=True)
    hit_map = {h.memory_id: h.created_at for h in hits}
    assert hit_map["ag_v243"] == "2026-12-25T09:00:00Z"
    listed = {r["memory_id"]: r["created_at"] for r in reloaded.list_memories()}
    assert listed["ag_v243"] == "2026-12-25T09:00:00Z"

    # Invalid created_at rejected
    with pytest.raises(ValueError, match="created_at"):
        reloaded.remember("Valid text", created_at="bad\x00ts")
    with pytest.raises(TypeError, match="created_at"):
        reloaded.remember("Valid text", created_at=12345)  # type: ignore[arg-type]

    # Legacy snapshot without `created_at` loads cleanly as None
    store = SwarmSnapshotStore(store_dir)
    raw = json.loads(store.state_meta_path.read_text(encoding="utf-8"))
    for c in raw["cells"]:
        c.pop("created_at", None)
    store.state_meta_path.write_text(json.dumps(raw), encoding="utf-8")
    legacy = LivingMemory.load(store_dir, embedder=emb)
    assert legacy.swarm.cells["ag_v243"].created_at is None


def test_supersede_atomic_replacement_cli_and_tla_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    store_dir = tmp_path / "sup_store"
    assert cli_main(["remember", "Antigravity v2.40 released Dec 10.", "--id", "ag_v240", "--created-at", "2026-12-10", "--store", str(store_dir)]) == 0
    assert cli_main(["remember", "Related companion memory.", "--id", "comp_1", "--store", str(store_dir)]) == 0
    capsys.readouterr()

    # Attach an incoming tube to ag_v240 to verify supersede purges dangling tubes
    m_prep = LivingMemory.load(store_dir)
    m_prep.swarm.cells["comp_1"].tubes["ag_v240"] = 0.5
    m_prep.save()

    # Supersede ag_v240 -> ag_v243 in one atomic CLI command
    assert (
        cli_main(
            [
                "supersede",
                "ag_v240",
                "Antigravity v2.43 released Dec 25 with major speedups.",
                "--id",
                "ag_v243",
                "--created-at",
                "2026-12-25",
                "--store",
                str(store_dir),
                "--json",
            ]
        )
        == 0
    )
    sup_out = json.loads(capsys.readouterr().out)
    assert sup_out["superseded_id"] == "ag_v240"
    assert sup_out["memory_id"] == "ag_v243"
    assert sup_out["created_at"] == "2026-12-25"
    assert sup_out["quarantined_old"] is True
    assert sup_out["status"]["quarantined_spores"] == 1

    # Recall immediately returns v2.43 (not quarantined v2.40!)
    assert cli_main(["recall", "Antigravity latest version", "--top-k", "2", "--read-only", "--store", str(store_dir), "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["memories"][0]["memory_id"] == "ag_v243"
    assert rec["memories"][0]["created_at"] == "2026-12-25"
    assert "ag_v240" not in [m["memory_id"] for m in rec["memories"]]

    # Unknown old_id or same ID rejected cleanly without creating orphan cells
    assert cli_main(["supersede", "no_such_id", "New text.", "--store", str(store_dir)]) == 1
    assert cli_main(["supersede", "ag_v243", "New text.", "--id", "ag_v243", "--store", str(store_dir)]) == 1
    capsys.readouterr()

    # Verify TLA+ safety invariants (including incoming tube purge!)
    final_mem = LivingMemory.load(store_dir)
    assert "ag_v240" not in final_mem.swarm.cells["comp_1"].tubes
    assert final_mem.swarm.cells["ag_v240"].state == CellState.SPORE
    assert final_mem.swarm.cells["ag_v240"].rejection_count >= 3
    verify_tla_safety_invariants(final_mem.swarm)


def test_dedupe_single_batch_cli_and_mcp_remember_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    store_dir = tmp_path / "dedupe_store"

    # CLI single remember --dedupe
    assert cli_main(["remember", "S.6088 becomes law January 1 2027.", "--id", "mem_s6088", "--store", str(store_dir), "--json"]) == 0
    r1 = json.loads(capsys.readouterr().out)
    assert r1["deduplicated"] is False

    # Exact (whitespace-normalized) duplicate returns existing ID without creating a 2nd cell
    assert cli_main(["remember", "S.6088   becomes law January 1 2027.", "--dedupe", "--store", str(store_dir), "--json"]) == 0
    r2 = json.loads(capsys.readouterr().out)
    assert r2["memory_id"] == "mem_s6088"
    assert r2["deduplicated"] is True
    assert r2["status"]["unique_origins"] == 1

    # Batch --lines --dedupe deduplicates both against store AND within the same batch
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            "S.6088 becomes law January 1 2027.\n"
            "Micron HBM3E sold out through 2026.\n"
            "Micron HBM3E sold out through 2026.\n"
        ),
    )
    assert cli_main(["remember", "--lines", "-", "--dedupe", "--store", str(store_dir), "--json"]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["count"] == 3
    assert b_out["deduplicated_count"] == 2
    assert b_out["status"]["unique_origins"] == 2
    assert b_out["memory_ids"][0] == "mem_s6088"
    assert b_out["memory_ids"][1] == b_out["memory_ids"][2]

    # Conflicting --dedupe + --dedupe-threshold rejected
    assert cli_main(["remember", "Text", "--dedupe", "--dedupe-threshold", "0.9", "--store", str(store_dir)]) == 1
    capsys.readouterr()

    # Retired/quarantined memory does NOT block re-adding via --dedupe
    assert cli_main(["retire", "mem_s6088", "--store", str(store_dir)]) == 0
    capsys.readouterr()
    assert cli_main(["remember", "S.6088 becomes law January 1 2027.", "--dedupe", "--store", str(store_dir), "--json"]) == 0
    r3 = json.loads(capsys.readouterr().out)
    assert r3["deduplicated"] is False
    assert r3["memory_id"] != "mem_s6088"

    # MCP remember supports created_at, dedupe_threshold, and supersede_id
    mcp_store = tmp_path / "mcp_v010"
    srv = AHSMCPServer(LivingMemory.open(mcp_store, auto_save=True))
    m_res = _mcp_call(srv, "remember", {"content": "Rule v1: use SHA-1.", "memory_id": "rule_v1", "created_at": "2026-01-01"})
    assert m_res["isError"] is False
    assert _mcp_payload(m_res)["created_at"] == "2026-01-01"

    m_dup = _mcp_call(srv, "remember", {"content": "Rule v1: use SHA-1.", "dedupe_threshold": 0.95})
    assert m_dup["isError"] is False
    assert _mcp_payload(m_dup)["memory_id"] == "rule_v1"
    assert _mcp_payload(m_dup)["deduplicated"] is True

    # Cannot combine supersede_id + dedupe_threshold
    assert _mcp_call(srv, "remember", {"content": "Rule v2: use SHA-256.", "supersede_id": "rule_v1", "dedupe_threshold": 0.95})["isError"] is True

    m_sup = _mcp_call(
        srv,
        "remember",
        {
            "content": "Rule v2: use SHA-256 everywhere.",
            "memory_id": "rule_v2",
            "supersede_id": "rule_v1",
            "created_at": "2026-12-31",
        },
    )
    assert m_sup["isError"] is False
    sup_p = _mcp_payload(m_sup)
    assert sup_p["superseded_id"] == "rule_v1" and sup_p["memory_id"] == "rule_v2"
    assert sup_p["status"]["quarantined_spores"] == 1

    rec = _mcp_payload(_mcp_call(srv, "recall", {"query": "SHA-256 rule", "top_k": 2, "read_only": True}))
    assert rec["memories"][0]["memory_id"] == "rule_v2"
    assert rec["memories"][0]["created_at"] == "2026-12-31"


def test_storage_state_header_stat_cache_still_detects_external_writer(tmp_path: Path) -> None:
    store_dir = tmp_path / "stat_cache_store"
    emb = LocalHashingEmbedder(dim=64)

    m1 = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    m1.remember("Initial fact alpha.", memory_id="alpha")
    assert len(m1.recall("alpha", top_k=1, read_only=True)) == 1

    # External writer mutates the store (new inode via atomic os.replace)
    m2 = LivingMemory.open(store_dir, embedder=emb, auto_save=True)
    m2.remember("External fact beta.", memory_id="beta")

    # m1's stat cache MUST miss and reload beta immediately!
    st = m1.status()
    assert st["unique_origins"] == 2
    assert "beta" in m1.swarm.cells


def test_v010_audit_fixes_c1_controls_dedupe_vectors_single_char_and_supersede_clones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import numpy as np
    from ahs import AlluvialHolobiontSwarm, CallbackEmbedder

    # M1: C1 control chars (0x80-0x9F) rejected in created_at and memory_id; sanitized on load
    mem = LivingMemory()
    with pytest.raises(ValueError, match="control"):
        mem.remember("Valid text", created_at="\x9b31mFAKE\x9b0m")
    with pytest.raises(ValueError, match="control"):
        mem.remember("Valid text", memory_id="id\x9bbad")

    # M4: Single-char distinct facts ("1" vs "2" vs "漢") MUST NOT collapse to cos=1.0 under dedupe
    m_sc = LivingMemory()
    id_1 = m_sc.remember("1", dedupe_threshold=0.95)
    id_2 = m_sc.remember("2", dedupe_threshold=0.95)
    id_kanji = m_sc.remember("漢", dedupe_threshold=0.95)
    assert len({id_1, id_2, id_kanji}) == 3

    # M3: Unnormalized, Inf, and mismatched-dim vectors handled safely in dedupe
    bad_vecs: list[object] = [[1.0, 0.0, 0.0, 0.0]]
    emb_custom = CallbackEmbedder(dim=4, fn=lambda ts: bad_vecs[: len(ts)])
    m_vec = LivingMemory(embedder=emb_custom)
    m_vec.remember("Origin alpha fact.", memory_id="alpha")
    # Unnormalized [2, 10, 0, 0] has true cos = 0.196 (must NOT false-dedupe!)
    bad_vecs[:] = [[2.0, 10.0, 0.0, 0.0]]
    id_beta = m_vec.remember("Unrelated beta fact.", dedupe_threshold=0.95)
    assert id_beta != "alpha" and m_vec.last_remember_deduplicated is False
    # Non-finite vector rejected cleanly
    bad_vecs[:] = [[float("inf"), 0.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="non-finite"):
        m_vec.remember("Inf vector fact.", dedupe_threshold=0.95)

    # M10: Explicit memory_id colliding with another existing ID raises ValueError even when content matches
    bad_vecs[:] = [[1.0, 0.0, 0.0, 0.0]]
    m_vec.retire(id_beta)
    with pytest.raises(ValueError, match="already exists"):
        m_vec.remember("Origin alpha fact.", memory_id=id_beta, dedupe_threshold=0.95)

    # M7 & M8: supersede rejects already-SPORE old_id by default, and retires active speciated sibling clones!
    sw = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.05,
        germination_threshold=0.10,
        enable_speciation=True,
        split_strain_threshold=0.01,
        split_energy_threshold=0.5,
        max_energy=2.5,
    )
    m_sup = LivingMemory(embedder=LocalHashingEmbedder(dim=32), swarm=sw)
    m_sup.remember("Original spec v1 content.", memory_id="spec_v1", initial_energy=1.8)
    parent = m_sup.swarm.cells["spec_v1"]
    dipole = np.zeros(32, dtype=np.float32)
    dipole[0] = 1.0
    parent.shear_strain = 1.0
    parent.strain_dipole = dipole
    clone = m_sup.swarm._maybe_speciate(parent)
    assert clone is not None and clone.state == CellState.ACTIVE

    sup_res = m_sup.supersede("spec_v1", "Updated spec v2 content.", new_memory_id="spec_v2")
    assert set(sup_res["retired_ids"]) == {"spec_v1", clone.cell_id}
    assert m_sup.swarm.cells["spec_v1"].state == CellState.SPORE
    assert m_sup.swarm.cells[clone.cell_id].state == CellState.SPORE
    assert m_sup.swarm.cells["spec_v2"].state == CellState.ACTIVE
    verify_tla_safety_invariants(m_sup.swarm)

    # Repeated supersede on already-SPORE spec_v1 raises ValueError unless allow_retired_old=True
    with pytest.raises(ValueError, match="already retired"):
        m_sup.supersede("spec_v1", "Duplicate competing revision.")
    m_sup.supersede("spec_v1", "Explicit override revision.", allow_retired_old=True)

    # Low #4: Empty recall result feedback does NOT write disk or bump state_rev
    s_empty = tmp_path / "empty_fb"
    m_emp = LivingMemory.open(s_empty, embedder=LocalHashingEmbedder(dim=32), auto_save=True)
    m_emp.remember("Normal fact.", memory_id="nf1")
    rev_before = m_emp._store_rev
    empty_res = m_emp.recall("???", top_k=2)
    assert m_emp.feedback(empty_res, []) == {}
    assert m_emp._store_rev == rev_before

    # Low #1: CLI punctuation-only recall returns empty BEFORE loading embedder
    monkeypatch.setenv("AHS_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import ahs.cli as cli_mod

    monkeypatch.setattr(cli_mod, "resolve_embedder", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not load embedder")))
    assert cli_main(["recall", "???", "--store", str(s_empty), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0

    # M5: Vault rollback on _save_state_only_unlocked failure does NOT burn explicit memory_id!
    s_rb = tmp_path / "vault_rb_store"
    m_rb = LivingMemory.open(s_rb, embedder=LocalHashingEmbedder(dim=32), auto_save=True)
    m_rb.remember("Base fact.", memory_id="base_1")
    assert isinstance(m_rb.store, SwarmSnapshotStore)
    orig_save_state = m_rb.store._save_state_only_unlocked
    monkeypatch.setattr(m_rb.store, "_save_state_only_unlocked", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ENOSPC")))
    with pytest.raises(OSError, match="ENOSPC"):
        m_rb.remember("Will fail on state save.", memory_id="retryable_id")
    monkeypatch.setattr(m_rb.store, "_save_state_only_unlocked", orig_save_state)
    # Retrying with the EXACT same explicit memory_id MUST succeed after disk recovers!
    assert m_rb.remember("Succeeded after recovery.", memory_id="retryable_id") == "retryable_id"
    assert LivingMemory.load(s_rb, embedder=LocalHashingEmbedder(dim=32)).swarm.cells["retryable_id"].content == "Succeeded after recovery."


def test_v0101_nul_rejection_strict_iso_dates_dedupe_retired_and_list_date_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("AHS_STORE", "AHS_PROVIDER", "AHS_EMBED_MODEL", "AHS_EMBED_URL", "AHS_MODE", "AHS_DIM"):
        monkeypatch.delenv(var, raising=False)

    mem = LivingMemory()

    # 1. NUL byte in content MUST be rejected across remember, remember_many, supersede, and CLI
    with pytest.raises(ValueError, match="null"):
        mem.remember("hello\x00world")
    with pytest.raises(ValueError, match="null"):
        mem.remember_many(["ok text", "bad\x00text"])
    mem.remember("Initial valid text.", memory_id="v1")
    with pytest.raises(ValueError, match="null"):
        mem.supersede("v1", "updated\x00text")

    # 2. Strict ISO-8601 validation for created_at
    for bad_ts in ("2026-13-45", "not-a-date", "2026-02-30", "20261231", "2026/12/31"):
        with pytest.raises(ValueError, match="ISO-8601"):
            mem.remember("Valid text", created_at=bad_ts)
    for good_ts in ("2026-12-20", "2026-12-25T09:00:00Z", "2026-12-31T18:00:00+09:00"):
        mid = mem.remember(f"Entry at {good_ts}", created_at=good_ts)
        assert mem.swarm.cells[mid].created_at == good_ts

    # 3. dedupe_include_retired prevents superseded old article from resurrecting on re-ingest
    store_dir = tmp_path / "v0101_store"
    assert cli_main(["remember", "GLN Lean proof stalled at lemma 4.", "--id", "gln_old", "--created-at", "2026-12-20", "--store", str(store_dir)]) == 0
    assert cli_main(["supersede", "gln_old", "GLN Lean proof completed all lemmas.", "--id", "gln_new", "--created-at", "2026-12-31", "--store", str(store_dir)]) == 0
    capsys.readouterr()

    # Re-ingesting old article with --dedupe-include-retired MUST NOT resurrect it!
    assert (
        cli_main(
            [
                "remember",
                "GLN Lean proof stalled at lemma 4.",
                "--dedupe-include-retired",
                "--store",
                str(store_dir),
                "--json",
            ]
        )
        == 0
    )
    re_out = json.loads(capsys.readouterr().out)
    assert re_out["deduplicated"] is True
    assert re_out["memory_id"] == "gln_old"
    assert re_out["status"]["active_cells"] == 1
    assert re_out["status"]["quarantined_spores"] == 1

    # Also verify MCP remember with dedupe_include_retired + NUL rejection
    srv = AHSMCPServer(LivingMemory.open(store_dir, auto_save=True))
    assert _mcp_call(srv, "remember", {"content": "bad\x00nul"})["isError"] is True
    assert _mcp_call(srv, "remember", {"content": "ok", "dedupe_include_retired": True})["isError"] is True  # missing threshold
    mcp_re = _mcp_call(
        srv,
        "remember",
        {
            "content": "GLN Lean proof stalled at lemma 4.",
            "dedupe_threshold": 0.95,
            "dedupe_include_retired": True,
        },
    )
    assert mcp_re["isError"] is False and _mcp_payload(mcp_re)["deduplicated"] is True
    assert _mcp_payload(mcp_re)["memory_id"] == "gln_old"

    # 4. list_memories / `ahs list --since ... --until ...` date range filtering
    assert cli_main(["list", "--since", "2026-12-25", "--store", str(store_dir), "--json"]) == 0
    since_out = json.loads(capsys.readouterr().out)
    assert [m["memory_id"] for m in since_out["memories"]] == ["gln_new"]

    assert cli_main(["list", "--until", "2026-12-25", "--store", str(store_dir), "--json"]) == 0
    until_out = json.loads(capsys.readouterr().out)
    assert [m["memory_id"] for m in until_out["memories"]] == ["gln_old"]

    # Invalid range (since > until) or bad date returns exit 1
    assert cli_main(["list", "--since", "2026-12-31", "--until", "2026-12-01", "--store", str(store_dir)]) == 1
    assert cli_main(["list", "--since", "2026-13-45", "--store", str(store_dir)]) == 1
    capsys.readouterr()



