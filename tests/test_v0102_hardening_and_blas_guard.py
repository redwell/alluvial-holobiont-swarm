"""Tests for v0.10.2 hardening: NUL query rejection, strict ISO-8601 bounds, parity, rollback & BLAS guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from ahs import (
    AHSMCPServer,
    AHSRAGPipeline,
    AlluvialHolobiontSwarm,
    CellState,
    FastEmbedEmbedder,
    LivingMemory,
    LocalHashingEmbedder,
    SentenceTransformerEmbedder,
)
from ahs import cli as ahs_cli
from ahs.models import KnowledgeCell
from ahs.presets import has_inprocess_threadpool
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants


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
    return resp["result"]


def test_v0102_nul_query_rejected_across_all_surfaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=64, auto_save=True)
    mem.remember("constantterm/gln Lean証明 続報", memory_id="doc_1")

    nul_queries = ("abc\x00def", "\x00税法", "税法\x00", "\x00", "   \x00   ")
    for q in nul_queries:
        for ro in (True, False):
            with pytest.raises(ValueError, match="null bytes"):
                mem.recall(q, top_k=3, read_only=ro)
    assert mem.pending_trace_count() == 0

    # Embedder.embed_query & AHSRAGPipeline.ask also reject NUL bytes
    emb = LocalHashingEmbedder(dim=64)
    with pytest.raises(ValueError, match="null bytes"):
        emb.embed_query("foo\x00bar")
    pipe = AHSRAGPipeline(embedder=emb)
    with pytest.raises(ValueError, match="null bytes"):
        pipe.ask("foo\x00bar")

    # CLI recall & ask reject NUL BEFORE loading the embedder
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_build_embedder must not be called on NUL query")

    monkeypatch.setattr(ahs_cli, "_build_embedder", _boom)
    for q in ("\x00", "abc\x00def"):
        rc = ahs_cli.main(["recall", q, "--store", str(store_dir), "--provider", "local"])
        assert rc == 1
        assert "null bytes" in capsys.readouterr().err.lower()

    rc_ask = ahs_cli.main(["ask", "foo\x00bar", "--store", str(store_dir), "--provider", "local"])
    assert rc_ask == 1
    assert "null bytes" in capsys.readouterr().err.lower()

    # MCP recall rejects both bare "\x00" and embedded "\x00"
    server = AHSMCPServer(mem)
    for q in ("\x00", "abc\x00def"):
        res = _call_mcp(server, "recall", {"query": q})
        assert res.get("isError") is True
        assert "null bytes" in res["content"][0]["text"].lower()


def test_v0102_iso8601_strict_offsets_overflow_and_field_names(tmp_path: Path) -> None:
    mem = LivingMemory(embedder="local", dim=32, auto_save=False)
    mem.remember("Baseline fact for supersede test.", memory_id="base_1", created_at="2026-12-30")

    bad_timestamps = (
        "2026-12-31T08:00:00+09:99",
        "2026-12-31T08:00:00+24:00",
        "2026-12-31T08:00:00-23:60",
        "2026-12-31T24:00:00Z",
        "2026-12-31T08:60:00Z",
        "2026-12-31T08:00:60Z",
        "0001-01-01T00:00:00+09:00",
        "9999-12-31T23:59:59-05:00",
    )
    for ts in bad_timestamps:
        with pytest.raises(ValueError):
            mem.remember("Date test memory.", created_at=ts)
        with pytest.raises(ValueError):
            mem.remember_many(["Date batch memory."], created_at=ts)
        with pytest.raises(ValueError):
            mem.supersede("base_1", "Updated date test memory.", created_at=ts)
        with pytest.raises(ValueError):
            mem.list_memories(since=ts)
        with pytest.raises(ValueError):
            mem.list_memories(until=ts)

    # Error messages on list_memories name `since` / `until`, not `created_at`
    with pytest.raises(ValueError, match="since") as exc_since:
        mem.list_memories(since="not-a-date")
    assert "created_at" not in str(exc_since.value)

    with pytest.raises(TypeError, match="until") as exc_until:
        mem.list_memories(until=123)  # type: ignore[arg-type]
    assert "created_at" not in str(exc_until.value)

    # Valid extreme dates and offset formats succeed
    valid_timestamps = (
        "0001-01-01",
        "9999-12-31",
        "2026-12-31T08:00:00+0900",
        "2026-12-31T08:00:00+09:30",
        "2026-12-31T08:00:00-05:00",
        "2026-12-31T08:00:00.123456Z",
    )
    for idx, ts in enumerate(valid_timestamps):
        mid = mem.remember(f"Valid date entry number {idx}.", created_at=ts)
        assert mem.swarm.cells[mid].created_at == ts

    # Corrupted legacy snapshot cell with overflowing UTC conversion is skipped cleanly
    mem.swarm.cells["base_1"].created_at = "0001-01-01T00:00:00+09:00"
    rows = mem.list_memories(since="2026-01-01", until="2026-12-31")
    assert "base_1" not in {r["memory_id"] for r in rows}


def test_v0102_initial_energy_clone_guard_and_supersede_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir = tmp_path / "energy_store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=32, auto_save=True)

    # initial_energy bounds match storage rounding precision (1e-5 .. max_energy)
    with pytest.raises(ValueError, match="initial_energy"):
        mem.remember("Too low energy fact.", initial_energy=1e-9)
    with pytest.raises(ValueError, match="initial_energy"):
        mem.remember("Too high energy fact.", initial_energy=99.0)
    with pytest.raises(ValueError, match="initial_energy"):
        mem.remember_many(["Too low batch fact."], initial_energy=1e-9)
    with pytest.raises(ValueError, match="initial_energy"):
        mem.remember_many(["Too high batch fact."], initial_energy=99.0)

    # 1e-5 survives save -> load remaining ACTIVE
    low_id = mem.remember("Minimum viable energy fact.", memory_id="min_e", initial_energy=1e-5)
    reloaded = LivingMemory.load(store_dir, embedder="local", dim=32)
    assert reloaded.swarm.cells[low_id].state == CellState.ACTIVE
    assert reloaded.swarm.cells[low_id].energy >= 1e-5

    # Reserved #clone delimiter blocked on new origin creation in Python API
    with pytest.raises(ValueError, match="#clone"):
        mem.remember("Forbidden clone ID.", memory_id="foo#clone1")
    with pytest.raises(ValueError, match="#clone"):
        mem.remember_many([("foo#clone1", "Forbidden batch clone ID.")])
    with pytest.raises(ValueError, match="#clone"):
        mem.supersede("min_e", "Replacement with forbidden ID.", new_memory_id="foo#clone1")

    # Existing speciated clone can still be retired and revived while preserving TLA+ invariants
    orig_cell = mem.swarm.cells["min_e"]
    clone = KnowledgeCell(
        cell_id="min_e#clone1",
        content=orig_cell.content,
        core_vec=orig_cell.core_vec.copy(),
        origin_id="min_e",
        generation=1,
        energy=0.7,
        state=CellState.ACTIVE,
    )
    mem.swarm.cells[clone.cell_id] = clone
    mem.swarm._cache_dirty = True
    mem.save()

    mem.retire("min_e#clone1")
    assert mem.swarm.cells["min_e#clone1"].state == CellState.SPORE
    verify_tla_safety_invariants(mem.swarm)
    mem.revive("min_e#clone1")
    assert mem.swarm.cells["min_e#clone1"].state == CellState.ACTIVE
    verify_tla_safety_invariants(mem.swarm)

    # supersede() rolls back in-memory mutations (including incoming tubes) when initial store creation fails
    fresh_store = tmp_path / "enospc_store"
    mem2 = LivingMemory(embedder="local", dim=32, store=fresh_store, auto_save=True)
    mem2.remember("Old active fact for rollback.", memory_id="old_a", initial_energy=1.2, auto_save=False)
    mem2.remember("Peer fact linking to old_a.", memory_id="peer_b", initial_energy=1.1, auto_save=False)
    mem2.swarm.cells["peer_b"].tubes["old_a"] = 0.75
    mem2.swarm.cells["old_a"].tubes["peer_b"] = 0.55
    mem2.swarm.cells["old_a"].adoption_count = 4

    assert mem2.store is not None
    assert not mem2.store.exists()

    def _fail_enospc(*args: Any, **kwargs: Any) -> Any:
        raise OSError("No space left on device")

    monkeypatch.setattr(mem2.store, "_save_full_transactional_unlocked", _fail_enospc)
    with pytest.raises(OSError, match="No space left on device"):
        mem2.supersede("old_a", "Replacement fact that fails disk write.", new_memory_id="new_b")

    assert "new_b" not in mem2.swarm.cells
    assert mem2.swarm.cells["old_a"].state == CellState.ACTIVE
    assert mem2.swarm.cells["old_a"].energy == pytest.approx(1.2)
    assert mem2.swarm.cells["old_a"].adoption_count == 4
    assert mem2.swarm.cells["old_a"].tubes == {"peer_b": 0.55}
    assert mem2.swarm.cells["peer_b"].tubes == {"old_a": 0.75}


def test_v0102_sliced_matvec_equivalence_and_embedder_scoping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Scoping check across embedder types
    local_emb = LocalHashingEmbedder(dim=64)
    fast_emb = FastEmbedEmbedder(_model_instance=object(), dim=768)
    hf_emb = SentenceTransformerEmbedder(_model_instance=object(), dim=768)

    assert has_inprocess_threadpool(local_emb) is False
    assert has_inprocess_threadpool(fast_emb) is True
    assert has_inprocess_threadpool(hf_emb) is True

    mem_local = LivingMemory(embedder=local_emb)
    assert mem_local.swarm._avoid_blas_threads is False

    store_dir = tmp_path / "fast_store"
    mem_fast = LivingMemory(embedder=fast_emb, store=store_dir, auto_save=False)
    assert mem_fast.swarm._avoid_blas_threads is True
    # Verify reload preserves _avoid_blas_threads
    mem_fast.swarm.release_document("d1", "hello world", np.ones(768, dtype=np.float32))
    mem_fast.save()
    mem_fast_reloaded = LivingMemory.open(store_dir, embedder=fast_emb, auto_save=True)
    assert mem_fast_reloaded.swarm._avoid_blas_threads is True
    assert mem_fast_reloaded.store is not None
    with mem_fast_reloaded.store._file_lock(exclusive=False):
        mem_fast_reloaded._reload_from_store_unlocked()
    assert mem_fast_reloaded.swarm._avoid_blas_threads is True

    pipe_fast = AHSRAGPipeline(embedder=fast_emb)
    assert pipe_fast.swarm._avoid_blas_threads is True

    # AHS_EMBED_THREADS validation & parsing
    monkeypatch.setenv("AHS_EMBED_THREADS", "4")
    assert FastEmbedEmbedder(_model_instance=object(), dim=768)._threads == 4
    monkeypatch.setenv("AHS_EMBED_THREADS", "not-an-int")
    with pytest.raises(ValueError, match="AHS_EMBED_THREADS"):
        FastEmbedEmbedder(_model_instance=object(), dim=768)
    monkeypatch.delenv("AHS_EMBED_THREADS", raising=False)
    for bad_t in (0, -2, True):
        with pytest.raises(ValueError, match="threads"):
            FastEmbedEmbedder(_model_instance=object(), dim=768, threads=bad_t)  # type: ignore[arg-type]

    # Numerical equivalence at N=1,000, dim=768 (exceeds _BLAS_SINGLE_THREAD_FLOATS = 131_072)
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((1000, 768)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = vecs[123] * 0.8 + vecs[456] * 0.2
    q /= np.linalg.norm(q)

    sw_direct = AlluvialHolobiontSwarm(canopy_absorption_threshold=0.10, germination_threshold=0.20)
    sw_sliced = AlluvialHolobiontSwarm(canopy_absorption_threshold=0.10, germination_threshold=0.20)
    sw_direct._avoid_blas_threads = False
    sw_sliced._avoid_blas_threads = True

    items = [(f"d_{i:04d}", f"Document {i}", vecs[i]) for i in range(1000)]
    sw_direct.release_documents_batch(items)
    sw_sliced.release_documents_batch(items)
    sw_direct._ensure_cache()
    sw_sliced._ensure_cache()

    assert np.allclose(
        sw_direct._matvec(sw_direct._active_cores, q),
        sw_sliced._matvec(sw_sliced._active_cores, q),
        atol=1e-6,
    )

    from ahs.models import QueryPulse

    t_direct = sw_direct.propose_chain(QueryPulse(q, budget=1.15), max_hops=5, read_only=True)
    t_sliced = sw_sliced.propose_chain(QueryPulse(q, budget=1.15), max_hops=5, read_only=True)
    assert [p.cell.cell_id for p in t_direct.proposals] == [p.cell.cell_id for p in t_sliced.proposals]


def test_v0102_dedupe_and_lifecycle_telemetry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "dedupe_store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=128, auto_save=True)
    base_text = (
        "constantterm gln Lean4 formal proof verification passed 100 theorems "
        "covering algebra topology number theory and combinatorics in December 2026."
    )
    mid1 = mem.remember(base_text, memory_id="gln_1")
    assert mem.last_remember_deduplicated is False
    assert mem.last_remember_dedupe_exact is False
    assert mem.last_remember_dedupe_similarity is None

    # Exact duplicate telemetry
    mid_exact = mem.remember("  " + base_text + "  ", dedupe_threshold=0.95)
    assert mid_exact == mid1
    assert mem.last_remember_deduplicated is True
    assert mem.last_remember_dedupe_exact is True
    assert mem.last_remember_dedupe_similarity == pytest.approx(1.0)

    # Near duplicate (short addendum) telemetry
    mid_near = mem.remember(base_text + " Note: ok.", dedupe_threshold=0.90)
    assert mid_near == mid1
    assert mem.last_remember_deduplicated is True
    assert mem.last_remember_dedupe_exact is False
    assert mem.last_remember_dedupe_similarity is not None
    assert 0.90 <= mem.last_remember_dedupe_similarity <= 1.0

    # CLI human output shows supersede hint on near-dedupe
    rc_human = ahs_cli.main(
        [
            "remember",
            base_text + " Note: ok.",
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
    assert rc_human == 0
    out_human = capsys.readouterr().out
    assert "DEDUPLICATED near" in out_human
    assert "use: ahs supersede gln_1" in out_human

    # CLI & MCP JSON expose lifecycle="quarantined" when dedupe_include_retired hits a retired spore
    mem.retire("gln_1")
    rc_json = ahs_cli.main(
        [
            "remember",
            base_text,
            "--store",
            str(store_dir),
            "--provider",
            "local",
            "--dim",
            "128",
            "--dedupe-include-retired",
            "--json",
        ]
    )
    assert rc_json == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["memory_id"] == "gln_1"
    assert cli_payload["deduplicated"] is True
    assert cli_payload["dedupe_exact"] is True
    assert cli_payload["lifecycle"] == "quarantined"

    server = AHSMCPServer(LivingMemory.open(store_dir, embedder="local", dim=128, auto_save=True))
    mcp_res = _call_mcp(
        server,
        "remember",
        {"content": base_text, "dedupe_threshold": 0.95, "dedupe_include_retired": True},
    )
    assert mcp_res.get("isError") is not True
    mcp_data = mcp_res["structuredContent"]
    assert mcp_data["memory_id"] == "gln_1"
    assert mcp_data["deduplicated"] is True
    assert mcp_data["dedupe_exact"] is True
    assert mcp_data["lifecycle"] == "quarantined"


def test_v0102_audit_fixes_ingest_matvec_rollback_and_quoting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Pipeline ingest_document / ingest_path & batch embedders reject NUL / #clone
    emb = LocalHashingEmbedder(dim=64)
    with pytest.raises(ValueError, match="null bytes"):
        emb.embed_queries(["ok", "bad\x00query"])
    with pytest.raises(ValueError, match="null bytes"):
        emb.embed_documents(["ok", "bad\x00doc"])
    fast_emb = FastEmbedEmbedder(_model_instance=object(), dim=768)
    with pytest.raises(ValueError, match="null bytes"):
        fast_emb.embed_queries(["bad\x00query"])
    with pytest.raises(ValueError, match="null bytes"):
        fast_emb.embed_documents(["bad\x00doc"])

    pipe = AHSRAGPipeline(embedder=emb)
    with pytest.raises(ValueError, match="control characters"):
        pipe.ingest_document("bad\x00id", "clean text")
    with pytest.raises(ValueError, match="#clone"):
        pipe.ingest_document("doc#clone1", "clean text")
    with pytest.raises(ValueError, match="null bytes"):
        pipe.ingest_document("clean_id", "text with\x00nul")

    # ingest_path validates all files before mutating swarm
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "01_good.md").write_text("# Good\nValid content here.", encoding="utf-8")
    (docs_dir / "02_bad.md").write_text("# Bad\nCorrupted\x00content.", encoding="utf-8")
    with pytest.raises(ValueError, match="null bytes"):
        pipe.ingest_path(docs_dir)
    assert len(pipe.swarm.cells) == 0

    # CLI ingest rejects missing path before loading embedder and handles NUL file cleanly
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_build_embedder must not run for nonexistent ingest path")

    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", _boom)
        rc_missing = ahs_cli.main(
            ["ingest", str(tmp_path / "does_not_exist"), "--store", str(tmp_path / "s_ing"), "--provider", "local"]
        )
    assert rc_missing == 1
    assert "does not exist" in capsys.readouterr().err.lower()

    # 2. AHS_EMBED_THREADS="0" names AHS_EMBED_THREADS
    monkeypatch.setenv("AHS_EMBED_THREADS", "0")
    with pytest.raises(ValueError, match="AHS_EMBED_THREADS"):
        FastEmbedEmbedder(_model_instance=object(), dim=768)
    monkeypatch.delenv("AHS_EMBED_THREADS", raising=False)

    # 3. _matvec preserves float64 dtype and uses 24_576 cutoff
    sw = AlluvialHolobiontSwarm()
    sw._avoid_blas_threads = True
    assert sw._BLAS_SINGLE_THREAD_FLOATS == 24_576
    mat64 = np.ones((100, 300), dtype=np.float64)
    vec64 = np.ones((300,), dtype=np.float64)
    res64 = sw._matvec(mat64, vec64)
    assert res64.dtype == np.float64
    assert np.allclose(res64, 300.0)

    # 4. supersede rollback with had_store=True preserves staged auto_save=False memories & SporeIndex
    from ahs import ExactNumPySporeIndex

    store_dir = tmp_path / "staged_store"
    sp_idx = ExactNumPySporeIndex()
    mem = LivingMemory.open(store_dir, embedder="local", dim=32, spore_index=sp_idx, auto_save=True)
    mem.remember("Persisted fact alpha.", memory_id="persisted_a")
    mem.remember("Staged uncommitted fact beta.", memory_id="staged_b", auto_save=False)

    assert mem.store is not None and mem.store.exists()

    def _fail_save(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Simulated EIO")

    monkeypatch.setattr(mem.store, "_save_full_transactional_unlocked", _fail_save)
    with pytest.raises(OSError, match="Simulated EIO"):
        mem.supersede("persisted_a", "New replacement text.", new_memory_id="new_c")

    assert "new_c" not in mem.swarm.cells
    assert "staged_b" in mem.swarm.cells  # Staged auto_save=False memory not wiped!
    assert mem.swarm.cells["persisted_a"].state == CellState.ACTIVE
    assert len(sp_idx) == 0
    assert sp_idx.search(mem.swarm.cells["persisted_a"].core_vec, threshold=0.0, top_k=5) == []

    # 5. CLI near-dedupe hint quotes shell-metacharacter memory_id safely
    quote_store = tmp_path / "quote_store"
    qmem = LivingMemory.open(quote_store, embedder="local", dim=128, auto_save=True)
    long_fact = (
        "Kubernetes ingress controller migration checklist for cluster production "
        "rollout with canary traffic splitting and automated rollback verification."
    )
    qmem.remember(long_fact, memory_id="doc with space;id")
    rc_q = ahs_cli.main(
        [
            "remember",
            long_fact + " Extra.",
            "--store",
            str(quote_store),
            "--provider",
            "local",
            "--dim",
            "128",
            "--dedupe-threshold",
            "0.90",
        ]
    )
    assert rc_q == 0
    out_q = capsys.readouterr().out
    assert "use: ahs supersede 'doc with space;id'" in out_q

