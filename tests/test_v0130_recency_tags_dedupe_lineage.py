"""Comprehensive tests for v0.13.0: semantic-gated recency (`news` mode), tags, `dedupe_match` / `--dedupe-exact`, and `retire --superseded-by` lineage."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

import ahs
from ahs import (
    AHSMCPServer,
    AHSRAGPipeline,
    CallbackEmbedder,
    CellState,
    ExactNumPySporeIndex,
    LivingMemory,
    MAX_TAGS_PER_CELL,
    __version__,
)
from ahs import cli as ahs_cli
from ahs.benchmarks.step4_lifecycle import verify_tla_safety_invariants
from ahs.models import KnowledgeCell, _normalize_tags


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


def test_v0130_semantic_gated_recency_news_mode_spores_and_min_confidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert __version__ == "0.13.0"
    assert ahs.MAX_TAGS_PER_CELL == 32

    # Deterministic embedding space:
    #   query "topic_q"  -> [1, 0, 0, ...]
    #   "old_strong"     -> cos = 0.82 (created 2026-11-01, 60 days older than frontier)
    #   "new_relevant"   -> cos = 0.76 (created 2026-12-31, at frontier)
    #   "fresh_noise"    -> cos = 0.05 (created 2026-12-31, below canopy_absorption_threshold!)
    #   "sp_old"         -> cos = 0.72 (SPORE, 2026-10-01)
    #   "sp_new"         -> cos = 0.68 (SPORE, 2026-12-31)
    #   "sp_weak"        -> cos = 0.10 (SPORE, 2026-12-31, below germination_threshold!)
    def _embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "old_strong" in t:
                v[0] = 0.82
                v[1] = float(np.sqrt(1.0 - 0.82**2))
            elif "new_relevant" in t:
                v[0] = 0.76
                v[2] = float(np.sqrt(1.0 - 0.76**2))
            elif "fresh_noise" in t:
                v[0] = 0.05
                v[3] = float(np.sqrt(1.0 - 0.05**2))
            elif "sp_old" in t:
                v[4] = 0.50
                v[5] = float(np.sqrt(1.0 - 0.50**2))
            elif "sp_new" in t:
                v[4] = 0.48
                v[6] = float(np.sqrt(1.0 - 0.48**2))
            elif "sp_weak" in t:
                v[4] = 0.10
                v[7] = float(np.sqrt(1.0 - 0.10**2))
            elif "spore_q" in t:
                v[4] = 1.0
            else:
                v[0] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_embed)

    # 1. Existing wiki mode defaults to recency_weight=0.0 (timeless)
    wiki_mem = LivingMemory.open(tmp_path / "wiki_store", embedder=emb, mode="wiki")
    assert wiki_mem.mode == "wiki"
    assert wiki_mem.swarm.recency_weight == 0.0
    wiki_mem.remember("old_strong release v1", memory_id="old_1", created_at="2026-11-01")
    wiki_mem.remember("new_relevant release v2", memory_id="new_1", created_at="2026-12-31")
    wiki_mem.remember("fresh_noise unrelated memo", memory_id="noise_1", created_at="2026-12-31")

    res_wiki = wiki_mem.recall("topic_q latest version", top_k=3, read_only=True)
    assert res_wiki.ids[0] == "old_1"
    assert "noise_1" not in res_wiki.ids

    # Per-query recency override on wiki store flips rank to new_1 while keeping cos_align geometric & blocking noise!
    res_override = wiki_mem.recall(
        "topic_q latest version",
        top_k=3,
        read_only=True,
        recency_weight=0.25,
        recency_half_life_days=21.0,
    )
    assert res_override.ids[0] == "new_1"
    assert "noise_1" not in res_override.ids
    assert res_override.memories[0].score == pytest.approx(0.76, abs=1e-4)  # Strictly geometric cos_align
    assert res_override.memories[0].routing_score == pytest.approx(0.76 * 1.25, abs=1e-3)

    # Extreme recency_weight=2.0 STILL cannot promote off-topic fresh_noise above canopy_absorption_threshold!
    res_extreme = wiki_mem.recall("topic_q latest version", top_k=3, read_only=True, recency_weight=2.0)
    assert "noise_1" not in res_extreme.ids

    # 2. `news` mode preset persists recency_weight=0.20, half_life=21.0 across save/load
    news_dir = tmp_path / "news_store"
    news_mem = LivingMemory.open(news_dir, embedder=emb, mode="news")
    assert news_mem.mode == "news"
    assert news_mem.swarm.recency_weight == pytest.approx(0.20)
    assert news_mem.swarm.recency_half_life_days == pytest.approx(21.0)
    news_mem.remember("old_strong release v1", memory_id="old_1", created_at="2026-11-01")
    news_mem.remember("new_relevant release v2", memory_id="new_1", created_at="2026-12-31")
    news_mem.remember("fresh_noise unrelated memo", memory_id="noise_1", created_at="2026-12-31")

    reloaded_news = LivingMemory.load(news_dir, embedder=emb)
    assert reloaded_news.mode == "news"
    assert reloaded_news.swarm.recency_weight == pytest.approx(0.20)
    assert reloaded_news.swarm.recency_half_life_days == pytest.approx(21.0)
    res_news = reloaded_news.recall("topic_q latest version", top_k=2, read_only=True)
    assert res_news.ids[0] == "new_1"
    # Per-query recency_weight=0.0 disables recency for a timeless query on a `news` store
    res_timeless = reloaded_news.recall("topic_q latest version", top_k=2, read_only=True, recency_weight=0.0)
    assert res_timeless.ids[0] == "old_1"

    # 3. Spore percolation with recency (both built-in NumPy and ExactNumPySporeIndex)
    for idx_backend in (None, ExactNumPySporeIndex()):
        sp_mem = LivingMemory(embedder=emb, mode="news", spore_index=idx_backend)
        sp_mem.remember("sp_old archived fact", memory_id="sp_old", created_at="2026-10-01")
        sp_mem.remember("sp_new archived fact", memory_id="sp_new", created_at="2026-12-31")
        sp_mem.remember("sp_weak weak archived fact", memory_id="sp_weak", created_at="2026-12-31")
        for sid in ("sp_old", "sp_new", "sp_weak"):
            sp_mem.retire(sid, quarantine=False)  # dormant wakeable spores
        res_sp = sp_mem.recall("spore_q lookup", top_k=1, read_only=True)
        # sp_new (0.48 * 1.20 = 0.576) beats sp_old (0.50 * 1.01 = 0.505); sp_weak never wakes!
        assert res_sp.ids == ["sp_new"]
        assert res_sp.memories[0].score == pytest.approx(0.48, abs=1e-4)

        # Probation spore (rejection_count=1): raw 0.48 < probation_th (0.52) even though boosted 0.576 > 0.52!
        sp_mem.swarm.cells["sp_new"].rejection_count = 1
        res_prob = sp_mem.recall("spore_q lookup", top_k=1, read_only=True)
        assert res_prob.ids == ["sp_old"]

    # 4. AHSRAGPipeline.ask(min_confidence=...) checks strictly geometric top_score, NOT boosted routing_score
    pipe = AHSRAGPipeline.open_or_create(tmp_path / "ask_recency_store", embedder=emb, mode="news")
    pipe.ingest_document("old_strong", "old_strong release v1", created_at="2026-11-01")
    pipe.ingest_document("new_relevant", "new_relevant release v2", created_at="2026-12-31")
    # new_relevant wins #1 with raw cos=0.76, routing_score=0.912; min_confidence=0.80 MUST skip settlement!
    resp = pipe.ask("topic_q latest version", min_confidence=0.80)
    assert resp.candidate_cells[0].cell_id == "new_relevant::c0"
    assert resp.top_score == pytest.approx(0.76, abs=1e-4)
    assert resp.settled is False
    assert resp.settlement_skipped_reason is not None and resp.settlement_skipped_reason.startswith("low_confidence")

    # 5. CLI `--mode news`, `AHS_RECENCY_WEIGHT`, and MCP `recall(recency_weight=...)`
    cli_store = tmp_path / "cli_news_store"
    assert (
        ahs_cli.main(
            [
                "remember",
                "Antigravity release v2.10 details",
                "--id",
                "rel_old",
                "--created-at",
                "2026-10-01",
                "--mode",
                "news",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert ahs_cli.main(["status", "--store", str(cli_store), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["mode"] == "news"
    assert st_json["recency_weight"] == pytest.approx(0.20)
    assert st_json["recency_half_life_days"] == pytest.approx(21.0)

    # Invalid AHS_RECENCY_WEIGHT does NOT break `ahs status`
    monkeypatch.setenv("AHS_RECENCY_WEIGHT", "not_a_float")
    assert ahs_cli.main(["status", "--store", str(cli_store)]) == 0
    capsys.readouterr()
    monkeypatch.delenv("AHS_RECENCY_WEIGHT", raising=False)

    # Validation errors on out-of-range recency parameters
    with pytest.raises(ValueError, match="recency_weight"):
        wiki_mem.recall("topic_q", recency_weight=2.5)
    with pytest.raises(ValueError, match="recency_half_life_days"):
        wiki_mem.recall("topic_q", recency_half_life_days=0.0)

    # MCP recall recency override + status telemetry
    server = AHSMCPServer(wiki_mem)
    mcp_res = _call_mcp(
        server,
        "recall",
        {"query": "topic_q latest", "top_k": 2, "read_only": True, "recency_weight": 0.25, "recency_half_life_days": 21.0},
    )
    assert mcp_res.get("isError") is not True
    assert mcp_res["structuredContent"]["memories"][0]["memory_id"] == "new_1"
    assert mcp_res["structuredContent"]["memories"][0]["score"] == pytest.approx(0.76, abs=1e-4)
    assert mcp_res["structuredContent"]["memories"][0]["routing_score"] > 0.90
    assert _call_mcp(server, "recall", {"query": "topic_q", "recency_weight": 5.0})["isError"] is True


def test_v0130_tags_filtering_warn_similar_inheritance_and_cross_process_gause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Tag normalization & validation
    assert _normalize_tags(["  MU ", "mu", "Try-Today", "決算", "8035.T"]) == ("mu", "try-today", "決算", "8035.t")
    with pytest.raises(TypeError):
        _normalize_tags("mu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commas"):
        _normalize_tags(["a,b"])
    with pytest.raises(ValueError, match="control"):
        _normalize_tags(["bad\x00tag"])
    with pytest.raises(ValueError, match=str(MAX_TAGS_PER_CELL)):
        _normalize_tags([f"t{i}" for i in range(MAX_TAGS_PER_CELL + 1)])

    # Deterministic embedder where article & try_today are highly similar (cos = 0.88)
    def _embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "try_today" in t:
                v[0] = 0.88
                v[1] = float(np.sqrt(1.0 - 0.88**2))
            elif "article_b" in t:
                v[0] = 0.85
                v[2] = float(np.sqrt(1.0 - 0.85**2))
            elif "article_a" in t or "topic_q" in t:
                v[0] = 1.0
            else:
                v[3] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_embed)
    store_dir = tmp_path / "tags_store"
    mem = LivingMemory.open(store_dir, embedder=emb, mode="wiki")
    mem.remember("article_a Antigravity CLI update notes", memory_id="art_1", tags=["Article", "AI"])

    # Tag-scoped warn_similar eliminates cross-kind "try-today" <-> "article" false warnings!
    mem.remember(
        "try_today Antigravity CLI hands-on tip",
        memory_id="try_1",
        tags=["Try-Today", "AI"],
        warn_similar_threshold=0.78,
        warn_similar_tags=["try-today"],
    )
    assert mem.last_remember_similar_memories == []

    # Same-kind article_b with warn_similar_tags=["article"] DOES detect art_1 (and surfaces its tags)
    mem.remember(
        "article_b Antigravity CLI follow-up details",
        memory_id="art_2",
        tags=["article", "ai"],
        warn_similar_threshold=0.78,
        warn_similar_tags=["article"],
    )
    assert len(mem.last_remember_similar_memories) == 1
    assert mem.last_remember_similar_memories[0]["memory_id"] == "art_1"
    assert mem.last_remember_similar_memories[0]["tags"] == ["article", "ai"]

    # Recall & list_memories with tags (AND) and exclude_tags (NOT)
    assert [r["memory_id"] for r in mem.list_memories(tags=["article"])] == ["art_1", "art_2"]
    assert [r["memory_id"] for r in mem.list_memories(exclude_tags=["try-today"])] == ["art_1", "art_2"]
    assert [r["memory_id"] for r in mem.list_memories(tags=["try-today", "ai"])] == ["try_1"]

    # Pre-embedder zero-match fast path when no cell matches tag filter
    with monkeypatch.context() as mp:
        mp.setattr(mem.embedder, "embed_query", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        empty_r = mem.recall("topic_q", tags=["nonexistent_tag"], read_only=True)
        assert empty_r.ids == []

    # Cross-process pending trace preserves `tags` / `exclude_tags` so out-of-tag rivals are protected from Gause!
    # art_1 and try_1 have core_sim = 0.88 > displacement_threshold (0.82).
    # Recall filtered to `tags=["article"]` and adopt art_1 in a separate process -> try_1 energy MUST NOT drop!
    e_try_before = mem.swarm.cells["try_1"].energy
    rec_art = mem.recall("topic_q", tags=["article"], top_k=1, read_only=False)
    assert rec_art.ids == ["art_1"]
    assert rec_art.tags == ("article",)
    assert rec_art.recall_id is not None

    reloaded = LivingMemory.load(store_dir, embedder=emb, auto_save=True)
    reloaded.feedback(rec_art.recall_id, adopted=["art_1"])
    assert reloaded.swarm.cells["try_1"].energy == pytest.approx(e_try_before)
    verify_tla_safety_invariants(reloaded.swarm)

    # `supersede()` inherits tags by default, replaces when explicit, clears when tags=[]
    sup_inh = reloaded.supersede("art_1", "article_a revised v2", new_memory_id="art_1_v2")
    assert sup_inh["tags"] == ["article", "ai"]
    assert reloaded.swarm.cells["art_1_v2"].tags == ("article", "ai")
    assert reloaded.swarm.cells["art_1"].superseded_by == "art_1_v2"

    sup_clr = reloaded.supersede("art_1_v2", "article_a revised v3", new_memory_id="art_1_v3", tags=[])
    assert sup_clr["tags"] == []
    assert reloaded.swarm.cells["art_1_v3"].tags == ()

    # Legacy v0.12.0 snapshot backward compatibility (cells.json missing `tags` and `superseded_by`)
    assert reloaded.store is not None
    cells_json = json.loads(reloaded.store.state_meta_path.read_text(encoding="utf-8"))
    for c in cells_json["cells"]:
        c.pop("tags", None)
        c.pop("superseded_by", None)
    reloaded.store.state_meta_path.write_text(json.dumps(cells_json), encoding="utf-8")
    legacy_loaded = LivingMemory.load(store_dir, embedder=emb)
    assert legacy_loaded.swarm.cells["art_2"].tags == ()
    assert legacy_loaded.swarm.cells["art_1"].superseded_by is None

    # CLI `--tag`, `--exclude-tag`, `--warn-similar-same-tags`, `--clear-tags`, `ingest --tag`
    cli_store = tmp_path / "cli_tags_store"
    assert (
        ahs_cli.main(
            [
                "remember",
                "Micron HBM3E earnings report highlights strong AI demand.",
                "--id",
                "mu_art",
                "--tag",
                "Article,MU",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
                "--json",
            ]
        )
        == 0
    )
    p1 = json.loads(capsys.readouterr().out)
    assert p1["tags"] == ["article", "mu"]
    assert p1["similar_warnings_count"] == 0

    # Same text under different tag with --warn-similar-same-tags emits ZERO warnings!
    assert (
        ahs_cli.main(
            [
                "remember",
                "Micron HBM3E earnings report highlights strong AI demand.",
                "--id",
                "mu_try",
                "--tag",
                "try-today",
                "--warn-similar-same-tags",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
                "--json",
            ]
        )
        == 0
    )
    p2 = json.loads(capsys.readouterr().out)
    assert p2["similar_warnings_count"] == 0
    assert p2["similar_memories"] == []

    # Same tag with --warn-similar-same-tags DOES warn!
    assert (
        ahs_cli.main(
            [
                "remember",
                "Micron HBM3E earnings report highlights strong AI demand.",
                "--id",
                "mu_art_2",
                "--tag",
                "article",
                "--tag",
                "mu",
                "--warn-similar-same-tags",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
                "--json",
            ]
        )
        == 0
    )
    p3 = json.loads(capsys.readouterr().out)
    assert p3["similar_warnings_count"] == 1
    assert p3["similar_memories"][0]["memory_id"] == "mu_art"

    # CLI `list --exclude-tag try-today` & `supersede --clear-tags`
    assert ahs_cli.main(["list", "--exclude-tag", "try-today", "--store", str(cli_store), "--json"]) == 0
    lst = json.loads(capsys.readouterr().out)
    assert {m["memory_id"] for m in lst["memories"]} == {"mu_art", "mu_art_2"}

    assert (
        ahs_cli.main(
            [
                "supersede",
                "mu_art",
                "Micron HBM3E updated guidance.",
                "--id",
                "mu_art_v2",
                "--clear-tags",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
                "--json",
            ]
        )
        == 0
    )
    sup_cli = json.loads(capsys.readouterr().out)
    assert sup_cli["tags"] == []

    # CLI `ingest --tag docs` & MCP `ingest_file(tags=[...])`
    doc_file = tmp_path / "guide.md"
    doc_file.write_text("# Setup\nRun ahs warmup before cron jobs.\n", encoding="utf-8")
    assert (
        ahs_cli.main(
            [
                "ingest",
                str(doc_file),
                "--tag",
                "Docs,Ops",
                "--created-at",
                "2027-01-02",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert ahs_cli.main(["list", "--tag", "docs", "--store", str(cli_store), "--json"]) == 0
    ing_lst = json.loads(capsys.readouterr().out)
    assert ing_lst["count"] >= 1
    assert ing_lst["memories"][0]["tags"] == ["docs", "ops"]
    assert ing_lst["memories"][0]["created_at"] == "2027-01-02"

    # MCP `remember` with `tags` + `warn_similar_same_tags` + `list(tags/exclude_tags)` + `ingest_file(tags)`
    mcp_mem = LivingMemory.open(tmp_path / "mcp_tags_store", embedder=emb)
    server = AHSMCPServer(mcp_mem, ingest_root=tmp_path)
    r_a = _call_mcp(server, "remember", {"content": "article_a news item", "memory_id": "m_a", "tags": ["Article"]})
    assert r_a["structuredContent"]["tags"] == ["article"]
    r_t = _call_mcp(
        server,
        "remember",
        {
            "content": "try_today summary item",
            "memory_id": "m_t",
            "tags": ["Try-Today"],
            "warn_similar_threshold": 0.78,
            "warn_similar_same_tags": True,
        },
    )
    assert r_t["structuredContent"]["similar_warnings_count"] == 0
    assert r_t["structuredContent"]["similar_memories"] == []
    r_lst = _call_mcp(server, "list", {"exclude_tags": ["try-today"]})["structuredContent"]
    assert [m["memory_id"] for m in r_lst["memories"]] == ["m_a"]
    r_ing = _call_mcp(server, "ingest_file", {"path": "guide.md", "tags": ["Manual"]})["structuredContent"]
    assert r_ing["tags"] == ["manual"]


def test_v0130_dedupe_match_telemetry_and_dedupe_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Deterministic embedder: base vs short_addendum -> cos = 0.999
    def _embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            if "short_addendum" in t:
                v[0] = 0.999
                v[1] = float(np.sqrt(1.0 - 0.999**2))
            elif "base_article" in t:
                v[0] = 1.0
            else:
                v[2] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    emb = CallbackEmbedder(dim=16, fn=_embed)
    mem = LivingMemory.open(tmp_path / "dedupe_exact_store", embedder=emb)
    mem.remember(
        "base_article Release v0.12.0 shipped today.",
        memory_id="art_base",
        created_at="2027-01-01",
        tags=["release"],
    )

    # 1. Numeric dedupe_threshold=0.95 drops short_addendum (preserving v0.11.0 contract) AND returns rich dedupe_match!
    d_id = mem.remember("base_article Release v0.12.0 shipped today. short_addendum note.", dedupe_threshold=0.95)
    assert d_id == "art_base"
    assert mem.last_remember_deduplicated is True
    dm = mem.last_remember_dedupe_match
    assert dm is not None
    assert dm["memory_id"] == "art_base"
    assert dm["exact"] is False
    assert dm["similarity"] == pytest.approx(0.999, abs=1e-4)
    assert dm["created_at"] == "2027-01-01"
    assert dm["tags"] == ["release"]
    assert dm["content_length"] == len("base_article Release v0.12.0 shipped today.")
    assert "Release v0.12.0" in dm["content_preview"]

    # 2. `dedupe_exact_only=True` + `warn_similar_threshold=0.78`:
    #    - Drops verbatim/whitespace exact repeat
    ex_id = mem.remember(
        "base_article   Release   v0.12.0 shipped today.",
        dedupe_exact_only=True,
        warn_similar_threshold=0.78,
    )
    assert ex_id == "art_base"
    assert mem.last_remember_deduplicated is True
    assert mem.last_remember_dedupe_exact is True
    assert mem.last_remember_dedupe_match is not None
    assert mem.last_remember_dedupe_match["exact"] is True

    #    - SAVES short_addendum (cos=0.999) AND flags art_base in similar_memories!
    add_id = mem.remember(
        "base_article Release v0.12.0 shipped today. short_addendum note.",
        memory_id="art_add",
        dedupe_exact_only=True,
        warn_similar_threshold=0.78,
    )
    assert add_id == "art_add"
    assert mem.last_remember_deduplicated is False
    assert mem.last_remember_dedupe_match is None
    assert len(mem.last_remember_similar_memories) == 1
    assert mem.last_remember_similar_memories[0]["memory_id"] == "art_base"
    assert mem.last_remember_similar_memories[0]["similarity"] == pytest.approx(0.999, abs=1e-4)

    # 3. `remember_many` with `dedupe_exact_only=True` + `warn_similar_threshold=0.78` + intra-batch dedupe_match
    batch_ids = mem.remember_many(
        [
            "Brand new cron line alpha.",
            "Brand new  cron  line alpha.",
            "base_article Release v0.12.0 shipped today. short_addendum extra.",
        ],
        dedupe_exact_only=True,
        warn_similar_threshold=0.78,
    )
    det = mem.last_remember_many_details
    assert det[0]["deduplicated"] is False and det[0]["dedupe_match"] is None
    assert det[1]["deduplicated"] is True and det[1]["dedupe_exact"] is True
    assert det[1]["dedupe_match"] is not None
    assert det[1]["dedupe_match"]["memory_id"] == batch_ids[0]
    assert det[1]["dedupe_match"]["intra_batch"] is True
    # Item 2 is NOT dropped by exact-only dedupe and warns against art_base / art_add
    assert det[2]["deduplicated"] is False
    assert len(det[2]["similar_memories"]) >= 1

    # 4. Mutual exclusion & CLI `--dedupe-exact --dedupe-include-retired --warn-similar` + MCP
    with pytest.raises(ValueError, match="dedupe_exact_only"):
        mem.remember("x", dedupe_exact_only=True, dedupe_threshold=0.95)

    cli_store = tmp_path / "cli_dedupe_exact"
    assert (
        ahs_cli.main(
            [
                "remember",
                "Exact cron fact one.",
                "--id",
                "c1",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert ahs_cli.main(["retire", "c1", "--store", str(cli_store)]) == 0
    capsys.readouterr()
    # Retired exact repeat is skipped by `--dedupe-exact --dedupe-include-retired`
    assert (
        ahs_cli.main(
            [
                "remember",
                "Exact   cron fact one.",
                "--dedupe-exact",
                "--dedupe-include-retired",
                "--store",
                str(cli_store),
                "--provider",
                "local",
                "--dim",
                "64",
                "--json",
            ]
        )
        == 0
    )
    d_cli = json.loads(capsys.readouterr().out)
    assert d_cli["deduplicated"] is True
    assert d_cli["dedupe_exact"] is True
    assert d_cli["dedupe_match"]["memory_id"] == "c1"
    assert d_cli["dedupe_match"]["lifecycle"] == "quarantined"

    # CLI `--lines --dedupe-exact --warn-similar`
    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO("Exact cron fact two.\nExact   cron fact two.\n"))
        assert (
            ahs_cli.main(
                [
                    "remember",
                    "-",
                    "--lines",
                    "--dedupe-exact",
                    "--warn-similar",
                    "--store",
                    str(cli_store),
                    "--provider",
                    "local",
                    "--dim",
                    "64",
                    "--json",
                ]
            )
            == 0
        )
    lines_out = json.loads(capsys.readouterr().out)
    assert lines_out["deduplicated_count"] == 1
    assert lines_out["items"][1]["dedupe_match"]["exact"] is True

    # MCP `dedupe_exact_only` + `dedupe_match`
    server = AHSMCPServer(mem)
    m_dup = _call_mcp(
        server,
        "remember",
        {"content": "base_article Release v0.12.0 shipped today.", "dedupe_exact_only": True},
    )
    assert m_dup.get("isError") is not True
    assert m_dup["structuredContent"]["deduplicated"] is True
    assert m_dup["structuredContent"]["dedupe_match"]["memory_id"] == "art_base"
    assert (
        _call_mcp(
            server,
            "remember",
            {"content": "x", "dedupe_exact_only": True, "dedupe_threshold": 0.95},
        )["isError"]
        is True
    )


def test_v0130_retire_superseded_by_lineage_clone_sweep_and_dag_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / "lineage_store"
    mem = LivingMemory.open(store_dir, embedder="local", dim=64, auto_save=True)
    mem.remember("Old policy version 1 details.", memory_id="old_1", tags=["policy"])
    mem.remember("Duplicate old policy version 1 details.", memory_id="old_dup", tags=["policy"])
    mem.remember("New canonical policy version 2 details.", memory_id="new_v2", tags=["policy"])

    # Add an active sibling clone of old_1 to verify automatic clone sweep on `superseded_by`
    orig = mem.swarm.cells["old_1"]
    clone = KnowledgeCell(
        cell_id="old_1#clone1",
        content=orig.content,
        core_vec=orig.core_vec.copy(),
        origin_id="old_1",
        generation=1,
        energy=0.7,
        state=CellState.ACTIVE,
        created_at=orig.created_at,
        tags=orig.tags,
    )
    mem.swarm.cells[clone.cell_id] = clone
    mem.swarm._cache_dirty = True
    mem.save()

    # DAG / validation checks
    with pytest.raises(KeyError, match="superseded_by"):
        mem.retire("old_1", superseded_by="missing_id")
    with pytest.raises(ValueError, match="cannot supersede itself"):
        mem.retire("new_v2", superseded_by="new_v2")
    with pytest.raises(ValueError, match="quarantine=True"):
        mem.retire("old_1", quarantine=False, superseded_by="new_v2")

    # Link-retire old_1 + old_dup -> new_v2 via CLI fast-path (MUST NOT build heavy embedder!)
    with monkeypatch.context() as mp:
        mp.setattr(ahs_cli, "_build_embedder", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no embed")))
        rc = ahs_cli.main(
            [
                "retire",
                "old_1",
                "old_dup",
                "--superseded-by",
                "new_v2",
                "--store",
                str(store_dir),
                "--json",
            ]
        )
    assert rc == 0
    ret_cli = json.loads(capsys.readouterr().out)
    retired_ids = {r["memory_id"] for r in ret_cli["retired"]}
    # Swept old_1#clone1 automatically!
    assert retired_ids == {"old_1", "old_dup", "old_1#clone1"}
    assert all(r["superseded_by"] == "new_v2" for r in ret_cli["retired"])

    # Reload from disk and verify persisted `superseded_by` + TLA+ safety invariants
    reloaded = LivingMemory.load(store_dir, embedder="local", dim=64, auto_save=True)
    verify_tla_safety_invariants(reloaded.swarm)
    assert reloaded.swarm.cells["old_1"].superseded_by == "new_v2"
    assert reloaded.swarm.cells["old_1#clone1"].superseded_by == "new_v2"
    assert reloaded.swarm.cells["old_dup"].superseded_by == "new_v2"
    assert reloaded.swarm.cells["new_v2"].superseded_by is None

    # Cannot link to an already-retired SPORE target (preserves acyclic DAG!)
    with pytest.raises(ValueError, match="must be ACTIVE"):
        reloaded.retire("new_v2", superseded_by="old_1")

    # `revive` clears `superseded_by` back to None!
    reloaded.revive("old_dup")
    assert reloaded.swarm.cells["old_dup"].state == CellState.ACTIVE
    assert reloaded.swarm.cells["old_dup"].superseded_by is None
    verify_tla_safety_invariants(reloaded.swarm)

    # MCP `retire` with `superseded_by`
    server = AHSMCPServer(reloaded)
    m_ret = _call_mcp(server, "retire", {"memory_id": "old_dup", "superseded_by": "new_v2"})
    assert m_ret.get("isError") is not True
    assert m_ret["structuredContent"]["retired"][0]["superseded_by"] == "new_v2"
    assert _call_mcp(server, "retire", {"memory_id": "old_dup", "quarantine": False, "superseded_by": "new_v2"})[
        "isError"
    ] is True

    # `supersede()` ENOSPC rollback restores `superseded_by` cleanly
    reloaded.revive("old_dup")
    assert reloaded.store is not None
    with monkeypatch.context() as mp:
        mp.setattr(
            reloaded.store,
            "_save_full_transactional_unlocked",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("ENOSPC")),
        )
        with pytest.raises(OSError, match="ENOSPC"):
            reloaded.supersede("old_dup", "Replacement policy v3", new_memory_id="new_v3")
    assert reloaded.swarm.cells["old_dup"].state == CellState.ACTIVE
    assert reloaded.swarm.cells["old_dup"].superseded_by is None
    assert "new_v3" not in reloaded.swarm.cells
    verify_tla_safety_invariants(reloaded.swarm)

    # Audit regressions ([Medium-1], [Low-1], [Low-2]):
    # 1. Corrupted `cells.json` with multi-hop `superseded_by` cycle, dangling target, and rejection_count==0 spore
    reloaded.retire("old_dup", quarantine=False)  # plain dormant spore (rejection_count=0)
    reloaded.save()
    cells_data = json.loads(reloaded.store.state_meta_path.read_text(encoding="utf-8"))
    for c_rec in cells_data["cells"]:
        cid = c_rec["cell_id"]
        if cid == "old_1":
            c_rec["superseded_by"] = "old_1#clone1"  # cycle: old_1 -> old_1#clone1 -> old_1
        elif cid == "old_1#clone1":
            c_rec["superseded_by"] = "old_1"
        elif cid == "old_dup":
            c_rec["superseded_by"] = "new_v2"  # invalid: rejection_count == 0
    # Add a second quarantined cell with a dangling target
    reloaded.remember("Dangling lineage source.", memory_id="dang_1")
    reloaded.retire("dang_1")
    cells_data = json.loads(reloaded.store.state_meta_path.read_text(encoding="utf-8"))
    for c_rec in cells_data["cells"]:
        cid = c_rec["cell_id"]
        if cid == "old_1":
            c_rec["superseded_by"] = "old_1#clone1"
        elif cid == "old_1#clone1":
            c_rec["superseded_by"] = "old_1"
        elif cid == "old_dup":
            c_rec["superseded_by"] = "new_v2"
        elif cid == "dang_1":
            c_rec["superseded_by"] = "nonexistent_target_id"
    reloaded.store.state_meta_path.write_text(json.dumps(cells_data), encoding="utf-8")
    sanitized = LivingMemory.load(store_dir, embedder="local", dim=64)
    # Multi-hop cycle broken (at least one edge cleared -> walking lineage terminates!)
    assert (
        sanitized.swarm.cells["old_1"].superseded_by is None
        or sanitized.swarm.cells["old_1#clone1"].superseded_by is None
    )
    assert sanitized.swarm.cells["old_dup"].superseded_by is None
    assert sanitized.swarm.cells["dang_1"].superseded_by is None
    verify_tla_safety_invariants(sanitized.swarm)

    # 2. AlluvialHolobiontSwarm(recency_weight=None) raises TypeError (not AssertionError), even under -O
    with pytest.raises(TypeError, match="recency_weight"):
        ahs.AlluvialHolobiontSwarm(recency_weight=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="recency_half_life_days"):
        ahs.AlluvialHolobiontSwarm(recency_half_life_days=None)  # type: ignore[arg-type]

    # 3. Ultra-small dedupe_similarity rounding to 0.0 is preserved as 0.0 (not coerced to 1.0) in remember_many
    def _tiny_cos_embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            if "second_tiny" in t:
                v[0] = 1e-7
                v[1] = 1.0
            else:
                v[0] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)

    mem_tiny = LivingMemory(embedder=CallbackEmbedder(dim=8, fn=_tiny_cos_embed))
    mem_tiny.remember("first_tiny baseline fact", memory_id="tiny_1")
    mem_tiny.remember_many(["second_tiny near zero cos"], dedupe_threshold=1e-8)
    det_tiny = mem_tiny.last_remember_many_details[0]
    assert det_tiny["deduplicated"] is True
    assert det_tiny["dedupe_similarity"] == 0.0
    assert det_tiny["dedupe_match"] is not None
    assert det_tiny["dedupe_match"]["similarity"] == 0.0
