"""Strict deterministic unit tests for Bench Step 2/4 (HotpotQA, LLM cache, read-only freeze, cuckoo eviction)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Sequence
import urllib.error

import pytest

from ahs import AlluvialHolobiontSwarm, CellState, QueryPulse
from ahs.benchmarks import (
    CachedKeyValueStore,
    CachedLLMGenerator,
    RetrievalDataset,
    answer_contains_gold,
    answer_token_f1,
    evaluate_phase2a_multihop,
    evaluate_phase2b_credit_and_cuckoo,
    evaluate_phase2b_sleep_bypass,
    exact_pair_at_k,
    format_step2_markdown,
    load_hotpotqa,
)
from ahs.benchmarks.datasets import _parse_hotpotqa_rows
from ahs.benchmarks.step2_multihop import Step2FullReport
from ahs.embeddings import LocalHashingEmbedder
from ahs.llm import CitationResult, ExtractiveCitationGenerator, LLMGenerator
from ahs.models import KnowledgeCell


def test_hotpotqa_parser_unescapes_html_and_loader_reads_local_cache(tmp_path: Path) -> None:
    rows = [
        {
            "id": "hp1",
            "question": "Were Scott Derrickson and Tunnels &amp; Trolls created in the same country?",
            "answer": "the United States",
            "type": "comparison",
            "supporting_facts": {"title": ["Scott Derrickson", "Tunnels &amp; Trolls"], "sent_id": [0, 0]},
            "context": {
                "title": ["Scott Derrickson", "Tunnels &amp; Trolls", "Ed Wood (film)"],
                "sentences": [
                    ["Scott Derrickson is an American director."],
                    ["Tunnels &amp; Trolls is an American tabletop RPG."],
                    ["Ed Wood is a 1994 biographical film."],
                ],
            },
        },
        {
            "id": "hp_bad",
            "question": "Single fact only?",
            "answer": "no",
            "type": "bridge",
            "supporting_facts": {"title": ["OnlyOne"], "sent_id": [0]},
            "context": {"title": ["OnlyOne"], "sentences": [["Just one paragraph."]]},
        },
    ]

    ds = _parse_hotpotqa_rows(rows, split="validation", max_queries=10)
    assert list(ds.queries.keys()) == ["hp1"]
    assert "Tunnels & Trolls" in ds.qrels["hp1"]
    assert "Tunnels & Trolls" in ds.corpus
    assert "&amp;" not in ds.queries["hp1"]

    # Local cache file roundtrip via load_hotpotqa
    cache_file = tmp_path / "hotpotqa_distractor_validation_q1.jsonl"
    cache_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_hotpotqa(tmp_path, split="validation", max_queries=1)
    assert list(loaded.queries.keys()) == ["hp1"]


def test_cached_llm_generator_and_kv_store_strict_validation(tmp_path: Path) -> None:
    calls = 0

    class DummyLLM(LLMGenerator):
        def __init__(self, model: str, fail_400: bool = False) -> None:
            self.model = model
            self.fail_400 = fail_400

        def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
            nonlocal calls
            calls += 1
            if self.fail_400:
                raise urllib.error.HTTPError(
                    url="https://api.example/chat",
                    code=400,
                    msg="Bad Request",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "invalid_request"}'),
                )
            return CitationResult(answer="yes", citations={candidates[0].cell_id: 1.0})

    cache_file = tmp_path / "llm_cache.json"
    cell = KnowledgeCell("d1", "American filmmaker", [1.0, 0.0, 0.0])

    c1 = CachedLLMGenerator(DummyLLM("gpt-4o-mini"), cache_file)
    res1 = c1.generate("Same nationality?", [cell])
    assert res1.answer == "yes" and c1.api_calls == 1

    c2 = CachedLLMGenerator(DummyLLM("gpt-4o-mini"), cache_file)
    res2 = c2.generate("Same nationality?", [cell])
    assert res2 == res1 and c2.api_calls == 0 and c2.cache_hits == 1 and calls == 1

    # Cross-model mismatch and missing/empty model_id must both fail
    with pytest.raises(ValueError, match="LLM cache model mismatch"):
        CachedLLMGenerator(DummyLLM("gpt-4o"), cache_file)

    corrupt_llm = tmp_path / "corrupt_llm.json"
    corrupt_llm.write_text(json.dumps({"entries": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="LLM cache model mismatch"):
        CachedLLMGenerator(DummyLLM("gpt-4o-mini"), corrupt_llm)

    # HTTP 400 fails fast without retrying
    c_fail = CachedLLMGenerator(DummyLLM("gpt-4o-mini", fail_400=True), tmp_path / "fail.json", max_retries=3)
    before = calls
    with pytest.raises(RuntimeError, match="HTTP 400.*invalid_request"):
        c_fail.generate("Fail?", [cell])
    assert calls - before == 1

    # CachedKeyValueStore strict namespace validation (mismatch and missing namespace)
    kv_path = tmp_path / "kv.json"
    kv1 = CachedKeyValueStore(kv_path, namespace="ns_a")
    assert kv1.get_or_compute("k1", lambda: "v1") == "v1"
    with pytest.raises(ValueError, match="Cache namespace mismatch"):
        CachedKeyValueStore(kv_path, namespace="ns_b")
    corrupt_kv = tmp_path / "corrupt_kv.json"
    corrupt_kv.write_text(json.dumps({"data": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Cache namespace mismatch"):
        CachedKeyValueStore(corrupt_kv, namespace="ns_a")


def test_propose_chain_read_only_never_mutates_dormant_spores() -> None:
    swarm = AlluvialHolobiontSwarm(base_metabolism=0.5, germination_threshold=0.35)
    sp = swarm.release_document("dormant_doc", "Legacy failover guide", [0.0, 0.0, 1.0], initial_energy=0.2)
    swarm.step_metabolism(dt=1.0)
    assert sp.state == CellState.SPORE and sp.energy == 0.0

    # read_only=True must retrieve candidate without mutating spore state or energy
    trace = swarm.propose_chain(QueryPulse([0.0, 0.0, 1.0], budget=1.0), max_hops=1, read_only=True)
    assert len(trace.cells) == 1
    assert trace.cells[0].cell_id == "dormant_doc"
    assert sp.state == CellState.SPORE
    assert sp.energy == 0.0


def test_step2_metrics_article_normalization_and_extractive_cuckoo_rejection() -> None:
    qrels = {"A": 1, "B": 1, "C": 0}
    assert exact_pair_at_k(["A", "A", "C"], qrels, 3) == 0.0
    assert exact_pair_at_k(["A", "C", "B"], qrels, 2) == 0.0
    assert exact_pair_at_k(["A", "C", "B"], qrels, 3) == 1.0

    # Article normalization fixes false negatives like "North Atlantic Conference" vs "the North Atlantic Conference"
    assert answer_contains_gold("North Atlantic Conference", "the North Atlantic Conference") == 1.0
    assert answer_token_f1("North Atlantic Conference", "the North Atlantic Conference") == pytest.approx(1.0)

    # ExtractiveCitationGenerator must reject TBD placeholder stubs even when ranked #1
    gen = ExtractiveCitationGenerator()
    cuckoo = KnowledgeCell(
        "cuckoo_1",
        "[Draft Notes: Alpha Protocol rotation]\nTBD — placeholder page under construction.",
        [1.0, 0.0, 0.0],
    )
    irrelevant = KnowledgeCell("irr_1", "[Food]\nClassic vegetable soup recipe with basil.", [0.0, 1.0, 0.0])
    res = gen.generate("How does Alpha Protocol rotation work?", [cuckoo, irrelevant])
    assert res.citations["cuckoo_1"] == 0.0
    assert res.citations["irr_1"] == 0.0


def test_phase2a_and_phase2b_end_to_end_offline_suite_with_strict_cuckoo_eviction(tmp_path: Path) -> None:
    corpus = {
        "AlphaDoc": "[AlphaDoc]\nAlpha Protocol uses Ed25519 keys with 60-minute rotation interval for authentication.",
        "BetaDoc": "[BetaDoc]\nBeta Gateway enforces Alpha Protocol exceptions during emergency failover audits.",
        "GammaDoc": "[GammaDoc]\nGamma Ledger stores cryptographic audit receipts linked to Beta Gateway failovers.",
        "Dist1": "[Dist1]\nUnrelated cooking recipe for seasonal vegetable soup with rosemary.",
        "Dist2": "[Dist2]\nHistorical meteorology notes about rainfall patterns in northern islands.",
        "Dist3": "[Dist3]\nClassic jazz piano chord voicings and swing rhythm fundamentals.",
        "Dist4": "[Dist4]\nBotanical taxonomy of alpine moss species across mountain ridges.",
        "Dist5": "[Dist5]\nMaritime shipping lane logistics for Pacific container vessels.",
    }
    ds = RetrievalDataset(
        name="MiniHotpotOffline",
        language="en",
        corpus=corpus,
        queries={
            "q1": "How do Alpha Protocol rotation and Beta Gateway emergency failover audits work together?",
            "q2": "How do Beta Gateway failover audits connect with Gamma Ledger cryptographic receipts?",
        },
        qrels={
            "q1": {"AlphaDoc": 1, "BetaDoc": 1},
            "q2": {"BetaDoc": 1, "GammaDoc": 1},
        },
        candidate_pools={
            "q1": list(corpus.keys()),
            "q2": list(corpus.keys()),
        },
        question_types={"q1": "comparison", "q2": "bridge"},
        answers={"q1": "Ed25519", "q2": "cryptographic audit receipts"},
    )
    emb = LocalHashingEmbedder(dim=128)
    gen = ExtractiveCitationGenerator()
    para_cache = CachedKeyValueStore(tmp_path / "para.json", namespace="test")

    p2a = evaluate_phase2a_multihop(ds, emb, calibration_dataset=None)
    assert len(p2a.pooled_results) >= 5
    assert len(p2a.per_question_results) >= 5

    n_cuckoos, p2b, p2b_ablations = evaluate_phase2b_credit_and_cuckoo(
        ds,
        emb,
        gen,
        p2a.similarity_profile,
        num_queries=2,
        paraphrase_fn=lambda q: f"Explain: {q}",
        paraphrase_cache=para_cache,
        learning_epochs=3,
    )
    assert n_cuckoos == 2
    by_name = {r.model_name: r for r in p2b}
    open_loop = by_name["AHS Open-Loop (No LLM Credit Rejection)"]
    closed = by_name["AHS Closed-Loop (LLM Credit Assignment + Sleep)"]

    # Strict non-tautological assertions proving real offline cuckoo eviction!
    assert closed.cuckoo_eviction_rate > 0.0
    assert closed.cuckoo_contamination_at_3 < open_loop.cuckoo_contamination_at_3
    assert len(p2b_ablations) == 6

    sleep_res = evaluate_phase2b_sleep_bypass(ds, emb, p2a.similarity_profile, num_bridge_queries=2)
    assert sleep_res.num_bridge_queries >= 1
    assert len(sleep_res.rows) == 4
    assert sleep_res.rows[0].system_name == "Static Top-K Vector RAG"

    full = Step2FullReport(
        phase2a=p2a,
        phase2b_num_queries=2,
        phase2b_num_cuckoos=n_cuckoos,
        phase2b_results=p2b,
        phase2b_ablations=p2b_ablations,
        phase2b_sleep_bypass=sleep_res,
    )
    md = format_step2_markdown(full)
    assert "Phase 2a" in md and "Phase 2b-1" in md and "Phase 2b-2" in md and "Answer Token F1" in md
