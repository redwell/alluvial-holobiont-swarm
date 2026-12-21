"""Offline deterministic unit tests for Bench Step 2/4 (HotpotQA loader, LLM cache, Phase 2a/2b)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence
import urllib.error

import numpy as np
import pytest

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
)
from ahs.benchmarks.datasets import _parse_hotpotqa_rows
from ahs.benchmarks.step2_multihop import Step2FullReport
from ahs.embeddings import LocalHashingEmbedder
from ahs.llm import CitationResult, ExtractiveCitationGenerator, LLMGenerator
from ahs.models import KnowledgeCell


def test_hotpotqa_parser_extracts_supporting_facts_and_filters_incomplete() -> None:
    rows = [
        {
            "id": "hp1",
            "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
            "answer": "yes",
            "type": "comparison",
            "supporting_facts": {"title": ["Scott Derrickson", "Ed Wood"], "sent_id": [0, 0]},
            "context": {
                "title": ["Scott Derrickson", "Ed Wood", "Ed Wood (film)"],
                "sentences": [
                    ["Scott Derrickson is an American director."],
                    ["Ed Wood was an American filmmaker."],
                    ["Ed Wood is a 1994 biographical comedy-drama film."],
                ],
            },
        },
        # Invalid single-fact row should be filtered out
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
    assert ds.qrels["hp1"] == {"Scott Derrickson": 1, "Ed Wood": 1}
    assert ds.candidate_pools["hp1"] == ["Scott Derrickson", "Ed Wood", "Ed Wood (film)"]
    assert ds.question_types["hp1"] == "comparison"
    assert ds.answers["hp1"] == "yes"


def test_cached_llm_generator_persists_verifies_model_and_fails_fast_on_400(tmp_path: Path) -> None:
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
    assert res1.answer == "yes"
    assert c1.api_calls == 1

    # Reloaded cache must return identical result with 0 API calls
    c2 = CachedLLMGenerator(DummyLLM("gpt-4o-mini"), cache_file)
    res2 = c2.generate("Same nationality?", [cell])
    assert res2 == res1
    assert c2.api_calls == 0
    assert c2.cache_hits == 1
    assert calls == 1

    # Cross-model mismatch must raise ValueError
    with pytest.raises(ValueError, match="LLM cache model mismatch"):
        CachedLLMGenerator(DummyLLM("gpt-4o"), cache_file)

    # HTTP 400 must fail fast without retrying
    c_fail = CachedLLMGenerator(DummyLLM("gpt-4o-mini", fail_400=True), tmp_path / "fail.json", max_retries=3)
    before_calls = calls
    with pytest.raises(RuntimeError, match="HTTP 400.*invalid_request"):
        c_fail.generate("Fail?", [cell])
    assert calls - before_calls == 1


def test_step2_metrics_exact_pair_and_answer_matching() -> None:
    qrels = {"A": 1, "B": 1, "C": 0}
    assert exact_pair_at_k(["A", "A", "C"], qrels, 3) == 0.0
    assert exact_pair_at_k(["A", "C", "B"], qrels, 2) == 0.0
    assert exact_pair_at_k(["A", "C", "B"], qrels, 3) == 1.0
    assert answer_contains_gold("Both Scott Derrickson and Ed Wood were American, so yes.", "yes") == 1.0
    assert answer_token_f1("American filmmaker", "American") > 0.5


def test_phase2a_and_phase2b_end_to_end_offline_suite(tmp_path: Path) -> None:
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

    n_cuckoos, p2b = evaluate_phase2b_credit_and_cuckoo(
        ds,
        emb,
        gen,
        p2a.similarity_profile,
        num_queries=2,
        paraphrase_fn=lambda q: f"Explain: {q}",
        paraphrase_cache=para_cache,
        learning_epochs=2,
    )
    assert n_cuckoos == 2
    by_name = {r.model_name: r for r in p2b}
    closed = by_name["AHS Closed-Loop (LLM Credit Assignment + Sleep)"]
    static_r = by_name["Static Top-K Vector RAG (Unlearned)"]
    assert closed.cuckoo_eviction_rate >= static_r.cuckoo_eviction_rate

    sleep_res = evaluate_phase2b_sleep_bypass(ds, emb, p2a.similarity_profile, num_triplets=1)
    assert sleep_res.num_triplets == 1
    assert sleep_res.bypasses_created >= 1
    assert sleep_res.weak_noise_tubes_pruned >= 1

    full = Step2FullReport(
        phase2a=p2a,
        phase2b_num_queries=2,
        phase2b_num_cuckoos=n_cuckoos,
        phase2b_results=p2b,
        phase2b_sleep_bypass=sleep_res,
    )
    md = format_step2_markdown(full)
    assert "Phase 2a" in md and "Phase 2b-1" in md and "Phase 2b-2" in md
