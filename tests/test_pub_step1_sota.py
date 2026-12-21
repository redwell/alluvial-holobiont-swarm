"""Unit & integration tests for Pub Step 1/4 (Issue #26: SOTA RAG baselines + open-weight JSON parser)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from ahs.benchmarks.baselines import (
    BM25HybridRAG,
    CachedCrossEncoderReranker,
    CrossEncoderReranker,
    HybridCrossEncoderRAG,
    LexicalOverlapReranker,
    MemoryBankRAG,
    RecencyWeightedRAG,
    _tokenize_bm25,
)
from ahs.benchmarks.cache import CachedLLMGenerator
from ahs.benchmarks.datasets import RetrievalDataset
from ahs.benchmarks.pub_step1_sota import (
    AHSRerankedSystem,
    PubStep1FullReport,
    _retrieve_pub1_system,
    evaluate_pub_step1_lifecycle,
    evaluate_pub_step1_step3_drift,
    format_pub_step1_markdown,
)
from ahs.embeddings import LocalHashingEmbedder
from ahs.llm import CitationResult, ExtractiveCitationGenerator, LLMGenerator, parse_json_citation_with_status
from ahs.models import KnowledgeCell, normalize
from ahs.swarm import AlluvialHolobiontSwarm


def test_bm25_tokenizer_handles_english_and_japanese() -> None:
    en = _tokenize_bm25("Protocol RV-402 reduces IL-6 inflammation.")
    assert "protocol" in en and "rv" in en and "402" in en
    ja = _tokenize_bm25("免疫細胞のアポトーシス制御")
    assert "免疫" in ja and "疫細" in ja and "アポ" in ja


def test_bm25_hybrid_and_cross_encoder_reject_tbd_stub() -> None:
    emb = LocalHashingEmbedder(dim=128)
    docs = [
        ("d_real", "[Guideline] Cardiac troponin threshold is 42 ng/L for acute myocardial injury diagnosis."),
        ("d_stub", "[Cardiac troponin threshold] TBD placeholder coming soon."),
        ("d_other", "[Botany] Photosynthesis in alpine mosses under cold stress."),
    ]
    vecs = emb.embed_texts([txt for _, txt in docs])
    items = [(did, txt, vecs[i]) for i, (did, txt) in enumerate(docs)]

    bm25 = BM25HybridRAG()
    bm25.ingest_batch(items, timestamp=0)
    q = "What is the cardiac troponin threshold for acute myocardial injury?"
    qv = emb.embed_texts([q])[0]
    res_hybrid = bm25.retrieve(qv, top_k=2, timestamp=0, query_text=q)
    assert res_hybrid[0] == "d_real"
    assert bm25.active_search_pool_size == 3

    rr = LexicalOverlapReranker()
    hce = HybridCrossEncoderRAG(rr, candidate_pool=3)
    hce.ingest_batch(items, timestamp=0)
    res_ce = hce.retrieve(qv, top_k=2, timestamp=0, query_text=q)
    assert res_ce[0] == "d_real"
    assert hce.last_rerank_candidates == 3


def test_cached_cross_encoder_persists_and_replays_offline(tmp_path: Path) -> None:
    cache_file = tmp_path / "rr_cache.json"
    inner = LexicalOverlapReranker()
    cached = CachedCrossEncoderReranker(cache_file, model_name="test/reranker", inner=inner)
    q = "troponin threshold"
    docs = ["troponin threshold 42 ng/L", "unrelated botany"]
    s1 = cached.score_pairs(q, docs)
    assert cached.cache_misses == 2
    assert cached.cache_hits == 0
    assert cache_file.exists()

    # Reload in strict cache-only mode (`inner=None`)
    replayed = CachedCrossEncoderReranker(cache_file, model_name="test/reranker", inner=None)
    s2 = replayed.score_pairs(q, docs)
    assert s2 == pytest.approx(s1)
    assert replayed.cache_hits == 2
    assert replayed.cache_misses == 0

    with pytest.raises(RuntimeError, match="cache miss"):
        replayed.score_pairs(q, ["brand new unseen document"])

    with pytest.raises(ValueError, match="model mismatch"):
        CachedCrossEncoderReranker(cache_file, model_name="other/model", inner=None)


def test_memory_bank_ebbinghaus_access_and_read_only_immutability() -> None:
    mb = MemoryBankRAG(retention_weight=0.30, init_strength=20.0, strength_step=25.0)
    v = normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    mb.ingest("old_unaccessed", "old doc", v, timestamp=0)
    mb.ingest("old_reinforced", "reinforced doc", v, timestamp=0)

    # Reinforce second doc at t=40
    mb.record_access(["old_reinforced"], timestamp=40)
    before_access = list(mb._last_access)
    before_strength = list(mb._strength)

    top = mb.retrieve(v, top_k=2, timestamp=80)
    assert top[0] == "old_reinforced"
    # Verify retrieve() never mutates state
    assert mb._last_access == before_access
    assert mb._strength == before_strength

    # Parameter validation
    with pytest.raises(ValueError):
        MemoryBankRAG(retention_weight=1.5)
    with pytest.raises(ValueError):
        MemoryBankRAG(init_strength=0.0)


def test_parse_json_citation_with_status_handles_open_weight_quirks() -> None:
    c1 = KnowledgeCell(cell_id="c1", content="Cell 1 content", core_vec=np.ones(4, dtype=np.float32), origin_id="c1")
    c2 = KnowledgeCell(cell_id="c2", content="Cell 2 content", core_vec=np.ones(4, dtype=np.float32), origin_id="c2")

    # Strict JSON
    res, st = parse_json_citation_with_status('{"answer": "42 mg/kg", "citations": {"c1": 0.9, "c2": 0.0}}', [c1, c2])
    assert st == "strict"
    assert res.answer == "42 mg/kg"
    assert res.citations == {"c1": 0.9, "c2": 0.0}

    # Thinking tags + prose wrapper
    raw = '<thought>Let me check c1.</thought>\nHere is the JSON:\n{"answer": "Protocol X", "citations": {"c1": 1.0}}'
    res2, st2 = parse_json_citation_with_status(raw, [c1, c2])
    assert st2 == "extracted"
    assert res2.answer == "Protocol X"
    assert res2.citations == {"c1": 1.0, "c2": 0.0}

    # Malformed non-JSON degrades gracefully without crashing
    res3, st3 = parse_json_citation_with_status("Sorry, no valid JSON here.", [c1, c2])
    assert st3 == "failed"
    assert res3.citations == {"c1": 0.0, "c2": 0.0}


def test_cached_llm_generator_replay_only_and_metadata(tmp_path: Path) -> None:
    cache_path = tmp_path / "llm.json"
    c1 = KnowledgeCell(cell_id="d1", content="Troponin threshold is 42 ng/L.", core_vec=np.ones(4, dtype=np.float32), origin_id="d1")
    gen = CachedLLMGenerator(ExtractiveCitationGenerator(), cache_path)
    out1 = gen.generate("What is the troponin threshold?", [c1])
    assert gen.cache_misses == 1

    replay = CachedLLMGenerator(None, cache_path, model_id=gen.model_id)
    out2 = replay.generate("What is the troponin threshold?", [c1])
    assert out2.answer == out1.answer
    assert out2.citations == out1.citations
    assert replay.cache_hits == 1


def _make_synthetic_dataset(n_docs: int = 36, n_queries: int = 16) -> RetrievalDataset:
    corpus = {}
    queries = {}
    qrels = {}
    topics = [
        ("cardiology", "troponin", "myocardial", "ischemia", "statin"),
        ("oncology", "checkpoint", "melanoma", "kinase", "apoptosis"),
        ("neurology", "dopamine", "synaptic", "myelin", "cortex"),
        ("immunology", "cytokine", "macrophage", "interleukin", "tcell"),
        ("nephrology", "glomerular", "creatinine", "renin", "tubule"),
        ("pulmonology", "alveolar", "surfactant", "bronchial", "hypoxia"),
        ("hematology", "platelet", "fibrinogen", "erythroid", "marrow"),
        ("endocrinology", "insulin", "cortisol", "thyroid", "pituitary"),
    ]
    for i in range(n_docs):
        t = topics[i % len(topics)]
        did = f"doc_{i:03d}"
        corpus[did] = (
            f"Study {i} on {t[0]} {t[1]} pathway.\n"
            f"Clinical cohort {i} measured {t[1]} and {t[2]} levels under {t[3]} therapy with {t[4]} marker {10 + i} mg/dL."
        )
    for qi in range(n_queries):
        t = topics[qi % len(topics)]
        qid = f"q_{qi:03d}"
        did = f"doc_{qi:03d}"
        queries[qid] = f"How does {t[1]} regulate {t[2]} under {t[3]} in {t[0]} cohort {qi}?"
        qrels[qid] = {did: 1}
    return RetrievalDataset(name="Synthetic-Bio", language="en", corpus=corpus, queries=queries, qrels=qrels)


def test_pub_step1_lifecycle_and_drift_end_to_end_offline() -> None:
    ds = _make_synthetic_dataset(n_docs=32, n_queries=16)
    emb = LocalHashingEmbedder(dim=128)
    gen = ExtractiveCitationGenerator()
    rr = LexicalOverlapReranker()

    track = evaluate_pub_step1_lifecycle(
        ds,
        ds,
        emb,
        gen,
        rr,
        track_label="Test Offline",
        llm_model_label="extractive",
        num_routine=4,
        num_revised=3,
        num_black_swan=3,
        phase1_epochs=2,
        phase2_epochs=2,
        reranker_candidate_pool=8,
        seed=42,
    )
    assert track.zero_leak_overlaps == 0
    assert track.read_only_immutability_verified is True
    assert track.tla_invariant_checks_passed == track.tla_invariant_checks_total
    assert len(track.results) == 9
    names = [r.model_name for r in track.results]
    assert "BM25 + Dense Hybrid (RRF)" in names
    assert "MemoryBank (Ebbinghaus)" in names
    assert any(n.startswith("Hybrid + Reranker") for n in names)
    assert any(n.startswith("AHS [Lean] + Reranker") for n in names)

    drift = evaluate_pub_step1_step3_drift(
        ds,
        ds,
        emb,
        gen,
        rr,
        num_topics=6,
        epochs_per_stage=1,
        reranker_candidate_pool=8,
        seed=42,
    )
    assert drift.train_eval_disjoint_verified is True
    assert len(drift.rows) == 5

    md = format_pub_step1_markdown(PubStep1FullReport(track_a=track, track_b=track, step3_drift=drift))
    assert "BM25 + Dense Hybrid (RRF)" in md
    assert "MemoryBank (Ebbinghaus)" in md
    assert "extractive" in md


class _MockTelemetryGenerator(LLMGenerator):
    model = "mock-open-weight"

    def __init__(self, *, fail_json: bool = False) -> None:
        self.fail_json = fail_json
        self.total_calls = 0
        self.json_strict = 0
        self.json_extracted = 0
        self.json_failed = 0
        self.total_gen_ms = 0.0

    def generate(self, question: str, candidates: list[KnowledgeCell]) -> CitationResult:
        self.total_calls += 1
        self.total_gen_ms += 100.0
        if self.fail_json:
            self.json_failed += 1
            return CitationResult(answer="bad", citations={c.cell_id: 0.0 for c in candidates})
        self.json_strict += 1
        return CitationResult(answer="ok", citations={c.cell_id: 1.0 for c in candidates})

    def telemetry_dict(self) -> dict[str, object]:
        valid = self.json_strict + self.json_extracted
        return {
            "model": self.model,
            "precision": "nf4",
            "device": "MockGPU",
            "total_calls": self.total_calls,
            "json_strict": self.json_strict,
            "json_extracted": self.json_extracted,
            "json_failed": self.json_failed,
            "json_valid_rate": (valid / float(self.total_calls)) if self.total_calls > 0 else 1.0,
            "avg_gen_ms_per_call": (self.total_gen_ms / float(self.total_calls)) if self.total_calls > 0 else 0.0,
        }


def test_cached_llm_generator_preserves_and_accumulates_telemetry_across_resumes(tmp_path: Path) -> None:
    cache_path = tmp_path / "open_llm.json"
    c1 = KnowledgeCell(cell_id="d1", content="Doc 1", core_vec=np.ones(4, dtype=np.float32), origin_id="d1")
    c2 = KnowledgeCell(cell_id="d2", content="Doc 2", core_vec=np.ones(4, dtype=np.float32), origin_id="d2")

    # Session 1: 1 strict call
    g1 = CachedLLMGenerator(_MockTelemetryGenerator(fail_json=False), cache_path)
    g1.generate("q1", [c1])
    assert g1.metadata["total_calls"] == 1
    assert g1.metadata["json_strict"] == 1
    assert g1.metadata["json_valid_rate"] == pytest.approx(1.0)

    # Session 2: 0-miss re-run + explicit save_cache() must NOT wipe persisted GPU telemetry!
    g2 = CachedLLMGenerator(_MockTelemetryGenerator(fail_json=False), cache_path)
    g2.generate("q1", [c1])
    g2.save_cache()
    assert g2.cache_hits == 1 and g2.cache_misses == 0
    assert g2.metadata["total_calls"] == 1
    assert g2.metadata["json_strict"] == 1
    assert g2.metadata["avg_gen_ms_per_call"] == pytest.approx(100.0)

    # Session 3: 1 additional failed call accumulates cleanly (2 total, 1 strict, 1 failed -> 50%)
    g3 = CachedLLMGenerator(_MockTelemetryGenerator(fail_json=True), cache_path)
    g3.generate("q2", [c2])
    assert g3.metadata["total_calls"] == 2
    assert g3.metadata["json_strict"] == 1
    assert g3.metadata["json_failed"] == 1
    assert g3.metadata["json_valid_rate"] == pytest.approx(0.5)


def test_edge_cases_top_k_non_positive_empty_corpus_missing_query_text_and_nan_guards(tmp_path: Path) -> None:
    v = normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    rr = LexicalOverlapReranker()

    # NaN / Inf / invalid parameter guards
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            BM25HybridRAG(k1=bad)
        with pytest.raises(ValueError):
            RecencyWeightedRAG(recency_weight=bad)
    with pytest.raises(ValueError):
        BM25HybridRAG(b=1.5)
    with pytest.raises(ValueError):
        HybridCrossEncoderRAG(rr, candidate_pool=0)

    # Empty corpus retrieval
    bm25_empty = BM25HybridRAG()
    hce_empty = HybridCrossEncoderRAG(rr, candidate_pool=5)
    mb_empty = MemoryBankRAG()
    for ret in (bm25_empty, hce_empty, mb_empty):
        assert ret.retrieve(v, top_k=3, query_text="test") == []
        picked, _, _, _, _, n_rr = _retrieve_pub1_system(ret, v, "test", top_k=3, timestamp=0)
        assert picked == [] and n_rr == 0

    # Non-positive top_k (0 and -1) and missing/empty query_text fallback
    hce = HybridCrossEncoderRAG(rr, candidate_pool=5)
    hce.ingest("d1", "cardiac troponin threshold 42", v, timestamp=0)
    hce.ingest("d2", "botany moss cold stress", v, timestamp=0)
    for k in (0, -1):
        assert hce.retrieve(v, top_k=k, query_text="troponin") == []
        picked, _, _, _, _, n_rr = _retrieve_pub1_system(hce, v, "troponin", top_k=k, timestamp=0)
        assert picked == [] and n_rr == 0

    picked_none, _, _, _, _, n_rr_none = _retrieve_pub1_system(hce, v, None, top_k=2, timestamp=0)
    assert len(picked_none) == 2 and n_rr_none == 0
    picked_empty, _, _, _, _, n_rr_empty = _retrieve_pub1_system(hce, v, "", top_k=2, timestamp=0)
    assert len(picked_empty) == 2 and n_rr_empty == 0

    # AHSRerankedSystem: top_k <= 0 guard AND fallback to KnowledgeCell.content when doc_texts is empty
    sw = AlluvialHolobiontSwarm(canopy_absorption_threshold=0.1, germination_threshold=0.1)
    sw.release_document("d1", "cardiac troponin threshold 42", v, initial_energy=1.0)
    sw.release_document("d2", "botany moss cold stress", v, initial_energy=1.0)
    ahs_rr = AHSRerankedSystem(sw, rr, doc_texts={}, candidate_hops=3)
    for k in (0, -1):
        p, _, _, _, _, nr = ahs_rr.retrieve_with_telemetry(v, "troponin", top_k=k)
        assert p == [] and nr == 0
    p_ok, _, _, _, _, _ = ahs_rr.retrieve_with_telemetry(v, "cardiac troponin", top_k=2)
    assert p_ok and p_ok[0] == "d1"

    # CachedCrossEncoderReranker rejects NaN scores
    class _NanReranker(CrossEncoderReranker):
        model_name = "nan-reranker"

        def score_pairs(self, query_text: str, doc_texts: list[str]) -> list[float]:
            return [float("nan") for _ in doc_texts]

    c_rr = CachedCrossEncoderReranker(tmp_path / "nan.json", model_name="nan-reranker", inner=_NanReranker())
    with pytest.raises(ValueError, match="non-finite"):
        c_rr.score_pairs("q", ["doc"])

    # Unclosed truncated <thought> tag handled cleanly
    c_cell = KnowledgeCell(cell_id="c1", content="Doc", core_vec=v, origin_id="c1")
    res_trunc, st_trunc = parse_json_citation_with_status(
        '{"answer": "42", "citations": {"c1": 1.0}}<thought>truncated reasoning...', [c_cell]
    )
    assert st_trunc == "strict" and res_trunc.answer == "42"
