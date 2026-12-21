"""Offline deterministic unit & invariant tests for Bench Step 3/4 (Issue #12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pytest

from ahs.benchmarks.cache import CachedKeyValueStore, CachedLLMGenerator
from ahs.benchmarks.datasets import RetrievalDataset
from ahs.benchmarks.real_eval import SimilarityProfile, profile_similarity_distribution
from ahs.benchmarks.step3_drift_speciation import (
    _call_openai_json_prompt,
    evaluate_phase3a_vocab_drift,
    evaluate_phase3b_honesty_spring_pareto,
    evaluate_phase3b_polysemous_speciation,
    format_step3_markdown,
    offline_phase3a_eval_stages,
    offline_phase3a_train_stages,
    offline_phase3b_context_shift,
    Step3FullReport,
)
from ahs.embeddings import LocalHashingEmbedder
from ahs.llm import CitationResult, ExtractiveCitationGenerator, LLMGenerator, _parse_json_citation_response
from ahs.models import CellState, KnowledgeCell, QueryPulse, normalize
from ahs.storage import SwarmSnapshotStore
from ahs.swarm import AlluvialHolobiontSwarm
from test_tla_invariants import _assert_tla_safety_invariants


def _make_anisotropic_basis(dim: int = 128, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal (cone_axis, u_doc, u_a, u_b) vectors in R^dim."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(4, dim)).astype(np.float32)
    # Gram-Schmidt orthonormalization
    basis: List[np.ndarray] = []
    for row in mat:
        v = row.copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        basis.append(normalize(v))
    return basis[0], basis[1], basis[2], basis[3]


def test_anisotropic_cone_bipolar_speciation_vs_unimodal_and_paraphrase_controls() -> None:
    """Verify parallel-transported orthogonal bipolar bounce triggers on 1:1 & 3:1 anisotropic
    polysemous traffic while staying strictly zero-split on unidirectional shift and paraphrase jitter.
    """
    cone, u_doc, u_a, u_b = _make_anisotropic_basis(dim=128, seed=2026)
    # Strong common cone (0.60) + doc direction + orthogonal context axes A and B
    k_doc = normalize(0.60 * cone + 0.80 * u_doc)
    q_a = normalize(0.60 * cone + 0.35 * u_doc + 0.72 * u_a)
    q_b = normalize(0.60 * cone + 0.35 * u_doc + 0.72 * u_b)

    # 1) 1:1 Symmetric polysemous traffic MUST speciate with split axis aligned to (q_a - q_b)
    sw_sym = AlluvialHolobiontSwarm(enable_speciation=True, cone_preserving=True, global_cone_axis=cone)
    sw_sym.release_document("poly_doc", "Dual-role document", k_doc, initial_energy=1.2)
    for step in range(10):
        q = q_a if step % 2 == 0 else q_b
        sw_sym.dispatch_query(QueryPulse(q, budget=1.2), max_hops=1)
    assert len(sw_sym.cells) >= 2, "Expected clonal speciation under 1:1 anisotropic polysemous traffic"
    clones = [c for c in sw_sym.cells.values() if c.state == CellState.ACTIVE]
    diff_axis = normalize(q_a - q_b)
    projs = [float(np.dot(c.receptor_vec, diff_axis)) for c in clones]
    assert max(projs) - min(projs) > 0.25, "Clones must specialize toward opposing contexts (q_a - q_b)"

    # 2) 3:1 Asymmetric polysemous traffic MUST also speciate
    sw_asym = AlluvialHolobiontSwarm(enable_speciation=True, cone_preserving=True, global_cone_axis=cone)
    sw_asym.release_document("poly_doc", "Dual-role document", k_doc, initial_energy=1.2)
    for cycle in range(4):
        for _ in range(3):
            sw_asym.dispatch_query(QueryPulse(q_a, budget=1.2), max_hops=1)
        sw_asym.dispatch_query(QueryPulse(q_b, budget=1.2), max_hops=1)
    assert len(sw_asym.cells) >= 2, "Expected clonal speciation under 3:1 asymmetric polysemous traffic"

    # 3) Unidirectional vocabulary shift (4A -> 12B) MUST NOT falsely speciate
    sw_uni = AlluvialHolobiontSwarm(enable_speciation=True, cone_preserving=True, global_cone_axis=cone)
    sw_uni.release_document("uni_doc", "Unidirectional shift doc", k_doc, initial_energy=1.2)
    for _ in range(4):
        sw_uni.dispatch_query(QueryPulse(q_a, budget=1.2), max_hops=1)
    for _ in range(12):
        sw_uni.dispatch_query(QueryPulse(q_b, budget=1.2), max_hops=1)
    assert len(sw_uni.cells) == 1, f"Unidirectional shift falsely speciated: {list(sw_uni.cells.keys())}"

    # 4) Fixed high-cosine paraphrase ping-pong (cos = 0.85 and cos = 0.89 alternated 16x!) MUST NOT falsely speciate
    for target_cos in (0.85, 0.89):
        sin_theta = float(np.sqrt(1.0 - target_cos * target_cos))
        q_p1 = q_a
        # Construct deterministic paraphrase vector with exact cosine = target_cos to q_a
        u_orth = normalize(u_b - float(np.dot(u_b, q_a)) * q_a)
        q_p2 = normalize(target_cos * q_a + sin_theta * u_orth)
        assert float(np.dot(q_p1, q_p2)) == pytest.approx(target_cos, abs=1e-4)

        sw_pingpong = AlluvialHolobiontSwarm(enable_speciation=True, cone_preserving=True, global_cone_axis=cone)
        sw_pingpong.release_document("para_doc", "Single-context doc", k_doc, initial_energy=1.2)
        for step in range(16):
            sw_pingpong.dispatch_query(QueryPulse(q_p1 if step % 2 == 0 else q_p2, budget=1.5), max_hops=1)
        assert len(sw_pingpong.cells) == 1, (
            f"Fixed paraphrase ping-pong (cos={target_cos}) falsely speciated: {list(sw_pingpong.cells.keys())}"
        )


def test_storage_persists_and_restores_explicit_cone_axis_with_backward_compat(tmp_path: Path) -> None:
    """Verify SwarmSnapshotStore saves/restores `_explicit_cone_axis` and loads legacy snapshots."""
    cone = normalize(np.array([0.6, 0.5, 0.4, 0.3], dtype=np.float32))
    swarm = AlluvialHolobiontSwarm(global_cone_axis=cone, cone_preserving=True)
    # Small pool (< 24 docs) where auto-cone detection is disabled unless explicit axis is preserved
    swarm.release_document("d1", "Small doc 1", [1.0, 0.0, 0.0, 0.0])
    swarm.release_document("d2", "Small doc 2", [0.0, 1.0, 0.0, 0.0])

    store = SwarmSnapshotStore(tmp_path / "snap")
    store.save(swarm)
    loaded = store.load()
    assert loaded._explicit_cone_axis is not None
    assert np.allclose(loaded._explicit_cone_axis, cone, atol=1e-6)
    loaded._ensure_cache()
    assert loaded._active_cone_axis is not None
    assert np.allclose(loaded._active_cone_axis, cone, atol=1e-6)

    # Should 4: empty swarm initialized with global_cone_axis validates dimension immediately on mismatch
    sw_empty = AlluvialHolobiontSwarm(global_cone_axis=cone, cone_preserving=True)
    with pytest.raises(ValueError, match="Vector dimension mismatch"):
        sw_empty.release_document("wrong_dim", "Wrong dim", [1.0, 0.0])

    # Backward compatibility: legacy receptors.npz without `explicit_cone_axis` loads cleanly as None
    with np.load(store.state_vecs_path, allow_pickle=False) as s_npz:
        receptors = s_npz["receptors"]
        mean_shears = s_npz["mean_shears"]
        dipoles = s_npz["dipoles"]
    np.savez(store.state_vecs_path, receptors=receptors, mean_shears=mean_shears, dipoles=dipoles)
    legacy_loaded = store.load()
    assert legacy_loaded._explicit_cone_axis is None


def test_cached_llm_generator_skips_legacy_key_for_speciated_clones_and_llm_parses_origin_fallback(
    tmp_path: Path,
) -> None:
    """Verify clone candidates bypass legacy cache keys and `_parse_json_citation_response` resolves origin_id."""
    clone_cell = KnowledgeCell("doc1#clone1", "Dual-role content", [1.0, 0.0, 0.0], origin_id="doc1")

    # 1) `_parse_json_citation_response` resolves both exact cell_id and origin_id fallback
    res_exact = _parse_json_citation_response(
        json.dumps({"answer": "ok", "citations": {"doc1#clone1": 0.9}}), [clone_cell]
    )
    assert res_exact.citations["doc1#clone1"] == pytest.approx(0.9)

    res_origin = _parse_json_citation_response(
        json.dumps({"answer": "ok", "citations": {"doc1": 0.75}}), [clone_cell]
    )
    assert res_origin.citations["doc1#clone1"] == pytest.approx(0.75)

    # Should 2: malformed JSON root, non-dict citations, null, non-numeric, and NaN must never crash or award 1.0
    assert _parse_json_citation_response("[]", [clone_cell]).citations["doc1#clone1"] == 0.0
    assert _parse_json_citation_response('{"answer": "x", "citations": ["doc1"]}', [clone_cell]).citations["doc1#clone1"] == 0.0
    assert _parse_json_citation_response('{"answer": "x", "citations": {"doc1#clone1": null, "doc1": 0.6}}', [clone_cell]).citations["doc1#clone1"] == pytest.approx(0.6)
    assert _parse_json_citation_response('{"answer": "x", "citations": {"doc1#clone1": "bad"}}', [clone_cell]).citations["doc1#clone1"] == 0.0
    assert _parse_json_citation_response('{"answer": "x", "citations": {"doc1#clone1": NaN}}', [clone_cell]).citations["doc1#clone1"] == 0.0

    # Should 1: changing CITATION_PROMPT_VERSION bypasses legacy v1 fallback even for non-clone cells
    import ahs.benchmarks.cache as cache_mod
    plain_cell = KnowledgeCell("plain1", "Plain content", [1.0, 0.0, 0.0])
    v2_calls = 0

    class V2StubLLM(LLMGenerator):
        model = "stub-llm"

        def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
            nonlocal v2_calls
            v2_calls += 1
            return CitationResult(answer="v2_fresh", citations={c.cell_id: 1.0 for c in candidates})

    v2_cache = tmp_path / "v2_llm_cache.json"
    g_seed = CachedLLMGenerator(V2StubLLM(), v2_cache)
    g_seed._entries[g_seed._make_legacy_key("Q?", [plain_cell])] = {"answer": "old_v1", "citations": {"plain1": 0.2}}
    g_seed.save_cache()
    orig_ver = cache_mod.CITATION_PROMPT_VERSION
    try:
        cache_mod.CITATION_PROMPT_VERSION = "v2"
        g_v2 = CachedLLMGenerator(V2StubLLM(), v2_cache)
        res_v2 = g_v2.generate("Q?", [plain_cell])
        assert res_v2.answer == "v2_fresh" and v2_calls == 1
    finally:
        cache_mod.CITATION_PROMPT_VERSION = orig_ver

    # 2) CachedLLMGenerator must NOT hit legacy key when a candidate has origin_id != cell_id
    calls = 0

    class StubLLM(LLMGenerator):
        model = "stub-llm"

        def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
            nonlocal calls
            calls += 1
            return CitationResult(answer="fresh", citations={c.cell_id: 1.0 for c in candidates})

    cache_path = tmp_path / "llm_cache.json"
    gen = CachedLLMGenerator(StubLLM(), cache_path)
    legacy_key = gen._make_legacy_key("Q?", [clone_cell])
    gen._entries[legacy_key] = {"answer": "stale_legacy", "citations": {"doc1#clone1": 0.1}}
    gen.save_cache()

    gen2 = CachedLLMGenerator(StubLLM(), cache_path)
    out = gen2.generate("Q?", [clone_cell])
    assert out.answer == "fresh"
    assert calls == 1 and gen2.cache_misses == 1 and gen2.cache_hits == 0


def _build_offline_drift_dataset() -> RetrievalDataset:
    corpus = {
        "d1": "TP53 mutation inhibits apoptosis in lung adenocarcinoma cells during chemotherapy.",
        "d2": "BRCA1 deficiency increases homologous recombination repair failure in ovarian tumors.",
        "d3": "Metformin treatment lowers hepatic gluconeogenesis and fasting glucose in diabetic patients.",
        "d4": "EGR2 regulates peripheral nerve myelination while Egr3 controls lymphocyte homeostasis.",
        "d5": "Statins inhibit HMGCR enzyme activity reducing LDL cholesterol plaque progression.",
        "d6": "CRISPR Cas9 ribonucleoprotein enables targeted double strand DNA cleavage in stem cells.",
        "d7": "Seasonal vegetable soup recipe with basil rosemary carrots and garlic broth.",
        "d8": "Jazz piano swing rhythm voicings and chord progressions in bebop standards.",
    }
    queries = {
        "q1": "TP53 mutation inhibits apoptosis in lung cells.",
        "q2": "BRCA1 deficiency increases DNA repair failure in ovarian tumors.",
        "q3": "Metformin treatment decreases hepatic glucose production in diabetic patients.",
        "q4a": "EGR2 regulates peripheral nerve myelination.",
        "q4b": "Egr3 controls immune lymphocyte homeostasis.",
        "q5": "Statins inhibit HMGCR reducing LDL cholesterol.",
    }
    qrels = {
        "q1": {"d1": 1},
        "q2": {"d2": 1},
        "q3": {"d3": 1},
        "q4a": {"d4": 1},
        "q4b": {"d4": 1},
        "q5": {"d5": 1},
    }
    return RetrievalDataset(name="OfflineSciMini", language="en", corpus=corpus, queries=queries, qrels=qrels)


def test_phase3a_strict_train_eval_separation_and_read_only_immutability(tmp_path: Path) -> None:
    """Verify Phase 3a enforces strict train/eval disjointness and produces complete ablation & markdown."""
    ds = _build_offline_drift_dataset()
    emb = LocalHashingEmbedder(dim=128)
    gen = ExtractiveCitationGenerator()
    drift_cache = CachedKeyValueStore(tmp_path / "drift.json", namespace="test_p3a")

    p3a = evaluate_phase3a_vocab_drift(
        ds,
        ds,
        emb,
        gen,
        num_topics=4,
        epochs_per_stage=1,
        train_stage_fn=offline_phase3a_train_stages,
        eval_stage_fn=offline_phase3a_eval_stages,
        drift_cache=drift_cache,
    )
    assert p3a.train_eval_disjoint_verified is True
    assert len(p3a.drift_telemetry) == 4
    assert len(p3a.summary_rows) == 5
    assert len(p3a.ablation_rows) == 3
    # Verify read_only=True immutability + Should 3 sporulation zeroing of bipolar moments
    sw = AlluvialHolobiontSwarm(base_metabolism=0.5, germination_threshold=0.2)
    c = sw.release_document("sp", "Dormant", [1.0, 0.0, 0.0], initial_energy=0.2)
    c.mean_shear_vec = np.array([0.3, 0.4, 0.0], dtype=np.float32)
    c.strain_dipole = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    sw.step_metabolism(dt=1.0)
    assert c.state == CellState.SPORE
    assert float(np.linalg.norm(c.mean_shear_vec)) == 0.0
    assert float(np.linalg.norm(c.strain_dipole)) == 0.0
    snap = (c.state, c.energy, c.receptor_vec.copy(), dict(c.tubes))
    sw.propose_chain(QueryPulse([1.0, 0.0, 0.0], budget=1.0), max_hops=1, read_only=True)
    assert c.state == snap[0] and c.energy == snap[1] and np.array_equal(c.receptor_vec, snap[2]) and c.tubes == snap[3]


def test_phase3b_asymmetric_traffic_clone_specialization_and_zero_duplicate_origins() -> None:
    """Verify 3:1 asymmetric polysemous traffic favors clonal speciation for minority context
    and `propose_chain` NEVER returns duplicate sibling origins.
    """
    cone, u_doc, u_a, u_b = _make_anisotropic_basis(dim=64, seed=99)
    k_poly = normalize(0.45 * cone + 0.89 * u_doc)
    q_a = normalize(0.45 * cone + 0.25 * u_doc + 0.86 * u_a)
    q_b = normalize(0.45 * cone + 0.25 * u_doc + 0.86 * u_b)

    # Add competing distractor near minority context q_b so single-cell compromise loses to it under 3:1 pull
    d_comp_b = normalize(0.45 * cone - 0.15 * u_doc + 0.88 * u_b)

    def _run(enable_spec: bool) -> tuple[AlluvialHolobiontSwarm, float, float]:
        sw = AlluvialHolobiontSwarm(
            enable_speciation=enable_spec,
            cone_preserving=True,
            global_cone_axis=cone,
            honesty_spring=0.04,
            base_metabolism=0.0,
            congestion_rent=0.0,
        )
        sw.release_document("poly", "Dual context", k_poly, initial_energy=1.2)
        sw.release_document("comp_b", "Context B competitor", d_comp_b, initial_energy=1.0)
        # 3:1 asymmetric traffic (train poly on 9x A and 3x B)
        for _ in range(3):
            for _ in range(3):
                tr = sw.propose_chain(QueryPulse(q_a, budget=1.4), max_hops=1)
                sw.settle_feedback(tr, adoption_weights={"poly": 1.0}, rejection_penalty=0.0)
            tr_b = sw.propose_chain(QueryPulse(q_b, budget=1.4), max_hops=2)
            sw.settle_feedback(tr_b, adoption_weights={"poly": 1.0, "comp_b": 0.0}, rejection_penalty=0.0)
        # Score poly on minority context q_b (best active clone score)
        poly_clones = [c for c in sw.cells.values() if c.origin_id == "poly" and c.state == CellState.ACTIVE]
        score_a = max(0.6 * float(np.dot(c.receptor_vec, q_a)) + 0.4 * float(np.dot(c.core_vec, q_a)) for c in poly_clones)
        score_b = max(0.6 * float(np.dot(c.receptor_vec, q_b)) + 0.4 * float(np.dot(c.core_vec, q_b)) for c in poly_clones)
        return sw, score_a, score_b

    sw_single, _, single_b = _run(enable_spec=False)
    sw_spec, spec_a, spec_b = _run(enable_spec=True)

    poly_clones = [c for c in sw_spec.cells.values() if c.origin_id == "poly"]
    assert len(poly_clones) >= 2
    assert spec_b > single_b, f"Expected clonal speciation to protect minority context ({spec_b:.3f} vs {single_b:.3f})"
    assert spec_a > 0.6

    # Duplicate-origin check across propose_chain(max_hops=4, read_only=True)
    for q in (q_a, q_b):
        tr = sw_spec.propose_chain(QueryPulse(q, budget=1.8), max_hops=4, read_only=True)
        origins = [c.origin_id or c.cell_id for c in tr.cells]
        assert len(origins) == len(set(origins)), f"Duplicate origin returned in chain: {origins}"


def test_phase3b_honesty_spring_kappa_monotonic_fidelity_and_intrusion_suppression(tmp_path: Path) -> None:
    """Verify `honesty_spring` kappa sweep yields monotonic core fidelity floor and full report formatting."""
    ds = _build_offline_drift_dataset()
    emb = LocalHashingEmbedder(dim=128)
    gen = ExtractiveCitationGenerator()
    drift_cache = CachedKeyValueStore(tmp_path / "drift_k.json", namespace="test_k")

    p3a = evaluate_phase3a_vocab_drift(
        ds, ds, emb, gen, num_topics=4, epochs_per_stage=1, drift_cache=drift_cache
    )
    p3b_spec = evaluate_phase3b_polysemous_speciation(
        ds, [ds], emb, gen, p3a.similarity_profile, None, num_poly_docs=1, num_mono_controls=2, drift_cache=drift_cache
    )
    p3b_kappa = evaluate_phase3b_honesty_spring_pareto(
        ds,
        emb,
        gen,
        p3a.similarity_profile,
        None,
        num_target_docs=4,
        lure_steps=4,
        kappa_values=(0.00, 0.08, 0.45),
        drift_cache=drift_cache,
    )
    fids = [r.open_min_core_fidelity for r in p3b_kappa.rows]
    assert fids[0] <= fids[1] + 1e-6 and fids[1] <= fids[2] + 1e-6
    assert fids[2] > fids[0] + 0.05

    md = format_step3_markdown(Step3FullReport(phase3a=p3a, phase3b_speciation=p3b_spec, phase3b_kappa=p3b_kappa))
    assert "Phase 3a" in md and "Phase 3b-1" in md and "Phase 3b-2" in md


def test_tla_all_safety_and_action_invariants_under_anisotropic_speciation_fuzzing() -> None:
    """Fuzz 200 interleaved operations in an anisotropic cone with active clonal speciation,
    asserting every TLA+ Safety & Action invariant holds after every single step.
    """
    rng = np.random.default_rng(1234)
    dim = 32
    cone = normalize(rng.normal(size=dim).astype(np.float32))
    swarm = AlluvialHolobiontSwarm(
        cone_preserving=True,
        global_cone_axis=cone,
        enable_speciation=True,
        max_clones_per_doc=3,
        max_tubes_per_cell=4,
        max_tube_capacity=2.5,
        base_metabolism=0.04,
        congestion_rent=0.03,
        mycelial_reflux_rate=0.20,
    )
    doc_vecs = []
    ctx_pairs = []
    for idx in range(5):
        u_d = normalize(rng.normal(size=dim).astype(np.float32))
        u_a = normalize(rng.normal(size=dim).astype(np.float32))
        u_b = normalize(rng.normal(size=dim).astype(np.float32))
        v = normalize(0.55 * cone + 0.83 * u_d)
        swarm.release_document(f"doc_{idx}", f"Anisotropic doc {idx}", v, initial_energy=1.2)
        doc_vecs.append(v)
        ctx_pairs.append((normalize(0.55 * cone + 0.35 * u_d + 0.75 * u_a), normalize(0.55 * cone + 0.35 * u_d + 0.75 * u_b)))

    pending = None
    speciated_ever = False
    for step in range(240):
        quarantined_before = {
            cid for cid, c in swarm.cells.items() if c.state == CellState.SPORE and c.rejection_count >= 2
        }
        e_before = sum(c.energy for c in swarm.cells.values())
        op = int(rng.integers(0, 6))
        if op in (0, 1, 2) and pending is None:
            pair = ctx_pairs[int(rng.integers(0, len(ctx_pairs)))]
            q = pair[step % 2]
            pending = swarm.propose_chain(QueryPulse(q, budget=1.5), max_hops=3)
        elif op in (3, 4) and pending is not None:
            weights = {p.cell.cell_id: (1.0 if rng.random() > 0.25 else 0.0) for p in pending.proposals}
            swarm.settle_feedback(pending, adoption_weights=weights, rejection_penalty=0.25)
            pending = None
        elif op == 5 and step % 4 == 0:
            swarm.step_metabolism(dt=float(rng.choice([0.5, 1.0, 2.0])))
            assert sum(c.energy for c in swarm.cells.values()) <= e_before + 1e-6
        else:
            swarm.run_sleep_replay()

        if len(swarm.cells) > 5:
            speciated_ever = True
        for cid in quarantined_before:
            assert swarm.cells[cid].state == CellState.SPORE and swarm.cells[cid].energy == 0.0
        _assert_tla_safety_invariants(swarm)

    assert speciated_ever, "Expected at least one anisotropic clonal speciation during fuzzing"


def test_openai_json_prompt_transport_sends_bytes_retries_429_and_fails_fast_on_400() -> None:
    """Verify `_call_openai_json_prompt` sends UTF-8 bytes, retries 429, and fails fast on 400."""
    import io
    import urllib.error

    attempts = 0

    def mock_retry_transport(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        nonlocal attempts
        attempts += 1
        assert isinstance(payload, bytes)
        decoded = json.loads(payload.decode("utf-8"))
        assert decoded["model"] == "gpt-4o-mini"
        if attempts == 1:
            raise urllib.error.HTTPError(url, 429, "rate_limit", {}, io.BytesIO(b"rate limit"))
        return {"choices": [{"message": {"content": '{"stage1": "ok"}'}}]}

    res = _call_openai_json_prompt(
        "test", api_key="sk-test", transport=mock_retry_transport, base_backoff_sec=0.001
    )
    assert res == {"stage1": "ok"} and attempts == 2

    bad_attempts = 0

    def mock_400_transport(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        nonlocal bad_attempts
        bad_attempts += 1
        raise urllib.error.HTTPError(url, 400, "bad_req", {}, io.BytesIO(b"invalid_request"))

    with pytest.raises(RuntimeError, match="HTTP 400"):
        _call_openai_json_prompt(
            "test", api_key="sk-test", transport=mock_400_transport, base_backoff_sec=0.001
        )
    assert bad_attempts == 1

