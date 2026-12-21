"""Offline deterministic unit & TLA+ fuzzing tests for Bench Step 4/4 (Issue #13)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from ahs.benchmarks.datasets import RetrievalDataset
from ahs.benchmarks.step4_lifecycle import (
    BlackSwanTopic,
    DynamicNoiseItem,
    RevisedTopic,
    RoutineTopic,
    Step4Scenario,
    evaluate_step4_lifecycle,
    format_real_data_summary_markdown,
    format_step4_markdown,
    validate_revised_topic,
    validate_step4_zero_leak,
)
from ahs.embeddings import LocalHashingEmbedder
from ahs.llm import ExtractiveCitationGenerator
from ahs.models import CellState, QueryPulse, normalize
from ahs.storage import SwarmSnapshotStore
from ahs.swarm import AlluvialHolobiontSwarm

sys.path.append(str(Path(__file__).parent))
from test_tla_invariants import _assert_tla_safety_invariants


def _make_cone_vec(axis: np.ndarray, ortho_dir: np.ndarray, cone_weight: float) -> np.ndarray:
    ortho = ortho_dir - float(np.dot(ortho_dir, axis)) * axis
    ortho = normalize(ortho)
    return normalize(cone_weight * axis + float(np.sqrt(max(0.0, 1.0 - cone_weight * cone_weight))) * ortho)


def test_dense_cone_canopy_transmittance_and_fast_path_skip() -> None:
    """Design §4.4 Test 1: Dense-cone canopy breakthrough + fast-path spore skip + anti-hijack."""
    rng = np.random.default_rng(2026)
    dim = 64
    axis = np.zeros(dim, dtype=np.float32)
    axis[0] = 1.0

    with pytest.raises(ValueError, match="max_energy"):
        AlluvialHolobiontSwarm(max_energy=0.0)

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.291,
        germination_threshold=0.432,
        canopy_transmittance_margin=0.12,
        spore_breakthrough_margin=0.02,
        max_energy=3.0,
        cone_preserving=True,
        global_cone_axis=axis,
    )

    # 80 unrelated ACTIVE cells in anisotropic cone (common axis 0.55 -> background cos ~0.30..0.44 > 0.291)
    bs_dir = np.zeros(dim, dtype=np.float32)
    bs_dir[1] = 1.0
    routine_dir = np.zeros(dim, dtype=np.float32)
    routine_dir[2] = 1.0

    for i in range(80):
        noise = rng.normal(size=dim).astype(np.float32)
        noise[0] = 0.0
        noise[1] = 0.0
        noise[2] = 0.0
        v = _make_cone_vec(axis, noise, cone_weight=0.55)
        swarm.release_document(f"bg_{i}", f"Background doc {i}", v, initial_energy=1.0)

    # Strong active routine document along routine_dir
    routine_vec = _make_cone_vec(axis, routine_dir, cone_weight=0.55)
    swarm.release_document("routine_active", "Routine active doc", routine_vec, initial_energy=1.0)

    # Dormant Black-Swan spore along bs_dir
    bs_vec = _make_cone_vec(axis, bs_dir, cone_weight=0.55)
    bs_cell = swarm.release_document("black_swan", "Rare runbook", bs_vec, initial_energy=0.5)
    swarm._sporulate_cell(bs_cell)
    assert bs_cell.state == CellState.SPORE

    # 1. Black-swan query: active canopy has ~0.30..0.44 > canopy_absorption_threshold (0.291)
    # but < opaque_th (0.552), so high-resonance dormant spore (~0.85) breaks through and germinates!
    bs_q = _make_cone_vec(axis, bs_dir, cone_weight=0.60)
    bs_trace = swarm.propose_chain(QueryPulse(bs_q, budget=1.15), max_hops=1, read_only=False)
    assert len(bs_trace.proposals) == 1
    assert bs_trace.proposals[0].cell.cell_id == "black_swan"
    assert bs_trace.proposals[0].germinated_from_spore is True
    assert bs_trace.spore_bank_scans == 1
    assert bs_cell.state == CellState.ACTIVE

    # Re-sporulate bs_cell and add another dormant spore for routine fast-path test
    swarm._sporulate_cell(bs_cell)
    weak_spore_dir = normalize(0.5 * routine_dir + 0.866 * bs_dir)
    weak_spore = swarm.release_document(
        "weak_spore", "Weaker dormant doc", _make_cone_vec(axis, weak_spore_dir, 0.55), initial_energy=0.5
    )
    swarm._sporulate_cell(weak_spore)

    # 2. Routine query strongly matches routine_active (>= opaque_th 0.552):
    # Fast-path skips _spore_cores completely (spore_bank_scans == 0) and zero spores germinate!
    routine_q = _make_cone_vec(axis, routine_dir, cone_weight=0.55)
    rt_trace = swarm.propose_chain(QueryPulse(routine_q, budget=1.15), max_hops=3, read_only=False)
    assert rt_trace.proposals[0].cell.cell_id == "routine_active"
    assert rt_trace.proposals[0].germinated_from_spore is False
    assert rt_trace.spore_bank_scans == 0, "Routine fast-path must skip spore bank scans"
    assert weak_spore.state == CellState.SPORE
    assert bs_cell.state == CellState.SPORE

    # 3. Anti-hijack: when active cell beats qualifying spore (within transmittance band), active wins
    hijack_swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.25,
        germination_threshold=0.35,
        canopy_transmittance_margin=0.40,
        spore_breakthrough_margin=0.02,
    )
    hijack_swarm.release_document("active_v2", "Active v2", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    sp_v1 = hijack_swarm.release_document("spore_v1", "Dormant v1", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    hijack_swarm._sporulate_cell(sp_v1)

    q_hijack = normalize(np.array([0.65, 0.50, 0.57, 0.0], dtype=np.float32))
    tr_h = hijack_swarm.propose_chain(QueryPulse(q_hijack, budget=1.0), max_hops=1, read_only=False)
    assert tr_h.proposals[0].cell.cell_id == "active_v2"
    assert sp_v1.state == CellState.SPORE
    assert sp_v1.energy == 0.0


def test_propose_chain_chosen_only_germination_and_read_only_exact_parity() -> None:
    """Design §4.4 Test 2: Single chosen spore germinates per hop; read_only=True/False exact parity."""
    def _build_swarm() -> AlluvialHolobiontSwarm:
        sw = AlluvialHolobiontSwarm(
            canopy_absorption_threshold=0.20,
            germination_threshold=0.35,
            canopy_transmittance_margin=0.20,
            spore_breakthrough_margin=0.02,
            max_germinate_per_pulse=4,
            cone_preserving=False,
        )
        sw.release_document("active_bg", "Weak active canopy", np.array([0.30, 0.0, 0.0, 0.95], dtype=np.float32))
        s1 = sw.release_document("spore_top", "Top spore", np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32))
        s2 = sw.release_document("spore_second", "Second spore", np.array([0.40, 0.91, 0.0, 0.0], dtype=np.float32))
        s3 = sw.release_document("spore_bystander", "Bystander spore", np.array([0.55, 0.55, 0.63, 0.0], dtype=np.float32))
        for sp in (s1, s2, s3):
            sw._sporulate_cell(sp)
        return sw

    q = normalize(np.array([0.85, 0.50, 0.15, 0.0], dtype=np.float32))
    pulse = QueryPulse(q, budget=1.15)

    # 1. Single-hop chosen-only check: bystander qualifying spores must stay SPORE
    sw_single = _build_swarm()
    tr1 = sw_single.propose_chain(pulse, max_hops=1, read_only=False)
    assert [p.cell.cell_id for p in tr1.proposals] == ["spore_top"]
    assert sw_single.cells["spore_top"].state == CellState.ACTIVE
    assert sw_single.cells["spore_second"].state == CellState.SPORE
    assert sw_single.cells["spore_second"].energy == 0.0
    assert sw_single.cells["spore_bystander"].state == CellState.SPORE
    assert sw_single.cells["spore_bystander"].energy == 0.0

    # 2. Multi-hop exact parity between read_only=True and read_only=False
    sw_ro = _build_swarm()
    sw_live = _build_swarm()
    tr_ro = sw_ro.propose_chain(pulse, max_hops=2, read_only=True)
    tr_live = sw_live.propose_chain(pulse, max_hops=2, read_only=False)

    assert [p.cell.cell_id for p in tr_ro.proposals] == [p.cell.cell_id for p in tr_live.proposals]
    assert [p.germinated_from_spore for p in tr_ro.proposals] == [
        p.germinated_from_spore for p in tr_live.proposals
    ]
    assert tr_ro.hops_executed == tr_live.hops_executed
    assert tr_ro.spore_bank_scans == tr_live.spore_bank_scans
    # read_only=True must never mutate spore states or energies
    for cid in ("spore_top", "spore_second", "spore_bystander"):
        assert sw_ro.cells[cid].state == CellState.SPORE
        assert sw_ro.cells[cid].energy == 0.0


def test_max_energy_homeostasis_enables_v1_to_v2_generational_turnover(tmp_path: Path) -> None:
    """Design §4.4 Test 3: max_energy cap across all entrypoints, v1->v2 turnover, and SnapshotStore round-trip."""
    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.20,
        germination_threshold=0.35,
        canopy_transmittance_margin=0.14,
        spore_breakthrough_margin=0.03,
        max_energy=2.5,
        base_metabolism=0.10,
        congestion_rent=0.25,
        rent_threshold=0.70,
        cone_preserving=False,
    )

    v1_vec = normalize(np.array([0.90, 0.0, 0.0, 0.44], dtype=np.float32))
    v2_vec = normalize(np.array([0.90, 0.44, 0.0, 0.0], dtype=np.float32))

    # release_document & release_documents_batch must cap at max_energy
    c_v1 = swarm.release_document("doc_v1", "Legacy v1 finding", v1_vec, initial_energy=9.9)
    assert c_v1.energy <= swarm.max_energy + 1e-6

    batch_cells = swarm.release_documents_batch(
        [("donor_a", "Donor A", np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))],
        initial_energy=7.5,
    )
    assert batch_cells[0].energy <= swarm.max_energy + 1e-6

    # 15 epochs of legacy queries -> v1 energy stays bounded by max_energy
    q_pre = QueryPulse(v1_vec, budget=1.5)
    for _ in range(15):
        tr = swarm.propose_chain(q_pre, max_hops=1, read_only=False)
        swarm.settle_feedback(tr, adoption_weights={"doc_v1": 1.0})
        assert c_v1.energy <= swarm.max_energy + 1e-6
        swarm.step_metabolism(dt=0.5)
        _assert_tla_safety_invariants(swarm)

    # Multi-donor Wood-Wide-Web reflux into a near-capped hub must stay <= max_energy
    batch_cells[0].tubes["doc_v1"] = 2.0
    batch_cells[0].energy = 2.5
    c_v1.energy = 2.49
    swarm.step_metabolism(dt=0.1)
    assert c_v1.energy <= swarm.max_energy + 1e-6
    _assert_tla_safety_invariants(swarm)
    batch_cells[0].tubes.clear()

    # Introduce revised v2 and settle post-revision queries rejecting v1 and adopting v2
    c_v2 = swarm.release_document("doc_v2", "2026 Revised v2 finding", v2_vec, initial_energy=0.9)
    q_post = QueryPulse(normalize(np.array([0.85, 0.48, 0.0, 0.20], dtype=np.float32)), budget=1.15)
    for _ in range(12):
        tr = swarm.propose_chain(q_post, max_hops=2, read_only=False)
        weights = {p.cell.cell_id: (1.0 if p.cell.cell_id == "doc_v2" else 0.0) for p in tr.proposals}
        swarm.settle_feedback(tr, adoption_weights=weights, rejection_penalty=0.26)
        swarm.step_metabolism(dt=1.5)
        _assert_tla_safety_invariants(swarm)

    assert c_v1.state == CellState.SPORE, "Bounded max_energy must allow legacy v1 to turn over to SPORE"
    assert c_v2.state == CellState.ACTIVE, "Revised v2 must survive without starvation"

    # Spore germination under huge budget (> max_energy) must still obey max_energy
    swarm._sporulate_cell(c_v2)
    tr_big = swarm.propose_chain(QueryPulse(v2_vec, budget=8.0), max_hops=1, read_only=False)
    assert tr_big.proposals[0].cell.cell_id == "doc_v2"
    assert c_v2.energy <= swarm.max_energy + 1e-6
    _assert_tla_safety_invariants(swarm)

    # SwarmSnapshotStore round-trip of 3 new config keys + legacy snapshot backward compatibility
    store = SwarmSnapshotStore(tmp_path / "snap_new")
    store.save(swarm)
    loaded = store.load()
    assert loaded.max_energy == pytest.approx(2.5)
    assert loaded.canopy_transmittance_margin == pytest.approx(0.14)
    assert loaded.spore_breakthrough_margin == pytest.approx(0.03)
    _assert_tla_safety_invariants(loaded)

    # Simulate legacy snapshot missing the 3 new config keys and containing unbounded energy > default 3.0
    meta = json.loads(store.state_meta_path.read_text(encoding="utf-8"))
    for k in ("max_energy", "canopy_transmittance_margin", "spore_breakthrough_margin"):
        meta["config"].pop(k, None)
    for c_meta in meta["cells"]:
        if c_meta["state"] == "ACTIVE":
            c_meta["energy"] = 9.75
    store.state_meta_path.write_text(json.dumps(meta), encoding="utf-8")

    legacy_loaded = store.load()
    assert legacy_loaded.max_energy == pytest.approx(3.0)
    assert legacy_loaded.canopy_transmittance_margin == pytest.approx(0.12)
    assert legacy_loaded.spore_breakthrough_margin == pytest.approx(0.02)
    _assert_tla_safety_invariants(legacy_loaded)


def test_step4_zero_leak_validators_and_offline_end_to_end_lifecycle() -> None:
    """Design §4.4 Test 4: Zero-leak validator assertions + offline end-to-end Step 4 pipeline."""
    valid_rev = RevisedTopic(
        qid="r1",
        q_orig="Aspirin inhibits platelet aggregation.",
        d_v1_id="d1",
        d_v2_id="d1::v2",
        title="Platelet Study",
        d_v1_text="Platelet Study\nLegacy protocol used 75 mg daily aspirin.",
        v2_doc="[2026 Revised Guideline: Platelet Study] Supersedes prior finding. Standard is Protocol RV-777.",
        gold_v2_answer="Protocol RV-777",
        stale_v1_marker="75 mg daily",
        target_aspect="updated antiplatelet dosing standard",
        pre_train_q="Aspirin inhibits platelet aggregation.",
        train_post_q="What is the 2026 revised standard for updated antiplatelet dosing standard?",
        eval_post_q="Which mandatory standard applies to updated antiplatelet dosing standard?",
    )
    validate_revised_topic(valid_rev)

    # 1. Leak of gold_v2_answer into eval_post_q must raise ValueError
    bad_eval_leak = RevisedTopic(**{**valid_rev.__dict__, "eval_post_q": "Is Protocol RV-777 required?"})
    with pytest.raises(ValueError, match="eval_post_q"):
        validate_revised_topic(bad_eval_leak)

    # 2. gold_v2_answer already present in legacy d_v1_text must raise ValueError
    bad_v1_leak = RevisedTopic(
        **{**valid_rev.__dict__, "d_v1_text": "Platelet Study\nLegacy doc already mentions Protocol RV-777."}
    )
    with pytest.raises(ValueError, match="d_v1_text"):
        validate_revised_topic(bad_v1_leak)

    # 3. Train/Eval overlap in scenario must raise ValueError
    bad_scenario = Step4Scenario(
        routine_topics=[
            RoutineTopic(
                qid="rt1",
                q_orig="Duplicate query text",
                pos_docs=["d2"],
                is_multi_doc=False,
                train_q="Duplicate query text",
                eval_q="Duplicate query text",
            )
        ],
        revised_topics=[valid_rev],
        black_swan_topics=[BlackSwanTopic(qid="bs1", eval_q="Rare crisis", pos_docs=["d3"], is_multi_doc=False)],
        cuckoo_stubs=[],
        chatter_logs=[],
    )
    with pytest.raises(ValueError, match="Train/Eval query overlap"):
        validate_step4_zero_leak(bad_scenario)

    # 4. Noise leaking Black-Swan topic must raise ValueError
    bad_noise_scenario = Step4Scenario(
        routine_topics=[],
        revised_topics=[valid_rev],
        black_swan_topics=[BlackSwanTopic(qid="bs1", eval_q="Rare crisis", pos_docs=["d3"], is_multi_doc=False)],
        cuckoo_stubs=[
            DynamicNoiseItem(doc_id="c1", kind="cuckoo", content="TBD", timestamp=88, source_qid="bs1")
        ],
        chatter_logs=[],
    )
    with pytest.raises(ValueError, match="Black-Swan"):
        validate_step4_zero_leak(bad_noise_scenario)

    # 5. Full offline end-to-end execution with LocalHashingEmbedder + ExtractiveCitationGenerator
    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}

    domains = [
        ("cardiology", "myocardial infarction troponin beta blocker electrocardiogram arrhythmia"),
        ("oncology", "melanoma checkpoint inhibitor lymphocyte immunotherapy metastasis"),
        ("neurology", "hippocampal synapse dopamine neurodegeneration cortical myelin"),
        ("virology", "coronavirus spike glycoprotein polymerase neutralizing antibody"),
        ("genetics", "crispr cas9 chromatin methylation transcriptional enhancer"),
        ("endocrinology", "insulin pancreatic islet glucagon glycemic homeostasis"),
        ("nephrology", "glomerular filtration creatinine tubular reabsorption nephron"),
        ("pulmonology", "alveolar surfactant bronchoconstriction spirometry hypoxia"),
        ("hematology", "erythropoietin hemoglobin coagulation fibrinogen platelet"),
        ("rheumatology", "synovial cytokine interleukin rheumatoid cartilage erosion"),
        ("hepatology", "hepatocyte bilirubin cirrhosis portal hypertension transaminase"),
        ("dermatology", "keratinocyte epidermal barrier psoriasis collagen dermatitis"),
        ("gastroenterology", "mucosal microbiome helicobacter intestinal permeability ulcer"),
        ("ophthalmology", "retinal photoreceptor macular degeneration intraocular optic"),
        ("orthopedics", "osteoblast trabecular bone density fracture periosteum"),
        ("immunology", "macrophage toll receptor interferon dendritic complement"),
        ("toxicology", "cytochrome hepatic clearance xenobiotic chelation antidote"),
        ("microbiology", "biofilm peptidoglycan beta lactamase quorum sensing"),
    ]
    for i, (dom, vocab) in enumerate(domains):
        did = f"doc_{i:02d}"
        corpus[did] = (
            f"{dom.title()} Study {i}\n"
            f"Focus topic {dom}: {vocab} pathway measurements confirm distinct {dom} mechanism {i}."
        )
        qid = f"q_{i:02d}"
        queries[qid] = f"How does {vocab.split()[0]} affect {vocab.split()[1]} in {dom}?"
        qrels[qid] = {did: 1}

    # Add 40 dormant background archive documents to verify search pool compression
    for j in range(40):
        did = f"archive_{j:03d}"
        corpus[did] = f"Archive Note {j}\nHistorical archival ledger record number {j} for cold storage compliance."

    eval_ds = RetrievalDataset(name="Offline-SciFact-Fixture", language="en", corpus=corpus, queries=queries, qrels=qrels)
    cal_ds = RetrievalDataset(
        name="Offline-Cal-Fixture",
        language="en",
        corpus=corpus,
        queries={f"q_{i:02d}": queries[f"q_{i:02d}"] for i in range(6)},
        qrels={f"q_{i:02d}": qrels[f"q_{i:02d}"] for i in range(6)},
    )

    report = evaluate_step4_lifecycle(
        eval_ds,
        cal_ds,
        LocalHashingEmbedder(dim=256),
        ExtractiveCitationGenerator(),
        num_routine=4,
        num_revised=4,
        num_black_swan=4,
        phase1_epochs=4,
        phase2_epochs=3,
        seed=2026,
    )

    assert report.zero_leak_overlaps == 0
    assert report.read_only_immutability_verified is True
    assert report.tla_invariant_checks_passed == report.tla_invariant_checks_total
    assert report.tla_invariant_checks_total >= 8
    assert len(report.results) == 5

    by_name = {r.model_name: r for r in report.results}
    lean = by_name["AHS [Lean: Plasticity + Immune + Spores]"]
    full = by_name["AHS [Full: + Tubes/Reflux/Sleep + Speciation]"]
    assert lean.pool_compression_rate > 0.50
    assert full.pool_compression_rate > 0.50
    assert lean.pre_crisis_spore_dormancy_rate == pytest.approx(1.0)
    assert full.pre_crisis_spore_dormancy_rate == pytest.approx(1.0)

    # Verify Cuckoo stubs were completely sporulated in AHS
    final_lean_snap = [s for s in report.timeline_snapshots if s.system_name == lean.model_name][-1]
    assert final_lean_snap.cuckoo_spore_rate == pytest.approx(1.0)

    # Verify both Markdown reports render cleanly without error
    md_step4 = format_step4_markdown(report)
    md_summary = format_real_data_summary_markdown(report)
    assert "Bench Step 4/4" in md_step4
    assert "Lean" in md_step4 and "Full" in md_step4
    assert "Go/No-Go" in md_summary
    assert "Issue #18" in md_summary and "Issue #19" in md_summary and "Issue #20" in md_summary


def test_tla_invariants_under_dynamic_document_influx_and_superbloom_fuzzing() -> None:
    """Design §4.4 Test 5: 250-step dynamic influx, superbloom, quarantine & conservation fuzzing."""
    dim = 16
    rng = np.random.default_rng(2026)
    axis = np.zeros(dim, dtype=np.float32)
    axis[0] = 1.0

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.22,
        germination_threshold=0.38,
        canopy_transmittance_margin=0.14,
        spore_breakthrough_margin=0.02,
        max_energy=3.0,
        enable_speciation=True,
        split_energy_threshold=1.2,
        split_strain_threshold=0.14,
        cone_preserving=True,
        global_cone_axis=axis,
        base_metabolism=0.08,
        congestion_rent=0.12,
    )

    for i in range(12):
        vec = _make_cone_vec(axis, rng.normal(size=dim).astype(np.float32), 0.50)
        swarm.release_document(f"init_{i}", f"Base doc {i}", vec, initial_energy=0.8)
    _assert_tla_safety_invariants(swarm)

    for step in range(250):
        # 1. Dynamic document influx (v2 revisions / noise)
        if rng.random() < 0.15:
            vec = _make_cone_vec(axis, rng.normal(size=dim).astype(np.float32), 0.50)
            init_e = float(rng.uniform(0.3, 4.5))  # deliberately includes > max_energy
            swarm.release_document(f"dyn_{step}", f"Dynamic doc {step}", vec, initial_energy=init_e)
            _assert_tla_safety_invariants(swarm)

        # 2. Query pulse (including budget > max_energy) + ImmuneQuarantineAction check
        q_vec = _make_cone_vec(axis, rng.normal(size=dim).astype(np.float32), 0.50)
        budget = float(rng.uniform(0.5, 4.5))
        quarantined_before = {
            cid for cid, c in swarm.cells.items() if c.state == CellState.SPORE and c.rejection_count >= 2
        }
        trace = swarm.propose_chain(QueryPulse(q_vec, budget=budget), max_hops=3, read_only=False)
        _assert_tla_safety_invariants(swarm)
        # ImmuneQuarantineAction: quarantined spores (rejection_count >= 2) must NEVER germinate
        for qcid in quarantined_before:
            assert swarm.cells[qcid].state == CellState.SPORE, f"Quarantined spore {qcid} germinated!"

        # 3. Credit settlement with randomized adoption weights (0.0 rejections + 1.0 adoptions)
        if trace.proposals:
            weights: dict[str, float] = {}
            for p in trace.proposals:
                r = rng.random()
                weights[p.cell.cell_id] = 0.0 if r < 0.45 else float(rng.uniform(0.5, 1.0))
            swarm.settle_feedback(trace, adoption_weights=weights)
            _assert_tla_safety_invariants(swarm)

        # 4. Metabolism: EnergyConservationAction (TotalEnergy' <= TotalEnergy)
        if rng.random() < 0.70:
            total_e_before = sum(c.energy for c in swarm.cells.values())
            dt = float(rng.choice([0.5, 1.0, 1.8, 3.0]))
            swarm.step_metabolism(dt=dt)
            total_e_after = sum(c.energy for c in swarm.cells.values())
            assert total_e_after <= total_e_before + 1e-5, (
                f"EnergyConservationAction violated in step_metabolism: {total_e_after} > {total_e_before}"
            )
            _assert_tla_safety_invariants(swarm)

        # 5. Sleep replay
        if step % 5 == 0:
            swarm.run_sleep_replay()
            _assert_tla_safety_invariants(swarm)


def test_immune_attribution_protects_compressed_bystanders_and_blocks_1strike_zombie_cuckoo() -> None:
    """Verify false-claimant attribution protects Hop-2/3 compressed-pool bystanders while
    still evicting strong false claimants (Hop-0 cuckoos & >= opaque_th stale v1) and
    preventing 1-strike dense-cone clickbait spores from zombie re-germination.
    """
    dim = 64
    axis = np.zeros(dim, dtype=np.float32)
    axis[0] = 1.0

    # Shared biomedical dense cone (||mean_doc|| ~ 0.55)
    t_topic = np.zeros(dim, dtype=np.float32)
    t_topic[1] = 1.0
    t_bystander = np.zeros(dim, dtype=np.float32)
    t_bystander[2] = 1.0
    t_bs = np.zeros(dim, dtype=np.float32)
    t_bs[3] = 1.0

    v2_vec = _make_cone_vec(axis, t_topic, 0.55)
    v1_vec = normalize(0.92 * v2_vec + 0.08 * _make_cone_vec(axis, t_bystander, 0.55))
    bystander_vec = _make_cone_vec(axis, t_bystander, 0.55)
    # Cuckoo stub mimics the query strongly (~0.84 cos) inside the dense cone (below opaque_th + 0.35 = 0.90)
    q_topic = normalize(0.95 * v2_vec + 0.05 * axis)
    cuckoo_vec = normalize(0.84 * q_topic + 0.54 * t_bs)
    bs_vec = _make_cone_vec(axis, t_bs, 0.55)

    swarm = AlluvialHolobiontSwarm(
        canopy_absorption_threshold=0.29,
        germination_threshold=0.43,
        canopy_transmittance_margin=0.12,  # opaque_th = 0.55
        spore_breakthrough_margin=0.02,
        max_energy=2.2,
        cone_preserving=True,
        global_cone_axis=axis,
        residual_damping=0.35,
        budget_decay=0.90,
        enable_speciation=False,
    )
    c_v2 = swarm.release_document("doc_v2", "Revised v2 truth", v2_vec, initial_energy=1.0)
    c_v1 = swarm.release_document("doc_v1", "Stale v1 competing claim", v1_vec, initial_energy=0.8)
    c_by = swarm.release_document("doc_bystander", "Unrelated active bystander", bystander_vec, initial_energy=0.9)
    c_ck = swarm.release_document("cuckoo_1", "TBD clickbait stub", cuckoo_vec, initial_energy=0.5)
    c_bs = swarm.release_document("bs_doc", "Black swan dormant truth", bs_vec, initial_energy=0.2)

    # Put bs_doc to sleep naturally (0 rejections)
    c_bs.state = CellState.SPORE
    c_bs.energy = 0.0
    swarm._cache_dirty = True

    # Query where doc_v2 wins Hop 0, doc_v1 is strong competing Hop 1 (>= opaque_th), bystander is weak Hop 2 (< opaque_th)
    c_ck.state = CellState.SPORE
    c_ck.energy = 0.0
    c_ck.rejection_count = 1  # Already rejected once as a false claimant and died to SPORE!
    swarm._cache_dirty = True

    tr = swarm.propose_chain(QueryPulse(q_topic, budget=1.15), max_hops=3, read_only=False)
    ids = [p.cell.cell_id for p in tr.proposals]
    assert ids[0] == "doc_v2"
    assert "doc_v1" in ids
    assert "doc_bystander" in ids

    by_energy_before = c_by.energy
    v1_energy_before = c_v1.energy
    swarm.settle_feedback(tr, adoption_weights={"doc_v2": 1.0, "doc_v1": 0.0, "doc_bystander": 0.0}, rejection_penalty=0.40)

    # 1. Innocent compressed-pool bystander (< opaque_th after Hop 0 adoption) is SPARED!
    assert c_by.rejection_count == 0
    assert c_by.energy == pytest.approx(by_energy_before, abs=1e-6)
    assert c_by.state == CellState.ACTIVE

    # 2. Strong competing stale v1 (>= opaque_th against q0) IS penalized as a false claimant!
    assert c_v1.rejection_count == 1
    assert c_v1.energy < v1_energy_before

    # 3. 1-strike rejected cuckoo spore (cos ~ 0.86 < opaque_th + 0.35 = 0.90) must NOT zombie-germinate,
    #    whereas 0-strike Black-Swan spore germinates cleanly on its crisis query!
    # Remove v2/v1 so canopy gap opens on q_topic
    c_v2.state = CellState.SPORE
    c_v2.energy = 0.0
    c_v2.rejection_count = 2
    c_v1.state = CellState.SPORE
    c_v1.energy = 0.0
    c_v1.rejection_count = 2
    swarm._cache_dirty = True

    tr_zombie = swarm.propose_chain(QueryPulse(q_topic, budget=1.15), max_hops=2, read_only=False)
    assert "cuckoo_1" not in [p.cell.cell_id for p in tr_zombie.proposals]
    assert c_ck.state == CellState.SPORE

    tr_bs = swarm.propose_chain(QueryPulse(bs_vec, budget=1.15), max_hops=2, read_only=False)
    assert tr_bs.proposals[0].cell.cell_id == "bs_doc"
    assert tr_bs.proposals[0].germinated_from_spore is True
    _assert_tla_safety_invariants(swarm)

