"""Unit & integration tests for Pub Step 2/4 (Issue #27: Stats, LongMemEval, Japanese JQaRA & Asymmetric Embedders)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from ahs.benchmarks.baselines import LexicalOverlapReranker
from ahs.benchmarks.cache import CachedEmbedder
from ahs.benchmarks.datasets import (
    LongMemEvalInstance,
    LongMemEvalSession,
    RetrievalDataset,
    parse_longmemeval_records,
)
from ahs.benchmarks.open_weight import HuggingFaceChatGenerator, _preferred_cuda_dtype
from ahs.benchmarks.pub_step2_generalization import (
    Pillar1Report,
    Pillar3JapaneseReport,
    PubStep2FullReport,
    aggregate_multiseed_tracks,
    build_japanese_step4_scenario,
    evaluate_pillar2_longmemeval,
    evaluate_pillar3_japanese_lifecycle,
    format_pub_step2_markdown,
    make_open_weight_ja_generators,
    multilingual_answer_contains_gold,
    multilingual_answer_token_f1,
    validate_japanese_step4_zero_leak,
)
from ahs.benchmarks.pub_step2_runner import main as pub_step2_runner_main
from ahs.benchmarks.stats import (
    exact_mcnemar_test,
    format_p_value,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_test,
)
from ahs.embeddings import Embedder, LocalHashingEmbedder
from ahs.llm import ExtractiveCitationGenerator


def test_paired_bootstrap_mcnemar_and_wilcoxon_exact_math() -> None:
    # 10 wins vs 0 losses: exact McNemar p = 2 * (1 / 2^10) = 2/1024 = 0.001953125
    a = [1.0] * 10 + [0.0] * 5
    b = [0.0] * 10 + [0.0] * 5
    mc = exact_mcnemar_test(a, b)
    assert mc.n10_a_wins == 10 and mc.n01_b_wins == 0
    assert mc.p_value_exact == pytest.approx(2.0 / 1024.0)

    # Zero discordant pairs -> exact p = 1.0
    mc_zero = exact_mcnemar_test([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
    assert mc_zero.discordant == 0 and mc_zero.p_value_exact == 1.0

    # Large discordant count (>= 1024) must NOT raise OverflowError
    mc_huge = exact_mcnemar_test([1.0] * 1100, [0.0] * 1100)
    assert mc_huge.discordant == 1100
    assert 0.0 <= mc_huge.p_value_exact < 1e-100

    boot = paired_bootstrap_ci(a, b, n_resamples=4000, seed=7)
    assert boot.delta_mean == pytest.approx(10.0 / 15.0)
    assert boot.ci_low > 0.35 and boot.ci_high <= 1.0
    assert 0.0 < boot.p_value_two_sided < 0.01  # finite-sample floor > 0

    # Constant non-zero diffs on small N=2 must NOT return p=0.0 (<0.0001***)
    boot_small_const = paired_bootstrap_ci([1.0, 1.0], [0.0, 0.0], n_resamples=1000, seed=7)
    assert boot_small_const.p_value_two_sided == pytest.approx(0.5)
    boot_zero_const = paired_bootstrap_ci([1.0, 1.0], [1.0, 1.0], n_resamples=1000, seed=7)
    assert boot_zero_const.p_value_two_sided == 1.0

    # Exact Wilcoxon for n_nz=6 strictly increasing positive diffs: W- = 0 -> p = 2 / 64 = 0.03125
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [0.0] * 6
    wc = wilcoxon_signed_rank_test(x, y)
    assert wc.method == "exact"
    assert wc.w_minus == 0.0
    assert wc.p_value == pytest.approx(2.0 / 64.0)

    # Exact Wilcoxon WITH TIES at small n_nz=4 (4 tied wins of +0.5 -> exact p = 2 / 2^4 = 0.125)
    wc_ties = wilcoxon_signed_rank_test([0.5, 0.5, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0])
    assert wc_ties.method == "exact"
    assert wc_ties.n_nonzero == 4
    assert wc_ties.p_value == pytest.approx(2.0 / 16.0)

    # All-zero diffs -> exact p = 1.0
    wc_zero = wilcoxon_signed_rank_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert wc_zero.method == "exact" and wc_zero.n_nonzero == 0 and wc_zero.p_value == 1.0

    # Normal approx path for n_nz > 25
    x_big = [float(i + 1) for i in range(30)]
    y_big = [0.0] * 30
    wc_big = wilcoxon_signed_rank_test(x_big, y_big)
    assert wc_big.method == "normal_approx"
    assert wc_big.p_value < 1e-4
    assert format_p_value(wc_big.p_value) == "<0.0001***"

    # Validation guards (length mismatch, NaN, ±inf, empty, invalid alpha/n_resamples)
    with pytest.raises(ValueError):
        exact_mcnemar_test([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([float("nan")], [0.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([float("inf")], [0.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [0.0, 0.0], alpha=1.5)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [0.0, 0.0], n_resamples=10)
    with pytest.raises(ValueError):
        wilcoxon_signed_rank_test([], [])


def test_asymmetric_embedder_prefixes_and_replay_only_cache(tmp_path: Path) -> None:
    class _PrefixEmbedder(Embedder):
        model = "mock-ruri"

        def __init__(self, qp: str = "検索クエリ: ", dp: str = "検索文書: ") -> None:
            self._inner = LocalHashingEmbedder(dim=64)
            self._qp = qp
            self._dp = dp

        @property
        def dim(self) -> int:
            return 64

        def format_query(self, text: str) -> str:
            return f"{self._qp}{text}"

        def format_document(self, text: str) -> str:
            return f"{self._dp}{text}"

        def embed_texts(self, texts):
            return self._inner.embed_texts(texts)

    cache_p = tmp_path / "ruri.npz"
    emb = CachedEmbedder(_PrefixEmbedder(), cache_p)
    q_vec = emb.embed_queries(["免疫細胞"])[0]
    d_vec = emb.embed_documents(["免疫細胞"])[0]
    # Because prefixes differ, query & document vectors for identical raw string must differ
    assert not np.allclose(q_vec, d_vec)
    assert emb.cache_misses == 2

    # Replay-only mode (`inner=None`) auto-restores persisted prefixes even if caller omits them!
    replay_auto = CachedEmbedder(None, cache_p, model_id=emb.model_id, dim=64)
    assert np.allclose(replay_auto.embed_queries(["免疫細胞"])[0], q_vec)
    assert np.allclose(replay_auto.embed_documents(["免疫細胞"])[0], d_vec)
    assert replay_auto.cache_hits == 2 and replay_auto.cache_misses == 0

    # Explicit mismatched prefix must fail fast with ValueError
    with pytest.raises(ValueError, match="query_prefix mismatch"):
        CachedEmbedder(None, cache_p, model_id=emb.model_id, dim=64, query_prefix="WRONG: ")
    with pytest.raises(ValueError, match="query_prefix mismatch"):
        CachedEmbedder(_PrefixEmbedder(qp="OTHER: "), cache_p)

    with pytest.raises(RuntimeError, match="replay-only"):
        replay_auto.embed_queries(["未キャッシュ文字列"])


def test_preferred_cuda_dtype_and_generate_json_prompt_thought_stripping() -> None:
    def _mock_torch(major: int, bf16: bool) -> object:
        class _Dev:
            def __init__(self, spec: str) -> None:
                self.index = int(spec.split(":")[1]) if ":" in spec else None

        class _Cuda:
            @staticmethod
            def get_device_capability(idx: int):
                return (major, 0)

            @staticmethod
            def is_bf16_supported() -> bool:
                return bf16

        return SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            device=_Dev,
            cuda=_Cuda,
        )

    assert _preferred_cuda_dtype(_mock_torch(7, True), "cuda:0") == "fp16"  # Turing T4
    assert _preferred_cuda_dtype(_mock_torch(8, True), "cuda:1") == "bf16"  # Ampere+
    assert _preferred_cuda_dtype(_mock_torch(8, True), "cpu") == "fp32"

    # Test generate_json_prompt thought-token stripping without needing real torch/HF
    gen = object.__new__(HuggingFaceChatGenerator)
    gen.model = "mock-gemma4"
    gen.max_new_tokens = 128
    gen.enable_thinking = True

    class _FakeTensor:
        def __init__(self, data) -> None:
            self._data = data
            self.shape = (1, len(data))

        def __getitem__(self, idx):
            return self._data

    class _FakeInputs(dict):
        def to(self, dev):
            return self

    class _FakeTokenizer:
        all_special_tokens = ["<eos>", "<end_of_turn>", "<|thought|>", "<|/thought|>"]

        def apply_chat_template(self, messages, **kwargs):
            return "prompt"

        def __call__(self, text, return_tensors="pt"):
            return _FakeInputs({"input_ids": _FakeTensor([1, 2])})

        def decode(self, ids, skip_special_tokens=True):
            if not skip_special_tokens:
                return '<|thought|>internal {"fake": "1"} reasoning<|/thought|>{"answer": "ok"}<end_of_turn>'
            return 'internal {"fake": "1"} reasoning{"answer": "ok"}'

    class _FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    class _FakeModel:
        def parameters(self):
            return iter([SimpleNamespace(device="cpu")])

        def generate(self, **kwargs):
            return [[1, 2, 3, 4]]

    gen._torch = SimpleNamespace(no_grad=lambda: _FakeNoGrad())
    gen.tokenizer = _FakeTokenizer()
    gen._hf_model = _FakeModel()
    parsed = gen.generate_json_prompt("Return json")
    assert parsed == {"answer": "ok"}


def test_parse_longmemeval_and_pillar2_end_to_end_offline() -> None:
    raw = [
        {
            "question_id": "q_ku_1",
            "question_type": "knowledge-update",
            "question": "What is my current favorite coffee shop?",
            "answer": "Verve Coffee",
            "question_date": "2026-05-01",
            # Out-of-order dates + duplicate session_id to verify chronological sort & disambiguation
            "haystack_session_ids": ["s3", "s1", "s1"],
            "haystack_dates": ["2026-04-20", "2026-01-10", "2026-02-15"],
            "haystack_sessions": [
                [{"role": "user", "content": "Actually I switched my favorite coffee shop to Verve Coffee."}],
                [{"role": "user", "content": "My favorite coffee shop is Blue Bottle."}],
                [{"role": "user", "content": "I enjoy hiking in Marin County on Sundays."}],
            ],
            "answer_session_ids": ["s3"],
        },
        {
            "question_id": "q_ku_abs",
            "question_type": "knowledge-update",
            "question": "Should be excluded",
            "answer": "N/A",
            "question_date": "2026-05-01",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2026-01-10"],
            "haystack_sessions": [[{"role": "user", "content": "Hello"}]],
            "answer_session_ids": ["s1"],
        },
        {
            "question_id": "q_ms_1",
            "question_type": "multi-session",
            "question": "Which two cities did I visit for work?",
            "answer": "Tokyo and Osaka",
            "question_date": "2026-05-01",
            "haystack_session_ids": ["m1", "m2", "m3"],
            "haystack_dates": ["2026-01-05", "2026-02-10", "2026-03-15"],
            "haystack_sessions": [
                [{"role": "user", "content": "I visited Tokyo for the January robotics summit."}],
                [{"role": "user", "content": "My cat loves salmon treats."}],
                [{"role": "user", "content": "Last week I visited Osaka for a client workshop."}],
            ],
            "answer_session_ids": ["m1", "m3"],
        },
        {
            "question_id": "q_ms_2",
            "question_type": "multi-session",
            "question": "Truncated by max_per_type=1",
            "answer": "Paris",
            "question_date": "2026-05-01",
            "haystack_session_ids": ["x1"],
            "haystack_dates": ["2026-01-05"],
            "haystack_sessions": [[{"role": "user", "content": "Paris"}]],
            "answer_session_ids": ["x1"],
        },
    ]
    insts = parse_longmemeval_records(
        raw, question_types=("knowledge-update", "multi-session"), max_per_type=1, exclude_abstention=True
    )
    assert len(insts) == 2
    assert [i.question_id for i in insts] == ["q_ku_1", "q_ms_1"]
    # Verify chronological sorting & duplicate session_id disambiguation
    ku_sids = [s.session_id for s in insts[0].sessions]
    assert ku_sids == ["s1", "s1__dup1", "s3"]
    assert [s.day_offset for s in insts[0].sessions] == sorted(s.day_offset for s in insts[0].sessions)

    rep = evaluate_pillar2_longmemeval(
        insts,
        LocalHashingEmbedder(dim=128),
        ExtractiveCitationGenerator(),
        LexicalOverlapReranker(),
        embedder_label="local-hash-128",
        llm_label="extractive",
        top_k=2,
        reranker_candidate_pool=3,
        seed=42,
    )
    assert rep.n_total == 2 and rep.n_knowledge_update == 1 and rep.n_multi_session == 1
    assert len(rep.rows) == 7
    mem0_row = next(r for r in rep.rows if r.model_name.startswith("Mem0-Style"))
    ahs_row = next(r for r in rep.rows if r.model_name == "AHS [Cone-Tangent GS]")
    assert mem0_row.avg_write_llm_calls == pytest.approx(3.0)
    assert ahs_row.avg_write_llm_calls == 0.0
    assert ahs_row.active_pool_ratio == pytest.approx(1.0)


def test_japanese_matching_zero_leak_guards_and_pillar3_lifecycle(tmp_path: Path) -> None:
    # NFKC fullwidth/halfwidth equivalence
    assert multilingual_answer_contains_gold("最新基準は「改訂基準ＪＰ－４１２」です。", "改訂基準JP-412") == 1.0
    assert multilingual_answer_contains_gold("最新基準は「改訂基準JP-412」です。", "改訂基準JP-412") == 1.0
    assert multilingual_answer_contains_gold("旧基準のままです。", "改訂基準JP-412") == 0.0
    assert multilingual_answer_token_f1("免疫細胞のアポトーシス制御", "免疫細胞のアポトーシス") > 0.6

    # make_open_weight_ja_generators fallback behavior when json_fn raises
    rq_fn, rd_fn, re_fn = make_open_weight_ja_generators(lambda _p: (_ for _ in ()).throw(RuntimeError("boom")))
    assert rq_fn("免疫応答の制御機構")["train_q"]
    pkg = rd_fn("免疫学", "免疫学\n従来の臨床基準では旧値Aが標準的に用いられていた。", "免疫学の基準")
    assert pkg["gold_v2_answer"] in pkg["v2_doc"]
    assert re_fn("免疫学", "免疫学の基準", pkg["target_aspect"])["eval_post_q"]

    topics = [
        ("心臓病学", "トロポニン", "心筋梗塞", "バイオマーカー"),
        ("免疫学", "サイトカイン", "マクロファージ", "アポトーシス"),
        ("神経科学", "ドーパミン", "シナプス可塑性", "大脳皮質"),
        ("腫瘍学", "チェックポイント", "腫瘍微小環境", "キナーゼ阻害"),
        ("腎臓病学", "糸球体濾過", "クレアチニン", "尿細管"),
        ("呼吸器学", "肺胞サーファクタント", "気管支喘息", "低酸素応答"),
        ("内分泌学", "インスリン抵抗性", "コルチゾール", "甲状腺ホルモン"),
        ("血液学", "血小板凝集", "フィブリノーゲン", "造血幹細胞"),
        ("消化器学", "腸内細菌叢", "短鎖脂肪酸", "粘膜免疫"),
        ("遺伝学", "エピジェネティクス", "ヒストン修飾", "転写因子"),
        ("感染症学", "中和抗体", "ウイルス複製", "抗原提示"),
        ("薬理学", "薬物動態", "代謝酵素", "受容体拮抗"),
    ]
    corpus = {}
    queries = {}
    qrels = {}
    for i, t in enumerate(topics):
        did1 = f"ja_doc_{i:02d}_a"
        did2 = f"ja_doc_{i:02d}_b"
        corpus[did1] = f"{t[0]}の{t[1]}研究{i}\n臨床研究{i}では{t[1]}と{t[2]}の相互作用が{t[3]}によって制御されることが確認された。"
        corpus[did2] = f"{t[0]}の補足資料{i}\n{t[2]}の長期観察データにおいて{t[3]}の寄与が報告されている。"
        qid = f"ja_q_{i:02d}"
        queries[qid] = f"{t[0]}において{t[1]}は{t[2]}と{t[3]}にどのように関与しますか？"
        qrels[qid] = {did1: 2, did2: 1}
    ja_ds = RetrievalDataset(name="Synthetic-JA", language="ja", corpus=corpus, queries=queries, qrels=qrels)

    # Negative validator tests: bad stale_v1_marker & eval query leak into noise
    sc_bad, all_pos = build_japanese_step4_scenario(ja_ds, num_routine=3, num_revised=4, num_black_swan=3, seed=42)
    assert validate_japanese_step4_zero_leak(sc_bad, ja_ds.corpus, all_pos) == 0
    orig_stale = sc_bad.revised_topics[0].stale_v1_marker
    sc_bad.revised_topics[0].stale_v1_marker = "存在しない旧記述マーカー"
    with pytest.raises(ValueError, match="stale_v1_marker"):
        validate_japanese_step4_zero_leak(sc_bad, ja_ds.corpus, all_pos)
    sc_bad.revised_topics[0].stale_v1_marker = orig_stale
    sc_bad.cuckoo_stubs[0].content += f" {sc_bad.revised_topics[0].eval_post_q}"
    with pytest.raises(ValueError, match="held-out eval query"):
        validate_japanese_step4_zero_leak(sc_bad, ja_ds.corpus, all_pos)

    track_s1, stats_rows = evaluate_pillar3_japanese_lifecycle(
        ja_ds,
        ja_ds,
        LocalHashingEmbedder(dim=128),
        ExtractiveCitationGenerator(),
        LexicalOverlapReranker(),
        track_label="Test JA Offline s1",
        llm_model_label="extractive-ja",
        num_routine=3,
        num_revised=4,
        num_black_swan=3,
        phase1_epochs=2,
        phase2_epochs=2,
        reranker_candidate_pool=6,
        seed=42,
    )
    track_s2, _ = evaluate_pillar3_japanese_lifecycle(
        ja_ds,
        ja_ds,
        LocalHashingEmbedder(dim=128),
        ExtractiveCitationGenerator(),
        LexicalOverlapReranker(),
        track_label="Test JA Offline s2",
        llm_model_label="extractive-ja",
        num_routine=3,
        num_revised=4,
        num_black_swan=3,
        phase1_epochs=2,
        phase2_epochs=2,
        reranker_candidate_pool=6,
        seed=43,
    )
    assert track_s1.zero_leak_overlaps == 0
    assert track_s1.read_only_immutability_verified is True
    assert track_s1.tla_invariant_checks_passed == track_s1.tla_invariant_checks_total
    assert len(track_s1.results) == 9
    assert len(stats_rows) > 0
    # JQaRA binary bs_r3 must automatically use Exact McNemar
    bs_stat = next(s for s in stats_rows if s.metric == "bs_r3")
    assert bs_stat.test_name == "McNemar (exact)"

    ms_summary = aggregate_multiseed_tracks([track_s1, track_s2], [42, 43])
    assert len(ms_summary) == 9 and ms_summary[0].seeds == [42, 43]

    p3_rep = Pillar3JapaneseReport(ruri_track=track_s1, ruri_stats=stats_rows)
    p1_rep = Pillar1Report(
        openai_n45=track_s1,
        openai_n45_stats=stats_rows,
        multiseed_embedder="local",
        multiseed_seeds=[42, 43],
        multiseed_summary=ms_summary,
    )
    md = format_pub_step2_markdown(PubStep2FullReport(pillar1=p1_rep, pillar3=p3_rep))
    assert "Pillar 3" in md
    assert "McNemar" in md
    assert "****" not in md
    assert "## 4. 検証考察と正直なトレードオフ" in md

    # Test pub_step2_runner CLI precomputed JSON assembly path cleanly (no temp files left behind)
    p1_path = tmp_path / "p1.json"
    p3_path = tmp_path / "p3.json"
    md_out = tmp_path / "out.md"
    json_out = tmp_path / "out.json"
    p1_path.write_text(json.dumps(p1_rep.to_dict()), encoding="utf-8")
    p3_path.write_text(json.dumps(p3_rep.to_dict()), encoding="utf-8")
    rc = pub_step2_runner_main(
        [
            "--cache-dir",
            str(tmp_path / "cache"),
            "--pillar1-json",
            str(p1_path),
            "--no-run-pillar2",
            "--pillar3-json",
            str(p3_path),
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.exists() and json_out.exists()
    assert "Pillar 3" in md_out.read_text(encoding="utf-8")
