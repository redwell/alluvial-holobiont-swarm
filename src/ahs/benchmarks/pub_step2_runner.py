"""CLI runner for Pub Step 2/4 (Issue #27: Statistical Power, LongMemEval & Japanese Open-Weight Generalization)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..embeddings import Embedder, LocalHashingEmbedder, OpenAIEmbedder
from ..llm import ExtractiveCitationGenerator, OpenAIChatGenerator
from .baselines import CachedCrossEncoderReranker, CrossEncoderReranker, LexicalOverlapReranker
from .cache import CachedEmbedder, CachedKeyValueStore, CachedLLMGenerator
from .datasets import load_beir_scifact, load_jqara, load_longmemeval
from .open_weight import KNOWN_EMBEDDER_PREFIXES
from .pub_step1_sota import evaluate_pub_step1_lifecycle, lifecycle_track_report_from_dict
from .pub_step2_generalization import (
    JA_STEP4_PROMPT_VERSION,
    LME_PROMPT_VERSION,
    LongMemEvalSystemRow,
    MultiSeedSummaryRow,
    Pillar1Report,
    Pillar2LongMemEvalReport,
    Pillar3JapaneseReport,
    PubStep2FullReport,
    aggregate_multiseed_tracks,
    evaluate_pillar2_longmemeval,
    evaluate_pillar3_japanese_lifecycle,
    format_pub_step2_markdown,
    make_open_weight_ja_generators,
    offline_ja_revised_eval_query,
    offline_ja_revised_package,
    offline_ja_routine_train_query,
    offline_longmemeval_judge,
    offline_mem0_extract_facts,
    summarize_lifecycle_stats,
    summarize_pillar2_stats,
)
from .step3_drift_speciation import DRIFT_PROMPT_VERSION, _call_openai_json_prompt
from .step4_lifecycle import (
    STEP4_PROMPT_VERSION,
    generate_openai_revised_eval_query,
    generate_openai_revised_package,
    generate_openai_routine_train_query,
    offline_revised_eval_query,
    offline_revised_package,
    offline_routine_train_query,
)


def _openai_mem0_extract(session_date: str, session_text: str, *, model: str = "gpt-4o-mini") -> str:
    prompt = (
        "You are a Mem0-style conversational memory extractor. Given the dialogue session below, "
        "extract ALL concrete user facts, preferences, events, plans, and updates into concise bullet points "
        "preserving exact names, numbers, dates, and changed states.\n"
        'Return strict JSON: {"facts": "- ...\\n- ..."}.\n\n'
        f"Session Date: {session_date}\nDialogue:\n{session_text}"
    )
    out = _call_openai_json_prompt(prompt, model=model, temperature=0.0)
    facts = out.get("facts", "").strip()
    return f"[Extracted Facts | Date: {session_date}]\n{facts}" if facts else f"[Date: {session_date}] No facts."


def _openai_longmemeval_judge(question: str, gold_answer: str, prediction: str, *, model: str = "gpt-4o-mini") -> bool:
    prompt = (
        "You are an impartial evaluator for LongMemEval. Decide whether the model's response correctly answers "
        "the question according to the gold reference answer (equivalence of factual meaning; ignore minor phrasing "
        "differences, but mark false if it gives an outdated/wrong value or says it doesn't know).\n"
        'Return strict JSON: {"correct": "yes" or "no"}.\n\n'
        f"Question: {question}\nGold Answer: {gold_answer}\nModel Response: {prediction}"
    )
    out = _call_openai_json_prompt(prompt, model=model, temperature=0.0)
    return out.get("correct", "").strip().lower().startswith("y")


def _build_hf_cached_embedder(
    model_name: str,
    emb_cache_dir: Path,
    *,
    backend: str,
    dim: int,
    max_length: int = 768,
) -> Embedder:
    slug = model_name.replace("/", "_")
    cache_path = emb_cache_dir / f"hf_{slug}_{dim}.npz"
    qp, dp = KNOWN_EMBEDDER_PREFIXES.get(model_name, ("", ""))
    if backend == "hf":
        from .open_weight import HuggingFaceEmbedder

        inner = HuggingFaceEmbedder(model_name, max_length=max_length)
        return CachedEmbedder(inner, emb_cache_dir / f"hf_{slug}_{inner.dim}.npz")
    return CachedEmbedder(
        None,
        cache_path,
        model_id=f"HuggingFaceEmbedder:{model_name}:{dim}",
        dim=dim,
        query_prefix=qp,
        doc_prefix=dp,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Pub Step 2/4 (Issue #27: Stats, LongMemEval & Japanese).")
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--cache-dir", default=".ahs_cache")
    parser.add_argument("--pillar1-json", default=None, help="Precomputed Pillar 1 JSON (e.g., from Colab GPU).")
    parser.add_argument("--pillar2-json", default=None, help="Precomputed Pillar 2 LongMemEval JSON.")
    parser.add_argument("--pillar3-json", default=None, help="Precomputed Pillar 3 Japanese JSON.")
    parser.add_argument("--run-pillar1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-pillar2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-pillar3", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--qwen3-backend", choices=("none", "cache-only", "hf"), default="none")
    parser.add_argument("--multiseed-seeds", default="2026,2027,2028")
    parser.add_argument("--pillar3-backend", choices=("local", "cache-only", "hf"), default="local")
    parser.add_argument("--lme-max-per-type", type=int, default=30)
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--reranker-cache-file", default=None, help="Optional explicit reranker cache JSON path.")
    parser.add_argument("--reranker-backend", choices=("cache-only", "lexical", "hf"), default="cache-only")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    cache_root = Path(args.cache_dir)
    ds_cache = cache_root / "datasets"
    emb_cache_dir = cache_root / "embeddings"
    llm_cache_dir = cache_root / "llm"
    rr_cache_dir = cache_root / "reranker"

    def _build_reranker(model_name: str, *, cache_override: str | None = None) -> CrossEncoderReranker:
        if args.reranker_backend == "lexical":
            return LexicalOverlapReranker()
        slug = model_name.replace("/", "_")
        p = Path(cache_override) if cache_override else (rr_cache_dir / f"{slug}.json")
        if args.reranker_backend == "hf":
            from .open_weight import HuggingFaceCrossEncoderReranker

            return CachedCrossEncoderReranker(
                p, model_name=model_name, inner=HuggingFaceCrossEncoderReranker(model_name, max_length=1024)
            )
        return CachedCrossEncoderReranker(p, model_name=model_name, inner=None)

    full_report = PubStep2FullReport()

    # ------------------------------------------------------------------
    # Pillar 1: Statistical Power (N=45 + Qwen3 + 3-Seed)
    # ------------------------------------------------------------------
    if args.pillar1_json:
        raw_p1 = json.loads(Path(args.pillar1_json).read_text(encoding="utf-8"))
        if isinstance(raw_p1, dict) and isinstance(raw_p1.get("pillar1"), dict):
            raw_p1 = raw_p1["pillar1"]
        p1 = Pillar1Report()
        if raw_p1.get("openai_n45"):
            p1.openai_n45 = lifecycle_track_report_from_dict(raw_p1["openai_n45"])
            p1.openai_n45_stats = summarize_lifecycle_stats(p1.openai_n45, seed=args.seed)
        if raw_p1.get("qwen3_n45"):
            p1.qwen3_n45 = lifecycle_track_report_from_dict(raw_p1["qwen3_n45"])
            p1.qwen3_n45_stats = summarize_lifecycle_stats(p1.qwen3_n45, seed=args.seed)
        p1.multiseed_embedder = str(raw_p1.get("multiseed_embedder", ""))
        p1.multiseed_seeds = list(raw_p1.get("multiseed_seeds", []))
        p1.multiseed_summary = [MultiSeedSummaryRow(**m) for m in raw_p1.get("multiseed_summary", [])]
        full_report.pillar1 = p1
    elif args.run_pillar1:
        rr = _build_reranker(args.reranker_model, cache_override=args.reranker_cache_file)
        cal_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=100, seed=args.seed)
        eval_ds = load_beir_scifact(cache_dir=ds_cache, split="test", max_queries=None, seed=args.seed)
        full_tr = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=None, seed=args.seed)

        if args.provider == "openai":
            base_emb = OpenAIEmbedder(dim=1536)
            emb: Embedder = CachedEmbedder(base_emb, emb_cache_dir / f"openai_{base_emb.model.replace('/', '_')}_1536.npz")
            base_llm = OpenAIChatGenerator()
            gen = CachedLLMGenerator(base_llm, llm_cache_dir / f"openai_{base_llm.model.replace('/', '_')}_citations.json")
            lc = CachedKeyValueStore(
                llm_cache_dir / "openai_gpt-4o-mini_step4_lifecycle.json",
                namespace=f"step4_lifecycle:{STEP4_PROMPT_VERSION}:gpt-4o-mini",
            )
            s3 = CachedKeyValueStore(
                llm_cache_dir / "openai_gpt-4o-mini_step3_drift.json",
                namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:gpt-4o-mini",
            )
            rq_fn = lambda q: generate_openai_routine_train_query(q, model="gpt-4o-mini")
            rd_fn = lambda t, d, q: generate_openai_revised_package(t, d, q, model="gpt-4o-mini")
            re_fn = lambda t, q, a: generate_openai_revised_eval_query(t, q, a, model="gpt-4o-mini")
            llm_lbl = base_llm.model
        else:
            emb = LocalHashingEmbedder(dim=128)
            gen = ExtractiveCitationGenerator()
            lc = None
            s3 = None
            rq_fn, rd_fn, re_fn = offline_routine_train_query, offline_revised_package, offline_revised_eval_query
            llm_lbl = "extractive-offline"

        oai_n45 = evaluate_pub_step1_lifecycle(
            eval_ds,
            cal_ds,
            emb,
            gen,
            rr,
            track_label="Pillar 1A: BEIR/SciFact N=45 (OpenAI text-embedding-3-small)",
            llm_model_label=llm_lbl,
            full_train_ds=full_tr,
            num_routine=20,
            num_revised=45,
            num_black_swan=25,
            routine_q_fn=rq_fn,
            rev_doc_fn=rd_fn,
            rev_evalq_fn=re_fn,
            lifecycle_cache=lc,
            step3_drift_cache=s3,
            seed=args.seed,
        )
        p1 = Pillar1Report(
            openai_n45=oai_n45,
            openai_n45_stats=summarize_lifecycle_stats(oai_n45, seed=args.seed),
        )
        if args.qwen3_backend != "none":
            q3_emb = _build_hf_cached_embedder(
                "Qwen/Qwen3-Embedding-4B", emb_cache_dir, backend=args.qwen3_backend, dim=2560, max_length=768
            )
            q3_n45 = evaluate_pub_step1_lifecycle(
                eval_ds,
                cal_ds,
                q3_emb,
                gen,
                rr,
                track_label="Pillar 1B: BEIR/SciFact N=45 (Qwen/Qwen3-Embedding-4B)",
                llm_model_label=llm_lbl,
                full_train_ds=full_tr,
                num_routine=20,
                num_revised=45,
                num_black_swan=25,
                routine_q_fn=rq_fn,
                rev_doc_fn=rd_fn,
                rev_evalq_fn=re_fn,
                lifecycle_cache=lc,
                step3_drift_cache=s3,
                seed=args.seed,
            )
            p1.qwen3_n45 = q3_n45
            p1.qwen3_n45_stats = summarize_lifecycle_stats(q3_n45, seed=args.seed)

            seeds = [int(s.strip()) for s in args.multiseed_seeds.split(",") if s.strip()]
            ms_tracks = [
                evaluate_pub_step1_lifecycle(
                    eval_ds,
                    cal_ds,
                    q3_emb,
                    gen,
                    rr,
                    track_label=f"Pillar 1C: Qwen3-Embedding-4B seed={sd} (N=15)",
                    llm_model_label=llm_lbl,
                    full_train_ds=full_tr,
                    num_routine=20,
                    num_revised=15,
                    num_black_swan=20,
                    routine_q_fn=rq_fn,
                    rev_doc_fn=rd_fn,
                    rev_evalq_fn=re_fn,
                    lifecycle_cache=lc,
                    step3_drift_cache=s3,
                    seed=sd,
                )
                for sd in seeds
            ]
            p1.multiseed_embedder = "Qwen/Qwen3-Embedding-4B"
            p1.multiseed_seeds = seeds
            p1.multiseed_summary = aggregate_multiseed_tracks(ms_tracks, seeds)
        full_report.pillar1 = p1

    # ------------------------------------------------------------------
    # Pillar 2: Official External LongMemEval
    # ------------------------------------------------------------------
    if args.pillar2_json:
        raw_p2 = json.loads(Path(args.pillar2_json).read_text(encoding="utf-8"))
        if isinstance(raw_p2, dict) and isinstance(raw_p2.get("pillar2"), dict):
            raw_p2 = raw_p2["pillar2"]
        per_q = dict(raw_p2.get("per_query_metrics", {}))
        recomputed_stats = summarize_pillar2_stats(per_q, seed=args.seed) if per_q else []
        full_report.pillar2 = Pillar2LongMemEvalReport(
            dataset_name=str(raw_p2["dataset_name"]),
            embedder_model=str(raw_p2["embedder_model"]),
            reranker_model=str(raw_p2["reranker_model"]),
            llm_model=str(raw_p2["llm_model"]),
            judge_mode=str(raw_p2["judge_mode"]),
            n_total=int(raw_p2["n_total"]),
            n_knowledge_update=int(raw_p2["n_knowledge_update"]),
            n_multi_session=int(raw_p2["n_multi_session"]),
            max_session_chars=int(raw_p2.get("max_session_chars", 3200)),
            rows=[LongMemEvalSystemRow(**r) for r in raw_p2.get("rows", [])],
            stats=recomputed_stats,
            per_query_metrics=per_q,
        )
    elif args.run_pillar2:
        rr = _build_reranker(args.reranker_model, cache_override=args.reranker_cache_file)
        lme_insts = load_longmemeval(
            cache_dir=ds_cache,
            question_types=("knowledge-update", "multi-session"),
            max_per_type=args.lme_max_per_type,
        )
        if args.provider == "openai":
            base_emb = OpenAIEmbedder(dim=1536)
            emb = CachedEmbedder(base_emb, emb_cache_dir / f"openai_{base_emb.model.replace('/', '_')}_lme_1536.npz")
            base_llm = OpenAIChatGenerator()
            gen = CachedLLMGenerator(base_llm, llm_cache_dir / f"openai_{base_llm.model.replace('/', '_')}_lme_citations.json")
            m_cache = CachedKeyValueStore(llm_cache_dir / "openai_gpt-4o-mini_lme_mem0.json", namespace=f"lme_mem0:{LME_PROMPT_VERSION}")
            j_cache = CachedKeyValueStore(llm_cache_dir / "openai_gpt-4o-mini_lme_judge.json", namespace=f"lme_judge:{LME_PROMPT_VERSION}")
            full_report.pillar2 = evaluate_pillar2_longmemeval(
                lme_insts,
                emb,
                gen,
                rr,
                embedder_label=base_emb.model,
                llm_label=base_llm.model,
                mem0_extract_fn=lambda d, t: _openai_mem0_extract(d, t, model=base_llm.model),
                qa_judge_fn=lambda q, g, p: _openai_longmemeval_judge(q, g, p, model=base_llm.model),
                judge_mode=f"LLM-as-a-Judge ({base_llm.model})",
                mem0_cache=m_cache,
                judge_cache=j_cache,
                seed=args.seed,
            )
        else:
            full_report.pillar2 = evaluate_pillar2_longmemeval(
                lme_insts,
                LocalHashingEmbedder(dim=128),
                ExtractiveCitationGenerator(),
                rr,
                embedder_label="local-hash-128",
                llm_label="extractive-offline",
                mem0_extract_fn=offline_mem0_extract_facts,
                qa_judge_fn=offline_longmemeval_judge,
                judge_mode="offline",
                seed=args.seed,
            )

    # ------------------------------------------------------------------
    # Pillar 3: Japanese Full Open-Weight Dynamic Lifecycle (JQaRA)
    # ------------------------------------------------------------------
    if args.pillar3_json:
        raw_p3 = json.loads(Path(args.pillar3_json).read_text(encoding="utf-8"))
        if isinstance(raw_p3, dict) and isinstance(raw_p3.get("pillar3"), dict):
            raw_p3 = raw_p3["pillar3"]
        p3 = Pillar3JapaneseReport()
        if raw_p3.get("ruri_track"):
            p3.ruri_track = lifecycle_track_report_from_dict(raw_p3["ruri_track"])
            p3.ruri_stats = summarize_lifecycle_stats(p3.ruri_track, seed=args.seed)
        if raw_p3.get("qwen3_track"):
            p3.qwen3_track = lifecycle_track_report_from_dict(raw_p3["qwen3_track"])
            p3.qwen3_stats = summarize_lifecycle_stats(p3.qwen3_track, seed=args.seed)
        full_report.pillar3 = p3
    elif args.run_pillar3:
        cal_ja = load_jqara(cache_dir=ds_cache, split="dev", max_queries=15)
        eval_ja = load_jqara(cache_dir=ds_cache, split="test", max_queries=50)
        if args.pillar3_backend == "local":
            rr_ja = _build_reranker("offline-lexical-reranker")
            tr_ja, st_ja = evaluate_pillar3_japanese_lifecycle(
                eval_ja,
                cal_ja,
                LocalHashingEmbedder(dim=128),
                ExtractiveCitationGenerator(),
                rr_ja,
                track_label="Pillar 3 Offline JA",
                llm_model_label="extractive-offline",
                routine_q_fn=offline_ja_routine_train_query,
                rev_doc_fn=offline_ja_revised_package,
                rev_evalq_fn=offline_ja_revised_eval_query,
                seed=args.seed,
            )
            full_report.pillar3 = Pillar3JapaneseReport(ruri_track=tr_ja, ruri_stats=st_ja)
        else:
            rr_ja = _build_reranker("cl-nagoya/ruri-v3-reranker-310m")
            ruri_emb = _build_hf_cached_embedder(
                "cl-nagoya/ruri-v3-310m", emb_cache_dir, backend=args.pillar3_backend, dim=768, max_length=512
            )
            q3_ja_emb = _build_hf_cached_embedder(
                "Qwen/Qwen3-Embedding-4B", emb_cache_dir, backend=args.pillar3_backend, dim=2560, max_length=512
            )
            ja_lc_cache = CachedKeyValueStore(
                llm_cache_dir / "gemma4_12b_ja_step4_lifecycle.json",
                namespace=f"ja_step4_lifecycle:{JA_STEP4_PROMPT_VERSION}:gemma-4-12B-it",
            )
            ja_llm_path = llm_cache_dir / "open_weight_google_gemma-4-12B-it_ja_citations.json"
            if args.pillar3_backend == "hf":
                from .open_weight import HuggingFaceChatGenerator

                inner_gemma = HuggingFaceChatGenerator("google/gemma-4-12B-it", max_new_tokens=220, enable_thinking=False)
                gen_ja = CachedLLMGenerator(inner_gemma, ja_llm_path, max_retries=1)
                rq_ja, rd_ja, re_ja = make_open_weight_ja_generators(
                    lambda p: inner_gemma.generate_json_prompt(p, max_new_tokens=420)
                )
            else:
                gen_ja = CachedLLMGenerator(
                    None, ja_llm_path, model_id="HuggingFaceChatGenerator:google/gemma-4-12B-it"
                )
                rq_ja, rd_ja, re_ja = (
                    offline_ja_routine_train_query,
                    offline_ja_revised_package,
                    offline_ja_revised_eval_query,
                )

            ruri_tr, ruri_st = evaluate_pillar3_japanese_lifecycle(
                eval_ja,
                cal_ja,
                ruri_emb,
                gen_ja,
                rr_ja,
                track_label="Pillar 3A: JA ruri-v3-310m + Gemma 4 12B",
                llm_model_label="google/gemma-4-12B-it",
                num_routine=10,
                num_revised=25,
                num_black_swan=15,
                phase1_epochs=2,
                phase2_epochs=3,
                routine_q_fn=rq_ja,
                rev_doc_fn=rd_ja,
                rev_evalq_fn=re_ja,
                lifecycle_cache=ja_lc_cache,
                seed=args.seed,
            )
            q3_tr, q3_st = evaluate_pillar3_japanese_lifecycle(
                eval_ja,
                cal_ja,
                q3_ja_emb,
                gen_ja,
                rr_ja,
                track_label="Pillar 3B: JA Qwen3-Embedding-4B + Gemma 4 12B",
                llm_model_label="google/gemma-4-12B-it",
                num_routine=10,
                num_revised=25,
                num_black_swan=15,
                phase1_epochs=2,
                phase2_epochs=3,
                routine_q_fn=rq_ja,
                rev_doc_fn=rd_ja,
                rev_evalq_fn=re_ja,
                lifecycle_cache=ja_lc_cache,
                seed=args.seed,
            )
            full_report.pillar3 = Pillar3JapaneseReport(
                ruri_track=ruri_tr,
                ruri_stats=ruri_st,
                qwen3_track=q3_tr,
                qwen3_stats=q3_st,
            )

    md = format_pub_step2_markdown(full_report)
    print(md)
    if args.markdown_out:
        out_p = Path(args.markdown_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(full_report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
