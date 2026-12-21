"""CLI runner for Pub Step 1/4 (Issue #26: SOTA RAG Baselines + Open-Weight Gemma 4 12B Showdown).

Supports:
  - Offline/Local cache replay (0 GPU/API calls once caches are populated)
  - Live Colab GPU execution (`--reranker-backend hf --llm-track-b hf`)
  - Track A (`gpt-4o-mini`), Track B (`google/gemma-4-12B-it`), and Step 3a Drift showdown
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from ..llm import ExtractiveCitationGenerator, OpenAIChatGenerator
from .baselines import CachedCrossEncoderReranker, CrossEncoderReranker, LexicalOverlapReranker
from .cache import CachedEmbedder, CachedKeyValueStore, CachedLLMGenerator
from .datasets import load_beir_scifact
from .pub_step1_sota import (
    PubStep1FullReport,
    evaluate_pub_step1_lifecycle,
    evaluate_pub_step1_step3_drift,
    format_pub_step1_markdown,
    load_lifecycle_track_report,
)
from .step3_drift_speciation import (
    DRIFT_PROMPT_VERSION,
    generate_openai_phase3a_eval_stages,
    generate_openai_phase3a_train_stages,
    offline_phase3a_eval_stages,
    offline_phase3a_train_stages,
)
from .step4_lifecycle import (
    STEP4_PROMPT_VERSION,
    generate_openai_revised_eval_query,
    generate_openai_revised_package,
    generate_openai_routine_train_query,
    offline_revised_eval_query,
    offline_revised_package,
    offline_routine_train_query,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Pub Step 1/4 (Issue #26: SOTA RAG + Gemma 4 Showdown).")
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--cache-dir", default=".ahs_cache")
    parser.add_argument("--reranker-backend", choices=("hf", "cache-only", "lexical"), default="cache-only")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--reranker-candidate-pool", type=int, default=20)
    parser.add_argument("--run-track-a", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-track-b", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--track-b-backend", choices=("hf", "cache-only", "extractive"), default="cache-only")
    parser.add_argument("--track-b-model", default="google/gemma-4-12B-it")
    parser.add_argument("--track-b-json", default=None, help="Optional precomputed Track B JSON report path (e.g., from Colab GPU).")
    parser.add_argument("--run-step3-drift", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    cache_root = Path(args.cache_dir)
    ds_cache = cache_root / "datasets"
    emb_cache_dir = cache_root / "embeddings"
    llm_cache_dir = cache_root / "llm"
    rerank_cache_dir = cache_root / "reranker"

    if args.provider == "openai":
        base_emb = OpenAIEmbedder(dim=args.dim)
        model_slug = base_emb.model.replace("/", "_")
        embedder = CachedEmbedder(base_emb, emb_cache_dir / f"openai_{model_slug}_{args.dim}.npz")
        s4_llm_slug = "gpt-4o-mini"
        lifecycle_cache = CachedKeyValueStore(
            llm_cache_dir / f"openai_{s4_llm_slug}_step4_lifecycle.json",
            namespace=f"step4_lifecycle:{STEP4_PROMPT_VERSION}:{s4_llm_slug}",
        )
        s3_path = llm_cache_dir / f"openai_{s4_llm_slug}_step3_drift.json"
        step3_drift_cache = CachedKeyValueStore(
            s3_path, namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:{s4_llm_slug}"
        )
        routine_q_fn = lambda q: generate_openai_routine_train_query(q, model=s4_llm_slug)
        rev_doc_fn = lambda t, d, q: generate_openai_revised_package(t, d, q, model=s4_llm_slug)
        rev_evalq_fn = lambda t, q, a: generate_openai_revised_eval_query(t, q, a, model=s4_llm_slug)
        s3_train_fn = lambda q: generate_openai_phase3a_train_stages(q, model=s4_llm_slug)
        s3_eval_fn = lambda q: generate_openai_phase3a_eval_stages(q, model=s4_llm_slug)
    else:
        embedder = LocalHashingEmbedder(dim=args.dim)
        lifecycle_cache = CachedKeyValueStore(
            llm_cache_dir / f"local_hash_{args.dim}_step4_lifecycle.json",
            namespace=f"step4_lifecycle:{STEP4_PROMPT_VERSION}:local_offline",
        )
        step3_drift_cache = CachedKeyValueStore(
            llm_cache_dir / f"local_hash_{args.dim}_step3_drift.json",
            namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:local_offline",
        )
        routine_q_fn = offline_routine_train_query
        rev_doc_fn = offline_revised_package
        rev_evalq_fn = offline_revised_eval_query
        s3_train_fn = offline_phase3a_train_stages
        s3_eval_fn = offline_phase3a_eval_stages

    # Build Cross-Encoder Reranker
    rerank_slug = args.reranker_model.replace("/", "_")
    rerank_cache_path = rerank_cache_dir / f"{rerank_slug}.json"
    if args.reranker_backend == "hf":
        from .open_weight import HuggingFaceCrossEncoderReranker

        inner_rr = HuggingFaceCrossEncoderReranker(args.reranker_model)
        reranker: CrossEncoderReranker = CachedCrossEncoderReranker(
            rerank_cache_path, model_name=args.reranker_model, inner=inner_rr
        )
    elif args.reranker_backend == "cache-only":
        reranker = CachedCrossEncoderReranker(
            rerank_cache_path, model_name=args.reranker_model, inner=None
        )
    else:
        reranker = LexicalOverlapReranker()

    cal_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=100, seed=args.seed)
    eval_ds = load_beir_scifact(cache_dir=ds_cache, split="test", max_queries=None, seed=args.seed)
    full_train_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=None, seed=args.seed)

    full_report = PubStep1FullReport()

    # Track A: Commercial API (`gpt-4o-mini`) or local extractive
    gen_a = None
    if args.run_track_a or args.run_step3_drift:
        if args.provider == "openai":
            base_llm_a = OpenAIChatGenerator()
            slug_a = base_llm_a.model.replace("/", "_")
            gen_a = CachedLLMGenerator(base_llm_a, llm_cache_dir / f"openai_{slug_a}_citations.json")
            llm_a_label = base_llm_a.model
        else:
            gen_a = ExtractiveCitationGenerator()
            llm_a_label = "extractive-offline"

    if args.run_track_a and gen_a is not None:
        full_report.track_a = evaluate_pub_step1_lifecycle(
            eval_ds,
            cal_ds,
            embedder,
            gen_a,
            reranker,
            track_label="Track A (Commercial API)",
            llm_model_label=llm_a_label,
            full_train_ds=full_train_ds,
            reranker_candidate_pool=args.reranker_candidate_pool,
            routine_q_fn=routine_q_fn,
            rev_doc_fn=rev_doc_fn,
            rev_evalq_fn=rev_evalq_fn,
            lifecycle_cache=lifecycle_cache,
            step3_drift_cache=step3_drift_cache,
            seed=args.seed,
        )

    # Track B: Small Open-Weight LLM (`google/gemma-4-12B-it`)
    if args.run_track_b:
        if args.track_b_json:
            full_report.track_b = load_lifecycle_track_report(args.track_b_json)
        else:
            tb_slug = args.track_b_model.replace("/", "_")
            tb_cache_path = llm_cache_dir / f"open_weight_{tb_slug}_citations.json"
            tb_model_id = f"HuggingFaceChatGenerator:{args.track_b_model}"
            if args.track_b_backend == "hf":
                from .open_weight import HuggingFaceChatGenerator

                inner_b = HuggingFaceChatGenerator(model=args.track_b_model, enable_thinking=False)
                gen_b = CachedLLMGenerator(inner_b, tb_cache_path, max_retries=1)
            elif args.track_b_backend == "cache-only":
                gen_b = CachedLLMGenerator(None, tb_cache_path, model_id=tb_model_id)
            else:
                gen_b = ExtractiveCitationGenerator()

            full_report.track_b = evaluate_pub_step1_lifecycle(
                eval_ds,
                cal_ds,
                embedder,
                gen_b,
                reranker,
                track_label="Track B (Open-Weight Small LLM)",
                llm_model_label=args.track_b_model if args.track_b_backend != "extractive" else "extractive-offline",
                full_train_ds=full_train_ds,
                reranker_candidate_pool=args.reranker_candidate_pool,
                routine_q_fn=routine_q_fn,
                rev_doc_fn=rev_doc_fn,
                rev_evalq_fn=rev_evalq_fn,
                lifecycle_cache=lifecycle_cache,
                step3_drift_cache=step3_drift_cache,
                seed=args.seed,
            )
            if isinstance(gen_b, CachedLLMGenerator) and args.track_b_backend == "hf":
                gen_b.save_cache()

    if args.run_step3_drift and gen_a is not None:
        full_report.step3_drift = evaluate_pub_step1_step3_drift(
            eval_ds,
            cal_ds,
            embedder,
            gen_a,
            reranker,
            num_topics=40,
            epochs_per_stage=2,
            reranker_candidate_pool=args.reranker_candidate_pool,
            credit_llm_label=llm_a_label,
            train_stage_fn=s3_train_fn,
            eval_stage_fn=s3_eval_fn,
            drift_cache=step3_drift_cache,
            seed=args.seed,
        )

    md = format_pub_step1_markdown(full_report)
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
