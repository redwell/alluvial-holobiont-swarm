"""CLI runner for Bench Step 3/4 (Issue #12: Vocabulary Drift, Clonal Speciation & Honesty Spring)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from ..llm import ExtractiveCitationGenerator, OpenAIChatGenerator
from .cache import CachedEmbedder, CachedKeyValueStore, CachedLLMGenerator
from .datasets import load_beir_scifact
from .step3_drift_speciation import (
    DRIFT_PROMPT_VERSION,
    Step3FullReport,
    _compute_global_cone_axis,
    evaluate_phase3a_vocab_drift,
    evaluate_phase3b_honesty_spring_pareto,
    evaluate_phase3b_polysemous_speciation,
    format_step3_markdown,
    generate_openai_phase3a_eval_stages,
    generate_openai_phase3a_train_stages,
    generate_openai_phase3b_context_shift,
    offline_phase3a_eval_stages,
    offline_phase3a_train_stages,
    offline_phase3b_context_shift,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Bench Step 3/4 (Vocabulary Drift, Polysemous Clonal Speciation & Honesty Spring)."
    )
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--cache-dir", default=".ahs_cache")
    parser.add_argument("--cal-queries", type=int, default=100)
    parser.add_argument("--phase3a-topics", type=int, default=40)
    parser.add_argument("--epochs-per-stage", type=int, default=2)
    parser.add_argument("--phase3b-poly-docs", type=int, default=20)
    parser.add_argument("--phase3b-mono-controls", type=int, default=20)
    parser.add_argument("--phase3b-kappa-docs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    cache_root = Path(args.cache_dir)
    ds_cache = cache_root / "datasets"
    emb_cache_dir = cache_root / "embeddings"
    llm_cache_dir = cache_root / "llm"

    if args.provider == "openai":
        base_emb = OpenAIEmbedder(dim=args.dim)
        model_slug = base_emb.model.replace("/", "_")
        embedder = CachedEmbedder(base_emb, emb_cache_dir / f"openai_{model_slug}_{args.dim}.npz")
        base_llm = OpenAIChatGenerator()
        llm_slug = base_llm.model.replace("/", "_")
        generator = CachedLLMGenerator(base_llm, llm_cache_dir / f"openai_{llm_slug}_citations.json")
        drift_cache = CachedKeyValueStore(
            llm_cache_dir / f"openai_{llm_slug}_step3_drift.json",
            namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:{base_llm.model}",
        )
        train_stage_fn = lambda q: generate_openai_phase3a_train_stages(q, model=base_llm.model)
        eval_stage_fn = lambda q: generate_openai_phase3a_eval_stages(q, model=base_llm.model)
        ctx_shift_fn = lambda q: generate_openai_phase3b_context_shift(q, model=base_llm.model)
    else:
        embedder = LocalHashingEmbedder(dim=args.dim)
        generator = ExtractiveCitationGenerator()
        drift_cache = CachedKeyValueStore(
            llm_cache_dir / f"local_hash_{args.dim}_step3_drift.json",
            namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:local_offline",
        )
        train_stage_fn = offline_phase3a_train_stages
        eval_stage_fn = offline_phase3a_eval_stages
        ctx_shift_fn = offline_phase3b_context_shift

    # Load full 5,183-doc SciFact corpus with train (Out-of-Sample calibration) & test splits
    cal_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=args.cal_queries, seed=args.seed)
    eval_ds = load_beir_scifact(cache_dir=ds_cache, split="test", max_queries=None, seed=args.seed)
    full_train_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=None, seed=args.seed)

    # Phase 3a: 4-Stage Time-Series Vocabulary Drift
    p3a = evaluate_phase3a_vocab_drift(
        eval_ds,
        cal_ds,
        embedder,
        generator,
        num_topics=args.phase3a_topics,
        epochs_per_stage=args.epochs_per_stage,
        train_stage_fn=train_stage_fn,
        eval_stage_fn=eval_stage_fn,
        drift_cache=drift_cache,
        seed=args.seed,
    )

    # Re-use Out-of-Sample global cone axis computed from cal_ds
    cal_doc_mat = embedder.embed_texts([cal_ds.corpus[d] for d in cal_ds.corpus.keys()])
    global_cone_axis = _compute_global_cone_axis(cal_doc_mat)

    # Phase 3b-1: Polysemous Clonal Speciation (1:1 Symmetric & 3:1 Asymmetric; exclude cal_ds queries)
    p3b_spec = evaluate_phase3b_polysemous_speciation(
        eval_ds,
        [full_train_ds, eval_ds],
        embedder,
        generator,
        p3a.similarity_profile,
        global_cone_axis,
        num_poly_docs=args.phase3b_poly_docs,
        num_mono_controls=args.phase3b_mono_controls,
        context_shift_fn=ctx_shift_fn,
        drift_cache=drift_cache,
        exclude_qids=set(cal_ds.queries.keys()),
        seed=args.seed,
    )

    # Phase 3b-2: Honesty Spring (kappa) Pareto Boundary (Zero test qrels in training!)
    p3b_kappa = evaluate_phase3b_honesty_spring_pareto(
        eval_ds,
        embedder,
        generator,
        p3a.similarity_profile,
        global_cone_axis,
        num_target_docs=args.phase3b_kappa_docs,
        train_stage_fn=train_stage_fn,
        eval_stage_fn=eval_stage_fn,
        drift_cache=drift_cache,
        seed=args.seed,
    )

    embed_stats = (
        {"hits": embedder.cache_hits, "misses": embedder.cache_misses, "api_calls": embedder.api_calls}
        if isinstance(embedder, CachedEmbedder)
        else {}
    )
    llm_stats = (
        {"hits": generator.cache_hits, "misses": generator.cache_misses, "api_calls": generator.api_calls}
        if isinstance(generator, CachedLLMGenerator)
        else {}
    )
    drift_stats = {"hits": drift_cache.hits, "misses": drift_cache.misses}

    full_report = Step3FullReport(
        phase3a=p3a,
        phase3b_speciation=p3b_spec,
        phase3b_kappa=p3b_kappa,
        embed_cache_stats=embed_stats,
        llm_cache_stats=llm_stats,
        drift_cache_stats=drift_stats,
    )
    md = format_step3_markdown(full_report)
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
