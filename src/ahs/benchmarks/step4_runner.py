"""CLI runner for Bench Step 4/4 (Issue #13: Dynamic Lifecycle Stress Test & Step 1-4 Summary)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from ..llm import ExtractiveCitationGenerator, OpenAIChatGenerator
from .cache import CachedEmbedder, CachedKeyValueStore, CachedLLMGenerator
from .datasets import load_beir_scifact
from .step3_drift_speciation import DRIFT_PROMPT_VERSION
from .step4_lifecycle import (
    STEP4_PROMPT_VERSION,
    evaluate_step4_lifecycle,
    format_real_data_summary_markdown,
    format_step4_markdown,
    generate_openai_revised_eval_query,
    generate_openai_revised_package,
    generate_openai_routine_train_query,
    offline_revised_eval_query,
    offline_revised_package,
    offline_routine_train_query,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Bench Step 4/4 (Dynamic Lifecycle: Revisions, Noise Culling, Compression & Superbloom)."
    )
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--cache-dir", default=".ahs_cache")
    parser.add_argument("--cal-queries", type=int, default=100)
    parser.add_argument("--routine-topics", type=int, default=20)
    parser.add_argument("--revised-topics", type=int, default=15)
    parser.add_argument("--black-swan-topics", type=int, default=20)
    parser.add_argument("--phase1-epochs", type=int, default=4)
    parser.add_argument("--phase2-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--summary-out", default=None)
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
        lifecycle_cache = CachedKeyValueStore(
            llm_cache_dir / f"openai_{llm_slug}_step4_lifecycle.json",
            namespace=f"step4_lifecycle:{STEP4_PROMPT_VERSION}:{base_llm.model}",
        )
        s3_path = llm_cache_dir / f"openai_{llm_slug}_step3_drift.json"
        step3_drift_cache = (
            CachedKeyValueStore(s3_path, namespace=f"step3_drift:{DRIFT_PROMPT_VERSION}:{base_llm.model}")
            if s3_path.exists()
            else None
        )
        routine_q_fn = lambda q: generate_openai_routine_train_query(q, model=base_llm.model)
        rev_doc_fn = lambda t, d, q: generate_openai_revised_package(t, d, q, model=base_llm.model)
        rev_evalq_fn = lambda t, q, a: generate_openai_revised_eval_query(t, q, a, model=base_llm.model)
    else:
        embedder = LocalHashingEmbedder(dim=args.dim)
        generator = ExtractiveCitationGenerator()
        lifecycle_cache = CachedKeyValueStore(
            llm_cache_dir / f"local_hash_{args.dim}_step4_lifecycle.json",
            namespace=f"step4_lifecycle:{STEP4_PROMPT_VERSION}:local_offline",
        )
        step3_drift_cache = None
        routine_q_fn = offline_routine_train_query
        rev_doc_fn = offline_revised_package
        rev_evalq_fn = offline_revised_eval_query

    cal_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=args.cal_queries, seed=args.seed)
    eval_ds = load_beir_scifact(cache_dir=ds_cache, split="test", max_queries=None, seed=args.seed)
    full_train_ds = load_beir_scifact(cache_dir=ds_cache, split="train", max_queries=None, seed=args.seed)

    report = evaluate_step4_lifecycle(
        eval_ds,
        cal_ds,
        embedder,
        generator,
        full_train_ds=full_train_ds,
        num_routine=args.routine_topics,
        num_revised=args.revised_topics,
        num_black_swan=args.black_swan_topics,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        routine_q_fn=routine_q_fn,
        rev_doc_fn=rev_doc_fn,
        rev_evalq_fn=rev_evalq_fn,
        lifecycle_cache=lifecycle_cache,
        step3_drift_cache=step3_drift_cache,
        seed=args.seed,
    )

    report.embed_cache_stats = (
        {"hits": embedder.cache_hits, "misses": embedder.cache_misses, "api_calls": embedder.api_calls}
        if isinstance(embedder, CachedEmbedder)
        else {}
    )
    report.llm_cache_stats = (
        {"hits": generator.cache_hits, "misses": generator.cache_misses, "api_calls": generator.api_calls}
        if isinstance(generator, CachedLLMGenerator)
        else {}
    )
    report.lifecycle_cache_stats = {"hits": lifecycle_cache.hits, "misses": lifecycle_cache.misses}

    md = format_step4_markdown(report)
    print(md)

    if args.markdown_out:
        out_p = Path(args.markdown_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")

    if args.summary_out:
        sum_p = Path(args.summary_out)
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(format_real_data_summary_markdown(report), encoding="utf-8")

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
