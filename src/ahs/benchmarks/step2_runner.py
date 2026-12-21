"""CLI runner for Bench Step 2/4: HotpotQA Multi-Hop, LLM Credit Assignment, and Sleep Bypass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from ..llm import ExtractiveCitationGenerator, OpenAIChatGenerator
from .cache import CachedEmbedder, CachedKeyValueStore, CachedLLMGenerator
from .datasets import load_hotpotqa
from .step2_multihop import (
    Step2FullReport,
    evaluate_phase2a_multihop,
    evaluate_phase2b_credit_and_cuckoo,
    evaluate_phase2b_sleep_bypass,
    format_step2_markdown,
    generate_openai_paraphrase,
)


def _offline_paraphrase(question: str) -> str:
    return f"Can you explain the factual answer to: {question.rstrip('?')}?"


def main() -> None:
    parser = argparse.ArgumentParser(description="Bench Step 2/4: HotpotQA Multi-Hop & Credit Assignment Benchmark")
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--cache-dir", type=Path, default=Path(".ahs_cache"))
    parser.add_argument("--cal-queries", type=int, default=30, help="HotpotQA train queries for Out-of-Sample calibration")
    parser.add_argument("--eval-queries", type=int, default=100, help="HotpotQA validation queries for Phase 2a")
    parser.add_argument("--phase2b-queries", type=int, default=30, help="Queries for Phase 2b LLM credit assignment")
    parser.add_argument("--sleep-queries", type=int, default=20, help="Real HotpotQA bridge queries for sleep bypass eval")
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.provider == "openai":
        inner_emb = OpenAIEmbedder(dim=args.dim)
        emb_cache_name = f"openai_{inner_emb.model.replace('/', '_')}_{args.dim}.npz"
        inner_llm = OpenAIChatGenerator()
        llm_cache_name = f"openai_{inner_llm.model.replace('/', '_')}_citations.json"
        para_cache = CachedKeyValueStore(
            args.cache_dir / "llm" / f"openai_{inner_llm.model.replace('/', '_')}_paraphrases.json",
            namespace=f"paraphrase:{inner_llm.model}",
        )
        paraphrase_fn = lambda q: generate_openai_paraphrase(q, model=inner_llm.model)
    else:
        inner_emb = LocalHashingEmbedder(dim=args.dim)
        emb_cache_name = f"local_hash_{args.dim}.npz"
        inner_llm = ExtractiveCitationGenerator()
        llm_cache_name = "local_extractive_citations.json"
        para_cache = CachedKeyValueStore(
            args.cache_dir / "llm" / "local_paraphrases.json",
            namespace="paraphrase:local",
        )
        paraphrase_fn = _offline_paraphrase

    cached_emb = CachedEmbedder(inner_emb, args.cache_dir / "embeddings" / emb_cache_name, batch_size=64)
    cached_llm = CachedLLMGenerator(inner_llm, args.cache_dir / "llm" / llm_cache_name)

    cal_ds = load_hotpotqa(args.cache_dir / "datasets", split="train", max_queries=args.cal_queries)
    val_ds = load_hotpotqa(args.cache_dir / "datasets", split="validation", max_queries=args.eval_queries)

    p2a = evaluate_phase2a_multihop(val_ds, cached_emb, calibration_dataset=cal_ds)
    n_cuckoos, p2b_results, p2b_ablations = evaluate_phase2b_credit_and_cuckoo(
        val_ds,
        cached_emb,
        cached_llm,
        p2a.similarity_profile,
        num_queries=args.phase2b_queries,
        paraphrase_fn=paraphrase_fn,
        paraphrase_cache=para_cache,
    )
    sleep_res = evaluate_phase2b_sleep_bypass(
        val_ds,
        cached_emb,
        p2a.similarity_profile,
        num_bridge_queries=args.sleep_queries,
    )

    report = Step2FullReport(
        phase2a=p2a,
        phase2b_num_queries=min(args.phase2b_queries, len(val_ds.queries)),
        phase2b_num_cuckoos=n_cuckoos,
        phase2b_results=p2b_results,
        phase2b_ablations=p2b_ablations,
        phase2b_sleep_bypass=sleep_res,
        embed_cache_stats={
            "hits": cached_emb.cache_hits,
            "misses": cached_emb.cache_misses,
            "api_calls": cached_emb.api_calls,
        },
        llm_cache_stats={
            "hits": cached_llm.cache_hits,
            "misses": cached_llm.cache_misses,
            "api_calls": cached_llm.api_calls,
        },
        paraphrase_cache_stats={
            "hits": para_cache.hits,
            "misses": para_cache.misses,
        },
    )

    md = format_step2_markdown(report)
    print(md)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
