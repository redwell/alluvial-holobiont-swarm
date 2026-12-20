"""CLI runner for Bench Step 1/4: Full SciFact (5183d/300q) & JQaRA (50q) with Out-of-Sample calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from .cache import CachedEmbedder
from .datasets import load_beir_scifact, load_jqara
from .real_eval import (
    evaluate_anisotropic_multihop_tradeoff,
    evaluate_cold_start_dataset,
    format_step1_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bench Step 1/4: Out-of-Sample Real-Data Cold-Start Evaluation")
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536, help="Embedding dimension (default: 1536 for OpenAI)")
    parser.add_argument("--cache-dir", type=Path, default=Path(".ahs_cache"))
    parser.add_argument("--jqara-dev-queries", type=int, default=15, help="Calibration queries from JQaRA dev")
    parser.add_argument("--jqara-test-queries", type=int, default=50, help="Held-out test queries from JQaRA test")
    parser.add_argument(
        "--scifact-cal-queries",
        type=int,
        default=100,
        help="Out-of-sample calibration queries from BEIR/SciFact train split",
    )
    parser.add_argument(
        "--scifact-test-queries",
        type=int,
        default=None,
        help="SciFact test queries (None = full 300 test queries)",
    )
    parser.add_argument(
        "--scifact-docs",
        type=int,
        default=None,
        help="SciFact corpus size (None = full 5,183 docs)",
    )
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.provider == "openai":
        inner = OpenAIEmbedder(dim=args.dim)
        cache_name = f"openai_{inner.model.replace('/', '_')}_{args.dim}.npz"
    else:
        inner = LocalHashingEmbedder(dim=args.dim)
        cache_name = f"local_hash_{args.dim}.npz"

    cached = CachedEmbedder(inner, args.cache_dir / "embeddings" / cache_name, batch_size=64)

    # 1. Japanese JQaRA: dev split for calibration, held-out test split (50q) for evaluation
    jqara_dev = load_jqara(args.cache_dir / "datasets", split="dev", max_queries=args.jqara_dev_queries)
    jqara_test = load_jqara(args.cache_dir / "datasets", split="test", max_queries=args.jqara_test_queries)
    rep_ja = evaluate_cold_start_dataset(jqara_test, cached, calibration_dataset=jqara_dev)

    # 2. English BEIR/SciFact: train split for calibration, full corpus (5,183d) + full test (300q) for evaluation
    scifact_train = load_beir_scifact(
        args.cache_dir / "datasets",
        split="train",
        max_queries=args.scifact_cal_queries,
        max_docs=args.scifact_docs,
    )
    scifact_test = load_beir_scifact(
        args.cache_dir / "datasets",
        split="test",
        max_queries=args.scifact_test_queries,
        max_docs=args.scifact_docs,
    )
    rep_en = evaluate_cold_start_dataset(scifact_test, cached, calibration_dataset=scifact_train)

    multihop_rows = evaluate_anisotropic_multihop_tradeoff(cone_weight=0.55)
    reports = [rep_ja, rep_en]

    stats = {
        "hits": cached.cache_hits,
        "misses": cached.cache_misses,
        "api_calls": cached.api_calls,
    }
    md = format_step1_markdown(reports, multihop_rows=multihop_rows, cache_stats=stats)
    print(md)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "cache_stats": stats,
                    "reports": [r.to_dict() for r in reports],
                    "multihop_tradeoff": [row.__dict__ for row in multihop_rows],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
