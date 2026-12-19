"""CLI runner for Bench Step 1/4: Real-data Cold-Start evaluation & threshold calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..embeddings import LocalHashingEmbedder, OpenAIEmbedder
from .cache import CachedEmbedder
from .datasets import load_beir_scifact, load_jqara
from .real_eval import evaluate_cold_start_dataset, format_step1_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Bench Step 1/4: JQaRA & BEIR/SciFact Cold-Start Evaluation")
    parser.add_argument("--provider", choices=("openai", "local"), default="openai")
    parser.add_argument("--dim", type=int, default=1536, help="Embedding dimension (default: 1536 for OpenAI)")
    parser.add_argument("--cache-dir", type=Path, default=Path(".ahs_cache"))
    parser.add_argument("--jqara-rows", type=int, default=1200)
    parser.add_argument("--scifact-queries", type=int, default=100)
    parser.add_argument("--scifact-docs", type=int, default=1000)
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

    jqara = load_jqara(args.cache_dir / "datasets", split="test", max_rows=args.jqara_rows)
    scifact = load_beir_scifact(
        args.cache_dir / "datasets",
        max_queries=args.scifact_queries,
        max_docs=args.scifact_docs,
    )

    rep_ja = evaluate_cold_start_dataset(jqara, cached)
    rep_en = evaluate_cold_start_dataset(scifact, cached)
    reports = [rep_ja, rep_en]

    stats = {
        "hits": cached.cache_hits,
        "misses": cached.cache_misses,
        "api_calls": cached.api_calls,
    }
    md = format_step1_markdown(reports, cache_stats=stats)
    print(md)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"cache_stats": stats, "reports": [r.to_dict() for r in reports]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
