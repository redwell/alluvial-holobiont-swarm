"""CLI entrypoint: `uv run python -m ahs.benchmarks`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .suite import format_markdown_report, run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AHS vs RAG Baselines Benchmark Suite")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--dim", type=int, default=64, help="Embedding space dimensionality")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional path to write Markdown report")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON metrics")
    args = parser.parse_args()

    report = run_full_benchmark(seed=args.seed, dim=args.dim)
    md = format_markdown_report(report)
    print(md)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
