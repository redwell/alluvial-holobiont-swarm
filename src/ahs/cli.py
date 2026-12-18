"""Command-line interface (`ahs`) for ingesting documents, querying, and running sleep cycles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .embeddings import Embedder, GeminiEmbedder, LocalHashingEmbedder, OpenAIEmbedder
from .llm import (
    ExtractiveCitationGenerator,
    GeminiChatGenerator,
    LLMGenerator,
    OpenAIChatGenerator,
)
from .pipeline import AHSRAGPipeline


def _build_providers(provider: str, dim: int) -> tuple[Embedder, LLMGenerator]:
    if provider == "local":
        return LocalHashingEmbedder(dim=dim), ExtractiveCitationGenerator()
    if provider == "openai":
        return OpenAIEmbedder(dim=dim), OpenAIChatGenerator()
    if provider == "gemini":
        return GeminiEmbedder(dim=dim), GeminiChatGenerator()
    raise ValueError(f"Unknown provider: {provider}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ahs",
        description="Alluvial Holobiont Swarm (AHS) — Swarm Knowledge Management CLI",
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=Path(".ahs_store"),
        help="Snapshot store directory (default: .ahs_store)",
    )
    parser.add_argument(
        "--provider",
        choices=("local", "openai", "gemini"),
        default="local",
        help="Embedding & LLM provider (default: local zero-dependency mode)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=256,
        help="Embedding dimension when initializing a new store (default: 256)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Chunk and release Markdown/text files into the swarm")
    p_ingest.add_argument("path", type=Path, help="File or directory to ingest")

    p_ask = sub.add_parser("ask", help="Query the swarm with credit-assigned feedback settlement")
    p_ask.add_argument("question", type=str, help="Natural-language query")
    p_ask.add_argument("--top-k", type=int, default=3, help="Maximum complementary hops (default: 3)")

    p_sleep = sub.add_parser("sleep", help="Run metabolism, sporulation, and sleep bypass replay")
    p_sleep.add_argument("--dt", type=float, default=1.0, help="Metabolic time delta (default: 1.0)")

    sub.add_parser("status", help="Display swarm health, active cells, spores, and mycelial tubes")

    args = parser.parse_args(argv)
    embedder, generator = _build_providers(args.provider, args.dim)
    pipeline = AHSRAGPipeline.open_or_create(
        args.store,
        embedder=embedder,
        generator=generator,
    )

    if args.command == "ingest":
        created = pipeline.ingest_path(args.path)
        st = pipeline.status()
        print(f"Ingested {len(created)} chunks into {args.store}")
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0

    if args.command == "ask":
        resp = pipeline.ask(args.question, top_k=args.top_k)
        print("=== Answer ===")
        print(resp.answer)
        print("\n=== Swarm Credit Settlement ===")
        for cell in resp.candidate_cells:
            w = resp.citations.get(cell.cell_id, 0.0)
            p = resp.settled_payouts.get(cell.cell_id, 0.0)
            tag = "ADOPTED" if w > 0.05 else "REJECTED (Free-Rider Penalty)"
            print(f"  [{tag}] {cell.cell_id} | cite={w:.2f} | payout={p:.3f} | energy={cell.energy:.3f}")
        if resp.germinated_ids:
            print(f"\nSuperbloom germinated spores: {resp.germinated_ids}")
        return 0

    if args.command == "sleep":
        stats = pipeline.sleep_and_metabolize(dt=args.dt)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    if args.command == "status":
        print(json.dumps(pipeline.status(), indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
