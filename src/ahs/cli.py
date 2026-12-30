"""Command-line interface (`ahs`) for ingesting documents, querying, and running sleep cycles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .embeddings import Embedder, canonicalize_provider, resolve_embedder
from .env import load_dotenv
from .llm import (
    ExtractiveCitationGenerator,
    GeminiChatGenerator,
    LLMGenerator,
    OpenAIChatGenerator,
)
from .pipeline import AHSRAGPipeline
from .presets import VALID_MODES
from .storage import SwarmSnapshotStore


def _build_providers(
    provider: str,
    dim: int | None,
    store_dir: Path,
    *,
    embed_model: str | None = None,
    embed_url: str | None = None,
) -> tuple[Embedder, LLMGenerator]:
    load_dotenv()
    resolved_dim = dim
    if resolved_dim is None:
        store = SwarmSnapshotStore(store_dir)
        if store.vault_meta_path.exists():
            meta = json.loads(store.vault_meta_path.read_text(encoding="utf-8"))
            resolved_dim = int(meta.get("dim") or 0) or None

    emb = resolve_embedder(provider, dim=resolved_dim, model=embed_model, base_url=embed_url)
    key = canonicalize_provider(provider)
    if key == "openai":
        return emb, OpenAIChatGenerator()
    if key == "gemini":
        return emb, GeminiChatGenerator()
    return emb, ExtractiveCitationGenerator()


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--store",
        type=Path,
        default=argparse.SUPPRESS,
        help="Snapshot store directory (default: .ahs_store, or AHS_STORE in `mcp` mode)",
    )
    common.add_argument(
        "--provider",
        type=canonicalize_provider,
        default=argparse.SUPPRESS,
        help=(
            "Embedding provider: local, openai, gemini, ollama, openai-compat, fastembed (onnx), or hf "
            "(sentence-transformers) (default: local, or AHS_PROVIDER in `mcp` mode)"
        ),
    )
    common.add_argument(
        "--embed-model",
        type=str,
        default=argparse.SUPPRESS,
        help="Optional embedding model name (e.g. bge-m3, intfloat/multilingual-e5-small, cl-nagoya/ruri-v3-70m)",
    )
    common.add_argument(
        "--embed-url",
        type=str,
        default=argparse.SUPPRESS,
        help="Optional HTTP endpoint URL for ollama or openai-compat providers",
    )
    common.add_argument(
        "--dim",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Embedding dimension (defaults to existing store dim, 256 local / 1536 openai / 768 gemini, "
            "or auto-inferred from ollama / openai-compat / fastembed / hf)"
        ),
    )
    common.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=argparse.SUPPRESS,
        help="Workload preset mode for new stores: agent (default), wiki, or strict",
    )

    parser = argparse.ArgumentParser(
        prog="ahs",
        parents=[common],
        description="Alluvial Holobiont Swarm (AHS) — Swarm Knowledge Management CLI",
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

    p_mcp = sub.add_parser(
        "mcp",
        parents=[common],
        help="Run zero-dependency MCP stdio server (same as `ahs-mcp`)",
    )
    p_mcp.add_argument(
        "--auto-sleep-every",
        type=int,
        default=None,
        help="Automatically run sleep() every N feedback settlements (env: AHS_AUTO_SLEEP_EVERY)",
    )
    p_mcp.add_argument(
        "--ingest-root",
        type=Path,
        default=None,
        help="Directory boundary enabling and sandboxing `ingest_file` (env: AHS_INGEST_ROOT)",
    )
    p_mcp.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional explicit .env file to load API keys from",
    )

    args = parser.parse_args(argv)
    opt_store = getattr(args, "store", None)
    opt_provider = getattr(args, "provider", None)
    opt_embed_model = getattr(args, "embed_model", None)
    opt_embed_url = getattr(args, "embed_url", None)
    opt_mode = getattr(args, "mode", None)
    opt_dim = getattr(args, "dim", None)

    if args.command == "mcp":
        from .mcp_server import main as mcp_main

        mcp_argv: list[str] = []
        if opt_store is not None:
            mcp_argv.append(f"--store={opt_store}")
        if opt_provider is not None:
            mcp_argv.append(f"--provider={opt_provider}")
        if opt_embed_model is not None:
            mcp_argv.append(f"--embed-model={opt_embed_model}")
        if opt_embed_url is not None:
            mcp_argv.append(f"--embed-url={opt_embed_url}")
        if opt_mode is not None:
            mcp_argv.append(f"--mode={opt_mode}")
        if opt_dim is not None:
            mcp_argv.append(f"--dim={opt_dim}")
        if args.auto_sleep_every is not None:
            mcp_argv.append(f"--auto-sleep-every={args.auto_sleep_every}")
        if args.ingest_root is not None:
            mcp_argv.append(f"--ingest-root={args.ingest_root}")
        if args.env_file is not None:
            mcp_argv.append(f"--env-file={args.env_file}")
        return mcp_main(mcp_argv)

    store_dir = opt_store or Path(".ahs_store")
    provider = opt_provider or "local"
    embedder, generator = _build_providers(
        provider,
        opt_dim,
        store_dir,
        embed_model=opt_embed_model,
        embed_url=opt_embed_url,
    )
    pipeline = AHSRAGPipeline.open_or_create(
        store_dir,
        embedder=embedder,
        generator=generator,
        mode=opt_mode,
    )

    if args.command == "ingest":
        created = pipeline.ingest_path(args.path)
        st = pipeline.status()
        print(f"Ingested {len(created)} chunks into {store_dir}")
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
