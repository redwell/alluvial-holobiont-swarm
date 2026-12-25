"""Agent long-term memory demo using OpenAI embeddings + citation-grounded synthesis.

Requires `OPENAI_API_KEY` in the environment (or `.env` in the repository root):
    export OPENAI_API_KEY="sk-..."
    uv run python examples/agent_memory_openai.py
"""

from __future__ import annotations

import sys

from ahs import LivingMemory, OpenAIChatGenerator
from ahs.env import load_dotenv, resolve_openai_api_key


def main() -> int:
    load_dotenv()
    if not resolve_openai_api_key():
        print("OPENAI_API_KEY is not set. Export OPENAI_API_KEY or copy .env.example to .env.", file=sys.stderr)
        return 1

    # Uses OpenAI `text-embedding-3-small` with cone-preserving defaults (zero write-time LLM calls!)
    mem = LivingMemory(embedder="openai")
    llm = OpenAIChatGenerator()

    mem.remember_many(
        [
            ("deploy_v1", "Production deploys happen every Friday at 16:00 JST using manual SSH scripts."),
            ("deploy_v2", "Updated policy: production deploys run Tue-Thu via GitHub Actions; Friday deploys are frozen."),
            ("oncall_note", "Primary on-call pager escalates to #platform-alerts after 5 minutes."),
            ("stale_spam", "Generic deployment buzzwords and unverified tips about production deploys."),
        ]
    )

    question = "When and how do we run production deployments now?"
    for turn in range(1, 4):
        hits = mem.recall(question, top_k=3)
        gen = llm.generate(question, hits.trace.cells)
        payouts = mem.feedback(hits, adopted=gen.citations)
        print(f"\n=== Turn {turn} ===")
        print(f"Answer   : {gen.answer}")
        print(f"Citations: {gen.citations}")
        print(f"Payouts  : { {k: round(v, 3) for k, v in payouts.items()} }")

    stats = mem.sleep()
    print(f"\nSwarm health after sleep: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
