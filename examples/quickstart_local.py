"""Zero-API-key quickstart demonstrating the LivingMemory lifecycle.

Run locally with zero external dependencies or API keys:
    uv run python examples/quickstart_local.py
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from ahs import LivingMemory


def main() -> None:
    # 1. Initialize zero-write-LLM memory (defaults to deterministic local hashing embedder)
    mem = LivingMemory()

    # 2. Remember facts (including a later policy revision + an unrelated specialist + noise)
    mem.remember("API rate limit v1: standard tier allows 60 requests per minute.", memory_id="rate_v1")
    mem.remember(
        "API rate limit v2 (supersedes v1): standard tier now allows 300 requests per minute.",
        memory_id="rate_v2",
    )
    mem.remember("Database backups run daily at 03:00 UTC to encrypted object storage.", memory_id="db_backup")
    mem.remember(
        "Unrelated clickbait stub stuffed with current standard API rate limit keywords.",
        memory_id="noise_spam",
    )

    # 3. Online recall + post-answer credit assignment (culls stale v1 & spam via 3-strike immune quarantine)
    for step in range(1, 5):
        hits = mem.recall("What is the current standard API rate limit?", top_k=3)
        adopted = ["rate_v2"] if "rate_v2" in hits.ids else []
        mem.feedback(hits, adopted=adopted)
        print(f"[Turn {step}] recalled={hits.ids} -> adopted={adopted}")

    # Verify the unrelated specialist remains intact
    db_hits = mem.recall("When do encrypted database backups run?", top_k=2)
    mem.feedback(db_hits, adopted=["db_backup"] if "db_backup" in db_hits.ids else [])
    print(f"[Specialist check] recalled={db_hits.ids}")

    # 4. Run metabolic crowding rent + sleep bypass consolidation
    sleep_stats = mem.sleep(dt=1.0)
    print(f"[After sleep] {sleep_stats}")

    # 5. Persist & reload two-tier snapshot (immutable Vault + lightweight dynamic State)
    with tempfile.TemporaryDirectory() as tmpdir:
        snap_dir = Path(tmpdir) / "agent_mem"
        mem.save(snap_dir)
        reloaded = LivingMemory.load(snap_dir)
        final_hits = reloaded.recall("current standard API rate limit", top_k=2, read_only=True)
        print(f"[Reloaded read_only recall] {final_hits.ids}")
        print("\nPrompt-ready context:\n" + final_hits.format_context())


if __name__ == "__main__":
    main()
