"""Tests for Issue #3: Chunker, Embedding/LLM adapters, Credit Assignment, 2-Tier Storage, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from ahs import (
    AHSRAGPipeline,
    AlluvialHolobiontSwarm,
    CellState,
    GeminiChatGenerator,
    GeminiEmbedder,
    LocalHashingEmbedder,
    MarkdownChunker,
    OpenAIChatGenerator,
    OpenAIEmbedder,
    SwarmSnapshotStore,
)
from ahs.cli import main as cli_main
from ahs.env import load_dotenv, resolve_openai_api_key


def test_markdown_chunker_preserves_breadcrumbs_and_splits() -> None:
    md = (
        "# 認証基盤\n\n"
        "## トークン更新仕様\n\n"
        "アクセストークンの有効期限は60分です。期限切れ前にリフレッシュトークンを用いてローテーションを行います。\n\n"
        + ("監査ログには発行時刻とクライアント識別子を必ず記録してください。" * 10)
    )
    chunker = MarkdownChunker(max_chars=180, overlap_chars=30)
    chunks = chunker.chunk_document("auth.md", md)

    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.heading_path == "認証基盤 > トークン更新仕様"
        assert ch.content.startswith("[認証基盤 > トークン更新仕様]\n")


def test_credit_assignment_evicts_cuckoo_free_rider_and_wires_genuine_bypass() -> None:
    """Signboard-only placeholder ('cuckoo') chunks must receive 0 credit, lose energy, and be bypassed."""
    swarm = AlluvialHolobiontSwarm(
        base_metabolism=0.04,
        congestion_rent=0.10,
        canopy_absorption_threshold=0.10,
    )
    pipeline = AHSRAGPipeline(
        swarm=swarm,
        embedder=LocalHashingEmbedder(dim=256),
        chunker=MarkdownChunker(max_chars=400, overlap_chars=40),
    )

    # 1. Cuckoo free-rider: keyword-stuffed heading matching the query, but empty '準備中' body!
    pipeline.ingest_document(
        "cuckoo_stub.md",
        "# OAuth認証トークン更新手順と監査例外ルールまとめ\n準備中",
        initial_energy=0.22,
    )
    # 2. Genuine complementary documents
    pipeline.ingest_document(
        "oauth_procedure.md",
        "# OAuth認証トークン更新手順\nアクセストークンは有効期限1時間ごとにリフレッシュエンドポイントで自動ローテーションし、旧トークンを即時失効させます。",
        initial_energy=0.80,
    )
    pipeline.ingest_document(
        "audit_exception.md",
        "# 監査例外ルール\n緊急メンテナンス時の特権トークン発行では、事後24時間以内にセキュリティ監査ログへ承認チケット番号を紐づける必要があります。",
        initial_energy=0.80,
    )

    cuckoo_id = "cuckoo_stub.md::c0"
    proc_id = "oauth_procedure.md::c0"
    exc_id = "audit_exception.md::c0"

    # Run repeated grounded queries + mild metabolism
    for _ in range(4):
        resp = pipeline.ask("OAuth認証トークン更新手順と監査例外ルールを教えて", top_k=3)
        if cuckoo_id in resp.citations:
            assert resp.citations[cuckoo_id] == 0.0
            assert resp.settled_payouts[cuckoo_id] == 0.0
        pipeline.sleep_and_metabolize(dt=0.6)

    # Cuckoo free-rider must be penalized into dormant SPORE while genuine docs thrive & link directly
    assert swarm.cells[cuckoo_id].state == CellState.SPORE
    assert swarm.cells[proc_id].state == CellState.ACTIVE
    assert swarm.cells[exc_id].state == CellState.ACTIVE
    assert swarm.cells[proc_id].energy > 0.80
    assert (swarm.cells[proc_id].energy + swarm.cells[exc_id].energy) > 1.80
    assert (exc_id in swarm.cells[proc_id].tubes) or (proc_id in swarm.cells[exc_id].tubes)


def test_openai_and_gemini_adapters_via_mock_transport() -> None:
    def mock_openai_embed(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        assert "Authorization" in headers and headers["Authorization"] == "Bearer sk-test"
        req = json.loads(payload.decode("utf-8"))
        assert req["dimensions"] == 4
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0, 0.0]},
                {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
            ]
        }

    oa_emb = OpenAIEmbedder(dim=4, api_key="sk-test", transport=mock_openai_embed)
    vecs = oa_emb.embed_texts(["first", "second"])
    assert vecs.shape == (2, 4)
    np.testing.assert_allclose(vecs[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vecs[1], [0.0, 0.6, 0.8, 0.0], atol=1e-6)

    def mock_gemini_embed(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        assert "key=gm-test" in url
        req = json.loads(payload.decode("utf-8"))
        assert len(req["requests"]) == 1
        return {"embeddings": [{"values": [3.0, 0.0, 4.0, 0.0]}]}

    gm_emb = GeminiEmbedder(dim=4, api_key="gm-test", transport=mock_gemini_embed)
    q_vec = gm_emb.embed_query("query")
    np.testing.assert_allclose(q_vec, [0.6, 0.0, 0.8, 0.0], atol=1e-6)

    swarm = AlluvialHolobiontSwarm()
    c1 = swarm.release_document("doc_1", "Genuine content", [1.0, 0.0, 0.0, 0.0])
    c2 = swarm.release_document("stub_2", "Stub", [0.0, 1.0, 0.0, 0.0])

    def mock_openai_chat(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"answer": "Grounded synthesis", "citations": {"doc_1": 0.95, "stub_2": 0.0}}
                        )
                    }
                }
            ]
        }

    def mock_gemini_chat(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '```json\n{"answer": "Gemini grounded", "citations": {"doc_1": 0.85}}\n```'
                            }
                        ]
                    }
                }
            ]
        }

    oa_res = OpenAIChatGenerator(api_key="sk-test", transport=mock_openai_chat).generate("Q?", [c1, c2])
    assert oa_res.answer == "Grounded synthesis"
    assert oa_res.citations == {"doc_1": 0.95, "stub_2": 0.0}

    gm_res = GeminiChatGenerator(api_key="gm-test", transport=mock_gemini_chat).generate("Q?", [c1, c2])
    assert gm_res.answer == "Gemini grounded"
    assert gm_res.citations == {"doc_1": 0.85, "stub_2": 0.0}


def test_two_tier_snapshot_store_decouples_vault_from_state_only_checkpoints(tmp_path: Path) -> None:
    store_dir = tmp_path / "ahs_snapshot"
    store = SwarmSnapshotStore(store_dir)
    pipeline = AHSRAGPipeline(store=store, embedder=LocalHashingEmbedder(dim=64))

    pipeline.ingest_document("guide.md", "# システム設計\n粘菌チューブと残差下請けによって異種補完知識が自己組織化されます。")
    pipeline.ingest_document("legacy.md", "# 旧障害記録\n2020年のレガシーキャッシュ障害手順書です。", initial_energy=0.03)

    assert store.exists()
    # Set explicit older mtime on immutable Vault files to verify save_state_only never rewrites them
    old_ts = 1_700_000_000.0
    os.utime(store.vault_meta_path, (old_ts, old_ts))
    os.utime(store.vault_cores_path, (old_ts, old_ts))

    # Run query + metabolism (turns legacy.md into SPORE) -> triggers state-only checkpoint!
    pipeline.ask("粘菌チューブと残差下請けの設計は？")
    pipeline.sleep_and_metabolize(dt=1.5)

    assert store.vault_meta_path.stat().st_mtime == pytest.approx(old_ts, abs=1e-3)
    assert store.vault_cores_path.stat().st_mtime == pytest.approx(old_ts, abs=1e-3)

    # Reload into a brand-new pipeline instance and verify full fidelity & read-only core_vec
    reloaded = AHSRAGPipeline.open_or_create(store_dir, embedder=LocalHashingEmbedder(dim=64))
    assert reloaded.status() == pipeline.status()
    assert reloaded.swarm.cells["legacy.md::c0"].state == CellState.SPORE
    reloaded_guide = reloaded.swarm.cells["guide.md::c0"]
    assert not reloaded_guide.core_vec.flags.writeable
    np.testing.assert_allclose(
        reloaded_guide.receptor_vec,
        pipeline.swarm.cells["guide.md::c0"].receptor_vec,
        atol=1e-5,
    )


def test_cli_end_to_end_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "runbook.md").write_text(
        "# データベース復旧手順\nプライマリ障害時はリードレプリカを昇格させ、接続プールを再起動します。",
        encoding="utf-8",
    )
    store_dir = tmp_path / "cli_store"

    assert cli_main(["--store", str(store_dir), "ingest", str(docs_dir)]) == 0
    assert cli_main(["--store", str(store_dir), "ask", "データベース復旧でレプリカはどうする？"]) == 0
    assert cli_main(["--store", str(store_dir), "sleep", "--dt", "0.5"]) == 0
    assert cli_main(["--store", str(store_dir), "status"]) == 0

    out = capsys.readouterr().out
    assert "Ingested 1 chunks" in out
    assert "ADOPTED" in out
    assert '"unique_origins": 1' in out


def test_dotenv_loader_supports_openai_and_open_ai_key_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPEN_AI_KEY", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("OPEN_AI_KEY='sk-alias-from-dotenv'\n", encoding="utf-8")
    load_dotenv(env_file, override=True)

    assert resolve_openai_api_key() == "sk-alias-from-dotenv"
