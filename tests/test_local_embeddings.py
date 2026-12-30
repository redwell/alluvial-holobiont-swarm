"""Tests for local CPU neural embedding adapters (Ollama, OpenAI-compat, FastEmbed, SentenceTransformers)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Sequence

import numpy as np
import pytest

from ahs import (
    AHSMCPServer,
    CallbackEmbedder,
    FastEmbedEmbedder,
    GeminiEmbedder,
    LivingMemory,
    OllamaEmbedder,
    OpenAICompatEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    VALID_EMBEDDER_PROVIDERS,
    infer_model_prefixes,
    resolve_embedder,
)
from ahs.embeddings import _default_json_post, _redact_url, canonicalize_provider
from ahs.presets import is_dense_neural_embedder


def test_infer_model_prefixes_for_known_families_and_no_false_positives() -> None:
    assert infer_model_prefixes("cl-nagoya/ruri-v3-70m") == ("検索クエリ: ", "検索文書: ")
    assert infer_model_prefixes("cl-nagoya/ruri-v3-310m") == ("検索クエリ: ", "検索文書: ")
    assert infer_model_prefixes("cl-nagoya/ruri-large-v2") == ("クエリ: ", "文章: ")
    assert infer_model_prefixes("intfloat/multilingual-e5-small") == ("query: ", "passage: ")
    assert infer_model_prefixes("nomic-embed-text") == ("search_query: ", "search_document: ")
    assert infer_model_prefixes("snowflake-arctic-embed2") == ("query: ", "")
    assert infer_model_prefixes("mxbai-embed-large") == (
        "Represent this sentence for searching relevant passages: ",
        "",
    )
    assert infer_model_prefixes("bge-m3") == ("", "")
    assert infer_model_prefixes("embeddinggemma") == ("", "")
    # No substring false positives for "e5" or "ruri"
    assert infer_model_prefixes("custom-v1e5-model") == ("", "")
    assert infer_model_prefixes("dense5-base") == ("", "")


def test_ollama_embedder_mock_transport_prefixes_and_url_security(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: List[dict] = []

    def fake_transport(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        body = json.loads(payload.decode("utf-8"))
        captured.append({"url": url, "headers": headers, "body": body})
        n = len(body["input"])
        return {"embeddings": [[3.0, 4.0, 0.0, 0.0] for _ in range(n)]}

    emb = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://0.0.0.0:11434/?token=secret#frag",
        transport=fake_transport,
    )
    # Bind-all 0.0.0.0 rewritten to 127.0.0.1, query preserved, fragment dropped, path appended cleanly!
    assert emb.base_url == "http://127.0.0.1:11434/api/embed?token=secret"
    assert _redact_url("http://user:pass@127.0.0.1:11434/api/embed?token=secret") == "http://127.0.0.1:11434/api/embed"
    assert OllamaEmbedder(base_url="http://127.0.0.1:11434/api/embeddings").base_url == "http://127.0.0.1:11434/api/embed"
    assert emb.is_dense_neural is True
    assert is_dense_neural_embedder(emb) is True

    doc_vecs = emb.embed_documents(["API rate limit v2 is 300 req/min."])
    assert emb.dim == 4
    assert doc_vecs.shape == (1, 4)
    np.testing.assert_allclose(doc_vecs[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)
    assert captured[-1]["body"]["input"] == ["search_document: API rate limit v2 is 300 req/min."]

    q_vec = emb.embed_query("rate limit")
    assert q_vec.shape == (4,)
    assert captured[-1]["body"]["input"] == ["search_query: rate limit"]
    emb.embed_query("search_query: rate limit")
    assert captured[-1]["body"]["input"] == ["search_query: rate limit"]

    # Blank OLLAMA_HOST falls back cleanly to default loopback
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    assert OllamaEmbedder().base_url == "http://127.0.0.1:11434/api/embed"

    # SSRF scheme & invalid URL guards
    for bad_url in ("file:///etc/passwd", "file:/etc/passwd", "ftp://127.0.0.1:11434", "http://:11434", "   "):
        with pytest.raises(ValueError):
            OllamaEmbedder(base_url=bad_url)

    # Dimension mismatch, NaN, inf, float32 overflow, bool entries, and malformed responses all raise cleanly
    emb_mismatch = OllamaEmbedder(dim=8, transport=fake_transport)
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        emb_mismatch.embed_texts(["hello"])

    for bad_resp in (
        {"embeddings": [[float("nan"), 1.0]]},
        {"embeddings": [[float("inf"), 1.0]]},
        {"embeddings": [[1e40, 1.0]]},
        {"embeddings": [[True, False]]},
    ):
        bad_emb = OllamaEmbedder(transport=lambda _u, _h, _p, r=bad_resp: r)  # type: ignore[misc]
        with pytest.raises(ValueError):
            bad_emb.embed_texts(["hello"])

    bad_str_emb = OllamaEmbedder(transport=lambda _u, _h, _p: "my embeddings error")  # type: ignore[arg-type,return-value]
    with pytest.raises(RuntimeError, match="expected JSON object"):
        bad_str_emb.embed_texts(["hello"])


def test_openai_compat_and_gemini_header_security_and_validation() -> None:
    captured: List[dict] = []

    def fake_transport(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        body = json.loads(payload.decode("utf-8"))
        captured.append({"url": url, "headers": headers, "body": body})
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 5.0, 0.0, 0.0]},
                {"index": 0, "embedding": [3.0, 4.0, 0.0, 0.0]},
            ]
        }

    emb = OpenAICompatEmbedder(
        model="bge-m3",
        base_url="http://127.0.0.1:1234/v1?api-version=2024",
        transport=fake_transport,
    )
    assert emb.base_url == "http://127.0.0.1:1234/v1/embeddings?api-version=2024"
    vecs = emb.embed_documents(["doc zero", "doc one"])
    assert emb.dim == 4
    assert "Authorization" not in captured[0]["headers"]
    np.testing.assert_allclose(vecs[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vecs[1], [0.0, 1.0, 0.0, 0.0], atol=1e-6)

    # Duplicate indices in OpenAI-compat response MUST raise
    dup_emb = OpenAICompatEmbedder(
        transport=lambda _u, _h, _p: {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}]}
    )
    with pytest.raises(RuntimeError, match="Duplicate embedding index"):
        dup_emb.embed_texts(["a", "b"])

    # Gemini sends API key in x-goog-api-key header (NOT URL query string) and checks row count!
    gem_calls: List[dict] = []

    def fake_gemini(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        gem_calls.append({"url": url, "headers": headers})
        return {"embeddings": [{"values": [3.0, 4.0]}]}

    gem = GeminiEmbedder(dim=2, api_key="SUPER_SECRET_GEMINI_KEY", transport=fake_gemini)
    res = gem.embed_texts(["one"])
    assert res.shape == (1, 2)
    assert "SUPER_SECRET_GEMINI_KEY" not in gem_calls[0]["url"]
    assert gem_calls[0]["headers"]["x-goog-api-key"] == "SUPER_SECRET_GEMINI_KEY"
    with pytest.raises(RuntimeError, match="Expected 2 embeddings from Gemini"):
        gem.embed_texts(["one", "two"])

    # Network error redacts credentials and query params
    with pytest.raises(RuntimeError) as exc_info:
        _default_json_post("http://user:TOPSECRET@127.0.0.1:1/embed?key=QUERYSECRET", {}, b"{}", timeout=0.5)
    err_txt = str(exc_info.value)
    assert "TOPSECRET" not in err_txt
    assert "QUERYSECRET" not in err_txt


def test_fastembed_and_sentence_transformer_edge_cases() -> None:
    calls: List[tuple[str, List[str]]] = []

    class _FakeFastEmbed:
        def embed(self, texts: Sequence[str]):
            calls.append(("embed", list(texts)))
            for _ in texts:
                yield np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def query_embed(self, texts: Sequence[str]):
            calls.append(("query_embed", list(texts)))
            for _ in texts:
                yield np.array([0.0, 3.0, 4.0, 0.0], dtype=np.float32)

        def passage_embed(self, texts: Sequence[str]):
            calls.append(("passage_embed", list(texts)))
            for _ in texts:
                yield np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)

    # Independent query_prefix keeps passage_embed active for documents!
    emb_partial = FastEmbedEmbedder(
        model="intfloat/multilingual-e5-small",
        query_prefix="Q: ",
        _model_instance=_FakeFastEmbed(),
    )
    assert emb_partial.format_query("hi") == "Q: hi"
    emb_partial.embed_documents(["社内マニュアル"])
    emb_partial.embed_query("手順")
    assert calls == [("passage_embed", ["社内マニュアル"]), ("embed", ["Q: 手順"])]

    # SentenceTransformer handles 1D single-text output, np.int64 dim, and rejects row-count mismatch
    class _FakeST:
        def get_sentence_embedding_dimension(self):
            return np.int64(4)

        def encode(self, texts: Sequence[str], *, normalize_embeddings: bool = True, convert_to_numpy: bool = True):
            if len(texts) == 1:
                return np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)  # 1D return
            return np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)  # wrong row count for 2 texts

    st_emb = SentenceTransformerEmbedder(model="cl-nagoya/ruri-v3-70m", _model_instance=_FakeST())
    assert st_emb.dim == 4
    single = st_emb.embed_documents(["1件だけ"])
    assert single.shape == (1, 4)
    np.testing.assert_allclose(single[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)
    with pytest.raises(ValueError, match="Expected 2 embedding rows"):
        st_emb.embed_documents(["one", "two"])

    # CallbackEmbedder rejects NaN and wrong row count
    cb_nan = CallbackEmbedder(2, lambda ts: [[float("nan"), 1.0] for _ in ts])
    with pytest.raises(ValueError, match="non-finite"):
        cb_nan.embed_texts(["hi"])


def test_mcp_converts_provider_runtime_and_import_errors_to_tool_errors(tmp_path: Path) -> None:
    # Unreachable Ollama server returns clean MCP tool error (isError=True), NOT -32603 ERR_INTERNAL!
    failing_ol = OllamaEmbedder(
        transport=lambda _u, _h, _p: (_ for _ in ()).throw(RuntimeError("Could not reach Ollama at http://127.0.0.1:11434/api/embed"))
    )
    srv = AHSMCPServer(LivingMemory(embedder=failing_ol, mode="wiki"))
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "remember", "arguments": {"content": "hello"}},
        }
    )
    assert isinstance(resp, dict) and "result" in resp
    assert resp["result"]["isError"] is True
    assert "Could not reach Ollama" in resp["result"]["content"][0]["text"]

    # Missing optional dependency (ImportError) also returns clean isError=True with install hint!
    class _MissingDepEmbedder(FastEmbedEmbedder):
        def _get_backend(self):
            raise ImportError('Install with: pip install "alluvial-holobiont-swarm[local-embed]"')

    srv_imp = AHSMCPServer(LivingMemory(embedder=_MissingDepEmbedder(), mode="wiki"))
    resp_imp = srv_imp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "remember", "arguments": {"content": "hello"}},
        }
    )
    assert isinstance(resp_imp, dict) and "result" in resp_imp
    assert resp_imp["result"]["isError"] is True
    assert "local-embed" in resp_imp["result"]["content"][0]["text"]

    # Anti-ancestor .env hijacking: OpenAIEmbedder(auto_load_dotenv=False) does NOT read cwd .env
    untrusted_dir = tmp_path / "untrusted"
    untrusted_dir.mkdir()
    (untrusted_dir / ".env").write_text("OPENAI_API_KEY=hijacked_secret\n", encoding="utf-8")
    old_cwd = Path.cwd()
    old_key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        os.chdir(untrusted_dir)
        oa = OpenAIEmbedder(auto_load_dotenv=False)
        assert oa.api_key == ""
    finally:
        os.chdir(old_cwd)
        if old_key is not None:
            os.environ["OPENAI_API_KEY"] = old_key


def test_resolve_embedder_validation_and_no_probe_on_load(tmp_path: Path) -> None:
    assert set(VALID_EMBEDDER_PROVIDERS) == {
        "local",
        "openai",
        "gemini",
        "ollama",
        "openai-compat",
        "fastembed",
        "hf",
    }
    assert canonicalize_provider("ONNX") == "fastembed"
    assert canonicalize_provider("sentence-transformers") == "hf"
    assert canonicalize_provider("openai_compat") == "openai-compat"

    # Passing embed_model / embed_url alongside an Embedder instance raises cleanly
    ol = OllamaEmbedder()
    with pytest.raises(ValueError, match="already-constructed Embedder"):
        LivingMemory(embedder=ol, embed_model="bge-m3")
    with pytest.raises(ValueError, match="does not accept embed_url"):
        resolve_embedder("fastembed", base_url="http://localhost:11434")
    with pytest.raises(ValueError, match="does not accept embed_model"):
        resolve_embedder("local", model="foo")

    # LivingMemory.load() with unprobed OllamaEmbedder instance MUST NOT trigger a live HTTP probe!
    store_dir = tmp_path / "no_probe_store"
    probe_count = 0

    def counting_transport(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
        nonlocal probe_count
        probe_count += 1
        body = json.loads(payload.decode("utf-8"))
        return {"embeddings": [[1.0, 0.0, 0.0, 0.0] for _ in body["input"]]}

    m1 = LivingMemory.open(store_dir, embedder=OllamaEmbedder(transport=counting_transport), mode="wiki")
    m1.remember("stored fact", memory_id="f1")
    assert probe_count == 1

    fresh_ol = OllamaEmbedder(transport=counting_transport)
    m2 = LivingMemory.load(store_dir, embedder=fresh_ol)
    assert probe_count == 1  # Zero network calls during load()!
    assert m2.embedder.dim == 4


def test_mcp_subprocess_aliases_and_provider_switch_isolation(tmp_path: Path) -> None:
    store_dir = tmp_path / "ollama_mcp_store"
    # Clean all inherited AHS_* env vars for strict test isolation
    env = {k: v for k, v in os.environ.items() if not k.startswith("AHS_")}
    env["AHS_STORE"] = str(store_dir)
    env["AHS_PROVIDER"] = "openai-compat"
    env["AHS_EMBED_MODEL"] = "lmstudio-model"
    env["AHS_EMBED_URL"] = "http://127.0.0.1:1234"
    env["AHS_MODE"] = "wiki"

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "status", "arguments": {}}},
    ]
    # CLI --provider onnx (alias!) overrides AHS_PROVIDER="openai-compat" AND drops stale AHS_EMBED_MODEL/URL!
    proc = subprocess.run(
        [sys.executable, "-m", "ahs.cli", "mcp", "--provider", "onnx"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    out = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    st = out[1]["result"]["structuredContent"]
    assert st["embedder"] == "FastEmbedEmbedder"
    assert st["embed_model"] == "google/embeddinggemma-300m"
    assert st["mode"] == "wiki"


def test_fastembed_cache_dir_precedence_avoids_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    monkeypatch.delenv("AHS_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    # 4a. Default with no env vars uses ~/.cache/ahs/fastembed (NOT /tmp)
    e_home = FastEmbedEmbedder()
    assert Path(e_home.cache_dir) == Path.home() / ".cache" / "ahs" / "fastembed"
    assert not e_home.cache_dir.startswith("/tmp")

    # 4b. XDG_CACHE_HOME is respected when set
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    e_default = FastEmbedEmbedder()
    assert Path(e_default.cache_dir) == tmp_path / "xdg" / "ahs" / "fastembed"

    # 3. AHS_CACHE_DIR overrides XDG_CACHE_HOME
    monkeypatch.setenv("AHS_CACHE_DIR", str(tmp_path / "ahs_cache"))
    e_ahs = FastEmbedEmbedder()
    assert Path(e_ahs.cache_dir) == tmp_path / "ahs_cache" / "fastembed"

    # 2. FASTEMBED_CACHE_PATH overrides AHS_CACHE_DIR
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "fe_cache"))
    e_fe = FastEmbedEmbedder()
    assert Path(e_fe.cache_dir) == tmp_path / "fe_cache"

    # 1. Explicit cache_dir wins over all env vars; blank explicit cache_dir raises ValueError
    e_explicit = FastEmbedEmbedder(cache_dir=str(tmp_path / "explicit"))
    assert Path(e_explicit.cache_dir) == tmp_path / "explicit"
    with pytest.raises(ValueError, match="cache_dir must not be empty"):
        FastEmbedEmbedder(cache_dir="   ")

