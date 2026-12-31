"""Embedding adapters: local hashing, OpenAI/Gemini APIs, and local CPU neural models.

Zero extra runtime dependencies are required for `local`, `openai`, `gemini`,
`ollama`, and `openai-compat` (LM Studio / llama.cpp / vLLM). Optional extras add
in-process CPU ONNX (`fastembed`) and HuggingFace (`sentence-transformers`, e.g. `ruri-v3`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from .env import load_dotenv, resolve_openai_api_key
from .models import Vector, normalize


_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_KANJI_RE = re.compile(r"[一-龥々〆ヵヶ]{2,}")
_KATAKANA_RE = re.compile(r"[ァ-ヴー]{2,}")
_NON_WS_RE = re.compile(r"\s+")
_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_E5_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])m?e5(?:[^a-z0-9]|$)")
_RURI_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])ruri(?:[^a-z0-9]|$)")
_RURI_V3_RE = re.compile(r"(?:^|[^a-z0-9])ruri[-_]?v3(?:[^a-z0-9]|$)")

MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap

HttpTransport = Callable[[str, Dict[str, str], bytes], Dict[str, object]]

VALID_EMBEDDER_PROVIDERS: Tuple[str, ...] = (
    "local",
    "openai",
    "gemini",
    "ollama",
    "openai-compat",
    "fastembed",
    "hf",
)

_PROVIDER_ALIASES: Dict[str, str] = {
    "local": "local",
    "openai": "openai",
    "gemini": "gemini",
    "ollama": "ollama",
    "openai-compat": "openai-compat",
    "openai_compat": "openai-compat",
    "fastembed": "fastembed",
    "onnx": "fastembed",
    "hf": "hf",
    "huggingface": "hf",
    "sentence-transformers": "hf",
    "sentence_transformers": "hf",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to prevent leaking Authorization headers or SSRF pivoting."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked for security",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def canonicalize_provider(provider: str) -> str:
    """Normalize a provider name or alias into one of `VALID_EMBEDDER_PROVIDERS`."""
    if not isinstance(provider, str):
        raise TypeError(f"provider must be a string, got {type(provider).__name__}")
    key = provider.strip().lower()
    canonical = _PROVIDER_ALIASES.get(key)
    if canonical is None:
        valid = ", ".join(repr(p) for p in VALID_EMBEDDER_PROVIDERS)
        raise ValueError(f"Unknown embedder provider: {provider!r}. Expected one of {valid}.")
    return canonical


def _validate_dim_opt(dim: int | None) -> int | None:
    if dim is None:
        return None
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be an integer >= 1, got {dim!r}")
    return dim


def _redact_url(url: str) -> str:
    """Strip userinfo, query parameters, and fragments before including a URL in errors."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parts.port
        except ValueError:
            port = None
        netloc = f"{host}:{port}" if port is not None else host
        if parts.scheme and netloc:
            return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        pass
    return "<redacted-url>"


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"Embedding endpoint URL must not be empty or contain whitespace/control chars: {_redact_url(cleaned)!r}")
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in ("http", "https"):
        raise ValueError("Embedding endpoint URL must use http:// or https://")
    if not parts.hostname:
        raise ValueError("Embedding endpoint URL must specify a non-empty hostname")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"Embedding endpoint URL has invalid port: {exc}") from exc
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def _rewrite_bind_all_netloc(parts: urllib.parse.SplitResult) -> str:
    """Rewrite daemon bind-all hosts (0.0.0.0 / ::) to loopback for client requests."""
    host = parts.hostname
    if host not in ("0.0.0.0", "::"):
        return parts.netloc
    loopback = "127.0.0.1" if host == "0.0.0.0" else "[::1]"
    auth = ""
    if parts.username is not None:
        auth = parts.username if parts.password is None else f"{parts.username}:{parts.password}"
        auth += "@"
    port = parts.port
    return f"{auth}{loopback}:{port}" if port is not None else f"{auth}{loopback}"


def infer_model_prefixes(model_name: str) -> Tuple[str, str]:
    """Infer standard `(query_prefix, document_prefix)` for well-known embedding families."""
    low = model_name.strip().lower()
    if _RURI_V3_RE.search(low):
        return ("検索クエリ: ", "検索文書: ")
    if _RURI_TOKEN_RE.search(low):
        return ("クエリ: ", "文章: ")
    if _E5_TOKEN_RE.search(low):
        return ("query: ", "passage: ")
    if "nomic-embed" in low:
        return ("search_query: ", "search_document: ")
    if "snowflake-arctic-embed" in low:
        return ("query: ", "")
    if "mxbai-embed" in low:
        return ("Represent this sentence for searching relevant passages: ", "")
    return ("", "")


def _apply_prefix(prefix: str, text: str) -> str:
    if not prefix or text.startswith(prefix):
        return text
    return f"{prefix}{text}"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed in embedding response: {token}")


def _default_json_post(
    url: str,
    headers: Dict[str, str],
    payload: bytes,
    *,
    timeout: float = 60.0,
) -> Dict[str, object]:
    safe_url = _validate_http_url(url)
    redacted = _redact_url(safe_url)
    req = urllib.request.Request(safe_url, data=payload, headers=headers, method="POST")
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
            raw_bytes = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(512).decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        detail = f": {body}" if body else ""
        raise RuntimeError(f"Embedding HTTP request to {redacted} failed with status {exc.code}{detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach embedding endpoint {redacted}: {exc.reason}") from exc
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Embedding network error talking to {redacted}: {exc}") from exc

    if len(raw_bytes) > MAX_HTTP_RESPONSE_BYTES:
        raise RuntimeError(f"Embedding response from {redacted} exceeded {MAX_HTTP_RESPONSE_BYTES} bytes")

    try:
        decoded = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Invalid JSON response from embedding endpoint {redacted}: {exc}") from exc

    if not isinstance(decoded, dict):
        raise RuntimeError(
            f"Unexpected JSON response from {redacted}: expected object, got {type(decoded).__name__}"
        )
    return decoded  # type: ignore[return-value]


def _normalize_rows(
    rows: Sequence[Sequence[float]] | np.ndarray,
    expected_dim: int | None,
    *,
    expected_count: int | None = None,
) -> Tuple[np.ndarray, int]:
    if isinstance(rows, np.ndarray):
        if rows.dtype == np.bool_ or not (np.issubdtype(rows.dtype, np.floating) or np.issubdtype(rows.dtype, np.integer)):
            raise ValueError(f"Embedding array must have numeric non-bool dtype, got {rows.dtype}")
        raw64 = rows.astype(np.float64, copy=False)
    else:
        if not isinstance(rows, (list, tuple)):
            raise ValueError(f"Embedding rows must be a sequence or ndarray, got {type(rows).__name__}")
        validated_rows: List[List[float]] = []
        for row in rows:
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.dtype == np.bool_ or not (
                    np.issubdtype(row.dtype, np.floating) or np.issubdtype(row.dtype, np.integer)
                ):
                    raise ValueError("Each embedding row must be a 1D numeric non-bool vector")
                validated_rows.append(row.astype(np.float64, copy=False).tolist())
            elif isinstance(row, (list, tuple)):
                clean_row: List[float] = []
                for v in row:
                    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                        raise ValueError(f"Embedding entries must be finite numbers, got {type(v).__name__}")
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise ValueError("Embedding vector contains non-finite value (NaN/Inf)")
                    clean_row.append(fv)
                validated_rows.append(clean_row)
            else:
                raise ValueError(f"Each embedding row must be a sequence, got {type(row).__name__}")
        try:
            raw64 = np.asarray(validated_rows, dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"Inconsistent embedding row lengths: {exc}") from exc

    if raw64.ndim != 2 or raw64.shape[1] == 0:
        raise ValueError(f"Embedding response must be a 2D array (N, dim), got shape {raw64.shape}")
    if expected_count is not None and raw64.shape[0] != expected_count:
        raise ValueError(f"Expected {expected_count} embedding rows, got {raw64.shape[0]}")
    if not np.all(np.isfinite(raw64)):
        raise ValueError("Embedding matrix contains non-finite values (NaN/Inf)")
    if np.any(np.abs(raw64) > float(np.finfo(np.float32).max)):
        raise ValueError("Embedding values overflowed float32 precision")

    dim = int(raw64.shape[1])
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {dim}")

    norms = np.linalg.norm(raw64, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    out = (raw64 / safe_norms).astype(np.float32)
    zero_mask = norms[:, 0] <= 1e-12
    if np.any(zero_mask):
        out = out.copy()
        out[zero_mask] = 0.0
    return out, dim


def _parse_openai_style_data(resp: Any, expected_count: int, redacted_url: str) -> List[Sequence[float]]:
    if not isinstance(resp, dict):
        raise RuntimeError(f"Unexpected response from {redacted_url}: expected JSON object")
    raw_data = resp.get("data")
    if not isinstance(raw_data, list):
        raise RuntimeError(f"Unexpected response from {redacted_url}: missing 'data' list")
    if len(raw_data) != expected_count:
        raise RuntimeError(f"Expected {expected_count} embeddings from {redacted_url}, got {len(raw_data)}")

    ordered: List[Sequence[float] | None] = [None] * expected_count
    seen_indices: set[int] = set()
    for pos, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise RuntimeError(f"Malformed embedding item at position {pos} from {redacted_url}")
        raw_idx = item.get("index", pos)
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not (0 <= raw_idx < expected_count):
            raise RuntimeError(f"Invalid embedding index {raw_idx!r} from {redacted_url}")
        if raw_idx in seen_indices:
            raise RuntimeError(f"Duplicate embedding index {raw_idx} from {redacted_url}")
        emb = item.get("embedding")
        if not isinstance(emb, (list, tuple, np.ndarray)):
            raise RuntimeError(f"Missing or invalid 'embedding' vector at index {raw_idx} from {redacted_url}")
        seen_indices.add(raw_idx)
        ordered[raw_idx] = emb

    return [row for row in ordered if row is not None]


def _validate_embed_texts(texts: Sequence[str], *, label: str = "Text") -> None:
    for item in texts:
        if not isinstance(item, str):
            raise TypeError(f"{label} must be a str, got {type(item).__name__}")
        if "\x00" in item:
            raise ValueError(f"{label} must not contain null bytes ('\\x00')")


class Embedder(ABC):
    """Abstract embedding interface mapping text to unit vectors."""

    is_dense_neural: bool = False
    has_inprocess_threads: bool = False

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (N, dim) float32 array of unit vectors."""

    def format_query(self, text: str) -> str:
        """Optional query-side instruction/prefix formatting (identity for symmetric embedders)."""
        return text

    def format_document(self, text: str) -> str:
        """Optional document-side prefix formatting (identity for symmetric embedders)."""
        return text

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of queries using query-side formatting if configured."""
        _validate_embed_texts(texts, label="Query text")
        return self.embed_texts([self.format_query(t) for t in texts])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of documents using document-side formatting if configured."""
        _validate_embed_texts(texts, label="Document text")
        return self.embed_texts([self.format_document(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
        if not isinstance(text, str):
            raise TypeError(f"Query text must be a str, got {type(text).__name__}")
        if "\x00" in text:
            raise ValueError("Query text must not contain null bytes ('\\x00')")
        if not text.strip():
            raise ValueError("Query text must not be empty")
        mat = self.embed_queries([text])
        return mat[0]


def extract_multilingual_features(text: str) -> Dict[str, float]:
    """Extract high-signal content terms (Latin words, Kanji compounds, Katakana terms) + light char bigrams."""
    lowered = text.lower()
    weights: Dict[str, float] = {}

    def add(feat: str, w: float) -> None:
        weights[feat] = weights.get(feat, 0.0) + w

    words = _WORD_RE.findall(lowered)
    for w in words:
        add(f"w:{w}", 3.0)
    for i in range(len(words) - 1):
        add(f"wb:{words[i]}_{words[i + 1]}", 2.0)

    for kj in _KANJI_RE.findall(lowered):
        add(f"kj:{kj}", 3.5)
        if len(kj) > 2:
            for i in range(len(kj) - 1):
                add(f"kj2:{kj[i : i + 2]}", 2.0)

    for kt in _KATAKANA_RE.findall(lowered):
        add(f"kt:{kt}", 3.5)
        for sub_n in (3, 4):
            if len(kt) > sub_n:
                for i in range(len(kt) - sub_n + 1):
                    add(f"kt{sub_n}:{kt[i : i + sub_n]}", 1.5)

    compact = _NON_WS_RE.sub(" ", lowered).strip()
    if len(compact) >= 2:
        for i in range(len(compact) - 1):
            gram = compact[i : i + 2]
            if " " not in gram:
                add(f"c2:{gram}", 0.25)

    if not weights:
        for ch in lowered:
            if ch.isalnum():
                add(f"u1:{ch}", 1.0)

    return weights


class LocalHashingEmbedder(Embedder):
    """Deterministic, zero-dependency signed feature-hashing embedder (blake2b-backed)."""

    is_dense_neural: bool = False

    def __init__(self, dim: int = 256) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 16:
            raise ValueError("dim must be an integer >= 16")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            feats = extract_multilingual_features(text)
            vec = np.zeros(self._dim, dtype=np.float32)
            for token, tf in feats.items():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                h_val = int.from_bytes(digest, "little")
                bucket = h_val % self._dim
                sign = 1.0 if ((h_val >> 32) & 1) == 0 else -1.0
                weight = math.log1p(tf)
                vec[bucket] += sign * weight
            n = float(np.linalg.norm(vec))
            if n > 1e-12:
                out[row_idx] = vec / n
            else:
                out[row_idx, 0] = 1.0
        return out


class CallbackEmbedder(Embedder):
    """Adapter wrapping any custom callable (e.g., sentence-transformers or custom API)."""

    def __init__(
        self,
        dim: int,
        fn: Callable[[Sequence[str]], Sequence[Sequence[float]] | np.ndarray],
        *,
        is_dense_neural: bool = False,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        validated = _validate_dim_opt(dim)
        assert validated is not None
        self._dim = validated
        self._fn = fn
        self.is_dense_neural = bool(is_dense_neural)
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix

    @property
    def dim(self) -> int:
        return self._dim

    def format_query(self, text: str) -> str:
        return _apply_prefix(self._query_prefix, text)

    def format_document(self, text: str) -> str:
        return _apply_prefix(self._document_prefix, text)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        raw = self._fn(texts)
        out, _ = _normalize_rows(raw, self._dim, expected_count=len(texts))
        return out


class OpenAIEmbedder(Embedder):
    """Lightweight OpenAI Embeddings REST adapter (`OPENAI_API_KEY`)."""

    is_dense_neural: bool = True

    def __init__(
        self,
        model: str | None = None,
        dim: int = 1536,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1/embeddings",
        transport: HttpTransport | None = None,
        *,
        auto_load_dotenv: bool = True,
    ) -> None:
        validated = _validate_dim_opt(dim)
        assert validated is not None
        if auto_load_dotenv:
            load_dotenv()
        self.model = model or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self._dim = validated
        self.api_key = resolve_openai_api_key(api_key, auto_load_dotenv=auto_load_dotenv)
        self.base_url = _validate_http_url(base_url)
        self._transport = transport or _default_json_post

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbedder")

        body: Dict[str, object] = {"model": self.model, "input": list(texts)}
        if self.model.startswith("text-embedding-3"):
            body["dimensions"] = self._dim

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        resp = self._transport(self.base_url, headers, json.dumps(body).encode("utf-8"))
        rows = _parse_openai_style_data(resp, len(texts), _redact_url(self.base_url))
        out, _ = _normalize_rows(rows, self._dim, expected_count=len(texts))
        return out


class GeminiEmbedder(Embedder):
    """Lightweight Google Gemini batchEmbedContents REST adapter (`GEMINI_API_KEY`)."""

    is_dense_neural: bool = True

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        api_key: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        validated = _validate_dim_opt(dim)
        assert validated is not None
        self.model = model
        self._dim = validated
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._transport = transport or _default_json_post

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiEmbedder")

        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
        requests_payload = [
            {
                "model": model_path,
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self._dim,
            }
            for t in texts
        ]
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        resp = self._transport(url, headers, json.dumps({"requests": requests_payload}).encode("utf-8"))
        if not isinstance(resp, dict) or not isinstance(resp.get("embeddings"), list):
            raise RuntimeError(f"Unexpected Gemini embed response from {_redact_url(url)}: missing 'embeddings' list")
        raw_embs = resp["embeddings"]
        if len(raw_embs) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings from Gemini, got {len(raw_embs)}")
        rows: List[Sequence[float]] = []
        for idx, item in enumerate(raw_embs):
            if not isinstance(item, dict) or not isinstance(item.get("values"), (list, tuple, np.ndarray)):
                raise RuntimeError(f"Malformed Gemini embedding item at index {idx}")
            rows.append(item["values"])
        out, _ = _normalize_rows(rows, self._dim, expected_count=len(texts))
        return out


def _normalize_ollama_url(raw_url: str | None) -> str:
    if raw_url is not None:
        base = raw_url.strip()
        if not base:
            raise ValueError("Ollama base_url must not be empty")
    else:
        env_host = (os.environ.get("OLLAMA_HOST") or "").strip()
        base = env_host or "http://127.0.0.1:11434"

    if "://" not in base:
        if _SCHEME_PREFIX_RE.match(base) and not re.match(r"^[a-zA-Z0-9.-]+:\d+(?:/|$)", base):
            raise ValueError("Embedding endpoint URL must use http:// or https://")
        base = f"http://{base}"

    validated = _validate_http_url(base)
    parts = urllib.parse.urlsplit(validated)
    netloc = _rewrite_bind_all_netloc(parts)
    path = parts.path.rstrip("/")
    if path.endswith("/api/embeddings"):
        path = path[: -len("/api/embeddings")] + "/api/embed"
    elif not path.endswith("/api/embed"):
        path = f"{path}/api/embed"
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, parts.query, ""))


class OllamaEmbedder(Embedder):
    """Zero-dependency local Ollama `/api/embed` adapter (CPU / Apple Silicon / GPU).

    Recommended CPU-friendly models: `nomic-embed-text`, `bge-m3`, `embeddinggemma`,
    `mxbai-embed-large`, `snowflake-arctic-embed2`.
    """

    is_dense_neural: bool = True

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str | None = None,
        dim: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Ollama model name must not be empty")
        self.model = model.strip()
        self.base_url = _normalize_ollama_url(base_url)
        self._dim: int | None = _validate_dim_opt(dim)
        inferred_q, inferred_d = infer_model_prefixes(self.model)
        self._query_prefix = inferred_q if query_prefix is None else query_prefix
        self._document_prefix = inferred_d if document_prefix is None else document_prefix
        self._transport = transport or _default_json_post

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed_texts(["dimension probe"])
        assert self._dim is not None
        return self._dim

    def format_query(self, text: str) -> str:
        return _apply_prefix(self._query_prefix, text)

    def format_document(self, text: str) -> str:
        return _apply_prefix(self._document_prefix, text)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)

        body: Dict[str, object] = {"model": self.model, "input": list(texts)}
        headers = {"Content-Type": "application/json"}
        resp = self._transport(self.base_url, headers, json.dumps(body).encode("utf-8"))
        redacted = _redact_url(self.base_url)
        if not isinstance(resp, dict):
            raise RuntimeError(f"Unexpected Ollama embed response from {redacted}: expected JSON object")
        if isinstance(resp.get("embeddings"), list):
            raw_rows: Any = resp["embeddings"]
        elif isinstance(resp.get("embedding"), list) and len(texts) == 1:
            raw_rows = [resp["embedding"]]
        else:
            raise RuntimeError(
                f"Unexpected Ollama embed response from {redacted}: missing 'embeddings' list"
            )
        if len(raw_rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings from Ollama, got {len(raw_rows)}")
        out, detected_dim = _normalize_rows(raw_rows, self._dim, expected_count=len(texts))
        if self._dim is None:
            self._dim = detected_dim
        return out


def _normalize_openai_compat_url(raw_url: str | None) -> str:
    if raw_url is not None:
        base = raw_url.strip()
        if not base:
            raise ValueError("OpenAI-compatible base_url must not be empty")
    else:
        base = "http://127.0.0.1:1234/v1/embeddings"

    if "://" not in base:
        if _SCHEME_PREFIX_RE.match(base) and not re.match(r"^[a-zA-Z0-9.-]+:\d+(?:/|$)", base):
            raise ValueError("Embedding endpoint URL must use http:// or https://")
        base = f"http://{base}"

    validated = _validate_http_url(base)
    parts = urllib.parse.urlsplit(validated)
    netloc = _rewrite_bind_all_netloc(parts)
    path = parts.path.rstrip("/")
    if not (path.endswith("/embeddings") or path.endswith("/embed")):
        if path.endswith("/v1"):
            path = f"{path}/embeddings"
        else:
            path = f"{path}/v1/embeddings"
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, parts.query, ""))


class OpenAICompatEmbedder(Embedder):
    """Zero-dependency OpenAI-compatible local server adapter (LM Studio, llama.cpp, vLLM, cembedding)."""

    is_dense_neural: bool = True

    def __init__(
        self,
        model: str = "default",
        *,
        base_url: str | None = None,
        dim: int | None = None,
        api_key: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Model name must not be empty")
        self.model = model.strip()
        self.base_url = _normalize_openai_compat_url(base_url)
        self._dim: int | None = _validate_dim_opt(dim)
        self.api_key = (api_key if api_key is not None else os.environ.get("AHS_EMBED_API_KEY", "")).strip()
        inferred_q, inferred_d = infer_model_prefixes(self.model)
        self._query_prefix = inferred_q if query_prefix is None else query_prefix
        self._document_prefix = inferred_d if document_prefix is None else document_prefix
        self._transport = transport or _default_json_post

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed_texts(["dimension probe"])
        assert self._dim is not None
        return self._dim

    def format_query(self, text: str) -> str:
        return _apply_prefix(self._query_prefix, text)

    def format_document(self, text: str) -> str:
        return _apply_prefix(self._document_prefix, text)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)

        body: Dict[str, object] = {"model": self.model, "input": list(texts)}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = self._transport(self.base_url, headers, json.dumps(body).encode("utf-8"))
        rows = _parse_openai_style_data(resp, len(texts), _redact_url(self.base_url))
        out, detected_dim = _normalize_rows(rows, self._dim, expected_count=len(texts))
        if self._dim is None:
            self._dim = detected_dim
        return out


def _resolve_fastembed_cache_dir(explicit_cache_dir: str | None) -> tuple[Path, bool]:
    """Resolve persistent FastEmbed cache directory avoiding small/volatile /tmp defaults.

    Precedence:
      1. Explicit `cache_dir` argument
      2. `FASTEMBED_CACHE_PATH` environment variable
      3. `AHS_CACHE_DIR` environment variable (`<AHS_CACHE_DIR>/fastembed`)
      4. Persistent user cache (`$XDG_CACHE_HOME/ahs/fastembed` or `~/.cache/ahs/fastembed`)
    Returns `(path, is_explicit)`.
    """
    if explicit_cache_dir is not None:
        cleaned = str(explicit_cache_dir).strip()
        if not cleaned:
            raise ValueError("cache_dir must not be empty")
        return Path(cleaned).expanduser(), True

    env_fe = (os.environ.get("FASTEMBED_CACHE_PATH") or "").strip()
    if env_fe:
        return Path(env_fe).expanduser(), True

    env_ahs = (os.environ.get("AHS_CACHE_DIR") or "").strip()
    if env_ahs:
        return Path(env_ahs).expanduser() / "fastembed", True

    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "ahs" / "fastembed", False


class FastEmbedEmbedder(Embedder):
    """In-process CPU ONNX embedder via optional `fastembed` (no PyTorch required).

    Install with: `pip install "alluvial-holobiont-swarm[local-embed]"`
    Default model: `google/embeddinggemma-300m` (768d, multilingual/Japanese katakana verified, ~11 ms on CPU).
    Caches models persistently under `~/.cache/ahs/fastembed` (or `FASTEMBED_CACHE_PATH` / `AHS_CACHE_DIR`)
    rather than volatile `/tmp`.
    """

    is_dense_neural: bool = True
    has_inprocess_threads: bool = True

    def __init__(
        self,
        model: str = "google/embeddinggemma-300m",
        *,
        dim: int | None = None,
        threads: int | None = None,
        cache_dir: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        _model_instance: Any | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("FastEmbed model name must not be empty")
        self.model = model.strip()
        self._dim: int | None = _validate_dim_opt(dim)
        if threads is None:
            raw_threads = os.environ.get("AHS_EMBED_THREADS", "").strip()
            if raw_threads:
                try:
                    parsed_threads = int(raw_threads)
                except ValueError as exc:
                    raise ValueError(
                        f"AHS_EMBED_THREADS must be an integer >= 1, got {raw_threads!r}"
                    ) from exc
                if parsed_threads < 1:
                    raise ValueError(
                        f"AHS_EMBED_THREADS must be an integer >= 1, got {raw_threads!r}"
                    )
                threads = parsed_threads
        if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int) or threads < 1):
            raise ValueError(f"threads must be an integer >= 1 or None, got {threads!r}")
        self._threads: int | None = threads
        resolved_cache, cache_is_explicit = _resolve_fastembed_cache_dir(cache_dir)
        self._cache_dir: str = str(resolved_cache)
        self._cache_is_explicit: bool = cache_is_explicit
        self._query_prefix: str | None = query_prefix
        self._document_prefix: str | None = document_prefix
        self._backend: Any | None = _model_instance

    @property
    def cache_dir(self) -> str:
        """Resolved persistent cache directory passed to `fastembed.TextEmbedding`."""
        return self._cache_dir

    def _get_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                'FastEmbedEmbedder requires the optional `fastembed` package. '
                'Install it with: pip install "alluvial-holobiont-swarm[local-embed]"'
            ) from exc
        kwargs: Dict[str, Any] = {"model_name": self.model}
        if self._threads is not None:
            kwargs["threads"] = self._threads
        cache_path = Path(self._cache_dir)
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(cache_path)
        except OSError:
            if self._cache_is_explicit:
                raise
        self._backend = TextEmbedding(**kwargs)
        return self._backend

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed_texts(["dimension probe"])
        assert self._dim is not None
        return self._dim

    def format_query(self, text: str) -> str:
        return _apply_prefix(self._query_prefix or "", text)

    def format_document(self, text: str) -> str:
        return _apply_prefix(self._document_prefix or "", text)

    def _run_gen(self, gen: Any, n: int) -> np.ndarray:
        rows = [np.asarray(v) for v in gen]
        if len(rows) != n:
            raise RuntimeError(f"Expected {n} embeddings from FastEmbed, got {len(rows)}")
        out, detected_dim = _normalize_rows(rows, self._dim, expected_count=n)
        if self._dim is None:
            self._dim = detected_dim
        return out

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        backend = self._get_backend()
        return self._run_gen(backend.embed(list(texts)), len(texts))

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        _validate_embed_texts(texts, label="Query text")
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        if self._query_prefix is not None:
            return self.embed_texts([self.format_query(t) for t in texts])
        backend = self._get_backend()
        if hasattr(backend, "query_embed"):
            return self._run_gen(backend.query_embed(list(texts)), len(texts))
        return self.embed_texts(texts)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        _validate_embed_texts(texts, label="Document text")
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        if self._document_prefix is not None:
            return self.embed_texts([self.format_document(t) for t in texts])
        backend = self._get_backend()
        if hasattr(backend, "passage_embed"):
            return self._run_gen(backend.passage_embed(list(texts)), len(texts))
        return self.embed_texts(texts)


class SentenceTransformerEmbedder(Embedder):
    """In-process HuggingFace `sentence-transformers` embedder (CPU-friendly Japanese `ruri-v3` support).

    Install with: `pip install "alluvial-holobiont-swarm[hf]"`
    Default model: `cl-nagoya/ruri-v3-70m` (lightweight CPU Japanese model; or `cl-nagoya/ruri-v3-310m`).
    """

    is_dense_neural: bool = True
    has_inprocess_threads: bool = True

    def __init__(
        self,
        model: str = "cl-nagoya/ruri-v3-70m",
        *,
        dim: int | None = None,
        device: str = "cpu",
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        _model_instance: Any | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("SentenceTransformer model name must not be empty")
        self.model = model.strip()
        self.device = device
        self._dim: int | None = _validate_dim_opt(dim)
        inferred_q, inferred_d = infer_model_prefixes(self.model)
        self._query_prefix = inferred_q if query_prefix is None else query_prefix
        self._document_prefix = inferred_d if document_prefix is None else document_prefix
        self._backend: Any | None = _model_instance

    def _get_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                'SentenceTransformerEmbedder requires `sentence-transformers`. '
                'Install it with: pip install "alluvial-holobiont-swarm[hf]"'
            ) from exc
        self._backend = SentenceTransformer(self.model, device=self.device)
        return self._backend

    @property
    def dim(self) -> int:
        if self._dim is None:
            backend = self._get_backend()
            get_dim = getattr(backend, "get_sentence_embedding_dimension", None)
            if callable(get_dim):
                d = get_dim()
                if isinstance(d, (int, np.integer)) and not isinstance(d, bool) and int(d) > 0:
                    self._dim = int(d)
                    return self._dim
            self.embed_texts(["dimension probe"])
        assert self._dim is not None
        return self._dim

    def format_query(self, text: str) -> str:
        return _apply_prefix(self._query_prefix, text)

    def format_document(self, text: str) -> str:
        return _apply_prefix(self._document_prefix, text)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        backend = self._get_backend()
        raw = np.asarray(backend.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True))
        if raw.ndim == 1 and len(texts) == 1:
            raw = raw[np.newaxis, :]
        out, detected_dim = _normalize_rows(raw, self._dim, expected_count=len(texts))
        if self._dim is None:
            self._dim = detected_dim
        return out


def resolve_embedder(
    embedder: Embedder | str | None,
    *,
    dim: int | None = None,
    model: str | None = None,
    base_url: str | None = None,
    auto_load_dotenv: bool = True,
) -> Embedder:
    """Resolve an `Embedder` instance or provider shorthand into a configured `Embedder`.

    Supported provider names (plus aliases `onnx`, `huggingface`, `sentence-transformers`, `openai_compat`):
      - `'local'` (default, zero-dependency multilingual hashing)
      - `'openai'` (`OPENAI_API_KEY`)
      - `'gemini'` (`GEMINI_API_KEY`)
      - `'ollama'` (zero-dep local Ollama `/api/embed`)
      - `'openai-compat'` (zero-dep LM Studio / llama.cpp / vLLM `/v1/embeddings`)
      - `'fastembed'` (optional CPU ONNX `google/embeddinggemma-300m`)
      - `'hf'` (optional HuggingFace `cl-nagoya/ruri-v3-70m`)
    """
    validated_dim = _validate_dim_opt(dim)
    if isinstance(embedder, Embedder):
        if model is not None or base_url is not None:
            raise ValueError(
                "Cannot pass 'embed_model' or 'embed_url' alongside an already-constructed Embedder instance"
            )
        if validated_dim is not None:
            if hasattr(embedder, "_dim"):
                known_dim = getattr(embedder, "_dim")
                if known_dim is None:
                    # Bind expected dimension lazily without triggering a live network/model probe on load()
                    setattr(embedder, "_dim", validated_dim)
                elif int(known_dim) != validated_dim:
                    raise ValueError(f"Explicit dim ({validated_dim}) does not match embedder.dim ({known_dim})")
            elif embedder.dim != validated_dim:
                raise ValueError(f"Explicit dim ({validated_dim}) does not match embedder.dim ({embedder.dim})")
        return embedder
    if embedder is not None and not isinstance(embedder, str):
        raise TypeError(
            "embedder must be an Embedder instance, provider name "
            f"({', '.join(VALID_EMBEDDER_PROVIDERS)}), or None; got {type(embedder).__name__}"
        )

    provider = "local" if embedder is None else canonicalize_provider(embedder)

    if provider == "local":
        if model is not None or base_url is not None:
            raise ValueError("'local' hashing embedder does not accept embed_model or embed_url")
        return LocalHashingEmbedder(dim=256 if validated_dim is None else validated_dim)
    if provider == "openai":
        kwargs: Dict[str, Any] = {
            "dim": 1536 if validated_dim is None else validated_dim,
            "auto_load_dotenv": auto_load_dotenv,
        }
        if model:
            kwargs["model"] = model
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIEmbedder(**kwargs)
    if provider == "gemini":
        if base_url is not None:
            raise ValueError("'gemini' provider does not accept embed_url")
        return GeminiEmbedder(
            model=model or "gemini-embedding-001",
            dim=768 if validated_dim is None else validated_dim,
        )
    if provider == "ollama":
        return OllamaEmbedder(
            model=model or "nomic-embed-text",
            base_url=base_url,
            dim=validated_dim,
        )
    if provider == "openai-compat":
        return OpenAICompatEmbedder(
            model=model or "default",
            base_url=base_url,
            dim=validated_dim,
        )
    if provider == "fastembed":
        if base_url is not None:
            raise ValueError("'fastembed' provider runs locally in-process and does not accept embed_url")
        return FastEmbedEmbedder(
            model=model or "google/embeddinggemma-300m",
            dim=validated_dim,
        )
    if provider == "hf":
        if base_url is not None:
            raise ValueError("'hf' provider runs locally in-process and does not accept embed_url")
        return SentenceTransformerEmbedder(
            model=model or "cl-nagoya/ruri-v3-70m",
            dim=validated_dim,
        )
    raise AssertionError(f"Unhandled provider: {provider}")  # pragma: no cover
