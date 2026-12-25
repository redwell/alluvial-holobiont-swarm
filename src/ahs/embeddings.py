"""Embedding adapters: deterministic local multilingual hashing + OpenAI & Gemini REST APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
import hashlib
import json
import math
import os
import re
from typing import Callable, Dict, List, Sequence
import urllib.request

import numpy as np

from .env import load_dotenv, resolve_openai_api_key
from .models import Vector, normalize


_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_KANJI_RE = re.compile(r"[一-龥々〆ヵヶ]{2,}")
_KATAKANA_RE = re.compile(r"[ァ-ヴー]{2,}")
_NON_WS_RE = re.compile(r"\s+")

HttpTransport = Callable[[str, Dict[str, str], bytes], Dict[str, object]]


def _default_json_post(url: str, headers: Dict[str, str], payload: bytes) -> Dict[str, object]:
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))  # type: ignore[no-any-return]


class Embedder(ABC):
    """Abstract embedding interface mapping text to unit vectors."""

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
        return self.embed_texts([self.format_query(t) for t in texts])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of documents using document-side formatting if configured."""
        return self.embed_texts([self.format_document(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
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

    # 1. Latin/alphanumeric words & word bigrams
    words = _WORD_RE.findall(lowered)
    for w in words:
        add(f"w:{w}", 3.0)
    for i in range(len(words) - 1):
        add(f"wb:{words[i]}_{words[i + 1]}", 2.0)

    # 2. Japanese Kanji compounds + constituent 2-char sub-compounds
    for kj in _KANJI_RE.findall(lowered):
        add(f"kj:{kj}", 3.5)
        if len(kj) > 2:
            for i in range(len(kj) - 1):
                add(f"kj2:{kj[i : i + 2]}", 2.0)

    # 3. Japanese Katakana technical terms + 3/4-char sub-grams
    for kt in _KATAKANA_RE.findall(lowered):
        add(f"kt:{kt}", 3.5)
        for sub_n in (3, 4):
            if len(kt) > sub_n:
                for i in range(len(kt) - sub_n + 1):
                    add(f"kt{sub_n}:{kt[i : i + sub_n]}", 1.5)

    # 4. Light fallback character 2-grams so pure Hiragana or short symbols still hash
    compact = _NON_WS_RE.sub(" ", lowered).strip()
    if len(compact) >= 2:
        for i in range(len(compact) - 1):
            gram = compact[i : i + 2]
            if " " not in gram:
                add(f"c2:{gram}", 0.25)

    return weights


class LocalHashingEmbedder(Embedder):
    """Deterministic, zero-dependency signed feature-hashing embedder (blake2b-backed)."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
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
    """Adapter wrapping any custom callable (e.g., sentence-transformers)."""

    def __init__(self, dim: int, fn: Callable[[Sequence[str]], Sequence[Sequence[float]] | np.ndarray]) -> None:
        self._dim = dim
        self._fn = fn

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raw = np.asarray(self._fn(texts), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != self._dim:
            raise ValueError(f"Expected shape (N, {self._dim}), got {raw.shape}")
        return np.vstack([normalize(row) for row in raw]) if len(texts) else np.empty((0, self._dim), dtype=np.float32)


class OpenAIEmbedder(Embedder):
    """Lightweight OpenAI Embeddings REST adapter (`OPENAI_API_KEY`)."""

    def __init__(
        self,
        model: str | None = None,
        dim: int = 1536,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1/embeddings",
        transport: HttpTransport | None = None,
    ) -> None:
        load_dotenv()
        self.model = model or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self._dim = dim
        self.api_key = resolve_openai_api_key(api_key)
        self.base_url = base_url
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
        data = sorted(resp["data"], key=lambda item: item["index"])  # type: ignore[index,arg-type]
        rows = [normalize(item["embedding"]) for item in data]  # type: ignore[index]
        return np.vstack(rows).astype(np.float32, copy=False)


class GeminiEmbedder(Embedder):
    """Lightweight Google Gemini batchEmbedContents REST adapter (`GEMINI_API_KEY`)."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        api_key: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self.model = model
        self._dim = dim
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
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents?key={self.api_key}"
        requests_payload = [
            {
                "model": model_path,
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self._dim,
            }
            for t in texts
        ]
        headers = {"Content-Type": "application/json"}
        resp = self._transport(url, headers, json.dumps({"requests": requests_payload}).encode("utf-8"))
        embeddings = resp["embeddings"]  # type: ignore[index]
        rows = [normalize(item["values"]) for item in embeddings]  # type: ignore[index]
        return np.vstack(rows).astype(np.float32, copy=False)
