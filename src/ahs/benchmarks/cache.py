"""Disk-backed embedding cache eliminating redundant OpenAI API calls across benchmark runs."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Dict, List, Sequence

import numpy as np

from ..embeddings import Embedder
from ..models import normalize


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class CachedEmbedder(Embedder):
    """Wraps any Embedder with a persistent `.npz` disk cache keyed by SHA-256 text hash.

    Ensures zero duplicate API billing when re-running baselines, calibrating AHS thresholds,
    or executing repeated benchmark experiments on the exact same real-world vector space.
    """

    def __init__(
        self,
        inner: Embedder,
        cache_path: str | Path,
        *,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        self.inner = inner
        self.cache_path = Path(cache_path)
        self.batch_size = batch_size
        self.max_retries = max_retries

        self._vectors: Dict[str, np.ndarray] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.api_calls: int = 0

        self._load_cache()

    @property
    def dim(self) -> int:
        return self.inner.dim

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with np.load(self.cache_path, allow_pickle=False) as npz:
            keys = list(npz["keys"])
            mat = npz["vectors"]
            if mat.size > 0 and mat.shape[1] != self.dim:
                raise ValueError(
                    f"Cache dimension mismatch at {self.cache_path}: expected {self.dim}, got {mat.shape[1]}"
                )
            for idx, k in enumerate(keys):
                self._vectors[str(k)] = mat[idx].astype(np.float32, copy=True)

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_keys = sorted(self._vectors.keys())
        if ordered_keys:
            mat = np.vstack([self._vectors[k] for k in ordered_keys]).astype(np.float32, copy=False)
        else:
            mat = np.empty((0, self.dim), dtype=np.float32)

        tmp_path = self.cache_path.with_name(self.cache_path.stem + "_tmp.npz")
        np.savez(
            tmp_path,
            keys=np.asarray(ordered_keys, dtype="U32"),
            vectors=mat,
        )
        os.replace(tmp_path, self.cache_path)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        hashes = [_text_hash(t) for t in texts]
        missing_map: Dict[str, str] = {}
        for h, t in zip(hashes, texts):
            if h in self._vectors:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                if h not in missing_map:
                    missing_map[h] = t

        if missing_map:
            missing_hashes = list(missing_map.keys())
            missing_texts = [missing_map[h] for h in missing_hashes]
            for start in range(0, len(missing_texts), self.batch_size):
                batch_h = missing_hashes[start : start + self.batch_size]
                batch_t = missing_texts[start : start + self.batch_size]
                batch_vecs = self._embed_batch_with_retry(batch_t)
                self.api_calls += 1
                for h, vec in zip(batch_h, batch_vecs):
                    self._vectors[h] = normalize(vec)
            self.save_cache()

        rows = [self._vectors[h] for h in hashes]
        return np.vstack(rows).astype(np.float32, copy=False)

    def _embed_batch_with_retry(self, batch: Sequence[str]) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.inner.embed_texts(batch)
            except Exception as exc:  # pragma: no cover - network retry path
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        assert last_err is not None
        raise last_err
