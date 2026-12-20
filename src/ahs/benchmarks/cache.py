"""Disk-backed embedding cache with model validation, partial-failure flushing, and atomic writes."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import time
from typing import Dict, List, Sequence
import urllib.error

import numpy as np

from ..embeddings import Embedder
from ..models import normalize


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _embedder_model_id(embedder: Embedder) -> str:
    model_name = getattr(embedder, "model", "default")
    return f"{type(embedder).__name__}:{model_name}:{embedder.dim}"


class CachedEmbedder(Embedder):
    """Wraps any Embedder with a persistent `.npz` disk cache keyed by SHA-256 text hash.

    Safety guarantees:
    - Persists `model_id` metadata and raises `ValueError` on cross-model cache mismatch.
    - Flushes completed batches in `try...finally` (and periodically) so partial API failures
      never discard paid embeddings.
    - Fails fast with HTTP response body on non-retryable 4xx errors (`400/401/403/404`).
    - Uses process-safe `NamedTemporaryFile` + `os.replace` atomic writes.
    """

    def __init__(
        self,
        inner: Embedder,
        cache_path: str | Path,
        *,
        batch_size: int = 64,
        max_retries: int = 3,
        checkpoint_every_batches: int = 10,
    ) -> None:
        self.inner = inner
        self.cache_path = Path(cache_path)
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.checkpoint_every_batches = max(1, checkpoint_every_batches)
        self.model_id = _embedder_model_id(inner)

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
            if "model_id" in npz.files:
                saved_model_id = str(npz["model_id"].item())
                if saved_model_id != self.model_id:
                    raise ValueError(
                        f"Cache model mismatch at {self.cache_path}: "
                        f"expected '{self.model_id}', found '{saved_model_id}'"
                    )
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

        fd, tmp_name = tempfile.mkstemp(
            dir=self.cache_path.parent,
            prefix=f".{self.cache_path.stem}_",
            suffix=".npz",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            np.savez(
                tmp_path,
                model_id=np.asarray(self.model_id),
                keys=np.asarray(ordered_keys, dtype="U32"),
                vectors=mat,
            )
            os.replace(tmp_path, self.cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        # Support legacy 24-char keys if already loaded from an older cache file
        hashes: List[str] = []
        missing_map: Dict[str, str] = {}
        for t in texts:
            h32 = _text_hash(t)
            h24 = h32[:24]
            if h32 in self._vectors:
                hashes.append(h32)
                self.cache_hits += 1
            elif h24 in self._vectors:
                # Upgrade legacy 24-char key in-memory seamlessly without re-billing
                self._vectors[h32] = self._vectors.pop(h24)
                hashes.append(h32)
                self.cache_hits += 1
            else:
                hashes.append(h32)
                if h32 not in missing_map:
                    missing_map[h32] = t
                    self.cache_misses += 1
                else:
                    self.cache_hits += 1

        if missing_map:
            missing_hashes = list(missing_map.keys())
            missing_texts = [missing_map[h] for h in missing_hashes]
            dirty = False
            batches_since_save = 0
            try:
                for start in range(0, len(missing_texts), self.batch_size):
                    batch_h = missing_hashes[start : start + self.batch_size]
                    batch_t = missing_texts[start : start + self.batch_size]
                    batch_vecs = self._embed_batch_with_retry(batch_t)
                    self.api_calls += 1
                    for h, vec in zip(batch_h, batch_vecs):
                        self._vectors[h] = normalize(vec)
                    dirty = True
                    batches_since_save += 1
                    if batches_since_save >= self.checkpoint_every_batches:
                        self.save_cache()
                        dirty = False
                        batches_since_save = 0
            finally:
                if dirty:
                    self.save_cache()

        rows = [self._vectors[h] for h in hashes]
        return np.vstack(rows).astype(np.float32, copy=False)

    def _embed_batch_with_retry(self, batch: Sequence[str]) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.inner.embed_texts(batch)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                # Fail fast on client configuration/input errors (do not waste retries)
                if exc.code in (400, 401, 403, 404):
                    raise RuntimeError(f"HTTP {exc.code} from embedding API: {detail}") from exc
                last_err = RuntimeError(f"HTTP {exc.code} from embedding API: {detail}")
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
        assert last_err is not None
        raise last_err
