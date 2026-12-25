"""Disk-backed embedding cache with model validation, partial-failure flushing, and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Dict, List, Sequence
import urllib.error

import numpy as np

from ..embeddings import Embedder
from ..llm import CITATION_PROMPT_VERSION, CitationResult, LLMGenerator
from ..models import KnowledgeCell, normalize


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
        inner: Embedder | None,
        cache_path: str | Path,
        *,
        batch_size: int = 64,
        max_retries: int = 3,
        checkpoint_every_batches: int = 10,
        model_id: str | None = None,
        dim: int | None = None,
        query_prefix: str | None = None,
        doc_prefix: str | None = None,
    ) -> None:
        if inner is None and (not model_id or dim is None):
            raise ValueError("CachedEmbedder requires inner or explicit (model_id, dim) for replay-only mode")
        self.inner = inner
        self.cache_path = Path(cache_path)
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.checkpoint_every_batches = max(1, checkpoint_every_batches)
        self.model_id = model_id if model_id is not None else _embedder_model_id(inner)  # type: ignore[arg-type]
        self._dim = int(dim) if dim is not None else inner.dim  # type: ignore[union-attr]
        self._explicit_query_prefix = query_prefix
        self._explicit_doc_prefix = doc_prefix
        if inner is not None:
            self._query_prefix = inner.format_query("") if query_prefix is None else query_prefix
            self._doc_prefix = inner.format_document("") if doc_prefix is None else doc_prefix
        else:
            self._query_prefix = "" if query_prefix is None else query_prefix
            self._doc_prefix = "" if doc_prefix is None else doc_prefix

        self._vectors: Dict[str, np.ndarray] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.api_calls: int = 0

        self._load_cache()

    @property
    def dim(self) -> int:
        return self._dim

    def format_query(self, text: str) -> str:
        if self.inner is not None:
            return self.inner.format_query(text)
        return f"{self._query_prefix}{text}" if self._query_prefix else text

    def format_document(self, text: str) -> str:
        if self.inner is not None:
            return self.inner.format_document(text)
        return f"{self._doc_prefix}{text}" if self._doc_prefix else text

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
            if "query_prefix" in npz.files:
                saved_qp = str(npz["query_prefix"].item())
                if self.inner is None and self._explicit_query_prefix is None:
                    self._query_prefix = saved_qp
                elif saved_qp != self._query_prefix:
                    raise ValueError(
                        f"Cache query_prefix mismatch at {self.cache_path}: "
                        f"expected {self._query_prefix!r}, found {saved_qp!r}"
                    )
            if "doc_prefix" in npz.files:
                saved_dp = str(npz["doc_prefix"].item())
                if self.inner is None and self._explicit_doc_prefix is None:
                    self._doc_prefix = saved_dp
                elif saved_dp != self._doc_prefix:
                    raise ValueError(
                        f"Cache doc_prefix mismatch at {self.cache_path}: "
                        f"expected {self._doc_prefix!r}, found {saved_dp!r}"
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
                query_prefix=np.asarray(self._query_prefix),
                doc_prefix=np.asarray(self._doc_prefix),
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
        if self.inner is None:
            raise RuntimeError(
                f"Embedding cache miss ({len(batch)} texts) for '{self.model_id}' at {self.cache_path} "
                "with inner=None (replay-only mode)."
            )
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


def _llm_model_id(generator: LLMGenerator) -> str:
    model_name = getattr(generator, "model", "default")
    return f"{type(generator).__name__}:{model_name}"


class CachedLLMGenerator(LLMGenerator):
    """Disk-cached wrapper around any LLMGenerator for deterministic, zero-repeat-billing Phase 2b runs.

    Keys each call by SHA-256 of `(model_id, question, [(cell_id, content), ...])`, persists
    atomically with `mkstemp` + `os.replace`, and verifies `model_id` on load to prevent
    cross-model cache contamination.
    """

    def __init__(
        self,
        inner: LLMGenerator | None,
        cache_path: str | Path,
        *,
        max_retries: int = 3,
        model_id: str | None = None,
    ) -> None:
        if inner is None and not model_id:
            raise ValueError("Either inner or explicit model_id must be provided to CachedLLMGenerator")
        self.inner = inner
        self.cache_path = Path(cache_path)
        self.max_retries = max_retries
        self.model_id = model_id if model_id is not None else _llm_model_id(inner)  # type: ignore[arg-type]

        self._entries: Dict[str, Dict[str, object]] = {}
        self.metadata: Dict[str, object] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.api_calls: int = 0
        self._load_cache()
        self._base_metadata: Dict[str, object] = dict(self.metadata)
        self._init_inner_telemetry: Dict[str, object] = (
            dict(self.inner.telemetry_dict())  # type: ignore[attr-defined]
            if (self.inner is not None and hasattr(self.inner, "telemetry_dict"))
            else {}
        )

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        saved_model = payload.get("model_id")
        if not isinstance(saved_model, str) or not saved_model.strip() or saved_model != self.model_id:
            raise ValueError(
                f"LLM cache model mismatch at {self.cache_path}: "
                f"expected '{self.model_id}', found '{saved_model}'"
            )
        entries = payload.get("entries", {})
        if isinstance(entries, dict):
            self._entries = entries
        meta = payload.get("metadata", {})
        if isinstance(meta, dict):
            self.metadata = dict(meta)

    def _merge_inner_telemetry(self) -> None:
        if self.inner is None or not hasattr(self.inner, "telemetry_dict"):
            return
        cur = self.inner.telemetry_dict()  # type: ignore[attr-defined]
        if not isinstance(cur, dict):
            return
        init = self._init_inner_telemetry
        cur_calls = int(cur.get("total_calls", 0))
        init_calls = int(init.get("total_calls", 0))
        delta_calls = cur_calls - init_calls
        if delta_calls <= 0:
            # Never clobber persisted GPU telemetry on 0-miss re-runs
            return

        base = self._base_metadata
        base_calls = int(base.get("total_calls", 0))
        base_strict = int(base.get("json_strict", 0))
        base_ext = int(base.get("json_extracted", 0))
        base_fail = int(base.get("json_failed", 0))
        base_ms = float(base.get("avg_gen_ms_per_call", 0.0)) * base_calls

        delta_strict = int(cur.get("json_strict", 0)) - int(init.get("json_strict", 0))
        delta_ext = int(cur.get("json_extracted", 0)) - int(init.get("json_extracted", 0))
        delta_fail = int(cur.get("json_failed", 0)) - int(init.get("json_failed", 0))
        cur_ms = float(cur.get("avg_gen_ms_per_call", 0.0)) * cur_calls
        init_ms = float(init.get("avg_gen_ms_per_call", 0.0)) * init_calls
        delta_ms = max(0.0, cur_ms - init_ms)

        tot_calls = base_calls + delta_calls
        tot_strict = base_strict + max(0, delta_strict)
        tot_ext = base_ext + max(0, delta_ext)
        tot_fail = base_fail + max(0, delta_fail)
        tot_ms = base_ms + delta_ms

        merged = dict(base)
        for k in ("model", "precision", "device"):
            if cur.get(k):
                merged[k] = cur[k]
        merged.update(
            {
                "total_calls": tot_calls,
                "json_strict": tot_strict,
                "json_extracted": tot_ext,
                "json_failed": tot_fail,
                "json_valid_rate": (tot_strict + tot_ext) / float(tot_calls) if tot_calls > 0 else 1.0,
                "avg_gen_ms_per_call": tot_ms / float(tot_calls) if tot_calls > 0 else 0.0,
            }
        )
        self.metadata = merged

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._merge_inner_telemetry()
        fd, tmp_name = tempfile.mkstemp(
            dir=self.cache_path.parent,
            prefix=f".{self.cache_path.stem}_",
            suffix=".json",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            payload: Dict[str, object] = {"model_id": self.model_id, "entries": self._entries}
            if self.metadata:
                payload["metadata"] = self.metadata
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _make_key(self, question: str, candidates: Sequence[KnowledgeCell]) -> str:
        sig = json.dumps(
            {
                "m": self.model_id,
                "pv": CITATION_PROMPT_VERSION,
                "q": question,
                "c": [(c.cell_id, c.origin_id, c.content) for c in candidates],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]

    def _make_legacy_key(self, question: str, candidates: Sequence[KnowledgeCell]) -> str:
        sig = json.dumps(
            {
                "m": self.model_id,
                "q": question,
                "c": [(c.cell_id, c.content) for c in candidates],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]

    def generate(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        key = self._make_key(question, candidates)
        hit = self._entries.get(key)
        if (
            hit is None
            and CITATION_PROMPT_VERSION == "v1"
            and all((c.origin_id or c.cell_id) == c.cell_id for c in candidates)
        ):
            legacy_key = self._make_legacy_key(question, candidates)
            if legacy_key in self._entries:
                # Seamlessly migrate existing v1 non-clone cached entry without re-billing
                hit = self._entries[legacy_key]
                self._entries[key] = hit
        if hit is not None:
            self.cache_hits += 1
            raw_cites = hit.get("citations", {})
            cites = {str(k): float(v) for k, v in raw_cites.items()} if isinstance(raw_cites, dict) else {}
            return CitationResult(answer=str(hit.get("answer", "")), citations=cites)

        self.cache_misses += 1
        result = self._generate_with_retry(question, candidates)
        self.api_calls += 1
        self._entries[key] = {
            "answer": result.answer,
            "citations": result.citations,
        }
        self.save_cache()
        return result

    def _generate_with_retry(self, question: str, candidates: Sequence[KnowledgeCell]) -> CitationResult:
        if self.inner is None:
            raise RuntimeError(
                f"LLM cache miss for '{self.model_id}' at {self.cache_path} with inner=None (replay-only mode)."
            )
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.inner.generate(question, candidates)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in (400, 401, 403, 404):
                    raise RuntimeError(f"HTTP {exc.code} from LLM API: {detail}") from exc
                last_err = RuntimeError(f"HTTP {exc.code} from LLM API: {detail}")
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
        assert last_err is not None
        raise last_err


class CachedKeyValueStore:
    """Generic atomic JSON cache for deterministic LLM paraphrases or auxiliary generation artifacts."""

    def __init__(self, cache_path: str | Path, *, namespace: str) -> None:
        self.cache_path = Path(cache_path)
        self.namespace = namespace
        self._data: Dict[str, str] = {}
        self.hits: int = 0
        self.misses: int = 0
        if self.cache_path.exists():
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            saved_ns = payload.get("namespace")
            if not isinstance(saved_ns, str) or not saved_ns.strip() or saved_ns != namespace:
                raise ValueError(
                    f"Cache namespace mismatch at {self.cache_path}: expected '{namespace}', got '{saved_ns}'"
                )
            raw = payload.get("data", {})
            if isinstance(raw, dict):
                self._data = {str(k): str(v) for k, v in raw.items()}

    def peek(self, key: str) -> str | None:
        """Read-only lookup without mutating cache or hit/miss counters."""
        return self._data.get(key)

    def get_or_compute(self, key: str, fn: Callable[[], str]) -> str:
        if key in self._data:
            self.hits += 1
            return self._data[key]
        self.misses += 1
        val = fn()
        self._data[key] = val
        self.save()
        return val

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.cache_path.parent,
            prefix=f".{self.cache_path.stem}_",
            suffix=".json",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_text(
                json.dumps({"namespace": self.namespace, "data": self._data}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

