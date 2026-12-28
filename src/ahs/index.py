"""Pluggable cold-archive (SPORE) vector index protocol and pure-NumPy reference backend."""

from __future__ import annotations

from typing import Dict, List, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


@runtime_checkable
class SporeIndex(Protocol):
    """Protocol for pluggable cold-archive (SPORE) similarity search backends.

    Implementations can wrap FAISS, HNSWlib, Qdrant, or any custom ANN index so
    long-tail queries over 100k+ dormant spores avoid full linear scans while
    keeping AHS's immune/probation filtering inside `AlluvialHolobiontSwarm`.
    """

    def rebuild(self, cell_ids: Sequence[str], cores: np.ndarray) -> None:
        """Replace index contents with all currently dormant spore vectors `(N, dim)`."""
        ...

    def add(self, cell_id: str, core_vec: np.ndarray) -> None:
        """Insert or update a single dormant spore vector."""
        ...

    def remove(self, cell_id: str) -> None:
        """Remove a cell from the cold archive index (e.g., upon germination)."""
        ...

    def search(
        self,
        query: np.ndarray,
        *,
        threshold: float,
        top_k: int,
    ) -> List[Tuple[str, float]]:
        """Return up to `top_k` `(cell_id, cosine_score)` pairs with `score >= threshold`, descending."""
        ...


class ExactNumPySporeIndex:
    """Reference pure-NumPy `SporeIndex` using pre-allocated O(1) swap-remove buffers."""

    def __init__(self, initial_capacity: int = 32) -> None:
        self._initial_capacity = max(1, int(initial_capacity))
        self._ids: List[str] = []
        self._id_to_idx: Dict[str, int] = {}
        self._buf: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dim: int = 0

    def __len__(self) -> int:
        return len(self._ids)

    def _ensure_capacity(self, needed: int, dim: int) -> None:
        n = len(self._ids)
        if n > 0 and self._dim != dim:
            raise ValueError(f"Dimension mismatch: index dim={self._dim}, got {dim}")
        if self._dim != dim or self._buf.ndim != 2 or self._buf.shape[1] != dim:
            cap = max(self._initial_capacity, needed)
            self._buf = np.empty((cap, dim), dtype=np.float32)
            self._dim = dim
            return
        if needed <= self._buf.shape[0]:
            return
        new_cap = max(self._initial_capacity, self._buf.shape[0] * 2, needed)
        new_buf = np.empty((new_cap, dim), dtype=np.float32)
        if n > 0:
            new_buf[:n] = self._buf[:n]
        self._buf = new_buf

    def rebuild(self, cell_ids: Sequence[str], cores: np.ndarray) -> None:
        ids = [str(cid) for cid in cell_ids]
        n = len(ids)
        if len(set(ids)) != n:
            raise ValueError("rebuild() received duplicate cell_ids")
        mat = np.asarray(cores, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"cores must be a 2D array (N, dim), got shape {mat.shape}")
        if mat.shape[0] != n:
            raise ValueError(f"len(cell_ids) ({n}) does not match cores.shape[0] ({mat.shape[0]})")
        if n > 0 and mat.shape[1] == 0:
            raise ValueError("cores vector dimension must be > 0 for non-empty rebuild")

        dim = int(mat.shape[1]) if mat.shape[1] > 0 else self._dim
        self._ids = ids
        self._id_to_idx = {cid: i for i, cid in enumerate(ids)}
        self._dim = dim
        if n == 0:
            self._buf = np.empty((0, dim), dtype=np.float32)
            return
        cap = max(self._initial_capacity, n)
        self._buf = np.empty((cap, dim), dtype=np.float32)
        self._buf[:n] = mat

    def add(self, cell_id: str, core_vec: np.ndarray) -> None:
        vec = np.asarray(core_vec, dtype=np.float32)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError(f"core_vec must be a non-empty 1D vector, got shape {vec.shape}")
        dim = int(vec.shape[0])
        existing = self._id_to_idx.get(cell_id)
        if existing is not None:
            if dim != self._dim:
                raise ValueError(f"Dimension mismatch: index dim={self._dim}, got {dim}")
            self._buf[existing] = vec
            return
        idx = len(self._ids)
        self._ensure_capacity(idx + 1, dim)
        self._buf[idx] = vec
        self._ids.append(cell_id)
        self._id_to_idx[cell_id] = idx

    def remove(self, cell_id: str) -> None:
        idx = self._id_to_idx.pop(cell_id, None)
        if idx is None:
            return
        last_idx = len(self._ids) - 1
        if idx != last_idx:
            moved = self._ids[last_idx]
            self._ids[idx] = moved
            self._buf[idx] = self._buf[last_idx]
            self._id_to_idx[moved] = idx
        self._ids.pop()

    def search(
        self,
        query: np.ndarray,
        *,
        threshold: float,
        top_k: int,
    ) -> List[Tuple[str, float]]:
        n = len(self._ids)
        if n == 0 or top_k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self._dim:
            raise ValueError(f"Query shape {q.shape} does not match index dim ({self._dim},)")
        scores = self._buf[:n] @ q
        hit_indices = np.flatnonzero(scores >= threshold)
        if hit_indices.size == 0:
            return []
        if hit_indices.size > top_k:
            part = np.argpartition(-scores[hit_indices], top_k - 1)[:top_k]
            chosen = hit_indices[part]
            order = chosen[np.argsort(-scores[chosen])]
        else:
            order = hit_indices[np.argsort(-scores[hit_indices])]
        return [(self._ids[int(i)], float(scores[int(i)])) for i in order]
