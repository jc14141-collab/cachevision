"""Key-value caches with hit/miss counts and memory accounting."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import numpy as np

MISSING = object()


def _norm(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return {"__nd__": hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest(),
                "shape": list(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def make_key(*parts: Any) -> str:
    """Stable key from strings, numbers, lists and numpy arrays (arrays are hashed by content)."""
    return hashlib.sha1(json.dumps(_norm(list(parts)), sort_keys=True).encode()).hexdigest()


def nbytes(obj: Any) -> int:
    """Approximate memory held by a cached value (torch tensors, numpy arrays, containers)."""
    if hasattr(obj, "nbytes") and callable(getattr(obj, "nbytes")):
        return int(obj.nbytes())                      # ObjectSet
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if hasattr(obj, "element_size") and hasattr(obj, "numel"):
        return int(obj.element_size() * obj.numel())  # torch.Tensor
    if isinstance(obj, dict):
        return sum(nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(v) for v in obj)
    return 0


class Cache:
    """Unbounded cache. Capacity limits and eviction policies are the optional extension."""

    def __init__(self, name: str):
        self.name = name
        self._store: Dict[str, Any] = {}
        self._bytes: Dict[str, int] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any:
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return MISSING

    def put(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._bytes[key] = nbytes(value)

    def clear(self) -> None:
        self._store.clear()
        self._bytes.clear()

    @property
    def size_bytes(self) -> int:
        return sum(self._bytes.values())

    def __len__(self) -> int:
        return len(self._store)
