"""Key-value caches with hit/miss counts, memory accounting, optional capacity limits,
eviction policies, GPU->CPU tiering, and a dependency index for cascading invalidation.

Eviction (only when a cache has a GPU budget):
    lru    least recently used
    cost   GreedyDual-Size: keep entries with high recompute cost per byte
With tiered=True a GPU victim is moved to CPU memory instead of dropped; a later hit moves
it back (the transfer time is recorded).
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, Optional, Set, Tuple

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


def _is_tensor(x) -> bool:
    return hasattr(x, "element_size") and hasattr(x, "numel") and hasattr(x, "device")


def nbytes(obj: Any) -> int:
    """Approximate memory held by a cached value (torch tensors, numpy arrays, containers)."""
    if hasattr(obj, "nbytes") and callable(getattr(obj, "nbytes")):
        return int(obj.nbytes())                      # ObjectSet
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if _is_tensor(obj):
        return int(obj.element_size() * obj.numel())  # torch.Tensor
    if isinstance(obj, dict):
        return sum(nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(v) for v in obj)
    if hasattr(obj, "items"):                          # HF ModelOutput
        return sum(nbytes(v) for _, v in obj.items())
    return 0


def on_gpu(obj: Any) -> bool:
    if _is_tensor(obj):
        return obj.device.type == "cuda"
    if isinstance(obj, dict):
        return any(on_gpu(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(on_gpu(v) for v in obj)
    return False


def move(obj: Any, device: str) -> Any:
    """Recursively move torch tensors to `device` ("cpu" / "cuda"); other values unchanged."""
    if _is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move(v, device) for v in obj)
    return obj


class _Entry:
    __slots__ = ("value", "size", "cost", "tags", "tier", "last", "prio", "demoted")

    def __init__(self, value, size, cost, tags, tier):
        self.value, self.size, self.cost, self.tags, self.tier = value, size, cost, set(tags), tier
        self.last, self.prio, self.demoted = 0, 0.0, False


class Cache:
    """Cache with optional GPU budget. Without a budget it never evicts (the default)."""

    def __init__(self, name: str, gpu_budget: Optional[int] = None, cpu_budget: Optional[int] = None,
                 policy: str = "lru", tiered: bool = False, values_on_gpu: Optional[bool] = None,
                 sync=None, mock_gbps: float = 12.0):
        self.name = name
        self.gpu_budget, self.cpu_budget = gpu_budget, cpu_budget
        self.policy, self.tiered = policy, tiered
        self.values_on_gpu = values_on_gpu      # None = detect from tensors; True = treat as GPU (mock runs)
        self.sync = sync or (lambda: None)
        self.mock_gbps = mock_gbps
        self._e: Dict[str, _Entry] = {}
        self._tick = 0
        self._L = {"gpu": 0.0, "cpu": 0.0}
        self.hits = self.misses = 0
        self.evictions = self.demotions = self.promotions = 0
        self.transfer_ms = 0.0                  # accumulated; the executor reads and resets it per turn

    # ------------------------------------------------------------------ basic API
    def get(self, key: str) -> Any:
        e = self._e.get(key)
        if e is None:
            self.misses += 1
            return MISSING
        self.hits += 1
        if e.demoted:
            self._promote(e, key)
        self._touch(e)
        return e.value

    def __contains__(self, key: str) -> bool:
        return key in self._e

    def put(self, key: str, value: Any, cost_ms: float = 0.0, tags: Iterable[str] = ()) -> None:
        gpu = self.values_on_gpu if self.values_on_gpu is not None else on_gpu(value)
        e = _Entry(value, nbytes(value), cost_ms, tags, "gpu" if gpu else "cpu")
        self._e[key] = e
        self._touch(e)
        self._enforce()

    def drop(self, key: str) -> bool:
        return self._e.pop(key, None) is not None

    def drop_tag(self, tag: str) -> int:
        keys = [k for k, e in self._e.items() if tag in e.tags]
        for k in keys:
            del self._e[k]
        return len(keys)

    def clear(self) -> None:
        self._e.clear()

    @property
    def size_bytes(self) -> int:
        return sum(e.size for e in self._e.values())

    def tier_bytes(self, tier: str) -> int:
        return sum(e.size for e in self._e.values() if e.tier == tier)

    def __len__(self) -> int:
        return len(self._e)

    # ------------------------------------------------------------------ eviction
    def _touch(self, e: _Entry) -> None:
        self._tick += 1
        e.last = self._tick
        e.prio = self._L[e.tier] + e.cost / max(e.size, 1)

    def _victim(self, tier: str, protect: Optional[str] = None) -> Optional[str]:
        cands = [(k, e) for k, e in self._e.items() if e.tier == tier and k != protect]
        if not cands:
            return None
        if self.policy == "lru":
            return min(cands, key=lambda ke: ke[1].last)[0]
        return min(cands, key=lambda ke: ke[1].prio)[0]

    def _enforce(self, protect: Optional[str] = None) -> None:
        """Bring each tier under budget. `protect` is the entry being returned by get(): it must
        stay on the GPU even if it alone exceeds the budget, or get() would hand out CPU tensors."""
        if self.gpu_budget is not None:
            while self.tier_bytes("gpu") > self.gpu_budget:
                k = self._victim("gpu", protect)
                if k is None:
                    break
                e = self._e[k]
                self._L["gpu"] = max(self._L["gpu"], e.prio)
                if self.tiered:
                    self._demote(e, protect)
                else:
                    del self._e[k]
                    self.evictions += 1
        if self.cpu_budget is not None:
            while self.tier_bytes("cpu") > self.cpu_budget:
                k = self._victim("cpu")
                if k is None:
                    break
                self._L["cpu"] = max(self._L["cpu"], self._e[k].prio)
                del self._e[k]
                self.evictions += 1

    def _transfer(self, e: _Entry, device: str) -> None:
        """Move an entry between tiers. Mock values (no tensors) are charged a PCIe copy time."""
        if not _has_tensor(e.value):
            self.transfer_ms += e.size / (self.mock_gbps * 1e9) * 1e3
            return
        self.sync()
        t0 = time.perf_counter()
        e.value = move(e.value, device)
        self.sync()
        self.transfer_ms += (time.perf_counter() - t0) * 1e3

    def _demote(self, e: _Entry, protect: Optional[str] = None) -> None:
        self._transfer(e, "cpu")
        e.tier, e.demoted = "cpu", True
        e.prio = self._L["cpu"] + e.cost / max(e.size, 1)
        self.demotions += 1
        self._enforce(protect)

    def _promote(self, e: _Entry, key: str) -> None:
        self._transfer(e, "cuda")
        e.tier, e.demoted = "gpu", False
        self.promotions += 1
        self._enforce(protect=key)


def _has_tensor(obj: Any) -> bool:
    if _is_tensor(obj):
        return True
    if isinstance(obj, dict):
        return any(_has_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_tensor(v) for v in obj)
    return False


class DepIndex:
    """Dependency edges between cache entries (and roots such as an image's content or a
    model version). Invalidating a key drops everything downstream of it, in any cache."""

    def __init__(self):
        self.children: Dict[str, Set[Tuple[Cache, str]]] = defaultdict(set)

    def add(self, parents: Iterable[str], cache: Cache, key: str) -> None:
        for p in parents:
            self.children[p].add((cache, key))

    def invalidate(self, root: str) -> int:
        n, stack = 0, [root]
        while stack:
            k = stack.pop()
            for cache, child in self.children.pop(k, ()):
                n += int(cache.drop(child))
                stack.append(child)
        return n

    def clear(self) -> None:
        self.children.clear()
