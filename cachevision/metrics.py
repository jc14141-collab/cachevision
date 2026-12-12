"""Per-turn counters and stage timers."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable, Dict

import numpy as np

# Stages timed by the executor. "turn_total" wraps the whole turn.
# detect = GroundingDINO forward after the image backbone (or the whole forward when the backbone
# is not cached separately); hash = content hashing (D only); tier_transfer = GPU<->CPU cache moves.
STAGES = ("detect_backbone", "detect", "detect_post", "sam_encode", "sam_feature_load", "sam_decode",
          "cpu_ops", "hash", "tier_transfer", "turn_total")
COUNTERS = ("detect_calls", "detect_hits", "raw_detect_hits", "detect_backbone_calls", "detect_backbone_hits",
            "sam_encode_calls", "sam_feature_hits", "sam_decode_calls", "sam_decode_boxes", "segment_hits",
            "mask_hits", "invalidated")


class Recorder:
    def __init__(self, sync: Callable[[], None]):
        self.sync = sync
        self.ms: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)
        self.last_ms = 0.0          # duration of the most recent timed block (used as recompute cost)

    @contextmanager
    def timed(self, stage: str):
        self.sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.ms[stage] += self.last_ms

    def inc(self, name: str, n: int = 1) -> None:
        self.counts[name] += n

    def row(self) -> Dict[str, float]:
        out: Dict[str, float] = {f"{s}_ms": round(self.ms.get(s, 0.0), 3) for s in STAGES}
        out.update({c: int(self.counts.get(c, 0)) for c in COUNTERS})
        return out


# --------------------------------------------------------------------------- agreement
def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1).astype(np.float32)
    b = b.reshape(len(b), -1).astype(np.float32)
    # errstate: some macOS numpy/Accelerate builds emit spurious matmul warnings.
    with np.errstate(all="ignore"):
        inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 1.0)


def _box_masks(boxes: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((len(boxes), h, w), bool)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        m[i, int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    return m


def agreement(ref, out) -> Dict[str, float]:
    """Compare a method's turn output with the reference (method A) output.

    For object sets: greedy one-to-one matching by mask IoU (box IoU if unsegmented).
    min_iou = 1.0 and same_count = 1 means the outputs are identical for practical purposes.
    """
    if isinstance(ref, int) or isinstance(out, int):
        same = int(ref == out)
        return {"same_count": same, "mean_iou": float(same), "min_iou": float(same), "label_match": float(same)}
    n_ref, n_out = len(ref), len(out)
    if (ref.image, ref.height, ref.width) != (out.image, out.height, out.width):
        # objects on a different picture (e.g. an LLM plan that picked the wrong image) never agree
        return {"same_count": int(n_ref == n_out), "mean_iou": 0.0, "min_iou": 0.0, "label_match": 0.0}
    if n_ref == 0 and n_out == 0:
        return {"same_count": 1, "mean_iou": 1.0, "min_iou": 1.0, "label_match": 1.0}
    if n_ref == 0 or n_out == 0:
        return {"same_count": 0, "mean_iou": 0.0, "min_iou": 0.0, "label_match": 0.0}
    if ref.masks is not None and out.masks is not None:
        ious = _iou_matrix(ref.masks, out.masks)
    else:
        ious = _iou_matrix(_box_masks(ref.boxes, ref.height, ref.width),
                           _box_masks(out.boxes, out.height, out.width))
    matched, labels_ok, used = [], 0, set()
    for i in np.argsort(-ious.max(1)):
        order = [j for j in np.argsort(-ious[i]) if j not in used]
        if not order:
            matched.append(0.0)
            continue
        j = order[0]
        used.add(j)
        matched.append(float(ious[i, j]))
        labels_ok += int(ref.labels[i] == out.labels[j])
    matched += [0.0] * max(0, n_ref - len(matched))
    return {"same_count": int(n_ref == n_out), "mean_iou": float(np.mean(matched)),
            "min_iou": float(np.min(matched)) if n_ref == n_out else 0.0,
            "label_match": labels_ok / max(n_ref, n_out)}
