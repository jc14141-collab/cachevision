"""The value that flows between ops: a set of detected (and maybe segmented) objects."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class ObjectSet:
    image: str
    height: int
    width: int
    boxes: np.ndarray                 # (N, 4) float32, xyxy in pixels
    scores: np.ndarray                # (N,) float32
    labels: List[str]
    masks: Optional[np.ndarray] = None  # (N, H, W) bool, set by segment

    def __len__(self) -> int:
        return len(self.labels)

    @staticmethod
    def empty(image: str, height: int, width: int) -> "ObjectSet":
        return ObjectSet(image, height, width, np.zeros((0, 4), np.float32), np.zeros(0, np.float32), [])

    def take(self, idx: Sequence[int]) -> "ObjectSet":
        idx = np.asarray(idx, dtype=np.int64)
        return ObjectSet(
            self.image, self.height, self.width,
            self.boxes[idx], self.scores[idx], [self.labels[i] for i in idx],
            None if self.masks is None else self.masks[idx],
        )

    def with_masks(self, masks: np.ndarray) -> "ObjectSet":
        assert masks.shape[0] == len(self), (masks.shape, len(self))
        return ObjectSet(self.image, self.height, self.width, self.boxes, self.scores, self.labels, masks)

    @staticmethod
    def concat(sets: Sequence["ObjectSet"]) -> "ObjectSet":
        first = sets[0]
        if any(s.image != first.image for s in sets):
            raise ValueError("union of objects from different images is not supported")
        has_masks = [s.masks is not None for s in sets]
        if any(has_masks) and not all(has_masks):
            raise ValueError("union mixes segmented and unsegmented objects")
        masks = None
        if all(has_masks):
            masks = np.concatenate([s.masks for s in sets]) if sets else None
        return ObjectSet(
            first.image, first.height, first.width,
            np.concatenate([s.boxes for s in sets]).astype(np.float32),
            np.concatenate([s.scores for s in sets]).astype(np.float32),
            [l for s in sets for l in s.labels],
            masks,
        )

    def box_areas(self) -> np.ndarray:
        b = self.boxes
        return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)

    def nbytes(self) -> int:
        n = self.boxes.nbytes + self.scores.nbytes + sum(len(l) for l in self.labels)
        if self.masks is not None:
            n += self.masks.nbytes
        return int(n)
