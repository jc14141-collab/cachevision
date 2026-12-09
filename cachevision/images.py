"""Image references -> RGB arrays.

References look like "coco:39769" (COCO val2017 image id) or "synthetic:7" (blank
test image). Images are decoded once and kept in memory; the run script preloads
them all before timing, so disk and network time never pollutes the measurements.
"""
from __future__ import annotations

import os
import urllib.request
from typing import Dict

import numpy as np

COCO_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"


class ImageStore:
    def __init__(self, coco_dir: str = "data/coco", mock: bool = False, mock_hw=(480, 640)):
        self.coco_dir = coco_dir
        self.mock = mock
        self.mock_hw = mock_hw
        self._cache: Dict[str, np.ndarray] = {}

    def get(self, ref: str) -> np.ndarray:
        if ref not in self._cache:
            self._cache[ref] = self._load(ref)
        return self._cache[ref]

    def _load(self, ref: str) -> np.ndarray:
        kind, _, key = ref.partition(":")
        if self.mock or kind == "synthetic":
            # Blank image; the first pixel stores a number derived from the reference so
            # mock models can give each image different (but repeatable) results.
            h, w = self.mock_hw
            img = np.zeros((h, w, 3), np.uint8)
            code = sum(ord(c) * (i + 1) for i, c in enumerate(ref)) % 65536
            img[0, 0, 0], img[0, 0, 1] = code // 256, code % 256
            return img
        if kind == "coco":
            return self._load_coco(int(key))
        raise ValueError(f"unknown image reference {ref!r}")

    def _load_coco(self, image_id: int) -> np.ndarray:
        from PIL import Image

        path = os.path.join(self.coco_dir, "val2017", f"{image_id:012d}.jpg")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(COCO_URL.format(image_id), path)
        return np.array(Image.open(path).convert("RGB"))
