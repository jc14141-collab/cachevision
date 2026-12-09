"""Image references -> RGB arrays.

References look like "coco:39769" (COCO val2017 image id) or "synthetic:7" (blank
test image). Images are decoded once and kept in memory; the run script preloads
them all before timing, so disk and network time never pollutes the measurements.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from typing import Dict, Tuple

import numpy as np

COCO_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"


def download(url: str, dst: str, tries: int = 8) -> None:
    """Download with retries (the COCO server answers 503 'Slow Down' under load)."""
    import time
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(60, 3 * 2 ** i))
    raise RuntimeError(f"could not download {url}: {last}")


class ImageStore:
    def __init__(self, coco_dir: str = "data/coco", mock: bool = False, mock_hw=(480, 640)):
        self.coco_dir = coco_dir
        self.mock = mock
        self.mock_hw = mock_hw
        self._cache: Dict[str, np.ndarray] = {}       # original images
        self._edited: Dict[str, np.ndarray] = {}      # current content after in-place edits
        self._hash: Dict[str, Tuple[int, str]] = {}   # ref -> (content version, hash)
        self._ver: Dict[str, int] = {}                 # bumped on every edit / reset

    def get(self, ref: str) -> np.ndarray:
        if ref in self._edited:
            return self._edited[ref]
        if ref not in self._cache:
            self._cache[ref] = self._load(ref)
        return self._cache[ref]

    # ------------------------------------------------------------------ in-place edits
    def edit(self, ref: str, kind: str = "brightness") -> None:
        """Change the content of `ref` while keeping the same reference (an in-place edit).
        Caches keyed by the reference will now be stale; content-addressed caches are not."""
        img = self.get(ref).astype(np.int16)
        if kind == "brightness":
            img = img * 6 // 5 + 8
        elif kind == "flip":
            img = img[:, ::-1].copy()
            img[0, 0] = img[0, -1] + 1          # keep mock image ids distinct after flipping
        else:
            raise ValueError(f"unknown edit {kind!r}")
        self._edited[ref] = np.clip(img, 0, 255).astype(np.uint8)
        self._ver[ref] = self._ver.get(ref, 0) + 1

    def reset(self) -> None:
        """Undo all edits (every method starts each session from the original images)."""
        for ref in self._edited:
            self._ver[ref] = self._ver.get(ref, 0) + 1
        self._edited.clear()

    def content_hash(self, ref: str) -> str:
        """Hash of the current pixels; cached until the content changes."""
        ver = self._ver.get(ref, 0)
        hit = self._hash.get(ref)
        if hit is not None and hit[0] == ver:
            return hit[1]
        h = hashlib.sha1(np.ascontiguousarray(self.get(ref)).tobytes()).hexdigest()[:20]
        self._hash[ref] = (ver, h)
        return h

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
            download(COCO_URL.format(image_id), path)
        return np.array(Image.open(path).convert("RGB"))
