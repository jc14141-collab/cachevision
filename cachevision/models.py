"""Model wrappers: GroundingDINO (detector) and SAM2 (segmenter), plus mock versions.

The executor only talks to these interfaces:

    Detector.version                     -> str, part of every cache key
    Detector.detect(image, categories, box_threshold, text_threshold)
                                          -> boxes (N,4) float32 xyxy, scores (N,), labels [str]

    Segmenter.version                    -> str
    Segmenter.encode(image)               -> features   (expensive; also loads them as "current")
    Segmenter.load_features(features)     -> None       (make cached features "current")
    Segmenter.decode(boxes)               -> masks (N,H,W) bool, for the current image

The mock models need no GPU and no downloads. They return deterministic fake
results, so the executor logic and the call counts can be tested anywhere.
"""
from __future__ import annotations

import hashlib
import time
from contextlib import nullcontext
from typing import Any, List, Sequence, Tuple

import numpy as np

DetectOut = Tuple[np.ndarray, np.ndarray, List[str]]


# --------------------------------------------------------------------------- helpers
def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_sync(device: str):
    """Return a function that waits for queued GPU work, so timers measure real compute."""
    if device == "cuda":
        import torch
        return torch.cuda.synchronize
    if device == "mps":
        import torch
        return torch.mps.synchronize
    return lambda: None


def _autocast(device: str):
    import torch
    if device != "cuda":
        return nullcontext()
    # A100 (compute capability 8.x) supports bfloat16 natively; T4 (7.5) does not.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _hf_revision(model) -> str:
    cfg = getattr(model, "config", None)
    return str(getattr(cfg, "_commit_hash", None) or "unknown")


# --------------------------------------------------------------------------- GroundingDINO
class GroundingDINODetector:
    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-base", device: str = "cuda",
                 revision: str = None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, revision=revision)
        self.model = self.model.to(device).eval()
        self.version = f"{model_id}@{revision or _hf_revision(self.model)}"

    def detect(self, image: np.ndarray, categories: Sequence[str], box_threshold: float,
               text_threshold: float) -> DetectOut:
        from PIL import Image

        torch = self._torch
        pil = Image.fromarray(image)
        text = " . ".join(c.lower() for c in categories) + " ."
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        kw = dict(text_threshold=text_threshold, target_sizes=[(pil.height, pil.width)])
        try:  # newer transformers renamed box_threshold -> threshold
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_threshold, **kw)[0]
        except TypeError:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_threshold, **kw)[0]
        labels = res.get("text_labels", res.get("labels"))
        return (res["boxes"].float().cpu().numpy().astype(np.float32),
                res["scores"].float().cpu().numpy().astype(np.float32),
                [str(l) for l in labels])


# --------------------------------------------------------------------------- SAM2
class SAM2Segmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-large", device: str = "cuda"):
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._torch = torch
        self.device = device
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        self.version = model_id

    def encode(self, image: np.ndarray) -> Any:
        with self._torch.inference_mode(), _autocast(self.device):
            self.predictor.set_image(image)
        return self._export()

    def _export(self) -> Any:
        p = self.predictor
        return {
            "image_embed": p._features["image_embed"],
            "high_res_feats": list(p._features["high_res_feats"]),
            "orig_hw": list(p._orig_hw),
        }

    def load_features(self, features: Any) -> None:
        # Put cached encoder output back into the predictor, exactly as set_image() leaves it.
        p = self.predictor
        p._features = {"image_embed": features["image_embed"],
                       "high_res_feats": list(features["high_res_feats"])}
        p._orig_hw = list(features["orig_hw"])
        p._is_image_set = True
        p._is_batch = False

    def decode(self, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        with self._torch.inference_mode(), _autocast(self.device):
            masks, _, _ = self.predictor.predict(box=boxes, multimask_output=False)
        h, w = masks.shape[-2:]
        return masks.reshape(-1, h, w).astype(bool)


# --------------------------------------------------------------------------- mocks
def _seed(*parts: Any) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class MockDetector:
    """Each (image, category) gets 1-5 fixed fake boxes; scores decide what passes the threshold."""

    version = "mock-gdino"

    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s

    def detect(self, image: np.ndarray, categories: Sequence[str], box_threshold: float,
               text_threshold: float) -> DetectOut:
        if self.latency_s:
            time.sleep(self.latency_s)
        h, w = image.shape[:2]
        img_key = int(image[0, 0, 0]) * 256 + int(image[0, 0, 1])  # mock images encode their id here
        boxes, scores, labels = [], [], []
        for c in categories:
            rng = np.random.default_rng(_seed(img_key, c))
            n = int(rng.integers(1, 6))
            x1 = rng.uniform(0, w * 0.8, n)
            y1 = rng.uniform(0, h * 0.8, n)
            bw = rng.uniform(w * 0.05, w * 0.2, n)
            bh = rng.uniform(h * 0.05, h * 0.2, n)
            sc = rng.uniform(0.15, 0.95, n)
            for i in range(n):
                if sc[i] >= box_threshold:
                    boxes.append([x1[i], y1[i], min(w, x1[i] + bw[i]), min(h, y1[i] + bh[i])])
                    scores.append(sc[i])
                    labels.append(c)
        return (np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(scores, np.float32), labels)


class MockSegmenter:
    """Masks are the filled boxes. encode/decode just sleep for the configured time."""

    version = "mock-sam2"

    def __init__(self, encode_latency_s: float = 0.0, decode_latency_s: float = 0.0):
        self.encode_latency_s = encode_latency_s
        self.decode_latency_s = decode_latency_s
        self._hw = None

    def encode(self, image: np.ndarray) -> Any:
        if self.encode_latency_s:
            time.sleep(self.encode_latency_s)
        self._hw = image.shape[:2]
        return {"hw": self._hw, "embed": np.zeros((256, 64, 64), np.float16)}

    def load_features(self, features: Any) -> None:
        self._hw = features["hw"]

    def decode(self, boxes: np.ndarray) -> np.ndarray:
        assert self._hw is not None, "decode() called before encode()/load_features()"
        boxes = np.asarray(boxes).reshape(-1, 4)
        if self.decode_latency_s:
            time.sleep(self.decode_latency_s * len(boxes))
        h, w = self._hw
        masks = np.zeros((len(boxes), h, w), bool)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            masks[i, int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
        return masks
