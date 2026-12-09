"""Model wrappers: GroundingDINO (detector) and SAM2 (segmenter), plus mock versions.

The executor only talks to these interfaces:

    Detector.version                     -> str, part of every cache key
    Detector.detect(image, categories, box_threshold, text_threshold)
                                          -> boxes (N,4) float32 xyxy, scores (N,), labels [str]
      detect() is split at its cacheable boundaries (detect == post(raw(image, cats, backbone(image)))):
    Detector.backbone(image)              -> image-only features (Swin encoder + preprocessed pixels)
    Detector.raw(image, categories, bb)   -> pre-threshold output of the joint-prompt forward pass;
                                             reuses bb if given, else computes it internally
    Detector.post(raw, box_threshold, text_threshold) -> same as detect()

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
        # The image encoder (Swin) does not depend on the text. Patch its forward so cached
        # features can be injected; everything after it (text encoder, fusion, decoder) still runs.
        bb = self.model.model.backbone
        self._enc = bb.conv_encoder if hasattr(bb, "conv_encoder") else bb
        self._enc_forward = self._enc.forward
        self._override = None

        def patched(*a, **k):
            if self._override is not None:
                return self._override
            return self._enc_forward(*a, **k)

        self._enc.forward = patched

    def _pixels(self, image: np.ndarray):
        from PIL import Image
        p = self.processor.image_processor(images=Image.fromarray(image), return_tensors="pt")
        return p["pixel_values"].to(self.device), p["pixel_mask"].to(self.device)

    def backbone(self, image: np.ndarray) -> Any:
        pv, pm = self._pixels(image)
        with self._torch.inference_mode():
            out = self._enc_forward(pv, pm)
        return {"pv": pv, "pm": pm, "out": out}

    def raw(self, image: np.ndarray, categories: Sequence[str], bb: Any = None) -> Any:
        torch = self._torch
        if bb is None:
            pv, pm = self._pixels(image)
        else:
            pv, pm = bb["pv"], bb["pm"]
        text = " . ".join(c.lower() for c in categories) + " ."
        tok = self.processor.tokenizer(text, return_tensors="pt").to(self.device)
        self._override = None if bb is None else bb["out"]
        try:
            with torch.inference_mode():
                outputs = self.model(pixel_values=pv, pixel_mask=pm, **tok)
        finally:
            self._override = None
        return {"logits": outputs.logits.detach().cpu(), "pred_boxes": outputs.pred_boxes.detach().cpu(),
                "input_ids": tok["input_ids"].detach().cpu(), "hw": (image.shape[0], image.shape[1])}

    def post(self, raw: Any, box_threshold: float, text_threshold: float) -> DetectOut:
        from types import SimpleNamespace
        outputs = SimpleNamespace(logits=raw["logits"], pred_boxes=raw["pred_boxes"])
        kw = dict(text_threshold=text_threshold, target_sizes=[raw["hw"]])
        try:  # newer transformers renamed box_threshold -> threshold
            res = self.processor.post_process_grounded_object_detection(
                outputs, raw["input_ids"], threshold=box_threshold, **kw)[0]
        except TypeError:
            res = self.processor.post_process_grounded_object_detection(
                outputs, raw["input_ids"], box_threshold=box_threshold, **kw)[0]
        labels = res.get("text_labels", res.get("labels"))
        return (res["boxes"].float().cpu().numpy().astype(np.float32),
                res["scores"].float().cpu().numpy().astype(np.float32),
                [str(l) for l in labels])

    def detect(self, image: np.ndarray, categories: Sequence[str], box_threshold: float,
               text_threshold: float) -> DetectOut:
        return self.post(self.raw(image, categories), box_threshold, text_threshold)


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
        """Mask decoding runs in fp32 (the encoder may run in reduced precision). Under fp16/bf16
        autocast the decoder's output depends slightly on which boxes share a batch, so decoding
        only the new boxes (D's per-box reuse) would differ from decoding all boxes (A) by a few
        pixels. In fp32 the result per box is independent of the batch. The decoder is small, so
        the extra cost is a few milliseconds."""
        torch = self._torch
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        p = self.predictor
        feats = p._features
        p._features = {"image_embed": feats["image_embed"].float(),
                       "high_res_feats": [f.float() for f in feats["high_res_feats"]]}
        # Ampere+ GPUs (A100, L4) run fp32 convs/matmuls as TF32 by default, which also makes
        # the output depend on the batch; force true fp32 for the (small) decoder.
        tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.inference_mode():
                masks, _, _ = p.predict(box=boxes, multimask_output=False)
        finally:
            p._features = feats
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
        h, w = masks.shape[-2:]
        return masks.reshape(-1, h, w).astype(bool)


# --------------------------------------------------------------------------- mocks
def _seed(*parts: Any) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class MockDetector:
    """Each (image, category) gets 1-5 fixed fake boxes; scores decide what passes the threshold.

    Latency is split like the real model: ~20% image backbone, ~80% the rest.
    Different `version`s give different boxes (used to test model changes)."""

    def __init__(self, latency_s: float = 0.0, version: str = "mock-gdino"):
        self.latency_s = latency_s
        self.version = version

    @staticmethod
    def _img_key(image: np.ndarray) -> int:
        return int(image[0, 0, 0]) * 256 + int(image[0, 0, 1])  # mock images encode their id here

    def backbone(self, image: np.ndarray) -> Any:
        if self.latency_s:
            time.sleep(0.2 * self.latency_s)
        # ~8 MB, roughly the size of the real backbone output
        return {"img": self._img_key(image), "v": self.version, "feat": np.zeros(4 * 2**20, np.float16)}

    def raw(self, image: np.ndarray, categories: Sequence[str], bb: Any = None) -> Any:
        if bb is None:
            bb = self.backbone(image)
        if self.latency_s:
            time.sleep(0.8 * self.latency_s)
        h, w = image.shape[:2]
        boxes, scores, labels = [], [], []
        for c in categories:   # stale features (other image/model) give stale results, as in the real model
            rng = np.random.default_rng(_seed(bb["img"], c, bb["v"]))
            n = int(rng.integers(1, 6))
            x1 = rng.uniform(0, w * 0.8, n)
            y1 = rng.uniform(0, h * 0.8, n)
            bw = rng.uniform(w * 0.05, w * 0.2, n)
            bh = rng.uniform(h * 0.05, h * 0.2, n)
            sc = rng.uniform(0.15, 0.95, n)
            for i in range(n):
                boxes.append([x1[i], y1[i], min(w, x1[i] + bw[i]), min(h, y1[i] + bh[i])])
                scores.append(sc[i])
                labels.append(c)
        return {"boxes": np.asarray(boxes, np.float32).reshape(-1, 4), "scores": np.asarray(scores, np.float32),
                "labels": labels}

    def post(self, raw: Any, box_threshold: float, text_threshold: float) -> DetectOut:
        keep = [i for i, sc in enumerate(raw["scores"]) if sc >= box_threshold]
        return (raw["boxes"][keep].reshape(-1, 4), raw["scores"][keep], [raw["labels"][i] for i in keep])

    def detect(self, image: np.ndarray, categories: Sequence[str], box_threshold: float,
               text_threshold: float) -> DetectOut:
        return self.post(self.raw(image, categories), box_threshold, text_threshold)


class MockSegmenter:
    """Masks are the filled boxes. encode/decode just sleep for the configured time."""

    version = "mock-sam2"

    def __init__(self, encode_latency_s: float = 0.0, decode_latency_s: float = 0.0):
        self.encode_latency_s = encode_latency_s
        self.decode_latency_s = decode_latency_s
        self._hw = None
        self._salt = 0

    def encode(self, image: np.ndarray) -> Any:
        if self.encode_latency_s:
            time.sleep(self.encode_latency_s)
        self._hw = image.shape[:2]
        self._salt = int(image[0, 0, 2]) % 3     # content-dependent detail, so stale features show up
        # ~10 MB, the size of real SAM2-large features in bf16
        return {"hw": self._hw, "salt": self._salt, "embed": np.zeros(5 * 2**20, np.float16)}

    def load_features(self, features: Any) -> None:
        self._hw = features["hw"]
        self._salt = features["salt"]

    def decode(self, boxes: np.ndarray) -> np.ndarray:
        assert self._hw is not None, "decode() called before encode()/load_features()"
        boxes = np.asarray(boxes).reshape(-1, 4)
        if self.decode_latency_s:
            time.sleep(self.decode_latency_s * len(boxes))
        h, w = self._hw
        masks = np.zeros((len(boxes), h, w), bool)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            masks[i, int(y1) + self._salt:int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
        return masks
