"""One executor for every method; switches decide what may be reused.

    method  feature_cache  exact_cache   what is reused
    A       off            off           nothing: every turn runs its whole plan
    B       on             off           SAM2 image-encoder output, per image
    C       on             on            B + whole tool calls whose inputs are exactly equal
                                         (detect keyed by image, model, category list and
                                          thresholds; segment keyed by image, model and the
                                          full box list)
    D       (to be added: fine-grained nodes + dependency-based invalidation)

All methods share the model calls, timers and data path, so differences in the
results come only from the reuse policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Union

import numpy as np

from .cache import MISSING, Cache, make_key
from .images import ImageStore
from .metrics import Recorder
from .objects import ObjectSet
from .plan import Op, Plan

Value = Union[ObjectSet, int]


@dataclass(frozen=True)
class ExecConfig:
    name: str
    feature_cache: bool
    exact_cache: bool
    description: str = ""


METHODS: Dict[str, ExecConfig] = {
    "A": ExecConfig("A", False, False, "full re-execution"),
    "B": ExecConfig("B", True, False, "SAM2 feature caching"),
    "C": ExecConfig("C", True, True, "feature caching + exact tool-result caching"),
}


def canonical_label(text: str, categories: Sequence[str]) -> str:
    """Map GroundingDINO's label text back to one of the requested categories."""
    t = text.lower().strip()
    for c in sorted(categories, key=len, reverse=True):
        if c.lower() in t:
            return c
    return categories[0] if len(categories) == 1 else t


class Executor:
    def __init__(self, cfg: ExecConfig, detector, segmenter, images: ImageStore):
        self.cfg = cfg
        self.detector = detector
        self.segmenter = segmenter
        self.images = images
        self.feature_cache = Cache("sam2_features")
        self.detect_cache = Cache("detect")
        self.segment_cache = Cache("segment")
        self._current_image = None   # image whose SAM2 features are loaded in the segmenter

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        """Drop every cache (e.g. between independent sessions)."""
        for c in self.caches():
            c.clear()
        self._current_image = None

    def caches(self) -> List[Cache]:
        return [self.feature_cache, self.detect_cache, self.segment_cache]

    def cache_bytes(self) -> Dict[str, int]:
        return {f"cache_{c.name}_bytes": c.size_bytes for c in self.caches()}

    def run_turn(self, plan: Plan, rec: Recorder) -> Value:
        env: Dict[str, Value] = {}
        with rec.timed("turn_total"):
            for op in plan.ops:
                env[op.id] = self._run(op, env, rec)
        return env[plan.output]

    # ------------------------------------------------------------------ ops
    def _run(self, op: Op, env: Dict[str, Value], rec: Recorder) -> Value:
        if op.op == "detect":
            return self._detect(op, rec)
        if op.op == "segment":
            return self._segment(op, env[op.inputs[0]], rec)
        with rec.timed("cpu_ops"):
            ins = [env[i] for i in op.inputs]
            if op.op == "select":
                keep = [i for i, l in enumerate(ins[0].labels) if l in op.args["labels"]]
                return ins[0].take(keep)
            if op.op == "top_k":
                return _top_k(ins[0], op.args)
            if op.op == "union":
                return ObjectSet.concat(ins)
            if op.op == "count":
                return len(ins[0])
        raise ValueError(f"unhandled op {op.op}")

    def _detect(self, op: Op, rec: Recorder) -> ObjectSet:
        a = op.args
        cats = list(a["categories"])
        key = make_key("detect", a["image"], self.detector.version, cats,
                       float(a["box_threshold"]), float(a["text_threshold"]))
        if self.cfg.exact_cache:
            hit = self.detect_cache.get(key)
            if hit is not MISSING:
                rec.inc("detect_hits")
                return hit
        image = self.images.get(a["image"])
        with rec.timed("detect"):
            boxes, scores, labels = self.detector.detect(image, cats, a["box_threshold"], a["text_threshold"])
        rec.inc("detect_calls")
        out = ObjectSet(a["image"], image.shape[0], image.shape[1], boxes, scores,
                        [canonical_label(l, cats) for l in labels])
        if self.cfg.exact_cache:
            self.detect_cache.put(key, out)
        return out

    def _segment(self, op: Op, objs: ObjectSet, rec: Recorder) -> ObjectSet:
        img = op.args["image"]
        if objs.image != img:
            raise ValueError(f"segment on {img} got objects from {objs.image}")
        if len(objs) == 0:
            return objs.with_masks(np.zeros((0, objs.height, objs.width), bool))
        key = make_key("segment", img, self.segmenter.version, objs.boxes)
        if self.cfg.exact_cache:
            hit = self.segment_cache.get(key)
            if hit is not MISSING:
                rec.inc("segment_hits")
                # Same boxes -> same masks; labels/scores come from the current input.
                return objs.with_masks(hit)
        self._ensure_features(img, rec)
        with rec.timed("sam_decode"):
            masks = self.segmenter.decode(objs.boxes)
        rec.inc("sam_decode_calls")
        rec.inc("sam_decode_boxes", len(objs))
        if self.cfg.exact_cache:
            self.segment_cache.put(key, masks)
        return objs.with_masks(masks)

    def _ensure_features(self, img: str, rec: Recorder) -> None:
        """Make the SAM2 encoder output for `img` current in the segmenter."""
        if not self.cfg.feature_cache:
            with rec.timed("sam_encode"):
                self.segmenter.encode(self.images.get(img))
            rec.inc("sam_encode_calls")
            self._current_image = None
            return
        key = make_key("sam2_features", img, self.segmenter.version)
        feats = self.feature_cache.get(key)
        if feats is MISSING:
            with rec.timed("sam_encode"):
                feats = self.segmenter.encode(self.images.get(img))
            rec.inc("sam_encode_calls")
            self.feature_cache.put(key, feats)
        else:
            rec.inc("sam_feature_hits")
            if self._current_image != img:
                with rec.timed("sam_feature_load"):
                    self.segmenter.load_features(feats)
        self._current_image = img


def _top_k(objs: ObjectSet, args: Dict[str, Any]) -> ObjectSet:
    by, k = args["by"], int(args["k"])
    if by == "score":
        v = objs.scores
    elif by == "x_min":
        v = objs.boxes[:, 0]
    else:
        v = objs.box_areas()
    if args["order"] == "desc":
        v = -v
    order = np.argsort(v, kind="stable")[:k]
    return objs.take(order)
