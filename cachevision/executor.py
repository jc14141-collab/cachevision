"""One executor for every method; switches decide what may be reused.

    method   what is reused                                         cache keys
    A        nothing: every turn runs its whole plan                -
    B        image-encoder outputs: SAM2 features and the           image reference + model version
             GroundingDINO image backbone, per image
    C        B + whole tool calls whose inputs are exactly equal    image reference + model + all args
             (detect: category list + thresholds; segment: full box list)
    Coarse   C + coarse invalidation: an image edit drops every     as C
             entry of that image, a model change drops everything
    D        CacheVision: fine-grained nodes + dependency-based     image CONTENT hash + model version
             invalidation                                           + args + upstream keys
               - backbone -> raw detection (before thresholds) -> thresholded detection
               - one mask node per box
               - edits / model changes invalidate their subtree only
    D-nosplit / D-noperbox   ablations of D

The baselines key images by their reference ("coco:39769"), like a typical tool-result
cache. If an image is edited in place, their cached results become stale (wrong); D keys
by content and stays correct. All methods share the model calls, timers and data path,
so differences in the results come only from the reuse policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .cache import MISSING, Cache, DepIndex, make_key
from .images import ImageStore
from .metrics import Recorder
from .objects import ObjectSet
from .plan import Op, Plan

Value = Union[ObjectSet, int]


@dataclass(frozen=True)
class ExecConfig:
    name: str
    feature_cache: bool = False       # SAM2 encoder output
    gdino_feature_cache: bool = False  # GroundingDINO image backbone output
    exact_cache: bool = False         # whole tool calls (C)
    coarse: bool = False              # flush on edits / model changes (Coarse)
    graph: bool = False               # D
    split_post: bool = True           # D: thresholds applied after the cached raw detection
    per_box: bool = True              # D: one mask node per box
    description: str = ""


METHODS: Dict[str, ExecConfig] = {
    "A": ExecConfig("A", description="full re-execution"),
    "B": ExecConfig("B", True, True, description="image-feature caching (SAM2 + GDINO backbone)"),
    "C": ExecConfig("C", True, True, True, description="feature caching + exact tool-result caching"),
    "Coarse": ExecConfig("Coarse", True, True, True, coarse=True, description="C + coarse invalidation"),
    "D": ExecConfig("D", True, True, graph=True, description="CacheVision: dependency-aware node cache"),
    "D-nosplit": ExecConfig("D-nosplit", True, True, graph=True, split_post=False,
                            description="D without separating thresholds from the raw detection"),
    "D-noperbox": ExecConfig("D-noperbox", True, True, graph=True, per_box=False,
                             description="D without per-box mask nodes"),
}


def without_gdino_features(cfg: ExecConfig) -> ExecConfig:
    """Variant used to reproduce the first pilot (SAM2-only feature cache)."""
    from dataclasses import replace
    return replace(cfg, gdino_feature_cache=False)


def canonical_label(text: str, categories: Sequence[str]) -> str:
    """Map GroundingDINO's label text back to one of the requested categories."""
    t = text.lower().strip()
    for c in sorted(categories, key=len, reverse=True):
        if c.lower() in t:
            return c
    return categories[0] if len(categories) == 1 else t


class Executor:
    def __init__(self, cfg: ExecConfig, detector, segmenter, images: ImageStore,
                 feature_budget: Optional[int] = None, cpu_budget: Optional[int] = None,
                 eviction: str = "lru", tiered: bool = False, mock: bool = False, sync=None):
        self.cfg = cfg
        self.detector = detector
        self.segmenter = segmenter
        self.images = images
        # Image features are the only large entries; the capacity limit applies to them.
        self.feature_cache = Cache("features", feature_budget, cpu_budget, eviction, tiered,
                                   values_on_gpu=True if mock else None, sync=sync)
        self.raw_cache = Cache("raw_detect")
        self.detect_cache = Cache("detect")
        self.segment_cache = Cache("segment")
        self.deps = DepIndex()
        self._current_feat: Optional[str] = None   # feature key loaded in the segmenter
        self._last_hash: Dict[str, str] = {}        # D: image ref -> content hash seen last

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        """Drop every cache (e.g. between independent sessions)."""
        for c in self.caches():
            c.clear()
        self.deps.clear()
        self._current_feat = None
        self._last_hash.clear()

    def caches(self) -> List[Cache]:
        return [self.feature_cache, self.raw_cache, self.detect_cache, self.segment_cache]

    def cache_bytes(self) -> Dict[str, int]:
        out = {f"cache_{c.name}_bytes": c.size_bytes for c in self.caches()}
        out["cache_features_gpu_bytes"] = self.feature_cache.tier_bytes("gpu")
        out["cache_features_cpu_bytes"] = self.feature_cache.tier_bytes("cpu")
        return out

    def cache_events(self) -> Dict[str, int]:
        f = self.feature_cache
        return {"evictions": f.evictions, "demotions": f.demotions, "promotions": f.promotions}

    # ------------------------------------------------------------------ world changes
    def on_image_edit(self, ref: str) -> int:
        """Call after the image store edited `ref` in place. Returns entries invalidated."""
        if self.cfg.coarse:
            return sum(c.drop_tag(f"img:{ref}") for c in self.caches())
        if self.cfg.graph and ref in self._last_hash:
            return self.deps.invalidate(f"img:{self._last_hash.pop(ref)}")
        return 0   # A/B/C are not told: their entries for `ref` silently become stale

    def set_detector(self, detector, invalidate: bool = True) -> int:
        """Swap the detector model. invalidate=False when only restoring another session's model."""
        old = self.detector.version
        self.detector = detector
        if not invalidate or old == detector.version:
            return 0
        if self.cfg.coarse:
            n = sum(len(c) for c in self.caches())
            for c in self.caches():
                c.clear()
            self._current_feat = None
            return n
        if self.cfg.graph:
            return self.deps.invalidate(f"model:{old}")
        return 0

    def run_turn(self, plan: Plan, rec: Recorder) -> Value:
        env: Dict[str, Value] = {}
        self.feature_cache.transfer_ms = 0.0
        with rec.timed("turn_total"):
            for op in plan.ops:
                env[op.id] = self._run(op, env, rec)
        rec.ms["tier_transfer"] += self.feature_cache.transfer_ms
        return env[plan.output]

    # ------------------------------------------------------------------ helpers
    def _image_id(self, ref: str, rec: Recorder) -> str:
        """Baselines identify an image by its reference, D by its content."""
        if not self.cfg.graph:
            return ref
        with rec.timed("hash"):
            h = self.images.content_hash(ref)
        self._last_hash[ref] = h
        return h

    def _put(self, cache: Cache, key: str, value: Any, cost_ms: float, ref: str, parents=()) -> None:
        cache.put(key, value, cost_ms=cost_ms, tags=[f"img:{ref}"])
        if self.cfg.graph:
            self.deps.add(parents, cache, key)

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

    # ---------------------------------------------------------------- detect
    def _detect(self, op: Op, rec: Recorder) -> ObjectSet:
        a, cfg, det = op.args, self.cfg, self.detector
        ref, cats = a["image"], list(a["categories"])
        bt, tt = float(a["box_threshold"]), float(a["text_threshold"])
        iid = self._image_id(ref, rec)

        if cfg.graph:
            bb_key = make_key("gdino_backbone", iid, det.version)
            raw_key = make_key("gdino_raw", bb_key, cats)
            if cfg.split_post:
                key, parents = make_key("gdino_post", raw_key, bt, tt), [raw_key]
            else:
                key, parents = make_key("detect", bb_key, cats, bt, tt), [bb_key]
        else:
            key, parents = make_key("detect", iid, det.version, cats, bt, tt), []

        if cfg.exact_cache or cfg.graph:
            hit = self.detect_cache.get(key)
            if hit is not MISSING:
                rec.inc("detect_hits")
                return hit

        image = self.images.get(ref)
        raw = MISSING
        if cfg.graph and cfg.split_post:
            raw = self.raw_cache.get(raw_key)
            if raw is not MISSING:
                rec.inc("raw_detect_hits")
        if raw is MISSING:
            bb = self._backbone(ref, iid, image, rec) if cfg.gdino_feature_cache else None
            with rec.timed("detect"):
                raw = det.raw(image, cats, bb)
            rec.inc("detect_calls")
            if cfg.graph and cfg.split_post:
                self._put(self.raw_cache, raw_key, raw, rec.last_ms, ref, [bb_key])
        with rec.timed("detect_post"):
            boxes, scores, labels = det.post(raw, bt, tt)
        out = ObjectSet(ref, image.shape[0], image.shape[1], boxes, scores,
                        [canonical_label(l, cats) for l in labels])
        if cfg.exact_cache or cfg.graph:
            self._put(self.detect_cache, key, out, rec.last_ms, ref, parents)
        return out

    def _backbone(self, ref: str, iid: str, image: np.ndarray, rec: Recorder):
        det = self.detector
        key = make_key("gdino_backbone", iid, det.version)
        bb = self.feature_cache.get(key)
        if bb is not MISSING:
            rec.inc("detect_backbone_hits")
            return bb
        with rec.timed("detect_backbone"):
            bb = det.backbone(image)
        rec.inc("detect_backbone_calls")
        self._put(self.feature_cache, key, bb, rec.last_ms, ref,
                  [f"img:{iid}", f"model:{det.version}"])
        return bb

    # ---------------------------------------------------------------- segment
    def _segment(self, op: Op, objs: ObjectSet, rec: Recorder) -> ObjectSet:
        img, cfg, seg = op.args["image"], self.cfg, self.segmenter
        if objs.image != img:
            raise ValueError(f"segment on {img} got objects from {objs.image}")
        if len(objs) == 0:
            return objs.with_masks(np.zeros((0, objs.height, objs.width), bool))
        iid = self._image_id(img, rec)
        feat_key = make_key("sam2_features", iid, seg.version)

        if cfg.graph and cfg.per_box:
            keys = [make_key("mask", feat_key, np.round(b, 2)) for b in objs.boxes]
            masks: List[Optional[np.ndarray]] = [None] * len(keys)
            missing = []
            for i, k in enumerate(keys):
                m = self.segment_cache.get(k)
                if m is MISSING:
                    missing.append(i)
                else:
                    masks[i] = m
            if len(missing) < len(keys):
                rec.inc("mask_hits", len(keys) - len(missing))
            if not missing:
                rec.inc("segment_hits")
            else:
                self._ensure_features(img, feat_key, rec)
                with rec.timed("sam_decode"):
                    new = self.segmenter.decode(objs.boxes[missing])
                rec.inc("sam_decode_calls")
                rec.inc("sam_decode_boxes", len(missing))
                per = rec.last_ms / len(missing)
                for j, i in enumerate(missing):
                    masks[i] = new[j]
                    self._put(self.segment_cache, keys[i], new[j], per, img, [feat_key])
            return objs.with_masks(np.stack(masks))

        if cfg.graph:
            key = make_key("segment", feat_key, objs.boxes)
        else:
            key = make_key("segment", iid, seg.version, objs.boxes)
        if cfg.exact_cache or cfg.graph:
            hit = self.segment_cache.get(key)
            if hit is not MISSING:
                rec.inc("segment_hits")
                # Same boxes -> same masks; labels/scores come from the current input.
                return objs.with_masks(hit)
        self._ensure_features(img, feat_key, rec)
        with rec.timed("sam_decode"):
            masks = self.segmenter.decode(objs.boxes)
        rec.inc("sam_decode_calls")
        rec.inc("sam_decode_boxes", len(objs))
        if cfg.exact_cache or cfg.graph:
            self._put(self.segment_cache, key, masks, rec.last_ms, img, [feat_key])
        return objs.with_masks(masks)

    def _ensure_features(self, img: str, feat_key: str, rec: Recorder) -> None:
        """Make the SAM2 encoder output for `img` current in the segmenter."""
        if not self.cfg.feature_cache:
            with rec.timed("sam_encode"):
                self.segmenter.encode(self.images.get(img))
            rec.inc("sam_encode_calls")
            self._current_feat = None
            return
        feats = self.feature_cache.get(feat_key)
        if feats is MISSING:
            with rec.timed("sam_encode"):
                feats = self.segmenter.encode(self.images.get(img))
            rec.inc("sam_encode_calls")
            self._put(self.feature_cache, feat_key, feats, rec.last_ms, img,
                      [f"img:{self._last_hash.get(img, img)}", f"model:{self.segmenter.version}"])
        else:
            rec.inc("sam_feature_hits")
            if self._current_feat != feat_key:
                with rec.timed("sam_feature_load"):
                    self.segmenter.load_features(feats)
        self._current_feat = feat_key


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
