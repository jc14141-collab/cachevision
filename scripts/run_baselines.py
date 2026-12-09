"""Run baselines A/B/C on a workload and record per-turn counts, timings and agreement with A.

Usage:
    # no GPU, no downloads: checks the logic and counts model calls
    python scripts/run_baselines.py --workload workloads/synthetic.json --mock

    # real models (A100 / Colab GPU)
    python scripts/run_baselines.py --workload workloads/pilot.json --coco-dir data/coco

Outputs in --out (default results/<workload>_<mock|real>):
    turns.csv     one row per (method, session, turn)
    summary.json  totals per method and per turn kind
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cachevision.executor import METHODS, Executor  # noqa: E402
from cachevision.images import ImageStore  # noqa: E402
from cachevision.metrics import Recorder, agreement  # noqa: E402
from cachevision.models import (MockDetector, MockSegmenter, make_sync,  # noqa: E402
                                pick_device)
from cachevision.objects import ObjectSet  # noqa: E402
from cachevision.plan import images_in, load_workload  # noqa: E402


# --------------------------------------------------------------------------- reference outputs
def pack(v):
    """Compact copy of a turn output (masks bit-packed) to keep method A's results in memory."""
    if isinstance(v, int) or v.masks is None or len(v) == 0:
        return v
    shape = v.masks.shape
    return (ObjectSet(v.image, v.height, v.width, v.boxes, v.scores, v.labels, None),
            np.packbits(v.masks.reshape(len(v), -1), axis=1), shape)


def unpack(p):
    if not isinstance(p, tuple):
        return p
    o, bits, shape = p
    n = int(np.prod(shape[1:]))
    masks = np.unpackbits(bits, axis=1, count=n).astype(bool).reshape(shape)
    return o.with_masks(masks)


# --------------------------------------------------------------------------- setup
def build_models(args):
    if args.mock:
        lat = args.mock_latency
        return (MockDetector(latency_s=0.030 * lat),
                MockSegmenter(encode_latency_s=0.050 * lat, decode_latency_s=0.002 * lat), "cpu")
    from cachevision.models import GroundingDINODetector, SAM2Segmenter

    device = pick_device(args.device)
    det = GroundingDINODetector(args.gdino, device=device, revision=args.gdino_revision)
    seg = SAM2Segmenter(args.sam, device=device)
    return det, seg, device


def warmup(det, seg, image: np.ndarray, n: int) -> None:
    """Run every model a few times so CUDA init / kernel selection is not timed."""
    h, w = image.shape[:2]
    for _ in range(n):
        det.detect(image, ["object"], 0.35, 0.25)
        seg.encode(image)
        seg.decode(np.array([[w * 0.25, h * 0.25, w * 0.75, h * 0.75]], np.float32))


def gpu_mem(device: str):
    if device != "cuda":
        return None
    import torch
    return torch.cuda


# --------------------------------------------------------------------------- main loop
def run(args) -> None:
    meta, sessions = load_workload(args.workload)
    if args.split != "all":
        sessions = [s for s in sessions if s.split == args.split]
    if args.limit:
        sessions = sessions[: args.limit]
    methods = [m.strip().upper() for m in args.methods.split(",")]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m}; available: {sorted(METHODS)}")
    if "A" in methods:  # A is the reference, so it must run first
        methods = ["A"] + [m for m in methods if m != "A"]

    images = ImageStore(args.coco_dir, mock=args.mock)
    refs = images_in(sessions)
    t0 = time.perf_counter()
    for r in refs:
        images.get(r)
    print(f"preloaded {len(refs)} images in {time.perf_counter() - t0:.1f}s")

    det, seg, device = build_models(args)
    sync = make_sync(device)
    cuda = gpu_mem(device)
    if args.warmup and refs:
        warmup(det, seg, images.get(refs[0]), args.warmup)
    print(f"device={device} detector={det.version} segmenter={seg.version}")

    reference: Dict[Any, Any] = {}
    rows: List[Dict[str, Any]] = []
    for m in methods:
        ex = Executor(METHODS[m], det, seg, images)
        t_method = time.perf_counter()
        for si, s in enumerate(sessions):
            if not args.share_cache:
                ex.reset()
            for ti, turn in enumerate(s.turns):
                if cuda:
                    cuda.reset_peak_memory_stats()
                rec = Recorder(sync)
                out = ex.run_turn(turn.plan, rec)
                row: Dict[str, Any] = {"method": m, "session": s.id, "split": s.split, "turn": ti + 1,
                                       "kind": turn.kind, "n_objects": out if isinstance(out, int) else len(out)}
                row.update(rec.row())
                row.update(ex.cache_bytes())
                row["peak_gpu_mem_mb"] = round(cuda.max_memory_allocated() / 2**20, 1) if cuda else ""
                if m == "A":
                    reference[(s.id, ti)] = pack(out)
                if (s.id, ti) in reference:
                    row.update({f"agree_{k}": v for k, v in agreement(unpack(reference[(s.id, ti)]), out).items()})
                rows.append(row)
            if args.verbose:
                print(f"  {m} {s.id} done")
        print(f"method {m}: {len(sessions)} sessions in {time.perf_counter() - t_method:.1f}s")

    out_dir = args.out or os.path.join(
        "results", f"{os.path.splitext(os.path.basename(args.workload))[0]}_{'mock' if args.mock else 'real'}")
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "turns.csv"), rows)
    summary = summarize(rows, methods)
    summary["run"] = {"workload": args.workload, "meta": meta, "device": device, "detector": det.version,
                      "segmenter": seg.version, "mock": args.mock, "share_cache": args.share_cache,
                      "warmup": args.warmup, "n_sessions": len(sessions), "python": platform.python_version(),
                      "gpu": (cuda.get_device_name(0) if cuda else None)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print_summary(summary, methods)
    print(f"\nwrote {out_dir}/turns.csv and summary.json")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


SUM_KEYS = ("detect_calls", "detect_hits", "sam_encode_calls", "sam_feature_hits", "sam_decode_calls",
            "sam_decode_boxes", "segment_hits", "detect_ms", "sam_encode_ms", "sam_feature_load_ms",
            "sam_decode_ms", "cpu_ops_ms", "turn_total_ms")


def summarize(rows: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"methods": {}}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        tot = {k: round(sum(float(r[k]) for r in rs), 3) for k in SUM_KEYS}
        tot["turns"] = len(rs)
        tot["mean_turn_ms"] = round(tot["turn_total_ms"] / max(len(rs), 1), 3)
        tot["max_cache_bytes"] = max((sum(v for k, v in r.items() if k.startswith("cache_")) for r in rs), default=0)
        if rs and "agree_min_iou" in rs[0]:
            tot["identical_turns_pct"] = round(
                100 * np.mean([r["agree_same_count"] == 1 and r["agree_min_iou"] >= 0.999 for r in rs]), 1)
            tot["mean_min_iou"] = round(float(np.mean([r["agree_min_iou"] for r in rs])), 4)
        by_kind = defaultdict(list)
        for r in rs:
            by_kind[r["kind"]].append(r)
        tot["by_kind"] = {k: {"turns": len(v),
                              "mean_turn_ms": round(float(np.mean([x["turn_total_ms"] for x in v])), 3),
                              "detect_calls": sum(x["detect_calls"] for x in v),
                              "sam_encode_calls": sum(x["sam_encode_calls"] for x in v),
                              "sam_decode_boxes": sum(x["sam_decode_boxes"] for x in v)}
                          for k, v in sorted(by_kind.items())}
        out["methods"][m] = tot
    return out


def print_summary(summary: Dict[str, Any], methods: List[str]) -> None:
    ms = summary["methods"]
    print("\n%-6s %8s %8s %8s %10s %12s %10s %10s" % (
        "method", "detect", "encode", "decode", "dec_boxes", "total_ms", "speedup", "identical"))
    base = ms[methods[0]]["turn_total_ms"] or 1.0
    for m in methods:
        t = ms[m]
        print("%-6s %8d %8d %8d %10d %12.1f %9.2fx %9s" % (
            m, t["detect_calls"], t["sam_encode_calls"], t["sam_decode_calls"], t["sam_decode_boxes"],
            t["turn_total_ms"], base / max(t["turn_total_ms"], 1e-9),
            f"{t['identical_turns_pct']}%" if "identical_turns_pct" in t else "-"))
    kinds = sorted({k for m in methods for k in ms[m]["by_kind"]})
    print("\nmean latency per turn kind (ms)")
    print("%-14s" % "kind" + "".join("%10s" % m for m in methods))
    for k in kinds:
        print("%-14s" % k + "".join("%10.1f" % ms[m]["by_kind"].get(k, {}).get("mean_turn_ms", float("nan"))
                                    for m in methods))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--mock", action="store_true", help="use mock models (no GPU, no downloads)")
    ap.add_argument("--mock-latency", type=float, default=1.0,
                    help="scale the mock models' simulated latency; 0 = count calls only")
    ap.add_argument("--coco-dir", default="data/coco")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--gdino-revision", default=None, help="pin a HuggingFace commit for reproducibility")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N sessions")
    ap.add_argument("--share-cache", action="store_true", help="keep caches across sessions")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
