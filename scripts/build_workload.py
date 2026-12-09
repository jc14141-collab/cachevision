"""Build a multi-turn workload (sessions of structured plans) from COCO val2017 annotations.

Usage:
    # real workload (needs data/coco/annotations/instances_val2017.json)
    python scripts/build_workload.py --ann data/coco/annotations/instances_val2017.json \
        --n-images 30 --out workloads/pilot.json

    # synthetic workload for testing without COCO
    python scripts/build_workload.py --synthetic 12 --out workloads/synthetic.json

Each image gets one 4-turn session from one of the templates (rotating):

    filter     : segment all c1 -> keep 2 leftmost c1 -> add c2 -> count
    threshold  : segment all c1 -> lower threshold -> add c2 -> keep 3 most confident
    switch     : segment all c1 -> add c2 -> same request on another image -> back, keep 2 leftmost c1 + all c2
    edit       : segment all c1 -> add c2 -> [image brightened in place] same request -> keep 2 leftmost c1 + all c2
    model      : segment all c1 -> add c2 -> [detector replaced] same request -> lower threshold
                 (optional, --templates ...,model; needs a second detector, see run_baselines --gdino-alt)

Every turn stores the natural-language request and the complete plan for that turn.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cachevision.plan import Plan  # noqa: E402

BT, BT_LOW, TT = 0.35, 0.25, 0.25
TEMPLATES = ("filter", "threshold", "switch", "edit")
ALL_TEMPLATES = TEMPLATES + ("model",)


# --------------------------------------------------------------------------- plan builders
def _det(img: str, cats: List[str], bt: float) -> dict:
    return {"id": "det", "op": "detect", "image": img, "categories": cats,
            "box_threshold": bt, "text_threshold": TT}


def _seg(img: str) -> dict:
    return {"id": "seg", "op": "segment", "image": img, "inputs": ["det"]}


def seg_all(img: str, cats: List[str], bt: float = BT) -> dict:
    return {"ops": [_det(img, cats, bt), _seg(img)], "output": "seg"}


def keep_left(img: str, c1: str, k: int, extra: Optional[List[str]] = None, bt: float = BT) -> dict:
    cats = [c1] + list(extra or [])
    ops = [_det(img, cats, bt), _seg(img)]
    top = {"id": "top", "op": "top_k", "k": k, "by": "x_min", "order": "asc"}
    if not extra:
        ops.append(dict(top, inputs=["seg"]))
        return {"ops": ops, "output": "top"}
    ops += [
        {"id": "sel_main", "op": "select", "labels": [c1], "inputs": ["seg"]},
        dict(top, inputs=["sel_main"]),
        {"id": "sel_extra", "op": "select", "labels": list(extra), "inputs": ["seg"]},
        {"id": "all", "op": "union", "inputs": ["top", "sel_extra"]},
    ]
    return {"ops": ops, "output": "all"}


def top_score(plan: dict, k: int) -> dict:
    ops = plan["ops"] + [{"id": "best", "op": "top_k", "k": k, "by": "score", "order": "desc",
                          "inputs": [plan["output"]]}]
    return {"ops": ops, "output": "best"}


def count(plan: dict) -> dict:
    ops = plan["ops"] + [{"id": "n", "op": "count", "inputs": [plan["output"]]}]
    return {"ops": ops, "output": "n"}


def make_session(sid: str, split: str, template: str, img: str, c1: str, c2: str,
                 img2: Optional[str]) -> dict:
    if template == "filter":
        t3 = keep_left(img, c1, 2, [c2])
        turns = [
            ("initial", f"Segment every {c1} in the image.", seg_all(img, [c1])),
            ("filter", f"Keep only the 2 leftmost {c1}.", keep_left(img, c1, 2)),
            ("add_category", f"Also add every {c2}.", t3),
            ("count", "How many objects are selected now?", count(t3)),
        ]
    elif template == "threshold":
        t3 = seg_all(img, [c1, c2], BT_LOW)
        turns = [
            ("initial", f"Segment every {c1} in the image.", seg_all(img, [c1])),
            ("threshold", f"Lower the detection threshold a little; some {c1} were missed.",
             seg_all(img, [c1], BT_LOW)),
            ("add_category", f"Also segment every {c2}.", t3),
            ("filter", "Keep only the 3 most confident objects.", top_score(t3, 3)),
        ]
    elif template == "switch":
        assert img2 is not None
        turns = [
            ("initial", f"Segment every {c1} in the image.", seg_all(img, [c1])),
            ("add_category", f"Also segment every {c2}.", seg_all(img, [c1, c2])),
            ("switch_image", "Do the same on another image.", seg_all(img2, [c1, c2])),
            ("switch_back", f"Go back to the first image and keep only the 2 leftmost {c1} plus every {c2}.",
             keep_left(img, c1, 2, [c2])),
        ]
    elif template == "edit":
        both = seg_all(img, [c1, c2])
        turns = [
            ("initial", f"Segment every {c1} in the image.", seg_all(img, [c1])),
            ("add_category", f"Also segment every {c2}.", both),
            ("edit_image", "(The image was brightened.) Segment them again.", both,
             [{"kind": "edit_image", "image": img, "edit": "brightness"}]),
            ("filter", f"Keep only the 2 leftmost {c1} plus every {c2}.", keep_left(img, c1, 2, [c2])),
        ]
    elif template == "model":
        both = seg_all(img, [c1, c2])
        turns = [
            ("initial", f"Segment every {c1} in the image.", seg_all(img, [c1])),
            ("add_category", f"Also segment every {c2}.", both),
            ("model_change", "(The detector was replaced.) Segment them again.", both,
             [{"kind": "set_detector", "model": "alt"}]),
            ("threshold", f"Lower the detection threshold a little.", seg_all(img, [c1, c2], BT_LOW)),
        ]
    else:
        raise ValueError(template)
    turns = [t if len(t) == 4 else t + ([],) for t in turns]
    for _, _, p, _ in turns:
        Plan.from_dict(p)  # validate
    return {"id": sid, "split": split, "template": template, "image": img, "categories": [c1, c2],
            "turns": [dict({"kind": k, "text": t, "plan": p}, **({"events": e} if e else {}))
                      for k, t, p, e in turns]}


# --------------------------------------------------------------------------- COCO selection
def eligible_coco(ann_path: str, min_area: float, min_objects: int, max_objects: int) -> Dict[int, Counter]:
    with open(ann_path) as f:
        coco = json.load(f)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    per_image: Dict[int, Counter] = defaultdict(Counter)
    crowded = set()
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            crowded.add(a["image_id"])
            continue
        if a["area"] >= min_area:
            per_image[a["image_id"]][names[a["category_id"]]] += 1
    out = {}
    for img_id, cnt in per_image.items():
        if img_id in crowded or len(cnt) < 2:
            continue
        total = sum(cnt.values())
        top = cnt.most_common(1)[0][1]
        if min_objects <= total <= max_objects and top >= 3:
            out[img_id] = cnt
    return out


def pick_categories(cnt: Counter):
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[0][0], ranked[1][0]


def build_coco(args) -> List[dict]:
    pool = eligible_coco(args.ann, args.min_area, args.min_objects, args.max_objects)
    ids = sorted(pool)
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    chosen = ids[: args.n_images]
    if len(chosen) < args.n_images:
        print(f"warning: only {len(chosen)} eligible images", file=sys.stderr)
    n_dev = int(round(len(chosen) * args.dev_frac))
    sessions = []
    for i, img_id in enumerate(chosen):
        c1, c2 = pick_categories(pool[img_id])
        template = args.templates[i % len(args.templates)]
        img2 = None
        if template == "switch":
            partners = [j for j in ids if j != img_id and pool[j][c1] > 0 and pool[j][c2] > 0]
            partners = partners or [j for j in ids if j != img_id and pool[j][c1] > 0]
            img2 = f"coco:{partners[0]}"
        sessions.append(make_session(f"s{i:03d}", "dev" if i < n_dev else "test", template,
                                     f"coco:{img_id}", c1, c2, img2))
    return sessions


def build_synthetic(n: int, templates=ALL_TEMPLATES) -> List[dict]:
    cats = [("person", "dog"), ("car", "person"), ("chair", "cup"), ("bird", "boat")]
    return [make_session(f"s{i:03d}", "dev", templates[i % len(templates)], f"synthetic:{i}",
                         *cats[i % len(cats)], f"synthetic:{1000 + i}") for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", help="path to instances_val2017.json")
    ap.add_argument("--synthetic", type=int, default=0, help="build N synthetic sessions instead of COCO")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=32 * 32, help="ignore tinier objects when choosing images")
    ap.add_argument("--min-objects", type=int, default=3)
    ap.add_argument("--max-objects", type=int, default=15)
    ap.add_argument("--templates", default=",".join(TEMPLATES),
                    help=f"comma-separated, rotated over images; available: {','.join(ALL_TEMPLATES)}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.templates = [t.strip() for t in args.templates.split(",") if t.strip()]
    for t in args.templates:
        if t not in ALL_TEMPLATES:
            ap.error(f"unknown template {t}")

    if args.synthetic:
        sessions = build_synthetic(args.synthetic, args.templates)
        meta = {"source": "synthetic", "n_sessions": len(sessions)}
    else:
        if not args.ann:
            ap.error("--ann is required unless --synthetic is given")
        sessions = build_coco(args)
        meta = {"source": "coco_val2017", "seed": args.seed, "n_sessions": len(sessions),
                "templates": args.templates,
                "box_threshold": BT, "box_threshold_low": BT_LOW, "text_threshold": TT}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "sessions": sessions}, f, indent=1, ensure_ascii=False)
    kinds = Counter(t["kind"] for s in sessions for t in s["turns"])
    print(f"wrote {len(sessions)} sessions to {args.out}; turn kinds: {dict(kinds)}")


if __name__ == "__main__":
    main()
