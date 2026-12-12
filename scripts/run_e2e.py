"""End-to-end evaluation: LLM planner + executor.

For every turn the LLM turns the user's request (plus the conversation so far) into a plan;
the plan is then executed by each method. We report
    plan_valid   the plan parsed and passed validation (after at most one retry)
    plan_exact   the plan is equivalent to the gold plan of the workload
    task_ok      executing the LLM plan gives the same objects as executing the gold plan (with A)
    plan_ms / exec_ms / e2e_ms   planning time, execution time per method, and their sum

Few-shot examples are taken from the first --n-example-sessions dev sessions; evaluation uses
--split (default test), so examples and evaluated sessions never overlap.

    python scripts/run_e2e.py --workload workloads/pilot.json --llm Qwen/Qwen2.5-3B-Instruct
    python scripts/run_e2e.py --workload workloads/synthetic.json --mock      # oracle planner, mock models
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from cachevision.executor import METHODS, Executor  # noqa: E402
from cachevision.images import ImageStore  # noqa: E402
from cachevision.metrics import Recorder, agreement  # noqa: E402
from cachevision.models import make_sync  # noqa: E402
from cachevision.plan import images_in, load_workload  # noqa: E402
from cachevision.planner import LLMPlanner, OraclePlanner, canonical, describe_context  # noqa: E402
from run_baselines import build_models, get_detector, warmup  # noqa: E402


def session_images(s) -> List[str]:
    return images_in([s])


def run_session(ex, images, dets, s, plans, sync):
    """Execute one session with the given per-turn plans; returns outputs and exec times."""
    images.reset()
    ex.reset()
    ex.set_detector(get_detector(dets, "main"), invalidate=False)
    outs, ms = [], []
    for turn, plan in zip(s.turns, plans):
        rec = Recorder(sync)
        for e in turn.events:
            if e["kind"] == "edit_image":
                images.edit(e["image"], e.get("edit", "brightness"))
                ex.on_image_edit(e["image"])
            elif e["kind"] == "set_detector":
                ex.set_detector(get_detector(dets, e["model"]))
        if plan is None:
            outs.append(None)
            ms.append(0.0)
            continue
        try:
            outs.append(ex.run_turn(plan, rec))
            ms.append(rec.ms["turn_total"])
        except Exception as e:  # noqa: BLE001 - a wrong plan counts as a failed task, not a crashed run
            print(f"  {s.id} turn {len(outs) + 1}: plan failed to execute: {e}")
            outs.append(None)
            ms.append(rec.ms["turn_total"])
    return outs, ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--methods", default="C,D")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n-example-sessions", type=int, default=2)
    ap.add_argument("--split", default="test", choices=["all", "dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="oracle planner + mock models (logic test)")
    ap.add_argument("--mock-latency", type=float, default=0.0)
    ap.add_argument("--coco-dir", default="data/coco")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--gdino-revision", default=None)
    ap.add_argument("--gdino-alt", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta, sessions = load_workload(args.workload)
    dev = [s for s in sessions if s.split == "dev"]
    examples_src = dev[: args.n_example_sessions]
    ex_ids = {s.id for s in examples_src}
    evals = [s for s in sessions if s.id not in ex_ids and (args.split == "all" or s.split == args.split)]
    if args.limit:
        evals = evals[: args.limit]
    methods = [m.strip() for m in args.methods.split(",")]

    # few-shot examples built exactly like the evaluation prompts (gold history)
    examples = []
    for s in examples_src:
        hist = []
        for t in s.turns:
            examples.append({"context": describe_context(hist, t.text, session_images(s)), "plan": t.plan.to_dict()})
            hist.append((t.text, t.plan.to_dict()))

    images = ImageStore(args.coco_dir, mock=args.mock)
    for r in images_in(evals):
        images.get(r)
    dets, seg, device = build_models(args)
    sync = make_sync(device)
    if args.warmup and evals and not args.mock:
        warmup(dets["main"], seg, images.get(images_in(evals)[0]), args.warmup)

    gold = {(s.id, i): t.plan.to_dict() for s in evals for i, t in enumerate(s.turns)}
    planner = OraclePlanner(lambda sid, i: gold[(sid, i)]) if args.mock else \
        LLMPlanner(args.llm, device=device, examples=examples)
    print(f"planner={planner.model_id} few-shot turns={len(examples)} eval sessions={len(evals)}")

    # 1) plan every turn once (the LLM sees its own previous plans, like a real conversation)
    plans: Dict[str, List[Any]] = {}
    infos: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for s in evals:
        hist, ps, inf = [], [], []
        for i, t in enumerate(s.turns):
            if args.mock:
                p, info = planner.plan(hist, t.text, session_images(s), key=(s.id, i))
            else:
                p, info = planner.plan(hist, t.text, session_images(s))
            ps.append(p)
            inf.append(info)
            hist.append((t.text, p.to_dict() if p is not None else t.plan.to_dict()))
        plans[s.id], infos[s.id] = ps, inf
    print(f"planned {sum(len(s.turns) for s in evals)} turns in {time.perf_counter() - t0:.1f}s")
    # save the plans before executing them, so a later failure does not lose the (slow) planning
    out_dir = args.out or os.path.join("results", f"e2e_{os.path.splitext(os.path.basename(args.workload))[0]}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "plans.json"), "w") as f:
        json.dump({sid: [{"plan": p.to_dict() if p else None, "raw": inf["raw"], "error": inf["error"],
                          "attempts": inf["attempts"], "plan_ms": inf["plan_ms"]}
                         for p, inf in zip(plans[sid], infos[sid])] for sid in plans}, f, indent=1)

    # 2) gold reference outputs (gold plans, method A), then LLM plans under each method
    ref_ex = Executor(METHODS["A"], dets["main"], seg, images, mock=args.mock, sync=sync)
    ref = {s.id: run_session(ref_ex, images, dets, s, [t.plan for t in s.turns], sync)[0] for s in evals}
    rows = []
    exec_ms = {m: {} for m in methods}
    llm_outs = {m: {} for m in methods}
    for m in methods:
        ex = Executor(METHODS[m], dets["main"], seg, images, mock=args.mock, sync=sync)
        for s in evals:
            llm_outs[m][s.id], exec_ms[m][s.id] = run_session(ex, images, dets, s, plans[s.id], sync)
    for s in evals:
        for i, t in enumerate(s.turns):
            p, info = plans[s.id][i], infos[s.id][i]
            row = {"session": s.id, "turn": i + 1, "kind": t.kind, "plan_valid": int(p is not None),
                   "plan_exact": int(p is not None and canonical(p.to_dict()) == canonical(t.plan.to_dict())),
                   "attempts": info["attempts"], "plan_ms": round(info["plan_ms"], 3),
                   "error": info["error"] or ""}
            for m in methods:
                out = llm_outs[m][s.id][i]
                ok = out is not None and (lambda a: a["same_count"] == 1 and a["min_iou"] >= 0.999)(
                    agreement(ref[s.id][i], out))
                row[f"task_ok_{m}"] = int(ok)
                row[f"exec_ms_{m}"] = round(exec_ms[m][s.id][i], 3)
                row[f"e2e_ms_{m}"] = round(info["plan_ms"] + exec_ms[m][s.id][i], 3)
            rows.append(row)

    with open(os.path.join(out_dir, "e2e_turns.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = {"planner": planner.model_id, "turns": n, "plan_valid_pct": round(100 * mean("plan_valid"), 1),
               "plan_exact_pct": round(100 * mean("plan_exact"), 1), "mean_plan_ms": round(mean("plan_ms"), 1),
               "methods": {m: {"task_ok_pct": round(100 * mean(f"task_ok_{m}"), 1),
                               "mean_exec_ms": round(mean(f"exec_ms_{m}"), 1),
                               "mean_e2e_ms": round(mean(f"e2e_ms_{m}"), 1),
                               "planning_share_pct": round(100 * mean("plan_ms") / max(mean(f"e2e_ms_{m}"), 1e-9), 1)}
                           for m in methods}}
    with open(os.path.join(out_dir, "e2e_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {out_dir}/e2e_turns.csv, plans.json, e2e_summary.json")


if __name__ == "__main__":
    main()
