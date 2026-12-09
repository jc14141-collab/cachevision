"""Structured plan format (the operation IR) and workload loading.

A plan is a short list of operations. Each turn of a conversation carries a
*complete* plan that describes how to compute that turn's answer from scratch.
Plans never say "reuse the previous result": deciding what can be reused is the
executor's job. That keeps the baselines honest (method A simply runs the plan)
and lets every method receive exactly the same plans.

Example plan (JSON):

    {"ops": [
       {"id": "det", "op": "detect", "image": "coco:39769",
        "categories": ["cat"], "box_threshold": 0.35, "text_threshold": 0.25},
       {"id": "seg", "op": "segment", "image": "coco:39769", "inputs": ["det"]},
       {"id": "top", "op": "top_k", "inputs": ["seg"], "k": 1, "by": "score", "order": "desc"}
     ],
     "output": "top"}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

# op name -> (required argument names, number of inputs; -1 means "two or more")
OP_SPECS: Dict[str, Tuple[Tuple[str, ...], int]] = {
    "detect": (("image", "categories", "box_threshold", "text_threshold"), 0),
    "segment": (("image",), 1),
    "select": (("labels",), 1),
    "top_k": (("k", "by", "order"), 1),
    "union": ((), -1),
    "count": ((), 1),
}
TOP_K_BY = ("score", "x_min", "area")
ORDERS = ("asc", "desc")


@dataclass
class Op:
    id: str
    op: str
    args: Dict[str, Any] = field(default_factory=dict)
    inputs: List[str] = field(default_factory=list)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Op":
        d = dict(d)
        return Op(id=d.pop("id"), op=d.pop("op"), inputs=list(d.pop("inputs", [])), args=d)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.id, "op": self.op}
        out.update(self.args)
        if self.inputs:
            out["inputs"] = list(self.inputs)
        return out


@dataclass
class Plan:
    ops: List[Op]
    output: str

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Plan":
        plan = Plan(ops=[Op.from_dict(o) for o in d["ops"]], output=d["output"])
        plan.validate()
        return plan

    def to_dict(self) -> Dict[str, Any]:
        return {"ops": [o.to_dict() for o in self.ops], "output": self.output}

    def validate(self) -> None:
        seen = set()
        for o in self.ops:
            if o.op not in OP_SPECS:
                raise ValueError(f"unknown op {o.op!r} (id={o.id})")
            if o.id in seen:
                raise ValueError(f"duplicate op id {o.id!r}")
            required, n_inputs = OP_SPECS[o.op]
            missing = [a for a in required if a not in o.args]
            if missing:
                raise ValueError(f"op {o.id} ({o.op}) is missing {missing}")
            if n_inputs == -1 and len(o.inputs) < 2:
                raise ValueError(f"op {o.id} ({o.op}) needs at least 2 inputs")
            if n_inputs >= 0 and len(o.inputs) != n_inputs:
                raise ValueError(f"op {o.id} ({o.op}) needs {n_inputs} inputs, got {len(o.inputs)}")
            for i in o.inputs:
                if i not in seen:
                    raise ValueError(f"op {o.id} uses {i!r} before it is defined")
            if o.op == "detect" and not o.args["categories"]:
                raise ValueError(f"op {o.id}: categories must not be empty")
            if o.op == "top_k":
                if o.args["by"] not in TOP_K_BY or o.args["order"] not in ORDERS:
                    raise ValueError(f"op {o.id}: by must be in {TOP_K_BY}, order in {ORDERS}")
            seen.add(o.id)
        if self.output not in seen:
            raise ValueError(f"output {self.output!r} is not an op id")


EVENT_KINDS = ("edit_image", "set_detector")


@dataclass
class Turn:
    text: str          # natural-language request (used later for LLM planning)
    kind: str          # initial / filter / add_category / threshold / switch_image / count / edit_image / ...
    plan: Plan
    # World changes applied before the plan runs, e.g.
    #   {"kind": "edit_image", "image": "coco:39769", "edit": "brightness"}   (same reference, new pixels)
    #   {"kind": "set_detector", "model": "alt"}                                ("alt" / "main", set by the runner)
    events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Session:
    id: str
    split: str         # dev / test
    turns: List[Turn]


def load_workload(path: str) -> Tuple[Dict[str, Any], List[Session]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    sessions = [
        Session(
            id=s["id"],
            split=s.get("split", "dev"),
            turns=[Turn(text=t["text"], kind=t["kind"], plan=Plan.from_dict(t["plan"]),
                        events=_check_events(t.get("events", []))) for t in s["turns"]],
        )
        for s in data["sessions"]
    ]
    return data.get("meta", {}), sessions


def _check_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for e in events:
        if e.get("kind") not in EVENT_KINDS:
            raise ValueError(f"unknown event {e!r}")
    return list(events)


def images_in(sessions: List[Session]) -> List[str]:
    refs: List[str] = []
    for s in sessions:
        for t in s.turns:
            for o in t.plan.ops:
                img = o.args.get("image")
                if img is not None and img not in refs:
                    refs.append(img)
    return refs
