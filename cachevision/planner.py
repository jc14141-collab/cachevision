"""Natural language -> structured plan with a small instruction-tuned LLM.

The planner sees the conversation so far (previous requests and the plan of the previous
turn) and must emit the COMPLETE plan for the current turn as JSON. It never decides what
to reuse; that is the executor's job, so planning and caching stay independent.

    planner = LLMPlanner("Qwen/Qwen2.5-3B-Instruct")
    plan, info = planner.plan(history, request, images)

`info` has the raw text, the number of attempts and the planning time. A plan that fails
validation is retried once with the error message; if it still fails, plan is None.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .plan import Plan

SYSTEM = """You translate image-editing requests into a JSON plan of operations.
Operations (each has a unique "id"; ops that take inputs list earlier op ids in "inputs"):
  detect  {"image", "categories": [names], "box_threshold", "text_threshold"}
  segment {"image", "inputs": [one detect id]}
  select  {"labels": [names], "inputs": [one id]}        keep objects with these labels
  top_k   {"k", "by": "score"|"x_min"|"area", "order": "asc"|"desc", "inputs": [one id]}
  union   {"inputs": [two or more ids]}
  count   {"inputs": [one id]}
Rules:
- Always output the COMPLETE plan for the current request, starting from detect. Never refer to earlier turns' ops.
- Detect every category still needed in ONE detect op, then segment it.
- box_threshold is 0.35 and text_threshold 0.25 unless the user asks to lower the threshold; then use 0.25 for box_threshold and keep it in later turns.
- "leftmost" means top_k by x_min asc; "most confident" means top_k by score desc; "largest" means by area desc.
- Use the image the user is talking about; "another image" means the other image listed.
- Category names are lower-case COCO names exactly as given.
Answer with the JSON object only: {"ops": [...], "output": "<id of final op>"}"""


def _json_block(text: str) -> str:
    """Extract the first balanced {...} block from model output."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in output")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise ValueError("unbalanced JSON")


def canonical(plan: Dict[str, Any]) -> str:
    """Order-insensitive, id-insensitive fingerprint of a plan, for accuracy scoring."""
    ops = {o["id"]: o for o in plan["ops"]}

    def node(i):
        o = dict(ops[i])
        o.pop("id", None)
        ins = [node(j) for j in o.pop("inputs", [])]
        if o.get("op") == "union":
            ins = sorted(ins)
        if "categories" in o:
            o["categories"] = sorted(c.lower() for c in o["categories"])
        if "labels" in o:
            o["labels"] = sorted(c.lower() for c in o["labels"])
        for k in ("box_threshold", "text_threshold"):
            if k in o:
                o[k] = round(float(o[k]), 3)
        return json.dumps([o, ins], sort_keys=True)

    return node(plan["output"])


def describe_context(history: Sequence[Tuple[str, Dict[str, Any]]], request: str,
                     images: Sequence[str]) -> str:
    lines = [f"Images in this conversation: {', '.join(images)} (the first one is the starting image)."]
    if history:
        lines.append("Conversation so far:")
        for i, (text, _) in enumerate(history, 1):
            lines.append(f"  turn {i}: {text}")
        lines.append("Plan of the previous turn:")
        lines.append(json.dumps(history[-1][1]))
    lines.append(f"Current request: {request}")
    return "\n".join(lines)


class LLMPlanner:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-3B-Instruct", device: str = "cuda",
                 examples: Optional[List[Dict[str, Any]]] = None, max_new_tokens: int = 512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except TypeError:   # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.model = model.to(device).eval()
        self.device = device
        self.examples = examples or []
        self.max_new_tokens = max_new_tokens

    def _messages(self, context: str, error: Optional[str] = None, previous: Optional[str] = None):
        msgs = [{"role": "system", "content": SYSTEM}]
        for ex in self.examples:
            msgs.append({"role": "user", "content": ex["context"]})
            msgs.append({"role": "assistant", "content": json.dumps(ex["plan"])})
        msgs.append({"role": "user", "content": context})
        if error:
            msgs.append({"role": "assistant", "content": previous or ""})
            msgs.append({"role": "user", "content": f"That plan is invalid: {error}. Output a corrected JSON plan."})
        return msgs

    def _generate(self, msgs) -> str:
        torch = self.torch
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def plan(self, history, request: str, images: Sequence[str]):
        context = describe_context(history, request, images)
        info = {"attempts": 0, "raw": "", "error": None}
        t0 = time.perf_counter()
        error, previous, plan = None, None, None
        for attempt in range(2):
            info["attempts"] = attempt + 1
            text = self._generate(self._messages(context, error, previous))
            info["raw"] = text
            try:
                d = json.loads(_json_block(text))
                plan = Plan.from_dict(d)
                bad = sorted({o.args["image"] for o in plan.ops if "image" in o.args} - set(images))
                if bad:   # an invented image id would make the executor fetch an unrelated (or missing) picture
                    raise ValueError(f"unknown image {', '.join(bad)}; use only {', '.join(images)}")
                info["error"] = None
                break
            except Exception as e:  # noqa: BLE001 - any parse/validation error triggers one retry
                error, previous, plan = str(e), text, None
                info["error"] = error
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        info["plan_ms"] = (time.perf_counter() - t0) * 1e3
        return plan, info


class OraclePlanner:
    """Returns the gold plan (for tests and as an upper bound)."""

    model_id = "oracle"

    def __init__(self, gold):
        self.gold = gold   # callable(session_id, turn_index) -> plan dict
        self._next = None

    def plan(self, history, request, images, key=None):
        d = self.gold(*key)
        return Plan.from_dict(d), {"attempts": 1, "raw": json.dumps(d), "error": None, "plan_ms": 0.0}
