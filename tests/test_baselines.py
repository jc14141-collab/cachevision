"""Logic tests for A / B / C / Coarse / D with mock models. Run: python tests/test_baselines.py (or pytest)."""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from build_workload import make_session  # noqa: E402
from cachevision.executor import METHODS, Executor  # noqa: E402
from cachevision.images import ImageStore  # noqa: E402
from cachevision.metrics import Recorder, agreement  # noqa: E402
from cachevision.models import MockDetector, MockSegmenter  # noqa: E402
from cachevision.cache import Cache  # noqa: E402
from cachevision.plan import Plan, Session, Turn  # noqa: E402


class FixedDetector(MockDetector):
    """Always finds 3 objects per category (independent of image, model and threshold),
    so the expected call counts are exact."""

    def __init__(self, version="fixed"):
        super().__init__(version=version)

    def raw(self, image, categories, bb=None):
        boxes, scores, labels = [], [], []
        for ci, c in enumerate(categories):
            for k in range(3):
                x = 40 * k + 150 * ci + 10
                boxes.append([x, 20 + 10 * k, x + 30, 60 + 10 * k])
                scores.append(0.9 - 0.1 * k - 0.01 * ci)
                labels.append(c)
        return {"boxes": np.array(boxes, np.float32), "scores": np.array(scores, np.float32), "labels": labels}


def to_session(d) -> Session:
    return Session(d["id"], d["split"], [Turn(t["text"], t["kind"], Plan.from_dict(t["plan"]), t.get("events", []))
                                         for t in d["turns"]])


def run(method, session, detector, alt=None):
    """Run one session like scripts/run_baselines.py does (events included)."""
    images = ImageStore(mock=True)
    alt = alt or type(detector)(version=detector.version + "-alt")
    ex = Executor(METHODS[method], detector, MockSegmenter(), images, mock=True)
    totals, outs = {}, []
    for t in session.turns:
        rec = Recorder(lambda: None)
        for e in t.events:
            if e["kind"] == "edit_image":
                images.edit(e["image"])
                ex.on_image_edit(e["image"])
            else:
                ex.set_detector(alt)
        outs.append(ex.run_turn(t.plan, rec))
        for k, v in rec.counts.items():
            totals[k] = totals.get(k, 0) + v
    return totals, outs


SESSIONS = {
    "filter": make_session("f", "dev", "filter", "synthetic:1", "person", "dog", None),
    "threshold": make_session("t", "dev", "threshold", "synthetic:2", "person", "dog", None),
    "switch": make_session("s", "dev", "switch", "synthetic:3", "person", "dog", "synthetic:4"),
    "edit": make_session("e", "dev", "edit", "synthetic:5", "person", "dog", None),
    "model": make_session("m", "dev", "model", "synthetic:6", "person", "dog", None),
}

# (detect_calls, sam_encode_calls, sam_decode_calls) for one 4-turn session.
# FixedDetector ignores image, model and threshold, so boxes repeat whenever categories repeat.
EXPECTED = {
    "filter":    {"A": (4, 4, 4), "B": (4, 1, 4), "C": (2, 1, 2), "Coarse": (2, 1, 2), "D": (2, 1, 2)},
    # threshold change: C misses (threshold is in its key); D reuses the raw detection
    "threshold": {"A": (4, 4, 4), "B": (4, 1, 4), "C": (3, 1, 2), "Coarse": (3, 1, 2), "D": (2, 1, 2)},
    "switch":    {"A": (4, 4, 4), "B": (4, 2, 4), "C": (3, 2, 3), "Coarse": (3, 2, 3), "D": (3, 2, 3)},
    # in-place edit (turn 3): B/C reuse stale entries; Coarse and D recompute
    "edit":      {"A": (4, 4, 4), "B": (4, 1, 4), "C": (2, 1, 2), "Coarse": (3, 2, 3), "D": (3, 2, 3)},
    # detector change (turn 3): Coarse drops everything (re-encodes SAM2), D keeps SAM2 features and masks
    "model":     {"A": (4, 4, 4), "B": (4, 1, 4), "C": (4, 1, 2), "Coarse": (4, 2, 3), "D": (3, 1, 2)},
}
ALL = ("A", "B", "C", "Coarse", "D", "D-nosplit", "D-noperbox")


def test_exact_call_counts():
    for name, d in SESSIONS.items():
        for m, want in EXPECTED[name].items():
            c, _ = run(m, to_session(d), FixedDetector())
            got = (c.get("detect_calls", 0), c.get("sam_encode_calls", 0), c.get("sam_decode_calls", 0))
            assert got == want, (name, m, got, want)


def test_outputs_match_method_a():
    """Every method agrees with A, except B/C after an in-place edit (stale by design)."""
    for name, d in SESSIONS.items():
        for det in (FixedDetector(), MockDetector()):
            _, ref = run("A", to_session(d), det)
            for m in ALL[1:]:
                _, outs = run(m, to_session(d), det)
                for ti, (r, o) in enumerate(zip(ref, outs)):
                    a = agreement(r, o)
                    ok = a["same_count"] == 1 and a["min_iou"] >= 0.999
                    # B and C reuse features/results of the image before the edit -> stale masks
                    stale_expected = name == "edit" and m in ("B", "C") and ti >= 2
                    assert ok != stale_expected, (name, m, ti, a, type(det).__name__)


def test_d_threshold_turn_skips_detector():
    c, _ = run("D", to_session(SESSIONS["threshold"]), MockDetector())
    assert c.get("raw_detect_hits", 0) >= 1


def test_eviction_policies():
    MB = 2**20
    for policy, keep in (("lru", "cheap"), ("cost", "costly")):
        c = Cache("f", gpu_budget=40 * MB, policy=policy, values_on_gpu=True)
        c.put("costly", np.zeros(16 * MB, np.uint8), cost_ms=90)
        c.put("cheap", np.zeros(17 * MB, np.uint8), cost_ms=20)
        c.get("costly"); c.get("cheap")
        c.put("new", np.zeros(16 * MB, np.uint8), cost_ms=90)
        assert keep in c, (policy, keep)
    c = Cache("f", gpu_budget=20 * MB, policy="lru", tiered=True, values_on_gpu=True)
    c.put("a", np.zeros(16 * MB, np.uint8), 90)
    c.put("b", np.zeros(16 * MB, np.uint8), 90)
    assert c.demotions == 1 and c.get("a") is not None and c.promotions == 1


class _FakeTensor:
    """Looks like a torch tensor to the cache: has a device and moves with .to()."""
    def __init__(self, nbytes, device="cuda"):
        self.n, self.device = nbytes, type("D", (), {"type": device})()
    def element_size(self): return 1
    def numel(self): return self.n
    def to(self, device): return _FakeTensor(self.n, device)


def test_tiered_get_returns_gpu_values():
    """Regression: get() on a demoted entry must return it on the GPU, even when promoting it
    pushes the GPU tier over budget (it used to be demoted again and returned on the CPU)."""
    MB = 2**20
    for policy in ("lru", "cost"):
        for size in (16, 30):   # fits the budget / larger than the budget on its own
            c = Cache("f", gpu_budget=20 * MB, cpu_budget=400 * MB, policy=policy, tiered=True)
            c.put("a", {"out": [(_FakeTensor(size * MB), _FakeTensor(1))]}, cost_ms=10)
            c.put("b", {"out": [(_FakeTensor(size * MB), _FakeTensor(1))]}, cost_ms=90)
            for k in ("a", "b", "a", "b"):
                v = c.get(k)
                devs = {v["out"][0][0].device.type, v["out"][0][1].device.type}
                assert devs == {"cuda"}, (policy, size, k, devs)
                assert c._e[k].tier == "gpu", (policy, size, k)


def test_turn_semantics():
    _, outs = run("A", to_session(SESSIONS["filter"]), FixedDetector())
    assert [len(outs[0]), len(outs[1]), len(outs[2])] == [3, 2, 5]
    assert outs[3] == 5
    assert outs[1].boxes[:, 0].tolist() == sorted(outs[1].boxes[:, 0].tolist())  # leftmost first
    assert outs[2].labels.count("dog") == 3


if __name__ == "__main__":
    for fn in (test_exact_call_counts, test_outputs_match_method_a, test_turn_semantics,
               test_d_threshold_turn_skips_detector, test_eviction_policies,
               test_tiered_get_returns_gpu_values):
        fn()
        print("ok", fn.__name__)
