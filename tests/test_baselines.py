"""Logic tests for baselines A/B/C with mock models. Run: python tests/test_baselines.py (or pytest)."""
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
from cachevision.plan import Plan, Session, Turn  # noqa: E402


class FixedDetector(MockDetector):
    """Always finds 3 objects per category, so the expected call counts are exact."""

    version = "fixed"

    def detect(self, image, categories, box_threshold, text_threshold):
        boxes, scores, labels = [], [], []
        for ci, c in enumerate(categories):
            for k in range(3):
                x = 40 * k + 150 * ci + 10
                boxes.append([x, 20 + 10 * k, x + 30, 60 + 10 * k])
                scores.append(0.9 - 0.1 * k - 0.01 * ci)
                labels.append(c)
        return np.array(boxes, np.float32), np.array(scores, np.float32), labels


def to_session(d) -> Session:
    return Session(d["id"], d["split"], [Turn(t["text"], t["kind"], Plan.from_dict(t["plan"])) for t in d["turns"]])


def run(method, session, detector):
    ex = Executor(METHODS[method], detector, MockSegmenter(), ImageStore(mock=True))
    totals, outs = {}, []
    for t in session.turns:
        rec = Recorder(lambda: None)
        outs.append(ex.run_turn(t.plan, rec))
        for k, v in rec.counts.items():
            totals[k] = totals.get(k, 0) + v
    return totals, outs


SESSIONS = {
    "filter": make_session("f", "dev", "filter", "synthetic:1", "person", "dog", None),
    "threshold": make_session("t", "dev", "threshold", "synthetic:2", "person", "dog", None),
    "switch": make_session("s", "dev", "switch", "synthetic:3", "person", "dog", "synthetic:4"),
}

# (detect_calls, sam_encode_calls, sam_decode_calls) for one 4-turn session
EXPECTED = {
    "filter":    {"A": (4, 4, 4), "B": (4, 1, 4), "C": (2, 1, 2)},
    # FixedDetector ignores the threshold, so turn 2 yields the same boxes and C's
    # segment cache hits; with a real detector a lower threshold usually adds boxes.
    "threshold": {"A": (4, 4, 4), "B": (4, 1, 4), "C": (3, 1, 2)},
    "switch":    {"A": (4, 4, 4), "B": (4, 2, 4), "C": (3, 2, 3)},
}


def test_exact_call_counts():
    for name, d in SESSIONS.items():
        for m in "ABC":
            c, _ = run(m, to_session(d), FixedDetector())
            got = (c.get("detect_calls", 0), c.get("sam_encode_calls", 0), c.get("sam_decode_calls", 0))
            assert got == EXPECTED[name][m], (name, m, got)


def test_outputs_match_method_a():
    for d in SESSIONS.values():
        for det in (FixedDetector(), MockDetector()):
            _, ref = run("A", to_session(d), det)
            for m in "BC":
                _, outs = run(m, to_session(d), det)
                for r, o in zip(ref, outs):
                    a = agreement(r, o)
                    assert a["same_count"] == 1 and a["min_iou"] >= 0.999, (m, a)


def test_turn_semantics():
    _, outs = run("A", to_session(SESSIONS["filter"]), FixedDetector())
    assert [len(outs[0]), len(outs[1]), len(outs[2])] == [3, 2, 5]
    assert outs[3] == 5
    assert outs[1].boxes[:, 0].tolist() == sorted(outs[1].boxes[:, 0].tolist())  # leftmost first
    assert outs[2].labels.count("dog") == 3


if __name__ == "__main__":
    for fn in (test_exact_call_counts, test_outputs_match_method_a, test_turn_semantics):
        fn()
        print("ok", fn.__name__)
