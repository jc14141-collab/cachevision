"""Download everything a run needs, so GPU jobs never wait on (or lack) network access.

Run this once on a node with internet (login node or interactive job):
    python scripts/prefetch.py --workload workloads/pilot.json

It downloads:
  * the COCO images referenced by the workload into --coco-dir/val2017/
  * the GroundingDINO and SAM2 weights into the HuggingFace cache ($HF_HOME)
After that, jobs can run with HF_HUB_OFFLINE=1.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cachevision.images import ImageStore  # noqa: E402
from cachevision.plan import images_in, load_workload  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", action="append", default=[], help="may be given several times")
    ap.add_argument("--coco-dir", default="data/coco")
    ap.add_argument("--models", nargs="*", default=[
        "IDEA-Research/grounding-dino-base", "IDEA-Research/grounding-dino-tiny",
        "facebook/sam2.1-hiera-large", "facebook/sam2.1-hiera-small"])
    args = ap.parse_args()

    store = ImageStore(args.coco_dir)
    for w in args.workload:
        _, sessions = load_workload(w)
        refs = [r for r in images_in(sessions) if r.startswith("coco:")]
        t0 = time.perf_counter()
        for i, r in enumerate(refs, 1):
            store.get(r)
            if i % 20 == 0 or i == len(refs):
                print(f"  {w}: {i}/{len(refs)} images")
        print(f"images for {w} ready in {time.perf_counter() - t0:.0f}s")

    from huggingface_hub import snapshot_download
    for m in args.models:
        path = snapshot_download(m)
        print(f"model {m} -> {path}")
    print(f"HF cache: {os.environ.get('HF_HOME', '~/.cache/huggingface')}")


if __name__ == "__main__":
    main()
