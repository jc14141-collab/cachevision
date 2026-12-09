#!/bin/bash
# Runs INSIDE the container (read-only env), from the code directory (called by setup.sh).
set -eo pipefail

if [ ! -f "$COCO_DIR/annotations/instances_val2017.json" ]; then
  echo "-- downloading COCO val2017 annotations (~250 MB)"
  (cd "$COCO_DIR" && wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
     && unzip -q -o annotations_trainval2017.zip && rm annotations_trainval2017.zip)
fi

if [ ! -f workloads/pilot.json ]; then
  echo "-- building pilot workload (30 images)"
  python scripts/build_workload.py --ann "$COCO_DIR/annotations/instances_val2017.json" \
    --n-images 30 --out workloads/pilot.json
fi

echo "-- prefetching images and model weights"
python scripts/prefetch.py --workload workloads/pilot.json --coco-dir "$COCO_DIR" \
  --models IDEA-Research/grounding-dino-base IDEA-Research/grounding-dino-tiny facebook/sam2.1-hiera-large \
           Qwen/Qwen2.5-3B-Instruct

echo "-- mock self-test"
python tests/test_baselines.py
python scripts/run_baselines.py --workload workloads/synthetic.json --mock --mock-latency 0 \
  --out "$WORK_ROOT/results/selftest_mock"
