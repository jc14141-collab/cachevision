#!/bin/bash
# Build the 5-template pilot workload (workloads/pilot5.json) and download what the GPU job needs:
# its COCO images and the second detector used by the 'model' template. Needs internet, no GPU.
# Submit from the code/ directory as a CPU job:
#   sbatch --account=csci_ga_3033-2026fa --partition=n2c48m24 --cpus-per-task=2 --mem=8GB \
#          --time=00:30:00 --job-name=cv-prep --output=logs/%x_%j.out --wrap="bash hpc/prepare_pilot5.sh"
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/env.sh
mkdir -p logs

in_env "test -f workloads/pilot5.json || python scripts/build_workload.py \
    --ann '$COCO_DIR/annotations/instances_val2017.json' --n-images 30 \
    --templates filter,threshold,switch,edit,model --out workloads/pilot5.json"
in_env "python scripts/prefetch.py --workload workloads/pilot5.json --coco-dir '$COCO_DIR' \
    --models IDEA-Research/grounding-dino-base IDEA-Research/grounding-dino-tiny facebook/sam2.1-hiera-large"
in_env "python tests/test_baselines.py"
echo "pilot5 ready: $(pwd)/workloads/pilot5.json"
