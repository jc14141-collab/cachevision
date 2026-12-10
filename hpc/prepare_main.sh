#!/bin/bash
# Build the main workload (workloads/main.json: 100 COCO val2017 images, the same 5 templates
# and seed as pilot5, split half dev / half test) and download its images. Needs internet, no GPU.
# Submit from the code/ directory as a CPU job:
#   sbatch --account=csci_ga_3033-2026fa --partition=n2c48m24 --cpus-per-task=2 --mem=8GB \
#          --time=00:30:00 --job-name=cv-prep-main --output=logs/%x_%j.out --wrap="bash hpc/prepare_main.sh"
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/env.sh
mkdir -p logs

in_env "test -f workloads/main.json || python scripts/build_workload.py \
    --ann '$COCO_DIR/annotations/instances_val2017.json' --n-images 100 --seed 0 \
    --templates filter,threshold,switch,edit,model --out workloads/main.json"
in_env "python scripts/prefetch.py --workload workloads/main.json --coco-dir '$COCO_DIR' \
    --models IDEA-Research/grounding-dino-base IDEA-Research/grounding-dino-tiny facebook/sam2.1-hiera-large"
in_env "python tests/test_baselines.py"
in_env "python -c \"import json; d=json.load(open('workloads/main.json')); s=d['sessions']; \
print('main.json:', len(s), 'sessions,', sum(x['split']=='test' for x in s), 'in test')\""
echo "main ready: $(pwd)/workloads/main.json"
