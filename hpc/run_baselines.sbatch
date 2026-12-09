#!/bin/bash
# Run methods A/B/C/Coarse/D on one A100. Submit from the code/ directory:
#   sbatch hpc/run_baselines.sbatch                                    # full pilot
#   sbatch --export=ALL,LIMIT=3 hpc/run_baselines.sbatch               # quick try: 3 sessions
#   sbatch --export=ALL,WORKLOAD=workloads/pilot.json,TAG=v2 hpc/run_baselines.sbatch
#SBATCH --job-name=cachevision-baselines
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source hpc/env.sh
check_env_settings
module purge >/dev/null 2>&1 || true

WORKLOAD="${WORKLOAD:-workloads/pilot.json}"
METHODS="${METHODS:-A,B,C,Coarse,D}"
LIMIT="${LIMIT:-0}"
TAG="${TAG:-$(basename "$WORKLOAD" .json)_real}"
OUT="$WORK_ROOT/results/${TAG}_${SLURM_JOB_ID:-local}"
# Weights and images were downloaded by setup.sh; never touch the network while timing.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

in_env "python -c \"import torch; print('torch', torch.__version__, 'gpu', torch.cuda.get_device_name(0))\" && \
  python scripts/run_baselines.py --workload '$WORKLOAD' --methods '$METHODS' --limit '$LIMIT' \
    --coco-dir '$COCO_DIR' --out '$OUT' --verbose"

cp "$WORKLOAD" "$OUT/"
echo "results in $OUT"
