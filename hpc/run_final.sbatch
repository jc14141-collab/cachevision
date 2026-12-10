#!/bin/bash
# Final A100 experiments for the report, in one job (each GPU node start-up is a gamble on this cluster):
#   1. all seven methods on the test split of workloads/main.json, repeated REPEATS times
#   2. capacity / eviction study (A vs D, sessions interleaved in groups of 6 sharing one cache):
#      GPU feature budgets 40-640 MB x {lru, cost}, cost + GPU->CPU tiering at 80/160 MB, and no budget
# Run hpc/prepare_main.sh first. Submit from the code/ directory:
#   sbatch --export=ALL hpc/run_final.sbatch
# Safe to resubmit or requeue: runs whose summary.json already exists are skipped.
#SBATCH --job-name=cachevision-final
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source hpc/env.sh
check_env_settings
module purge >/dev/null 2>&1 || true

WORKLOAD="${WORKLOAD:-workloads/main.json}"
SPLIT="${SPLIT:-test}"
REPEATS="${REPEATS:-3}"
METHODS="${METHODS:-A,B,C,Coarse,D,D-nosplit,D-noperbox}"
OUTROOT="${OUTROOT:-$WORK_ROOT/results/final}"
EXTRA="${EXTRA:-}"   # extra run_baselines.py flags for every run, e.g. "--gdino-revision <sha>" or "--mock" for a dry run
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # everything was downloaded by prepare_main.sh

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -f "$WORKLOAD" || { echo "missing $WORKLOAD: run hpc/prepare_main.sh first"; exit 1; }
N=$(in_env "python -c \"import json; s=json.load(open('$WORKLOAD'))['sessions']; print(sum('$SPLIT' in ('all', x['split']) for x in s))\"")
echo "$WORKLOAD: $N sessions in split '$SPLIT'"
[ "${N:-0}" -gt 0 ] || { echo "no sessions to run"; exit 1; }
mkdir -p "$OUTROOT" && cp "$WORKLOAD" "$OUTROOT/"

FAILED=()
run() {   # run NAME ARGS...: one run_baselines.py call into $OUTROOT/NAME, skipped if already done
  local name="$1"; shift
  if [ -f "$OUTROOT/$name/summary.json" ]; then echo "== skip $name (done)"; return; fi
  echo "== $name  ($(date +%H:%M:%S))"
  in_env "python scripts/run_baselines.py --workload '$WORKLOAD' --split '$SPLIT' --coco-dir '$COCO_DIR' \
      --out '$OUTROOT/$name' $EXTRA $*" || { echo "!! $name failed"; FAILED+=("$name"); }
}

# 1. main comparison, repeated
for r in $(seq 1 "$REPEATS"); do
  run "main_rep$r" --methods "$METHODS"
done

# 2. capacity / eviction study
CAP="--methods A,D --share-cache --interleave 6"
for b in 40 80 160 320 640; do
  for e in lru cost; do
    run "cap_${b}_${e}" $CAP --feature-budget-mb $b --eviction $e
  done
done
for b in 80 160; do
  run "cap_${b}_cost_tiered" $CAP --feature-budget-mb $b --cpu-budget-mb 2000 --eviction cost --tiered
done
run "cap_unlimited" $CAP

echo
echo "finished at $(date); results in $OUTROOT"
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED runs: ${FAILED[*]}"; exit 1; fi
