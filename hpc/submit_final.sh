#!/bin/bash
# Submit the final A100 experiments in one go (run from the code/ directory, after hpc/prepare_main.sh):
#   bash hpc/submit_final.sh
#   - 3 jobs: all seven methods on workloads/main.json (all 100 sessions; the report uses the test
#     split, which is a column in turns.csv), one repeat each, 30 minutes each
#   - 1 job: the capacity / eviction study on the test split (hpc/run_final.sbatch with REPEATS=0)
# Every job goes through hpc/submit.sh, which drops the Jupyter variables that block job start-up.
set -eo pipefail
cd "$(dirname "$0")/.."
test -f workloads/main.json || { echo "workloads/main.json missing: run hpc/prepare_main.sh first"; exit 1; }
mkdir -p logs

ACC="--account=csci_ga_3033-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=4 --mem=32G"
METHODS_ALL="A,B,C,Coarse,D,D-nosplit,D-noperbox"

for r in 1 2 3; do
  WORKLOAD=workloads/main.json METHODS="$METHODS_ALL" TAG="main_rep$r" \
    bash hpc/submit.sh $ACC --time=00:30:00 --job-name="cv-main-rep$r" hpc/run_baselines.sbatch
done
WORKLOAD=workloads/main.json SPLIT=test REPEATS=0 \
  bash hpc/submit.sh $ACC --time=00:45:00 --job-name=cv-capacity hpc/run_final.sbatch

echo "check with: squeue -u \$USER"
