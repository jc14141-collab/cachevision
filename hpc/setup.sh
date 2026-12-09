#!/bin/bash
# One-time setup on NYU HPC. Needs internet, no GPU. Submit it as its own CPU job
# (srun from inside a Jupyter/OnDemand session would try to run inside that session's job and hang):
#
#   cd /scratch/$USER/cachevision/code
#   sbatch --account=csci_ga_3033-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16GB \
#          --time=02:00:00 --job-name=cv-setup --output=logs/setup_%j.out --wrap="bash hpc/setup.sh"
#
# Safe to re-run: finished steps are skipped.
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/env.sh
mkdir -p "$WORK_ROOT" "$COCO_DIR" "$HF_HOME" "$PIP_CACHE_DIR" logs
echo "node: $(hostname)  started: $(date)"

echo "== 1/3 Miniforge (Python) at $CONDA_DIR"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  rm -rf "$CONDA_DIR"   # remove a half-finished install, if any
  wget -q -O "$TMPDIR/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$TMPDIR/miniforge.sh" -b -p "$CONDA_DIR"
  rm -f "$TMPDIR/miniforge.sh"
fi
# Pinned Python version in its own env, so newer Miniforge releases can't break PyTorch wheels.
if [ ! -x "$CONDA_DIR/envs/cv/bin/python" ]; then
  "$CONDA_DIR/bin/conda" create -y -n cv python=3.11
fi
check_env_settings

echo "== 2/3 packages: PyTorch, transformers, SAM2 (10-20 min)"
in_env bash hpc/setup_inside.sh

echo "== 3/3 data, models and self-test"
in_env bash hpc/prepare_data.sh

echo
echo "setup done at $(date)."
echo "Next: sbatch --export=ALL,LIMIT=1 hpc/run_baselines.sbatch"
