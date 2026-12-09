# Shared settings for NYU HPC, sourced by setup.sh and the sbatch script.
# Course setup: account csci_ga_3033-2026fa; A100 partition c12m85-a100-1 (1 x A100 40GB).
#
# The Python environment is a plain Miniforge install on scratch. (The Apptainer + ext3-overlay
# route failed on this cluster: compute nodes refuse --fakeroot for our user and cannot FUSE-mount
# images.) PyTorch wheels bundle their own CUDA runtime, so only the node's NVIDIA driver is needed.

export ACCOUNT="${ACCOUNT:-csci_ga_3033-2026fa}"
export GPU_PARTITION="${GPU_PARTITION:-c12m85-a100-1}"

export WORK_ROOT="${WORK_ROOT:-/scratch/$USER/cachevision}"
export CODE_DIR="${CODE_DIR:-$WORK_ROOT/code}"
export CONDA_DIR="${CONDA_DIR:-$WORK_ROOT/miniforge3}"   # Python + all packages
export COCO_DIR="${COCO_DIR:-$WORK_ROOT/data/coco}"      # COCO annotations + images
export HF_HOME="${HF_HOME:-$WORK_ROOT/hf_cache}"          # model weights
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WORK_ROOT/pip_cache}"
export TMPDIR="${WORK_ROOT}/tmp"                           # pip unpacks big wheels; node /tmp is small
mkdir -p "$TMPDIR" 2>/dev/null || true

# Run a command with the environment active, from the code directory.
in_env() {
  bash -c "source '$CONDA_DIR/etc/profile.d/conda.sh' && conda activate cv && cd '$CODE_DIR' && $*"
}

check_env_settings() {
  echo "work root: $WORK_ROOT"
  echo "python:    $CONDA_DIR/envs/cv/bin/python"
  if [ -x "$CONDA_DIR/envs/cv/bin/python" ]; then "$CONDA_DIR/envs/cv/bin/python" --version; else echo "(not installed yet)"; fi
}
