#!/bin/bash
# Installs the Python packages into the Miniforge environment (called by setup.sh via in_env).
set -eo pipefail
python --version

python -c "import torch" 2>/dev/null || \
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install numpy pillow "transformers>=4.40" accelerate pandas huggingface_hub ipykernel

# SAM2: skip the optional CUDA extension (only used for video) and reuse the installed torch.
python -c "import sam2" 2>/dev/null || \
  SAM2_BUILD_CUDA=0 pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"

pip cache purge >/dev/null 2>&1 || true
python -c "import torch, transformers, sam2; print('torch', torch.__version__, '| transformers', transformers.__version__, '| sam2 ok')"
