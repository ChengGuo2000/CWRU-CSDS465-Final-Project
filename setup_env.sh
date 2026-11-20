#!/usr/bin/env bash
# CSDS 465: run ONCE from the 465_project directory: bash setup_env.sh
# SLURM jobs SOURCE this file to configure modules/caches; sourcing never installs.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    umask 077
fi

# Intentionally store the virtual environment and package caches OUTSIDE 465_project.
COURSE_ROOT='/mnt/vstor/courses/csds465/cxg438'
VENV_DIR="$COURSE_ROOT/.venv"
CACHE_ROOT="$COURSE_ROOT/cache"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export TORCH_HOME="$CACHE_ROOT/torch"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda/ComputeCache"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$CACHE_ROOT/numba"
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"

# Adapted from the uploaded cluster example; expects this Python module to exist.
module load Python/3.12.3-GCCcore-13.3.0

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$COURSE_ROOT" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" \
    "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$(dirname "$CUDA_CACHE_PATH")" \
    "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR" "$PYTHONPYCACHEPREFIX" \
    "$PROJECT_DIR/outputs" "$PROJECT_DIR/results"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating Python virtual environment: $VENV_DIR"
    python3 -m venv "$VENV_DIR"
else
    echo "Reusing virtual environment: $VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip

# Match the CUDA 12.8 cluster stack described in the uploaded example.
# If the GPU node driver does not support this CUDA build, change the PyTorch
# index URL to the CUDA version supported by your actual cluster.
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.10.0' 'torchvision==0.25.0'
python -m pip install 'numpy>=1.26,<3' 'pandas>=2,<3' \
    'scikit-learn>=1.5,<2' 'matplotlib>=3.8,<4' 'thop>=0.1.1'

python - <<'PY'
import torch, torchvision, numpy, pandas, sklearn, matplotlib
from thop import profile
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA build:', torch.version.cuda)
print('NumPy:', numpy.__version__, 'pandas:', pandas.__version__)
print('scikit-learn:', sklearn.__version__, 'matplotlib:', matplotlib.__version__)
print('Environment is ready. CUDA availability should be checked on the GPU node.')
PY
printf '\nSetup complete. Virtual environment: %s\n' "$VENV_DIR"
printf 'Run: cd %s && sbatch resnet18.slurm\n' "$PROJECT_DIR"
