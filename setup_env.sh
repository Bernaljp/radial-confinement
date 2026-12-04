#!/bin/bash
# Build the Python environment with the exact package versions that produced every run in the paper.
#   ./setup_env.sh            -> .venv in this folder
#   VENV=/path/to/venv ./setup_env.sh
# Needs uv (https://docs.astral.sh/uv/) and Python 3.12. The pinned torch is the CUDA 12.1 build
# (2.5.1+cu121); it also runs on machines without a GPU, and every campaign in the paper ran on the CPU.
set -euo pipefail
cd "$(dirname "$0")"
UV=${UV:-uv}
VENV=${VENV:-.venv}
PYTHON=${PYTHON:-python3.12}
"$UV" venv --python "$PYTHON" "$VENV"
"$UV" pip install --python "$VENV/bin/python" -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
"$UV" pip install --python "$VENV/bin/python" --no-deps -e .
"$VENV/bin/python" -c "import torch, radconf; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
