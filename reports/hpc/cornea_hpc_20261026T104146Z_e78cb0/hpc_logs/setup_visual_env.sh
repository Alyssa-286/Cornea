#!/usr/bin/env bash
set -euo pipefail
REMOTE_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0"
PROJECT_ROOT="$REMOTE_ROOT/project_final"
cd "$PROJECT_ROOT"
test ! -e .venv_visual
python3 -m venv .venv_visual
PYTHON="$PROJECT_ROOT/.venv_visual/bin/python"
"$PYTHON" -m pip install --only-binary=:all: --disable-pip-version-check --retries=1 --timeout=20 -r requirements.txt
"$PYTHON" -m pip install --only-binary=:all: --disable-pip-version-check --retries=1 --timeout=20 --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
"$PYTHON" -m pip install --only-binary=:all: --disable-pip-version-check --retries=1 --timeout=20 "transformers==4.57.1" "safetensors>=0.4"
"$PYTHON" -m pip freeze > "$REMOTE_ROOT/logs/visual_environment_freeze.txt"
"$PYTHON" - <<'PY'
import torch, transformers, safetensors, numpy
x=torch.zeros((128,128))
print("torch",torch.__version__)
print("torch_cuda_version",torch.version.cuda)
print("torch_cuda_available",torch.cuda.is_available())
print("transformers",transformers.__version__)
print("safetensors",safetensors.__version__)
print("numpy",numpy.__version__)
print("cpu_tensor_smoke",float((x+1).sum().item()))
PY

