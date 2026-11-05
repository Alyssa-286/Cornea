#!/usr/bin/env bash
# One-time environment setup for the Nucleus pipeline on SIT HPC (run on the LOGIN node; installs into a project venv only).
#   cd /scratch/$USER/cornea_nucleus && bash scripts/hpc/nucleus_setup_env.sh
# Never touches system Python, drivers, CUDA or modules. If the cluster requires `module load python/3.12`, do that first.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${CORNEA_VENV:-$REPO_ROOT/.venv_hpc}"
PY="${CORNEA_PYTHON:-python3}"

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >= 3.10 required, found {sys.version.split()[0]}; load a newer module first.")
print("python", sys.version.split()[0])
EOF

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
# CPU wheels by default (identical numerics to the laptop run). For GPU embedding extraction set CORNEA_TORCH_INDEX to the
# CUDA wheel index that matches the node's driver (check `nvidia-smi` on a compute node first), e.g.
#   export CORNEA_TORCH_INDEX=https://download.pytorch.org/whl/cu124
TORCH_INDEX="${CORNEA_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
python -m pip install --extra-index-url "$TORCH_INDEX" -r "$REPO_ROOT/scripts/hpc/requirements-nucleus-hpc.txt"
python -c "import torch, torchvision, sklearn, transformers, xgboost; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('sklearn', sklearn.__version__, 'transformers', transformers.__version__, 'xgboost', xgboost.__version__)"
echo "Environment ready: $VENV"
