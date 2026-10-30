#!/usr/bin/env bash
set -euo pipefail
REMOTE_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0"
PROJECT_ROOT="$REMOTE_ROOT/project_final"
cd "$PROJECT_ROOT"
test ! -e .venv_clean
python3 -m venv .venv_clean
PYTHON="$PROJECT_ROOT/.venv_clean/bin/python"
"$PYTHON" -m pip install --only-binary=:all: --disable-pip-version-check --retries=1 --timeout=15 -r requirements.txt
"$PYTHON" -m pip freeze > "$REMOTE_ROOT/logs/clean_environment_freeze.txt"
"$PYTHON" - <<'PY'
import importlib.util
import numpy, PIL, matplotlib, sklearn, scipy, pytest, yaml
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np
x=np.array([[0.,1.],[1.,0.],[2.,1.],[3.,2.],[4.,2.],[5.,3.]])
y=np.array(["h7","hm7","m7","h7","hm7","m7"])
pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000))]).fit(x,y)
print("numpy",numpy.__version__)
print("pillow",PIL.__version__)
print("matplotlib",matplotlib.__version__)
print("scikit_learn",sklearn.__version__)
print("scipy",scipy.__version__)
print("pytest",pytest.__version__)
print("pyyaml",yaml.__version__)
print("system_pandas_visible",importlib.util.find_spec("pandas") is not None)
print("sklearn_pipeline_import_and_fit=passed")
print("prediction_shape=",pipe.predict_proba(x).shape)
PY

