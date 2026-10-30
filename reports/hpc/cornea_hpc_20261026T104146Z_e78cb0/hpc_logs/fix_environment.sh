#!/usr/bin/env bash
set -euo pipefail
REMOTE_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0"
PROJECT_ROOT="$REMOTE_ROOT/project_final"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
cd "$PROJECT_ROOT"
"$PYTHON" -m pip install --only-binary=:all: --disable-pip-version-check --retries=1 --timeout=15 "pandas>=2.2,<4"
"$PYTHON" - <<'PY'
import numpy, pandas, sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np
x=np.array([[0.,1.],[1.,0.],[2.,1.],[3.,2.],[4.,2.],[5.,3.]])
y=np.array(["h7","hm7","m7","h7","hm7","m7"])
pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000))]).fit(x,y)
print("numpy=",numpy.__version__)
print("pandas=",pandas.__version__)
print("scikit_learn=",sklearn.__version__)
print("sklearn_pipeline_import_and_fit=passed")
print("prediction_shape=",pipe.predict_proba(x).shape)
PY

