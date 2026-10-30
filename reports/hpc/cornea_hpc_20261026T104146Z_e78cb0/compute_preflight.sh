#!/usr/bin/env bash
set +e
PROJECT_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0/project_verified"
CORNEA_ARCHIVE="$PROJECT_ROOT/drive-download-20261026T090122Z-1-001.zip"
CORNEA_OUTPUT_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0/results"
CORNEA_PREFLIGHT_DIR="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0/logs/preflight"
export CORNEA_ARCHIVE CORNEA_OUTPUT_ROOT CORNEA_PREFLIGHT_DIR
cd "$PROJECT_ROOT" || exit 90
echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "compute_host=$(hostname -f 2>/dev/null || hostname)"
echo "user=$(id -un)"
echo "python=$(python3 --version 2>&1)"
echo "python_executable=$(command -v python3)"
echo "gpu_inventory:"
nvidia-smi -L 2>&1
echo "gpu_detail:"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv 2>&1
echo "python_imports_cuda_and_caches:"
python3 - <<'PY'
import importlib.metadata as md, importlib.util, os, platform
from pathlib import Path
print("python_platform=", platform.platform())
for dist in ("numpy","Pillow","matplotlib","PyYAML","scikit-learn","pytest","torch","torchvision","transformers","safetensors","xgboost","tifffile","czifile","aicspylibczi"):
    try: print(f"{dist}={md.version(dist)}")
    except Exception: print(f"{dist}={"not installed" if importlib.util.find_spec(dist.replace('-', '_')) is None else "importable/no dist metadata"}")
try:
    import torch
    print("torch_cuda_available=",torch.cuda.is_available())
    print("torch_cuda_version=",torch.version.cuda)
    if torch.cuda.is_available():
        print("torch_device_count=",torch.cuda.device_count())
        print("torch_device_0=",torch.cuda.get_device_name(0))
        t=torch.zeros((1024,1024),device="cuda")
        print("gpu_allocation_test=",float(t.sum().item()))
except Exception as e: print("torch_runtime_error=",repr(e))
for p in (Path(os.environ.get("HF_HOME",Path.home()/".cache"/"huggingface"))/"hub",Path.home()/".cache"/"torch"/"hub",Path("checkpoints")):
    print("cache_root=",p,"exists=",p.exists())
    if p.is_dir():
        print("cache_entries=",[x.name for x in list(p.iterdir())[:40]])
PY
echo "archive_image_decode:"
python3 - <<'PY'
import io, os, zipfile
from PIL import Image
archive=os.environ["CORNEA_ARCHIVE"]
with zipfile.ZipFile(archive) as z:
    names=[n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg")) and "/pamr/" in n.lower()]
    if not names: raise SystemExit("No PAMR JPEG in archive")
    with Image.open(io.BytesIO(z.read(sorted(names)[0]))) as image:
        image.load()
        print("sample=",sorted(names)[0],"size=",image.size,"mode=",image.mode)
PY
DECODE_EXIT=$?
echo "archive_image_decode_exit=$DECODE_EXIT"
echo "project_hpc_preflight:"
bash scripts/hpc_preflight.sh
PREFLIGHT_EXIT=$?
echo "project_hpc_preflight_exit=$PREFLIGHT_EXIT"
exit "$DECODE_EXIT"
