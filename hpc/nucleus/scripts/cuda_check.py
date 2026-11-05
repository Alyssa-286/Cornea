"""Print GPU/CUDA details and run a tiny CUDA matmul if a GPU is visible. Exit 1 only if CUDA is visible but broken,
or if CORNEA_REQUIRE_GPU=1 and no GPU is visible (set by the GPU Slurm jobs)."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import torch  # noqa: E402

from cornea_ml.nucleus.provenance import gpu_info  # noqa: E402

info = gpu_info()
print(json.dumps(info, indent=1))
if torch.cuda.is_available():
    try:
        x = torch.randn(512, 512, device="cuda")
        _ = float((x @ x.T).sum())
        print("CUDA matmul OK on", torch.cuda.get_device_name(0))
    except Exception as exc:  # noqa: BLE001
        print(f"CUDA visible but failed: {exc}")
        sys.exit(1)
else:
    print("CUDA NOT visible. Expected on the login node. On a GPU compute node this means a driver/wheel mismatch: compare the "
          "`nvidia-smi` CUDA version with torch.version.cuda and reinstall torch from the matching wheel index into .venv_hpc "
          "(CORNEA_TORCH_INDEX). Never change system drivers - ask the SIT admins if the driver itself is the problem.")
    if os.environ.get("CORNEA_REQUIRE_GPU") == "1":
        sys.exit(1)
