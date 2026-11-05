"""Frozen pretrained encoders for the DAPI plane (weights frozen; no fine-tuning).

* DINOv2-small: the project-local checkpoint already shipped in exports/ (facebook/dinov2-small @ ed25f3a31f01).
* ResNet18 / EfficientNet-B0 / MobileNetV3-Large: torchvision ImageNet weights (downloaded once to the torch cache).

The DAPI plane is replicated to 3 channels, resized (aspect preserved by padding) to 224 px WITHOUT centre
cropping, and normalised with ImageNet statistics.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from . import PROJECT_ROOT
from .imaging import resize_plane

DINOV2_DIR = PROJECT_ROOT / "exports" / "_verify_extract" / "cornea_hpc_pilot_export" / "checkpoint" / "dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ENCODERS = ("dinov2_small", "resnet18", "efficientnet_b0", "mobilenet_v3_large")


def _tensor(planes: list[np.ndarray], size: int = 224):
    import torch
    batch = np.stack([resize_plane(p, size) for p in planes])[:, None, :, :].repeat(3, axis=1)
    batch = (batch - IMAGENET_MEAN[None, :, None, None]) / IMAGENET_STD[None, :, None, None]
    return torch.from_numpy(batch.astype(np.float32))


class FrozenEncoder:
    def __init__(self, name: str, dinov2_dir: Path = DINOV2_DIR, device: str | None = None):
        import os
        import torch
        # CPU by default; on HPC set CORNEA_DEVICE=cuda (falls back to CPU if CUDA is not visible).
        device = device or os.environ.get("CORNEA_DEVICE", "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        torch.manual_seed(0)
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
        self.name, self.device, self.torch = name, device, torch
        if name == "dinov2_small":
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(str(dinov2_dir), local_files_only=True)
            self.provenance = {"model_id": "facebook/dinov2-small", "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
                               "source": "project-local checkpoint", "license": "Apache-2.0 (per checkpoint README)",
                               "weights_sha256": hashlib.sha256((dinov2_dir / "model.safetensors").read_bytes()).hexdigest()}
        else:
            import torchvision.models as tvm
            ctor, weights = {
                "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
                "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
                "mobilenet_v3_large": (tvm.mobilenet_v3_large, tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
            }[name]
            model = ctor(weights=weights)
            if name == "resnet18":
                model.fc = torch.nn.Identity()
            else:
                model.classifier = torch.nn.Identity()
            self.model = model
            self.provenance = {"model_id": f"torchvision.{name}", "weights": str(weights), "license": "BSD-3-Clause (torchvision)",
                               "source": weights.url}
        self.model.eval().to(device)

    def transform(self, planes: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        rows = []
        for start in range(0, len(planes), batch_size):
            x = _tensor(planes[start:start + batch_size]).to(self.device)
            with self.torch.inference_mode():
                if self.name == "dinov2_small":
                    hidden = self.model(pixel_values=x).last_hidden_state
                    emb = self.torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=1)  # CLS + mean patch token
                else:
                    emb = self.model(x)
            rows.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(rows, axis=0)


def describe(name: str) -> dict[str, Any]:
    return {"encoder": name, "input": "DAPI plane replicated to 3 channels, 224x224 (pad-to-square, no centre crop), ImageNet normalisation",
            "output": "CLS + mean patch token (768-d)" if name == "dinov2_small" else "global-average-pooled penultimate features",
            "weights_frozen": True}
