"""Optional frozen visual embeddings with local-only defaults."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _hash_checkpoint(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    else:
        for item in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(item.relative_to(path)).encode("utf-8"))
            with item.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def discover_checkpoints(checkpoint_root: str | Path | None = None) -> dict[str, Any]:
    """Find project-local Cell-DINO / DINOv2 / CNN candidates without downloads."""
    root = Path(checkpoint_root or os.environ.get("CORNEA_CHECKPOINTS", "checkpoints"))
    found = []
    seen: set[str] = set()
    if root.exists():
        for path in root.iterdir():
            if not path.is_dir() and path.suffix.lower() not in {".pt", ".pth", ".safetensors", ".bin"}:
                continue
            name = path.name.lower()
            family = "Cell-DINO" if "cell" in name and "dino" in name else "DINOv2" if "dinov2" in name or "dino-v2" in name else "CNN" if "resnet" in name or "efficientnet" in name else "unknown"
            found.append({"path": str(path.resolve()), "family": family, "sha256": _hash_checkpoint(path)})
            seen.add(str(path.resolve()).lower())

    hf_cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    if hf_cache.exists():
        for model_dir in hf_cache.glob("models--*"):
            model_name = model_dir.name.lower()
            family = "Cell-DINO" if "cell" in model_name and "dino" in model_name else "DINOv2" if "dinov2" in model_name or "dino-v2" in model_name else "CNN" if "resnet" in model_name or "efficientnet" in model_name else "unknown"
            if family == "unknown":
                continue
            snapshots = model_dir / "snapshots"
            if not snapshots.exists():
                continue
            for snapshot in snapshots.iterdir():
                has_weights = any(p.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"} for p in snapshot.rglob("*"))
                if not has_weights:
                    continue
                resolved = str(snapshot.resolve()).lower()
                if resolved in seen:
                    continue
                found.append({"path": str(snapshot.resolve()), "family": family, "sha256": _hash_checkpoint(snapshot), "source": "Hugging Face cache"})
                seen.add(resolved)
    torch_cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    if torch_cache.exists():
        for path in torch_cache.iterdir():
            name = path.name.lower()
            family = "CNN" if "resnet" in name or "efficientnet" in name else "unknown"
            resolved = str(path.resolve()).lower()
            if family != "unknown" and resolved not in seen and path.is_file():
                found.append({"path": str(path.resolve()), "family": family, "sha256": _hash_checkpoint(path), "source": "PyTorch cache"})
                seen.add(resolved)
    priority = {"Cell-DINO": 0, "DINOv2": 1, "CNN": 2, "unknown": 3}
    return {
        "checkpoint_root": str(root.resolve()),
        "checkpoints": sorted(found, key=lambda row: (priority[row["family"]], row["path"])),
        "torch_available": _module_available("torch"),
        "transformers_available": _module_available("transformers"),
        "evaluated": False,
        "reason": "Checkpoint discovery does not load or download model weights.",
    }


def _module_available(name: str) -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class FrozenEmbeddingExtractor:
    """Hugging Face vision model adapter. Local-only unless explicitly authorized."""

    def __init__(
        self,
        model_id: str,
        *,
        local_path: str | Path | None = None,
        revision: str | None = None,
        allow_download: bool = False,
        device: str = "cpu",
        expected_license: str = "",
    ):
        self.model_id = model_id
        self.local_path = Path(local_path) if local_path else None
        self.revision = revision
        self.allow_download = bool(allow_download)
        self.device = device
        self.expected_license = expected_license
        if self.local_path is None and not self.allow_download:
            raise ValueError("Provide a local checkpoint or set allow_download=True explicitly.")
        if self.allow_download and (not revision or len(revision) < 20):
            raise ValueError("Authorized downloads require a pinned commit revision, not a moving branch.")
        self._load()

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except Exception as exc:
            raise RuntimeError(f"Frozen embeddings require torch and transformers: {exc}") from exc
        model_ref = str(self.local_path) if self.local_path else self.model_id
        local_only = self.local_path is not None or not self.allow_download
        self.processor = AutoImageProcessor.from_pretrained(model_ref, revision=self.revision, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model_ref, revision=self.revision, local_files_only=local_only)
        self.model.eval().to(self.device)
        self.torch = torch
        self.provenance = {
            "model_id": self.model_id,
            "local_path": str(self.local_path.resolve()) if self.local_path else "",
            "revision": self.revision or "local checkpoint; revision unavailable",
            "checkpoint_sha256": _hash_checkpoint(self.local_path) if self.local_path else "downloaded at pinned revision",
            "license": self.expected_license or "not inferred; operator must record the applicable license",
            "preprocessing": "checkpoint-associated AutoImageProcessor; RGB input",
            "weights_frozen": True,
        }

    def transform(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        rows = []
        torch = self.torch
        for start in range(0, len(images), batch_size):
            inputs = self.processor(images=[image.convert("RGB") for image in images[start:start + batch_size]], return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                output = self.model(**inputs)
            hidden = output.last_hidden_state
            embedding = hidden[:, 0] if hidden.ndim == 3 else hidden
            rows.append(embedding.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(rows, axis=0) if rows else np.empty((0, 0), dtype=np.float32)
