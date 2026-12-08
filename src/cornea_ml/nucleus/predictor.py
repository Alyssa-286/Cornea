"""Inference for an exported Nucleus bundle (used by the bundle's predict.py and by CorneaScope).

The predictor refuses any bundle whose manifest is not a Nucleus bundle, verifies the SHA-256 of the
pickled pipeline and of the encoder weights, and never falls back to another marker's model.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .augment import CANONICAL_SIZE
from .imaging import image_info, nucleus_plane, open_image, pad_to_square, quality_checks, resize_plane


class BundleError(RuntimeError):
    pass


_ROOT_PACKAGE = __name__.split(".")[0]  # "cornea_ml" in the repo, "cornea_nucleus" inside an exported bundle


class _RemapUnpickler(pickle.Unpickler):
    """Resolve classes pickled from the training repo ('cornea_ml.*') against this package's root name.

    Exported bundles ship their code as 'cornea_nucleus' so they can never collide with the PAMR
    bundle's own 'cornea_ml' package when both are loaded in one process.
    """

    def find_class(self, module: str, name: str):
        if module == "cornea_ml" or module.startswith("cornea_ml."):
            module = _ROOT_PACKAGE + module[len("cornea_ml"):]
        return super().find_class(module, name)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(bundle: Path) -> dict[str, Any]:
    path = bundle / "model_manifest.json"
    if not path.is_file():
        raise BundleError("model_manifest.json not found in bundle")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("module") != "nucleus" or manifest.get("marker") != "Nucleus":
        raise BundleError("Not a Nucleus bundle (refusing to load another marker's model)")
    return manifest


class NucleusPredictor:
    def __init__(self, bundle_dir: str | Path):
        self.bundle = Path(bundle_dir)
        self.manifest = load_manifest(self.bundle)
        model_path = self.bundle / self.manifest["model_file"]
        if sha256_file(model_path) != self.manifest["model_sha256"]:
            raise BundleError("Model file SHA-256 does not match the manifest")
        self.classes: list[str] = list(self.manifest["classes"])
        self.kind: str = self.manifest.get("model_kind", "sklearn_pipeline")
        if self.manifest.get("task_id") == "severity" and tuple(self.classes) != ("Control", "Mild", "Moderate", "Severe"):
            raise BundleError("Severity bundle must use the ordered classes Control < Mild < Moderate < Severe")
        if self.kind == "torch_finetune":
            self._net, self._ft_cfg = self._load_torch(model_path)
            self.pipeline = None
        else:
            with model_path.open("rb") as fh:
                self.pipeline = _RemapUnpickler(fh).load()
        self.feature_set: str = self.manifest["feature_set"]
        self._encoder = None
        enc = self.manifest.get("encoder")
        if enc:
            weights = self.bundle / enc["weights_file"]
            if sha256_file(weights) != enc["weights_sha256"]:
                raise BundleError("Encoder weights SHA-256 does not match the manifest")
        self._feature_names = self.manifest.get("handcrafted_feature_names") or []

    def _load_torch(self, model_path: Path):
        import torch
        from .finetune import NucleusNet
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if list(ck["classes"]) != self.classes:
            raise BundleError("Class order in the checkpoint does not match the manifest")
        net, _ = NucleusNet.create(cfg["arch"], cfg["head"], len(self.classes), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        return net, cfg

    def _torch_proba(self, planes: list[np.ndarray]) -> np.ndarray:
        import torch
        from .finetune import logits_to_proba, plane_to_tensor_batch
        out = []
        with torch.inference_mode():
            for s in range(0, len(planes), 16):
                x = plane_to_tensor_batch(planes[s:s + 16], int(self._ft_cfg["image_size"]))
                out.append(self._net(x).float().numpy())
        return logits_to_proba(self._ft_cfg["head"], np.concatenate(out))

    # ------------------------------------------------------------------ features
    def _get_encoder(self):
        if self._encoder is None:
            from .embed import FrozenEncoder
            enc = self.manifest["encoder"]
            name = enc["name"]
            if name == "dinov2_small":
                self._encoder = FrozenEncoder(name, dinov2_dir=self.bundle / Path(enc["weights_file"]).parent)
            else:
                import torch
                torch.hub.set_dir(str(self.bundle / "checkpoint" / "torch_hub"))
                self._encoder = FrozenEncoder(name)
        return self._encoder

    def features(self, planes: list[np.ndarray]) -> np.ndarray:
        parts = []
        fs = self.feature_set
        if fs.startswith(("dinov2", "resnet", "efficientnet", "mobilenet")):
            parts.append(self._get_encoder().transform(planes))
        if fs == "handcrafted" or fs.endswith("+handcrafted"):
            from .features import handcrafted_features
            rows = [handcrafted_features(p) for p in planes]
            parts.append(np.array([[r.get(n, np.nan) for n in self._feature_names] for r in rows], dtype=np.float64))
        return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    # ------------------------------------------------------------------ predict
    def predict_images(self, sources: list[str | Path | bytes], names: list[str] | None = None) -> list[dict[str, Any]]:
        names = names or [str(s) if not isinstance(s, (bytes, bytearray)) else f"image_{i}" for i, s in enumerate(sources)]
        planes, metas = [], []
        for src, name in zip(sources, names):
            im = open_image(src)
            info = image_info(im)
            raw = nucleus_plane(im)
            q = quality_checks(raw)
            warnings = []
            if not (info.width == 1024 and info.height == 1024 and info.format == "JPEG" and info.mode == "RGB"):
                warnings.append(f"non-standard input ({info.format} {info.mode} {info.width}x{info.height}); training used 1024x1024 RGB JPEG exports")
            if q["quality_issues"]:
                warnings.append(q["quality_issues"])
            if info.mode in ("RGB", "RGBA"):
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                rg = float(rgb[:, :, :2].mean())
                if rg > 0.05:
                    warnings.append("substantial red/green signal: this may not be a Nucleus (DAPI) image")
            planes.append(resize_plane(pad_to_square(raw), CANONICAL_SIZE))
            metas.append({"input": name, "width": info.width, "height": info.height, "format": info.format, "mode": info.mode,
                          "warnings": warnings})
        if self.kind == "torch_finetune":
            proba, est_classes = self._torch_proba(planes), self.classes
        else:
            proba = self.pipeline.predict_proba(self.features(planes))
            est_classes = list(getattr(self.pipeline, "classes_", self.classes))
        aligned = np.zeros((len(proba), len(self.classes)))
        for j, c in enumerate(est_classes):
            aligned[:, self.classes.index(c)] = proba[:, j]
        aligned = aligned / np.maximum(aligned.sum(axis=1, keepdims=True), 1e-12)
        out = []
        for meta, p in zip(metas, aligned):
            order = np.argsort(p)[::-1]
            entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / math.log(len(p)))
            out.append({**meta, "predicted_class": self.classes[int(order[0])],
                        "probabilities": {c: float(v) for c, v in zip(self.classes, p)},
                        "confidence": float(p[order[0]]), "margin": float(p[order[0]] - p[order[1]]),
                        "normalised_entropy": entropy,
                        "uncertainty": "high" if (p[order[0]] < 0.5 or entropy > 0.75) else "moderate" if p[order[0]] < 0.75 else "low",
                        "task": self.manifest["task"], "model_version": self.manifest["model_version"]})
        return out
