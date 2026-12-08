"""Four-class Nucleus severity model (Control / Mild / Moderate / Severe) trained on the synthetic damage benchmark.

Inference: a fine-tuned ConvNeXt / EfficientNet / ViT (timm) or a frozen DINOv2 embedding [+ nuclear morphometrics] with a
logistic-regression head, averaged over 4 dihedral views; exported by scripts/nucleus_sev3_export.py.

Evidence status: trained and cross-validated on mechanism-based synthetic damage applied to real DAPI micrographs
(reports/NUCLEUS_SEV3_*.md). It is NOT validated against expert grades on real damaged tissue.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLASSES = ("Control", "Mild", "Moderate", "Severe")
MORPH_KEYS = ["spacing_index", "spacing_cv", "gap_fraction", "area_cv", "irregular_fraction", "condensed_fraction",
              "fragment_ratio", "foreground_fraction", "focus_score", "density_scalefree", "area_q10_rel",
              "area_q90_rel", "small_fraction", "large_fraction", "inten_cv", "inten_q90_rel", "bright_small_fraction",
              "ecc_mean", "nn_q90_rel"]
_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def morph_features(plane: np.ndarray, rules) -> tuple[dict[str, Any], Any]:
    """Nuclear morphometrics (identical to scripts/nucleus_sev3_features.py). `rules` = the severity_rules module."""
    from scipy.spatial import cKDTree
    from skimage.measure import regionprops
    seg = rules.segment(plane)
    f = rules.measure(seg, None)
    f["focus_score"] = rules.focus_score(plane)
    props = [p for p in regionprops(seg.labels, intensity_image=plane) if p.area >= 8]
    h, w = plane.shape
    if len(props) >= 3:
        areas = np.array([p.area for p in props], float)
        inten = np.array([p.intensity_mean for p in props], float)
        ecc = np.array([p.eccentricity for p in props], float)
        cents = np.array([p.centroid for p in props], float)
        med_a = float(np.median(areas))
        nn = cKDTree(cents).query(cents, k=2)[0][:, 1]
        f.update({
            "density_scalefree": len(props) * med_a / (h * w),
            "area_q10_rel": float(np.percentile(areas, 10) / med_a),
            "area_q90_rel": float(np.percentile(areas, 90) / med_a),
            "small_fraction": float((areas < 0.35 * med_a).mean()),
            "large_fraction": float((areas > 1.8 * med_a).mean()),
            "inten_cv": float(np.std(inten) / max(np.mean(inten), 1e-6)),
            "inten_q90_rel": float(np.percentile(inten, 90) / max(np.median(inten), 1e-6)),
            "bright_small_fraction": float(((areas < 0.6 * med_a) & (inten > 1.25 * np.median(inten))).mean()),
            "ecc_mean": float(ecc.mean()),
            "nn_q90_rel": float(np.percentile(nn, 90) / max(np.median(nn), 1e-6)),
            "signal_mean": float(plane.mean()), "signal_p99": float(np.percentile(plane, 99)),
        })
    return f, seg


class SeverityAI:
    """Loads an exported bundle: model_kind 'timm_finetuned' (fine-tuned CNN/ViT, CE or CORN head) or
    'frozen_foundation_embedding_logreg' (DINOv2 features [+ morphometrics] -> logistic regression)."""

    def __init__(self, bundle: Path, rules):
        import torch
        self.bundle = Path(bundle)
        self.manifest = json.loads((self.bundle / "model_manifest.json").read_text(encoding="utf-8"))
        self.rules = rules
        self.torch = torch
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
        self.size = int(self.manifest["input_size"])
        self.kind = self.manifest["model_kind"]
        if self.kind == "timm_finetuned":
            import timm
            ck = torch.load(self.bundle / "model.pt", map_location="cpu", weights_only=False)
            self.head = ck["head"]
            kw = {"img_size": ck["size"]} if "vit" in ck["timm_name"] else {}
            self.net = timm.create_model(ck["timm_name"], pretrained=False,
                                         num_classes=3 if self.head == "corn" else 4, **kw)
            self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
            self.net.eval()
        else:
            import joblib
            from transformers import AutoModel
            self.clf = joblib.load(self.bundle / "classifier.joblib")
            self.use_morph = "morph" in self.manifest["feature_set"].split("+")
            self.morph_fill = np.array(self.manifest.get("morph_fill") or [0.0] * len(MORPH_KEYS), float)
            self.backbone = AutoModel.from_pretrained(self.bundle / "backbone").eval()

    def _views(self, img: Image.Image) -> np.ndarray:
        x = np.asarray(img.convert("RGB").resize((self.size, self.size), Image.BICUBIC), np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        v = np.ascontiguousarray(np.concatenate([x, np.rot90(x, 1, (2, 3)), x[..., ::-1], x[:, :, ::-1]]))
        return (v - _MEAN) / _STD

    def _finetuned_probs(self, img: Image.Image) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            logits = self.net(torch.from_numpy(self._views(img))).float()
            if self.head == "ce":
                p = logits.softmax(1)
            else:
                c = torch.cumprod(torch.sigmoid(logits), 1)
                p = torch.stack([1 - c[:, 0], c[:, 0] - c[:, 1], c[:, 1] - c[:, 2], c[:, 2]], 1).clamp(min=0)
        p = p.mean(0).numpy()
        return p / p.sum()

    def _embed(self, img: Image.Image) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            h = self.backbone(pixel_values=torch.from_numpy(self._views(img))).last_hidden_state.float().numpy()
        return np.concatenate([h[:, 0], h[:, 1:].mean(1)], 1).mean(0)

    def predict(self, img: Image.Image) -> dict[str, Any]:
        plane = np.asarray(img.convert("RGB"), np.float32)[..., 2] / 255.0
        feats, seg = morph_features(plane, self.rules)
        if self.kind == "timm_finetuned":
            p = self._finetuned_probs(img)
        else:
            x = self._embed(img)
            if self.use_morph:
                m = np.array([feats.get(k, np.nan) for k in MORPH_KEYS], float)
                x = np.concatenate([x, np.where(np.isfinite(m), m, self.morph_fill)])
            p = self.clf.predict_proba(x[None])[0]
        k = int(p.argmax())
        ranked = np.sort(p)[::-1]
        return {"predicted_class": CLASSES[k], "probabilities": dict(zip(CLASSES, [round(float(v), 4) for v in p])),
                "confidence": round(float(p[k]), 4), "margin": round(float(ranked[0] - ranked[1]), 4),
                "expected_grade": round(float((p * np.arange(4)).sum()), 3),
                "measured_features": {k2: round(float(v), 4) for k2, v in feats.items()
                                      if isinstance(v, (int, float, np.floating))},
                "_seg": seg}
