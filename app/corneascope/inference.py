"""Group-model inference through the official exported bundle and its own predict.py.

The bundle is never rebuilt or retrained here. Its predict.py (handcrafted features + frozen
DINOv2 embedding + pickled linear SVM) is imported and called unchanged.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

from . import GROUP_CLASSES, NOT_SEVERITY_NOTICE, SEVERITY_CLASSES
from .artifacts import read_json, sha256_file, verify_sha256sums
from .config import Settings

SUPPORTED_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp", ".webp")
REQUIRED_MODULES = {"numpy": "numpy", "scikit-learn": "sklearn", "scipy": "scipy", "Pillow": "PIL", "torch": "torch", "transformers": "transformers", "safetensors": "safetensors"}
OUTPUT_FIELDS = ("input_file", "predicted_source_group", *[f"probability_{c}" for c in GROUP_CLASSES],
                 "model_id", "prediction_target", "notice", "probability_note", "predicted_utc")
PROBABILITY_NOTE = "Model probability estimates from an SVM with internal Platt scaling; not calibrated or clinically validated."


class BundleError(RuntimeError):
    """Raised with a user-facing explanation when the exported model cannot be used."""


@dataclass(frozen=True)
class BundleInfo:
    directory: Path
    origin: str  # "extracted copy" or "verified extraction of export ZIP"
    manifest: dict[str, Any]
    class_map: dict[str, Any]
    preprocessing: dict[str, Any]

    @property
    def model_id(self) -> str:
        ck = self.manifest.get("checkpoint", {})
        rev = ck.get("revision", "")[:12] if isinstance(ck, dict) else ""
        return f"{self.manifest['selected_model']} (model sha256 {self.manifest['model_sha256'][:12]}; {ck.get('model_id', 'no backbone') if isinstance(ck, dict) else 'no backbone'}@{rev})"

    @property
    def classes(self) -> list[str]:
        mapping = self.class_map["classes"]
        return [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]


def _is_bundle(path: Path) -> bool:
    return all((path / name).is_file() for name in ("model_manifest.json", "predict.py", "class_map.json", "preprocessing.json"))


def _safe_extract(zip_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise BundleError("The export ZIP failed its CRC check.")
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.filename.startswith(("/", "\\")) or ".." in parts or ":" in member.filename:
                raise BundleError(f"Unsafe path in export ZIP: {member.filename}")
        archive.extractall(destination)
    candidates = [p for p in destination.iterdir() if p.is_dir() and _is_bundle(p)]
    if not candidates:
        raise BundleError("The export ZIP does not contain a recognisable model bundle.")
    return candidates[0]


def locate_bundle(settings: Settings) -> BundleInfo:
    """Find the exported bundle: an existing extracted copy, else a checksum-verified extraction of the ZIP."""
    for directory in settings.bundle_dirs:
        if _is_bundle(directory):
            return _bundle_info(directory, "extracted copy")
    zip_path = settings.export_zip
    if not zip_path.is_file():
        raise BundleError(f"No exported model found. Expected an extracted bundle or {settings.rel(zip_path)}.")
    record = zip_path.with_name(zip_path.name + ".sha256")
    actual = sha256_file(zip_path)
    if record.is_file() and record.read_text(encoding="utf-8").split()[0] != actual:
        raise BundleError("The export ZIP does not match its recorded SHA-256; refusing to load it.")
    destination = settings.model_cache_dir / actual[:16]
    existing = [p for p in destination.iterdir() if p.is_dir() and _is_bundle(p)] if destination.is_dir() else []
    directory = existing[0] if existing else _safe_extract(zip_path, destination)
    return _bundle_info(directory, "verified extraction of export ZIP")


def _bundle_info(directory: Path, origin: str) -> BundleInfo:
    manifest = read_json(directory / "model_manifest.json")
    class_map = read_json(directory / "class_map.json")
    preprocessing = read_json(directory / "preprocessing.json")
    info = BundleInfo(directory, origin, manifest, class_map, preprocessing)
    validate_group_bundle(info)
    return info


def validate_group_bundle(info: BundleInfo) -> None:
    """Refuse any bundle that is not the three-group source-group model."""
    classes = set(info.class_map.get("classes", {}))
    if classes != set(GROUP_CLASSES):
        raise BundleError(f"Bundle class map {sorted(classes)} is not the h7/hm7/m7 source-group task.")
    if classes & set(SEVERITY_CLASSES):
        raise BundleError("Bundle declares severity classes; it cannot be used as the source-group model.")
    if "source-group" not in info.manifest.get("task", "") and "source group" not in info.manifest.get("task", ""):
        raise BundleError(f"Unexpected bundle task: {info.manifest.get('task')!r}")
    model_file = info.directory / info.manifest["model_file"]
    if not model_file.is_file():
        raise BundleError(f"Model file missing from bundle: {info.manifest['model_file']}")
    if "dinov2" in info.preprocessing:
        checkpoint = info.directory / info.preprocessing["dinov2"]["checkpoint_dir"]
        if not (checkpoint / "model.safetensors").is_file() or not (checkpoint / "config.json").is_file():
            raise BundleError(f"DINOv2 checkpoint missing from bundle: {info.preprocessing['dinov2']['checkpoint_dir']}. Downloads are disabled; restore the exported bundle.")


def bundle_integrity(info: BundleInfo) -> dict[str, Any]:
    result = verify_sha256sums(info.directory)
    result["model_sha256_matches_manifest"] = sha256_file(info.directory / info.manifest["model_file"]) == info.manifest["model_sha256"]
    return result


def dependency_report(bundle_dir: Path | None = None) -> list[dict[str, str]]:
    """Installed vs bundle-pinned versions; never installs or upgrades anything."""
    pins = {}
    if bundle_dir and (bundle_dir / "requirements.txt").is_file():
        for line in (bundle_dir / "requirements.txt").read_text(encoding="utf-8").splitlines():
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                pins[name.strip()] = version.strip()
    rows = []
    for dist, module in REQUIRED_MODULES.items():
        try:
            installed = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            installed = ""
        pinned = pins.get(dist, "")
        state = "missing" if not installed else ("ok" if not pinned or installed.split("+")[0] == pinned else "version differs")
        rows.append({"package": dist, "installed": installed or "not installed", "bundle_pin": pinned or "-", "status": state})
    return rows


def inspect_image(data: bytes, name: str) -> dict[str, Any]:
    """Validate an uploaded file is a decodable supported image and return basic metadata."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type {suffix or '(none)'}; supported: {', '.join(SUPPORTED_SUFFIXES)}")
    try:
        with Image.open(io.BytesIO(data)) as image:
            meta = {"format": image.format, "width": image.width, "height": image.height, "mode": image.mode,
                    "frames": int(getattr(image, "n_frames", 1)), "bytes": len(data)}
            image.seek(0)
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not decode {name}: {exc}") from exc
    return meta


class GroupPredictor:
    """Loads the bundle's predict.py once (model + DINOv2 checkpoint) and reuses it."""

    def __init__(self, info: BundleInfo):
        missing = [r["package"] for r in dependency_report(info.directory) if r["status"] == "missing"]
        if missing:
            raise BundleError(f"Missing Python packages for the exported model: {', '.join(missing)}. Install requirements-ui.txt into the app venv.")
        self.info = info
        module_name = "corneascope_bundle_predict"
        spec = importlib.util.spec_from_file_location(module_name, info.directory / "predict.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        self._module = module
        try:
            self._module._load(info.directory)  # loads + hash-checks the model and DINOv2 checkpoint (local files only)
        except Exception as exc:
            raise BundleError(f"The exported model could not be loaded: {type(exc).__name__}: {exc}") from exc

    def predict_paths(self, paths: list[Path]) -> list[dict[str, Any]]:
        rows = self._module.predict_files(self.info.directory, [Path(p) for p in paths])
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        out = []
        for row in rows:
            label = row["predicted_source_group"]
            if label not in GROUP_CLASSES:
                raise BundleError(f"Model returned an unexpected label {label!r}")
            out.append({
                "input_file": row["input_file"], "predicted_source_group": label,
                **{f"probability_{c}": float(row[f"probability_{c}"]) for c in GROUP_CLASSES},
                "model_id": self.info.model_id,
                "prediction_target": "experimental source group h7 / hm7 / m7 (PAMR, 7-day hypothermia series)",
                "notice": NOT_SEVERITY_NOTICE, "probability_note": PROBABILITY_NOTE, "predicted_utc": stamp,
            })
        return out

    def predict_uploads(self, files: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
        """Write uploads to a private temp dir (local only), predict, and delete the copies."""
        with tempfile.TemporaryDirectory(prefix="corneascope_") as tmp:
            paths = []
            for index, (name, data) in enumerate(files):
                safe = f"{index:04d}_{Path(name).name}"
                target = Path(tmp) / safe
                target.write_bytes(data)
                paths.append(target)
            rows = self.predict_paths(paths)
        for row, (name, _) in zip(rows, files):
            row["input_file"] = Path(name).name
        return rows


def collect_directory(directory: Path, limit: int) -> tuple[list[Path], int]:
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Directory not found.")
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    return files[:limit], len(files)


def rows_to_json(rows: list[dict[str, Any]]) -> str:
    return json.dumps({"notice": NOT_SEVERITY_NOTICE, "predictions": rows}, indent=2)
