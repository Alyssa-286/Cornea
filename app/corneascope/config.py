"""Resolve every artifact path from app/corneascope.toml and the project root."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = APP_DIR / "corneascope.toml"


@dataclass(frozen=True)
class Settings:
    project_root: Path
    campaign_dir: Path
    export_zip: Path
    bundle_dirs: tuple[Path, ...]
    audit_json: Path
    contact_sheet: Path
    images_manifest: Path
    workspace_manifest: Path
    severity_template: Path
    severity_blocker: Path
    app_data_dir: Path
    severity_model_globs: tuple[str, ...]
    archive: Path
    workspace_root: Path = Path(".")
    max_batch_images: int = 500
    max_upload_mb: int = 50
    extra: dict = field(default_factory=dict)

    @property
    def annotations_dir(self) -> Path:
        return self.app_data_dir / "annotations"

    @property
    def model_cache_dir(self) -> Path:
        return self.app_data_dir / "model_cache"

    def rel(self, path: Path) -> str:
        """Project-relative display path (avoids exposing absolute local paths)."""
        try:
            return Path(path).resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return Path(path).name


def _project_config_value(root: Path, key: str, default: str) -> str:
    config = root / "configs" / "cornea.yaml"
    if config.exists():
        for line in config.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(f"{key}:"):
                return stripped.split(":", 1)[1].strip()
    return default


def _archive_from_project_config(root: Path) -> Path:
    return root / _project_config_value(root, "archive", "datasets/archive/drive-download-20261026T090122Z-1-001.zip")


def load_settings(config_path: Path | None = None, project_root: Path | None = None) -> Settings:
    config_path = Path(config_path or os.environ.get("CORNEASCOPE_CONFIG", DEFAULT_CONFIG))
    data = tomllib.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    root = Path(project_root or os.environ.get("CORNEASCOPE_PROJECT_ROOT", APP_DIR.parent)).resolve()
    paths = data.get("paths", {})
    limits = data.get("limits", {})

    def p(key: str, default: str) -> Path:
        return (root / paths.get(key, default)).resolve()

    return Settings(
        project_root=root,
        campaign_dir=p("campaign_dir", "reports/hpc/cornea_hpc_20261026T104146Z_e78cb0"),
        export_zip=p("export_zip", "exports/cornea_hpc_pilot_export.zip"),
        bundle_dirs=tuple((root / d).resolve() for d in paths.get("bundle_dirs", ["exports/_verify_extract/cornea_hpc_pilot_export"])),
        audit_json=p("audit_json", "reports/data_audit.json"),
        contact_sheet=p("contact_sheet", "reports/contact_sheet.jpg"),
        images_manifest=p("images_manifest", "manifests/images.csv"),
        workspace_manifest=p("workspace_manifest", "manifests/workspace_image_inventory.csv"),
        severity_template=p("severity_template", "manifests/severity_labels_template.csv"),
        severity_blocker=p("severity_blocker", "reports/severity_training_blocker.json"),
        app_data_dir=p("app_data_dir", "app_data"),
        severity_model_globs=tuple(paths.get("severity_model_globs", ["runs/severity_*"])),
        archive=_archive_from_project_config(root),
        workspace_root=(root / _project_config_value(root, "workspace_root", "datasets")).resolve(),
        max_batch_images=int(limits.get("max_batch_images", 500)),
        max_upload_mb=int(limits.get("max_upload_mb", 50)),
    )


def ensure_project_src_on_path(settings: Settings) -> None:
    """Make the project's own cornea_ml package importable (used for archive reading and validation)."""
    src = str(settings.project_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
