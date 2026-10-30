"""Read-only access to audited images (inside the ZIP, never extracted) and workspace rasters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from .artifacts import read_csv
from .config import Settings, ensure_project_src_on_path

RASTER_FORMATS = {"JPEG", "PNG", "GIF", "TIFF", "BMP", "WEBP"}


@dataclass(frozen=True)
class ImageRecord:
    sample_id: str
    source: str  # "archive" or "workspace"
    relative_path: str
    filename: str
    sha256: str
    recorded_marker: str
    recorded_group: str
    duplicate_group: str
    width: str
    height: str
    image_format: str
    outer_member: str = ""
    nested_member: str = ""

    @property
    def label(self) -> str:
        return f"{self.filename}  ·  {self.sample_id}"


def archive_records(settings: Settings) -> list[ImageRecord]:
    rows = read_csv(settings.images_manifest)
    return [ImageRecord(r["image_id"], "archive", r["relative_path"], PurePosixPath(r["relative_path"]).name, r["sha256"],
                        r.get("marker", ""), r.get("source_group", ""), r.get("duplicate_group", ""), r.get("width", ""),
                        r.get("height", ""), r.get("format", ""), r.get("outer_member", ""), r.get("nested_member", ""))
            for r in rows]


def workspace_records(settings: Settings) -> list[ImageRecord]:
    rows = read_csv(settings.workspace_manifest)
    out = []
    for r in rows:
        if r.get("format", "").upper() not in RASTER_FORMATS:
            continue
        path = settings.workspace_root / r["relative_path"]
        if not path.is_file():
            continue
        first = PurePosixPath(r["relative_path"]).parts[0] if r["relative_path"] else ""
        out.append(ImageRecord(r["image_id"], "workspace", r["relative_path"], PurePosixPath(r["relative_path"]).name, r["sha256"],
                               "", first, r.get("duplicate_group", ""), r.get("width", ""), r.get("height", ""), r.get("format", "")))
    return out


def open_record(settings: Settings, record: ImageRecord) -> Image.Image:
    """First frame as RGB, exactly as the training pipeline reads it."""
    if record.source == "archive":
        ensure_project_src_on_path(settings)
        from cornea_ml.data import open_image_record
        return open_image_record(settings.archive, {"outer_member": record.outer_member, "nested_member": record.nested_member})
    with Image.open(settings.workspace_root / record.relative_path) as image:
        image.seek(0)
        return image.convert("RGB").copy()


def thumbnail(image: Image.Image, size: int = 256) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((size, size), Image.Resampling.LANCZOS)
    return copy
