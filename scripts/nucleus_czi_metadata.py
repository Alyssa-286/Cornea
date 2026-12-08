"""Extract acquisition metadata from the original Zeiss CZI files of the Nucleus H1 series.

The JPG exports carry no physical scale, acquisition time or zoom. The CZI originals in
``datasets/my ref/Deeksha Naik/`` do: this script reads the embedded XML metadata segment (no extra
dependency) and links every CZI to its Nucleus JPG export via ``DeekshaNaik_H1_JPG/file_list.txt``.

Output: ``datasets/Nucleus/manifests/nucleus_czi_metadata.csv`` (read-only inputs; nothing else is touched).

Why it matters (see reports/NUCLEUS_DATASET_AUDIT.md):
* acquisition timestamps show whether files come from one imaging session (pseudo-replicates of few corneas);
* the zoom factor and pixel size show that images with the same nominal objective (e.g. "63X") are not at
  the same physical scale, so nuclear size in pixels is not comparable without resampling.

Usage:  python scripts/nucleus_czi_metadata.py
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CZI_DIR = ROOT / "datasets" / "my ref" / "Deeksha Naik"
FILE_LIST = ROOT / "datasets" / "my ref" / "DeekshaNaik_H1_JPG" / "file_list.txt"
MANIFEST = ROOT / "datasets" / "Nucleus" / "manifests" / "nucleus_image_manifest.csv"
OUT = ROOT / "datasets" / "Nucleus" / "manifests" / "nucleus_czi_metadata.csv"

FIELDS = ["czi_file", "czi_sha256", "nucleus_jpg", "image_id", "leakage_group", "acquisition_datetime",
          "acquisition_session", "nominal_objective_magnification", "zoom", "pixel_size_um_x", "pixel_size_um_y",
          "size_x", "size_y", "size_z", "size_c", "is_mip_czi", "operator_account"]


def _get(seg: bytes, pattern: bytes) -> str:
    m = re.search(pattern, seg, re.S)
    return m.group(1).decode("utf-8", errors="ignore").strip() if m else ""


def parse_czi(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    i = data.find(b"ZISRAWMETADATA")
    if i < 0:
        raise ValueError(f"{path.name}: no ZISRAWMETADATA segment")
    seg = data[i:i + 4_000_000]
    px = _get(seg, rb'<Distance Id="X">\s*<Value>([^<]*)')
    py = _get(seg, rb'<Distance Id="Y">\s*<Value>([^<]*)')
    dt = _get(seg, rb"<CreationDate>([^<]*)") or _get(seg, rb"<AcquisitionDateAndTime>([^<]*)")
    zoom = _get(seg, rb"<ZoomX>([^<]*)")
    return {
        "czi_file": path.name,
        "czi_sha256": hashlib.sha256(data).hexdigest(),
        "acquisition_datetime": dt,
        "acquisition_session": dt[:10] if dt else "",
        "nominal_objective_magnification": _get(seg, rb"<NominalMagnification>([^<]*)"),
        "zoom": f"{float(zoom):.3g}" if zoom else "",
        "pixel_size_um_x": f"{float(px) * 1e6:.4f}" if px else "",
        "pixel_size_um_y": f"{float(py) * 1e6:.4f}" if py else "",
        "size_x": _get(seg, rb"<SizeX>(\d+)"),
        "size_y": _get(seg, rb"<SizeY>(\d+)"),
        "size_z": _get(seg, rb"<SizeZ>(\d+)") or "1",
        "size_c": _get(seg, rb"<SizeC>(\d+)"),
        "is_mip_czi": str("Maximum intensity projection" in path.name),
        "operator_account": _get(seg, rb"<UserName>([^<]*)"),
    }


def czi_to_jpg() -> dict[str, str]:
    out = {}
    for line in FILE_LIST.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(.+?\.czi)\s*->\s*(Nuc_\S+\.jpg)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main() -> int:
    if not CZI_DIR.is_dir():
        print(f"CZI folder not found: {CZI_DIR}", file=sys.stderr)
        return 1
    mapping = czi_to_jpg()
    manifest = {}
    with MANIFEST.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["scope"] == "primary" and "/deekshaakka/" in r["relative_path"]:
                manifest[r["filename"]] = r
    rows = []
    for p in sorted(CZI_DIR.glob("*.czi")):
        row = parse_czi(p)
        jpg = mapping.get(p.name, "")
        m = manifest.get(jpg, {})
        row.update(nucleus_jpg=jpg, image_id=m.get("parent_image_id") or m.get("image_id", ""),
                   leakage_group=m.get("leakage_group", ""))
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    sessions = sorted({r["acquisition_session"] for r in rows})
    times = sorted(r["acquisition_datetime"] for r in rows if r["acquisition_datetime"])
    print(f"{len(rows)} CZI files -> {OUT.relative_to(ROOT)}")
    print(f"sessions: {sessions}; first {times[0] if times else '?'}, last {times[-1] if times else '?'}")
    by_mag: dict[str, set[str]] = {}
    for r in rows:
        by_mag.setdefault(r["nominal_objective_magnification"], set()).add(r["pixel_size_um_x"])
    for mag, sizes in sorted(by_mag.items(), key=lambda kv: float(kv[0] or 0)):
        print(f"  objective {mag}X: pixel sizes (um) {sorted(sizes, key=float)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
