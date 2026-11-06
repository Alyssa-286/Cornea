"""Reproducible Nucleus dataset inventory and duplicate audit.

Sources (Nucleus only; PAMR / ZO-1 / other markers are never read):
  * datasets/Nucleus/**                         primary workspace images
  * archive ZIP  Nucleus/Control/40x/Control 40X.zip  (nested ZIP; materialised read-only into
    datasets/Nucleus/Control/40x/ with SHA-256 verification so the gallery and pipeline can use it)
  * datasets/my ref/DeekshaNaik_H1_JPG/Nucleus/*  alternate exports of the H1 CZI files
    (reference only; related to the primary H1 images; never used for modelling)

Condition labels come from the documented experiment folders (and the experiment slide deck); they are
experimental conditions, never severity grades. Filenames are parsed only for magnification / MIP
provenance, never for class labels.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ARCHIVE, DATASETS, NUCLEUS_ROOT
from .imaging import SUPPORTED_SUFFIXES, display_stretch, image_info, nucleus_plane, open_image, quality_checks, resize_plane

GENERATED_DIRS = {"annotations", "manifests", "splits", "augmented", "reports", "previews"}
CONTROL_MEMBER = "Nucleus/Control/40x/Control 40X.zip"
CONTROL_TARGET = NUCLEUS_ROOT / "Control" / "40x"
ALT_EXPORT_DIR = DATASETS / "my ref" / "DeekshaNaik_H1_JPG" / "Nucleus"
H1_FILE_LIST = DATASETS / "my ref" / "DeekshaNaik_H1_JPG" / "file_list.txt"
PHASH_NEAR = 8          # Hamming distance (64-bit DCT hash) for "suspected near duplicate"
CORR_NEAR = 0.92        # max dihedral normalised correlation at 64 px for "suspected near duplicate"

MANIFEST_FIELDS = [
    "image_id", "filename", "relative_path", "scope", "sha256", "file_size_bytes", "format", "mode", "width", "height",
    "channels", "bit_depth", "frames", "magnification", "is_mip", "mip_provenance", "condition", "condition_detail",
    "condition_source", "acquisition_group", "specimen_id", "field_id", "source_file", "exact_duplicate_group",
    "near_duplicate_group", "leakage_group", "duplicate_role", "parent_image_id", "relation", "standard_export",
    "model_eligible", "exclusion_reason", "severity_label", "label_source", "phash", "mean", "std", "p99",
    "saturated_fraction", "laplacian_variance", "quality_issues",
]


# --------------------------------------------------------------------------- helpers
def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def phash_plane(plane: np.ndarray) -> str:
    """64-bit DCT perceptual hash of the DAPI plane."""
    pixels = resize_plane(plane, 32).astype(np.float64)
    idx = np.arange(32, dtype=np.float64)
    freq = np.arange(8, dtype=np.float64)[:, None]
    basis = np.cos((np.pi / 32.0) * (idx[None, :] + 0.5) * freq)
    low = (basis @ pixels @ basis.T)[:8, :8]
    bits = (low > np.median(low.reshape(-1)[1:])).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def dihedral(a: np.ndarray) -> list[np.ndarray]:
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out.extend([r, np.fliplr(r)])
    return out


def max_dihedral_correlation(a: np.ndarray, b: np.ndarray) -> float:
    def z(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64) - x.mean()
        return x / max(np.linalg.norm(x), 1e-12)
    zb = z(b)
    return float(max(np.sum(z(t) * zb) for t in dihedral(a)))


def parse_magnification(text: str) -> str:
    m = re.search(r"(?<![0-9])(10|20|40|43|63)\s*[xX](?![a-wyzA-WYZ])", text)
    return f"{m.group(1)}X" if m else ""


def condition_for(rel: str) -> tuple[str, str, str]:
    """(condition, detail, source) from documented experiment folders — never from filenames."""
    parts = [p.lower() for p in PurePosixPath(rel).parts]
    joined = "/".join(parts)
    if not joined.startswith("nucleus/"):
        return "", "", ""
    if parts[1] == "control":
        return "Control", "untreated control cornea", "folder Nucleus/Control (archive) + slide deck 'Control cornea'"
    if parts[1] == "hypo":
        return "Hypo", "hypothermia alone, 7 days", "folder Nucleus/Hypo/MT 7 + slide deck Experiment-5"
    if parts[1] == "hypo+met":
        dose = "5 mM" if "5mm" in joined.replace(" ", "") and "2.5" not in joined else "2.5 mM"
        return "Hypo+Met", f"hypothermia + {dose} metformin, 7 days", "folder Nucleus/Hypo+Met + slide deck Experiment-5"
    if parts[1] == "met":
        dose = "5 mM" if parts[2].startswith("5 ") else "2.5 mM"
        return "Met", f"{dose} metformin alone, 7 days", "folder Nucleus/MET (folder name only; not in slide deck)"
    if parts[1] == "deekshaakka":
        return "H1 (undocumented)", "prefix 'H1'; experimental condition not documented (archive has an empty 'Nucleus/1day hypothermia' folder; unconfirmed)", "none"
    return "", "", ""


def acquisition_group_for(rel: str) -> str:
    """Finest documented acquisition unit. Specimen (cornea) IDs are not recorded anywhere."""
    p = PurePosixPath(rel)
    parts = list(p.parts)
    if len(parts) > 1 and parts[1].lower() == "deekshaakka":
        return "H1_deekshaakka_session"
    # condition folder + sub-folder (e.g. 'Hypo+Met/Hypo +2.5mM MT 7 D 2'); magnification folders ignored
    keep = [x for x in parts[1:-1] if not re.fullmatch(r"\d+x", x.lower()) and not x.lower().endswith(".zip!")]
    return "/".join(keep) or parts[1]


def h1_source_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if H1_FILE_LIST.is_file():
        for line in H1_FILE_LIST.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"(.+?\.czi)\s+->\s+(Nuc_\S+\.jpg)\s*/\s*\S+\s*\((.+)\)", line.strip())
            if m:
                mapping[m.group(2)] = f"{m.group(1)} ({m.group(3)})"
    return mapping


# --------------------------------------------------------------------------- control materialisation
def materialise_controls(archive: Path = ARCHIVE, target: Path = CONTROL_TARGET) -> list[dict[str, str]]:
    """Copy the 11 Nucleus control images out of the nested archive ZIP (idempotent, hash-verified).

    The archive itself is never modified. Existing files are never overwritten with different content.
    """
    records = []
    if not archive.is_file():
        return records
    with zipfile.ZipFile(archive) as outer:
        nested_blob = outer.read(CONTROL_MEMBER)
    with zipfile.ZipFile(io.BytesIO(nested_blob)) as nested:
        for info in nested.infolist():
            name = PurePosixPath(info.filename).name
            if info.is_dir() or Path(name).suffix.lower() not in SUPPORTED_SUFFIXES or ".." in info.filename:
                continue
            blob = nested.read(info)
            digest = sha256_bytes(blob)
            out = target / name
            if out.exists():
                if sha256_file(out) != digest:
                    raise RuntimeError(f"{out} exists with different content; refusing to overwrite")
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(blob)
            records.append({"file": out.relative_to(DATASETS).as_posix(), "sha256": digest,
                            "archive_member": f"{CONTROL_MEMBER}!/{info.filename}"})
    return records


# --------------------------------------------------------------------------- inventory
def _iter_sources() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for path in sorted(NUCLEUS_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        rel_parts = path.relative_to(NUCLEUS_ROOT).parts
        if rel_parts and rel_parts[0] in GENERATED_DIRS:
            continue
        found.append((path, "primary"))
    if ALT_EXPORT_DIR.is_dir():
        for path in sorted(ALT_EXPORT_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                found.append((path, "alternate_export_reference"))
    return found


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_inventory(control_records: list[dict[str, str]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    control_map = {r["file"]: r["archive_member"] for r in (control_records or [])}
    h1_map = h1_source_map()
    rows: list[dict[str, Any]] = []
    small: dict[str, np.ndarray] = {}
    for path, scope in _iter_sources():
        rel = path.relative_to(DATASETS).as_posix()
        blob = path.read_bytes()
        im = open_image(blob)
        info = image_info(im)
        plane = nucleus_plane(im)
        quality = quality_checks(plane)
        name = path.name
        condition, detail, csource = condition_for(rel) if scope == "primary" else ("", "", "")
        is_mip = "_mip" in name.lower() or "maximum intensity projection" in name.lower()
        mip_prov = ""
        if scope == "primary" and "deekshaakka" in rel:
            src = h1_map.get(name, "")
            mip_prov = ("Zeiss MIP CZI (1 plane)" if is_mip else "max projection of z-stack by exporter") if src else ""
        else:
            src = control_map.get(rel, "")
        standard = info.width == 1024 and info.height == 1024 and info.mode == "RGB" and info.format == "JPEG"
        row = {
            "image_id": hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16], "filename": name, "relative_path": rel,
            "scope": scope, "sha256": sha256_bytes(blob), "file_size_bytes": len(blob), "format": info.format,
            "mode": info.mode, "width": info.width, "height": info.height, "channels": info.channels,
            "bit_depth": info.bit_depth, "frames": info.frames,
            "magnification": parse_magnification(name) or parse_magnification(rel), "is_mip": is_mip,
            "mip_provenance": mip_prov, "condition": condition, "condition_detail": detail, "condition_source": csource,
            "acquisition_group": acquisition_group_for(rel) if scope == "primary" else "alternate_export_reference",
            "specimen_id": "", "field_id": "", "source_file": src, "standard_export": standard,
            "severity_label": "", "label_source": "none (no expert severity annotation exists)",
            "phash": phash_plane(plane),
        }
        if scope == "primary" and "deekshaakka" in rel:
            m = re.match(r"Nuc_H1_(.+?)(?:_MIP)?\.jpg$", name, re.I)
            row["field_id"] = f"H1_{m.group(1)}" if m else ""
        row.update({k: quality[k] for k in ("mean", "std", "p99", "saturated_fraction", "laplacian_variance", "quality_issues")})
        rows.append(row)
        small[row["image_id"]] = resize_plane(plane, 64)

    # ---- duplicate analysis
    n = len(rows)
    exact: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        exact[r["sha256"]].append(i)
    pair_rows: list[dict[str, Any]] = []
    uf_near = _UnionFind(n)
    for members in exact.values():
        for j in members[1:]:
            uf_near.union(members[0], j)
    reps = [m[0] for m in exact.values()]
    for a_i, a in enumerate(reps):
        for b in reps[a_i + 1:]:
            ra, rb = rows[a], rows[b]
            hd = hamming(ra["phash"], rb["phash"])
            corr = max_dihedral_correlation(small[ra["image_id"]], small[rb["image_id"]])
            if hd <= PHASH_NEAR or corr >= CORR_NEAR:
                uf_near.union(a, b)
                pair_rows.append({"image_a": ra["relative_path"], "image_b": rb["relative_path"], "relation": "near_duplicate_suspected",
                                  "sha256_equal": False, "phash_hamming": hd, "max_dihedral_corr_64px": round(corr, 4)})
    for members in exact.values():
        for j in members[1:]:
            a, b = rows[members[0]], rows[j]
            pair_rows.append({"image_a": a["relative_path"], "image_b": b["relative_path"], "relation": "exact_duplicate",
                              "sha256_equal": True, "phash_hamming": 0, "max_dihedral_corr_64px": 1.0})

    exact_id = {sha: f"exact-{sha[:10]}" for sha, m in exact.items() if len(m) > 1}
    near_groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        near_groups[uf_near.find(i)].append(i)
    for root, members in near_groups.items():
        gid = f"grp-{rows[root]['sha256'][:10]}"
        multi_unique = len({rows[m]["sha256"] for m in members}) > 1
        for m in members:
            rows[m]["leakage_group"] = gid
            rows[m]["near_duplicate_group"] = gid if multi_unique else ""
            rows[m]["exact_duplicate_group"] = exact_id.get(rows[m]["sha256"], "")

    # representative = primary scope first, non-MIP name first, then path order
    def rep_key(i: int) -> tuple:
        r = rows[i]
        return (r["scope"] != "primary", bool(r["is_mip"]), r["relative_path"])
    for sha, members in exact.items():
        ordered = sorted(members, key=rep_key)
        rows[ordered[0]]["duplicate_role"] = "representative"
        rows[ordered[0]]["parent_image_id"] = ""
        for m in ordered[1:]:
            rows[m]["duplicate_role"] = "exact_duplicate_copy"
            rows[m]["parent_image_id"] = rows[ordered[0]]["image_id"]

    # alternate exports: relate to the primary H1 image of the same CZI field
    primary_h1 = {r["field_id"].lower(): r for r in rows if r["scope"] == "primary" and r["field_id"] and r["duplicate_role"] == "representative"}
    for r in rows:
        r["relation"] = ""
        if r["scope"] == "alternate_export_reference":
            m = re.match(r"(.+?)_Nucleus\.jpg$", r["filename"], re.I)
            key = ""
            if m:
                key = "h1_" + m.group(1).lower().replace("image_23", "image23")
            parent = primary_h1.get(key)
            if r["duplicate_role"] == "representative" and parent:
                r["parent_image_id"] = parent["image_id"]
                r["relation"] = "alternate JPG export of the same CZI field (different rendering)"
            r["field_id"] = parent["field_id"] if parent else ""
        elif r["duplicate_role"] == "exact_duplicate_copy":
            r["relation"] = "byte-identical copy"

    # ---- eligibility for modelling
    for r in rows:
        reasons = []
        if r["scope"] != "primary":
            reasons.append("alternate export reference (not an independent sample)")
        if r["duplicate_role"] != "representative":
            reasons.append("exact duplicate copy")
        if not r["standard_export"]:
            reasons.append(f"non-standard export ({r['format']} {r['mode']} {r['width']}x{r['height']})")
        if r["condition"] not in {"Control", "Hypo", "Hypo+Met", "Met"} and r["scope"] == "primary":
            reasons.append("experimental condition undocumented")
        r["exclusion_reason"] = "; ".join(reasons)
        r["model_eligible"] = not reasons
    return rows, pair_rows, small


# --------------------------------------------------------------------------- outputs
def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _font(size: int = 14):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def thumbnail(path: Path, size: int = 200) -> Image.Image:
    plane = nucleus_plane(open_image(path))
    disp = display_stretch(resize_plane(plane, size))
    b = np.uint8(disp * 255)
    z = np.zeros_like(b)
    return Image.fromarray(np.stack([z // 4 + b // 6, z // 4 + b // 2, b], axis=2))  # blue-cyan LUT for visibility


def contact_sheet(items: list[tuple[Path, str]], output: Path, title: str, cols: int = 6, tile: int = 200) -> None:
    rows_n = max(1, (len(items) + cols - 1) // cols)
    label_h, head = 34, 40
    sheet = Image.new("RGB", (cols * tile, head + rows_n * (tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), title, fill="black", font=_font(18))
    f = _font(11)
    for k, (path, label) in enumerate(items):
        x, y = (k % cols) * tile, head + (k // cols) * (tile + label_h)
        try:
            sheet.paste(thumbnail(path, tile - 6), (x + 3, y + 3))
        except Exception as exc:  # pragma: no cover - recorded on the sheet
            draw.text((x + 6, y + 80), f"unreadable: {exc}"[:40], fill="red", font=f)
        lines = label.split("\n")
        for li, line in enumerate(lines[:2]):
            draw.text((x + 4, y + tile + 1 + li * 14), line[:34], fill="black", font=f)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=90)


def summarise(rows: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    primary = [r for r in rows if r["scope"] == "primary"]
    unique_primary = [r for r in primary if r["duplicate_role"] == "representative"]
    eligible = [r for r in primary if r["model_eligible"]]
    leakage_groups_eligible = {r["leakage_group"] for r in eligible}
    return {
        "total_files_all_scopes": len(rows),
        "primary_files": len(primary),
        "primary_files_by_folder": dict(Counter(r["relative_path"].split("/")[1] for r in primary)),
        "deekshaakka_files": sum(1 for r in primary if "/deekshaakka/" in r["relative_path"]),
        "deekshaakka_unique": sum(1 for r in unique_primary if "/deekshaakka/" in r["relative_path"]),
        "alternate_export_reference_files": len(rows) - len(primary),
        "unique_primary_images_by_sha256": len(unique_primary),
        "exact_duplicate_groups": len({r["exact_duplicate_group"] for r in rows if r["exact_duplicate_group"]}),
        "exact_duplicate_pairs": sum(1 for p in pairs if p["relation"] == "exact_duplicate"),
        "near_duplicate_pairs_suspected": sum(1 for p in pairs if p["relation"] == "near_duplicate_suspected"),
        "near_duplicate_groups": len({r["near_duplicate_group"] for r in rows if r["near_duplicate_group"]}),
        "unique_primary_by_magnification": dict(Counter(r["magnification"] or "unknown" for r in unique_primary)),
        "unique_primary_by_condition": dict(Counter(r["condition"] or "unknown" for r in unique_primary)),
        "unique_primary_by_acquisition_group": dict(Counter(r["acquisition_group"] for r in unique_primary)),
        "model_eligible_condition_pilot": len(eligible),
        "model_eligible_by_condition": dict(Counter(r["condition"] for r in eligible)),
        "model_eligible_by_condition_and_magnification": {f"{c}|{m}": v for (c, m), v in sorted(Counter((r["condition"], r["magnification"]) for r in eligible).items())},
        "model_eligible_leakage_groups": len(leakage_groups_eligible),
        "excluded_primary": {r["relative_path"]: r["exclusion_reason"] for r in primary if not r["model_eligible"]},
        "verified_severity_labels": 0,
        "verified_severity_by_class": {"Control": 0, "Mild": 0, "Moderate": 0, "Severe": 0},
        "unlabelled_unique_primary": len(unique_primary),
        "specimen_ids_recorded": 0,
        "missing_metadata": [
            "cornea / specimen (animal) identifiers: not recorded for any image",
            "field identifiers linking 10X/20X/40X/63X views of the same region: not recorded",
            "physical pixel size (um/px): not available in the JPG exports",
            "experimental condition of the H1 (deekshaakka) series: not documented",
            "expert severity grades: none",
        ],
    }
