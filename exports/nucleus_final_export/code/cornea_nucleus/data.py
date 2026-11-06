"""Safe archive discovery, image metadata, duplicate checks and labels."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageFont

ImageFile.LOAD_TRUNCATED_IMAGES = False
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp", ".webp"}
SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")
PILLOW_FRAME_POLICY = "first_frame_only"


def safe_member_path(name: str) -> str | None:
    """Return normalized archive path, or None for absolute/traversal names."""
    if not name or "\x00" in name:
        return None
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return None
    parts = PurePosixPath(normalized).parts
    if any(part in {"..", ""} for part in parts):
        return None
    return "/".join(part for part in parts if part not in {"."})


def _is_image(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _phash(blob: bytes) -> str:
    """Dependency-light 8x8 DCT perceptual hash of the first frame."""
    with Image.open(io.BytesIO(blob)) as im:
        im.seek(0)
        pixels = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    idx = np.arange(32, dtype=np.float64)
    freq = np.arange(8, dtype=np.float64)[:, None]
    basis = np.cos((np.pi / 32.0) * (idx[None, :] + 0.5) * freq)
    coeff = basis @ pixels @ basis.T
    low = coeff[:8, :8]
    med = np.median(low.reshape(-1)[1:])
    bits = (low > med).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _group_label(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if not relative_path.lower().startswith("pamr/hypo/7 day hypo/"):
        return ""
    for part in path.parts:
        label = part.lower()
        if label in {"h7", "hm7", "m7"}:
            return label
    return ""


def _marker(relative_path: str) -> str:
    first = PurePosixPath(relative_path).parts[0].lower() if relative_path else ""
    if first == "pamr":
        return "PAMR"
    if first in {"zo-1", "zo1"}:
        return "ZO-1"
    if first == "nucleus":
        return "Nucleus"
    if first == "microtubules":
        return "Microtubules"
    return "unknown"


def iter_archive_images(archive_path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Read image members in a ZIP and one level of nested ZIPs without extraction."""
    archive_path = Path(archive_path)
    records: list[dict[str, Any]] = []
    unsafe: list[dict[str, str]] = []
    directory_entries: list[str] = []

    def add_image(blob: bytes, rel: str, outer_member: str, nested_member: str = "") -> None:
        try:
            with Image.open(io.BytesIO(blob)) as im:
                image_format = im.format or PurePosixPath(rel).suffix.lstrip(".").upper()
                width, height = im.size
                frame_count = int(getattr(im, "n_frames", 1))
                im.seek(0)
                im.load()
            digest = _sha256(blob)
            p_hash = _phash(blob)
            rec = {
                "image_id": hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16],
                "relative_path": rel,
                "outer_member": outer_member,
                "nested_member": nested_member,
                "marker": _marker(rel),
                "source_group": _group_label(rel),
                "format": image_format,
                "width": int(width),
                "height": int(height),
                "frame_count": frame_count,
                "representative_frame_policy": PILLOW_FRAME_POLICY if frame_count > 1 else "single_frame",
                "file_size_bytes": len(blob),
                "sha256": digest,
                "phash": p_hash,
                "corrupt": False,
                "error": "",
            }
        except Exception as exc:  # record corrupt images rather than silently skipping
            rec = {
                "image_id": hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16],
                "relative_path": rel,
                "outer_member": outer_member,
                "nested_member": nested_member,
                "marker": _marker(rel),
                "source_group": _group_label(rel),
                "format": PurePosixPath(rel).suffix.lstrip(".").upper(),
                "width": None,
                "height": None,
                "frame_count": None,
                "representative_frame_policy": "not_readable",
                "file_size_bytes": len(blob),
                "sha256": _sha256(blob),
                "phash": "",
                "corrupt": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
        records.append(rec)

    def add_nested(nested_blob: bytes, outer_member: str, outer_rel: str) -> None:
        try:
            with zipfile.ZipFile(io.BytesIO(nested_blob)) as nested:
                for item in nested.infolist():
                    safe = safe_member_path(item.filename.rstrip("/"))
                    if item.is_dir():
                        if safe:
                            directory_entries.append(f"{outer_rel}!/{safe}")
                        continue
                    if safe is None:
                        unsafe.append({"archive": f"{archive_path.name}!{outer_member}", "member": item.filename})
                        continue
                    if _is_image(safe):
                        try:
                            add_image(nested.read(item), f"{outer_rel}!/{safe}", outer_member, item.filename)
                        except Exception as exc:
                            add_image(b"", f"{outer_rel}!/{safe}", outer_member, item.filename)
                            records[-1]["corrupt"] = True
                            records[-1]["error"] = f"nested member read failed: {type(exc).__name__}: {exc}"
        except Exception as exc:
            unsafe.append({"archive": archive_path.name, "member": outer_member, "error": f"invalid nested ZIP: {exc}"})

    with zipfile.ZipFile(archive_path) as outer:
        for item in outer.infolist():
            safe = safe_member_path(item.filename.rstrip("/"))
            if item.is_dir():
                if safe:
                    directory_entries.append(safe)
                continue
            if safe is None:
                unsafe.append({"archive": archive_path.name, "member": item.filename})
                continue
            if PurePosixPath(safe).suffix.lower() == ".zip":
                try:
                    add_nested(outer.read(item), safe, safe)
                except Exception as exc:
                    unsafe.append({"archive": archive_path.name, "member": safe, "error": f"nested ZIP read failed: {exc}"})
            elif _is_image(safe):
                try:
                    add_image(outer.read(item), safe, safe)
                except Exception as exc:
                    add_image(b"", safe, safe)
                    records[-1]["corrupt"] = True
                    records[-1]["error"] = f"archive member read failed: {type(exc).__name__}: {exc}"
    return records, unsafe, directory_entries


def open_image_record(archive_path: str | Path, record: dict[str, Any]) -> Image.Image:
    """Return a detached first-frame RGB image for a manifest record."""
    with zipfile.ZipFile(archive_path) as outer:
        blob = outer.read(record["outer_member"])
    if record.get("nested_member"):
        with zipfile.ZipFile(io.BytesIO(blob)) as nested:
            blob = nested.read(record["nested_member"])
    with Image.open(io.BytesIO(blob)) as im:
        im.seek(0)
        return im.convert("RGB").copy()


def assign_duplicate_groups(records: list[dict[str, Any]], phash_threshold: int = 4) -> dict[str, Any]:
    """Assign stable exact/perceptual duplicate groups using union-find."""
    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    exact: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(records):
        exact[row["sha256"]].append(i)
    exact_pairs = []
    for digest, ids in exact.items():
        if len(ids) > 1:
            for i in ids[1:]:
                union(ids[0], i)
                exact_pairs.append([records[ids[0]]["relative_path"], records[i]["relative_path"]])

    valid = [(i, row["phash"]) for i, row in enumerate(records) if row.get("phash")]
    perceptual_pairs = []
    for pos, (i, hi) in enumerate(valid):
        for j, hj in valid[pos + 1 :]:
            if _hamming(hi, hj) <= phash_threshold:
                union(i, j)
                perceptual_pairs.append({
                    "path_a": records[i]["relative_path"],
                    "path_b": records[j]["relative_path"],
                    "hamming_distance": _hamming(hi, hj),
                })
    roots: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        roots[find(i)].append(i)
    groups: dict[str, list[int]] = {}
    for members in roots.values():
        group_id = "dup-" + hashlib.sha1("|".join(sorted(records[i]["sha256"] for i in members)).encode()).hexdigest()[:10]
        groups[group_id] = members
        for i in members:
            records[i]["duplicate_group"] = group_id
    return {
        "exact_duplicate_pairs": exact_pairs,
        "perceptual_duplicate_pairs": perceptual_pairs,
        "duplicate_group_count": sum(len(v) > 1 for v in groups.values()),
        "duplicate_groups": {
            key: [records[i]["relative_path"] for i in value]
            for key, value in groups.items() if len(value) > 1
        },
        "phash_threshold": phash_threshold,
    }


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def create_contact_sheet(archive_path: str | Path, records: list[dict[str, Any]], output: str | Path) -> None:
    columns, tile_w, tile_h = 3, 340, 245
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, max(rows, 1) * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=12)
    except TypeError:
        font = ImageFont.load_default()
    for i, record in enumerate(records):
        x, y = (i % columns) * tile_w, (i // columns) * tile_h
        try:
            image = open_image_record(archive_path, record)
            image.thumbnail((tile_w - 10, tile_h - 53), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (tile_w - image.width) // 2, y + 2))
        except Exception:
            draw.rectangle((x + 2, y + 2, x + tile_w - 4, y + tile_h - 47), fill="#eeeeee")
            draw.text((x + 10, y + 20), "CORRUPT / unreadable", fill="red")
        label = record["relative_path"]
        if len(label) > 54:
            label = "…" + label[-53:]
        draw.text((x + 5, y + tile_h - 49), f"{record['source_group'] or record['marker']} | {record['marker']}", fill="black", font=font)
        draw.text((x + 5, y + tile_h - 33), label, fill="#222222", font=font)
        draw.text((x + 5, y + tile_h - 17), f"{record['width']}x{record['height']}  {record['format']}  frames={record['frame_count']}", fill="#333333", font=font)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=88)


def _archive_empty_dirs(entries: list[str], records: list[dict[str, Any]]) -> list[str]:
    all_dirs = set(entries)
    for row in records:
        rel = row["relative_path"]
        outer, separator, inner = rel.partition("!/")
        if separator:
            outer_parts = PurePosixPath(outer).parts[:-1]
            for i in range(1, len(outer_parts) + 1):
                all_dirs.add("/".join(outer_parts[:i]))
            inner_parts = PurePosixPath(inner).parts[:-1]
            for i in range(1, len(inner_parts) + 1):
                all_dirs.add(f"{outer}!/" + "/".join(inner_parts[:i]))
        else:
            parts = PurePosixPath(rel).parts[:-1]
            for i in range(1, len(parts) + 1):
                all_dirs.add("/".join(parts[:i]))
    file_paths = [row["relative_path"] for row in records]
    return sorted(d for d in all_dirs if not any(p.startswith(d.rstrip("/") + "/") for p in file_paths))


def _source_inventory(root: Path) -> dict[str, Any]:
    ignored = {"runs", "reports", "manifests", "__pycache__", ".git", ".pytest-tmp", "src", "scripts", "tests"}
    images = []
    annotation_files = []
    for p in root.rglob("*"):
        if not p.is_file() or any(part in ignored for part in p.relative_to(root).parts):
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            images.append(p)
        if ext in {".csv", ".tsv", ".xlsx", ".xls", ".json"}:
            annotation_files.append(str(p.relative_to(root)))
    return {
        "extracted_workspace_image_files": len(images),
        "extracted_workspace_czi_files": sum(p.suffix.lower() == ".czi" for p in root.rglob("*.czi")),
        "annotation_candidate_files": annotation_files,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_workspace_image_tree(root: Path, output_root: Path) -> dict[str, Any]:
    """Supplemental inventory for already-extracted workspace rasters and CZI files."""
    ignored = {"runs", "reports", "manifests", "__pycache__", ".git", ".pytest-tmp", "src", "scripts", "tests"}
    paths = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in ignored for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS or path.suffix.lower() == ".czi":
            paths.append(path)
    rows = []
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        ext = path.suffix.lower()
        digest = _file_sha256(path)
        row = {
            "image_id": hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16],
            "scope": "existing_extracted_workspace; excluded from ZIP pilot",
            "relative_path": relative,
            "format": ext.lstrip(".").upper(),
            "width": "",
            "height": "",
            "frame_count": "",
            "file_size_bytes": path.stat().st_size,
            "sha256": digest,
            "phash": "",
            "corrupt": False,
            "error": "",
        }
        if ext == ".czi":
            row["error"] = "CZI container metadata unavailable: no CZI decoder is installed; file retained and hash recorded."
        else:
            try:
                with Image.open(path) as im:
                    row["format"] = im.format or row["format"]
                    row["width"], row["height"] = im.size
                    row["frame_count"] = int(getattr(im, "n_frames", 1))
                    im.seek(0)
                    im.load()
                row["phash"] = _phash(path.read_bytes())
            except Exception as exc:
                row["corrupt"] = True
                row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    duplicate_data = assign_duplicate_groups(rows)
    write_csv(output_root / "manifests" / "workspace_image_inventory.csv", rows, [
        "image_id", "scope", "relative_path", "format", "width", "height", "frame_count",
        "file_size_bytes", "sha256", "phash", "duplicate_group", "corrupt", "error",
    ])
    raster = [row for row in rows if row["format"].upper() != "CZI"]
    return {
        "extracted_workspace_image_files": len(rows),
        "extracted_workspace_raster_files": len(raster),
        "extracted_workspace_czi_files": sum(row["format"].upper() == "CZI" for row in rows),
        "extracted_workspace_corrupt_raster_count": sum(bool(row["corrupt"]) for row in rows),
        "extracted_workspace_dimension_counts": dict(sorted(Counter(f"{r['width']}x{r['height']}" for r in raster if r["width"]).items())),
        "extracted_workspace_unsupported_czi_files": [row["relative_path"] for row in rows if row["format"].upper() == "CZI"],
        "extracted_workspace_exact_duplicate_pair_count": len(duplicate_data["exact_duplicate_pairs"]),
        "extracted_workspace_perceptual_duplicate_pair_count": len(duplicate_data["perceptual_duplicate_pairs"]),
        "workspace_pamr_control_folder_candidates": [
            row["relative_path"] for row in rows
            if row["relative_path"].lower().startswith("pamr/pamr control/") and row["format"].upper() != "CZI"
        ],
        "workspace_manifest": "manifests/workspace_image_inventory.csv",
        "annotation_candidate_files": [
            str(p.relative_to(root)) for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls", ".json"}
            and not any(part in ignored for part in p.relative_to(root).parts)
        ],
    }


def audit_archive(archive_path: str | Path, project_root: str | Path, output_root: str | Path | None = None) -> dict[str, Any]:
    """Audit archive, produce required reports/manifests/contact sheet."""
    archive_path = Path(archive_path).resolve()
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve() if output_root else project_root
    records, unsafe, directory_entries = iter_archive_images(archive_path)
    duplicates = assign_duplicate_groups(records)
    corrupt = [r for r in records if r["corrupt"]]
    group_counts = Counter(r["source_group"] for r in records if r["source_group"])
    formats = Counter(r["format"] for r in records)
    dimensions = Counter(f"{r['width']}x{r['height']}" for r in records if r["width"])
    animated = [r for r in records if r.get("frame_count", 1) > 1]
    empty_dirs = _archive_empty_dirs(directory_entries, records)
    expected_dirs = [
        "PAMR/Control", "ZO-1", "Microtubules", "PAMR/Hypo/1 day hypo",
        "PAMR/Hypo/3 day hypo", "Nucleus/1day hypothermia",
        "Nucleus/3days hypothermia", "Nucleus/7days hypothermia",
    ]
    present_paths = {r["relative_path"].lower() for r in records}
    missing_expected = []
    for path in expected_dirs:
        path_low = path.lower().rstrip("/")
        if path_low in {d.lower().rstrip("/") for d in empty_dirs} or not any(p.startswith(path_low + "/") for p in present_paths):
            missing_expected.append(path)

    workspace_root = project_root / "datasets" if (project_root / "datasets").is_dir() else project_root
    source_inventory = audit_workspace_image_tree(workspace_root, output_root)
    severity_template = []
    for row in records:
        severity_template.append({
            "image_id": row["image_id"],
            "relative_path": row["relative_path"],
            "marker": row["marker"],
            "source_folder_group": row["source_group"],
            "animal_id": "",
            "cornea_id": "",
            "field_id": "",
            "severity_label": "",
            "annotator": "",
            "annotation_date": "",
            "notes": "",
        })
    manifest_fields = [
        "image_id", "relative_path", "outer_member", "nested_member", "marker", "source_group",
        "format", "width", "height", "frame_count", "representative_frame_policy", "file_size_bytes",
        "sha256", "phash", "duplicate_group", "corrupt", "error",
    ]
    write_csv(output_root / "manifests" / "images.csv", records, manifest_fields)
    write_csv(output_root / "manifests" / "severity_labels_template.csv", severity_template,
              ["image_id", "relative_path", "marker", "source_folder_group", "animal_id", "cornea_id", "field_id", "severity_label", "annotator", "annotation_date", "notes"])
    contact_path = output_root / "reports" / "contact_sheet.jpg"
    create_contact_sheet(archive_path, records, contact_path)

    try:
        with zipfile.ZipFile(archive_path) as zf:
            bad_member = zf.testzip()
    except Exception as exc:
        bad_member = f"archive test failed: {exc}"
    report: dict[str, Any] = {
        "audit_schema_version": 1,
        "archive": str(archive_path),
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "archive_integrity_test_bad_member": bad_member,
        "image_count": len(records),
        "valid_image_count": len(records) - len(corrupt),
        "corrupt_image_count": len(corrupt),
        "corrupt_files": [{"path": r["relative_path"], "error": r["error"]} for r in corrupt],
        "format_counts": dict(sorted(formats.items())),
        "dimension_counts": dict(sorted(dimensions.items())),
        "source_folder_group_counts": dict(sorted(group_counts.items())),
        "marker_counts": dict(sorted(Counter(r["marker"] for r in records).items())),
        "nested_zip_image_count": sum(bool(r["nested_member"]) for r in records),
        "nested_zip_files": sorted({r["outer_member"] for r in records if r["nested_member"]}),
        "animated_files": [{"path": r["relative_path"], "frame_count": r["frame_count"], "policy": r["representative_frame_policy"]} for r in animated],
        "exact_duplicate_pairs": duplicates["exact_duplicate_pairs"],
        "perceptual_duplicate_pairs": duplicates["perceptual_duplicate_pairs"],
        "duplicate_groups": duplicates["duplicate_groups"],
        "duplicate_group_count": duplicates["duplicate_group_count"],
        "perceptual_hash_method": "8x8 DCT pHash, first frame, grayscale 32x32; Hamming <= 4 considered near duplicate",
        "unsafe_archive_members": unsafe,
        "empty_directories": empty_dirs,
        "missing_expected_categories": missing_expected,
        "severity_labels": {
            "classes": list(SEVERITY_CLASSES),
            "verified_image_level_annotation_found": False,
            "blocker": "No verified per-image Control/Mild/Moderate/Severe labels were found. The accompanying PPTX contains experimental notes but no image-level four-class annotation schema. Severity model fitting is blocked until experts complete the template.",
            "template": "manifests/severity_labels_template.csv",
        },
        "exploratory_pilot": {
            "task_name": "PAMR experimental-group folder classification pilot",
            "eligible_source_groups": ["h7", "hm7", "m7"],
            "eligible_image_count": sum(group_counts.get(label, 0) for label in ("h7", "hm7", "m7")),
            "class_counts": {label: group_counts.get(label, 0) for label in ("h7", "hm7", "m7")},
            "excluded_nucleus_images": sum(r["marker"] == "Nucleus" for r in records),
            "warning": "Predicts source folder group only; this is not severity grading.",
        },
        "workspace_source_inventory": source_inventory,
        "contact_sheet": str(contact_path),
        "representative_frame_policy": PILLOW_FRAME_POLICY,
        "notes": [
            "Archive files were inspected in place; no extraction or source mutation was performed.",
            "Nested ZIP paths were validated before reading and unsafe members were recorded.",
            "PAMR, ZO-1, nuclear and other marker data are not pooled for the pilot.",
            "Folder names h7, hm7 and m7 are experimental-group labels only and were not mapped to severity.",
            "Animal/cornea/field identifiers are not present in the archive schema; CV can only group detected duplicate clusters.",
        ],
    }
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    animated_summary = ", ".join(f"{row['relative_path']} ({row['frame_count']} frames)" for row in animated) or "none"
    (reports_dir / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = [
        "# Cornea data audit",
        "",
        f"- Archive: `{archive_path.name}`",
        f"- Images inventoried: {len(records)} ({len(corrupt)} corrupt)",
        f"- Formats: {', '.join(f'{k}: {v}' for k, v in sorted(formats.items()))}",
        f"- Dimensions: {', '.join(f'{k}: {v}' for k, v in sorted(dimensions.items()))}",
        f"- Group folders: {', '.join(f'{k}: {v}' for k, v in sorted(group_counts.items()))}",
        f"- Nested ZIP images: {report['nested_zip_image_count']}",
        f"- Animated files: {animated_summary}",
        f"- Exact duplicate pairs: {len(duplicates['exact_duplicate_pairs'])}; perceptual pairs (Hamming <= 4): {len(duplicates['perceptual_duplicate_pairs'])}",
        f"- Unsafe members: {len(unsafe)}; corrupt files: {len(corrupt)}",
        f"- Empty directories: {', '.join(empty_dirs) or 'none'}",
        f"- Missing expected categories: {', '.join(missing_expected) or 'none'}",
        "",
        "## Severity task blocker",
        "",
        report["severity_labels"]["blocker"],
        "",
        "## Exploratory pilot",
        "",
        "Eligible PAMR folder-group samples only: " + ", ".join(f"{k}={v}" for k, v in report["exploratory_pilot"]["class_counts"].items()) + ". Nucleus images are excluded. This pilot does not grade damage severity.",
        "",
        "## Other workspace files",
        "",
        f"The workspace also contains {source_inventory['extracted_workspace_raster_files']} extracted raster files and {source_inventory['extracted_workspace_czi_files']} CZI files; see `manifests/workspace_image_inventory.csv`. Those files are not mixed into the ZIP pilot. CZI pixel dimensions could not be read because no decoder is installed; their paths, sizes, hashes, and decoder limitation are recorded.",
        f"A separate extracted folder `PAMR/PAMR control` contains {len(source_inventory['workspace_pamr_control_folder_candidates'])} raster control candidates outside the uploaded ZIP. They are not used by this archive-based model run and need expert confirmation/annotation before joining the severity task.",
        "",
        "## Artifacts",
        "",
        "- `manifests/images.csv` — image metadata and hashes",
        "- `manifests/severity_labels_template.csv` — blank expert annotation fields",
        "- `reports/contact_sheet.jpg` — first-frame contact sheet",
        "- `reports/data_audit.json` — full machine-readable audit",
        "",
    ]
    (reports_dir / "data_audit.md").write_text("\n".join(md), encoding="utf-8")
    return report


def validate_severity_annotations(
    template_or_csv: str | Path,
    records: list[dict[str, Any]],
    ignored_records: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Validate expert labels keyed by image_id or relative_path; blanks are blockers."""
    path = Path(template_or_csv)
    issues: list[str] = []
    labels: dict[str, str] = {}
    valid_ids = {row["image_id"] for row in records}
    valid_paths = {row["relative_path"] for row in records}
    ignored_ids = {row["image_id"] for row in ignored_records or []}
    ignored_paths = {row["relative_path"] for row in ignored_records or []}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "severity_label" not in reader.fieldnames:
            return {}, ["CSV must contain a severity_label column."]
        key_field = "image_id" if "image_id" in reader.fieldnames else "relative_path" if "relative_path" in reader.fieldnames else ""
        if not key_field:
            return {}, ["CSV must contain image_id or relative_path."]
        for line, row in enumerate(reader, start=2):
            key = (row.get(key_field) or "").strip()
            label = (row.get("severity_label") or "").strip()
            if not key:
                issues.append(f"row {line}: blank {key_field}")
                continue
            allowed_keys = valid_ids if key_field == "image_id" else valid_paths
            if key not in allowed_keys:
                ignored_keys = ignored_ids if key_field == "image_id" else ignored_paths
                if key in ignored_keys:
                    continue
                issues.append(f"row {line}: unknown image key {key!r}")
            if key in labels:
                issues.append(f"row {line}: duplicate annotation key {key!r}")
            if label not in SEVERITY_CLASSES:
                issues.append(f"row {line}: invalid or missing severity_label {label!r}")
            else:
                labels[key] = label
    expected = valid_ids if key_field == "image_id" else valid_paths
    missing = expected - set(labels)
    if missing:
        issues.append(f"{len(missing)} images lack a valid severity label")
    if len(labels) and set(labels.values()) != set(SEVERITY_CLASSES):
        issues.append("all four severity classes must be represented in the labeled dataset")
    return labels, issues


def validate_group_pilot_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Select only eligible PAMR folders and validate all three pilot groups."""
    eligible = [
        row for row in records
        if row.get("marker") == "PAMR"
        and row.get("source_group") in {"h7", "hm7", "m7"}
        and not row.get("corrupt", False)
    ]
    counts = dict(Counter(row["source_group"] for row in eligible))
    issues = []
    for group in ("h7", "hm7", "m7"):
        if counts.get(group, 0) < 2:
            issues.append(f"pilot group {group!r} has fewer than two valid PAMR images ({counts.get(group, 0)})")
    return eligible, counts, issues
