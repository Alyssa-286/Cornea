"""Phase 1-2: Nucleus dataset audit, manifests, duplicate audit and contact sheets.

Usage (project root):
    .venv_app\\Scripts\\python.exe scripts/nucleus_audit.py
Original images are never modified. The 11 archive controls are materialised (hash-verified copy) into
datasets/Nucleus/Control/40x/ if not already present.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cornea_ml.nucleus import DATASETS, NUCLEUS_ROOT  # noqa: E402
from cornea_ml.nucleus.inventory import (MANIFEST_FIELDS, build_inventory, contact_sheet, materialise_controls,  # noqa: E402
                                         summarise, write_csv)

PAIR_FIELDS = ["image_a", "image_b", "relation", "sha256_equal", "phash_hamming", "max_dihedral_corr_64px"]


def main() -> int:
    manifests, reports = NUCLEUS_ROOT / "manifests", NUCLEUS_ROOT / "reports"
    controls = materialise_controls()
    rows, pairs, _ = build_inventory(controls)
    write_csv(manifests / "nucleus_image_manifest.csv", rows, MANIFEST_FIELDS)
    write_csv(manifests / "nucleus_duplicate_audit.csv", pairs, PAIR_FIELDS)
    write_csv(manifests / "nucleus_control_materialisation.csv", controls, ["file", "sha256", "archive_member"])
    summary = summarise(rows, pairs)
    summary["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (reports / "nucleus_dataset_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (reports / "nucleus_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- contact sheets
    by_path = {r["relative_path"]: r for r in rows}
    primary = [r for r in rows if r["scope"] == "primary"]
    order = sorted(primary, key=lambda r: (r["condition"], r["relative_path"]))
    items = [(DATASETS / r["relative_path"], f"{r['condition'] or '?'} {r['magnification']} {'DUP' if r['duplicate_role'] != 'representative' else ''}\n{r['filename']}") for r in order]
    contact_sheet(items, reports / "contact_sheets" / "nucleus_all_primary.jpg", f"All {len(items)} primary Nucleus files (display-stretched DAPI)", cols=8, tile=180)
    h1 = [r for r in primary if "/deekshaakka/" in r["relative_path"]]
    contact_sheet([(DATASETS / r["relative_path"], f"{r['magnification']} {r['duplicate_role'].replace('_', ' ')}\n{r['filename']}") for r in h1],
                  reports / "contact_sheets" / "nucleus_h1_deekshaakka.jpg", "H1 (deekshaakka) series: 25 files", cols=5, tile=220)
    pair_items = []
    for p in pairs:
        a, b = by_path[p["image_a"]], by_path[p["image_b"]]
        tag = "EXACT" if p["sha256_equal"] else f"near h={p['phash_hamming']} r={p['max_dihedral_corr_64px']}"
        pair_items += [(DATASETS / a["relative_path"], f"A {tag}\n{a['filename']}"), (DATASETS / b["relative_path"], f"B {a['scope'][:3]}/{b['scope'][:3]}\n{b['filename']}")]
    if pair_items:
        contact_sheet(pair_items, reports / "contact_sheets" / "nucleus_duplicate_pairs.jpg", f"{len(pairs)} duplicate / near-duplicate pairs (A | B)", cols=6, tile=200)
    alt = [r for r in rows if r["scope"] != "primary" and r["parent_image_id"]]
    ids = {r["image_id"]: r for r in rows}
    alt_items = []
    for r in alt[:18]:
        parent = ids[r["parent_image_id"]]
        alt_items += [(DATASETS / parent["relative_path"], f"primary\n{parent['filename']}"), (DATASETS / r["relative_path"], f"alt export\n{r['filename']}")]
    if alt_items:
        contact_sheet(alt_items, reports / "contact_sheets" / "nucleus_alternate_exports.jpg", "H1 primary vs alternate JPG export of the same CZI", cols=6, tile=200)
    print(json.dumps({k: summary[k] for k in ("primary_files", "unique_primary_images_by_sha256", "exact_duplicate_pairs", "near_duplicate_pairs_suspected", "model_eligible_condition_pilot", "model_eligible_by_condition")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
