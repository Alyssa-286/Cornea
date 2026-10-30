from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.data import audit_archive


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the supplied cornea ZIP without extracting it.")
    parser.add_argument("--archive", required=True, help="Input ZIP path")
    parser.add_argument("--project-root", default=str(ROOT), help="Root for reports/ and manifests/")
    parser.add_argument("--output-root", help="Optional alternate output root")
    args = parser.parse_args()
    report = audit_archive(args.archive, args.project_root, args.output_root)
    print(json.dumps({"image_count": report["image_count"], "group_counts": report["source_folder_group_counts"], "corrupt": report["corrupt_image_count"], "severity_blocker": report["severity_labels"]["blocker"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
