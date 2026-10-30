#!/usr/bin/env python3
"""Add reports, logs and experiment code to the bundle, write SHA256SUMS.txt, and build the ZIP."""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

R = Path(sys.argv[1])
bundle = R / "export" / "cornea_hpc_pilot_export"
report = R / "final_report"
zip_path = R / "export" / "cornea_hpc_pilot_export.zip"
if zip_path.exists():
    raise FileExistsError(zip_path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


for name in ("RESULTS_FOR_PROFESSOR.md", "MODEL_CARD.md", "HPC_GPU_ISSUE.md", "reproduce_dinov2_hybrid.sh"):
    shutil.copy2(report / name, bundle / name)
(bundle / "code" / "experiment").mkdir(exist_ok=True)
for name in ("cornea_embed_models.py", "run_dinov2_hybrid.py", "compare_and_export.py", "bundle_predict.py", "finalize_export.py", "run_dinov2_job.sh", "export_job.sh"):
    shutil.copy2(R / "code_dinov2" / name, bundle / "code" / "experiment" / name)
logs = bundle / "reports" / "logs"
logs.mkdir(parents=True, exist_ok=True)
run = R / "results" / "dinov2_hybrid_20261026_e78cb0"
for src in (run / "status.json", run / "checkpoint_verification.json", run / "embedding_cache_key.json", run / "extraction_errors.csv",
            R / "logs" / "dinov2_hybrid_run.log", R / "logs" / "compare_export.log", R / "logs" / "reproduce_check.log",
            R / "logs" / "campaign_summary.txt", R / "logs" / "candidate_validation.json", R / "logs" / "pytest.log",
            R / "logs" / "severity.log", R / "logs" / "dinov2_download_cpu_smoke.log", R / "logs" / "dinov2_cpu_smoke.json",
            R / "logs" / "visual_environment_freeze.txt", R / "logs" / "clean_environment_freeze.txt",
            report / "bundle_fresh_process_test_hpc.log"):
    shutil.copy2(src, logs / src.name)
shutil.copy2(R / "project_final" / "manifests" / "severity_labels_template.csv", bundle / "reports" / "severity_labels_template_audited.csv")

files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts)
(bundle / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(bundle).as_posix()}\n" for p in files), encoding="utf-8")
report_files = sorted(p for p in report.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
(report / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in report_files), encoding="utf-8")

tmp = zip_path.with_suffix(".zip.tmp")
with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(p for p in bundle.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        z.write(p, f"cornea_hpc_pilot_export/{p.relative_to(bundle).as_posix()}")
with zipfile.ZipFile(tmp) as z:
    bad = z.testzip()
    if bad:
        raise RuntimeError(f"ZIP CRC failure: {bad}")
    count = len(z.namelist())
tmp.replace(zip_path)
digest = sha(zip_path)
(zip_path.parent / "cornea_hpc_pilot_export.zip.sha256").write_text(f"{digest}  cornea_hpc_pilot_export.zip\n", encoding="utf-8")
print(f"bundle_files={len(files) + 1} zip_members={count} zip_bytes={zip_path.stat().st_size} zip_sha256={digest}")
