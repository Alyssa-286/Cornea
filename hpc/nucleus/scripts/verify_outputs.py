"""Verify returned HPC outputs on the workstation (Windows or Linux) after extracting the archive into the repo root.

    python hpc/nucleus/scripts/verify_outputs.py --archive nucleus_hpc_outputs_<task>_<stamp>.tar.gz     # archive SHA-256
    python hpc/nucleus/scripts/verify_outputs.py --manifest runs_hpc/OUTPUT_SHA256SUMS.txt                # every file

Exit 0 only if every listed checksum matches. Prints a short inventory (stages, runs, selection, export).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", help="tar.gz brought back from the cluster (its .sha256 must sit next to it)")
    ap.add_argument("--manifest", help="OUTPUT_SHA256SUMS.txt inside the extracted output folder")
    args = ap.parse_args()
    ok = True
    if args.archive:
        a = Path(args.archive)
        expected = Path(str(a) + ".sha256").read_text(encoding="utf-8").split()[0]
        got = sha(a)
        ok &= got == expected
        print(f"{'OK ' if got == expected else 'BAD'} archive {a.name} {got}")
    if args.manifest:
        m = Path(args.manifest)
        bad, n = [], 0
        for line in m.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(maxsplit=1)
            rel = rel.lstrip("*")
            p = ROOT / rel
            n += 1
            if not p.is_file() or sha(p) != digest:
                bad.append(rel)
        ok &= not bad
        print(f"{n - len(bad)}/{n} files verified" + (f"; FAILED: {bad[:20]}" if bad else ""))
        out = m.parent
        stages = sorted(p.name for p in (out / "stages").glob("*.*")) if (out / "stages").is_dir() else []
        print("stages:", ", ".join(stages) or "none")
        sel = out / "comparison" / "selection.json"
        if sel.is_file():
            s = json.loads(sel.read_text(encoding="utf-8"))["selected"]
            print(f"selection: {s['candidate']} ({s['family']}) macro-F1 {s['outer_macro_f1_mean']:.3f} +- {s['outer_macro_f1_sd']:.3f}")
        smoke = out / "export" / "nucleus_final_export_smoke_test.json"
        if smoke.is_file():
            print("export smoke test passed:", json.loads(smoke.read_text(encoding="utf-8"))["smoke_test"]["passed"])
    print("VERIFIED" if ok else "VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
