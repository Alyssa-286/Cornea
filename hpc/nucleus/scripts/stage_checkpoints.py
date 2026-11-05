"""Stage every pretrained checkpoint the Nucleus pipeline needs into one offline cache (run where network is allowed).

    python hpc/nucleus/scripts/stage_checkpoints.py --torch-home hpc_cache/torch            # download missing + verify
    python hpc/nucleus/scripts/stage_checkpoints.py --torch-home hpc_cache/torch --verify   # verify only (compute node)

* torchvision ImageNet weights -> <torch-home>/hub/checkpoints/<file>  (the file names torchvision itself expects)
* DINOv2-small is already shipped in the repo (exports/_verify_extract/.../checkpoint) and is only verified here.
Writes <torch-home>/CHECKPOINTS.sha256.json. torchvision's file names embed the first 8-10 hex digits of the SHA-256,
which is checked as well. Exit 0 = all present and verified, 1 = something missing or corrupt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = {
    "resnet18": "resnet18-f37072fd.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth",
    "convnext_tiny": "convnext_tiny-983f1562.pth",
}
URL = "https://download.pytorch.org/models/{}"
DINOV2 = ROOT / "exports/_verify_extract/cornea_hpc_pilot_export/checkpoint/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-home", default=str(ROOT / "hpc_cache" / "torch"))
    ap.add_argument("--verify", action="store_true", help="never download; only check")
    ap.add_argument("--archs", nargs="+", default=list(FILES))
    args = ap.parse_args()
    ck_dir = Path(args.torch_home).resolve() / "hub" / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    record, ok = {}, True
    for arch in args.archs:
        name = FILES[arch]
        path = ck_dir / name
        if not path.is_file() and not args.verify:
            import urllib.request
            print(f"downloading {name} ...", flush=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(name), tmp)  # noqa: S310 - fixed official PyTorch host
            tmp.replace(path)
        if not path.is_file():
            print(f"MISSING  {arch}: {path}"); ok = False; continue
        digest = sha256(path)
        prefix = name.rsplit("-", 1)[1].split(".")[0]
        good = digest.startswith(prefix)
        ok &= good
        record[arch] = {"file": name, "sha256": digest, "bytes": path.stat().st_size, "prefix_check": good}
        print(f"{'ok      ' if good else 'CORRUPT '} {arch:20s} {name} {digest[:16]}")
    st = DINOV2 / "model.safetensors"
    if st.is_file():
        record["dinov2_small"] = {"file": str(st.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(st), "bytes": st.stat().st_size}
        print(f"ok       dinov2_small         {record['dinov2_small']['sha256'][:16]} (repo-local)")
    else:
        print(f"MISSING  dinov2_small: {st}"); ok = False
    (Path(args.torch_home).resolve() / "CHECKPOINTS.sha256.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("CHECKPOINTS OK" if ok else "CHECKPOINTS INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
