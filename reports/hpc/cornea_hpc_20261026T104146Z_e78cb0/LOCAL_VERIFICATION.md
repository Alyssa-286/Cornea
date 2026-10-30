# Local verification (Windows workstation, 2026-10-26)

| Check | Result |
|---|---|
| Download | `E:\cornea\exports\cornea_hpc_pilot_export.zip` (83,396,299 bytes) |
| ZIP SHA-256 | `49ccfa52d35b37af85d1c5ac682f701d6d5b8111875ba3fefd52535ee5cf9ea5`; `sha256sum -c` against the HPC-written `.sha256`: **OK** |
| ZIP integrity | `zipfile.testzip()` clean; 70 members extracted to `E:\cornea\exports\_verify_extract\cornea_hpc_pilot_export\` |
| Bundle `SHA256SUMS.txt` | 69/69 files OK |
| Report files | 11/11 files in this directory OK against the HPC `SHA256SUMS.txt` |
| Embedding cache | `hpc_results\dinov2_small_ed25f3a31f01_751e67d660836abb.npz` SHA-256 `3cfde650…c95f1`, matches HPC `status.json` |
| Local environment | isolated venv `E:\cornea\exports\.venv_local_verify`; Python 3.12.13, numpy 2.5.4, scikit-learn 1.9.1, torch 2.14.1+cpu, transformers 4.57.1, Pillow 13.0.0 (pins from bundle `requirements.txt`); CUDA not used |
| Fresh-process self-test | `python -I predict.py --self-test`, run from an unrelated working directory: **passed**; 6/6 labels identical; max abs probability difference vs HPC 5.95e-07 (tolerance 1e-4) |
| Fresh-process prediction | `python -I predict.py --input "E:\cornea\PAMR\Hypo\MT 7" --output …`: 15 predictions written (`local_prediction_PAMR_Hypo_MT7.csv`); these are the h7 40x/63x images that were also in training, so this is a functional check, not an accuracy estimate |
