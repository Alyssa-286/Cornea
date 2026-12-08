# Nucleus HPC package

Staged, resumable, provenance-recording Slurm pipeline for the Nucleus four-class severity benchmark
(`Control < Mild < Moderate < Severe`). **Start with [`NUCLEUS_HPC_EXECUTION_GUIDE.md`](NUCLEUS_HPC_EXECUTION_GUIDE.md).**

## Layout

| Path | Purpose |
|---|---|
| `config/nucleus_experiment.yaml` | the only place to change task, seeds, folds, architectures, epochs, export version |
| `scripts/common.sh` | venv activation, offline flags, logging, stage markers (`runs_hpc/stages/<stage>.done/.failed/.blocked`) |
| `scripts/00_preflight.sh` | packages, GPU/CUDA, Slurm, data, checkpoint cache, storage (read-only) |
| `scripts/01_dataset_validation.sh` | bundle SHA-256s, manifest SHA-256s, label values, task readiness; **exit 2 = severity blocked** |
| `scripts/02_feature_extraction.sh` | handcrafted + frozen ResNet18/EfficientNet-B0/MobileNetV3/DINOv2 features (cached) |
| `scripts/03_classical_benchmark.sh` | LogReg, linear/RBF SVM, RF, ExtraTrees, HistGB, XGBoost (+ ordinal LogReg) on 6 feature sets |
| `scripts/04_dinov2_embeddings.sh` | standalone checksummed DINOv2 embedding export |
| `scripts/05_transfer_learning.sh` | fine-tuning, CE head, one architecture per Slurm array task |
| `scripts/06_ordinal_experiments.sh` | fine-tuning with CORAL / CORN ordinal heads (severity only) |
| `scripts/07_model_comparison.sh` | integrity-checked comparison (same task, data/label checksums, identical folds); selection by macro-F1 |
| `scripts/08_final_training.sh` | final fit of the selected model on all labelled originals |
| `scripts/09_export_model.sh` | checksummed bundle + zip + fresh-process import/inference test |
| `scripts/10_collect_outputs.sh` | tar.gz of outputs + logs with a per-file SHA-256 manifest |
| `scripts/submit_pipeline.sh` | optional: submits the whole chain with `afterok` dependencies (asks first) |
| `scripts/stage_checkpoints.py` | download (workstation) / verify (cluster) the pretrained weights |
| `slurm/nucleus_cpu.slurm` | stages 00-01 |
| `slurm/nucleus_benchmark.slurm` | stages 02-04 |
| `slurm/nucleus_gpu.slurm` | stage 05 or 06 as an array job |
| `slurm/nucleus_final.slurm` | stages 07-09 |
| `requirements-hpc.txt`, `environment.yml` | environment (pins live in `scripts/hpc/requirements-nucleus-hpc.txt`) |
| `logs/` | Slurm stdout/stderr (`%x_%j.out`) |

Python entry points used by the stages: `scripts/nucleus_benchmark.py`, `scripts/nucleus_finetune.py`, `scripts/nucleus_compare.py`,
`scripts/nucleus_export_final.py`. Every run folder holds `run_provenance.json` (git commit, manifest and label SHA-256, software
versions, host, Slurm job, GPU, seeds, command).

`scripts/hpc/nucleus_job.sbatch` (single all-in-one job from the November 6 delivery) still works but runs only the classical
benchmark; this staged package supersedes it.

## Leakage rules enforced in code

- Unit of independence = leakage group (exact + near-duplicate family), merged with expert `specimen_id` when recorded.
- Outer folds: `StratifiedGroupKFold`, identical for classical and fine-tuning runs (verified by stage 07).
- Hyper-parameters (classical) and epoch count (fine-tuning) are chosen inside the outer-training data only.
- Augmentation only ever touches training images; validation images are untouched originals.
- No test-set score is produced unless a genuinely independent specimen set exists.
