# Nucleus HPC runbook for 2026-11-06 (execute only; nothing to write or debug)

Detailed diagnostics for every step: [`NUCLEUS_HPC_EXECUTION_GUIDE.md`](NUCLEUS_HPC_EXECUTION_GUIDE.md) (section numbers in
brackets). 🪟 = Windows workstation, PowerShell, `E:\cornea`. 🔑 = SIT login node, bash. 🎮 = inside a Slurm job.
Never cancel other users' jobs. Never touch drivers or CUDA. Nobody submits anything automatically; you run each command.

## SIT facts verified on 2026-11-06 (these override the generic commands below)

| Item | Verified value / behaviour |
|---|---|
| Login | `ssh gpuuser12@192.168.192.11` (hostname `sitgpumaster`; key auth works from the workstation; the name does not resolve off-campus) |
| Work directory | **No `/scratch`.** Use `WORK=/home/gpuuser12/cornea-work/cornea_nucleus` (NFS `/home`, 1.7 TB free); upload the zip to `/home/gpuuser12/cornea-work/` |
| Node | `sit-gpu`: 2 × **NVIDIA L40 (44.6 GB)**, 96 CPUs, 504 GB RAM; partition `gpu-nodes`, no time limit |
| NVML | `nvidia-smi` fails: *Driver/library version mismatch* (kernel 580.173.02, NVML lib 580.178.04). **CUDA compute works** (torch 2.14.1+cu130 matmul OK). `nucleus_preflight.slurm` treats this as a warning and gates on CUDA. Report the NVML mismatch to SIT admins; do not change drivers |
| Accounting | `sacct` is disabled. Track jobs with `squeue -u $USER`, the logs in `hpc/nucleus/logs/` and `runs_hpc/stages/*.done/.failed` |
| Dependencies | Jobs submitted with `--dependency` showed `InvalidAccount` and stalled. Submit stages **without** `--dependency`, after checking the previous stage's `.done` marker (`submit_pipeline.sh` is therefore not used here). A short-lived `InvalidAccount` reason right after submission resolved by itself |
| Python | system `python3` 3.12.3; `nucleus_setup_env.sh` installed torch 2.14.1+cu130 from the login node (internet available there) |
| Bundle integrity | Any file edited after unzip makes stage 01 fail (`bundle checksum FAILED`). Commit, rebuild and re-upload instead of editing on the cluster |

## Decision at 08:00: do we have expert labels?

| Situation | Track | What you can show at the review |
|---|---|---|
| Mam returned the annotation sheet and the import gate says **OK** | **B (severity)** | Real four-class grouped CV results, the selected model, and the exported severity bundle in CorneaScope |
| No labels, or the gate is still **BLOCKED** | **A (condition pilot)** | End-to-end GPU execution evidence (preflight, fine-tuning, comparison, export) on the *experimental-condition* task, clearly labelled **not severity**. Severity stays truthfully "blocked" in the app |

Never run Track B with guessed labels.

---

## Step 0 (🪟): import labels, only if Mam returned the sheet

Save her file as `E:\cornea\datasets\Nucleus\annotations\returned\nucleus_expert_annotation_sheet_returned.xlsx`.

```powershell
cd E:\cornea
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py datasets\Nucleus\annotations\returned\nucleus_expert_annotation_sheet_returned.xlsx --dry-run
```
- **Success:** `DRY RUN OK`. **Errors** list the exact row; fix them with Mam (never guess a value), then repeat.
- If her answer to Q5 is "per specimen (cornea)", add `--per-specimen` to both commands.

```powershell
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py datasets\Nucleus\annotations\returned\nucleus_expert_annotation_sheet_returned.xlsx
.\.venv_app\Scripts\python.exe scripts\nucleus_augment.py
.\.venv_app\Scripts\python.exe scripts\nucleus_manifests.py
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\validate_dataset.py --task severity --out runs\local_validation.json
```
- `SEVERITY GATE OK` then `DATASET OK` means **Track B**. Note the line `RECOMMENDED outer_folds: N`.
- Exit 2 / `TASK BLOCKED` means **Track A** (the message lists the classes that lack groups).
- If N < 5: edit `hpc\nucleus\config\nucleus_experiment.yaml` → `outer_folds: N` (pre-registered rule, protocol §5).
- `nucleus_augment.py` fills `datasets\Nucleus\augmented\final_train\<class>\` with training-only views. They are training
  copies for inspection; the CV stages regenerate views inside each fold.

## Step 1 (🪟): checkpoints and bundle  [guide 0-1]

```powershell
git status --short          # the bundle records the commit; uncommitted changes are flagged in GIT_COMMIT
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\stage_checkpoints.py --torch-home hpc_cache\torch --verify
powershell -ExecutionPolicy Bypass -File scripts\hpc\make_nucleus_hpc_bundle.ps1
Get-Content hpc_bundle\cornea_nucleus_hpc_bundle.zip.sha256
```
- **Success:** `CHECKPOINTS OK`, then `Bundle: ...`, `Git commit:`, `SHA-256:`.
- `CORRUPT`/`MISSING` → re-run `stage_checkpoints.py` without `--verify` (downloads 4 torchvision weights; DINOv2 is in the repo).

## Step 2 (🪟 → 🔑): transfer and verify  [guide 2]

```powershell
$HPC_USER = "<your SIT user>"; $HPC_HOST = "<SIT login host>"     # historically sitgpumaster
scp hpc_bundle\cornea_nucleus_hpc_bundle.zip hpc_bundle\cornea_nucleus_hpc_bundle.zip.sha256 "${HPC_USER}@${HPC_HOST}:/scratch/${HPC_USER}/"
ssh "${HPC_USER}@${HPC_HOST}"
```
```bash
# 🔑
export WORK=/scratch/$USER/cornea_nucleus
cd /scratch/$USER
sha256sum -c cornea_nucleus_hpc_bundle.zip.sha256            # -> OK
unzip -q -o cornea_nucleus_hpc_bundle.zip
cd $WORK && sha256sum --quiet -c SHA256SUMS.bundle.txt && echo "BUNDLE FILES OK"
cat GIT_COMMIT; df -h $WORK                                   # need ~5 GB free
mkdir -p hpc/nucleus/logs runs_hpc
```

## Step 3 (🔑): cluster health, read-only  [guide 3]

```bash
squeue -u "$USER"                                  # your own jobs only
sinfo -s                                           # confirm the GPU partition name (historically gpu-nodes)
sinfo -p gpu-nodes -N -o "%N %G %c %m %t"          # node, GPUs, CPUs, memory, state (idle/mix/alloc/drain)
srun -p gpu-nodes --gres=gpu:1 -t 00:05:00 nvidia-smi     # driver + "CUDA Version: X.Y"
```
- If the partition has another name, add `--partition=<name>` to **every** `sbatch`/`srun` below.
- `Failed to initialize NVML: Driver/library version mismatch` = the known historical fault. **Stop and report it to SIT
  admins.** Do not attempt fixes. Track A/B classical stages can still run CPU-only (see Step 6 note).

## Step 4 (🔑): environment, once per bundle location  [guide 3]

```bash
cd $WORK
export CORNEA_TORCH_INDEX=https://download.pytorch.org/whl/cu124     # CUDA 12.x driver; use cu118 for 11.8
bash scripts/hpc/nucleus_setup_env.sh                                  # -> "Environment ready"
source .venv_hpc/bin/activate
```

## Step 5: preflight (🔑 then 🎮)  [guide 4]

```bash
bash hpc/nucleus/scripts/00_preflight.sh          # login node: PREFLIGHT OK (CUDA not visible here is normal)
sbatch hpc/nucleus/slurm/nucleus_preflight.slurm  # compute node GPU check, ~1 min
squeue -u "$USER"
sacct -j <JOB_ID> --format=JobID,JobName%22,State,ExitCode,Elapsed
cat hpc/nucleus/logs/nucleus-preflight_<JOB_ID>.out
```
- **Success:** `COMPLETED 0:0`; the log ends `PREFLIGHT OK` and `GPU PREFLIGHT OK` and shows the GPU name and free memory.
- Exit 3 / `NVIDIA-SMI FAILED` → driver/NVML fault on the node (report it). `CUDA NOT visible` → wrong wheel; redo Step 4 with the
  `CORNEA_TORCH_INDEX` matching `nvidia-smi`.

## Step 6: dataset validation (Slurm)  [guide 5]

```bash
# Track B (severity):
sbatch hpc/nucleus/slurm/nucleus_cpu.slurm
# Track A (condition pilot):
sbatch --export=ALL,CORNEA_TASK=condition hpc/nucleus/slurm/nucleus_cpu.slurm
```
- **Success:** `DATASET OK`, `COMPLETED 0:0`, `runs_hpc/stages/01_dataset_validation.done`.
- `FAILED 2:0` + `TASK BLOCKED` = no usable severity labels. Switch to Track A (re-submit the Track A line).

## Step 7: first training jobs (Slurm)  [guide 6-7]

For Track A, add `CORNEA_TASK=condition` to every `--export` (shown in the second block).

```bash
# Track B
sbatch hpc/nucleus/slurm/nucleus_benchmark.slurm                                   # stages 02-04: features, classical grid, DINOv2 embeddings
bash hpc/nucleus/scripts/list_finetune_combos.sh 05                                # shows array indices 0-3
sbatch --array=0-3 --export=ALL,STAGE=05 hpc/nucleus/slurm/nucleus_gpu.slurm       # fine-tuning CE: resnet18, efficientnet_b0, mobilenet_v3_large, convnext_tiny
sbatch --array=0-3 --export=ALL,STAGE=06 hpc/nucleus/slurm/nucleus_gpu.slurm       # ordinal CORAL/CORN (severity only)
```
```bash
# Track A
sbatch --export=ALL,CORNEA_TASK=condition hpc/nucleus/slurm/nucleus_benchmark.slurm
sbatch --array=0-3 --export=ALL,STAGE=05,CORNEA_TASK=condition hpc/nucleus/slurm/nucleus_gpu.slurm
```
- One GPU at a time if the policy demands it: `--array=0-3%1`. Both GPUs: leave as is.
- Or submit the whole chain with dependencies (asks before submitting): `bash hpc/nucleus/scripts/submit_pipeline.sh`.
- **NVML fault but CPUs fine:** stages 02-04 do not need a GPU. Stage 02 falls back to CPU embeddings, and the full
  condition benchmark took 944 s on the laptop CPU. Submit `sbatch --gres=gpu:0 hpc/nucleus/slurm/nucleus_benchmark.slurm`.
  If the scheduler rejects that, ask SIT which CPU partition to use and add `--partition=<it>`. Skip stages 05/06, which
  refuse to run without a GPU, and state this in the review.

**Monitor** [guide 9]:
```bash
squeue -u "$USER"
sacct -u "$USER" -S today --format=JobID,JobName%22,State,ExitCode,Elapsed,MaxRSS,NodeList
ls runs_hpc/stages/; cat runs_hpc/stages/*.failed 2>/dev/null
grep -h "cv done\|selected\|BLOCKED\|FAILED\|Traceback" hpc/nucleus/logs/*.out runs_hpc/*/run.log
```
Re-submitting a failed array index resumes from completed folds: `sbatch --array=<i> --export=ALL,STAGE=05 ...`.

## Step 8: comparison, final model, export  [guide 8]

After all step-7 jobs have finished:
```bash
sbatch hpc/nucleus/slurm/nucleus_final.slurm                        # Track B
sbatch --export=ALL,CORNEA_TASK=condition hpc/nucleus/slurm/nucleus_final.slurm   # Track A
cat runs_hpc/comparison/comparison.md
SEL=$(ls -d runs_hpc/nucleus_*_20*/ | tail -1)                      # classical run folder
python scripts/nucleus_group_bootstrap.py "$SEL/oof_predictions_selected.csv" --task severity    # or --task condition
(cd runs_hpc/export && sha256sum -c nucleus_final_export.zip.sha256)
bash hpc/nucleus/scripts/10_collect_outputs.sh
```
- **Success:** a comparison table, `"passed": true` in the smoke test, `nucleus_final_export.zip: OK`, and the archive path + SHA-256.
- If the selected model is fine-tuned, run the bootstrap on `runs_hpc/nucleus_<task>_ft_<arch>__<head>_cv/oof_predictions.csv` too.

## Step 9 (🪟): download, verify, local inference  [guide 11]

```powershell
cd E:\cornea
scp "${HPC_USER}@${HPC_HOST}:/scratch/${HPC_USER}/cornea_nucleus/nucleus_hpc_outputs_*.tar.gz*" .
$A = (Get-ChildItem nucleus_hpc_outputs_*.tar.gz | Select-Object -Last 1).FullName
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\verify_outputs.py --archive $A
tar -xzf $A
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\verify_outputs.py --manifest runs_hpc\OUTPUT_SHA256SUMS.txt
```
Local inference smoke test of the exported bundle (fresh process):
```powershell
.\.venv_app\Scripts\python.exe -I runs_hpc\export\nucleus_final_export\predict.py --input runs_hpc\export\nucleus_final_export\sample_inputs --output runs\local_inference_check.csv
Get-Content runs\local_inference_check.csv -TotalCount 5
```
**Success:** one row per sample image with the predicted class and per-class probabilities. They must match the cluster's smoke
test (`runs_hpc\export\nucleus_final_export_smoke_test.json`).

**Install into CorneaScope (Track B only, severity bundle):** copy `runs_hpc\export\nucleus_final_export` to
`exports\nucleus_final_export`, after moving the current condition pilot to `exports\nucleus_condition_pilot_export`.
Restart the backend. The Nucleus page then shows severity as available only if the manifest declares `task_id: severity` with the ordered classes.

## Expected outputs

| Path (cluster `$WORK`, mirrored locally after Step 9) | Content |
|---|---|
| `runs_hpc/dataset_validation_<task>.json` | gate, groups per class, recommended folds |
| `runs_hpc/nucleus_<task>_<utc>/` | classical: `metrics.json`, `model_comparison.csv`, `oof_predictions_*.csv`, `fold_assignments.csv`, `confusion_matrix_oof.png`, `run_provenance.json` |
| `runs_hpc/nucleus_<task>_ft_<arch>__<head>_cv/` | fine-tuning: per-fold JSON, OOF predictions, `summary.json`, provenance (GPU) |
| `runs_hpc/comparison/` | cross-family comparison and `selection.json` |
| `runs_hpc/export/nucleus_final_export(.zip, .sha256)` | deployable bundle + smoke test |
| `*_bootstrap.json` | group-level 95% intervals |
| `hpc/nucleus/logs/*.out/.err` | Slurm logs (job IDs in the filenames) |
