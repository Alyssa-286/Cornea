# Nucleus HPC execution guide (SIT HPC)

You run every command in this guide yourself. Nothing here submits jobs automatically. Each step lists **where** it runs,
the **input**, the **expected output**, what **success** looks like and what to do **if it fails**.

| Symbol | Meaning |
|---|---|
| 🪟 | Windows workstation, PowerShell, in `E:\cornea` |
| 🔑 | SIT login / controller node (historically `sitgpumaster`), bash, in `$WORK` |
| 🎮 | runs inside a Slurm job on a GPU compute node (historically `sit-gpu`, partition `gpu-nodes`) |

> **Read this first: what the HPC run can produce today.**
> The research target is four-class severity (`Control < Mild < Moderate < Severe`). **There are 0 expert-verified severity
> labels** (`datasets/Nucleus/annotations/nucleus_labels.csv`). With `task: severity`, stage 01 stops with exit code **2**
> (blocked) and no dependent job starts. That is intended.
>
> - **Track A, available now:** set `CORNEA_TASK=condition` to run the complete GPU pipeline on the exploratory
>   experimental-condition pilot (Control / Hypo / Hypo+Met / Met). It validates the cluster setup end to end and adds
>   the fine-tuned CNNs and the full classical grid. **Its results are not severity results.**
> - **Track B, after annotation:** experts fill `nucleus_labels.csv` (class + annotator + date, plus `specimen_id` where
>   known), you rebuild the bundle (step 1) and run the same commands with the default `task: severity`.
>
> All commands below show Track B (`task: severity`). For Track A, put `CORNEA_TASK=condition` in front of the bash
> commands, or pass `--export=ALL,CORNEA_TASK=condition` to `sbatch`.

Set these once per shell (replace with your live values; the historical account was `gpuuser12`):

```bash
# 🔑 login node
export HPC_USER=<your SIT user>          # e.g. gpuuser12 (historical)
export WORK=/scratch/$HPC_USER/cornea_nucleus
```

```powershell
# 🪟 workstation
$HPC_USER = "<your SIT user>"; $HPC_HOST = "<SIT login host>"     # historically sitgpumaster
```

---

## 0. Before you start (🪟, once)

```powershell
cd E:\cornea
git status                                   # commit or note local changes: the bundle records the commit
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\stage_checkpoints.py --torch-home hpc_cache\torch
```

- **Input:** network access to `download.pytorch.org`. DINOv2-small is already in the repo.
- **Output:** `hpc_cache\torch\hub\checkpoints\{resnet18,efficientnet_b0,mobilenet_v3_large,convnext_tiny}-*.pth` and `hpc_cache\torch\CHECKPOINTS.sha256.json`.
- **Success:** last line `CHECKPOINTS OK`. Every line starts with `ok`.
- **If it fails:** `CORRUPT` means a partial download. Delete that `.pth` file and re-run. `MISSING dinov2_small` means the `exports\_verify_extract` folder is missing; restore it from git.

For Track B, also check the labels before building:

```powershell
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\validate_dataset.py --task severity --out runs\local_validation.json
```

Exit code 0 means the labels are sufficient. `TASK BLOCKED` lists the classes that still need at least 2 independent groups.

## 1. Build the bundle (🪟)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\hpc\make_nucleus_hpc_bundle.ps1
Get-Content hpc_bundle\cornea_nucleus_hpc_bundle.zip.sha256
```

- **Input:** repo, `datasets\Nucleus` (with the labels file), `datasets\archive`, staged weights in `hpc_cache\torch`.
- **Output:** `hpc_bundle\cornea_nucleus_hpc_bundle.zip` and `.zip.sha256`. Inside the zip are `GIT_COMMIT` and `SHA256SUMS.bundle.txt`.
- **Success:** a green `Bundle: ... (about 270 files, ~0.36 GB)` line, then `Git commit:` and `SHA-256:`.
- **If it fails:** `pretrained weight not staged` → run step 0. `missing: <path>` warnings for optional reference folders are harmless.

## 2. Transfer and verify (🪟 → 🔑)

```powershell
scp hpc_bundle\cornea_nucleus_hpc_bundle.zip hpc_bundle\cornea_nucleus_hpc_bundle.zip.sha256 "${HPC_USER}@${HPC_HOST}:/scratch/${HPC_USER}/"
ssh "${HPC_USER}@${HPC_HOST}"
```

Use your existing authorized SSH access (key or the SIT-issued credentials). Never put a password in a script or a file.

```bash
# 🔑
cd /scratch/$HPC_USER
sha256sum -c cornea_nucleus_hpc_bundle.zip.sha256          # -> cornea_nucleus_hpc_bundle.zip: OK
unzip -q -o cornea_nucleus_hpc_bundle.zip                  # creates ./cornea_nucleus
cd $WORK && sha256sum --quiet -c SHA256SUMS.bundle.txt && echo "BUNDLE FILES OK"
cat GIT_COMMIT
df -h $WORK                                                # need ~5 GB free (venv ~3 GB, outputs < 2 GB)
```

- **Success:** `cornea_nucleus_hpc_bundle.zip: OK` and `BUNDLE FILES OK`.
- **If it fails:** any `FAILED` line means a corrupt transfer. Delete the zip and the `cornea_nucleus` folder, then re-copy. To refresh code in an existing `$WORK` while keeping `.venv_hpc` and `runs_hpc`, `unzip -o` over it.

## 3. Environment (🔑, once per bundle location)

First find the GPU driver's CUDA version, then install matching torch wheels into a project-local venv. Nothing system-wide is touched.

```bash
# 🔑 inspect the cluster (read-only)
sinfo -s                                   # live partitions: confirm gpu-nodes (or note the real name)
sinfo -p gpu-nodes -N -o "%N %G %c %m %t"  # nodes, GPUs, CPUs, memory, state
srun -p gpu-nodes --gres=gpu:1 -t 00:05:00 nvidia-smi    # driver + "CUDA Version: X.Y" on the compute node
module avail python 2>&1 | head            # only if the system python3 is < 3.10
```

```bash
# 🔑 create .venv_hpc (CUDA 12.x drivers -> cu124 wheels; CUDA 11.8 drivers -> cu118)
cd $WORK
# module load python/3.12                  # only if needed
export CORNEA_TORCH_INDEX=https://download.pytorch.org/whl/cu124
bash scripts/hpc/nucleus_setup_env.sh
```

- **Input:** internet on the login node (pip). Compute nodes need no network.
- **Output:** `$WORK/.venv_hpc`, and a final line `Environment ready`.
- **Success:** the script prints `torch 2.14.1+cu124 cuda False`. CUDA shows False on the login node, which is normal.
- **If it fails:** `Python >= 3.10 required` → `module load` a newer python. If no wheel matches the torch version for your CUDA, choose the closest supported index (`cu121`, `cu118`). **Never** change drivers or the system CUDA. If the driver itself is too old for any torch 2.14 wheel, ask the SIT admins, or run with CPU wheels (`CORNEA_TORCH_INDEX=https://download.pytorch.org/whl/cpu`). The fine-tuning jobs refuse to start without a GPU.

## 4. Preflight (🔑, then 🎮)

```bash
# 🔑
cd $WORK && source .venv_hpc/bin/activate
bash hpc/nucleus/scripts/00_preflight.sh
squeue -u $USER                                    # your existing jobs - never cancel jobs that are not yours
```

- **Output:** `runs/preflight/nucleus_preflight_<utc>.txt` and `runs_hpc/stages/00_preflight.done`.
- **Success:** `PREFLIGHT OK`, `CHECKPOINTS OK`, every dataset line shows `ok`. On the login node `CUDA NOT visible` is expected.
- **If it fails:** `MISSING ... checkpoint` → bundle built without step 0. A packages line with `ImportError` → rerun step 3.

The GPU part of the preflight runs on a compute node (it also proves the venv works there):

```bash
# 🔑 -> 🎮 (interactive, 5 minutes)
srun -p gpu-nodes --gres=gpu:1 -c 2 --mem=4G -t 00:05:00 bash -lc \
  "cd $WORK && CORNEA_REQUIRE_GPU=1 .venv_hpc/bin/python hpc/nucleus/scripts/cuda_check.py"
```

- **Success:** `CUDA matmul OK on <GPU name>` and the JSON shows `"cuda_available": true` with the GPU memory.
- **If it fails:** `CUDA NOT visible` on the compute node means a wheel/driver mismatch. Compare `torch_cuda_build` in the JSON with the `nvidia-smi` CUDA version and reinstall with the right `CORNEA_TORCH_INDEX` (step 3). If `srun` is rejected, your account/partition limits differ: check `sacctmgr show assoc user=$USER` and add `--account=...` or `--partition=...` to every `sbatch` below.

## 5. Dataset validation (🔑 → Slurm)

```bash
# 🔑 (submit from $WORK - every Slurm script expects the repo root as submit directory)
cd $WORK
sbatch hpc/nucleus/slurm/nucleus_cpu.slurm                     # Track B
sbatch --export=ALL,CORNEA_TASK=condition hpc/nucleus/slurm/nucleus_cpu.slurm   # Track A
```

- **Runs:** stage 00 (again, on the node) and stage 01.
- **Output:** `runs_hpc/dataset_validation_<task>.json`, `runs_hpc/stages/01_dataset_validation.{done|blocked|failed}`, logs `hpc/nucleus/logs/nucleus-prep_<jobid>.out|.err`.
- **Success:** `DATASET OK` and job state `COMPLETED`, exit `0:0`.
- **Blocked (Track B without labels):** `TASK BLOCKED (expert severity labels insufficient)`, state `FAILED`, exit `2:0`. Nothing is broken; finish the annotation first.
- **If it fails (exit 1):** `bundle checksum FAILED` or `sha256_mismatch` → re-transfer. `invalid_values` → fix typos in the label file (only `Control/Mild/Moderate/Severe`).

## 6. Features, classical benchmark and DINOv2 embeddings (Slurm, 🎮)

```bash
# 🔑
sbatch hpc/nucleus/slurm/nucleus_benchmark.slurm
```

- **Runs:** stage 02 (frozen-encoder features on the GPU) → stage 03 (classical grid on 8 CPUs) → stage 04 (DINOv2 export). Requested time: 6 h. The full grid includes HistGradientBoosting on the 768-d embeddings, which is the slow part.
- **Output:**
  - `runs_hpc/features_manifest_<task>.json`, `runs_hpc/nucleus_feature_cache/features_*.npz`
  - `runs_hpc/nucleus_<task>_<utc>/` with `metrics.json`, `model_comparison.csv/.json`, `oof_predictions_*.csv`, `per_class_metrics_all.csv`, `fold_assignments.csv`, `selected_pipeline.pkl`, `confusion_matrix_oof.png`, `run_provenance.json`, `COMPLETE`
  - `runs_hpc/LATEST_nucleus_<task>.txt`, `runs_hpc/embeddings/<task>_dinov2_small_embeddings.npz/.json`
- **Success:** the log ends with `selected <feature_set>/<model>: outer macro-F1 ...`, then the export JSON. Stage markers `02/03/04 *.done`.
- **If it fails:** re-submitting is safe, because the feature cache is reused. `TIMEOUT` → `sbatch --time=12:00:00 ...`, or set `classical.full_grid: false` in the config. `oom-kill` → `--mem=48G`.

## 7. Fine-tuning (Slurm array, 🎮)

```bash
# 🔑 list the combinations (array index = line number starting at 0)
source .venv_hpc/bin/activate
bash hpc/nucleus/scripts/list_finetune_combos.sh 05     # resnet18 ce / efficientnet_b0 ce / mobilenet_v3_large ce / convnext_tiny ce
bash hpc/nucleus/scripts/list_finetune_combos.sh 06     # severity only: resnet18 coral / resnet18 corn / efficientnet_b0 coral / efficientnet_b0 corn

sbatch --array=0-3 --export=ALL,STAGE=05 hpc/nucleus/slurm/nucleus_gpu.slurm      # transfer learning (CE)
sbatch --array=0-3 --export=ALL,STAGE=06 hpc/nucleus/slurm/nucleus_gpu.slurm      # ordinal heads (Track B only)
# one GPU at a time if the policy requires it:  --array=0-3%1
```

- **Runs:** each array task trains one architecture/head over 3 repeats × 5 group folds. Epochs are chosen by early stopping on an inner group hold-out inside the training fold. Mixed precision runs on the GPU.
- **Output per combination:** `runs_hpc/nucleus_<task>_ft_<arch>__<head>_cv/` with `folds/seed*_fold*.json` (each fold written atomically), `oof_predictions.csv`, `summary.json`, `fold_assignments.csv`, `config.json`, `run_provenance.json` (GPU name and memory), `run.log`, `COMPLETE`.
- **Success:** the log ends with `cv done: macro-F1 ... | balanced acc ...`. Marker `05_transfer_learning_<i>.done`.
- **If it fails:** re-submit the same array index (e.g. `--array=2`). It resumes from completed folds and from the last epoch checkpoint (`*.ckpt.pt`). `CUDA NOT visible` → step 4 GPU check. `CUDA out of memory` (ConvNeXt) → set `finetune.batch_size: 8` in the config and re-submit that index.

## 8. Comparison, final training, export (Slurm, 🎮)

Submit after every job from steps 6 and 7 has finished (`squeue -u $USER` is empty for them):

```bash
# 🔑
sbatch hpc/nucleus/slurm/nucleus_final.slurm
# if one fine-tuning combination failed for good and you accept comparing without it:
sbatch --export=ALL,ALLOW_PARTIAL=1 hpc/nucleus/slurm/nucleus_final.slurm
```

- **Runs:** stage 07 refuses to compare runs that differ in task, data/label checksums or outer folds. It then selects by mean outer-fold macro-F1; ties within 0.01 go to the simpler model. Stage 08 retrains a fine-tuned winner on all labelled originals using the median CV epoch; a classical winner was already fitted in stage 03. Stage 09 exports and runs a fresh-process inference test.
- **Output:** `runs_hpc/comparison/{model_comparison_all.csv,.json,selection.json,comparison.md}`, `runs_hpc/nucleus_<task>_ft_<arch>__<head>_final/model_final.pt` (deep-learning winner only), `runs_hpc/export/nucleus_final_export/`, `nucleus_final_export.zip`, `.zip.sha256`, `nucleus_final_export_smoke_test.json`.
- **Success:** the log prints the comparison table, `"passed": true`, and `nucleus_final_export.zip: OK`.
- **If it fails:** `COMPARISON REFUSED: ... folds differ` → one run used another config. Re-run that stage with the current config. `not the overall selection` (rare classical tie edge case) → send me the log; do not export by hand.

**Optional:** submit everything at once with dependencies (asks before submitting; a blocked stage 01 stops the chain):

```bash
bash hpc/nucleus/scripts/submit_pipeline.sh
```

## 9. Monitoring (🔑)

```bash
squeue -u $USER                                                     # pending/running jobs
sacct -u $USER -S today --format=JobID,JobName%22,State,ExitCode,Elapsed,MaxRSS,NodeList
sacct -j <JOB_ID> --format=JobID,JobName%22,State,ExitCode,Elapsed  # one job (array tasks show as <id>_<i>)
scontrol show job <JOB_ID>                                          # reason for PENDING (Resources / Priority / QOSMax...)
tail -f hpc/nucleus/logs/nucleus-finetune_<ARRAY_ID>_<i>.out        # live log
ls runs_hpc/stages/                                                 # *.done / *.failed / *.blocked / *.running
cat runs_hpc/stages/*.failed 2>/dev/null                            # which stage failed, exit code, job id
grep -h "cv done\|selected\|BLOCKED\|FAILED\|Traceback" hpc/nucleus/logs/*.out runs_hpc/*/run.log
nvidia-smi                                                          # only inside an srun/salloc on the node
```

Cancel only your own job, and only if needed: `scancel <JOB_ID>`. Never cancel other users' jobs.

## 10. Verify outputs before downloading (🔑)

```bash
cat runs_hpc/comparison/comparison.md
python -c "import json;print(json.load(open('runs_hpc/export/nucleus_final_export_smoke_test.json'))['smoke_test'])"
(cd runs_hpc/export && sha256sum -c nucleus_final_export.zip.sha256)
grep -l '"cuda_available": true' runs_hpc/*/run_provenance.json | head      # GPU evidence per run
bash hpc/nucleus/scripts/10_collect_outputs.sh                              # -> $WORK/nucleus_hpc_outputs_<task>_<utc>.tar.gz + .sha256
```

- **Success:** a smoke test with `'passed': True`, a zip that reports `OK`, and an archive path plus SHA-256 printed at the end.

## 11. Download and verify (🪟)

```powershell
cd E:\cornea
scp "${HPC_USER}@${HPC_HOST}:/scratch/${HPC_USER}/cornea_nucleus/nucleus_hpc_outputs_*.tar.gz*" .
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\verify_outputs.py --archive (Get-ChildItem nucleus_hpc_outputs_*.tar.gz | Select-Object -Last 1).FullName
tar -xzf (Get-ChildItem nucleus_hpc_outputs_*.tar.gz | Select-Object -Last 1).FullName
.\.venv_app\Scripts\python.exe hpc\nucleus\scripts\verify_outputs.py --manifest runs_hpc\OUTPUT_SHA256SUMS.txt
```

- **Output:** `E:\cornea\runs_hpc\...` and `E:\cornea\hpc\nucleus\logs\...` (both git-ignored).
- **Success:** `OK archive ...`, `N/N files verified`, the selection line, and `VERIFIED`.
- **If it fails:** re-download. If the cluster copy is also bad, re-run `10_collect_outputs.sh` there.

Then hand back to me (the next session): the extracted `runs_hpc/` folder, `hpc/nucleus/logs/`, and the job IDs from
`hpc/nucleus/logs/submissions.log` or your notes. I will review the logs and folds, check integrity, confirm the selection,
integrate `runs_hpc/export/nucleus_final_export` into CorneaScope (`exports/nucleus_final_export`, moving the condition pilot
to `exports/nucleus_condition_pilot_export`), and write the final demo report.

## Appendix A - resource requests (edit with sbatch flags, not the files)

| Job | Script | GPU | CPUs | Memory | Time |
|---|---|---|---|---|---|
| prep | `nucleus_cpu.slurm` | 0 | 4 | 8G | 0:30 |
| classical | `nucleus_benchmark.slurm` | 1 | 8 | 24G | 6:00 |
| fine-tune (per array task) | `nucleus_gpu.slurm` | 1 | 4 | 16G | 8:00 |
| final | `nucleus_final.slurm` | 1 | 4 | 16G | 3:00 |

These are upper bounds for about 60-80 images. Lower them if the queue policy favours short jobs; the jobs resume.

## Appendix B - what each job records

`run_provenance.json` in every run folder records the git commit (from `GIT_COMMIT`), the SHA-256 of the image manifest and the
label file, Python and package versions, host, Slurm job / array IDs, partition, GPU name, memory and driver, seeds, config and
the exact command. `nucleus_experiment.used.yaml` is the config the stages actually read. Stage markers carry job ID, exit code and time.
