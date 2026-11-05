# Nucleus pipeline — SIT HPC runbook

> **Superseded (2026-11-05):** use the staged package `hpc/nucleus/` and its step-by-step guide
> [`hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md`](../hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md). It adds fine-tuning
> (CE/CORAL/CORN), provenance, resumable array jobs, integrity-checked model comparison and export. The single job below
> still works but runs only the classical benchmark.

**Status:** the HPC was not available for the November 6 delivery. Everything was run on the laptop CPU, and those results
are labelled *local*. This runbook and `scripts/hpc/` are ready for an HPC run once access returns. No HPC result is
claimed until a job has actually run and its outputs have been reviewed.

What the HPC run adds over the laptop run:
- the **full grid**: HistGradientBoosting on every embedding set, which is skipped locally because of CPU time;
- GPU embedding extraction;
- the same command for the **severity** task once expert labels exist.

Package pins are identical to the laptop environment (`scripts/hpc/requirements-nucleus-hpc.txt`), so the numbers can be compared directly.

## 0. Files

| File | Purpose |
|---|---|
| `scripts/hpc/make_nucleus_hpc_bundle.ps1` | Windows: builds `hpc_bundle/cornea_nucleus_hpc_bundle.zip` with code, Nucleus data, the archive, the DINOv2 checkpoint and the torchvision weights |
| `scripts/hpc/nucleus_setup_env.sh` | Login node: creates `.venv_hpc` with the pinned packages; touches nothing system-wide |
| `scripts/hpc/nucleus_preflight.sh` | Read-only checks (packages, GPU, Slurm, data, checkpoints, storage); writes `runs/preflight/nucleus_preflight_*.txt` |
| `scripts/hpc/nucleus_submit.sh` | Safe `sbatch` wrapper: checks the controller and partition, refuses if a `cornea-nucleus` job exists, never cancels other jobs, logs the job ID |
| `scripts/hpc/nucleus_job.sbatch` | The job: preflight → audit → augment → tests → severity gate → condition benchmark `--full-grid` |

## 1. Build and transfer the bundle (workstation)

```powershell
cd E:\cornea
powershell -ExecutionPolicy Bypass -File scripts\hpc\make_nucleus_hpc_bundle.ps1
scp hpc_bundle\cornea_nucleus_hpc_bundle.zip <user>@<sit-login-host>:/scratch/<user>/
ssh <user>@<sit-login-host> "cd /scratch/<user> && sha256sum cornea_nucleus_hpc_bundle.zip && unzip -n cornea_nucleus_hpc_bundle.zip"
```

Compare the printed SHA-256 with `hpc_bundle\cornea_nucleus_hpc_bundle.zip.sha256`. Confirm the live hostname and user with SIT
first; the historical values are in `docs/HPC_RUNBOOK.md`.

## 2. Environment (login node, once)

```bash
cd /scratch/<user>/cornea_nucleus
# module load python/3.12      # only if the cluster requires it
bash scripts/hpc/nucleus_setup_env.sh
```

This uses CPU torch wheels by default. For GPU embedding extraction, first check the driver on a compute node (`srun --gres=gpu:1 nvidia-smi`),
then set `CORNEA_TORCH_INDEX` to the matching CUDA wheel index before running the setup script.

## 3. Preflight (login node)

```bash
source .venv_hpc/bin/activate
export TORCH_HOME=$PWD/hpc_cache/torch
bash scripts/hpc/nucleus_preflight.sh
squeue -u $USER          # review existing jobs; never cancel jobs that are not yours
```

## 4. Submit

```bash
bash scripts/hpc/nucleus_submit.sh                          # defaults: gpu-nodes, 1 GPU, 8 CPU, 24G, 4 h
bash scripts/hpc/nucleus_submit.sh --time=02:00:00 --mem=16G # override to match the live policy
```

The job runs only on a compute node, never on the controller. Its logs go to `runs/slurm/nucleus_<jobid>.out|.err`, and the submission log is
`runs/slurm/submissions.log`; record the job ID there. If Slurm rejects the request, stop and check the live account and partition policy with SIT.
Do not resubmit blindly.

**CPU-only fallback**, the same pipeline without Slurm (this is what was run locally):

```bash
CORNEA_DEVICE=cpu OMP_NUM_THREADS=1 python scripts/nucleus_benchmark.py --task condition --jobs 8 --full-grid --output-root runs_hpc
```

## 5. Bring results back and compare

```bash
cat runs_hpc/LATEST_nucleus_condition.txt        # e.g. runs_hpc/nucleus_condition_<stamp>
tar czf nucleus_hpc_run.tgz runs_hpc/nucleus_condition_* runs_hpc/LATEST_nucleus_condition.txt runs/slurm runs/preflight
```

Copy `nucleus_hpc_run.tgz` back and extract it into the project. Compare `metrics.json` and `model_comparison.csv` with the laptop run
(`runs/LATEST_nucleus_condition.txt`). The numbers for the candidates both runs share should match, because the pins and seeds are
identical. Only export the HPC run (`python scripts/nucleus_export.py --run <run dir>`, then `python scripts/nucleus_reports.py`) if its selected
model differs and the selection is justified. Label any result that comes from the HPC run with its job ID.

## 6. Severity (once labels exist)

After experts complete `datasets/Nucleus/annotations/nucleus_labels.csv`, rebuild the bundle and submit again. The job runs
`--task severity` automatically. Once every class has at least 2 independent groups, it benchmarks the same candidates plus the ordinal
logistic model, with QWK and ordinal MAE.
