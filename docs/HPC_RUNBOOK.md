# SIT HPC runbook

SIT host, account, partition, GPU, and package details in older notes are historical. The run scripts verify the live environment and make no scheduler-account or cluster configuration changes.

## 1. Transfer the project and ZIP

From PowerShell on the workstation, after confirming the current SIT login hostname and access with the cluster administrator. This bundles only the code, documentation, tests, configuration, and requested ZIP; it does not copy the separate extracted microscopy folders or the larger CZI collection:

```powershell
Set-Location E:\cornea
$BundlePath = Join-Path $env:TEMP 'cornea_hpc_bundle.zip'
$SelectedFiles = @('.\src', '.\scripts', '.\configs', '.\tests', '.\README.md', '.\docs', '.\pyproject.toml', '.\requirements.txt', '.\requirements-optional-embeddings.txt', '.\datasets\archive\drive-download-20261026T090122Z-1-001.zip')
Compress-Archive -Path $SelectedFiles -DestinationPath $BundlePath -Force
scp $BundlePath gpuuser12@sitgpumaster:/scratch/gpuuser12/cornea_hpc_bundle.zip
ssh gpuuser12@sitgpumaster 'mkdir -p /scratch/gpuuser12/cornea_hybrid_20261026 && unzip -n /scratch/gpuuser12/cornea_hpc_bundle.zip -d /scratch/gpuuser12/cornea_hybrid_20261026'
```

If the connection uses the historical hostname, verify it resolves before transfer. After extraction, the archive path is `/scratch/gpuuser12/cornea_hybrid_20261026/drive-download-20261026T090122Z-1-001.zip`. Keep outputs on storage with sufficient quota and free space.

## 2. Non-destructive live preflight

Login to the controller, then:

```bash
cd /scratch/gpuuser12/cornea_hybrid_20261026
export CORNEA_ARCHIVE=/scratch/gpuuser12/cornea_hybrid_20261026/drive-download-20261026T090122Z-1-001.zip
export CORNEA_OUTPUT_ROOT=/scratch/gpuuser12/cornea_hybrid_20261026/runs
bash scripts/hpc_preflight.sh
```

Review `runs/preflight/hpc_preflight_*.txt` for host, Python/package versions, scheduler response, `gpu-nodes` partition and `sit-gpu` node, queued jobs for the current user, dataset readability, free storage, checkpoint availability, GPU visibility if already on a compute node, and repository state. Run `scontrol ping`, `sinfo -p gpu-nodes -N`, and `squeue -u gpuuser12` directly if a specific live result needs review. The controller is not a training GPU.

## 3. Launch one verified `srun` allocation

After the audit and local smoke check pass, from the controller:

```bash
cd /scratch/gpuuser12/cornea_hybrid_20261026
export CORNEA_ARCHIVE=/scratch/gpuuser12/cornea_hybrid_20261026/drive-download-20261026T090122Z-1-001.zip
export CORNEA_OUTPUT_ROOT=/scratch/gpuuser12/cornea_hybrid_20261026/runs
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[classical,test]'
bash scripts/hpc_preflight.sh
bash scripts/run_hpc_training.sh
```

The launch script checks `srun`, controller health, `gpu-nodes`, existing `cornea-pilot` jobs, and existing run folders before launch. It audits the archive and runs the tests before writing the severity blocker and requesting one GPU with a configurable CPU/memory/time request. It does not set an account. To resume an in-progress run, export `CORNEA_RESUME_RUN` to that run directory. To start a separate run when an older pilot run exists, export `CORNEA_ALLOW_NEW_RUN=1`; outputs still receive unique IDs. If Slurm rejects the request, stop and review the live account/partition policy with SIT support; do not submit repeated blind requests or switch to an unverified `sbatch` command.

Resource variables can be adjusted to the live policy:

```bash
export CORNEA_CPUS=4
export CORNEA_MEMORY=16G
export CORNEA_TIME=02:00:00
```

## Pretrained weights

Checkpoint downloads are disabled by default. Copy a legally usable, compatible checkpoint into the project checkpoint directory, record its provider, identifier, immutable revision, SHA-256, preprocessing, and license, then verify it on the compute node. The current pipeline uses frozen embeddings only when an embedding backend has been added and successfully detected. Do not run a random-initialized vision model on this small dataset.

## Current access status

No remote SIT execution is claimed until `hpc_preflight.sh` has been run on the cluster and its output is reviewed. Local CPU results must be labeled as local.
