#!/usr/bin/env bash
# OPTIONAL convenience: submit the whole pipeline as a dependency chain (run it yourself on the login node, repo root).
#   bash hpc/nucleus/scripts/submit_pipeline.sh            # prints each sbatch command, asks before submitting
#   bash hpc/nucleus/scripts/submit_pipeline.sh --yes      # no prompt
# Chain: prep -> classical -> finetune(05) [+ ordinal(06) for severity] -> final. afterok means a failed or blocked stage
# stops everything after it. Never cancels or touches other jobs. Extra sbatch flags: SBATCH_EXTRA="--account=xyz".
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
for c in sbatch squeue sinfo; do command -v "$c" >/dev/null || { echo "$c not found: run on the SIT login node" >&2; exit 2; }; done
PY="${CORNEA_VENV:-$REPO_ROOT/.venv_hpc}/bin/python"
export CORNEA_PYTHON="$PY"
TASK="$("$PY" hpc/nucleus/scripts/cfg.py task)"
n05=$(bash hpc/nucleus/scripts/list_finetune_combos.sh 05 | wc -l)
n06=$(bash hpc/nucleus/scripts/list_finetune_combos.sh 06 | wc -l)
extra=(${SBATCH_EXTRA:-})
echo "task=$TASK | fine-tune combos: stage05=$n05 stage06=$n06 | your current jobs (left untouched):"
squeue -u "$USER" || true
if [[ "${1:-}" != "--yes" ]]; then read -r -p "Submit the chain? [y/N] " ans; [[ "$ans" == "y" ]] || { echo "nothing submitted"; exit 0; }; fi
j1=$(sbatch --parsable "${extra[@]}" hpc/nucleus/slurm/nucleus_cpu.slurm)
j2=$(sbatch --parsable "${extra[@]}" --dependency=afterok:$j1 hpc/nucleus/slurm/nucleus_benchmark.slurm)
j3=$(sbatch --parsable "${extra[@]}" --dependency=afterok:$j1 --array=0-$((n05-1)) --export=ALL,STAGE=05 hpc/nucleus/slurm/nucleus_gpu.slurm)
deps="afterok:$j2:$j3"
if (( n06 > 0 )); then
  j4=$(sbatch --parsable "${extra[@]}" --dependency=afterok:$j1 --array=0-$((n06-1)) --export=ALL,STAGE=06 hpc/nucleus/slurm/nucleus_gpu.slurm)
  deps="$deps:$j4"
fi
j5=$(sbatch --parsable "${extra[@]}" --dependency=$deps hpc/nucleus/slurm/nucleus_final.slurm)
mkdir -p hpc/nucleus/logs
echo "$(date -u +%FT%TZ) task=$TASK prep=$j1 classical=$j2 finetune05=$j3 ordinal06=${j4:-none} final=$j5" | tee -a hpc/nucleus/logs/submissions.log
echo "monitor: squeue -u \$USER ; sacct -j $j1,$j2,$j3,${j4:+$j4,}$j5 --format=JobID,JobName%22,State,ExitCode,Elapsed"
