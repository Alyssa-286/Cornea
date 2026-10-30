#!/usr/bin/env bash
set -u
REMOTE_ROOT="/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0"
PROJECT_ROOT="$REMOTE_ROOT/project_final"
PYTHON="$PROJECT_ROOT/.venv_clean/bin/python"
LOG_DIR="$REMOTE_ROOT/logs"
RESULTS="$REMOTE_ROOT/results"
ARCHIVE="$PROJECT_ROOT/drive-download-20261026T090122Z-1-001.zip"
mkdir -p "$LOG_DIR" "$RESULTS"
cd "$PROJECT_ROOT" || exit 90
export PYTHONPATH="$PROJECT_ROOT/src"
export CORNEA_TRAINING_HARDWARE="SIT compute node sit-gpu; CPU-only training because nvidia-smi reported NVIDIA driver/library mismatch; no usable CUDA runtime"
export CORNEA_ARCHIVE="$ARCHIVE"
export CORNEA_OUTPUT_ROOT="$RESULTS"
printf "campaign_started_utc=%s\ncompute_host=%s\npython=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname -f 2>/dev/null || hostname)" "$("$PYTHON" --version 2>&1)" > "$LOG_DIR/campaign_summary.txt"
"$PYTHON" "$LOG_DIR/prebench_smoke.py" --project-root "$PROJECT_ROOT" --archive "$ARCHIVE" --output-dir "$RESULTS/prebenchmark_smoke_cleanenv" > "$LOG_DIR/prebenchmark_smoke_cleanenv.log" 2>&1
rc=$?
printf "prebenchmark_smoke_exit_code=%s\n" "$rc" >> "$LOG_DIR/campaign_summary.txt"
cat "$LOG_DIR/prebenchmark_smoke_cleanenv.log"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
"$PYTHON" -m pytest -q "$PROJECT_ROOT/tests" > "$LOG_DIR/pytest.log" 2>&1
rc=$?
printf "pytest_exit_code=%s\n" "$rc" >> "$LOG_DIR/campaign_summary.txt"
cat "$LOG_DIR/pytest.log"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
"$PYTHON" "$PROJECT_ROOT/scripts/audit_dataset.py" --archive "$ARCHIVE" --project-root "$PROJECT_ROOT" > "$LOG_DIR/audit.log" 2>&1
rc=$?
printf "audit_exit_code=%s\n" "$rc" >> "$LOG_DIR/campaign_summary.txt"
cat "$LOG_DIR/audit.log"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
"$PYTHON" "$PROJECT_ROOT/scripts/train_severity.py" --archive "$ARCHIVE" --project-root "$PROJECT_ROOT" > "$LOG_DIR/severity.log" 2>&1
severity_rc=$?
printf "severity_exit_code=%s\n" "$severity_rc" >> "$LOG_DIR/campaign_summary.txt"
cat "$LOG_DIR/severity.log"
if [ "$severity_rc" -ne 0 ] && [ "$severity_rc" -ne 2 ]; then exit "$severity_rc"; fi
"$PYTHON" "$PROJECT_ROOT/scripts/train_group_pilot.py" --archive "$ARCHIVE" --project-root "$PROJECT_ROOT" --output-root "$RESULTS" > "$LOG_DIR/training.log" 2>&1
training_rc=$?
printf "training_exit_code=%s\n" "$training_rc" >> "$LOG_DIR/campaign_summary.txt"
tail -n 60 "$LOG_DIR/training.log"
if [ "$training_rc" -eq 0 ]; then
  "$PYTHON" "$LOG_DIR/validate_candidate_results.py" --results-root "$RESULTS" --output "$LOG_DIR/candidate_validation.json" > "$LOG_DIR/candidate_validation.log" 2>&1
  validation_rc=$?
  printf "candidate_validation_exit_code=%s\n" "$validation_rc" >> "$LOG_DIR/campaign_summary.txt"
  cat "$LOG_DIR/candidate_validation.log"
  if [ "$validation_rc" -ne 0 ]; then training_rc="$validation_rc"; fi
fi
printf "finished_utc=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG_DIR/campaign_summary.txt"
find "$RESULTS" -maxdepth 1 -type d -name 'pamr_group_pilot_*' -print >> "$LOG_DIR/campaign_summary.txt"
cat "$LOG_DIR/campaign_summary.txt"
exit "$training_rc"

