# Nucleus HPC readiness report (2026-11-05)

## 1. GO / NO-GO

| # | GO condition | Status | Evidence |
|---|---|---|---|
| 1 | Four classes have verified expert labels | **NO** | 0 / 81 (`nucleus_label_manifest.csv`) |
| 2 | Explicit label mapping | YES (code) | Exactly `Control < Mild < Moderate < Severe`; importer rejects anything else |
| 3 | Number of independent groups known | PARTIAL | 77 duplicate families known; corneas not recorded (1-3 per condition per the slides) |
| 4 | No uncontrolled duplicate leakage | YES | SHA-256 + pHash/dihedral correlation families; one family = one fold; tests assert it |
| 5 | Group-aware folds constructible | YES (code) / NO (data) | StratifiedGroupKFold over merged specimen and leakage groups; needs ≥ 2 groups per class |
| 6 | Training uses the severity task | YES | `cornea_ml.nucleus.tasks.load_task("severity")` shared by all entry points; config default `task: severity` |
| 7 | Checkpoints available and verified | YES (local) | `stage_checkpoints.py --verify` → `CHECKPOINTS OK` in the previous session; DINOv2 pinned in the repo |
| 8 | Environment and Slurm pass preflight | NOT RUN ON SIT | Local bash dry run of stages 01-10 passed (previous session); `nucleus_preflight.slurm` added |
| 9 | Model comparison configured | YES | Stage 07, fold-identity and checksum checks |
| 10 | Export and inference tested | YES (local) | Fresh-process smoke tests pass (classical and fine-tuned paths) |

**Decision: <BLOCKED — EXPERT LABELS / DATA SUPPORT REQUIRED>.** The pipeline is ready. The data is not. If labels arrive
and pass the import gate, conditions 1, 3 and 5 can turn green within minutes (runbook Step 0).

## 2. HPC package inventory

| Item | Path |
|---|---|
| Config | `hpc/nucleus/config/nucleus_experiment.yaml` |
| Stage scripts 00-10 (+ shared helpers) | `hpc/nucleus/scripts/` |
| Slurm | `nucleus_preflight.slurm` (new, GPU check), `nucleus_cpu.slurm` (00+01), `nucleus_benchmark.slurm` (02-04), `nucleus_gpu.slurm` (05/06 arrays), `nucleus_final.slurm` (07-09) |
| Environment | `hpc/nucleus/requirements-hpc.txt`, `environment.yml`, `scripts/hpc/nucleus_setup_env.sh` |
| Bundle builder | `scripts/hpc/make_nucleus_hpc_bundle.ps1` (GIT_COMMIT + per-file SHA-256) |
| Output collection and verification | `10_collect_outputs.sh`, `verify_outputs.py` |
| Runbooks | `hpc/nucleus/NUCLEUS_HPC_TOMORROW_RUNBOOK.md` (follow this), `NUCLEUS_HPC_EXECUTION_GUIDE.md` (diagnostics) |

Each job records git commit, the used config, manifest and label SHA-256, seeds, package versions, host, Slurm IDs, GPU name,
memory and driver, and exit code. Stage markers (`.done/.failed/.blocked`) make reruns resumable. Fine-tuning resumes
per fold and per epoch. Compute nodes need no network (weights staged and checksummed).

## 3. Dependency map

```
00 preflight ─► 01 validation (exit 2 = blocked, stops the chain)
                 ├─► 02 features ─► 03 classical grid ─► 04 DINOv2 export ─┐
                 ├─► 05 fine-tune CE (array 0-3) ───────────────────────────┤
                 └─► 06 ordinal CORAL/CORN (array 0-3, severity only) ──────┴─► 07 compare ─► 08 final ─► 09 export ─► 10 collect
```

## 4. Known HPC risks

- **NVIDIA driver/NVML mismatch (historical):** caught by `nucleus_preflight.slurm` (exit 3). Do not fix drivers; report it
  to the SIT admins. The classical stages can run on CPU.
- **Partition/account names may have changed:** check with `sinfo -s` and add `--partition/--account` flags.
- **Torch wheel vs driver CUDA:** choose `CORNEA_TORCH_INDEX` from `nvidia-smi`.

## 5. Reproducibility checklist (CLAIM 2024 / TRIPOD+AI items, applied by analogy)

| Item | Where addressed | Status |
|---|---|---|
| Study design, objective, hypotheses | Protocol §1 | done |
| Data source, dates, inclusion/exclusion | Dataset audit; protocol §2 | done |
| Unit of analysis and independence | Dataset audit (hierarchy) | done; corneas missing |
| Reference standard, annotators, instructions | Annotation guidelines; importer | ready, **labels pending** |
| Inter-rater agreement | QWK between graders if a second grader exists | pending |
| Preprocessing and augmentation | Protocol §3-4; exported config | done |
| Partitioning (group-aware, no test leakage) | Protocol §5; stage 07 checks | done |
| Model description and training details | Rationale; run configs | done |
| Hyperparameter selection inside folds | Protocol §5 | done |
| Metrics, uncertainty | Protocol §6; group bootstrap | done |
| Sample size justification | Gate ≥ 2 / recommended ≥ 5 groups per class; pilot framing | stated |
| Missing data handling | Unlabelled/ungraded excluded, counted | done |
| Confounds (objective, session) | Magnification-only baseline; audit | done |
| External validation | none possible yet | limitation |
| Code, software versions, data checksums | provenance JSON; requirements pins; SHA-256 manifests | done |
| Model availability / intended use | Export bundle + model card; app gating | done |

Following these items supports transparent reporting. It does not by itself make the study publishable. Publication needs
labels, corneas and external validation.
