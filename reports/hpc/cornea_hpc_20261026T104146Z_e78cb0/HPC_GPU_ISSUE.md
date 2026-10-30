# HPC issue for the SIT cluster administrator — NVIDIA driver/library mismatch on `sit-gpu`

**Status:** open. **Reported by:** OP-116 cornea campaign `cornea_hpc_20261026T104146Z_e78cb0`, observed 2026-10-26 (UTC).

## Symptom
Seen on `sit-gpu` (partition `gpu-nodes`) inside a Slurm allocation. The `sitgpumaster` controller has no working driver
either (`NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver`), but it is not a training node.
Output on `sit-gpu`:

```
$ nvidia-smi
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 580.178

$ cat /proc/driver/nvidia/version
NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.173.02  Tue Jun 23 08:38:17 UTC 2026
```

The loaded kernel module (580.173.02) and the installed user-space driver/NVML (580.178) differ. In PyTorch,
`torch.cuda.is_available()` returned `False`.

## Likely cause and fix (administrator only)
This pattern usually follows a driver package upgrade that was not followed by a module reload or reboot. Typical
remedies are either of the following:
- reboot `sit-gpu`;
- unload and reload the `nvidia*` kernel modules once no GPU jobs are running.

If neither works, reinstall a consistent driver version. The decision belongs to the administrator.

## What this campaign did and did not do
- No NVIDIA driver, CUDA package, kernel module or system configuration was changed.
- All work ran as CPU-only Slurm jobs. Job 3538 (DINOv2 + nested CV) used 8 CPUs and 16 GB; job 3540 (export) used
  4 CPUs and 8 GB. No `--gres` request was made, and other users' and other projects' queued jobs were left untouched.
- GPU work can resume after `nvidia-smi` works and `torch.cuda.is_available()` is `True`. For this pilot no GPU is
  required: DINOv2-small embedding of 64 images takes about 2 s on CPU.
