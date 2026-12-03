#!/bin/bash
# Slurm batch script: runtime setup, eight-rank launch, coordinated requeue.
# Submit only through `python run.py <mode> --submit`, which exports LE_VJEPA_SCALING_PLAN/LE_VJEPA_SCALING_OUTPUT.
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=2T
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@600
#SBATCH --requeue
set -euo pipefail
umask 0002
# sbatch runs a copy of this script from its spool directory, so BASH_SOURCE does not
# locate the repository; run.py exports the root and sets --chdir to it as well.
repo_root="${LE_VJEPA_SCALING_ROOT:-$PWD}"
cd "$repo_root"
[[ -f "$repo_root/run.py" && -f "$repo_root/config.yaml" ]] || { echo "not the repository root: $repo_root" >&2; exit 2; }
plan="${LE_VJEPA_SCALING_PLAN:?submit through run.py}"
output="${LE_VJEPA_SCALING_OUTPUT:?submit through run.py}"
python="${LE_VJEPA_SCALING_PYTHON:-$repo_root/.venv/bin/python}"
[[ -x "$python" ]] || { echo "missing interpreter: $python (copy or create the environment; see README)" >&2; exit 2; }
[[ -L "$repo_root/.venv" ]] && { echo ".venv must be a real directory, not a symlink" >&2; exit 2; }

# Bound every native thread pool before Python starts; Lance/Tokio/BLAS otherwise multiply across ranks.
export LANCE_CPU_THREADS=1 LANCE_IO_THREADS=1 TOKIO_WORKER_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TMPDIR="${TMPDIR:-/tmp}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.0}"
ulimit -n 65536

# Pinned AMD VA-API user space for the repo-local rocDecode (hardware H.264 decode).
vaapi="$repo_root/native/vaapi-amdgpu-7.2/root/opt/amdgpu/lib/x86_64-linux-gnu"
[[ -r "$vaapi/dri/radeonsi_drv_video.so" && -r "$vaapi/libva.so.2" ]] || { echo 'missing pinned VA-API bundle under native/' >&2; exit 2; }
export LIBVA_DRIVER_NAME=radeonsi LIBVA_DRIVERS_PATH="$vaapi/dri"
export LD_LIBRARY_PATH="$vaapi${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export MASTER_ADDR MASTER_PORT
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
mkdir -p "$output/logs"
echo "[submit] job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} node=$MASTER_ADDR plan=$plan"

# Bootstrap: hash every pinned input and native asset, refuse occupied GPUs.
"$python" run.py verify --plan "$plan" --gpu-guard

# Preemption markers belong to one attempt; archive a leftover ready marker, clear stale requests.
rm -f "$output/.preemption-request"
if [[ -f "$output/.preemption-ready.json" ]]; then
  mv -f "$output/.preemption-ready.json" "$output/preemption-ready-before-restart-${SLURM_RESTART_COUNT:-0}.json"
fi
# Slurm's TERM (ten minutes before the limit, or scancel --signal=TERM --batch) only records a request;
# every rank finishes its current update, agrees, publishes a durable checkpoint, and exits 75.
trap 'touch "$output/.preemption-request"' TERM
srun --cpu-bind=none --gpu-bind=none --kill-on-bad-exit=1 "$python" run.py rank --plan "$plan" &
step_pid=$!
status=0
while true; do
  wait "$step_pid" && status=0 || status=$?
  if ! kill -0 "$step_pid" 2>/dev/null; then break; fi
done
if "$python" run.py ready --output "$output"; then
  job_state=$(squeue --noheader --jobs="$SLURM_JOB_ID" --format=%T)
  if [[ "$job_state" != RUNNING ]]; then
    echo "[submit] checkpoint saved; job state $job_state does not request a local requeue"
    exit "$status"
  fi
  trap '' TERM
  echo "[submit] all ranks published the durable checkpoint; requeueing $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$status"
