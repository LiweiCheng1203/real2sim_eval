#!/usr/bin/env bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
if [[ "$1" == align ]]; then
  exec /dev/shm/sam3_env/.venv/bin/python -Bu "$A/render_logged_v1.py" "$@"
fi
rt=/dev/shm/arx2-real2sim-cache/3113604f7d890a48
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONHOME="$rt/rootfs/usr/local"
export LD_LIBRARY_PATH="$rt/compat/usr/lib/x86_64-linux-gnu:$PYTHONHOME/lib"
export PYTHONPATH="$rt/rootfs/mnt/workspace/zyc/real2sim_grind_solid_20261104/tools/lib/python3.12/site-packages:$rt/isaac/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=3
export WARP_CACHE_PATH=/dev/shm/r2se_grind_build/warp
exec "$PYTHONHOME/bin/python3.12" -Bu "$A/render_logged_v1.py" "$@"
