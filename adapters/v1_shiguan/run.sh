#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cache=/dev/shm/arx2-real2sim-cache/3113604f7d890a48
export PYTHONHOME="$cache/rootfs/usr/local"
export LD_LIBRARY_PATH="$cache/compat/usr/lib/x86_64-linux-gnu:$PYTHONHOME/lib"
export PYTHONPATH="$cache/rootfs/mnt/workspace/zyc/real2sim_grind_solid_20261104/tools/lib/python3.12/site-packages:$cache/isaac/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2
exec "$PYTHONHOME/bin/python3.12" -Bu "$@"
