#!/usr/bin/env bash
# Independent t=0 geometry audit using the release's cached USD and Python FCL.
set -eu
cd "$(dirname "$0")"
C=/dev/shm/arx2-real2sim-cache/3113604f7d890a48
PX="$C/rootfs/mnt/workspace/zyc/real2sim_grind_solid_20261104/tools/lib/python3.12/site-packages"
export PYTHONHOME="$C/rootfs/usr/local"
export PYTHONPATH="$C/rootfs/mnt/workspace/zyc/real2sim_grind_motion_v2_20261104:$PX:$C/isaac/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$C/rootfs/usr/local/lib:$C/compat/usr/lib/x86_64-linux-gnu"
export TBB_NUM_THREADS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=4
"$C/rootfs/usr/local/bin/python3.12" -Bu verify_collisions.py "$@"
