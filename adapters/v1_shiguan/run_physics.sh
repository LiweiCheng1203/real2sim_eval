#!/usr/bin/env bash
# Isolated Isaac Sim physics-only probe. No state is written to the source/runtime trees.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CACHE=/dev/shm/arx2-real2sim-cache/3113604f7d890a48
BASE=/mnt/data/clw/scenes/shiguan/versions/2026-12-03_shiguan_policy_rollout_render_v2/physics
work=$(mktemp -d /tmp/r2se_phys_shiguan.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export PXR_WORK_THREAD_LIMIT=2 OPENCV_FOR_THREADS_NUM=1 TBB_NUM_THREADS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
export PYTHONHOME="$CACHE/rootfs/usr/local" PYTHONPATH="$CACHE/isaac/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$PYTHONHOME/lib:$CACHE/compat/usr/lib/x86_64-linux-gnu"
export TMPDIR="$work" HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" XDG_CONFIG_HOME="$work/home/.config" XDG_DATA_HOME="$work/home/.local/share"
export NUMBA_CACHE_DIR="$work/jit" GENIESIM_KIT_RUNTIME_DIR="$work/kit_runtime" GENIESIM_OMNI_DOCUMENTS="$work/omniverse"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export R2SE_KIT="$work/physics.kit"
sed "s#/mnt/workspace/zyc/real2sim_grind_motion_v2_20261104/runtime#$CACHE/isaac#g" "$BASE/physics.kit" > "$R2SE_KIT"
mkdir -p "$HOME" "$GENIESIM_KIT_RUNTIME_DIR" "$GENIESIM_OMNI_DOCUMENTS"
cd "$work"
"$PYTHONHOME/bin/python3.12" -Bu "$ROOT/gravity.py" "$@"
