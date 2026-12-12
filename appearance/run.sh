#!/usr/bin/env bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
E="$(dirname "$A")"
M=/mnt/data/clw/scenes_mujoco4
source "$M/env.sh"
export A E M
export O="${O:-$E/results/robosimready_check_20261212/appearance}"
mkdir -p "$O"; cd "$O"
export O="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$E:$M/align_v3/src" MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-3}" MKL_NUM_THREADS=1
py="$M/.venv/bin/python"
case "${1:-score}" in
 all)
   "$py" -Bu "$A/prepare.py"
   "$py" -Bu "$A/project.py"
   "$py" -Bu "$A/render_logged_mj.py"
   "$py" -Bu "$A/batch_v1.py"
   ;;
 score) ;;
 *) echo 'Use all or score' >&2; exit 2;;
esac
"$py" -Bu "$A/score.py"
"$py" -Bu "$A/check_pixels.py"
"$py" -Bu "$A/verify.py"
"$py" -Bu "$A/report.py"
