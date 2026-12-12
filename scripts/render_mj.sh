#!/usr/bin/env bash
# Independent deterministic shards. Resume only at a fully closed video boundary.
set -eu
cd "$(dirname "$0")/.."
M=/mnt/data/clw/scenes_mujoco4
source "$M/env.sh"
export MUJOCO_EGL_DEVICE_ID="${GPU:-3}" PYTHONDONTWRITEBYTECODE=1
mkdir -p logs
pids=()
for task in shiguan align grind_solid; do
  if [[ "$task" == grind_solid ]]; then n=${GRIND_WORKERS:-2}; else n=${WORKERS:-4}; fi
  for ((i=0;i<n;i++)); do
    "$M/.venv/bin/python" -u render_mj.py "$task" --stride "$n" --start "$i" >"logs/mj_${task}_$i.log" 2>&1 &
    pids+=("$!")
  done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
