#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source ./env.sh
n=${WORKERS:-12}
mkdir -p logs
pids=()
for ((i=0;i<n;i++)); do
  CUDA_VISIBLE_DEVICES=$((i%4)) "$PY" -u evaluate.py --stride "$n" --start "$i" "$@" > "logs/score_$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
