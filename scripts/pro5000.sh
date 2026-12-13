#!/usr/bin/env bash
# Run heavier extraction in an isolated interpreter. The default scorer needs only NumPy.
set -euo pipefail
cd "$(dirname "$0")/.."
E="$PWD"
M=/mnt/data/clw/scenes_mujoco4
ARCHIVE=/mnt/data/clw/inference/real2sim_5tasks_masks_20261211/sam3_env.tar
source "$M/env.sh"
mode=${1:-help}
case "$mode" in
  refresh|pixels|frames) shift ;;
  *) echo 'Usage: bash scripts/pro5000.sh {refresh --output NEW_DIR [--parts ...]|pixels|frames NEW_LEDGER_ROOT [--only TASK/CASE/VIEW]}' >&2; exit 2 ;;
esac

tmp=$(mktemp -d /dev/shm/arx2-eval.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
runtime=${R2S_RUNTIME:-/dev/shm/sam3_env}
if [[ ! -x "$runtime/py_dist/python311/bin/python3.11" ]]; then
  runtime="$tmp/sam3_env"
  files=(sam3_env/py_dist)
  site=sam3_env/.venv/lib/python3.11/site-packages
  if [[ "$mode" == refresh ]]; then
    files+=("$site/av" "$site/av.libs")
  else
    files+=("$site")
  fi
  tar -xf "$ARCHIVE" -C "$tmp" "${files[@]}"
fi
py="$runtime/py_dist/python311/bin/python3.11"
export PYTHONPATH="$E:$E/.deps:$M/.venv/lib/python3.11/site-packages:$runtime/.venv/lib/python3.11/site-packages:$M/align_v3/src"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 TORCH_HOME="$E/.weights"
unset PYTHONOPTIMIZE
if [[ "$mode" == refresh ]]; then
  "$py" scripts/refresh_features.py "$@"
else
  file="$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth"
  echo "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02  $file" | sha256sum -c -
  if [[ "$mode" == pixels ]]; then
    "$py" scripts/check_pixels.py
  else
    export R2S_LEDGER_ROOT="${1:?Provide a new directory for the frame ledgers}"
    shift
    mkdir -- "$R2S_LEDGER_ROOT"
    "$py" evaluate.py "$@"
  fi
fi
