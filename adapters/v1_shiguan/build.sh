#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R=/mnt/data/clw/scenes/shiguan/versions/2026-12-03_shiguan_policy_rollout_render_v2/render_v2
N=/mnt/data/clw/inference/scene_render_v1_verification_20261201/cuda_build_12_8/toolkit/usr/local/cuda-12.8/bin/nvcc
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
# Reuse the native renderer's exact object layouts without building/modifying its RGB code.
sed '/^static thread_local char error_text/,$d' "$R/renderer.cu" > "$tmp/native.h"
sed '/^extern "C" LayersV2 \*tube_create/,$d' "$R/shiguan_v2.cu" >> "$tmp/native.h"
"$N" -O3 -std=c++17 --cudart=static -arch=sm_120 -Xcompiler=-fPIC -shared -I"$tmp" capture.cu -o "$tmp"/capture.so
mv "$tmp"/capture.so capture.so
