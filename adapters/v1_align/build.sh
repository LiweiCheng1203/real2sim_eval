#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
RELEASE=/mnt/data/clw/scenes/policy_rollout_v1_20261211_whole_scene_native
RENDER=$(python3 -c "import json;print(json.load(open('$RELEASE/align/SELECTION.json'))['v0_render_package'])")/render_v2
echo "95e00ac9f9c9525f17e1710ceb6e76ff9c88a69663c5d6ba6b2c97ae29b58ed9  $RENDER/renderer.cu" | sha256sum -c -
echo "d1a4984e54f7285f52806435d88edd45625914b2b6920116184ede9d5f7326b0  $RENDER/cuda_backend.py" | sha256sum -c -
NVCC=/mnt/data/clw/inference/scene_render_v1_verification_20261201/cuda_build_12_8/toolkit/usr/local/cuda-12.8/bin/nvcc
"$NVCC" -I"$RENDER" -O3 -std=c++17 --cudart=static -gencode arch=compute_120,code=sm_120 -Xcompiler=-fPIC -shared read_z.cu -o read_z.tmp.so
mv read_z.tmp.so read_z.so
