#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
/usr/local/cuda/bin/nvcc -O3 --shared -Xcompiler -fPIC --cudart shared -arch=compute_89 -code=compute_89 -Xlinker -rpath -Xlinker /usr/local/cuda/lib64 surface.cu -o build/surface.so
g++ -O3 -fPIC -std=c++17 -shared objects.cc -o build/objects.so
