#!/usr/bin/env bash
# Each worker owns a disjoint list of cases and the cache resumes per camera.
set -euo pipefail
cd "$(dirname "$0")"
test -f read_z.so || bash build.sh
py="${ALIGN_PY:-/dev/shm/sam3_env/.venv/bin/python}"
gpu="${ALIGN_GPU:-1}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
logs=../../logs
mkdir -p "$logs"
mapfile -t cases < <("$py" -B -c "import host;print(*sorted(host.released()[0]),sep=chr(10))")
test "${#cases[@]}" = 20
pids=()
for i in 0 1 2; do
    group=()
    for ((j=i; j<20; j+=3)); do group+=("${cases[$j]}"); done
    taskset -c "$((24+i*6))-$((29+i*6))" "$py" -Bu host.py --gpu "$gpu" "${group[@]}" >"$logs/v1_align_$i.log" 2>&1 &
    pids+=("$!")
done
code=0
for p in "${pids[@]}"; do wait "$p" || code=1; done
exit "$code"
