#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
unset B PILOT F PYTHONOPTIMIZE
export PYTHONPATH="$PWD/../motion_pilot_20261212:$PWD/../framework_20261212"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B gate_visual/scan.py
"$py" -B obs/sweep.py ..
"$py" -B non_target/analyze.py
"$py" -B non_target/robust.py
"$py" -B semantic/sweep.py ..
"$py" -B stress_motion.py
"$py" -B finalize.py
"$py" -B report.py
