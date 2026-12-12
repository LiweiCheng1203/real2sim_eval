#!/usr/bin/env bash
# Rebuild from paired main-camera features and cached real wrist and TCP measurements.
set -euo pipefail
cd "$(dirname "$0")"
export B="$(cd ../framework_20261212 && pwd)"
export PYTHONPATH="$B${PYTHONPATH:+:$PYTHONPATH}"
unset F PILOT
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
for f in "$B"/{evaluate.py,object_windows.csv,cases.csv,scorecard.csv} wrist{,_left}/raw.csv align/tcp.csv; do
    test -s "$f" || { echo "Missing input $f" >&2; exit 1; }
done
"$py" -c 'import numpy,sys; assert sys.version_info >= (3,10) and __debug__'
for step in baseline.py align_relink.py tube/trial.py tube/controls.py grind/recover.py stress/stress.py compare.py quality.py paired.py report.py; do
    echo ">> $step"
    "$py" -B "$step"
done
