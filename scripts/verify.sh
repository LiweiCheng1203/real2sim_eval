#!/usr/bin/env bash
# Full audit on pro5000. Requires original caches, current program and complete scores.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
bash scripts/build.sh
"$PY" -u aggregate.py
"$PY" -u physics_summary.py
"$PY" -u tests/check_metrics.py
"$PY" -u tests/check_release.py
"$PY" -u build_report.py
