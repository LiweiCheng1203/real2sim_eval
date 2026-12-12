# source from Bash on pro5000
E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/dev/shm/sam3_env/.venv/bin/python
export PYTHONPATH="$E:$E/.deps" TORCH_HOME="$E/.weights" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
