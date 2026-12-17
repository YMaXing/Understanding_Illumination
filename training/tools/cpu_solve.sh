#!/usr/bin/env bash
# CPU solver feasibility: run tools/cpu_solve.py in the torch env with no GPU and every thread pool at $THREADS
# (default 8). Inductor compiles in-process (TORCHINDUCTOR_COMPILE_THREADS=1, no 32-worker pool) into this worktree's
# own cache, so the machine load stays at about $THREADS per process. Inductor's g++ command lines are not quoted, so the
# interpreter is called through a symlink to the torch env and the cache lives under ~/.cache/cpu_solve (no spaces).
#   THREADS=8 training/tools/cpu_solve.sh solve --threads 8 --stems amir_adnan_005 --out ../cpu_solve/t8
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N="${THREADS:-8}"
C="${XDG_CACHE_HOME:-$HOME/.cache}/cpu_solve"
mkdir -p "$C"
[ -L "$C/venv" ] || ln -s "$(readlink -f "$D/../geometry/dedicated/.venv")" "$C/venv"
cd "$D"
exec env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N \
  OPENBLAS_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N TORCHINDUCTOR_COMPILE_THREADS=1 \
  TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$C/inductor_cache}" \
  "$C/venv/bin/python" tools/cpu_solve.py "$@"
