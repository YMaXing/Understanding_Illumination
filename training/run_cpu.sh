#!/usr/bin/env bash
# Phase 8a (parallel, CPU only): run a training/ script or pytest like run.sh, with no GPU (CUDA_VISIBLE_DEVICES="") and
# every thread pool capped at nproc − 4. The torch env's interpreter (geometry/dedicated/.venv) is called directly,
# without uv, so nothing is synced or installed and an env shared with another checkout is only read.
#   training/run_cpu.sh -m pytest -q tests/test_param.py
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N=$(( $(nproc) - 4 )); [ "$N" -ge 1 ] || N=1
cd "$D"
exec env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N \
  OPENBLAS_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N "$D/../geometry/dedicated/.venv/bin/python" "$@"
