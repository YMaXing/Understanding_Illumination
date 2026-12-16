#!/usr/bin/env bash
# Phase 8a (parallel, CPU only): run an edge_pipeline script or pytest like run.sh, with no GPU (CUDA_VISIBLE_DEVICES="")
# and thread pools capped at nproc − 4 (tools with a process pool set 1 thread per worker and at most nproc − 4 workers).
# The metrics env's interpreter is called directly, without uv, so nothing is synced or installed and an env shared with
# another checkout is only read.
#   edge_pipeline/run_cpu.sh -m pytest -q tests/test_regions_v2.py
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N=$(( $(nproc) - 4 )); [ "$N" -ge 1 ] || N=1
cd "$D"
exec env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N \
  OPENBLAS_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N CPU_CAP=$N "$D/../metrics/.venv/bin/python" "$@"
