#!/usr/bin/env bash
# Run an edge_pipeline script or pytest from any directory.
#   edge_pipeline/run.sh tools/parity_targets.py
#   edge_pipeline/run.sh -m pytest -q
# Environment: the metrics uv env, offline and frozen (nothing is installed or downloaded). It is pinned to the
# log_chromaticity env's exact numpy / scipy / opencv versions (metrics/pyproject.toml), and the numpy and cv2 binaries
# are byte-identical to the detector env's (checked 2026-11-26), so frozen detector code gives the same bits here.
# PYTHONPATH is dropped (ROS leaks into it) and no bytecode is written.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ]; then echo "usage: $0 SCRIPT.py [args...] | -m pytest [args...]" >&2; exit 2; fi
cd "$D"
if [ "$1" = "-m" ]; then
  exec env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project "$D/../metrics" python "$@"
fi
script="$1"; shift
exec env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project "$D/../metrics" python "$script" "$@"
