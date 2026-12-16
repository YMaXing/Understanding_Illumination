#!/usr/bin/env bash
# Run a loss/ script from any directory, in the ../log_chromaticity uv environment (as illumination_edge/run.sh).
#   loss/run.sh unified_weight.py run --images IMAGES/ --out OUT/
# PYTHONPATH is dropped (ROS leaks into it) and no bytecode is written.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ]; then echo "usage: $0 SCRIPT.py [args...]" >&2; exit 2; fi
script="$1"; shift
case "$script" in /*) ;; *) script="$D/$script" ;; esac
exec env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --project "$D/../log_chromaticity" python "$script" "$@"
