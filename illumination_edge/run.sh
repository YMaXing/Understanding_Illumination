#!/usr/bin/env bash
# Run an illumination_edge script from any directory, in the ../log_chromaticity uv environment.
#   illumination_edge/run.sh annotate_pairs.py build
#   ./run.sh make_benchmark.py --help
# Paths are resolved from this file's location, so the current directory doesn't matter; relative paths you pass
# as arguments are still read relative to your current directory. PYTHONPATH is dropped (ROS leaks into it) and
# no bytecode is written (../log_chromaticity is read-only).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ]; then echo "usage: $0 SCRIPT.py [args...]" >&2; exit 2; fi
script="$1"; shift
case "$script" in /*) ;; *) script="$D/$script" ;; esac
exec env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --project "$D/../log_chromaticity" python "$script" "$@"
