#!/usr/bin/env bash
# Run a training/ script or pytest in the torch env: the geometry/dedicated uv project (torch with CUDA), offline and
# frozen; nothing is installed. PYTHONPATH is dropped (ROS leaks into it).
#   training/run.sh tools/optimize_one.py ...      training/run.sh -m pytest -q
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
exec env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project "$D/../geometry/dedicated" python "$@"
