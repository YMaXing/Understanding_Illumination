#!/usr/bin/env bash
# Run a training/ grading script in the metrics uv env (the grader's own pinned environment; the evaluation authority).
#   training/grade.sh tools/grade_sweep.py ...
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
exec env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project "$D/../metrics" python "$@"
