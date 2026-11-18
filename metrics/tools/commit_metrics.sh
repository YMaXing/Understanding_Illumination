#!/usr/bin/env bash
# Commit the current state of metrics/ to branch metrics-v1 WITHOUT touching HEAD, the real index or the working tree.
#   metrics/tools/commit_metrics.sh "commit message"
# Why: the shared working tree stays on study1 for a parallel session; `git switch` would move its commits.
# How: a temporary index starts from metrics-v1 (or HEAD for the first commit), `git add -A -- metrics/` (respects
# .gitignore), refuses if any path outside metrics/ would change, then commit-tree + update-ref (compare-and-swap).
set -euo pipefail
BR=metrics-v1
if [ $# -ne 1 ] || [ -z "$1" ]; then echo "usage: $0 \"message\"" >&2; exit 2; fi
ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$ROOT"
IDX="$(mktemp "${TMPDIR:-/tmp}/metrics-v1-index.XXXXXX")"
trap 'rm -f "$IDX"' EXIT
export GIT_INDEX_FILE="$IDX"
if old="$(git rev-parse --verify -q "refs/heads/$BR")"; then parent="$old"; else old=""; parent="$(git rev-parse HEAD)"; fi
git read-tree "$parent"
git add -A -- metrics/
changed="$(git diff --cached --name-only "$parent")"
if [ -z "$changed" ]; then echo "nothing to commit on $BR"; exit 0; fi
outside="$(printf '%s\n' "$changed" | grep -v '^metrics/' || true)"
if [ -n "$outside" ]; then echo "refusing: paths outside metrics/ would change:" >&2; echo "$outside" >&2; exit 1; fi
tree="$(git write-tree)"
commit="$(printf '%s\n' "$1" | git commit-tree "$tree" -p "$parent")"
if [ -n "$old" ]; then git update-ref "refs/heads/$BR" "$commit" "$old"; else git update-ref "refs/heads/$BR" "$commit" ""; fi
echo "$BR -> $(git log -1 --format='%h %s' "$commit")"
git diff --stat "$parent" "$commit" | tail -3
