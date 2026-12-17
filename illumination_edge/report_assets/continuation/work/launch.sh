#!/usr/bin/env bash
# Configuration 3 val continuations to 40,000 iterations (Stage 6's cap40k path: variant first, snapshot at 20,000),
# started once no other process holds the GPU. Owner 2026-12-14; information only.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"          # repository root (project_paths.py)
RA="$(python3 "$REPO/project_paths.py" report_assets)"
C="$RA/review/material_term/continuation"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')" ]; do
  echo "waiting: GPU busy $(date +%T)"; sleep 60
done
cd "$REPO/training"
exec ./run.sh tools/pipeline_study.py worker --arm "$C/arm/a_cfg3.g_none.r_frozen.cap40k.json" \
  --out "$C/runs/a_cfg3.g_none.r_frozen.cap40k" --cap 40000 --wid 0 \
  --meta '{"purpose": "owner 2026-12-14: continuation of the 6 stored configuration 3 val solves above G (information only)"}' \
  --imageset all80 --stems baskar_akilan_005 adke_neel_026 acharya_mrudula_094 baskar_akilan_004 visaria_keval_017 amir_adnan_037
