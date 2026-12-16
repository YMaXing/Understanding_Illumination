#!/usr/bin/env bash
# Section 4: build the detector maps for the 80 train + val images only (no test image is processed).
# Same chain as metrics/tools/build_maps.sh (unchanged project tools), but restricted to train+val stems and written
# under reports/section4/maps/ so no existing output is touched. Adds the step_minus_material arm (validated reference).
#   reports/section4/build_maps_trainval.sh            # needs a CUDA GPU (Depth Anything 3)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT=reports/section4/maps
DATA=image_data/val_set
STEMS=$(cat "$OUT/stems_trainval.txt")
echo "GPU: $(nvidia-smi -L | head -1)"; echo "$(echo $STEMS | wc -w) stems -> $OUT"
# 1-5: geometry (geom_v1_1), ISD (resize-512 ViT), raw step, default-arm weights (h29_h35sb), gallery
loss/run.sh unified_weight.py run --images "$DATA" --stems $STEMS --out "$OUT"
# default arm's material edges (after H35-SB) and per-arm illum masks from the frozen runner
illumination_edge/run.sh glossy_h35sb.py run --stems $STEMS --img-dir "$DATA" --isd-dir "$OUT/isd" \
    --raw-dir "$OUT/candidates/step_raw" --geom-dir "$OUT/geometry/stage_b/geom_v1_1" --out "$OUT/det"
# validated reference arm: step_minus_material weights (same exporter, same soft width convention)
illumination_edge/run.sh export_weights.py run --stems $STEMS --img-dir "$DATA" --isd-dir "$OUT/isd" \
    --raw-dir "$OUT/candidates/step_raw" --geom-dir "$OUT/geometry/stage_b/geom_v1_1" --out "$OUT/weights" \
    --arms step_minus_material
echo done
