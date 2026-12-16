#!/usr/bin/env python3
"""Section 4: run metrics/run_metrics.py (unchanged) with Section-4 overrides applied on top of config.yaml +
config.local.yaml, without editing either file:
  paths.annotations   -> reports/section4/annotations_snapshot (frozen copy of metrics/annotations, SHA256SUMS there)
  maps.*  (every set) -> reports/section4/maps (built by build_maps_trainval.sh for the 80 train+val images)
Never pass --test: the test split is not loaded (run_metrics.py skips it without --test).

    metrics/run.sh ../reports/section4/run_metrics_s4.py --out ../reports/section4/metrics_baselines
    metrics/run.sh ../reports/section4/run_metrics_s4.py --existing-maps --out ../reports/section4/metrics_baselines_prelim
      (preliminary: config.local.yaml maps; pair metrics are identical, only D1-D3 coverage differs)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "metrics"))

from core import config as K  # noqa: E402

M = "reports/section4/maps"
SETS = ["dev_v2", "heldout", "glossy_dev", "glossy_confirm", "draw54"]
OVERRIDES = {
    "paths": {"annotations": "reports/section4/annotations_snapshot"},
}
MAP_OVERRIDES = {
    "maps": {
        "geom_v1_1": {"dirs": {s: f"{M}/geometry/stage_b/geom_v1_1" for s in SETS}},
        "smoothness_weight": {s: {"dir": f"{M}/weights/default", "key": "w_union"} for s in SETS},
        "illum_edges": {s: {"dir": f"{M}/weights/default", "key": "illum"} for s in SETS},
        "material_edges": {s: {"dir": f"{M}/det/h29_h35sb", "key": "material"} for s in SETS},
    },
}

_orig = K.load_config


USE_S4_MAPS = "--existing-maps" not in sys.argv     # --existing-maps: keep config.local.yaml maps (preliminary run)
if not USE_S4_MAPS:
    sys.argv.remove("--existing-maps")


def load_config(path=None, overrides=None, local=True):
    cfg = _orig(path, None, local)
    cfg = K._merge(cfg, OVERRIDES)
    if USE_S4_MAPS:
        cfg = K._merge(cfg, MAP_OVERRIDES)
    if overrides:
        cfg = K._merge(cfg, overrides)
    return cfg


K.load_config = load_config

if __name__ == "__main__":
    if "--test" in sys.argv:
        raise SystemExit("Section 4: --test is not allowed (no scoring on the test split)")
    import run_metrics  # noqa: E402
    run_metrics.K.load_config = load_config
    run_metrics.main()
