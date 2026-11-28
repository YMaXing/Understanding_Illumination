#!/usr/bin/env python3
"""Phase 7: the visual set by the registered label-free rule (METRICS.md "Phase 7"), grader env.

    training/grade.sh tools/visual_set.py

Crease score = share of an image's network-resolution pixels with fold_w_net < 0.5 or laplacian_w_net < 0.5 (its stored
geom_v1_1 npz). Set = the 4 highest non-glossy and the 3 highest glossy (split100 glossy_pool) train + val images; ties by
stem. Reads no labels. Writes outputs/phase7/visual_set.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

sys.path.insert(0, str(CM.EDGE))
from edge_pipeline import adapters as AD  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402


def main():
    rows = []
    for setname, stem in SRC.jobs_42() + SRC.jobs_38():
        CM.assert_allowed(stem)
        with np.load(AD.image_inputs(setname, stem)["geom"]) as z:
            score = float(((z["fold_w_net"].astype(np.float32) < 0.5) | (z["laplacian_w_net"].astype(np.float32) < 0.5)).mean())
        rows.append(dict(stem=stem, split=CM.split_table()[stem]["split"], glossy=CM.glossy(stem), crease_score=score))
    pick = lambda g, k: sorted([r for r in rows if r["glossy"] == g], key=lambda r: (-r["crease_score"], r["stem"]))[:k]
    sel = pick(False, 4) + pick(True, 3)
    out = dict(rule="crease score = share of net-res pixels with fold_w_net < 0.5 or laplacian_w_net < 0.5; top 4 non-glossy + top 3 glossy",
               selected=sel, all=sorted(rows, key=lambda r: -r["crease_score"]))
    CM.OUT.joinpath("phase7").mkdir(parents=True, exist_ok=True)
    (CM.OUT / "phase7" / "visual_set.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
