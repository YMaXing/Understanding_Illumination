#!/usr/bin/env python3
"""Section 4, item 2: edge-map coverage on the 80 train+val images (maps from build_maps_trainval.sh).

    illumination_edge/run.sh ../reports/section4/coverage.py

Per image: fraction of valid pixels (metrics validity: every channel in (0, 65000), metrics/config.yaml validity;
image read with illumination_edge/common.py:load_rgb) with
  w_geom < 0.5                     geom_v1_1 w (maps/geometry/stage_b/geom_v1_1/<stem>.npz key w)
  w_illum < 0.5, w_union < 0.5     per arm: default (h29_h35sb) and step_minus_material (maps/weights/<arm>/<stem>.npz)
Summary: median and [min, max] over images, for train+val pooled and per split.
Outputs: reports/section4/coverage/per_image.csv, summary.md
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "illumination_edge"))
import common as C  # noqa: E402

MAPS = HERE / "maps"
SPLIT = {x["stem"]: (x["split"], x["set"]) for x in json.loads((REPO / "metrics/splits/split100.json").read_text())["images"]}
STEMS = (MAPS / "stems_trainval.txt").read_text().split()
COLS = ["geom", "illum_default", "union_default", "illum_sm", "union_sm"]


def main():
    rows = []
    for s in STEMS:
        img = C.load_rgb(REPO / "image_data/val_set" / f"{s}.tif")
        valid = np.all((img > 0) & (img < 65000), axis=-1)
        g = np.load(MAPS / "geometry/stage_b/geom_v1_1" / f"{s}.npz")["w"].astype(np.float32)
        de = np.load(MAPS / "weights/default" / f"{s}.npz")
        sm = np.load(MAPS / "weights/step_minus_material" / f"{s}.npz")
        n = valid.sum()
        f = lambda m: float((m & valid).sum() / n)
        rows.append(dict(image=s, split=SPLIT[s][0], set=SPLIT[s][1], valid_px=int(n), geom=f(g < 0.5),
                         illum_default=f(de["w_illum"] < 0.5), union_default=f(de["w_union"] < 0.5),
                         illum_sm=f(sm["w_illum"] < 0.5), union_sm=f(sm["w_union"] < 0.5)))
    out = HERE / "coverage"
    out.mkdir(exist_ok=True)
    with open(out / "per_image.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# Edge-map coverage, fraction of valid pixels with w < 0.5 (reports/section4/coverage.py)", "",
         "| block | n img | " + " | ".join(COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for blk, sel in (("train+val", rows), ("train", [r for r in rows if r["split"] == "train"]),
                     ("val", [r for r in rows if r["split"] == "val"])):
        cells = []
        for c in COLS:
            v = np.array([r[c] for r in sel])
            cells.append(f"{100*np.median(v):.2f}% [{100*v.min():.2f}, {100*v.max():.2f}]")
        L.append(f"| {blk} | {len(sel)} | " + " | ".join(cells) + " |")
    L += ["", "Cells: median over images [min, max], in percent of valid pixels."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
