#!/usr/bin/env python3
"""Continuous base Phase 1b, steps 5-6 (label-free; METRICS.md "Continuous base, Phase 1b"). Edges env:

    env -u PYTHONPATH uv run --project edges python illumination_edge/cbase_p1b_check.py

Step 5: share of frozen raw-step pixels with s > 0.5 (Delta 0), s_soft and s_soft_r, on 084 / 070 / 075.
Step 6: panels and relaxed area (total and per scale) against the frozen default; the 2x drop rule.
Reads outputs/cbase_p1/frozen/aux (frozen side of Phase 1) and outputs/det/step_raw; writes outputs/cbase_p1b/check/.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from edges import continuous_base as CB      # noqa: E402
from edges import soft_step as SS             # noqa: E402
from edges.canny_edges import load_tiff       # noqa: E402
import cbase_p1 as P1                         # noqa: E402  (panel helpers)

OUT = HERE / "outputs" / "cbase_p1b" / "check"
AUX = HERE / "outputs" / "cbase_p1" / "frozen" / "aux"
RAW = HERE / "outputs" / "det" / "step_raw"
IMG = ROOT / "image_data" / "depth_and_surface_normal_edges"
STEMS = ["taiwei_cui_084", "taiwei_cui_070", "taiwei_cui_075"]
VARS = {"s_soft": False, "s_soft_r": True}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    acc = {k: dict(raw=0, raw_hit=0, valid=0, relaxed=0, per_scale={str(int(s)): 0 for s in SS.SIGMAS}) for k in VARS}
    acc["frozen"] = dict(valid=0, relaxed=0)
    per_image = {}
    for st in STEMS:
        img, _ = load_tiff(IMG / f"{st}.tif")
        L, valid = CB.luma_log(img)
        ev = SS.evidence(L, valid)
        ax = np.load(AUX / f"{st}.npz")
        G = ax["G"].astype(bool)
        raw = np.load(RAW / f"{st}.npz")["illum"].astype(bool)
        pi = {}
        maps = {}
        for k, ramp in VARS.items():
            m = SS.soft_maps(ev, 0.0, ramp)
            maps[k] = m
            wI = (1 - 0.95 * (m["s"] * (1 - G)).astype(np.float32)).astype(np.float32)
            m["w"] = np.clip(np.minimum(wI, ax["w_geom"]), 0.05, 1).astype(np.float32)
            rel = int(((wI < 0.5) & valid).sum())
            hit = int((m["s"][raw] > 0.5).sum())
            ps = {str(int(s)): int((((1 - 0.95 * m["e"][s] * (1 - G)) < 0.5) & valid).sum()) for s in SS.SIGMAS}
            a = acc[k]
            a["raw"] += int(raw.sum()); a["raw_hit"] += hit; a["valid"] += int(valid.sum()); a["relaxed"] += rel
            for s in ps:
                a["per_scale"][s] += ps[s]
            pi[k] = dict(raw_share_s_gt_half=hit / raw.sum(), relaxed_area=rel / valid.sum(),
                         per_scale={s: v / valid.sum() for s, v in ps.items()})
        relf = int(((ax["w_illum"] < 0.5) & valid).sum())
        acc["frozen"]["valid"] += int(valid.sum()); acc["frozen"]["relaxed"] += relf
        pi["frozen"] = dict(relaxed_area=relf / valid.sum())
        per_image[st] = pi
        # panel
        rgb = P1.tone(img, valid)
        gate = rgb.copy() // 3
        gate[G] = (255, 120, 0)
        tiles = [rgb] + [P1.cmap(maps["s_soft"]["e"][s]) for s in SS.SIGMAS] + \
                [gate] + [P1.cmap(maps["s_soft_r"]["e"][s]) for s in SS.SIGMAS] + \
                [P1.cmap(maps["s_soft"]["s"]), P1.cmap(maps["s_soft_r"]["s"]), P1.grey(ax["w_union"]),
                 P1.grey(maps["s_soft"]["w"]), P1.grey(maps["s_soft_r"]["w"])]
        labels = [st] + [f"s_soft e'_{int(s)} [0, 1]" for s in SS.SIGMAS] + \
                 ["gate G (orange)"] + [f"s_soft_r e'_{int(s)} [0, 1]" for s in SS.SIGMAS] + \
                 ["s_soft [0, 1]", "s_soft_r [0, 1]", "w frozen default (h29_h35sb)", "w s_soft (delta 0)", "w s_soft_r (delta 0)"]
        P1.panel(tiles, labels, 5).save(OUT / "panels" / f"{st}.png", optimize=True)
    fz = acc["frozen"]["relaxed"] / acc["frozen"]["valid"]
    res = dict(frozen_relaxed_area=fz, per_image=per_image, variants={})
    for k in VARS:
        a = acc[k]
        tot = a["relaxed"] / a["valid"]
        res["variants"][k] = dict(raw_share_s_gt_half=a["raw_hit"] / a["raw"], relaxed_area=tot, ratio_to_frozen=tot / fz,
                                  per_scale={s: v / a["valid"] for s, v in a["per_scale"].items()}, dropped=bool(tot > 2 * fz))
    res["stop"] = all(v["dropped"] for v in res["variants"].values())
    res["inputs"] = {st: dict(image=sha(IMG / f"{st}.tif"), aux=sha(AUX / f"{st}.npz"), raw=sha(RAW / f"{st}.npz")) for st in STEMS}
    res["outputs_sha256"] = {p.name: sha(p) for p in sorted((OUT / "panels").glob("*.png"))}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("frozen_relaxed_area", "variants", "stop")}, indent=1))


if __name__ == "__main__":
    main()
