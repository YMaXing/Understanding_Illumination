#!/usr/bin/env python3
"""Sanity checks on the synthetic benchmark: injected step and noise floor, measured from the images themselves.

    illumination_edge/run.sh check_benchmark.py [--bench outputs/benchmark]

Step: in the umbra interior (gamma_eff < 0.01, eroded by w + 3 px, pixels not clipped), the per-channel mean of
log I' - log I should equal -s * n_inj: reported as |measured| / s, angle(measured, n_inj) (noise/clipping
only) and angle(measured, n_isd) (should be ~delta).

Noise: local variance lv of the 3x3 high-pass residual (7x7 window), as in material_edges.estimate_noise. On umbra
pixels where the original was flat (lv_orig < 1.3 x model), median(lv_inj) / median(g I' + r2) should be ~1 (the
model itself is checked against the image's own floor in DECISIONS.md). "uncompensated" is the same ratio for
k^2 lv_orig, i.e. what plain darkening would give. The flatness selection biases both low by ~10-20 %.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C


def local_var(x):
    resid = x - ndi.uniform_filter(x, 3)
    return ndi.uniform_filter(resid * resid, 7) / 0.889


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=C.OUT / "benchmark")
    args = ap.parse_args()
    with open(args.bench / "manifest.csv") as f:
        man = list(csv.DictReader(f))
    orig_cache, rows = {}, []
    for r in man:
        gt = np.load(args.bench / r["gt"])
        if r["stem"] not in orig_cache:
            img = C.load_rgb(r["src"])
            orig_cache = {r["stem"]: (img, C.load_isd(r["stem"], Path(r["isd"]).parent, img.shape))}
        img, isd = orig_cache[r["stem"]]
        inj = C.load_rgb(args.bench / "images" / f"{r['id']}.tif")
        s, w = float(r["s"]), float(r["w"])
        um = cv2.erode((gt["gamma"].astype(np.float32) < 0.01).astype(np.uint8),
                       np.ones((2 * int(w + 3) + 1,) * 2, np.uint8)) > 0
        um &= C.valid_mask(img) & np.all((inj > 20) & (inj < 65000), -1)
        if um.sum() < 500:
            continue
        d = (C.log_rgb(inj) - C.log_rgb(img))[um].mean(0)
        if "s_field" in gt.files:                                    # _sv: step varies per pixel
            s = float(gt["s_field"].astype(np.float64)[um].mean())
        n_isd = C.unit(isd[um].astype(np.float64).mean(0))
        # n_inj = R n_isd: recover the variant's rotation from the saved axis
        ax, dl = np.asarray(gt["axis"], float), float(r["delta"])
        t = np.radians(dl)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        n_inj = C.unit(R @ n_isd)
        ang = lambda a, b: float(np.degrees(np.arccos(np.clip(C.unit(a) @ C.unit(b), -1, 1))))
        noise = [tuple(x) for x in np.asarray(gt["noise"], float)]
        nf, nf0 = [], []
        for c in range(3):
            g, r2 = noise[c]
            xo, xi = img[..., c].astype(np.float64), inj[..., c].astype(np.float64)
            lvo, lvi = local_var(xo), local_var(xi)
            mo, mi = ndi.uniform_filter(xo, 7), ndi.uniform_filter(xi, 7)
            smooth = um & (lvo < 1.3 * (g * mo + r2))               # original was flat here: no texture
            if smooth.sum() < 200:
                nf.append(np.nan); nf0.append(np.nan); continue
            kc = mi[smooth] / np.maximum(mo[smooth], 1)
            model = g * mi[smooth] + r2
            nf.append(float(np.median(lvi[smooth]) / np.median(model)))
            nf0.append(float(np.median(kc ** 2 * lvo[smooth]) / np.median(model)))
        rows.append(dict(id=r["id"], set=r["set"], delta=dl, s=s, w=w, umbra_px=int(um.sum()),
                         step_ratio=float(np.linalg.norm(d) / s), ang_vs_ninj=ang(-d, n_inj),
                         ang_vs_isd=ang(-d, n_isd), noise_floor_ratio_R=nf[0], noise_floor_ratio_G=nf[1],
                         noise_floor_ratio_B=nf[2], uncompensated_R=nf0[0],
                         uncompensated_G=nf0[1], uncompensated_B=nf0[2]))
    out = args.bench / "check.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    q = lambda k, sel=lambda r: True: np.nanpercentile([r[k] for r in rows if sel(r)], [5, 50, 95]).round(3).tolist()
    for st in ("base", "d0", "sv"):
        sel = [x for x in rows if x["set"] == st]
        if sel:
            print(st, "step_ratio p5/50/95", np.percentile([x["step_ratio"] for x in sel], [5, 50, 95]).round(3).tolist())
    summ = dict(n_checked=len(rows), step_ratio_p5_50_95=q("step_ratio"), ang_vs_ninj_deg=q("ang_vs_ninj"),
                ang_vs_isd_minus_delta_deg=np.nanpercentile([r["ang_vs_isd"] - r["delta"] for r in rows],
                                                            [5, 50, 95]).round(3).tolist(),
                noise_floor_ratio={c: q(f"noise_floor_ratio_{c}") for c in "RGB"},
                uncompensated_ratio={c: q(f"uncompensated_{c}") for c in "RGB"})
    (args.bench / "check_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
