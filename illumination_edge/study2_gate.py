#!/usr/bin/env python3
"""Study 2 gloss gate: per-image calibrated bias toward neutral on the 40 glossy dev images (image_data/glossy;
numbers only; no overlays are rendered or exported), compared with the 25 development images.

    illumination_edge/run.sh study2_gate.py calib [--workers 6]   # -> outputs/glossy_dev/calib.json
    illumination_edge/run.sh study2_gate.py report                # -> walkthrough/study2/gate.md

Inputs: outputs/glossy_dev/isd (ViT ISD maps from log_chromaticity/make_isd_and_logchroma.py, local weights) and
outputs/glossy_dev/det (frozen candidates.py: step_minus_material, step_raw). Calibration exactly as Study 1d:
step - material contours >= 16 px with extended continuation (study1c type M or R), theta1 / theta2 per contour,
bias = medians, q68 of |theta1 - bias1|, sigma_ISD with the median own-noise variance removed, floor 0.3 deg;
images with < 3 contours are reported as uncalibrated (no pooled value is used for the comparison).
Categories from image_data/glossy/glossy_40_audit.csv (owner's audit).
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import study1c as S1C
import study1d as S1D
import study1e as S1E

HERE = Path(__file__).resolve().parent
G = C.OUT / "glossy_dev"
GLOSSY = C.CODEBASE / "image_data" / "glossy"
DOC = HERE / "walkthrough" / "study2"


def _one(stem):
    cv2.setNumThreads(1)
    img = C.load_rgb(GLOSSY / f"{stem}.tif")
    isd_raw = cv2.imread(str(G / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(G / "det" / "step_raw" / f"{stem}.npz")["illum"].astype(bool)
    z = np.load(G / "det" / "step_minus_material" / f"{stem}.npz")
    sm, mat = z["illum"].astype(bool), z["material"].astype(bool)
    ctx = S1E.build_ctx(img, isd_raw, raw, mat)
    lab = ndi.label(sm, structure=np.ones((3, 3)))[0]
    ids = [int(k) for k in np.flatnonzero(np.bincount(lab.ravel()) >= 16) if k > 0]
    feats, _ = S1C.contour_features(sm, ids, ctx)
    A = [S1D.angles(f) for f in feats.values() if f and f["n"] >= 16 and (f["cM"] or f["cR"])]
    A = [a for a in A if a]
    out = dict(stem=stem, n_long=len(ids), n_cal=len(A))
    if len(A) >= 3:
        b1, b2 = float(np.median([a["t1"] for a in A])), float(np.median([a["t2"] for a in A]))
        q = float(np.percentile([abs(a["t1"] - b1) for a in A], 68))
        s = max(np.sqrt(max(q ** 2 - np.median([a["s1"] ** 2 for a in A]), 0)), S1D.FLOOR)
        out.update(b1=b1, b2=b2, q68=q, sigma=float(s))
    return out


def cmd_calib(a):
    stems = sorted(p.stem for p in GLOSSY.glob("*.tif"))
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, stems))
    (G / "calib.json").write_text(json.dumps(res, indent=1))
    print(len(res), "images;", sum("b1" in r for r in res), "calibrated")


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    res = {r["stem"]: r for r in json.loads((G / "calib.json").read_text())}
    cat = {r["stem"]: r["category"] for r in csv.DictReader(open(GLOSSY / "glossy_40_audit.csv"))}
    dev = json.loads((C.OUT / "study1d" / "best.json").read_text())["cal"]
    deg = np.degrees
    groups = {"A": [], "B": [], "C/D": [], "25 development images": []}
    for s, r in res.items():
        g = "C/D" if cat[s] in ("C", "D") else cat[s]
        groups[g].append(deg(r["b1"]) if "b1" in r else None)
    for k, c in dev.items():
        groups["25 development images"].append(deg(c["b1"]) if c["src"] == "image" else None)
    L = ["# Study 2 gloss gate: calibrated bias toward neutral (numbers only; no overlays)", "",
         "Glossy dev images: 40 (`image_data/glossy`, owner's categories A / B / C / D). Calibration as Study 1d (frozen detector, "
         "extended-continuation contours). Bias = median θ1, in degrees; positive = shadow steps lie toward neutral of the ISD.", "",
         "| group | images | calibrated (≥ 3 contours) | median | 25th–75th pct | min–max | share ≥ 2° | share ≥ 3° | share ≥ 4° |",
         "|---|---|---|---|---|---|---|---|---|"]
    stats = {}
    for g, V in groups.items():
        v = np.array([x for x in V if x is not None])
        stats[g] = v
        if not len(v):
            L.append(f"| {g} | {len(V)} | 0 | – | – | – | – | – | – |")
            continue
        L.append(f"| {g} | {len(V)} | {len(v)} | {np.median(v):+.2f} | {np.percentile(v, 25):+.2f} to {np.percentile(v, 75):+.2f} | "
                 f"{v.min():+.2f} to {v.max():+.2f} | {np.mean(v >= 2):.2f} | {np.mean(v >= 3):.2f} | {np.mean(v >= 4):.2f} |")
    L += ["", "## Per glossy image", "", "| image | category | long contours | calibration contours | bias θ1 | bias θ2 | q68 | σ_ISD |", "|---|---|---|---|---|---|---|---|"]
    for s in sorted(res, key=lambda s: (cat[s], s)):
        r = res[s]
        if "b1" in r:
            L.append(f"| {s} | {cat[s]} | {r['n_long']} | {r['n_cal']} | {deg(r['b1']):+.2f} | {deg(r['b2']):+.2f} | {deg(r['q68']):.2f} | {deg(r['sigma']):.2f} |")
        else:
            L.append(f"| {s} | {cat[s]} | {r['n_long']} | {r['n_cal']} | – | – | – | – |")
    # soft gate candidates: logistic in the bias, g = 1 / (1 + exp(-(bias - mid) / s)), s = (hi - lo) / 4 so that g = 0.12 / 0.88
    # at the two reference points. (i) medians of the 25 development images and of category A; (ii) their 75th
    # percentiles (the upper tails, where the groups separate). Uncalibrated images: g = 0.
    cands = {}
    for nm, f in (("medians", np.median), ("75th percentiles", lambda v: np.percentile(v, 75))):
        lo, hi = f(stats["25 development images"]), f(stats["A"])
        cands[nm] = ((lo + hi) / 2, max((hi - lo) / 4, 0.25), lo, hi)
    L += ["", "## Soft-gate candidates (to be declared; not applied)", "",
          "g(bias) = 1 / (1 + exp(−(bias − mid) / s)) multiplies H35's release strength; s = (hi − lo) / 4 so g = 0.12 at the matte "
          "reference point (lo, 25 development images) and 0.88 at the glossy one (hi, category A). Uncalibrated images (< 3 contours): g = 0.", "",
          "| reference points | lo | hi | mid | s | mean g: A / B / C-D / 25 dev | share g ≥ 0.5: A / B / C-D / 25 dev |", "|---|---|---|---|---|---|---|"]
    for nm, (mid, s_, lo, hi) in cands.items():
        gate = lambda b: 1 / (1 + np.exp(-(b - mid) / s_))
        L.append(f"| {nm} | {lo:+.2f} | {hi:+.2f} | {mid:+.2f} | {s_:.2f} | " +
                 " / ".join(f"{np.mean(gate(v)):.2f}" for v in stats.values()) + " | " + " / ".join(f"{np.mean(gate(v) >= 0.5):.2f}" for v in stats.values()) + " |")
    rd = DOC / "gate.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calib", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"calib": cmd_calib, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
