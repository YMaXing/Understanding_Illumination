#!/usr/bin/env python3
"""In-image examples of the m-pair confusion causes (SEALED until the blind label review is returned).

    illumination_edge/run.sh m_confusion_examples.py      # -> outputs/scores/m_confusion/examples/

For Phase 4 (p4) and step - material (ref_nogeom), using only m pairs that are NOT in the blind review set
(outputs/annotate/blind_review/review_blind.csv): 3 examples per cause, from different images where possible.
Causes (m_confusion.py categories, accepted): (1) boundary, chromatic; (2) elsewhere on the segment, split into
  2a inside a patch      every crossing pixel lies inside the A or B patch square
  2b offset response     the nearest crossing is 2-4 px from the located material boundary
  2c shading band        the crossing illumination contour (8-connected component) is >= 20 px long and its principal
                         axis is within 30 deg of the boundary tangent (perpendicular to the segment)
  2d texture fragment    otherwise
  (precedence 2a > 2b > 2c > 2d); (3) dark/noisy; (4) lightness-like.
Each example: an image thumbnail with a red box at the crop, and a zoomed crop with the A-B segment (white), A (green)
and B (orange) patches, the located material boundary (yellow tick), the method's illumination detections (magenta)
and material detections (cyan). Caption: method, cause, in-plane and along-ISD steps (export QC: |dperp|, dpar), the
nearest detection's distance to the boundary (ds, px along the segment).
"""

import csv
import json
from collections import Counter

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import pairs_score as PS
import m_confusion as MC

OUT = C.OUT / "scores" / "m_confusion" / "examples"
CAUSES = ["1", "2a", "2b", "2c", "2d", "3", "4"]
NAMES = {"1": "(1) boundary, chromatic", "2a": "(2a) inside a patch", "2b": "(2b) offset response",
         "2c": "(2c) shading band", "2d": "(2d) texture fragment", "3": "(3) dark/noisy", "4": "(4) lightness-like"}


def subtype(r, q, il, lab):
    if r["in_patch_only"] == "True":
        return "2a"
    if abs(float(r["ds"])) <= 4:
        return "2b"
    pts = MC.seg_hits(q, il)
    labs = [x for x in set(lab[pts[:, 0], pts[:, 1]].tolist()) if x]
    if labs:
        sizes = ndi.sum(np.ones_like(lab), lab, labs)
        big = labs[int(np.argmax(sizes))]
        if max(sizes) >= 20:
            yy, xx = np.nonzero(lab == big)
            P = np.stack([yy - yy.mean(), xx - xx.mean()], 1)
            ax = np.linalg.svd(P, full_matrices=False)[2][0]                    # (drow, dcol)
            ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
            seg = np.array([br - ar, bc - ac]) / np.hypot(br - ar, bc - ac)
            tangent = np.array([-seg[1], seg[0]])
            if np.degrees(np.arccos(min(1.0, abs(float(ax @ tangent))))) <= 30:
                return "2c"
    return "2d"


def panel(img, il, mat, q, r, method, cause):
    H, W = il.shape
    ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = np.hypot(br - ar, bc - ac)
    h = int(max(32, 0.9 * L + 12))
    cr, cc = (ar + br) / 2, (ac + bc) / 2
    r0, c0 = int(min(max(cr - h, 0), H - 2 * h)), int(min(max(cc - h, 0), W - 2 * h))
    # thumbnail with box
    sc_t = 300 / W
    th = cv2.resize(C.tone(img), (300, int(H * sc_t)), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    cv2.rectangle(th, (int(c0 * sc_t), int(r0 * sc_t)), (int((c0 + 2 * h) * sc_t), int((r0 + 2 * h) * sc_t)), (0, 0, 255), 2)
    th = cv2.copyMakeBorder(th, 0, max(0, 300 - th.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:300]
    # zoomed crop
    k = 300 / (2 * h)
    crop = C.tone(img[r0:r0 + 2 * h, c0:c0 + 2 * h], pct=99.0)
    z = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST if k >= 2 else cv2.INTER_AREA)[..., ::-1].copy()
    for m, col in ((mat, (255, 255, 0)), (il, (255, 0, 255))):
        mm = cv2.resize(m[r0:r0 + 2 * h, c0:c0 + 2 * h].astype(np.uint8), (300, 300), interpolation=cv2.INTER_NEAREST) > 0
        z[mm] = col
    P = lambda rr, cc_: (int((cc_ - c0 + 0.5) * k), int((rr - r0 + 0.5) * k))
    cv2.line(z, P(ar, ac), P(br, bc), (255, 255, 255), 1, cv2.LINE_AA)
    for (rr, cc_, hh), col in (((ar, ac, int(q["half_a"])), (0, 220, 0)), ((br, bc, int(q["half_b"])), (0, 150, 255))):
        cv2.rectangle(z, P(rr - hh, cc_ - hh), P(rr + hh + 1, cc_ + hh + 1), col, 2)
    u = np.array([br - ar, bc - ac]) / L
    sb = float(r["s_boundary"])
    bp = (ar + sb * u[0], ac + sb * u[1])
    cv2.line(z, P(bp[0] - 5 * u[1], bp[1] + 5 * u[0]), P(bp[0] + 5 * u[1], bp[1] - 5 * u[0]), (0, 255, 255), 2, cv2.LINE_AA)
    cap = np.zeros((40, 600, 3), np.uint8)
    cv2.putText(cap, f"{method}  {NAMES[cause]}  {r['image']}  t={r['t']}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(cap, f"in-plane |dperp| {float(q['dperp']):.3f}   along-ISD dpar {float(q['dpar']):+.3f}   "
                     f"nearest detection to boundary ds {float(r['ds']):+.1f} px", (5, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([np.hstack([th, z]), cap])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blind = {r["t"] for r in csv.DictReader(open(C.OUT / "annotate" / "blind_review" / "review_blind.csv"))}
    pairs = {str(q["t"]): q for q in PS.read_pairs(MC.FROZEN_CSV)}
    index, tallies = [], {}
    rng = np.random.default_rng(3)
    for method in ("p4", "ref_nogeom"):
        with open(C.OUT / "scores" / "m_confusion" / f"{method}_pairs.csv") as f:
            recs = [r for r in csv.DictReader(f) if r["called"] == "True"]
        data, cause_of = {}, {}
        for r in recs:
            st = r["image"]
            if st not in data:
                z = np.load(C.OUT / "det" / method / f"{st}.npz")
                il = z["illum"].astype(bool)
                data[st] = (C.load_rgb(C.IMAGE_DIR / f"{st}.tif"), il, z["material"].astype(bool),
                            ndi.label(il, structure=np.ones((3, 3)))[0])
            cause_of[r["t"]] = subtype(r, pairs[r["t"]], data[st][1], data[st][3]) if r["cat"] == "2" else r["cat"]
        tallies[method] = dict(all=Counter(cause_of.values()),
                               not_in_blind=Counter(c for t, c in cause_of.items() if t not in blind))
        for cause in CAUSES:
            pool = [r for r in recs if cause_of[r["t"]] == cause and r["t"] not in blind]
            pool = [pool[i] for i in rng.permutation(len(pool))]
            pick, seen = [], set()
            for r in pool:                                   # different images first
                if r["image"] not in seen:
                    pick.append(r)
                    seen.add(r["image"])
                if len(pick) == 3:
                    break
            for r in pool:
                if len(pick) == 3:
                    break
                if r not in pick:
                    pick.append(r)
            if not pick:
                continue
            panels = [panel(data[r["image"]][0], data[r["image"]][1], data[r["image"]][2], pairs[r["t"]], r, method, cause)
                      for r in pick]
            cv2.imwrite(str(OUT / f"{method}_cause{cause}.png"), np.vstack(panels))
            index += [dict(method=method, cause=NAMES[cause], t=r["t"], image=r["image"], ds=r["ds"],
                           file=f"{method}_cause{cause}.png") for r in pick]
    with open(OUT / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(index[0]))
        wr.writeheader()
        wr.writerows(index)
    (OUT / "cause_tallies.json").write_text(json.dumps({m: {k: dict(v) for k, v in d.items()} for m, d in tallies.items()},
                                                       indent=1))
    (OUT / "README_SEALED.txt").write_text("Sealed until the blind label review is returned. Do not open before.\n")
    per = Counter((x["method"], x["cause"]) for x in index)
    short = [f"{m} {c}: {n}" for (m, c), n in per.items() if n < 3]
    print(f"saved {len(index)} examples in {len(per)} panels to {OUT}" + (f"; fewer than 3 available: {short}" if short else ""))


if __name__ == "__main__":
    main()
