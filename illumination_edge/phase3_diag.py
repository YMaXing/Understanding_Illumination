#!/usr/bin/env python3
"""Phase 3 diagnostics on the synthetic benchmark.

    illumination_edge/run.sh phase3_diag.py localization [--method step_raw] [--out outputs/scores/diag]
    illumination_edge/run.sh phase3_diag.py confusion    [--method ref_w0.5]

localization: for every lit-surface centreline pixel of the base set, the signed distance to the nearest NEW illum
  detection of the injected image (new = more than 2 px from the original image's detections, as in bench_score).
  Sign: + when the detection lies on the lit side (displacement . grad gamma > 0), - on the shadow side. Pixels with
  no new detection within --cap (20) px are counted as misses. Histograms (overall and w < 3) are drawn with OpenCV
  (matplotlib is not installed) to localization.png; numbers to localization.json.
confusion: material confusion of the method on the base set vs its delta = 0 twins (same variants, same geometry,
  only the injected ISD rotation differs), and split at delta = atan(0.06) = 3.43 deg, material_edges' alpha. CIs
  resample source images (2000, seed 0), as bench_score.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

ALPHA_DEG = float(np.degrees(np.arctan(0.06)))


def signed_distances(bench, det, cap):
    out = []
    with open(bench / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] == "base"]
    for r in man:
        gt = np.load(bench / r["gt"])
        Cl = gt["centerline"].astype(bool) & gt["score_valid"].astype(bool)
        if not Cl.any():
            continue
        o = np.load(det / f"{r['stem']}.npz")["illum"].astype(bool)
        i = np.load(det / f"{r['id']}.npz")["illum"].astype(bool)
        new = i & (C.dist_to(o) > 2)
        g = cv2.GaussianBlur(gt["gamma"].astype(np.float32), (0, 0), 1.0)
        gy, gx = np.gradient(g)
        pr, pc = np.nonzero(Cl)
        if new.any():
            d, (ir, ic) = ndi.distance_transform_edt(~new, return_indices=True)
            dist = d[pr, pc]
            proj = (ir[pr, pc] - pr) * gy[pr, pc] + (ic[pr, pc] - pc) * gx[pr, pc]
            sd = np.sign(proj) * dist
        else:
            dist = np.full(len(pr), np.inf)
            sd = dist.copy()
        w = float(r["w"])
        for a, b in zip(sd, dist):
            out.append((w, max(2.0, w / 2), a if b <= cap else np.nan))
    return np.array(out)


def stats(a):
    w, t, sd = a.T
    hit = ~np.isnan(sd)
    s = sd[hit]
    return dict(n=int(len(sd)), miss_beyond_cap=round(float(1 - hit.mean()), 4),
                median_signed=round(float(np.median(s)), 3), mean_signed=round(float(np.mean(s)), 3),
                median_abs=round(float(np.median(np.abs(s))), 3),
                frac_shadow_side=round(float((s < 0).mean()), 4), frac_lit_side=round(float((s > 0).mean()), 4),
                frac_exact=round(float((s == 0).mean()), 4),
                within_t=round(float((np.abs(sd) <= t)[hit].sum() / len(sd)), 4),
                within_t1=round(float((np.abs(sd) <= t + 1)[hit].sum() / len(sd)), 4),
                percentiles_signed={p: round(float(np.percentile(s, p)), 2) for p in (5, 25, 50, 75, 95)})


def panel(a, title, W=1000, H=330, lim=12, binw=0.5):
    img = np.full((H, W, 3), 255, np.uint8)
    sd = a[:, 2]
    n = len(sd)
    edges = np.arange(-lim, lim + binw, binw)
    h = np.histogram(np.clip(sd[~np.isnan(sd)], -lim + 1e-6, lim - 1e-6), edges)[0] / n
    x0, x1, y0, y1 = 60, W - 20, 40, H - 50
    sx = (x1 - x0) / (2 * lim)
    top = max(h.max() * 1.1, 1e-6)
    for k, v in enumerate(h):
        xa, xb = int(x0 + (edges[k] + lim) * sx) + 1, int(x0 + (edges[k + 1] + lim) * sx) - 1
        col = (60, 120, 230) if edges[k] >= 0 else (40, 150, 60)       # BGR: orange-ish lit side, green shadow
        cv2.rectangle(img, (xa, int(y1 - v / top * (y1 - y0))), (xb, y1), col, -1)
    cv2.line(img, (x0, y1), (x1, y1), (0, 0, 0), 1)
    for xt in range(-lim, lim + 1, 2):
        xx = int(x0 + (xt + lim) * sx)
        cv2.line(img, (xx, y1), (xx, y1 + 5), (0, 0, 0), 1)
        cv2.putText(img, str(xt), (xx - 8, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    xz = int(x0 + lim * sx)
    cv2.line(img, (xz, y0), (xz, y1), (0, 0, 0), 1)
    for yt in np.linspace(0, top, 5):
        yy = int(y1 - yt / top * (y1 - y0))
        cv2.putText(img, f"{yt:.3f}", (5, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1, cv2.LINE_AA)
    st = stats(a)
    cv2.putText(img, title, (x0, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"n={st['n']}  median {st['median_signed']:+.2f} px  shadow side {st['frac_shadow_side']:.2f}  "
                     f"lit side {st['frac_lit_side']:.2f}  no detection within cap {st['miss_beyond_cap']:.2f}",
                (x0, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "signed distance, px  (- shadow side | + lit side); fraction of centreline px per 0.5 px bin",
                (x0 + 330, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def localization(args):
    a = signed_distances(args.bench, C.OUT / "det" / args.method, args.cap)
    res = dict(method=args.method, cap_px=args.cap, sign="+ = lit side", overall=stats(a), w_lt_3=stats(a[a[:, 0] < 3]),
               w_3_6=stats(a[(a[:, 0] >= 3) & (a[:, 0] < 6)]), w_6_10=stats(a[(a[:, 0] >= 6) & (a[:, 0] < 10)]),
               w_ge_10=stats(a[a[:, 0] >= 10]))
    args.out.mkdir(parents=True, exist_ok=True)
    img = np.vstack([panel(a, f"{args.method}: all base variants"), panel(a[a[:, 0] < 3], f"{args.method}: w < 3")])
    cv2.imwrite(str(args.out / f"localization_{args.method}.png"), img)
    (args.out / f"localization_{args.method}.json").write_text(json.dumps(res, indent=1))
    for k in ("overall", "w_lt_3", "w_3_6", "w_6_10", "w_ge_10"):
        print(k, json.dumps(res[k]))


def boot_img(rows, key_num, key_den, reps=2000, seed=0):
    stems = sorted({r["stem"] for r in rows})
    a = np.array([sum(r[key_num] for r in rows if r["stem"] == s) for s in stems], float)
    b = np.array([sum(r[key_den] for r in rows if r["stem"] == s) for s in stems], float)
    idx = np.random.default_rng(seed).integers(0, len(stems), (reps, len(stems)))
    return a, b, idx


def confusion(args):
    with open(C.OUT / "scores" / args.method / "per_variant.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n_center", "n_conf"):
            r[k] = int(r[k])
        r["delta"] = float(r["delta"])
    base = {r["id"]: r for r in rows if r["set"] == "base"}
    d0 = {r["id"][:-3]: r for r in rows if r["set"] == "d0"}
    res = {}
    for name, sel in (("all", lambda r: True), (f"delta <= {ALPHA_DEG:.2f}", lambda r: r["delta"] <= ALPHA_DEG),
                      (f"delta > {ALPHA_DEG:.2f}", lambda r: r["delta"] > ALPHA_DEG)):
        ids = [k for k, r in base.items() if sel(r) and k in d0]
        B = [base[k] for k in ids]
        Z = [dict(d0[k], stem=base[k]["stem"]) for k in ids]
        ab, bb, idx = boot_img(B, "n_conf", "n_center")
        az, bz, _ = boot_img(Z, "n_conf", "n_center")
        cb, cz = ab[idx].sum(1) / bb[idx].sum(1), az[idx].sum(1) / bz[idx].sum(1)
        ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
        res[name] = dict(n_variants=len(ids), base=round(ab.sum() / bb.sum(), 4), base_ci=ci(cb),
                         d0=round(az.sum() / bz.sum(), 4), d0_ci=ci(cz),
                         diff=round(ab.sum() / bb.sum() - az.sum() / bz.sum(), 4), diff_ci=ci(cb - cz))
        print(name, json.dumps(res[name]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"confusion_delta_{args.method}.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["localization", "confusion"])
    ap.add_argument("--method")
    ap.add_argument("--bench", type=Path, default=C.OUT / "benchmark")
    ap.add_argument("--cap", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "diag")
    args = ap.parse_args()
    args.method = args.method or ("step_raw" if args.cmd == "localization" else "ref_w0.5")
    localization(args) if args.cmd == "localization" else confusion(args)


if __name__ == "__main__":
    main()
