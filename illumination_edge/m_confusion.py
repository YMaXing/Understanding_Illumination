#!/usr/bin/env python3
"""Real m-pair confusion analysis (frozen snapshot; no label changes): why are m pairs called illumination?

    illumination_edge/run.sh m_confusion.py [--methods p4 ref_nogeom] [--out outputs/scores/m_confusion]

"Called illumination" = the primary real-pair rule (pairs_score, centre): an illum pixel of the method within 1 px of
the A-B centre segment. Methods: p4 (Phase 4 as tuned) and ref_nogeom (step - material, the reference without the
geometric mask). Per m pair:
  boundary   the material-boundary location along the segment: maximum in-plane gradient (log RGB with the map ISD n
             at the midpoint projected out, sampled every 0.5 px, smoothed sigma 1 px, inside [2, L-2]). Where the
             in-plane step is too small to locate it (|in-plane step| < max(0.05, 6 x profile noise): typical of
             lightness-only boundaries), the gradient of the projection on the pair's own step direction is used
             instead (flagged `boundary_from`).
  detection  positions s of the illum pixels within 1 px of the segment (projected on it); ds = the one nearest the
             boundary minus the boundary position; number of separate crossings (runs > 2 px apart).
  steps      along-ISD dpar and in-plane dperp of the pair (export QC columns: patch medians, map ISD at midpoint).
  sides      linear brightness (mean over channels of the patch median) and per-pixel log noise sigma at that
             brightness (robust noise model, RMS over channels), both sides.
  contour    whether the 8-connected illum component that makes the crossing also crosses an i or b pair segment
             (limited by fragmentation: Phase 4 components have a median size of ~5 px).
  in patch   all crossing pixels inside the A / B patch squares (counted by the centre rule, not by the old excl rule).
Categories (primary, in this precedence):
  (2) elsewhere   no detection within 2 px of the boundary (nearby shadow, penumbra, contact shadow, offset response)
  (3) dark/noisy  at the boundary, and the darker side's per-pixel log noise sigma >= 0.04 (borderline; distribution
                  reported)
  (4) lightness   at the boundary, the step within 15 deg of the ISD (QC angle, sign folded)
  (1) boundary    at the boundary, otherwise (a chromatic material boundary called illumination)
Overlapping flags are also cross-tabulated. Every pooled number is given with and without taiwei_cui_084.
Montages: 40 random confusions per method and 40 random m pairs NOT called illumination (per method), for a later
symmetric label review: crop around the pair, segment yellow, A green / B orange squares, the method's illum
pixels magenta, the boundary location a cyan tick; label = last digits of t, category, ds.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import pairs_score as PS

FROZEN_CSV = PS.snapshot()[1]["csv"]         # PAIRS_SNAPSHOT=v1|v2
NOISY = 0.04
CATS = {1: "(1) boundary, chromatic", 2: "(2) elsewhere on segment", 3: "(3) dark/noisy", 4: "(4) lightness-like"}


def seg_profile(p, n, q):
    ra, ca, rb, cb = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(rb - ra, cb - ca))
    u = np.array([rb - ra, cb - ca]) / L
    s = np.arange(0, L + 1e-9, 0.5)
    mr, mc = (ra + s * u[0]).astype(np.float32)[None], (ca + s * u[1]).astype(np.float32)[None]
    prof = cv2.remap(p.astype(np.float32), mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0].astype(np.float64)
    inner = np.flatnonzero((s >= 2) & (s <= L - 2))
    if not len(inner):
        inner = np.arange(len(s))
    perp = prof - (prof @ n)[:, None] * n
    ps = ndi.gaussian_filter1d(perp, 2.0, axis=0)
    gp = np.linalg.norm(np.gradient(ps, axis=0), axis=1)
    pA, pB = np.median(perp[s <= 2], 0), np.median(perp[s >= L - 2], 0)
    noise = 1.4826 * np.median(np.linalg.norm(np.diff(perp, axis=0), axis=1)) / np.sqrt(2)
    if np.linalg.norm(pB - pA) >= max(0.05, 6 * noise):
        return s, u, L, float(s[inner[np.argmax(gp[inner])]]), "in-plane"
    qA, qB = np.median(prof[s <= 2], 0), np.median(prof[s >= L - 2], 0)
    d = (qB - qA) / max(np.linalg.norm(qB - qA), 1e-9)
    f = ndi.gaussian_filter1d(prof @ d, 2.0)
    g = np.abs(np.gradient(f))
    return s, u, L, float(s[inner[np.argmax(g[inner])]]), "own-step"


def side_stats(img, noise, r, c, h):
    sl = (slice(max(r - h, 0), r + h + 1), slice(max(c - h, 0), c + h + 1))
    I = np.median(img[sl].reshape(-1, 3).astype(np.float64), 0)
    sig = np.sqrt(np.mean([(g * max(I[k], 1) + r2) / max(I[k], 1) ** 2 for k, (g, r2) in enumerate(noise)]))
    return float(I.mean()), float(sig)


def analyze(method, pairs, out):
    by_img = {}
    for q in pairs:
        by_img.setdefault(q["image"], []).append(q)
    recs = []
    cache = {}
    for st, Q in sorted(by_img.items()):
        img = C.load_rgb(C.IMAGE_DIR / f"{st}.tif")
        p = C.log_rgb(img)
        noise = C.estimate_noise_robust(img)
        isd = C.load_isd(st).astype(np.float64)
        il = np.load(C.OUT / "det" / method / f"{st}.npz")["illum"].astype(bool)
        lab, _ = ndi.label(il, structure=np.ones((3, 3)))
        ib_labels = set()
        for q in Q:
            if q["type"] in ("i", "b"):
                ib_labels |= set(seg_pixels_labels(q, lab))
        cache[st] = (img, il)
        for q in Q:
            if q["type"] != "m":
                continue
            ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
            mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
            n = isd[mr, mc] / np.linalg.norm(isd[mr, mc])
            s, u, L, s_b, src = seg_profile(p, n, q)
            pts = seg_hits(q, il)                       # (row, col) of illum px within 1 px of the segment
            called = len(pts) > 0
            rec = dict(method=method, image=st, t=q["t"], called=called, L=round(L, 2), s_boundary=round(s_b, 2),
                       boundary_from=src, dpar=float(q["dpar"]), dperp=float(q["dperp"]),
                       isd_angle_folded=q["isd_angle_folded"], weight=q["weight"], eval_subset=q["eval_subset"])
            IA, sA = side_stats(img, noise, ar, ac, int(q["half_a"]))
            IB, sB = side_stats(img, noise, br, bc, int(q["half_b"]))
            rec.update(I_A=round(IA, 1), I_B=round(IB, 1), sigma_A=round(sA, 4), sigma_B=round(sB, 4),
                       sigma_dark=round(sA if IA < IB else sB, 4))
            if called:
                sp = np.sort((pts[:, 0] - ar) * u[0] + (pts[:, 1] - ac) * u[1])
                ds = sp - s_b
                runs = 1 + int(np.sum(np.diff(sp) > 2))
                labs = set(lab[pts[:, 0], pts[:, 1]].tolist()) - {0}
                near = abs(ds[np.argmin(np.abs(ds))])
                ha, hb = int(q["half_a"]), int(q["half_b"])
                inside = ((np.abs(pts[:, 0] - ar) <= ha) & (np.abs(pts[:, 1] - ac) <= ha)) | \
                         ((np.abs(pts[:, 0] - br) <= hb) & (np.abs(pts[:, 1] - bc) <= hb))
                rec["in_patch_only"] = bool(inside.all())
                rec.update(ds=round(float(ds[np.argmin(np.abs(ds))]), 2), crossings=runs,
                           contour_crosses_ib=bool(labs & ib_labels), at_boundary=bool(near <= 2),
                           noisy=bool(rec["sigma_dark"] >= NOISY), lightness=bool(q["isd_angle_folded"] <= 15))
                rec["cat"] = 2 if not rec["at_boundary"] else 3 if rec["noisy"] else 4 if rec["lightness"] else 1
            recs.append(rec)
    return recs, cache


def seg_hits(q, mask, tol=1.0):
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    H, W = mask.shape
    r0, r1 = int(max(np.floor(min(ar, br) - tol), 0)), int(min(np.ceil(max(ar, br) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(ac, bc) - tol), 0)), int(min(np.ceil(max(ac, bc) + tol), W - 1))
    rr, cc = np.nonzero(mask[r0:r1 + 1, c0:c1 + 1])
    rr, cc = rr + r0, cc + c0
    dr, dc = br - ar, bc - ac
    L2 = dr * dr + dc * dc
    uu = np.clip(((rr - ar) * dr + (cc - ac) * dc) / L2, 0, 1) if L2 else np.zeros(len(rr))
    ok = np.hypot(rr - ar - uu * dr, cc - ac - uu * dc) <= tol + 1e-9
    return np.stack([rr[ok], cc[ok]], 1)


def seg_pixels_labels(q, lab):
    pts = seg_hits(q, lab > 0)
    return [int(x) for x in lab[pts[:, 0], pts[:, 1]]] if len(pts) else []


def montage(recs, cache, path, title_fn):
    tiles = []
    for r in recs:
        img, il = cache[r["image"]]
        q = r["_q"]
        ar, ac, br, bc = (int(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        cr, cc = (ar + br) / 2, (ac + bc) / 2
        h = int(max(24, 0.5 * np.hypot(br - ar, bc - ac) + 12))
        H, W = il.shape
        r0, c0 = int(min(max(cr - h, 0), H - 2 * h)), int(min(max(cc - h, 0), W - 2 * h))
        crop = C.tone(img[r0:r0 + 2 * h, c0:c0 + 2 * h], pct=99.0)
        k = 160 / (2 * h)
        t = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_NEAREST if k >= 2 else cv2.INTER_AREA)[..., ::-1].copy()
        m = cv2.resize(il[r0:r0 + 2 * h, c0:c0 + 2 * h].astype(np.uint8), (160, 160), interpolation=cv2.INTER_NEAREST) > 0
        t[m] = (255, 0, 255)
        P = lambda rr, cc_: (int((cc_ - c0 + 0.5) * k), int((rr - r0 + 0.5) * k))
        cv2.line(t, P(ar, ac), P(br, bc), (0, 230, 255), 1, cv2.LINE_AA)
        for (rr, cc_, hh), col in (((ar, ac, int(q["half_a"])), (0, 220, 0)), ((br, bc, int(q["half_b"])), (0, 150, 255))):
            cv2.rectangle(t, P(rr - hh, cc_ - hh), P(rr + hh, cc_ + hh), col, 1)
        L = np.hypot(br - ar, bc - ac)
        u = ((br - ar) / L, (bc - ac) / L)
        sb = r["s_boundary"]
        bp = (ar + sb * u[0], ac + sb * u[1])
        a, b = P(bp[0] - 4 * u[1], bp[1] + 4 * u[0]), P(bp[0] + 4 * u[1], bp[1] - 4 * u[0])
        cv2.line(t, a, b, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (159, 14), (0, 0, 0), -1)
        cv2.putText(t, title_fn(r), (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))


def summary(recs, label):
    L = []
    for scope, sel in (("all", lambda r: True), ("without 084", lambda r: r["image"] != "taiwei_cui_084")):
        R = [r for r in recs if sel(r)]
        Cd = [r for r in R if r["called"]]
        cat = Counter(r["cat"] for r in Cd)
        L.append(f"| {label} | {scope} | {len(R)} | {len(Cd)} ({len(Cd) / len(R):.3f}) | " +
                 " | ".join(f"{cat.get(k, 0)} ({cat.get(k, 0) / max(len(Cd), 1):.2f})" for k in (1, 2, 3, 4)) +
                 f" | {np.mean([r['contour_crosses_ib'] for r in Cd]):.2f} | {np.mean([r['crossings'] > 1 for r in Cd]):.2f} | "
                 f"{sum(r['in_patch_only'] for r in Cd)} ({sum(r['in_patch_only'] for r in Cd if r['cat'] == 2)} of them in (2)) |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["p4", "ref_nogeom"])
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "m_confusion")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = PS.read_pairs(FROZEN_CSV)
    byt = {str(q["t"]): q for q in pairs}
    all_recs = {}
    L = ["# Real m-pair confusion analysis (frozen snapshot)", "",
         "Called illumination = an illum pixel within 1 px of the A-B centre segment (primary rule). Categories (primary, "
         f"precedence 2 > 3 > 4 > 1): (2) no detection within 2 px of the material-boundary location; (3) at the boundary "
         f"and the darker side's per-pixel log noise >= {NOISY}; (4) at the boundary, step within 15 deg of the ISD; (1) at "
         "the boundary otherwise. 'Contour also crosses i/b' = the crossing illum component also crosses an i or b segment.",
         "", "| method | pairs | m pairs | called illumination | (1) boundary, chromatic | (2) elsewhere | (3) dark/noisy | "
         "(4) lightness-like | contour also crosses i/b | > 1 crossing | crossing only inside the patches |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in args.methods:
        recs, cache = analyze(m, pairs, args.out)
        for r in recs:
            r["_q"] = byt[str(r["t"])]
        all_recs[m] = recs
        L += summary(recs, m)
        rng = np.random.default_rng(0)
        called = [r for r in recs if r["called"]]
        notc = [r for r in recs if not r["called"]]
        montage([called[i] for i in rng.permutation(len(called))[:40]], cache, args.out / f"{m}_called.png",
                lambda r: f"{str(r['t'])[-5:]} {CATS[r['cat']][:3]} ds{r['ds']:+.0f} {r['image'][-3:]}")
        montage([notc[i] for i in rng.permutation(len(notc))[:40]], cache, args.out / f"{m}_not_called.png",
                lambda r: f"{str(r['t'])[-5:]} not called {r['image'][-3:]}")
    for m, recs in all_recs.items():
        Cd = [r for r in recs if r["called"]]
        L += ["", f"## {m}: details of the {len(Cd)} m pairs called illumination", "",
              "Cross-tab of the flags (at boundary x lightness-like x dark/noisy):", "",
              "| at boundary | lightness-like | dark/noisy | n | without 084 |", "|---|---|---|---|---|"]
        for ab in (True, False):
            for lt in (True, False):
                for nz in (True, False):
                    S = [r for r in Cd if r["at_boundary"] == ab and r["lightness"] == lt and r["noisy"] == nz]
                    L.append(f"| {ab} | {lt} | {nz} | {len(S)} | {sum(r['image'] != 'taiwei_cui_084' for r in S)} |")
        q = lambda key, S: np.nanpercentile([abs(r[key]) for r in S], [25, 50, 75]).round(3).tolist() if S else "-"
        NC = [r for r in recs if not r["called"]]
        L += ["", "| quantity (p25 / p50 / p75) | called | not called |", "|---|---|---|"]
        for key in ("dperp", "dpar", "isd_angle_folded", "sigma_dark", "I_A", "I_B"):
            L.append(f"| {'|' + key + '|' if key in ('dpar',) else key} | {q(key, Cd)} | {q(key, NC)} |")
        L.append(f"| distance of the nearest crossing to the boundary, px | {q('ds', Cd)} | - |")
        E = [abs(r["ds"]) for r in Cd if r["cat"] == 2]
        b = np.histogram(E, [2, 4, 8, 16, 1e9])[0]
        L += ["", f"Category (2) by distance of the nearest crossing from the boundary: 2-4 px {b[0]}, 4-8 px {b[1]}, "
              f"8-16 px {b[2]}, > 16 px {b[3]} (without 084: " +
              ", ".join(str(x) for x in np.histogram([abs(r['ds']) for r in Cd if r['cat'] == 2 and r['image'] != 'taiwei_cui_084'],
                                                     [2, 4, 8, 16, 1e9])[0]) + "). Undefined QC step (invalid patch px): "
              f"{sum(1 for r in recs if not np.isfinite(r['dperp']))} m pairs."]
        L += ["", f"Boundary located from the in-plane gradient for {np.mean([r['boundary_from'] == 'in-plane' for r in recs]):.2f} "
              f"of all m pairs (else from the own-step gradient). Per image (called / m pairs): " +
              ", ".join(f"{s[-3:]} {sum(r['called'] for r in recs if r['image'] == s)}/{sum(r['image'] == s for r in recs)}"
                        for s in sorted({r['image'] for r in recs}))]
        with open(args.out / f"{m}_pairs.csv", "w", newline="") as f:
            keys = [k for k in recs[0] if not k.startswith("_")] + ["ds", "crossings", "contour_crosses_ib", "at_boundary",
                                                                    "noisy", "lightness", "in_patch_only", "cat"]
            keys = list(dict.fromkeys(keys))
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(recs)
    L += ["", "Montages: `<method>_called.png` (40 random confusions) and `<method>_not_called.png` (40 random m pairs not "
          "called): segment yellow, A green / B orange squares, the method's illum pixels magenta, boundary location cyan tick."]
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
