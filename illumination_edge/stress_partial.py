#!/usr/bin/env python3
"""Synthetic stress set (b'): a shadow that follows a chromatic material boundary for part of its length (30-70 %)
and leaves it smoothly elsewhere. The realistic coincident case (a shadow running along a curb, then off it): clean
shadow sections exist on the same contour, so a contour-level detector can carry the step into the coincident part.

    illumination_edge/run.sh stress_partial.py build | detect | score | all

Per source image (each original, --copies times), on lit surfaces, non-overlapping:
  2 partial masks   material blob M (polar radius r_M(phi) = R (1 + sum_k a_k cos(k phi + p_k)), k = 2, 3, 5,
                    a_k in +-0.2, R 30-70 px) with a chromatic albedo change (as in the coincident set), and a shadow
                    whose occluder S has r_S(phi) = r_M(phi) + d(phi): d = 0 on a random arc of 30-70 % of the angles
                    (coincident) and D sin^2(pi t) on the rest (t in [0, 1] across that arc, D 8-20 px), so the shadow
                    edge leaves the material boundary tangentially. Shadow: make_benchmark.inject, w 1-4 px, s 0.5-3.5,
                    delta from the v2 distribution.
  2 albedo masks    chromatic albedo change only (as in the coincident set).
GT boundary pixel kinds: coincident (shadow edge on the material boundary; illumination present), shadow (the
clean part of the same shadow edge; present), albedo_in_shadow (the material boundary where it runs inside the
shadow, d > 0.5 px; absent), albedo (albedo-only masks; absent). The coincident fraction of each shadow edge (by
length) is recorded. Scoring as stress_coincident.py (t = max(2, w/2), CIs over source images).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import common as C
import make_benchmark as MB
import stress_coincident as SC
import stress_lightness as SL

ROOT = C.OUT / "stress_partial"
DETS = C.OUT / "det_stress_partial"
KINDS = {1: "coincident", 2: "albedo", 3: "shadow", 4: "albedo_in_shadow"}


def polar(shape, c, rfun):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    phi = np.arctan2(yy - c[0], xx - c[1])
    return np.hypot(yy - c[0], xx - c[1]) <= rfun(phi), phi


def build_one(i, stem, copy, args):
    rng = np.random.default_rng([args.seed, i, copy, 7])
    img0 = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    img = img0.astype(np.float64)
    H, W = img.shape[:2]
    man_v1 = next(r for r in csv.DictReader(open(C.OUT / "benchmark" / "manifest.csv")) if r["stem"] == stem)
    lit = np.load(C.OUT / "benchmark" / man_v1["gt"])["lit"].astype(np.float32) > 0.5
    valid = C.valid_mask(img0)
    noise = C.estimate_noise_robust(img0)
    isd = C.load_isd(stem).astype(np.float64)
    nm = C.unit(isd[valid].mean(0)[None])[0]
    pool = np.argwhere(lit & valid)
    occupied = np.zeros((H, W), bool)
    out = img.copy()
    kind_map = np.zeros((H, W), np.uint8)
    wmap = np.zeros((H, W), np.float32)
    info = []
    for kind in (1, 2, 1, 2):
        for _ in range(400):
            c = pool[rng.integers(len(pool))]
            R = rng.uniform(30, 70)
            if not (R + 30 <= c[0] < H - R - 30 and R + 30 <= c[1] < W - R - 30):
                continue
            a, p = rng.uniform(-0.2, 0.2, 3), rng.uniform(0, 2 * np.pi, 3)
            rM = lambda phi, a=a, p=p, R=R: R * (1 + sum(a[j] * np.cos(k * phi + p[j]) for j, k in enumerate((2, 3, 5))))
            if kind == 1:
                f, D, phi0 = rng.uniform(0.3, 0.7), rng.uniform(8, 20), rng.uniform(-np.pi, np.pi)

                def dfun(phi, f=f, D=D, phi0=phi0):
                    t = ((phi - phi0) % (2 * np.pi)) / (2 * np.pi)            # 0..1 around the blob
                    u = np.clip((t - f) / (1 - f), 0, 1)                      # the non-coincident arc
                    return np.where(t < f, 0.0, D * np.sin(np.pi * u) ** 2)
                rS = lambda phi, rM=rM, dfun=dfun: rM(phi) + dfun(phi)
            else:
                rS = rM
            Mm, phi = polar((H, W), c, rM)
            Sm, _ = polar((H, W), c, rS)
            if lit[Sm].mean() < 0.9 or (cv2.dilate(Sm.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)[occupied].any():
                continue
            break
        else:
            continue
        occupied |= Sm
        d = dict(kind="partial" if kind == 1 else "albedo")
        e = np.cross(SC.G, rng.normal(size=3))
        e /= np.linalg.norm(e)
        av, cmag = rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.6)
        fac = np.exp(av * SC.G + cmag * e)
        for ch in range(3):
            I0 = out[..., ch][Mm]
            out[..., ch][Mm] = I0 * fac[ch]
            if fac[ch] < 1:
                g, r2 = noise[ch]
                out[..., ch][Mm] += rng.normal(0, 1, Mm.sum()) * np.sqrt(np.maximum(0.0, g * fac[ch] * I0 + r2 - fac[ch] ** 2 * (g * I0 + r2)))
        d.update(albedo_log=[round(float(x), 4) for x in np.log(fac)])
        bM = C.isoline(Mm.astype(np.float32))
        if kind == 1:
            w, s = float(rng.uniform(1, 4)), float(rng.uniform(0.5, 3.5))
            delta = float(np.interp(rng.uniform(), SC.V2_KNOTS[:, 0], SC.V2_KNOTS[:, 1]))
            Rm = MB.rotation(MB.random_perp_axis(rng, nm), delta)
            gamma = MB.gamma_from_occluder(Sm.astype(np.float32), w)
            cur = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
            res, _ = MB.inject(cur, gamma, C.unit(isd @ Rm.T), s, noise, rng.normal(size=(H, W, 3)))
            out = res.astype(np.float64)
            bS = C.isoline(Sm.astype(np.float32))
            dv = (rS(phi) - rM(phi)).astype(np.float32)
            coinc = bS & (dv < 0.5)
            kind_map[bS & ~coinc] = 3
            kind_map[coinc] = 1
            kind_map[bM & (dv >= 0.5) & ~bS] = 4
            wmap[bS] = w
            d.update(w=round(w, 3), s=round(s, 4), delta=round(delta, 4), coincident_fraction=round(float(coinc.sum() / max(bS.sum(), 1)), 3))
        else:
            kind_map[bM] = 2
        info.append(d)
    out = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
    ok = cv2.erode((C.valid_mask(out) & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok[:3], ok[-3:], ok[:, :3], ok[:, -3:] = False, False, False, False
    bnd = (kind_map > 0) & ok & lit
    kind_map[~bnd] = 0
    sid = f"partial_{stem}_c{copy}"
    C.save_rgb(ROOT / "images" / f"{sid}.tif", out)
    np.savez_compressed(ROOT / "gt" / f"{sid}.npz", boundary=bnd, kind=kind_map, w=wmap, info=json.dumps(info))
    prev = (C.tone(out) * 0.7).astype(np.uint8)
    for k_, col in ((1, (255, 0, 255)), (2, (0, 220, 255)), (3, (255, 220, 0)), (4, (0, 120, 255))):
        prev[cv2.dilate((kind_map == k_).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = col
    cv2.imwrite(str(ROOT / "previews" / f"{sid}.jpg"), prev[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(id=sid, src=stem, stem=stem, isd=str(C.ISD_DIR / f"{stem}_isd.tiff"), n_masks=len(info), masks=json.dumps(info),
                **{f"{v}_px": int((kind_map == k).sum()) for k, v in KINDS.items()})


def build(args):
    for sub in ("images", "gt", "previews"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    rows = [build_one(i, p.stem, c, args) for i, p in enumerate(C.list_images()) for c in range(args.copies)]
    with open(ROOT / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    fr = [m["coincident_fraction"] for r in rows for m in json.loads(r["masks"]) if "coincident_fraction" in m]
    print(f"partial stress: {len(rows)} images, {sum(r['n_masks'] for r in rows)} masks; boundary px: " +
          ", ".join(f"{v} {sum(r[f'{v}_px'] for r in rows)}" for v in KINDS.values()) +
          f"; coincident fraction of the shadow edges: median {np.median(fr):.2f} [{min(fr):.2f}, {max(fr):.2f}]")


def score_rows(method, det_dir, root=ROOT):
    rows = []
    for r in SL.manifest(root):
        gt = np.load(root / "gt" / f"{r['id']}.npz")
        B = gt["boundary"]
        di = SL.load(Path(det_dir) / f"{r['id']}.npz")
        t = np.maximum(2.0, gt["w"][B] / 2)
        near = lambda x: C.dist_to(x)[B] <= t
        ill, amb = near(di["illum"]), near(di["ambiguous"])
        kb = gt["kind"][B]
        for k, v in KINDS.items():
            sel = kb == k
            rows.append(dict(method=method, stem=r["stem"], kind=v, n=int(sel.sum()), illum=int(ill[sel].sum()),
                             cand=int((ill | amb)[sel].sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "detect", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        build(args)
    if args.cmd in ("detect", "all"):
        SL.detect(args, root=ROOT, dets=DETS, step_sub="stress_partial")


if __name__ == "__main__":
    main()
