#!/usr/bin/env python3
"""Synthetic stress set: lightness-only material edges on a SINGLE material region (the corrected lightness-only
set, 2026-11-09). Each mask lies inside one homogeneous region, so the colours on each side stay constant along its
boundary and the boundary crosses no other material edge - like a darker / lighter patch of the same material (a
stain, a repaired slab). Expected detector output: ambiguous or material, never illumination.

    illumination_edge/run.sh stress_lightonly.py build | detect | score | all

Sources (30): each original and the two benchmark-v2 base variants of it with the largest umbra (masks may fall on
injected shadows: a lightness-only change inside a shadowed region).
Placement:
  structure map  max over channels of |gradient| of log RGB blurred at sigma 2 (Sobel / 8) > 0.05, plus invalid and
                 sky pixels and, on injected sources, the injected centreline / gate edges (dilated 4 px)
  mask           blob (radius R (1 + sum a_k cos(k phi + p_k)), k = 2, 3, 5, a_k in +-0.2), R in [12, 35] px, centred
                 where the distance to the structure map is >= 1.25 R + 6, so the whole boundary lies in one region
  homogeneity    inside the mask and in the 6 px ring outside it: per-channel std of log RGB <= 0.08, and the two
                 means differ by <= 0.05 (one material on both sides before the change)
  change         I' = k I in every channel inside the mask, k from [0.4, 0.85] or [1.2, 2.5] (alternating); for k < 1
                 the model noise is restored, for k > 1 the noise is over-scaled by k (flagged, as before)
Up to 4 masks per image, 10 px apart. GT: the 1-px mask boundary on pixels valid in both images (5x5), > 3 px from
the border; surface classes lit / injected shadow / real non-lit as in the neutral-shadow set.
Scoring (t = 2 px; CIs over source images): illumination rate (should be ~0), ambiguous, material, nothing.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import common as C
import stress_lightness as SL

ROOT = C.OUT / "stress_lightness"
DETS = C.OUT / "det_stress_lightness"
METHODS = ("step_raw", "ref_w0.5", "p4", "p5")


def sources():
    with open(C.OUT / "benchmark_v2" / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] == "base"]
    out = []
    for p in C.list_images():
        rows = sorted([r for r in man if r["stem"] == p.stem], key=lambda r: -float(r["umbra_frac"]))
        out.append(dict(src=p.stem, stem=p.stem, path=str(p), gt=rows[0]["gt"], injected=False, isd=rows[0]["isd"]))
        for r in rows[:2]:
            out.append(dict(src=r["id"], stem=p.stem, path=str(C.OUT / "benchmark_v2" / "images" / f"{r['id']}.tif"),
                            gt=r["gt"], injected=True, isd=r["isd"]))
    return out


def build_one(i, s, args):
    rng = np.random.default_rng([args.seed, i, 11])
    img0 = C.load_rgb(s["path"])
    img = img0.astype(np.float64)
    H, W = img.shape[:2]
    gt = np.load(C.OUT / "benchmark_v2" / s["gt"])
    lit = gt["lit"].astype(np.float32) > 0.5
    shade = (gt["gamma"] < 0.5) & lit if s["injected"] else np.zeros((H, W), bool)
    noise = C.estimate_noise_robust(img0)
    valid = C.valid_mask(img0)
    lp = C.log_rgb(img0).astype(np.float32)
    ps = cv2.GaussianBlur(lp, (0, 0), 2)
    gm = np.max([np.hypot(cv2.Sobel(ps[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8,
                          cv2.Sobel(ps[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8) for c in range(3)], 0)
    _, sky = C.load_geom(s["stem"], (H, W))
    struct = (gm > 0.05) | ~valid | sky
    if s["injected"]:
        inj = gt["centerline"].astype(bool) | gt["gate_edge"].astype(bool) | gt["iso_nonlit"].astype(bool)
        struct |= cv2.dilate(inj.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dt = C.dist_to(struct)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = img.copy()
    label = np.zeros((H, W), np.int16)
    ks, tries = [], 0
    for m_i in range(4):
        placed = False
        for _ in range(300):
            tries += 1
            R = rng.uniform(12, 35)
            pool = np.argwhere(dt >= 1.25 * R + 6)
            if not len(pool):
                continue
            c = pool[rng.integers(len(pool))]
            a, p = rng.uniform(-0.2, 0.2, 3), rng.uniform(0, 2 * np.pi, 3)
            phi = np.arctan2(yy - c[0], xx - c[1])
            rad = R * (1 + sum(a[j] * np.cos(k * phi + p[j]) for j, k in enumerate((2, 3, 5))))
            m = np.hypot(yy - c[0], xx - c[1]) <= rad
            if m.sum() < 300 or (cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)[label > 0].any():
                continue
            ring = (cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & ~m
            ins, rg = lp[m], lp[ring]
            if ins.std(0).max() > 0.08 or rg.std(0).max() > 0.08 or np.abs(ins.mean(0) - rg.mean(0)).max() > 0.05:
                continue
            placed = True
            break
        if not placed:
            continue
        k = rng.uniform(0.4, 0.85) if m_i % 2 == 0 else rng.uniform(1.2, 2.5)
        label[m] = len(ks) + 1
        ks.append(round(float(k), 4))
        out[m] *= k
        if k < 1:
            for ch, (g, r2) in enumerate(noise):
                I0 = img[..., ch][m]
                out[..., ch][m] += rng.normal(0, 1, m.sum()) * np.sqrt(np.maximum(0.0, g * k * I0 + r2 - k * k * (g * I0 + r2)))
    out = np.clip(np.round(out), 0, 65535).astype(np.uint16)
    bnd = np.zeros((H, W), bool)
    kmap = np.zeros((H, W), np.float32)
    for j, k in enumerate(ks, 1):
        b = C.isoline((label == j).astype(np.float32))
        bnd |= b
        kmap[b] = k
    ok = cv2.erode((C.valid_mask(out) & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok[:3], ok[-3:], ok[:, :3], ok[:, -3:] = False, False, False, False
    bnd &= ok
    surface = np.where(~lit, 2, np.where(shade, 1, 0)).astype(np.uint8)
    sid = f"lightonly_{s['src']}"
    C.save_rgb(ROOT / "images" / f"{sid}.tif", out)
    np.savez_compressed(ROOT / "gt" / f"{sid}.npz", boundary=bnd, k=kmap, surface=surface, label=label)
    prev = (C.tone(out) * 0.7).astype(np.uint8)
    prev[cv2.dilate(bnd.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 0)
    cv2.imwrite(str(ROOT / "previews" / f"{sid}.jpg"), prev[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(id=sid, src=s["src"], stem=s["stem"], injected=int(s["injected"]), isd=s["isd"], n_masks=len(ks),
                ks=json.dumps(ks), boundary_px=int(bnd.sum()), lit_px=int((bnd & (surface == 0)).sum()),
                shadow_px=int((bnd & (surface == 1)).sum()), nonlit_px=int((bnd & (surface == 2)).sum()))


def build(args):
    for sub in ("images", "gt", "previews"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    rows = [build_one(i, s, args) for i, s in enumerate(sources())]
    with open(ROOT / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"lightness-only (single material): {len(rows)} images, {sum(r['n_masks'] for r in rows)} masks; boundary px: "
          f"lit {sum(r['lit_px'] for r in rows)}, injected shadow {sum(r['shadow_px'] for r in rows)}, real non-lit "
          f"{sum(r['nonlit_px'] for r in rows)}; masks per image: " +
          ", ".join(f"{r['src'][11:]} {r['n_masks']}" for r in rows if not int(r['injected'])))


def score_rows(method, det_dir=None):
    det_dir = Path(det_dir or DETS / method)
    rows = []
    for r in SL.manifest(ROOT):
        gt = np.load(ROOT / "gt" / f"{r['id']}.npz")
        B = gt["boundary"]
        di = SL.load(det_dir / f"{r['id']}.npz")
        near = lambda x: C.dist_to(x)[B] <= 2.0
        ill, amb, mat = near(di["illum"]), near(di["ambiguous"]), near(di["material"])
        rows.append(dict(method=method, stem=r["stem"], n=int(B.sum()), illum=int(ill.sum()), ambiguous=int((amb & ~ill).sum()),
                         material=int(mat.sum()), none=int((~ill & ~amb & ~mat).sum())))
    return rows


def score(args):
    L = ["| method | boundary px | illumination [95% CI] | ambiguous | material | nothing |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        R = score_rows(m)
        stems = sorted({r["stem"] for r in R})
        a = {k: np.array([sum(r[k] for r in R if r["stem"] == s) for s in stems], float) for k in ("illum", "ambiguous", "material", "none", "n")}
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        ci = np.percentile(a["illum"][idx].sum(1) / a["n"][idx].sum(1), [2.5, 97.5]).round(3).tolist()
        L.append(f"| {m} | {int(a['n'].sum())} | {a['illum'].sum() / a['n'].sum():.3f} {ci} | {a['ambiguous'].sum() / a['n'].sum():.3f} | "
                 f"{a['material'].sum() / a['n'].sum():.3f} | {a['none'].sum() / a['n'].sum():.3f} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "detect", "score", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "stress_lightness")
    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        build(args)
    if args.cmd in ("detect", "all"):
        SL.detect(args, root=ROOT, dets=DETS, step_sub="stress_lightness")
    if args.cmd in ("score", "all"):
        score(args)


if __name__ == "__main__":
    main()
