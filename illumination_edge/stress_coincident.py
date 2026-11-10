#!/usr/bin/env python3
"""Synthetic stress set (b): a shadow and a chromatic albedo change sharing the same boundary, on lit surfaces,
with exact GT for "illumination edge present". Diagnostic / Phase 5 tuning set; nothing is tuned on it here.

    illumination_edge/run.sh stress_coincident.py build   [--seed 0] [--copies 2]
    illumination_edge/run.sh stress_coincident.py detect  [--workers 8]
    illumination_edge/run.sh stress_coincident.py score   [--out outputs/scores/stress_coincident]
    illumination_edge/run.sh stress_coincident.py all

Sources: each original image, --copies times (different seeds). Per image 6 masks (blobs or polygons, radius 25-80
px, sharp binary edges, >= 90 % on the lit mask, 10 px apart), two of each kind:
  coincident   chromatic albedo change inside the mask AND a shadow whose occluder is the same mask
               -> illumination edge present
  albedo       chromatic albedo change only                       -> illumination edge absent (material edge)
  shadow       shadow only                                        -> illumination edge present (control)
Albedo change: log factors a g + c e per channel (g = neutral unit vector, e = random unit vector perpendicular to
g), a ~ U[-0.4, 0.4], c ~ U[0.15, 0.6]; for factors < 1 the noise is restored to the model level, for > 1 it is
over-scaled by the factor (flagged, as in the lightness set). Shadow: make_benchmark's model and noise compensation
(inject), occluder = the mask, penumbra w ~ U[1, 6] px (so gamma = 0.5 on the mask boundary), s ~ U[0.5, 3.5], ISD
error delta from benchmark v2's distribution (inverse-CDF knots of the real patch_ok i-pair errors), rotation axis
perpendicular to the image-mean ISD. The albedo is applied first and the shadow on top (illumination multiplies
reflectance).
GT: the mask's 1-px boundary, per pixel kind, w and the injected s; valid (5x5) in source and stressed image, on the
lit mask, > 3 px from the border. Scoring per method, t = max(2, w/2) (albedo: 2 px), "new" = > 2 px from the
method's detections on the original image:
  illum      illumination detection within t: recall on coincident / shadow, confusion on albedo
  cand       illumination or ambiguous within t (Phase 5's candidate set)
  material   material detection within t
CIs resample source images (2000, seed 0).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import common as C
import make_benchmark as MB
import stress_lightness as SL

ROOT = C.OUT / "stress_coincident"
DETS = C.OUT / "det_stress_coincident"
KINDS = {1: "coincident", 2: "albedo", 3: "shadow"}
V2_KNOTS = np.array([[0, 0], [0.25, 0.86], [0.5, 1.82], [0.75, 2.82], [0.9, 4.96], [0.95, 6.22], [1, 10]], float)
G = np.ones(3) / np.sqrt(3)


def build_one(i, stem, copy, args):
    rng = np.random.default_rng([args.seed, i, copy])
    src = C.IMAGE_DIR / f"{stem}.tif"
    img0 = C.load_rgb(src)
    img = img0.astype(np.float64)
    H, W = img.shape[:2]
    man_v1 = next(r for r in csv.DictReader(open(C.OUT / "benchmark" / "manifest.csv")) if r["stem"] == stem)
    lit = np.load(C.OUT / "benchmark" / man_v1["gt"])["lit"].astype(np.float32) > 0.5
    valid = C.valid_mask(img0)
    noise = C.estimate_noise_robust(img0)
    isd = C.load_isd(stem).astype(np.float64)
    nm = C.unit(isd[valid].mean(0)[None])[0]
    pool = np.argwhere(lit & valid)
    label = np.zeros((H, W), np.int16)
    kinds = [1, 2, 3, 1, 2, 3]
    masks = []
    for kind in kinds:
        for _ in range(300):
            c = pool[rng.integers(len(pool))]
            if not (40 <= c[0] < H - 40 and 40 <= c[1] < W - 40):
                continue
            m = SL.random_mask(rng, (H, W), c)
            if m.sum() < 500 or lit[m].mean() < 0.9:
                continue
            if (cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)[label > 0].any():
                continue
            break
        else:
            continue
        label[m] = len(masks) + 1
        masks.append(dict(kind=kind, mask=m))
    out = img.copy()
    info = []
    for j, mk in enumerate(masks, 1):
        m, kind = mk["mask"], mk["kind"]
        d = dict(mask=j, kind=KINDS[kind])
        if kind in (1, 2):                                       # chromatic albedo change, sharp
            e = np.cross(G, rng.normal(size=3))
            e /= np.linalg.norm(e)
            a, cmag = rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.6)
            f = np.exp(a * G + cmag * e)
            for ch in range(3):
                I0 = out[..., ch][m]
                out[..., ch][m] = I0 * f[ch]
                if f[ch] < 1:
                    g, r2 = noise[ch]
                    var = np.maximum(0.0, g * f[ch] * I0 + r2 - f[ch] ** 2 * (g * I0 + r2))
                    out[..., ch][m] += rng.normal(0, 1, m.sum()) * np.sqrt(var)
            d.update(albedo_log=[round(float(x), 4) for x in np.log(f)], a=round(a, 4), chroma=round(cmag, 4))
        if kind in (1, 3):                                       # shadow with the mask as occluder
            w = float(rng.uniform(1, 6))
            s = float(rng.uniform(0.5, 3.5))
            delta = float(np.interp(rng.uniform(), V2_KNOTS[:, 0], V2_KNOTS[:, 1]))
            Rm = MB.rotation(MB.random_perp_axis(rng, nm), delta)
            n_inj = C.unit(isd @ Rm.T)
            gamma = MB.gamma_from_occluder(m.astype(np.float32), w)
            cur = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
            res, _ = MB.inject(cur, gamma, n_inj, s, noise, rng.normal(size=(H, W, 3)))
            out = res.astype(np.float64)
            d.update(w=round(w, 3), s=round(s, 4), delta=round(delta, 4))
        info.append(d)
    out = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
    bnd = np.zeros((H, W), bool)
    kind_map = np.zeros((H, W), np.uint8)
    wmap = np.full((H, W), 0, np.float32)
    for j, (mk, d) in enumerate(zip(masks, info), 1):
        b = C.isoline((label == j).astype(np.float32))
        bnd |= b
        kind_map[b] = mk["kind"]
        wmap[b] = d.get("w", 0.0)
    ok = cv2.erode((C.valid_mask(out) & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok[:3], ok[-3:], ok[:, :3], ok[:, -3:] = False, False, False, False
    bnd &= ok & lit
    kind_map[~bnd] = 0
    sid = f"coinc_{stem}_c{copy}"
    C.save_rgb(ROOT / "images" / f"{sid}.tif", out)
    np.savez_compressed(ROOT / "gt" / f"{sid}.npz", boundary=bnd, kind=kind_map, w=wmap, label=label,
                        info=json.dumps(info))
    prev = (C.tone(out) * 0.7).astype(np.uint8)
    for kind, col in ((1, (255, 0, 255)), (2, (0, 220, 255)), (3, (255, 220, 0))):
        prev[cv2.dilate((kind_map == kind).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = col
    cv2.imwrite(str(ROOT / "previews" / f"{sid}.jpg"), prev[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(id=sid, src=stem, stem=stem, isd=str(C.ISD_DIR / f"{stem}_isd.tiff"), n_masks=len(masks),
                masks=json.dumps(info), **{f"{v}_px": int((kind_map == k).sum()) for k, v in KINDS.items()})


def build(args):
    for sub in ("images", "gt", "previews"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    rows = [build_one(i, p.stem, c, args) for i, p in enumerate(C.list_images()) for c in range(args.copies)]
    with open(ROOT / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"coincident stress: {len(rows)} images, {sum(r['n_masks'] for r in rows)} masks; boundary px: " +
          ", ".join(f"{v} {sum(r[f'{v}_px'] for r in rows)}" for v in KINDS.values()))


def score(args):
    man = SL.manifest(ROOT)
    rows = []
    for m in SL.METHODS:
        for r in man:
            gt = np.load(ROOT / "gt" / f"{r['id']}.npz")
            B, kind, w = gt["boundary"], gt["kind"], gt["w"]
            di, do = SL.load(DETS / m / f"{r['id']}.npz"), SL.load(C.OUT / "det" / m / f"{r['src']}.npz")
            t = np.maximum(2.0, w[B] / 2)
            near = lambda x: C.dist_to(x)[B] <= t
            ill = near(di["illum"])
            ill_new = near(di["illum"] & (C.dist_to(do["illum"]) > 2))
            cand = ill | near(di["ambiguous"])
            mat = near(di["material"])
            kb = kind[B]
            for k, v in KINDS.items():
                sel = kb == k
                rows.append(dict(method=m, id=r["id"], stem=r["stem"], kind=v, n=int(sel.sum()), illum=int(ill[sel].sum()),
                                 illum_new=int(ill_new[sel].sum()), cand=int(cand[sel].sum()), material=int(mat[sel].sum())))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def pooled(R, key):
        stems = sorted({r["stem"] for r in R})
        a = np.array([sum(r[key] for r in R if r["stem"] == s) for s in stems], float)
        b = np.array([sum(r["n"] for r in R if r["stem"] == s) for s in stems], float)
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        with np.errstate(invalid="ignore"):
            bs = a[idx].sum(1) / b[idx].sum(1)
        return a.sum() / max(b.sum(), 1), [round(float(x), 3) for x in np.nanpercentile(bs, [2.5, 97.5])]

    L = ["| method | edge kind | GT illumination | boundary px | illum [95% CI] | illum, new only | illum or ambiguous | "
         "material |", "|---|---|---|---|---|---|---|---|"]
    summ = {}
    for m in SL.METHODS:
        for v in KINDS.values():
            R = [r for r in rows if r["method"] == m and r["kind"] == v]
            res = {k: pooled(R, k) for k in ("illum", "illum_new", "cand", "material")}
            summ[f"{m}/{v}"] = dict(n=sum(r["n"] for r in R), **{k: dict(rate=round(x[0], 4), ci=x[1]) for k, x in res.items()})
            L.append(f"| {m} | {v} | {'absent' if v == 'albedo' else 'present'} | {sum(r['n'] for r in R)} | "
                     f"{res['illum'][0]:.3f} {res['illum'][1]} | {res['illum_new'][0]:.3f} | {res['cand'][0]:.3f} | "
                     f"{res['material'][0]:.3f} |")
    (args.out / "summary.json").write_text(json.dumps(summ, indent=1))
    (args.out / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "detect", "score", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "stress_coincident")
    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        build(args)
    if args.cmd in ("detect", "all"):
        SL.detect(args, root=ROOT, dets=DETS, step_sub="stress_coincident")
    if args.cmd in ("score", "all"):
        score(args)


if __name__ == "__main__":
    main()
