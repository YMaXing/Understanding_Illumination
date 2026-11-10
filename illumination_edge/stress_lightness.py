#!/usr/bin/env python3
"""Synthetic stress set "neutral-shadow" (renamed 2026-11-09; built as the "lightness-only" set). Each mask multiplies
whatever lies underneath by one factor k, so its boundary crosses other materials with a constant step: physically a
shadow whose ISD is neutral. Expected output there: illumination or ambiguous (not material). The single-material
lightness-only set is stress_lightonly.py. Also holds the shared stress-set detection code (detect, load, manifest).

Original description (the construction is unchanged):

    illumination_edge/run.sh stress_lightness.py build   [--seed 0] [--masks 4]
    illumination_edge/run.sh stress_lightness.py detect  [--workers 8]
    illumination_edge/run.sh stress_lightness.py score   [--out outputs/scores/stress]
    illumination_edge/run.sh stress_lightness.py all

A lightness-only material change is a pure albedo scaling, I' = k I in every channel, i.e. a log step along the
neutral direction (1,1,1). Physically it is identical to a shadow whose ISD is neutral, and it preserves log texture
exactly, so only the colour test (ISD vs neutral) can separate it from a shadow.

Sources (30): each original image, plus the two base-set benchmark variants of it with the largest umbra (so edges
also fall on injected shadows). Per source, --masks random masks (blobs or polygons, radius 25-80 px) with SHARP
binary edges and no overlaps (10 px apart). Each mask gets one k, drawn half from [0.4, 0.85] (darker) and half from
[1.2, 2.5] (brighter). Half the masks of an injected source are centred in its injected umbra. Noise: for k < 1,
Gaussian noise is added to restore the model variance at the new level (as make_benchmark does); for k > 1 the
source noise is scaled by k, about sqrt(k) more than a real brighter material would have (can't be removed; flagged).
Values are clipped to 65535; saturated pixels are invalid and excluded from scoring.

GT: the 1-px boundary of each mask, on pixels valid in source and stressed image (5x5 neighbourhood), more than 3 px
from the image border and from the injected shadow's centreline and gate edge. Surface class per boundary pixel:
lit (lit mask and not injected shadow), injected shadow (injected gamma < 0.5 on a lit surface), real non-lit
(outside the lit mask: real shadows or dark materials - approximate).

Scoring, per method (step_raw, ref_w0.5, p4), tolerance t = 2 px, "new" = more than 2 px from the method's
detections on the source image:
  illum      fraction of boundary px with an illum detection within t (PRIMARY: should be ~0)
  illum_new  same, counting only new illum detections
  ambiguous  an ambiguous detection within t and no illum
  material   a material detection within t (any / new)
Pooled over sources, by surface class, by k range and per image; 95% CIs resample images (2000, seed 0).
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import baseline_ref as BR
import common as C
import illum_edges as IE

STRESS = C.OUT / "stress_neutral_shadow"          # renamed 2026-11-09 (was outputs/stress): see the docstring
DETS = C.OUT / "det_stress_neutral_shadow"
METHODS = ("step_raw", "ref_w0.5", "p4", "p4v2", "p5")
P4_PARAMS = {"p4": C.OUT / "p4" / "params.json", "p4v2": C.OUT / "p4_v2" / "params.json"}
T_PX = 2.0


# ---------------------------------------------------------------- build
def sources():
    with open(C.OUT / "benchmark" / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] == "base"]
    out = []
    for p in C.list_images():
        rows = sorted([r for r in man if r["stem"] == p.stem], key=lambda r: -float(r["umbra_frac"]))
        out.append(dict(src=p.stem, stem=p.stem, path=str(p), gt=rows[0]["gt"], injected=False, isd=rows[0]["isd"]))
        for r in rows[:2]:
            out.append(dict(src=r["id"], stem=p.stem, path=str(C.OUT / "benchmark" / "images" / f"{r['id']}.tif"),
                            gt=r["gt"], injected=True, isd=r["isd"]))
    return out


def random_mask(rng, shape, centre):
    H, W = shape
    R = rng.uniform(25, 80)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if rng.random() < 0.5:                                     # blob: radius modulated by a few harmonics
        ang = np.arctan2(yy - centre[0], xx - centre[1])
        rad = R * (1 + sum(rng.uniform(-0.25, 0.25) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in (2, 3, 5)))
        return np.hypot(yy - centre[0], xx - centre[1]) <= rad
    n = int(rng.integers(3, 8))                                # polygon
    a = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = R * rng.uniform(0.6, 1.0, n)
    pts = np.stack([centre[1] + r * np.cos(a), centre[0] + r * np.sin(a)], 1).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m > 0


def build_one(i, s, args):
    rng = np.random.default_rng([args.seed, i])
    img = C.load_rgb(s["path"]).astype(np.float64)
    H, W = img.shape[:2]
    gt = np.load(C.OUT / "benchmark" / s["gt"])
    lit = gt["lit"].astype(np.float32) > 0.5
    shade = (gt["gamma"] < 0.5) & lit if s["injected"] else np.zeros((H, W), bool)
    noise = C.estimate_noise_robust(img.astype(np.uint16))
    valid = C.valid_mask(img)
    out = img.copy()
    label = np.zeros((H, W), np.int16)
    ks = []
    pools = (np.argwhere(shade & valid), np.argwhere(valid))
    for m_i in range(args.masks):
        pool = pools[0] if (s["injected"] and m_i % 2 == 0 and len(pools[0])) else pools[1]
        for _ in range(200):
            c = pool[rng.integers(len(pool))]
            if not (40 <= c[0] < H - 40 and 40 <= c[1] < W - 40):
                continue
            m = random_mask(rng, (H, W), c)
            if m.sum() < 500 or (cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)[label > 0].any():
                continue
            break
        else:
            continue
        k = rng.uniform(0.4, 0.85) if m_i % 2 == 0 else rng.uniform(1.2, 2.5)
        label[m] = len(ks) + 1
        ks.append(round(float(k), 4))
        out[m] *= k
        if k < 1:                                              # restore the model noise at the darker level
            for ch, (g, r2) in enumerate(noise):
                I0 = img[..., ch][m]
                var = np.maximum(0.0, g * k * I0 + r2 - k * k * (g * I0 + r2))
                out[..., ch][m] += rng.normal(0, 1, m.sum()) * np.sqrt(var)
    out = np.clip(np.round(out), 0, 65535).astype(np.uint16)
    # GT boundary: 1-px isoline of each mask; valid in both images (5x5); away from border and injected edges
    bnd = np.zeros((H, W), bool)
    kmap = np.zeros((H, W), np.float32)
    for j, k in enumerate(ks, 1):
        b = C.isoline((label == j).astype(np.float32))
        bnd |= b
        kmap[b] = k
    ok = cv2.erode((C.valid_mask(out) & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok[:3], ok[-3:], ok[:, :3], ok[:, -3:] = False, False, False, False
    if s["injected"]:
        ok &= C.dist_to(gt["centerline"].astype(bool) | gt["gate_edge"].astype(bool) | gt["iso_nonlit"].astype(bool)) > 3
    bnd &= ok
    surface = np.where(~lit, 2, np.where(shade, 1, 0)).astype(np.uint8)    # 0 lit, 1 injected shadow, 2 real non-lit
    sid = f"stress_{s['src']}"
    C.save_rgb(STRESS / "images" / f"{sid}.tif", out)
    np.savez_compressed(STRESS / "gt" / f"{sid}.npz", boundary=bnd, k=kmap, surface=surface, label=label)
    prev = (C.tone(out) * 0.7).astype(np.uint8)
    prev[cv2.dilate(bnd.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 0)
    cv2.imwrite(str(STRESS / "previews" / f"{sid}.jpg"), prev[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(id=sid, src=s["src"], stem=s["stem"], injected=int(s["injected"]), isd=s["isd"], n_masks=len(ks),
                ks=json.dumps(ks), boundary_px=int(bnd.sum()), lit_px=int((bnd & (surface == 0)).sum()),
                shadow_px=int((bnd & (surface == 1)).sum()), nonlit_px=int((bnd & (surface == 2)).sum()),
                saturated_px=int((out >= C.SAT).any(-1).sum()))


def build(args):
    for sub in ("images", "gt", "previews"):
        (STRESS / sub).mkdir(parents=True, exist_ok=True)
    rows = [build_one(i, s, args) for i, s in enumerate(sources())]
    with open(STRESS / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"stress: {len(rows)} images, {sum(r['n_masks'] for r in rows)} masks, boundary px: "
          f"lit {sum(r['lit_px'] for r in rows)}, injected shadow {sum(r['shadow_px'] for r in rows)}, "
          f"real non-lit {sum(r['nonlit_px'] for r in rows)}")


# ---------------------------------------------------------------- detect
def manifest(root=STRESS):
    with open(root / "manifest.csv") as f:
        return list(csv.DictReader(f))


def _p4_one(job):
    """One stress image through IE.detect with one Phase 4 parameter file (features computed once per image)."""
    cv2.setNumThreads(1)
    sid, isd_path, root, dets = job
    img = C.load_rgb(Path(root) / "images" / f"{sid}.tif")
    idx, feats, Dedges, F, dt = IE.candidates(img, cv2.imread(isd_path, cv2.IMREAD_UNCHANGED))
    cache = Path(root) / "p4_cache"                    # same format as illum_edges' caches, for operating curves
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / f"{sid}.npz", shape=np.array(img.shape[:2]), idx=idx,
                        Dedges=np.packbits(Dedges.ravel()), runtime_s=dt, **feats)
    for name, pp in P4_PARAMS.items():
        P = dict(IE.DEFAULTS, **json.loads(Path(pp).read_text()))
        o = IE.classify(img.shape[:2], idx, feats, Dedges, P)
        np.savez_compressed(Path(dets) / name / f"{sid}.npz", illum=o["illum"], material=o["material"],
                            ambiguous=o["ambiguous"], rejected=o["rejected"])
    return sid


def detect(args, root=STRESS, dets=DETS, step_sub="stress_neutral_shadow"):
    """step_raw / ref_w0.5 (the reference pipeline, identical code) and p4 / p4v2 on every image of a stress set."""
    man = manifest(root)
    for m in METHODS:
        (dets / m).mkdir(parents=True, exist_ok=True)
    BR.step_batch(root / "images", BR.BASE / "step" / step_sub, args.workers)
    BR.MAT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(BR._material_one, [(r["id"], root / "images" / f"{r['id']}.tif", Path(r["isd"])) for r in man]))
        list(ex.map(_p4_one, [(r["id"], r["isd"], str(root), str(dets)) for r in man]))
    for r in man:
        step, _ = BR.load_step(r["id"], r["stem"], sub=step_sub)
        mat = np.load(BR.MAT / f"{r['id']}.npz")["edges"].astype(bool)
        w, _ = C.load_geom(r["stem"], step.shape)
        ref = BR.reference_masks(step, mat, w)
        np.savez_compressed(dets / "step_raw" / f"{r['id']}.npz", illum=ref["step_raw"], material=np.zeros_like(step))
        np.savez_compressed(dets / "ref_w0.5" / f"{r['id']}.npz", illum=ref["ref_w0.5"], material=mat)
    print(f"detect: {len(man)} stress images, {time.time() - t:.0f} s (material + p4)")


# ---------------------------------------------------------------- score
def load(path):
    z = np.load(path)
    il = z["illum"].astype(bool)
    return {k: (z[k].astype(bool) if k in z.files else np.zeros_like(il)) for k in ("illum", "material", "ambiguous")}


def score(args):
    man = manifest()
    rows = []
    for m in METHODS:
        for r in man:
            gt = np.load(STRESS / "gt" / f"{r['id']}.npz")
            B = gt["boundary"]
            di = load(DETS / m / f"{r['id']}.npz")
            src = C.OUT / "det" / m / f"{r['src']}.npz"
            # methods without detections on the v1 source variants (Phase 5): every detection counts as new
            do = load(src) if src.exists() else {k: np.zeros_like(v) for k, v in di.items()}
            near = lambda x: C.dist_to(x)[B] <= T_PX
            ill = near(di["illum"])
            ill_new = near(di["illum"] & (C.dist_to(do["illum"]) > 2))
            amb = near(di["ambiguous"]) & ~ill
            mat = near(di["material"])
            mat_new = near(di["material"] & (C.dist_to(do["material"]) > 2))
            k, surf = gt["k"][B], gt["surface"][B]
            for cls_name, sel in (("all", np.ones(len(k), bool)), ("lit", surf == 0), ("injected shadow", surf == 1),
                                  ("real non-lit", surf == 2), ("k < 1 (darker)", k < 1), ("k > 1 (brighter)", k > 1)):
                rows.append(dict(method=m, id=r["id"], stem=r["stem"], group=cls_name, n=int(sel.sum()),
                                 illum=int(ill[sel].sum()), illum_new=int(ill_new[sel].sum()), ambiguous=int(amb[sel].sum()),
                                 material=int(mat[sel].sum()), material_new=int(mat_new[sel].sum()),
                                 none=int((~ill & ~amb & ~mat)[sel].sum())))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def pooled(R, key):
        stems = sorted({r["stem"] for r in R})
        a = np.array([sum(r[key] for r in R if r["stem"] == s) for s in stems], float)
        b = np.array([sum(r["n"] for r in R if r["stem"] == s) for s in stems], float)
        if b.sum() == 0:
            return float("nan"), [float("nan")] * 2
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        with np.errstate(invalid="ignore"):
            bs = a[idx].sum(1) / b[idx].sum(1)
        return a.sum() / b.sum(), [round(float(x), 3) for x in np.nanpercentile(bs, [2.5, 97.5])]

    L = ["| method | edges | boundary px | illum [95% CI] | illum, new only | ambiguous | material (any) | material, new | "
         "nothing |", "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for m in METHODS:
        for g in ("all", "lit", "injected shadow", "real non-lit", "k < 1 (darker)", "k > 1 (brighter)"):
            R = [r for r in rows if r["method"] == m and r["group"] == g]
            n = sum(r["n"] for r in R)
            v = {k: pooled(R, k) for k in ("illum", "illum_new", "ambiguous", "material", "material_new", "none")}
            summ[f"{m}/{g}"] = dict(n=n, **{k: dict(rate=round(x[0], 4), ci=x[1]) for k, x in v.items()})
            L.append(f"| {m} | {g} | {n} | {v['illum'][0]:.3f} {v['illum'][1]} | {v['illum_new'][0]:.3f} | "
                     f"{v['ambiguous'][0]:.3f} | {v['material'][0]:.3f} | {v['material_new'][0]:.3f} | {v['none'][0]:.3f} |")
    L += ["", "Per image (all edges): illum rate", "", "| image | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for s in sorted({r["stem"] for r in rows}):
        vals = []
        for m in METHODS:
            R = [r for r in rows if r["method"] == m and r["group"] == "all" and r["stem"] == s]
            vals.append(f"{sum(r['illum'] for r in R) / max(sum(r['n'] for r in R), 1):.3f}")
        L.append(f"| {s} | " + " | ".join(vals) + " |")
    (args.out / "summary.json").write_text(json.dumps(summ, indent=1))
    (args.out / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "detect", "score", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--masks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "stress_neutral_shadow")
    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        build(args)
    if args.cmd in ("detect", "all"):
        detect(args)
    if args.cmd in ("score", "all"):
        score(args)


if __name__ == "__main__":
    main()
