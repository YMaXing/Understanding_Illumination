#!/usr/bin/env python3
"""Real-image pair segment test (Phase 3): does a detection cross the segment between the two patches of a pair?

    illumination_edge/run.sh pairs_score.py --pairs outputs/annotate/pairs.csv --det outputs/det/<method> \
        [--types i,b] [--weighting none|group] [--subset] [--out outputs/scores_pairs/<method>]
    illumination_edge/run.sh pairs_score.py --selftest                      # geometry unit tests
    illumination_edge/run.sh pairs_score.py --synthetic --det outputs/det/<method>   # benchmark-derived pairs

Pairs: the export CSV of annotate_pairs.py. Detections: <det>/<stem>.npz with bool illum (required), material and
ambiguous (optional), in the stored frame.

Crossing rules (both are always reported):
  centre    PRIMARY. A detection pixel within 1 px (Euclidean, pixel centres) of the continuous segment from A's
            centre to B's centre counts, wherever it lies on the segment, inside the patches included.
  excl      sensitivity check (the earlier rule): the segment rasterised 4-connected (an 8-connected 1-px curve
            cannot cross it without sharing a pixel), pixels inside either patch square (half_a around A, half_b
            around B; half for old exports) removed, no tolerance.
Per pair and rule: illum_hit (any illum pixel), material_hit (any material pixel), amb_only (an ambiguous pixel and
no illum pixel). For i and b pairs, recall = rate of illum_hit. m pairs are scored only with --types including m; for them
illum_hit is the material confusion, reported overall and for the lightness-like m pairs whose step lies within
--m-isd-max (15) deg of the ISD (the export's QC angle, sign folded; used only to group pairs for reporting).

Weighting: --weighting group uses the pair's weight (balance_pairs.py: 1 / redundancy-group size); none = 1.
--subset keeps only eval_subset pairs. Patch QC (patch_ok) is ignored here by design.
Summaries (all and without --exclude-stems, default taiwei_cui_070):
  pooled   weighted rate over pairs; 95% CIs by bootstrap over pairs (as specified) and over images (ci_images:
           resample images, pool their pairs - pairs on one image are not independent)
  macro    mean over images of the per-image weighted rate, with an image-bootstrap CI
  per image  weighted rate with a pair-bootstrap CI
2000 resamples, seed 0.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import common as C

RULES = ("centre", "excl")

# Frozen evaluation snapshots (FROZEN_SNAPSHOT.md). Real-pair scripts pick one with the environment variable
# PAIRS_SNAPSHOT=v1|v2 (default v1); v2 outputs go to "<dir>_v2".
SNAPSHOTS = {
    "v1": dict(json=C.OUT / "annotate" / "pairs_2026-11-09T00-25-43_balanced.json",
               sha="c8d99a82cbfd5bc9c8d5997ebab7cf6ff1a1260ad69cac5b0fd4405c392077c6",
               csv=C.OUT / "annotate" / "frozen_pairs.csv", csv_full=C.OUT / "annotate" / "frozen_pairs_fullres.csv"),
    "v2": dict(json=C.ROOT / "pairs_2026-11-09T05-33-47.json",
               sha="6b71702d7ce46dff7a3cb3f48160a68a97279505f6bff85d5b4ad5954e28a952",
               csv=C.OUT / "annotate" / "frozen_v2_pairs.csv", csv_full=C.OUT / "annotate" / "frozen_v2_pairs_fullres.csv"),
}


def snapshot():
    name = os.environ.get("PAIRS_SNAPSHOT", "v1")
    return name, SNAPSHOTS[name]


def snap_suffix():
    return "" if snapshot()[0] == "v1" else f"_{snapshot()[0]}"


_SKY = {}
SKY_EXCLUDED = []          # pairs dropped by the sky rule in the last read_pairs call


def sky_mask(stem):
    """geom_v1_1 sky mask upsampled (nearest) to the stored frame, as common.load_geom does."""
    if stem not in _SKY:
        z = np.load(C.GEOM_DIR / f"{stem}.npz")
        _SKY[stem] = C.load_geom(stem, z["w"].shape)[1]
    return _SKY[stem]


def patch_on_sky(q):
    """True if any pixel of either patch square lies on the sky mask (scoring rule: such pairs are excluded)."""
    sky = sky_mask(q["image"])
    H, W = sky.shape
    for r, c, h in ((int(q["a_row"]), int(q["a_col"]), int(q["half_a"])), (int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))):
        if sky[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].any():
            return True
    return False
KEYS = ("illum_hit", "material_hit", "amb_only")


def line4(r0, c0, r1, c1):
    """4-connected digital segment from (r0, c0) to (r1, c1), inclusive; each step moves one row or one column,
    choosing the move that stays nearer the true line."""
    pts = [(r0, c0)]
    r, c = r0, c0
    dr, dc = r1 - r0, c1 - c0
    sr, sc = (1 if dr > 0 else -1), (1 if dc > 0 else -1)
    L = np.hypot(dr, dc) or 1.0
    while (r, c) != (r1, c1):
        cand = []
        if r != r1:
            cand.append((r + sr, c))
        if c != c1:
            cand.append((r, c + sc))
        r, c = min(cand, key=lambda p: abs((p[0] - r0) * dc - (p[1] - c0) * dr) / L)
        pts.append((r, c))
    return np.array(pts, int)


def segment_pixels(q, shape):
    """Rule `excl`: 4-connected segment pixels outside both patch squares, clipped to the image."""
    ha, hb = int(q["half_a"]), int(q["half_b"])
    ar, ac, br, bc = int(q["a_row"]), int(q["a_col"]), int(q["b_row"]), int(q["b_col"])
    p = line4(ar, ac, br, bc)
    inA = (np.abs(p[:, 0] - ar) <= ha) & (np.abs(p[:, 1] - ac) <= ha)
    inB = (np.abs(p[:, 0] - br) <= hb) & (np.abs(p[:, 1] - bc) <= hb)
    p = p[~inA & ~inB]
    ok = (p[:, 0] >= 0) & (p[:, 0] < shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < shape[1])
    return p[ok]


def near_segment(q, mask, tol=1.0):
    """Rule `centre`: any True pixel of mask within tol px of the continuous A-B centre segment."""
    ar, ac, br, bc = float(q["a_row"]), float(q["a_col"]), float(q["b_row"]), float(q["b_col"])
    H, W = mask.shape
    r0, r1 = int(max(np.floor(min(ar, br) - tol), 0)), int(min(np.ceil(max(ar, br) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(ac, bc) - tol), 0)), int(min(np.ceil(max(ac, bc) + tol), W - 1))
    rr, cc = np.nonzero(mask[r0:r1 + 1, c0:c1 + 1])
    if not len(rr):
        return False
    rr, cc = rr + r0, cc + c0
    dr, dc = br - ar, bc - ac
    L2 = dr * dr + dc * dc
    u = np.clip(((rr - ar) * dr + (cc - ac) * dc) / L2, 0, 1) if L2 else np.zeros(len(rr))
    return bool((np.hypot(rr - ar - u * dr, cc - ac - u * dc) <= tol + 1e-9).any())


def read_pairs(path, exclude_sky=True):
    """Pairs of an export CSV. exclude_sky (default; scoring rule from 2026-11-09): drop every pair with a patch pixel on
    the sky mask; the dropped pairs are kept in SKY_EXCLUDED for reporting."""
    rows = []
    with open(path) as f:
        for q in csv.DictReader(f):
            h = q.get("half")
            q["half_a"] = q.get("half_a") or h
            q["half_b"] = q.get("half_b") or h
            if q["half_a"] in (None, "") or q["half_b"] in (None, ""):
                raise ValueError(f"{path}: pair without half / half_a / half_b: {q}")
            q["weight"] = float(q["weight"]) if q.get("weight") not in (None, "") else 1.0
            q["eval_subset"] = str(q.get("eval_subset", "")).strip().lower() == "true"
            a = q.get("angle_deg")
            q["isd_angle_folded"] = min(float(a), 180 - float(a)) if a not in (None, "") else float("nan")
            rows.append(q)
    SKY_EXCLUDED.clear()
    if exclude_sky:
        SKY_EXCLUDED.extend(q for q in rows if patch_on_sky(q))
        rows = [q for q in rows if not patch_on_sky(q)]
    return rows


def load_det(path):
    z = np.load(path)
    il = z["illum"].astype(bool)
    get = lambda k: z[k].astype(bool) if k in z.files else np.zeros_like(il)
    return il, get("material"), get("ambiguous")


def score_pairs(pairs, det_dir):
    cache, out = {}, []
    for q in pairs:
        stem = q["image"]
        if stem not in cache:
            cache[stem] = load_det(Path(det_dir) / f"{stem}.npz")
        il, mat, amb = cache[stem]
        row = dict(image=stem, type=q["type"], t=q.get("t", ""), weight=q.get("weight", 1.0),
                   eval_subset=q.get("eval_subset", True), isd_angle_folded=q.get("isd_angle_folded", float("nan")))
        hi = near_segment(q, il)
        row.update(centre_illum_hit=int(hi), centre_material_hit=int(near_segment(q, mat)),
                   centre_amb_only=int(near_segment(q, amb) and not hi))
        p = segment_pixels(q, il.shape)
        hx = bool(il[p[:, 0], p[:, 1]].any()) if len(p) else False
        row.update(excl_seg_px=len(p), excl_illum_hit=int(hx),
                   excl_material_hit=int(bool(mat[p[:, 0], p[:, 1]].any())) if len(p) else 0,
                   excl_amb_only=int(bool(amb[p[:, 0], p[:, 1]].any()) and not hx) if len(p) else 0)
        out.append(row)
    return out


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wrate(x, w):
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(a), 4) for a in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan")] * 2


def stats(rows, key, weighted, reps=2000, seed=0):
    """Pooled weighted rate (pair and image bootstrap CIs) and the per-image macro average (image bootstrap CI)."""
    if not rows:
        return dict(n=0)
    x = np.array([r[key] for r in rows], float)
    w = np.array([r["weight"] if weighted else 1.0 for r in rows], float)
    ims = sorted({r["image"] for r in rows})
    imi = np.array([ims.index(r["image"]) for r in rows])
    rng = np.random.default_rng(seed)
    out = dict(n=len(x), sum_w=round(float(w.sum()), 2), rate=round(wrate(x, w), 4), n_images=len(ims))
    if len(x) > 1:
        idx = rng.integers(0, len(x), (reps, len(x)))
        out["ci_pairs"] = ci((x[idx] * w[idx]).sum(1) / w[idx].sum(1))
    hw = np.array([np.sum(x[imi == k] * w[imi == k]) for k in range(len(ims))])
    sw = np.array([np.sum(w[imi == k]) for k in range(len(ims))])
    per = hw / sw
    out["macro"] = round(float(per.mean()), 4)
    if len(ims) > 1:
        idx = np.random.default_rng(seed).integers(0, len(ims), (reps, len(ims)))
        out["ci_images"] = ci(hw[idx].sum(1) / sw[idx].sum(1))
        out["macro_ci_images"] = ci(per[idx].mean(1))
    return out


def per_image(rows, key, weighted):
    res = {}
    for s in sorted({r["image"] for r in rows}):
        R = [r for r in rows if r["image"] == s]
        x = np.array([r[key] for r in R], float)
        w = np.array([r["weight"] if weighted else 1.0 for r in R], float)
        d = dict(n=len(R), rate=round(wrate(x, w), 4))
        if len(R) > 1:
            idx = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
            d["ci_pairs"] = ci((x[idx] * w[idx]).sum(1) / w[idx].sum(1))
        res[s] = d
    return res


def summarize(rows, types, exclude, weighted, m_isd_max=15.0):
    out = {}
    groups = {f"type={t}": [r for r in rows if r["type"] == t] for t in types}
    if {"i", "b"} <= set(types):
        groups["type=i+b"] = [r for r in rows if r["type"] in ("i", "b")]
    if "m" in types:          # lightness-like m pairs: step within m_isd_max of the ISD (sign folded; export QC column)
        groups[f"type=m, ISD angle <= {m_isd_max:g}"] = [r for r in rows if r["type"] == "m"
                                                         and r["isd_angle_folded"] <= m_isd_max]
    groups = {k: v for k, v in groups.items() if v}
    for name, g in groups.items():
        d = {}
        for scope, sel in (("all", g), ("excl", [r for r in g if r["image"] not in exclude])):
            d[scope] = {f"{rule}_{k}": stats(sel, f"{rule}_{k}", weighted) for rule in RULES for k in KEYS}
        d["per_image"] = {f"{rule}_{k}": per_image(g, f"{rule}_{k}", weighted) for rule in RULES
                          for k in ("illum_hit", "material_hit")}
        out[name] = d
    return out


# ---------------------------------------------------------------- checks
def selftest():
    import cv2
    rng = np.random.default_rng(0)
    for _ in range(500):
        r0, c0, r1, c1 = rng.integers(0, 200, 4)
        p = line4(r0, c0, r1, c1)
        assert tuple(p[0]) == (r0, c0) and tuple(p[-1]) == (r1, c1)
        assert (np.abs(np.diff(p, axis=0)).sum(1) == 1).all()
    miss = {"centre": 0, "excl": 0}
    n = 0
    for _ in range(2000):
        H = W = 160
        ar, ac = rng.integers(20, 140, 2)
        ang = rng.uniform(0, np.pi)
        L = rng.uniform(25, 60)
        br, bc = int(round(ar + L * np.sin(ang))), int(round(ac + L * np.cos(ang)))
        if not (0 <= br < H and 0 <= bc < W):
            continue
        q = dict(a_row=ar, a_col=ac, b_row=br, b_col=bc, half_a=int(rng.integers(1, 6)), half_b=int(rng.integers(1, 6)))
        f = rng.uniform(0.4, 0.6)
        mr, mc = ar + f * (br - ar), ac + f * (bc - ac)
        phi = rng.uniform(0, np.pi)
        det = np.zeros((H, W), np.uint8)
        cv2.line(det, (int(round(mc - 80 * np.cos(phi))), int(round(mr - 80 * np.sin(phi)))),
                 (int(round(mc + 80 * np.cos(phi))), int(round(mr + 80 * np.sin(phi)))), 1, 1, lineType=8)
        n += 1
        p = segment_pixels(q, (H, W))
        miss["excl"] += not det[p[:, 0], p[:, 1]].any()
        miss["centre"] += not near_segment(q, det.astype(bool))
    assert miss == {"centre": 0, "excl": 0}, miss
    # rule excl: detections inside a patch don't count; per-end half-sizes; rule centre: they do
    q = dict(a_row=50, a_col=20, b_row=50, b_col=80, half_a=8, half_b=2)
    det = np.zeros((100, 100), bool)
    det[:, 27] = True
    assert not det[tuple(segment_pixels(q, det.shape).T)].any() and near_segment(q, det)
    q["half_a"] = 6
    assert det[tuple(segment_pixels(q, det.shape).T)].any()
    det[:] = False
    det[:, 77] = True
    assert det[tuple(segment_pixels(q, det.shape).T)].any()
    q["half_b"] = 4
    assert not det[tuple(segment_pixels(q, det.shape).T)].any() and near_segment(q, det)
    # rule centre: 1 px tolerance, nothing beyond; past the ends doesn't count
    det[:] = False
    det[51, 30:40] = True                             # parallel run 1 px off the segment
    assert near_segment(q, det)
    det[:] = False
    det[52, 30:40] = True                             # 2 px off
    assert not near_segment(q, det)
    det[:] = False
    det[45:55, 82] = True                             # 2 px beyond B's centre
    assert not near_segment(q, det)
    det[:] = False
    det[45:55, 81] = True                             # 1 px beyond B's centre
    assert near_segment(q, det)
    print(f"selftest OK: 4-connected raster; {n} random 8-connected crossings detected by both rules; patch "
          f"exclusion and per-end half-sizes (rule excl); 1 px tolerance including the ends (rule centre)")


def synthetic_pairs(bench, per_variant=20, seed=0, margin=3):
    """Pairs from the benchmark GT, as an annotator would place them: across the injected lit-surface centreline,
    A on the lit side and B in the umbra, each just outside the penumbra (gamma > 0.98 / < 0.05 over the patch),
    half 4. One synthetic 'image' per injected image (the det file is <id>.npz)."""
    import cv2
    rng = np.random.default_rng(seed)
    pairs = []
    with open(bench / "manifest.csv") as f:
        man = [r for r in csv.DictReader(f) if r["set"] == "base"]
    for r in man:
        gt = np.load(bench / r["gt"])
        g = gt["gamma"].astype(np.float32)
        cl = np.argwhere(gt["centerline"].astype(bool) & gt["score_valid"].astype(bool))
        if not len(cl):
            continue
        gy, gx = np.gradient(cv2.GaussianBlur(g, (0, 0), 2))
        lit = gt["lit"].astype(bool)
        H, W = g.shape
        h = 4
        got = 0
        for k in rng.permutation(len(cl))[:400]:
            pr, pc = cl[k]
            v = np.array([gy[pr, pc], gx[pr, pc]])
            if np.linalg.norm(v) < 1e-6:
                continue
            v /= np.linalg.norm(v)
            for d in range(h + 1, 40):
                a = np.round([pr + d * v[0], pc + d * v[1]]).astype(int)
                b = np.round([pr - d * v[0], pc - d * v[1]]).astype(int)
                if not all(h <= x[0] < H - h and h <= x[1] < W - h for x in (a, b)):
                    break
                pa = g[a[0] - h:a[0] + h + 1, a[1] - h:a[1] + h + 1]
                pb = g[b[0] - h:b[0] + h + 1, b[1] - h:b[1] + h + 1]
                if pa.min() > 0.98 and pb.max() < 0.05:
                    d2 = d + margin
                    a = np.round([pr + d2 * v[0], pc + d2 * v[1]]).astype(int)
                    b = np.round([pr - d2 * v[0], pc - d2 * v[1]]).astype(int)
                    if all(h <= x[0] < H - h and h <= x[1] < W - h for x in (a, b)) and lit[a[0], a[1]] and lit[b[0], b[1]]:
                        pairs.append(dict(image=r["id"], type="i", a_row=a[0], a_col=a[1], b_row=b[0], b_col=b[1],
                                          half=h, half_a=h, half_b=h, t=f"{r['id']}#{got}", stem=r["stem"],
                                          weight=1.0, eval_subset=True))
                        got += 1
                    break
            if got >= per_variant:
                break
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, help="export CSV from annotate_pairs.py")
    ap.add_argument("--det", type=Path, help="folder of detection npz files (<stem>.npz)")
    ap.add_argument("--types", default="i,b", help="pair types to score (default i,b; m is left out for now)")
    ap.add_argument("--weighting", choices=["none", "group"], default="none")
    ap.add_argument("--subset", action="store_true", help="only pairs with eval_subset = true")
    ap.add_argument("--exclude-stems", nargs="*", default=["taiwei_cui_070"])
    ap.add_argument("--m-isd-max", type=float, default=15.0,
                    help="m pairs whose step is within this angle (deg) of the ISD form the lightness-like group")
    ap.add_argument("--snapshot", type=Path, help="the JSON the --pairs CSV was exported from; its SHA-256 is recorded")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="score pairs derived from the benchmark GT (base set)")
    ap.add_argument("--bench", type=Path, default=C.OUT / "benchmark")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.det:
        ap.error("give --det")
    types = args.types.split(",")
    if args.synthetic:
        pairs = synthetic_pairs(args.bench)
        exclude = {p["image"] for p in pairs if p["stem"] in args.exclude_stems}
    else:
        if not args.pairs:
            ap.error("give --pairs (or --synthetic)")
        pairs = [q for q in read_pairs(args.pairs) if q["type"] in types]
        exclude = set(args.exclude_stems)
    if args.subset:
        pairs = [q for q in pairs if q["eval_subset"]]
    weighted = args.weighting == "group"
    rows = score_pairs(pairs, args.det)
    summ = summarize(rows, types, exclude, weighted, args.m_isd_max)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "per_pair.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        (args.out / "summary.json").write_text(json.dumps(dict(
            det=str(args.det), pairs=str(args.pairs), snapshot=str(args.snapshot) if args.snapshot else None,
            snapshot_sha256=sha256(args.snapshot) if args.snapshot else None, types=types, weighting=args.weighting, subset=args.subset,
            exclude_stems=args.exclude_stems, groups=summ), indent=1))
    print(f"weighting={args.weighting} subset={args.subset}")
    for name, d in summ.items():
        for scope in ("all", "excl"):
            for rule in RULES:
                s = d[scope][f"{rule}_illum_hit"]
                m = d[scope][f"{rule}_material_hit"]
                print(f"{name:9s} {scope:4s} {rule:6s} n={s['n']:4d}  recall {s['rate']:.3f} pairs-CI {s.get('ci_pairs')} "
                      f"img-CI {s.get('ci_images')}  macro {s['macro']:.3f} {s.get('macro_ci_images')}  "
                      f"material-crossing {m['rate']:.3f}")


if __name__ == "__main__":
    main()
