#!/usr/bin/env python3
"""Item 1 (report only, not registered, no solves): depth-only group boundaries in the frozen regions, and a
"depth-only split repair" screened at pair level. Train 60; acharya_mrudula_039 (val) as a diagnostic; never test.

    illumination_edge/run.sh iter_geo.py [--workers 4]

Frozen groups: the a_cfg3.g_none.r_frozen bundle's group_ids (= region/s2; identical in arm c's bundle, checked).
Boundary (u, v): the Gamma_uv pixels of the region builder (gamma_triples, lower-id side, 4-adjacency).
Per boundary:
  - depth share: share of its pixels within 2 px (r_b) of a geom_v1_1 depth_edge_mask pixel (nearest-upsampled, as the
    S1 worker does);
  - material share: share of its pixels within 4 px of a material edge (export mat.edges_h29, the H29 detector the S1
    ridge uses);
  - colour distance: regions.region_distance on the two groups' core statistics (median-core log-RGB level, ISD, in-plane
    texture; alpha 0.06, floor 0.03), match iff <= 2.0 (veto_threshold = the material detector's lo).
Depth-only boundary (reading, flagged): depth share >= 0.5, material share 0 (strict) or <= 0.1 (lenient), colour match.
Control ("unexplained"): the same material and colour conditions with no depth condition.
Repair: union-find over the qualifying boundaries. Pair ends: majority group in the end's patch (half-width r).
A pair "crosses" a boundary when consecutive samples of its A-B segment (0.5 px steps) change between the two groups.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import contour_on_d as X
import iter_common as IC

C = X.C
OUTG = X.OUT / "iter" / "geo"
GEO_R, MAT_R, DEPTH_SHARE, COL_T = 2.0, 4.0, 0.5, 2.0
MATS = {"strict": 0.0, "lenient": 0.1}
TAG = "annotations-v1.1"


def RE():
    import sys
    sys.path.insert(0, str(C.CODEBASE / "edge_pipeline"))
    from edge_pipeline import regions
    return regions


def annotations(stem):
    IC.guard(stem)
    t = subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"{TAG}:metrics/annotations/{stem}.json"],
                       check=True, capture_output=True, text=True).stdout
    return json.loads(t)["pairs"]


def dist_le(mask, r):
    if not mask.any():
        return np.zeros(mask.shape, bool)
    d = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return d <= r + 1e-6


def patch_major(G, x, y, r):
    H, W = G.shape
    v = G[max(y - r, 0):min(y + r, H - 1) + 1, max(x - r, 0):min(x + r, W - 1) + 1].ravel()
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])


def seg_changes(G, A, B):
    n = int(np.ceil(2 * np.hypot(B[0] - A[0], B[1] - A[1]))) + 1
    t = np.linspace(0, 1, max(n, 2))
    xs = np.clip(np.rint(A[0] + t * (B[0] - A[0])).astype(int), 0, G.shape[1] - 1)
    ys = np.clip(np.rint(A[1] + t * (B[1] - A[1])).astype(int), 0, G.shape[0] - 1)
    g = G[ys, xs]
    ch = np.nonzero(g[1:] != g[:-1])[0]
    return {(int(min(g[i], g[i + 1])), int(max(g[i], g[i + 1]))) for i in ch}


class UF:
    def __init__(self):
        self.p = {}

    def f(self, a):
        p = self.p
        p.setdefault(a, a)
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def one(stem):
    cv2.setNumThreads(1)
    R = RE()
    b = np.load(IC.CFG3_BUNDLE / f"{stem}.npz")
    G = b["group_ids"].astype(np.int64)
    with np.load(IC.SHARED / "bundles" / "c_disc_conf.g_none.r_frozen" / f"{stem}.npz") as z:
        same_c = bool(np.array_equal(z["group_ids"], b["group_ids"]))
    prm_d = json.loads((IC.CFG3_BUNDLE / f"{stem}.json").read_text())["region"]["params"]
    prm = R.RegionBuilderParams(**{k: v for k, v in prm_d.items() if k in R.RegionBuilderParams.__dataclass_fields__})
    I = IC.image(stem)
    isd = b["isd"].astype(np.float64)
    isd /= np.maximum(np.linalg.norm(isd, axis=-1, keepdims=True), 1e-12)
    im = R.Image(I, isd, C.ME.estimate_noise(I), prm.sat_threshold)
    st = R.unit_stats(G.astype(np.int32), im, prm)
    E = IC.E2E / stem
    with np.load(E / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.npz") as z:
        dem = R.upsample_nearest(z["depth_edge_mask"].astype(bool), G.shape)
        fold = R.upsample_nearest(z["fold_w_net"].astype(np.float32) < 0.5, G.shape)
    with np.load(E / "export" / f"{stem}.npz") as z:
        mat = z["mat.edges_h29"].astype(bool)
    nearD, nearF, nearM = dist_le(dem, GEO_R), dist_le(fold, GEO_R), dist_le(mat, MAT_R)
    T = R.gamma_triples(G.astype(np.int32))                     # rows u, v, flat pixel
    bnd = {}
    if len(T):
        key = T[:, 0].astype(np.int64) * (G.max() + 1) + T[:, 1]
        order = np.argsort(key, kind="stable")
        ks, starts = np.unique(key[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        fD, fF, fM = nearD.ravel(), nearF.ravel(), nearM.ravel()
        for k, s0, s1 in zip(ks, starts, ends):
            px = T[order[s0:s1], 2]
            u, v = int(k // (G.max() + 1)), int(k % (G.max() + 1))
            d = R.region_distance(st[u], st[v], prm)
            bnd[(u, v)] = dict(n=int(len(px)), depth=float(fD[px].mean()), fold=float(fF[px].mean()), mat=float(fM[px].mean()),
                               dist=float(d))
    quals = {}
    for nm, mt in MATS.items():
        quals[f"depth_{nm}"] = {e for e, q in bnd.items() if q["depth"] >= DEPTH_SHARE and q["mat"] <= mt and q["dist"] <= COL_T}
        quals[f"any_{nm}"] = {e for e, q in bnd.items() if q["mat"] <= mt and q["dist"] <= COL_T}
    roots = {}
    for nm, es in quals.items():
        uf = UF()
        for u, v in es:
            uf.u(u, v)
        roots[nm] = uf
    pairs = []
    for p in annotations(stem):
        A = (int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
        B = (int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
        ga, gb = patch_major(G, *A), patch_major(G, *B)
        ch = seg_changes(G, A[:2], B[:2])
        rec = dict(id=p["id"], type=p["type"], ga=ga, gb=gb, same=ga == gb, n_cross=len(ch))
        for nm, es in quals.items():
            rec[f"cross_{nm}"] = bool(ch & es)
            rec[f"joined_{nm}"] = (ga != gb) and roots[nm].f(ga) == roots[nm].f(gb)
        rec["cross_depth_any"] = any(bnd.get(e, {}).get("depth", 0) >= DEPTH_SHARE for e in ch)
        pairs.append(rec)
    summ = dict(groups=int(len(np.unique(G))), boundaries=len(bnd), same_groups_c=same_c,
                depth_boundaries=sum(q["depth"] >= DEPTH_SHARE for q in bnd.values()),
                fold_boundaries=sum(q["fold"] >= DEPTH_SHARE for q in bnd.values()),
                **{f"n_{k}": len(v) for k, v in quals.items()},
                depth_px_share_on_boundaries=float(nearD.ravel()[T[:, 2]].mean()) if len(T) else None)
    return stem, summ, pairs, {f"{u}-{v}": q for (u, v), q in bnd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ss = IC.stems() + [IC.DEV]
    OUTG.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(a.workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, ss))
    (OUTG / "pairs.json").write_text(json.dumps({s: p for s, _, p, _ in res}))
    (OUTG / "images.json").write_text(json.dumps({s: m for s, m, _, _ in res}, indent=1))
    (OUTG / "boundaries.json").write_text(json.dumps({s: b for s, _, _, b in res}))
    print("done", len(res))


if __name__ == "__main__":
    main()
