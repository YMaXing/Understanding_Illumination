#!/usr/bin/env python3
"""Items 2b-2d measurements (report only, not registered, no solves): per pair and per confident-L-step node, from the
first-round solves of configuration 3 and arm c. Train 60 (2b, 2c); acharya_mrudula_039 (diagnostic); the val images
for 2d only (owner: "on val pairs and on 084's blue paint"). Never test.

    illumination_edge/run.sh iter_pairs.py [--workers 4]

Per pair (annotation types i, m, d; annotations-v1.1): medians over the end patches (half-width r, valid pixels) of
log I, log R, log L (3-vectors) and the ISD (the arm bundle's isd, unit); the frozen group (patch majority); the arm's
relaxation r = max(1 - w) over pixels within 1 px of the A-B segment (m_confusion.seg_hits; w = the arm bundle's w).
Per image: the percentiles 90 / 95 / 99 of the L level l = mean_c log L over valid pixels.
Confident L-step nodes (label-free): the arm bundle's graph step nodes (src_step) with p_illum >= 0.9 and w <= 0.1
at the node; normal = gradient direction of the Gaussian-smoothed (sigma 1.5) mean log I; sides at +-6 px along the
normal (3 x 3 medians, valid); the node is kept when both sides are valid and |delta l| >= 0.2.
Stored per node: delta l (L level), delta log I (3-vector), the ISD at the node, and whether both sides are 084 blue
paint (check084_groups' rule: log I_B - log I_R >= 0.8, i.e. not grey).
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import contour_on_d as X
import iter_common as IC
import iter_geo as GEO
import m_confusion as MC

OUTP = X.OUT / "iter" / "pairs"
BUND = {"cfg3": IC.CFG3_BUNDLE, "c": IC.SHARED / "bundles" / "c_disc_conf.g_none.r_frozen"}
P_ILL, W_CONF, SIDE, DL_MIN, GREY_BR = 0.9, 0.1, 6.0, 0.2, 0.8


def patch_med(A, x, y, r, ok):
    H, W = ok.shape
    sl = (slice(max(y - r, 0), min(y + r, H - 1) + 1), slice(max(x - r, 0), min(x + r, W - 1) + 1))
    m = ok[sl]
    if not m.any():
        return None
    return np.median(A[sl][m], axis=0)


def side_med(A, ok, r, c):
    """3 x 3 medians at float positions (r, c); nan where no valid pixel."""
    H, W = ok.shape
    ri, ci = np.rint(r).astype(int), np.rint(c).astype(int)
    vals, oks = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = np.clip(ri + dr, 0, H - 1), np.clip(ci + dc, 0, W - 1)
            inside = (ri + dr >= 0) & (ri + dr < H) & (ci + dc >= 0) & (ci + dc < W)
            vals.append(A[rr, cc])
            oks.append(ok[rr, cc] & inside)
    V = np.stack(vals, 1).astype(np.float64)              # (n, 9, k)
    O = np.stack(oks, 1)
    V[~O] = np.nan
    return np.nanmedian(V, axis=1), O.any(1)


def one(job):
    cv2.setNumThreads(1)
    stem, use_train = job
    I = IC.image(stem)
    ok = IC.valid(I)
    lI = IC.log_I(I)
    ann = [p for p in GEO.annotations(stem) if p["type"] in ("i", "m", "d")]
    with np.load(IC.CFG3_BUNDLE / f"{stem}.npz") as z:
        G = z["group_ids"]
    gray = cv2.GaussianBlur(lI.mean(-1), (0, 0), 1.5)
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    notgrey = (lI[..., 2] - lI[..., 0]) >= GREY_BR
    out = dict(stem=stem, arms={})
    nodes = {}
    for arm in IC.ARMS:
        lR, lL, f, h = IC.solved(arm, stem, lI)
        with np.load(BUND[arm] / f"{stem}.npz") as z:
            w = z["w"].astype(np.float64)
            n = z["isd"].astype(np.float64)
            rr, cc = z["graph/rr"].astype(np.int64), z["graph/cc"].astype(np.int64)
            step, pil = z["graph/src_step"].astype(bool), z["graph/p_illum"].astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        lev = lL.mean(-1)
        pct = {str(q): float(np.percentile(lev[ok], q)) for q in (50, 90, 95, 99)}
        relax = 1.0 - w
        recs = []
        for p in ann:
            A = (int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
            B = (int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
            q = dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])
            hits = MC.seg_hits(q, np.ones(w.shape, bool))
            rv = float(relax[hits[:, 0], hits[:, 1]].max()) if len(hits) else 0.0
            rec = dict(id=p["id"], type=p["type"], r=rv, ga=GEO.patch_major(G, *A), gb=GEO.patch_major(G, *B))
            for k, arr in (("I", lI), ("R", lR), ("L", lL), ("n", n)):
                a_, b_ = patch_med(arr, *A, ok), patch_med(arr, *B, ok)
                rec[k + "A"] = None if a_ is None else a_.tolist()
                rec[k + "B"] = None if b_ is None else b_.tolist()
            rec["blueA"] = bool(notgrey[max(A[1] - A[2], 0):A[1] + A[2] + 1, max(A[0] - A[2], 0):A[0] + A[2] + 1].mean() > 0.5)
            rec["blueB"] = bool(notgrey[max(B[1] - B[2], 0):B[1] + B[2] + 1, max(B[0] - B[2], 0):B[0] + B[2] + 1].mean() > 0.5)
            recs.append(rec)
        # confident L-step nodes
        sel = step & (pil >= P_ILL) & (w[rr, cc] <= W_CONF)
        r0, c0 = rr[sel].astype(np.float64), cc[sel].astype(np.float64)
        gxs, gys = gx[rr[sel], cc[sel]], gy[rr[sel], cc[sel]]
        gm = np.hypot(gxs, gys)
        good = gm > 1e-9
        r0, c0, ux, uy = r0[good], c0[good], gxs[good] / gm[good], gys[good] / gm[good]
        Lp, okp = side_med(lev[..., None], ok, r0 + SIDE * uy, c0 + SIDE * ux)
        Lm, okm = side_med(lev[..., None], ok, r0 - SIDE * uy, c0 - SIDE * ux)
        Ip, _ = side_med(lI, ok, r0 + SIDE * uy, c0 + SIDE * ux)
        Im, _ = side_med(lI, ok, r0 - SIDE * uy, c0 - SIDE * ux)
        dl = (Lp - Lm)[:, 0]
        keep = okp & okm & np.isfinite(dl) & (np.abs(dl) >= DL_MIN) & np.isfinite(Ip).all(1) & np.isfinite(Im).all(1)
        ri, ci = r0.astype(int), c0.astype(int)
        bp = side_med(notgrey[..., None].astype(np.float64), ok, r0 + SIDE * uy, c0 + SIDE * ux)[0][:, 0] > 0.5
        bm = side_med(notgrey[..., None].astype(np.float64), ok, r0 - SIDE * uy, c0 - SIDE * ux)[0][:, 0] > 0.5
        sgn = np.sign(dl)[:, None]                          # oriented lit minus dark
        nodes[arm] = dict(r=ri[keep], c=ci[keep], dl=np.abs(dl[keep]), dI=(sgn * (Ip - Im))[keep], n=n[ri[keep], ci[keep]],
                          blue=(bp & bm)[keep])
        out["arms"][arm] = dict(source=f, source_sha256=h, pct=pct, pairs=recs, n_conf_nodes=int(keep.sum()),
                                n_step_nodes=int(step.sum()), n_sel=int(sel.sum()))
    OUTP.mkdir(parents=True, exist_ok=True)
    (OUTP / f"{stem}.json").write_text(json.dumps(out))
    np.savez_compressed(OUTP / f"{stem}_nodes.npz", **{f"{a}/{k}": v for a, d in nodes.items() for k, v in d.items()})
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    st = IC.split_table()
    val = sorted(s for s, r in st.items() if r["split"] == "val")
    ss = a.only or (IC.stems() + val)
    if any(st[s]["split"] == "test" for s in ss):
        raise SystemExit("test stem selected")
    with ProcessPoolExecutor(min(a.workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        for s in ex.map(one, [(s, True) for s in ss]):
            print(s, flush=True)


if __name__ == "__main__":
    main()
