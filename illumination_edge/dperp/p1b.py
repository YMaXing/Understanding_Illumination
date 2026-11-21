#!/usr/bin/env python3
"""d-perp study, Phase 1 addendum (owner, Phase 1 review): placement check, pointwise comparison, strata.

    illumination_edge/run.sh dperp/p1b.py seg [--workers 8]   # S_A_seg, D06_seg per pair -> pairs.csv
    illumination_edge/run.sh dperp/p1b.py report              # -> outputs/dperp/p1b_results.json (+ ROC curve data)

Label-free, all pair types alike:
  S_A_seg  max over positions t in [0, L] (step 0.5 px, as importance.pair_s) of d_perp of the scale-4 step at t:
           Delta(t) = the sigma-4 log channels at a + (t - 8) u minus a + (t + 8) u (same sampler as defs.pair_vector),
           u_hat(t) = the per-pixel ISD map at a + t u (bilinear, normalised)
  D06_seg  max of the fine-pass D(0.06) over the whole segment band (+-1 px, t in [0, L]; walkthrough.band_pixels), float16
           rounded like the stored fine_D
Pointwise: at i/b flag rates 1, 2, 5, 10, 15, 20 % (|s(4)|-weighted), each statistic's threshold is the smallest value
whose weighted i/b share above it is <= the rate (re-solved per bootstrap replicate); m catch and its difference vs D(0.06).
ROC curves: TPR interpolated on an FPR grid per replicate; pointwise 2.5 / 97.5 % bands.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import p0
import p1

RATES = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
FGRID = np.round(np.arange(0, 1.0001, 0.005), 4)


def _seg_one(job):
    cv2.setNumThreads(1)
    import defs as DF
    import walkthrough as W
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    isd_file = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    isd = isd_file.astype(np.float64)
    D06 = C.ME.boundary_strength(img, isd_file, 4.0, 8, 0.06, 0.03, guard=1.5, noise=C.ME.estimate_noise(img))["strength"]
    D16 = D06.astype(np.float16).astype(np.float32)
    Lc = DF.channel_logs(img, P.SIGMA)
    desc = {str(r["t"]) for r in P.desc(setname) if r["image"] == stem}
    rows = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in desc:
            continue
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        L = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
        ts = np.arange(0, L + 1e-9, 0.5)
        a = np.array([ar, ac])
        pa, pb, pc = (a[None] + (ts + o)[:, None] * u[None] for o in (-2 * P.SIGMA, 2 * P.SIGMA, 0.0))
        at = lambda F, p: ndi.map_coordinates(F, [p[:, 0], p[:, 1]], order=1, mode="nearest")
        dl = np.stack([at(Lc[c], pa).astype(np.float64) - at(Lc[c], pb) for c in range(3)], 1)
        uh = np.stack([at(isd[..., c], pc) for c in range(3)], 1)
        uh /= np.maximum(np.linalg.norm(uh, axis=1, keepdims=True), 1e-12)
        dpar = (dl * uh).sum(1)
        dperp = np.sqrt(np.maximum((dl * dl).sum(1) - dpar ** 2, 0))
        zr, zc, _, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        rows.append(dict(set=setname, image=stem, t=t, S_A_seg=float(dperp.max()), D06_seg=float(D16[zr, zc].max()) if len(zr) else ""))
    return rows


def cmd_seg(a):
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = [r for rr in ex.map(_seg_one, P.all_jobs()) for r in rr]
    p0.merge_pairs_csv(rows)
    R = p0.read_pairs_csv()
    chk = dict(pairs=len(rows), empty_band=sum(r["D06_seg"] == "" for r in rows),
               D06_seg_ge_zone_max=sum(float(R[(r["set"], r["image"], r["t"])]["D06"]) <= r["D06_seg"] for r in rows if r["D06_seg"] != ""),
               S_A_seg_ge_S_A=sum(float(R[(r["set"], r["image"], r["t"])]["S_A"]) <= r["S_A_seg"] + 1e-6 for r in rows))
    (P.OUT / "p1b_seg_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))


# ---------------------------------------------------------------- report
STATS = ["D06", "D06_seg", "D06_x", "S_A", "S_A_seg", "theta", "D0", "D03", "z"]
PW = ["S_A", "S_A_seg", "theta", "D06_seg"]


def _setup(R, posf, negf, weighted):
    keep = [r for r in R if posf(r) or negf(r)]
    imgs = sorted({r["image"] for r in keep})
    ix = {s: i for i, s in enumerate(imgs)}
    w = np.array([r["w4"] if weighted else 1.0 for r in keep])
    Wt = p1.boot_weights(np.array([ix[r["image"]] for r in keep]), len(imgs), w, np.random.default_rng(p1.SEED))
    return keep, Wt, np.array([posf(r) for r in keep]), np.array([negf(r) for r in keep]), len(imgs)


def roc_grid(rk, Wt):
    Wp, Wn = rk._groups(Wt)
    P_, N_ = Wp.sum(1, keepdims=True), Wn.sum(1, keepdims=True)
    fpr = np.concatenate([np.zeros((len(Wt), 1)), np.cumsum(Wn[:, ::-1], 1) / N_], 1)
    tpr = np.concatenate([np.zeros((len(Wt), 1)), np.cumsum(Wp[:, ::-1], 1) / P_], 1)
    return np.array([np.interp(FGRID, fpr[i], tpr[i]) for i in range(len(Wt))])


def scope(R, posf, negf, weighted, with_roc=False):
    keep, Wt, pos, neg, nimg = _setup(R, posf, negf, weighted)
    rk = {k: p1.Ranked(np.array([r[k] for r in keep], np.float64), pos, neg) for k in STATS}
    base = {k: rk[k].metrics(Wt) for k in STATS}
    out = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_images=nimg, auc={}, pointwise={}, roc={})
    for k in STATS:
        e = dict(auc=p1._ci(base[k]["auc"]), pauc=p1._ci(base[k]["pauc"]))
        for rf in ("D06", "D06_seg"):
            if rf != k:
                e[f"d_auc_vs_{rf}"] = p1._ci(base[k]["auc"] - base[rf]["auc"])
                e[f"d_pauc_vs_{rf}"] = p1._ci(base[k]["pauc"] - base[rf]["pauc"])
        out["auc"][k] = e
    for f in RATES:
        f0 = np.full(len(Wt), f)
        m = {k: rk[k].metrics(Wt, f0) for k in ["D06"] + PW}
        out["pointwise"][str(f)] = {k: dict(catch=p1._ci(m[k]["catch"]), tstar=float(m[k]["tstar"][0]), fpr_at=float(m[k]["fpr_at"][0]),
                                            d_vs_D06=p1._ci(m[k]["catch"] - m["D06"]["catch"]) if k != "D06" else None)
                                    for k in ["D06"] + PW}
    if with_roc:
        curves = {k: roc_grid(rk[k], Wt) for k in ["D06", "S_A", "S_A_seg", "theta"]}
        for k, c in curves.items():
            out["roc"][k] = dict(fpr=FGRID.tolist(), tpr=c[0].tolist(), lo=np.percentile(c[1:], 2.5, 0).tolist(),
                                 hi=np.percentile(c[1:], 97.5, 0).tolist())
        for k in ("S_A", "S_A_seg", "theta"):
            d = curves[k] - curves["D06"]
            pt = d[0][1:-1]
            sg = np.sign(np.where(np.abs(pt) < 1e-12, 0, pt))
            cross = [float(FGRID[1:-1][i + 1]) for i in range(len(sg) - 1) if sg[i] != 0 and sg[i + 1] != 0 and sg[i] != sg[i + 1]]
            lo, hi = np.percentile(d[1:], 2.5, 0), np.percentile(d[1:], 97.5, 0)
            out["roc"][f"{k}_minus_D06"] = dict(d=d[0].tolist(), lo=lo.tolist(), hi=hi.tolist(),
                                                crossings_fpr=cross, max_diff=float(pt.max()), min_diff=float(pt.min()),
                                                fpr_where_band_above_0=[float(x) for x in FGRID[lo > 0]],
                                                fpr_where_band_below_0=[float(x) for x in FGRID[hi < 0]])
    return out


def cmd_report(a):
    R0 = list(p0.read_pairs_csv().values())
    R = []
    for r in R0:
        d = dict(r)
        for k in STATS + ["w4"]:
            d[k] = float(r[k])
        R.append(d)
    IB = lambda r: r["type"] in ("i", "b")
    res = {}
    for nm, pf in (("pooled", lambda r: r["type"] == "m"),
                   ("chromatic m", lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic"),
                   ("lightness-like m", lambda r: r["type"] == "m" and r["m_stratum"] == "lightness")):
        print(nm, flush=True)
        res[nm] = dict(w=scope(R, pf, IB, True, with_roc=(nm == "pooled")), u=scope(R, pf, IB, False))
    no = [r for r in R if r["image"] != "adke_neel_037"]
    res["pooled without adke_neel_037"] = dict(w=scope(no, lambda r: r["type"] == "m", IB, True), u=scope(no, lambda r: r["type"] == "m", IB, False))
    (P.OUT / "p1b_results.json").write_text(json.dumps(res))
    print("written", P.OUT / "p1b_results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seg")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(seg=cmd_seg, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
