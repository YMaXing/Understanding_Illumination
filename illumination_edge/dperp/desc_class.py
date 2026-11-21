#!/usr/bin/env python3
"""Descriptive: d-perp by class (owner query, read-only; aggregates only).

    illumination_edge/run.sh dperp/desc_class.py hd [--workers 8]   # detector half-disk dmu / dpar at the crossing -> pairs.csv
    illumination_edge/run.sh dperp/desc_class.py report             # -> outputs/dperp/class_stats.json, markdown on stdout

Measurements per pair (d_perp, |d_par|):
  S_A     the scale-4 step Delta at te +- 8 px (pairs.csv S_A, |dpar|; dperp/defs.py)
  hd_x    the detector's fine half-disk statistic at the crossing pixel (edge_pos rounded, the pixel of D06_x):
          material_edges.boundary_strength (frozen, alpha 0.06, radius 4, guard 1.5) returns dmu and |dpar| at the
          best-D orientation; check: its strength there equals the stored D06_x on every pair
  export  the pair export's patch-median log-RGB difference against the midpoint ISD (annotate_pairs QC fields dperp, dpar)
Pairs with a non-finite value of a measurement are dropped for that measurement (count reported).
Classes: i, b, i+b, m, lightness-like m, chromatic m (export ISD angle <= 15 deg). Scopes: all 46, without adke_neel_037,
glossy 21, non-glossy 25. Weighted = |s(4)| weights; image bootstrap 2000 draws, seed 0. Weighted quantiles: the value at
which the cumulative weight (sorted, midpoint convention) reaches q.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

import cv2
import numpy as np

import common as C
import p0

THR = (0.06, 0.089, 0.175, 0.296)
QS = (5, 10, 25, 50, 75, 90, 95)
NB, SEED = 2000, 0
MEAS = {"S_A": ("S_A", "absdpar_SA"), "hd_x": ("hd_dmu_x", "hd_dpar_x"), "export": ("export_dperp", "export_absdpar")}


def _hd_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    H, W = img.shape[:2]
    f = C.ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=C.ME.estimate_noise(img))
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    R = p0.read_pairs_csv()
    rows, mism = [], 0
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        L = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
        ep = float(D[t]["edge_pos"])
        xr = int(np.clip(round(ar + ep * u[0]), 0, H - 1))
        xc = int(np.clip(round(ac + ep * u[1]), 0, W - 1))
        mism += float(f["strength"][xr, xc]) != float(R[(setname, stem, t)]["D06_x"])
        rows.append(dict(set=setname, image=stem, t=t, hd_dmu_x=float(f["dmu"][xr, xc]), hd_dpar_x=float(f["dpar"][xr, xc]),
                         export_dperp=float(q["dperp"]), export_absdpar=abs(float(q["dpar"]))))
    return rows, mism


def cmd_hd(a):
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_hd_one, P.all_jobs()))
    p0.merge_pairs_csv([r for rr, _ in res for r in rr])
    print(dict(pairs=sum(len(rr) for rr, _ in res), D_at_crossing_mismatches_vs_D06_x=sum(m for _, m in res)))


# ---------------------------------------------------------------- statistics
def wquant(x, w, q):
    """Weighted quantile(s) of x (1-D) for weight matrix w (B, n) -> (B, len(q))."""
    o = np.argsort(x)
    xs, ws = x[o], w[:, o]
    cw = np.cumsum(ws, 1) - 0.5 * ws
    cw = cw / ws.sum(1, keepdims=True)
    return np.stack([np.array([np.interp(qq / 100, cw[b], xs) for qq in q]) for b in range(len(w))])


def ci(a):
    return [float(a[0]), float(np.percentile(a[1:], 2.5)), float(np.percentile(a[1:], 97.5))]


def summary(vals, w4, img_idx, nimg):
    M = np.vstack([np.ones(nimg), np.random.default_rng(SEED).multinomial(nimg, np.full(nimg, 1 / nimg), size=NB)])[:, img_idx]
    Ww, Wu = M * w4[None], M
    out = dict(n=int(len(vals)))
    out["w_mean"] = ci((Ww * vals).sum(1) / Ww.sum(1))
    out["u_mean"] = ci((Wu * vals).sum(1) / Wu.sum(1))
    out["w_median"] = ci(wquant(vals, Ww, (50,))[:, 0])
    out["w_pct"] = wquant(vals, Ww[:1], QS)[0].tolist()
    out["u_pct"] = np.percentile(vals, QS).tolist()
    out["w_share_above"] = {str(t): float((w4 * (vals > t)).sum() / w4.sum()) for t in THR}
    return out


def scope_stats(R):
    imgs = sorted({r["image"] for r in R})
    ix = {s: i for i, s in enumerate(imgs)}
    classes = {"i": lambda r: r["type"] == "i", "b": lambda r: r["type"] == "b", "i∪b": lambda r: r["type"] in ("i", "b"),
               "m (all)": lambda r: r["type"] == "m", "lightness-like m": lambda r: r["type"] == "m" and r["m_stratum"] == "lightness",
               "chromatic m": lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic"}
    out = {}
    for cn, cf in classes.items():
        S = [r for r in R if cf(r)]
        if not S:
            continue
        w4 = np.array([float(r["w4"]) for r in S])
        idx = np.array([ix[r["image"]] for r in S])
        sub = dict(n_images=len({r["image"] for r in S}))
        for mn, (kp, kd) in MEAS.items():
            dp = np.array([float(r[kp]) for r in S])
            da = np.abs(np.array([float(r[kd]) for r in S]))
            ok = np.isfinite(dp) & np.isfinite(da)                 # the export's QC fields are undefined on a few pairs
            dp, da, w_, ix_ = dp[ok], da[ok], w4[ok], idx[ok]
            ang = np.degrees(np.arctan2(dp, da))
            M1 = w_[None]
            sub[mn] = dict(dperp=summary(dp, w_, ix_, len(imgs)), abs_dpar=summary(da, w_, ix_, len(imgs)),
                           angle_w_median_deg=float(wquant(ang, M1, (50,))[0, 0]), n_dropped_nonfinite=int((~ok).sum()))
        out[cn] = sub
    return out


def cmd_report(a):
    R = list(p0.read_pairs_csv().values())
    for r in R:
        r["absdpar_SA"] = abs(float(r["dpar"]))
    scopes = {"all 46": R, "without adke_neel_037": [r for r in R if r["image"] != "adke_neel_037"],
              "glossy 21": [r for r in R if r["glossy"] == "1"], "non-glossy 25": [r for r in R if r["glossy"] == "0"]}
    res = {k: scope_stats(v) for k, v in scopes.items()}
    fl = json.loads((P.OUT / "p1_floor.json").read_text())
    floor = np.array([v[0] for f in fl.values() for v in f["vals"]])
    res["_floor_unweighted"] = dict(n=int(len(floor)), pct=np.percentile(floor, QS).tolist(),
                                    share_above={str(t): float(np.mean(floor > t)) for t in THR})
    (P.OUT / "class_stats.json").write_text(json.dumps(res, indent=1))
    print(md(res))


def md(res):
    f3 = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    pc = lambda v: " / ".join(f"{x:.3f}" for x in v)
    L = []
    MN = {"S_A": "S_A (scale-4 step, te ± 8 px)", "hd_x": "detector half-disk dmu at the crossing", "export": "export patch-median dperp"}
    a = res["all 46"]
    for part, key in (("d⊥", "dperp"), ("|d∥|", "abs_dpar")):
        L += [f"**{part}, all 46 images.** Percentiles p5 / p10 / p25 / p50 / p75 / p90 / p95." +
              (" Weighted shares above 0.06 / 0.089 / 0.175 / 0.296." if key == "dperp" else ""), "",
              "| measurement | class | n | w mean | u mean | w median | w percentiles | u percentiles |" + (" w share > 0.06 / 0.089 / 0.175 / 0.296 |" if key == "dperp" else " w median angle d⊥/\\|d∥\\| (°) |"),
              "|---|---|---|---|---|---|---|---|---|"]
        for mn in MN:
            for cn, sub in a.items():
                s = sub[mn][key]
                last = " / ".join(f"{s['w_share_above'][str(t)]:.3f}" for t in THR) if key == "dperp" else f"{sub[mn]['angle_w_median_deg']:.2f}"
                L.append(f"| {MN[mn]} | {cn} | {s['n']} | {f3(s['w_mean'])} | {f3(s['u_mean'])} | {f3(s['w_median'])} | {pc(s['w_pct'])} | {pc(s['u_pct'])} | {last} |")
        L.append("")
    L += ["**Sensitivity scopes** (d⊥: weighted mean, weighted median with CI, weighted share > 0.089 / 0.175; |d∥| weighted median; "
          "weighted median angle).", "",
          "| scope | measurement | class | n | w mean d⊥ | w median d⊥ | share > 0.089 / 0.175 | w median \\|d∥\\| | angle ° |", "|---|---|---|---|---|---|---|---|---|"]
    for sc in ("without adke_neel_037", "glossy 21", "non-glossy 25"):
        for mn in MN:
            for cn, sub in res[sc].items():
                s, d = sub[mn]["dperp"], sub[mn]["abs_dpar"]
                L.append(f"| {sc} | {MN[mn]} | {cn} | {s['n']} | {s['w_mean'][0]:.3f} | {f3(s['w_median'])} | "
                         f"{s['w_share_above']['0.089']:.3f} / {s['w_share_above']['0.175']:.3f} | {d['w_median'][0]:.3f} | {sub[mn]['angle_w_median_deg']:.2f} |")
    fl = res["_floor_unweighted"]
    L += ["", f"Flat-segment floor (S_A on {fl['n']} edge-free segments, unweighted): percentiles {pc(fl['pct'])}; shares above "
          + " / ".join(f"{fl['share_above'][str(t)]:.3f}" for t in THR) + " (0.06 / 0.089 / 0.175 / 0.296)."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hd")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(hd=cmd_hd, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
