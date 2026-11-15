#!/usr/bin/env python3
"""Power / precision for GLOSSY_PROTOCOL_v2 (DRAFT; owner, 2026-11-15): H29 + H35-SB vs H29 on the glossy validation
set (the 9 independent hand-picked category-A images + the first 20 or 30 screened images: N = 29 / 39).

    illumination_edge/run.sh glossy_power_v2.py [--sims 2000]   # -> walkthrough/study2/glossy_v2_power.md

Primary (all on main-set pairs, thinned at 30 px, weight form, |s(4)|-weighted):
  efficacy  = (G i/b weight that H29 misses (no edge-zone pixel with w_illum < 0.5) and H29 + H35-SB relaxes)
              / (G i/b weight that H29 misses); pass if the point estimate >= 0.33 (image-bootstrap CI reported)
  safety    = overall weight-form D(0.25) (all main-set i/b recall and m conf_long, H29 + H35-SB vs H29): 95 % lower
              bound > -0.005; AND Δ conf_long on L m pairs <= +0.05 (point); AND no released pixels on metal in the
              B images ([flag] the metal check cannot be simulated from dev; it is reported, not simulated: dev showed 0
              released pixels near the 31 bare-metal pairs)
Development data: the 12 glossy dev images (frozen labels; cells from glossy_eval (H29) and glossy_h35var
(H29 + H35-SB), reproduced by the frozen runner glossy_h35sb.py verify). [flag] L proxy on dev: G m pairs whose
descriptor angle class is "lightness-like" (no L tag on dev).
Shift method (DECISIONS.md 2026-11-12), as glossy_power_2part.py: N images drawn with replacement from the 12 (seed 1),
inner image bootstrap 2000 (seed 0); per scenario and statistic every bootstrap value and the point are shifted by
delta = mean simulated point - target. [flag] All N images are drawn from the 12 dev images: the hand-picked and
screened parts of the test set are not simulated differently.
Scenarios (targets): dev effect; halved (efficacy halved; D's recall gain halved, confusion at the dev value; L at dev);
without baskar_akilan_030 (all at the 11-image values).
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "study2"
NO30 = "baskar_akilan_030"
EFF_T, D_DELTA, L_MARGIN, LAM = 0.33, 0.005, 0.05, 0.25
NS = (29, 39)


def load():
    """Per image: [G-missed w*recovered, G-missed w, all i/b w*rel_a, w*rel_r, w_ib, m w*cl_a, w*cl_r, w_m, L w*cl_a, L w*cl_r, L w, G i/b w]."""
    import glossy_eval as GE
    GE.verify_frozen()
    E = json.loads((GE.OUT / "data.json").read_text())["cells"]
    X = json.loads((C.OUT / "glossy_h35var" / "data.json").read_text())["cells"]
    ca, cr = X["H29 + H35-SB surface bound"], E["H29"]
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    S = set().union(*({str(r["t"]) for r in json.loads((GE.STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")))
    kept = {str(t) for t in json.loads((GE.STRATA / "thinning_kept.json").read_text())["30"]}
    G = lambda q: q.get("glossy") in ("1", 1, True, "True")
    per = {s: np.zeros(12) for s in cfg["stems"]}
    n = dict(Gib=0, Gmiss=0, m=0, L=0)
    lost = 0
    for q in cfg["pairs"]:
        t = str(q["t"])
        if t in S or t not in kept:
            continue
        r = D[t]
        w, v = r["w4"], per[r["image"]]
        if r["type"] == "m":
            v[5:8] += [w * ca[t]["wrel_long"], w * cr[t]["wrel_long"], w]
            n["m"] += 1
            if G(q) and r.get("angle_class") == "lightness-like":
                v[8:11] += [w * ca[t]["wrel_long"], w * cr[t]["wrel_long"], w]
                n["L"] += 1
        else:
            v[2:5] += [w * ca[t]["wrel"], w * cr[t]["wrel"], w]
            lost += cr[t]["wrel"] and not ca[t]["wrel"]
            if G(q):
                v[11] += w
                n["Gib"] += 1
                if not cr[t]["wrel"]:
                    v[0:2] += [w * ca[t]["wrel"], w]
                    n["Gmiss"] += 1
    n["lost"] = lost
    return cfg["stems"], per, n


def stats(A):
    """[..., 12] -> [..., 3]: efficacy, D(0.25), Δ conf L (nan where no weight)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(A[..., 1] > 0, A[..., 0] / A[..., 1], np.nan)
        dr = (A[..., 2] - A[..., 3]) / np.maximum(A[..., 4], 1e-12)
        dc = (A[..., 5] - A[..., 6]) / np.maximum(A[..., 7], 1e-12)
        dl = np.where(A[..., 10] > 0, (A[..., 8] - A[..., 9]) / A[..., 10], np.nan)
    return np.stack([eff, dr - LAM * dc, dl], -1)


def simulate(P, n, sims):
    rng = np.random.default_rng(1)
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    ben = (P[:, 0] > 0)
    pts, ci_e, lo_d, nb = [], [], [], []
    for _ in range(sims):
        A = P[rng.integers(0, len(P), n)]
        pts.append(stats(A.sum(0)))
        B = stats(A[idx].sum(1))
        ci_e.append(np.nanpercentile(B[:, 0], [2.5, 97.5]) if np.isfinite(B[:, 0]).any() else [np.nan, np.nan])
        lo_d.append(np.percentile(B[:, 1], 2.5))
        nb.append(int((A[:, 0] > 0).sum()))
    return dict(pts=np.array(pts), ci_e=np.array(ci_e), lo_d=np.array(lo_d), nb=np.array(nb), ben_dev=ben)


def evaluate(R, tgt):
    d = np.nanmean(R["pts"], 0) - tgt
    eff = R["pts"][:, 0] - d[0]
    pe = np.nan_to_num(eff, nan=-1) >= EFF_T
    pd = R["lo_d"] - d[1] > -D_DELTA
    noL = ~np.isfinite(R["pts"][:, 2])
    pl = noL | (R["pts"][:, 2] - d[2] <= L_MARGIN)
    ps = pd & pl
    w = (R["ci_e"][:, 1] - R["ci_e"][:, 0])
    return dict(e=pe.mean(), d=pd.mean(), l=pl.mean(), s=ps.mean(), both=(pe & ps).mean(), ben4=(R["nb"] >= 4).mean(),
                e_raw=(np.nan_to_num(R["pts"][:, 0], nan=-1) >= EFF_T).mean(), ciw=np.nanmedian(w),
                cilo=np.nanmedian(R["ci_e"][:, 0] - d[0]), cihi=np.nanmedian(R["ci_e"][:, 1] - d[0]), shift=d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args()
    stems, per, n = load()
    P = np.array([per[s] for s in stems])
    P11 = np.array([per[s] for s in stems if s != NO30])
    dev, no30 = stats(P.sum(0)), stats(P11.sum(0))
    T = P.sum(0)
    dr = (T[2] - T[3]) / T[4]
    dc = (T[5] - T[6]) / T[7]
    scen = {"dev effect": dev, "halved": np.array([dev[0] / 2, dr / 2 - LAM * dc, dev[2]]), "without 030": no30}
    gi = stats(P)
    L = ["# GLOSSY_PROTOCOL_v2 (draft): power / precision for the primary (H29 + H35-SB vs H29)", "",
         f"Development data (12 glossy dev images; thinned main set). Method and flags: `glossy_power_v2.py` docstring ({a.sims} simulated sets, seed 1; "
         "inner image bootstrap 2000, seed 0).", "",
         f"Pairs: G i/b {n['Gib']} (missed by H29: {n['Gmiss']}), m {n['m']}, L proxy {n['L']}; i/b pairs relaxed by H29 but not by H29 + H35-SB: {n['lost']} "
         "(H35-SB only removes material, so it cannot lose a relaxation).", "",
         "| statistic | dev (12) | halved | without 030 (11) | criterion |", "|---|---|---|---|---|",
         f"| efficacy (share of H29-missed G i/b weight recovered) | {dev[0]:.3f} | {dev[0] / 2:.3f} | {no30[0]:.3f} | point ≥ {EFF_T} |",
         f"| overall D(0.25), H29 + H35-SB vs H29 | {dev[1]:+.4f} | {scen['halved'][1]:+.4f} | {no30[1]:+.4f} | 95 % lower bound > −{D_DELTA} |",
         f"| Δ conf_long, L proxy | {dev[2]:+.4f} | {dev[2]:+.4f} | {no30[2]:+.4f} | point ≤ +{L_MARGIN} |", "",
         "Per image (dev): " + "; ".join(f"{s} eff {('–' if not np.isfinite(g[0]) else f'{g[0]:.2f}')} (missed w {v[1]:.1f}), D {g[1]:+.3f}" for s, g, v in zip(stems, gi, P)) + ".", "",
         "| scenario | N | P(efficacy ≥ 0.33) | P(D lower bound > −0.005) | P(L ≤ +0.05) | P(safety) | **P(efficacy and safety)** | median efficacy 95 % CI | share ≥ 4 benefiting | P(efficacy ≥ 0.33) unshifted |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    runs = {N: simulate(P, N, a.sims) for N in NS}
    for sname, tgt in scen.items():
        for N in NS:
            e = evaluate(runs[N], tgt)
            print(sname, N, {k: (np.round(v, 4).tolist() if k == "shift" else round(float(v), 3)) for k, v in e.items()}, flush=True)
            L.append(f"| {sname} | {N} | {e['e']:.3f} | {e['d']:.3f} | {e['l']:.3f} | {e['s']:.3f} | **{e['both']:.3f}** | [{e['cilo']:.2f}, {e['cihi']:.2f}] (width {e['ciw']:.2f}) | "
                     f"{e['ben4']:.3f} | {e['e_raw']:.3f} |")
    rd = DOC / "glossy_v2_power.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "glossy_v2_power.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
