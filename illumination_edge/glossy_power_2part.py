#!/usr/bin/env python3
"""Power for the glossy test's revised two-part primary (owner, 2026-11-15): SM + H35-SB vs SM, image bootstrap
(2000 draws, seed 0), thinned at 30 px, main set (strata excluded), weight form, |s(4)|-weighted.

    illumination_edge/run.sh glossy_power_2part.py [--sims 2000]   # -> walkthrough/study2/h35sb_power_2part.md
    illumination_edge/run.sh glossy_power_2part.py --alt-b         # -> walkthrough/study2/h35sb_power_2part_altb.md

  (a) superiority: Δ recall on main-set G i/b pairs; pass if the 95 % lower bound (2.5 % percentile) is > 0.
  (b) non-inferiority: Δ conf_long on all main-set m pairs, 95 % upper bound (97.5 % percentile) <= +0.01, AND
      Δ conf_long on the owner-tagged glossy lightness-only (L) m pairs <= +0.05 (point estimate; [flag] the upper
      bound is reported as a sensitivity row).

Development data: the 12 glossy dev images (frozen labels; cells from glossy_eval / glossy_h35var, reproduced by
the frozen runner glossy_h35sb.py verify). The dev subset has no L tag (the tag is new): **[flag] the dev proxy for L
is the main-set G m pairs whose descriptor angle_class is "lightness-like"** (walkthrough desc_glossy.json).

Shift method (DECISIONS.md 2026-11-12): a simulated test set draws N images with replacement from the 12 dev images
(seed 1) and takes each drawn image's thinned main-set pairs. Each statistic is bootstrapped over the drawn images
(2000 draws, seed 0). Per scenario and statistic, every bootstrap value and the point are shifted by
delta = mean simulated point - target, so the simulated sets centre on the target while keeping the dev spread
(per-pair differences are never scaled). The draws are shared across scenarios (same seed), only the shifts differ.
Scenarios (targets):
  dev effect      - recall, conf, L conf at their 12-image dev values;
  halved          - recall gain halved; conf and L conf at the dev values ([flag] conservative: the harm is not
                    halved with the benefit);
  without 030     - all three at their 11-image values (without baskar_akilan_030).
Alternative part (b') (--alt-b; owner, 2026-11-15; not in the protocol): replaces the whole-set confusion margin (b1) by
non-inferiority on overall weight-form D(0.25) = Δ recall (all main-set i/b pairs) - 0.25 Δ conf_long (all main-set m
pairs), thinned: pass if the 95 % lower bound > -delta, delta in {0.005, 0.010}; (a) and the L point check (b2) are
kept: b' = (D lower bound > -delta) and b2. Same draws and shifts; D gets its own shift. Halved scenario: D's target is
half the all-pairs recall gain minus 0.25 x the dev confusion change ([flag] as for (a) / (b1): harm not halved).
A benefiting image is a drawn image whose G i/b recall gain is > 0; the share of simulated sets with >= 4 benefiting
images is reported (unaffected by the shift).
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
MARGIN_CONF, MARGIN_L = 0.01, 0.05


def load():
    """Per image, the summed 9-vector [G w*rel_a, G w, G w*rel_r, m w*cl_a, m w, m w*cl_r, L w*cl_a, L w, L w*cl_r]
    over its thinned main-set pairs."""
    import glossy_eval as GE
    GE.verify_frozen()
    E = json.loads((GE.OUT / "data.json").read_text())["cells"]
    X = json.loads((C.OUT / "glossy_h35var" / "data.json").read_text())["cells"]
    ca, cr = X["SM + H35-SB surface bound"], E["SM"]
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    S = set().union(*({str(r["t"]) for r in json.loads((GE.STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")))
    kept = {str(t) for t in json.loads((GE.STRATA / "thinning_kept.json").read_text())["30"]}
    G = lambda q: q.get("glossy") in ("1", 1, True, "True")
    per = {s: np.zeros(12) for s in cfg["stems"]}      # [9:12]: all main-set i/b recall (for D, --alt-b)
    n = {"G i/b": 0, "m": 0, "L": 0}
    for q in cfg["pairs"]:
        t = str(q["t"])
        if t in S or t not in kept:
            continue
        r = D[t]
        w, v = r["w4"], per[r["image"]]
        if r["type"] == "m":
            v[3:6] += [w * ca[t]["wrel_long"], w, w * cr[t]["wrel_long"]]
            n["m"] += 1
            if G(q) and r.get("angle_class") == "lightness-like":
                v[6:9] += [w * ca[t]["wrel_long"], w, w * cr[t]["wrel_long"]]
                n["L"] += 1
        else:
            v[9:12] += [w * ca[t]["wrel"], w, w * cr[t]["wrel"]]
            if G(q):
                v[0:3] += [w * ca[t]["wrel"], w, w * cr[t]["wrel"]]
                n["G i/b"] += 1
    return cfg["stems"], per, n


def stats(A):
    """A [..., 9] summed rows -> [..., 3]: Δ G recall, Δ conf (all m), Δ conf (L); nan where a set has no weight."""
    out = []
    for k in (0, 3, 6):
        w = A[..., k + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(w > 0, (A[..., k] - A[..., k + 2]) / w, np.nan))
    return np.stack(out, -1)


def dstat(A, lam=0.25):
    """Overall weight-form D(lam) = Δ recall (all main-set i/b) - lam Δ conf_long (all main-set m)."""
    r = (A[..., 9] - A[..., 11]) / np.maximum(A[..., 10], 1e-12)
    c = (A[..., 3] - A[..., 5]) / np.maximum(A[..., 4], 1e-12)
    return r - lam * c


def simulate(per, stems, n, sims):
    rng = np.random.default_rng(1)
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    P = np.array([per[s] for s in stems])
    gain = stats(P)[:, 0]
    benefit = np.nan_to_num(gain) > 0
    pts, lo_a, hi_c, hi_l, nben, ptD, loD = [], [], [], [], [], [], []
    for _ in range(sims):
        j = rng.integers(0, len(stems), n)
        A = P[j]
        pts.append(stats(A.sum(0)))
        B = stats(A[idx].sum(1))
        lo_a.append(np.nanpercentile(B[:, 0], 2.5))
        hi_c.append(np.nanpercentile(B[:, 1], 97.5))
        hi_l.append(np.nanpercentile(B[:, 2], 97.5) if np.isfinite(B[:, 2]).any() else np.nan)
        nben.append(int(benefit[j].sum()))
        ptD.append(dstat(A.sum(0)))
        loD.append(np.percentile(dstat(A[idx].sum(1)), 2.5))
    return dict(pts=np.array(pts), lo_a=np.array(lo_a), hi_c=np.array(hi_c), hi_l=np.array(hi_l), nben=np.array(nben),
                ptD=np.array(ptD), loD=np.array(loD))


def evaluate_alt(R, target, targetD, deltas=(0.005, 0.010)):
    d = np.nanmean(R["pts"], 0) - np.asarray(target)
    dD = R["ptD"].mean() - targetD
    pa = R["lo_a"] - d[0] > 0
    noL = ~np.isfinite(R["pts"][:, 2])
    pb2 = noL | (R["pts"][:, 2] - d[2] <= MARGIN_L)
    out = dict(a=pa.mean(), shiftD=dD)
    for de in deltas:
        pd = R["loD"] - dD > -de
        out[de] = dict(d=pd.mean(), b=(pd & pb2).mean(), ab=(pa & pd & pb2).mean())
    return out


def main_alt(a, stems, per):
    P = np.array([per[s] for s in stems])
    P11 = np.array([per[s] for s in stems if s != NO30])
    dev, no30 = stats(P.sum(0)), stats(P11.sum(0))
    T = P.sum(0)
    rall = (T[9] - T[11]) / T[10]
    Ddev, D30 = float(dstat(T)), float(dstat(P11.sum(0)))
    scen = {"dev effect": (dev, Ddev), "halved": (np.array([dev[0] / 2, dev[1], dev[2]]), rall / 2 - 0.25 * dev[1]), "without 030": (no30, D30)}
    L = ["# Glossy test: power for an alternative part (b') — non-inferiority on overall D(0.25) (not in the protocol)", "",
         "SM + H35-SB vs SM; thinned 30 px; main set. (a) Δ recall G i/b, 95 % lower bound > 0 (unchanged). "
         "(b') overall weight-form D(0.25) (all main-set pairs), 95 % lower bound > −δ, AND the L point check ≤ +0.05 (unchanged). "
         f"Method: `glossy_power_2part.py` docstring (shift method; {a.sims} simulated sets, seed 1; inner image bootstrap 2000, seed 0); "
         "the draws are those of `h35sb_power_2part.md`.", "",
         "| quantity | dev (12 images) | halved | without 030 (11 images) |", "|---|---|---|---|",
         f"| Δ recall, all main-set i/b | {rall:+.4f} | {rall / 2:+.4f} | {(P11.sum(0)[9] - P11.sum(0)[11]) / P11.sum(0)[10]:+.4f} |",
         f"| Δ conf_long, all main-set m | {dev[1]:+.4f} | {dev[1]:+.4f} | {no30[1]:+.4f} |",
         f"| **overall D(0.25)** | **{Ddev:+.4f}** | **{scen['halved'][1]:+.4f}** | **{D30:+.4f}** |", "",
         "Per image: overall D(0.25) " + ", ".join(f"{s} {float(dstat(v)):+.3f}" for s, v in zip(stems, P)) + ".", "",
         "| scenario | N | P(a) | P(b'), δ = 0.005 | P(a and b'), δ = 0.005 | P(b'), δ = 0.010 | P(a and b'), δ = 0.010 | P(D lower bound > −δ) alone, 0.005 / 0.010 |",
         "|---|---|---|---|---|---|---|---|"]
    runs = {N: simulate(per, stems, N, a.sims) for N in (20, 30, 40)}
    for sname, (tgt, tD) in scen.items():
        for N in (20, 30, 40):
            e = evaluate_alt(runs[N], tgt, tD)
            print(sname, N, round(float(e["a"]), 3), {k: v for k, v in e.items() if k in (0.005, 0.010)}, "shiftD", round(float(e["shiftD"]), 4), flush=True)
            L.append(f"| {sname} | {N} | {e['a']:.3f} | {e[0.005]['b']:.3f} | **{e[0.005]['ab']:.3f}** | {e[0.010]['b']:.3f} | **{e[0.010]['ab']:.3f}** | "
                     f"{e[0.005]['d']:.3f} / {e[0.010]['d']:.3f} |")
    rd = DOC / "h35sb_power_2part_altb.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "h35sb_power_2part_altb.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def evaluate(R, target):
    d = np.nanmean(R["pts"], 0) - np.asarray(target)
    pa = R["lo_a"] - d[0] > 0
    pb1 = R["hi_c"] - d[1] <= MARGIN_CONF
    noL = ~np.isfinite(R["pts"][:, 2])
    pb2 = noL | (R["pts"][:, 2] - d[2] <= MARGIN_L)          # [flag] a set without L pairs passes the L check
    pb2u = noL | (R["hi_l"] - d[2] <= MARGIN_L)
    pb, pbu = pb1 & pb2, pb1 & pb2u
    return dict(a=pa.mean(), a_raw=(R["lo_a"] > 0).mean(), m80=np.percentile(R["hi_c"] - d[1], 80), b1=pb1.mean(), b2=pb2.mean(), b=pb.mean(), ab=(pa & pb).mean(), bu=pbu.mean(), abu=(pa & pbu).mean(),
                ben4=(R["nben"] >= 4).mean(), ab_ben4=(pa & pb & (R["nben"] >= 4)).mean(), noL=noL.mean(), shift=d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--alt-b", action="store_true", help="power for the alternative part (b') (non-inferiority on overall D(0.25))")
    a = ap.parse_args()
    stems, per, n = load()
    if a.alt_b:
        return main_alt(a, stems, per)
    P = np.array([per[s] for s in stems])
    dev = stats(P.sum(0))
    no30 = stats(np.array([per[s] for s in stems if s != NO30]).sum(0))
    gi = stats(P)
    scen = {"dev effect": dev, "halved": np.array([dev[0] / 2, dev[1], dev[2]]), "without 030": no30}
    L = ["# Glossy test: power for the two-part primary (SM + H35-SB vs SM; thinned 30 px; main set)", "",
         "Development data (12 glossy dev images, frozen labels). Method and flags: `glossy_power_2part.py` docstring "
         f"(shift method; {a.sims} simulated sets, seed 1; inner image bootstrap 2000, seed 0).", "",
         f"Pairs (thinned main set): G i/b {n['G i/b']}, m {n['m']}, L proxy (G m, lightness-like) {n['L']}.", "",
         "| statistic | dev (12 images) | halved | without 030 (11 images) | criterion |", "|---|---|---|---|---|",
         f"| (a) Δ recall, G i/b | {dev[0]:+.4f} | {dev[0] / 2:+.4f} | {no30[0]:+.4f} | 95 % lower bound > 0 |",
         f"| (b1) Δ conf_long, all main-set m | {dev[1]:+.4f} | {dev[1]:+.4f} | {no30[1]:+.4f} | 95 % upper bound ≤ +{MARGIN_CONF} |",
         f"| (b2) Δ conf_long, L m (proxy) | {dev[2]:+.4f} | {dev[2]:+.4f} | {no30[2]:+.4f} | point ≤ +{MARGIN_L} |", "",
         "Per image (thinned): Δ recall G i/b / Δ conf m / Δ conf L (weights G i/b, m, L):", "",
         "| image | Δ recall G i/b | Δ conf m | Δ conf L | w G i/b | w m | w L |", "|---|---|---|---|---|---|---|"]
    for s, g, v in zip(stems, gi, P):
        f = lambda x: "–" if not np.isfinite(x) else f"{x:+.3f}"
        L.append(f"| {s} | {f(g[0])} | {f(g[1])} | {f(g[2])} | {v[1]:.1f} | {v[4]:.1f} | {v[7]:.1f} |")
    L += ["", f"Benefiting dev images (Δ recall G i/b > 0): {', '.join(s for s, g in zip(stems, gi) if np.nan_to_num(g[0]) > 0)}.", "",
          "| scenario | N | P(a) | P(b1) conf | P(b2) L | P(b) | P(a and b) | share ≥ 4 benefiting | P(a and b and ≥ 4) | P(b), L by upper bound | P(a and b), L by upper bound | sets without L pairs | P(a) unshifted | (b1) margin for P(b1) = 0.8 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    runs = {}
    for N in (20, 30, 40):
        runs[N] = simulate(per, stems, N, a.sims)
    for sname, tgt in scen.items():
        for N in (20, 30, 40):
            e = evaluate(runs[N], tgt)
            print(sname, N, {k: (np.round(v, 4).tolist() if k == "shift" else round(float(v), 3)) for k, v in e.items()}, flush=True)
            L.append(f"| {sname} | {N} | {e['a']:.3f} | {e['b1']:.3f} | {e['b2']:.3f} | {e['b']:.3f} | **{e['ab']:.3f}** | {e['ben4']:.3f} | {e['ab_ben4']:.3f} | "
                     f"{e['bu']:.3f} | {e['abu']:.3f} | {e['noL']:.3f} | {e['a_raw']:.3f} | +{e['m80']:.4f} |")
    rd = DOC / "h35sb_power_2part.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "h35sb_power_2part.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
