#!/usr/bin/env python3
"""Shadow statistics on i pairs only, alongside i/b and b alone (owner ruling: descriptive and mechanism statements about
shadows use i pairs only; recall and D(lambda) keep their frozen i/b definition). Read-only, aggregates only.

    illumination_edge/run.sh dperp/ionly.py      # -> outputs/dperp/ionly.json, markdown on stdout

(a) Phase 1 recall-risk table (p1.cmd_report's construction) per population: |d_par| tertiles of that population
    (unweighted cuts); S_A p50 / p90; |s(4)|-weighted shares with D(0.06) > 2, D(0.03) > 2, D(0) > 2, S_A > t*
    (t* = Phase 1 pooled weighted S_A t*, 0.08856, unchanged).
(b) Depth-quintile figures of the Maxwell paragraph (unweighted, as first computed): |d_par| quintiles of the population;
    S_A median and p75 per quintile; Spearman(S_A, |d_par|) pooled and the median within-image Spearman (images with >= 10
    pairs of the population); share of pairs with S_A <= |d_par| sin(eps_img).
(c) b share per |d_par| quintile of i/b (the i/b quintile cuts of the paragraph).
"""

import json
from collections import defaultdict

import dpcommon as P
import numpy as np
from scipy.stats import spearmanr

import p0

T_SA = 0.08856                         # Phase 1 pooled |s(4)|-weighted S_A t* (p1_results.json pooled_w)


def load():
    R = []
    for r in p0.read_pairs_csv().values():
        if r["type"] not in ("i", "b"):
            continue
        R.append(dict(type=r["type"], image=r["image"], w=float(r["w4"]), sa=float(r["S_A"]), dp=abs(float(r["dpar"])),
                      eps=float(r["eps_img"]), D06=float(r["D06"]), D03=float(r["D03"]), D0=float(r["D0"])))
    return R


def tertiles(S):
    dp = np.array([r["dp"] for r in S])
    cuts = np.percentile(dp, [100 / 3, 200 / 3])
    rows = []
    for j, (lo, hi) in enumerate(zip([-np.inf, *cuts], [*cuts, np.inf])):
        T = [r for r in S if lo <= r["dp"] < hi]
        w = np.array([r["w"] for r in T])
        sh = lambda f: float((w * np.array([f(r) for r in T], float)).sum() / w.sum())
        sa = np.array([r["sa"] for r in T])
        rows.append(dict(tertile=j + 1, dpar_range=[float(max(lo, 0)), float(hi) if np.isfinite(hi) else None], n=len(T),
                         S_A_p50=float(np.median(sa)), S_A_p90=float(np.percentile(sa, 90)),
                         D06_gt2=sh(lambda r: r["D06"] > 2), D03_gt2=sh(lambda r: r["D03"] > 2), D0_gt2=sh(lambda r: r["D0"] > 2),
                         SA_gt_tstar=sh(lambda r: r["sa"] > T_SA)))
    return dict(cuts=cuts.tolist(), rows=rows)


def quintiles(S):
    dp = np.array([r["dp"] for r in S])
    sa = np.array([r["sa"] for r in S])
    eps = np.array([r["eps"] for r in S])
    q = np.percentile(dp, [0, 20, 40, 60, 80, 100])
    rows = []
    for j, (lo, hi) in enumerate(zip(q[:-1], q[1:])):
        m = (dp >= lo) & (dp <= hi) if j == 4 else (dp >= lo) & (dp < hi)
        rows.append(dict(quintile=j + 1, dpar_range=[float(lo), float(hi)], n=int(m.sum()), S_A_p50=float(np.median(sa[m])),
                         S_A_p75=float(np.percentile(sa[m], 75)), S_A_p90=float(np.percentile(sa[m], 90)),
                         leak_p50=float(np.median(dp[m] * np.sin(eps[m])))))
    by = defaultdict(list)
    for r in S:
        by[r["image"]].append((r["sa"], r["dp"]))
    rho = [spearmanr(*zip(*v))[0] for v in by.values() if len(v) >= 10]
    rho = [x for x in rho if np.isfinite(x)]
    return dict(n=len(S), rows=rows, spearman_pooled=float(spearmanr(sa, dp)[0]),
                spearman_within_median=float(np.median(rho)) if rho else None, within_images=len(rho),
                within_share_positive=float(np.mean(np.array(rho) > 0)) if rho else None,
                share_below_leak=float(np.mean(sa <= dp * np.sin(eps))), share_below_2x_leak=float(np.mean(sa <= 2 * dp * np.sin(eps))))


def main():
    R = load()
    pops = {"i/b": R, "i": [r for r in R if r["type"] == "i"], "b": [r for r in R if r["type"] == "b"]}
    res = {k: dict(tertiles=tertiles(v), quintiles=quintiles(v)) for k, v in pops.items()}
    dp = np.array([r["dp"] for r in R])
    q = np.percentile(dp, [0, 20, 40, 60, 80, 100])
    bsh = []
    for j, (lo, hi) in enumerate(zip(q[:-1], q[1:])):
        m = (dp >= lo) & (dp <= hi) if j == 4 else (dp >= lo) & (dp < hi)
        isb = np.array([r["type"] == "b" for r in R])[m]
        w = np.array([r["w"] for r in R])[m]
        bsh.append(dict(quintile=j + 1, dpar_range=[float(lo), float(hi)], n=int(m.sum()), b_share=float(isb.mean()),
                        b_share_weighted=float((w * isb).sum() / w.sum())))
    res["b_share_per_ib_quintile"] = bsh
    (P.OUT / "ionly.json").write_text(json.dumps(res, indent=1))
    L = []
    for k in ("i/b", "i", "b"):
        T, Q = res[k]["tertiles"], res[k]["quintiles"]
        L += [f"**{k}** (n {Q['n']}). Recall-risk by |d∥| tertile (cuts {T['cuts'][0]:.3f}, {T['cuts'][1]:.3f}; weighted flag shares):", "",
              "| tertile | \\|d∥\\| range | n | S_A p50 / p90 | D(0.06) > 2 | D(0.03) > 2 | D(0) > 2 | S_A > t* |", "|---|---|---|---|---|---|---|---|"]
        for t in T["rows"]:
            hi = f"{t['dpar_range'][1]:.3f}" if t["dpar_range"][1] is not None else "∞"
            L.append(f"| {t['tertile']} | {t['dpar_range'][0]:.3f}–{hi} | {t['n']} | {t['S_A_p50']:.3f} / {t['S_A_p90']:.3f} | {t['D06_gt2']:.3f} | "
                     f"{t['D03_gt2']:.3f} | {t['D0_gt2']:.3f} | {t['SA_gt_tstar']:.3f} |")
        L += ["", f"Depth quintiles (unweighted): Spearman(S_A, \\|d∥\\|) pooled {Q['spearman_pooled']:.3f}; within-image median "
              f"{Q['spearman_within_median']:.3f} over {Q['within_images']} images (share > 0: {Q['within_share_positive']:.2f}); "
              f"share with S_A ≤ \\|d∥\\| sin ε_img {Q['share_below_leak']:.3f} (≤ 2×: {Q['share_below_2x_leak']:.3f}).", "",
              "| quintile | \\|d∥\\| range | n | S_A p50 | S_A p75 | S_A p90 | \\|d∥\\| sin ε p50 |", "|---|---|---|---|---|---|---|"]
        for t in Q["rows"]:
            L.append(f"| {t['quintile']} | {t['dpar_range'][0]:.2f}–{t['dpar_range'][1]:.2f} | {t['n']} | {t['S_A_p50']:.3f} | {t['S_A_p75']:.3f} | "
                     f"{t['S_A_p90']:.3f} | {t['leak_p50']:.3f} |")
        L.append("")
    L += ["**b share per \\|d∥\\| quintile of i/b** (the i/b quintile cuts):", "", "| quintile | \\|d∥\\| range | n (i/b) | b share | b share, \\|s(4)\\|-weighted |",
          "|---|---|---|---|---|"]
    for t in bsh:
        L.append(f"| {t['quintile']} | {t['dpar_range'][0]:.2f}–{t['dpar_range'][1]:.2f} | {t['n']} | {t['b_share']:.3f} | {t['b_share_weighted']:.3f} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
