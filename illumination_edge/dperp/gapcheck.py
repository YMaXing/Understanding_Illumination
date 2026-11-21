#!/usr/bin/env python3
"""Gap check for reviving Maxwell's cue (owner; criterion recorded in DECISIONS.md 2026-11-20 before computing).
Read-only, aggregates only (precision-failure status is used only in aggregate; the review is blind), no detector runs.

    illumination_edge/run.sh dperp/gapcheck.py     # -> outputs/dperp/gapcheck.json, markdown on stdout

Criterion: a gap exists for a class if the |s(4)|-weighted p90 of S_A on i pairs is below the weighted p10 of S_A on that
class's precision-failure m pairs, with the 95% image-bootstrap CI of (p10_fail - p90_i) above 0.
Precision-failure m pairs: def_wrel_long = 1 (relaxed by the working default, pass/fail confusion definition).
Classes: failures lightness-like / chromatic / all; reference: all m per stratum. theta: the same, descriptive only.
Weighted quantiles: desc_class.wquant (midpoint cumulative weight). Bootstrap: 2000 draws, seed 0, images resampled
jointly. t grid: 400 values, geometric over the pooled range of the statistic (positive values). Best t at an i-share cap:
the smallest grid t whose weighted i share strictly above t is <= the cap.
"""

import json

import dpcommon as P
import numpy as np

import p0
from desc_class import wquant

QS = (5, 10, 25, 50, 75, 90, 95)
NB, SEED = 2000, 0
CAPS = (0.05, 0.10)


def main():
    R = list(p0.read_pairs_csv().values())
    imgs = sorted({r["image"] for r in R})
    ix = {s: i for i, s in enumerate(imgs)}
    M = np.vstack([np.ones(len(imgs)), np.random.default_rng(SEED).multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=NB)])
    classes = {"i": lambda r: r["type"] == "i",
               "failures, lightness-like": lambda r: r["type"] == "m" and r["m_stratum"] == "lightness" and r["def_wrel_long"] == "1",
               "failures, chromatic": lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic" and r["def_wrel_long"] == "1",
               "failures, all": lambda r: r["type"] == "m" and r["def_wrel_long"] == "1",
               "all m, lightness-like (reference)": lambda r: r["type"] == "m" and r["m_stratum"] == "lightness",
               "all m, chromatic (reference)": lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic"}
    res = {}
    for stat in ("S_A", "theta"):
        data = {}
        for cn, cf in classes.items():
            S = [r for r in R if cf(r)]
            data[cn] = (np.array([float(r[stat]) for r in S]), np.array([float(r["w4"]) for r in S]),
                        np.array([ix[r["image"]] for r in S]), len({r["image"] for r in S}))
        out = dict(classes={})
        xi, wi, ii, _ = data["i"]
        Wi = M[:, ii] * wi[None]
        p90_i = wquant(xi, Wi, (90,))[:, 0]
        allv = np.concatenate([d[0] for d in data.values()])
        allv = allv[allv > 0]
        grid = np.geomspace(allv.min(), allv.max(), 400)
        share = lambda x, w, t: float((w * (x > t)).sum() / w.sum())
        i_sh = np.array([share(xi, wi, t) for t in grid])
        for cn, (x, w, idx, nimg) in data.items():
            e = dict(n=int(len(x)), n_images=nimg, w_pct=wquant(x, w[None], QS)[0].tolist(), u_pct=np.percentile(x, QS).tolist())
            if cn != "i":
                Wc = M[:, idx] * w[None]
                ok = Wc.sum(1) > 0                                      # replicates where the class has weight
                p10 = wquant(x, Wc[ok], (10,))[:, 0]
                diff = p10 - p90_i[ok]
                e["criterion"] = dict(p90_i=float(p90_i[0]), p10_class=float(p10[0]), diff=float(diff[0]),
                                      ci=[float(np.percentile(diff[1:], 2.5)), float(np.percentile(diff[1:], 97.5))],
                                      replicates_used=int(ok.sum() - 1),
                                      gap=bool(p90_i[0] < p10[0] and np.percentile(diff[1:], 2.5) > 0))
                c_sh = np.array([share(x, w, t) for t in grid])
                best = {}
                for cap in CAPS:
                    j = int(np.flatnonzero(i_sh <= cap)[0])
                    best[str(cap)] = dict(t=float(grid[j]), i_share=float(i_sh[j]), class_share=float(c_sh[j]))
                e["best_at_i_cap"] = best
                e["roc"] = dict(i_share=i_sh.tolist(), class_share=c_sh.tolist())
            out["classes"][cn] = e
        out["grid"] = grid.tolist()
        res[stat] = out
    (P.OUT / "gapcheck.json").write_text(json.dumps(res, indent=1))
    pc = lambda v: " / ".join(f"{x:.3f}" for x in v)
    L = []
    for stat, lab in (("S_A", "S_A (criterion)"), ("theta", "θ (rad; descriptive only)")):
        o = res[stat]["classes"]
        L += [f"**{lab}**", "", "| class | n (images) | w p5 / p10 / p25 / p50 / p75 / p90 / p95 | p10_class − p90_i [95% CI] | gap? | "
              "best t at i ≤ 5%: t, i share, class share | at i ≤ 10% |", "|---|---|---|---|---|---|---|"]
        for cn, e in o.items():
            if cn == "i":
                L.append(f"| i | {e['n']} ({e['n_images']}) | {pc(e['w_pct'])} | (p90_i = {o['failures, all']['criterion']['p90_i']:.3f}) | — | — | — |")
                continue
            c = e["criterion"]
            b5, b10 = e["best_at_i_cap"]["0.05"], e["best_at_i_cap"]["0.1"]
            L.append(f"| {cn} | {e['n']} ({e['n_images']}) | {pc(e['w_pct'])} | {c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | "
                     f"{'**yes**' if c['gap'] else 'no'} | {b5['t']:.3f}, {b5['i_share']:.3f}, {b5['class_share']:.3f} | "
                     f"{b10['t']:.3f}, {b10['i_share']:.3f}, {b10['class_share']:.3f} |")
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
