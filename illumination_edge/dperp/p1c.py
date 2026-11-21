#!/usr/bin/env python3
"""d-perp study, like-for-like pointwise comparison (owner, Phase 2 review item 5).

    illumination_edge/run.sh dperp/p1c.py            # -> outputs/dperp/p1c_results.json + markdown on stdout

At i/b flag rates 1, 2, 5, 10, 15, 20, 30, 43 % (|s(4)|-weighted or unweighted; threshold = the smallest value whose i/b
share strictly above it is <= the rate, re-solved per bootstrap replicate): m catch of
  segment form  S_A_seg vs D(0.06) segment max   (like for like: both maximised along the whole segment)
  zone form     S_A vs D(0.06) zone max (stored fine_D)
and the paired difference, 95% image-bootstrap CI (2000 draws, seed 0). Scopes: pooled, chromatic m, lightness-like m
(negatives always all i/b pairs). A comparison is called negative (or positive) at every threshold only if every
pointwise CI excludes 0 on that side.
"""

import json

import dpcommon as P
import numpy as np

import p0
import p1
import p1b

RATES = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.43]
PAIRS = {"segment form": ("S_A_seg", "D06_seg"), "zone form": ("S_A", "D06")}


def run(R, posf, weighted):
    keep, Wt, pos, neg, nimg = p1b._setup(R, posf, lambda r: r["type"] in ("i", "b"), weighted)
    out = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_images=nimg, forms={})
    for form, (a, b) in PAIRS.items():
        ra = p1.Ranked(np.array([r[a] for r in keep], np.float64), pos, neg)
        rb = p1.Ranked(np.array([r[b] for r in keep], np.float64), pos, neg)
        rows = []
        for f in RATES:
            f0 = np.full(len(Wt), f)
            ma, mb = ra.metrics(Wt, f0), rb.metrics(Wt, f0)
            d = p1._ci(ma["catch"] - mb["catch"])
            rows.append(dict(rate=f, catch_S=p1._ci(ma["catch"]), t_S=float(ma["tstar"][0]), fpr_S=float(ma["fpr_at"][0]),
                             catch_D=p1._ci(mb["catch"]), t_D=float(mb["tstar"][0]), fpr_D=float(mb["fpr_at"][0]), diff=d,
                             sign="below" if d[2] < 0 else "above" if d[1] > 0 else "CI includes 0"))
        signs = [r["sign"] for r in rows]
        summ = ("negative at every threshold (every CI below 0)" if all(s == "below" for s in signs) else
                "positive at every threshold (every CI above 0)" if all(s == "above" for s in signs) else
                f"mixed: CI below 0 at {sum(s == 'below' for s in signs)}, above 0 at {sum(s == 'above' for s in signs)}, "
                f"includes 0 at {sum(s == 'CI includes 0' for s in signs)} of {len(rows)} rates; point estimates negative at "
                f"{sum(r['diff'][0] < 0 for r in rows)} of {len(rows)}")
        out["forms"][form] = dict(S=a, D=b, rows=rows, summary=summ)
    return out


def md(res):
    L = []
    for nm, d in res.items():
        for wf in ("w", "u"):
            sc = d[wf]
            L += [f"#### {nm}, {'|s(4)|-weighted' if wf == 'w' else 'unweighted'} — {sc['n_pos']} m vs {sc['n_neg']} i/b on {sc['n_images']} images", "",
                  "| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |",
                  "|---|---|---|---|---|---|---|"]
            sf, zf = sc["forms"]["segment form"], sc["forms"]["zone form"]
            c = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
            s = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
            for a, b in zip(sf["rows"], zf["rows"]):
                L.append(f"| {a['rate']:.0%} | {c(a['catch_S'])} | {c(a['catch_D'])} | {s(a['diff'])} | {c(b['catch_S'])} | {c(b['catch_D'])} | {s(b['diff'])} |")
            L += ["", f"Segment form: {sf['summary']}. Zone form: {zf['summary']}.", ""]
    return "\n".join(L)


def main():
    R = []
    for r in p0.read_pairs_csv().values():
        d = dict(r)
        for k in ("S_A", "S_A_seg", "D06", "D06_seg", "w4"):
            d[k] = float(r[k])
        R.append(d)
    res = {}
    for nm, pf in (("pooled", lambda r: r["type"] == "m"),
                   ("chromatic m", lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic"),
                   ("lightness-like m", lambda r: r["type"] == "m" and r["m_stratum"] == "lightness")):
        res[nm] = dict(w=run(R, pf, True), u=run(R, pf, False))
    (P.OUT / "p1c_results.json").write_text(json.dumps(res, indent=1))
    print(md(res))


if __name__ == "__main__":
    main()
