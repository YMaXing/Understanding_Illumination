#!/usr/bin/env python3
"""Solve-based forensics of the twelve region variants on the 12 (METRICS.md "Solve-based forensics ..."; ANALYSIS
ONLY; TRAIN ONLY). Grader env:  training/grade.sh tools/variant_forensics.py
"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import iter_link as IL  # noqa: E402

OUT = CM.OUT / "variant_forensics"
RUNS = RF.SHARED / "runs"
BUND = RF.SHARED / "bundles"
FROZEN = "d_soft_conf.g_none.r_frozen"


def solve(run, s):
    with np.load(RUNS / run / s / f"{s}_optimum.npz") as z:
        return z["log_R"].astype(np.float64), z["c"].astype(np.float64)


def bundle(run, s):
    b = CM.bundle_reader().read_bundle(BUND / run, s)
    r = b["region"]
    el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
    return b["group_ids"].astype(np.int64), el, r["s2"].astype(np.int64)


def cmap(g, el, c):
    u = np.unique(g[el])
    if len(u) != len(c):
        raise SystemExit(f"anchor rows {len(c)} != groups {len(u)}")
    return {int(a): float(c[i].mean()) for i, a in enumerate(u)}


def pm(X, valid, e):
    H, W = valid.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = valid[ys, xs]
    return np.median(X[ys, xs][v], 0) if v.any() else None


def group_feats(g, gid, s2, valid, bI):
    m = (g == gid)
    v = m & valid
    regs = np.unique(s2[m])
    lev = [np.median(bI[(s2 == r) & valid]) for r in regs if ((s2 == r) & valid).any()]
    return dict(pixels=int(m.sum()), regions=int(len(regs)), bright_iqr=float(np.subtract(*np.percentile(bI[v], [75, 25]))) if v.any() else None,
                region_spread=float(max(lev) - min(lev)) if lev else None)


def one(job):
    s, = job
    st = CM.split_table()
    scope = "the38" if st[s]["set"] == "draw54" else "the42"
    ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    R = RF.load_rows(IL.RV12, [FROZEN] + [f"d_soft_conf.g_none.r_{v}" for v in IL.VARS12])
    fr_rows = {r["id"]: r for r in R[FROZEN][s]}
    img = RFM.ML().load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    bI = np.log(np.maximum(img, 1.0)).mean(-1)
    lRf, cf = solve(FROZEN, s)
    gF, elF, s2F = bundle(FROZEN, s)
    cF = cmap(gF, elF, cf)
    yF = lRf.mean(-1)
    out = dict(image=s, scope=scope, variants={})
    for v in IL.VARS12:
        run = f"d_soft_conf.g_none.r_{v}"
        lRv, cv = solve(run, s)
        gV, elV, s2V = bundle(run, s)
        cV = cmap(gV, elV, cv)
        yV = lRv.mean(-1)
        G = float(np.median((yV - yF)[valid]))
        vr = {r["id"]: r for r in R[run][s]}
        recs, harm, help_ = [], set(), set()
        nfail_m = npass_d = 0
        for pid, r in vr.items():
            f0 = fr_rows[pid]
            if not r["el0.30"]:
                continue
            p = ann[pid]
            if r["kind"] == "m" and r["fail0.30"] and not f0["fail0.30"]:
                nfail_m += 1
                sides = []
                for e in ("A", "B"):
                    a, b = pm(yF, valid, p[e]), pm(yV, valid, p[e])
                    a3, b3 = pm(lRf, valid, p[e]), pm(lRv, valid, p[e])
                    sides.append((None if a is None else float(b - a), None if a3 is None else float(np.linalg.norm(b3 - a3)), e))
                ok = [x for x in sides if x[0] is not None]
                if not ok:
                    continue
                d, n3, e = max(ok, key=lambda x: abs(x[0]))
                gf, gv = RF.majority(gF, elF, p[e]), RF.majority(gV, elV, p[e])
                gm = (gV == gv) & valid if gv is not None else None
                gshift = float(np.median((yV - yF)[gm])) if gm is not None and gm.any() else None
                nreg = int(len(np.unique(s2V[gV == gv]))) if gv is not None else None
                recs.append(dict(id=pid, side=e, d=d, n3=n3, other=float(next(x[0] for x in sides if x[2] != e) or 0.0) if len(ok) == 2 else None,
                                 c_frozen=cF.get(gf), c_variant=cV.get(gv), group_regions=nreg, group_pixels=int((gV == gv).sum()) if gv is not None else None,
                                 group_shift=gshift, G=G, kind="global" if abs(G) >= abs(d - G) else "local"))
                if gv is not None and nreg is not None and nreg >= 2:
                    harm.add(gv)
            elif r["kind"] == "d_R" and not r["fail0.30"] and f0["fail0.30"]:
                npass_d += 1
                ga, gb = RF.majority(gV, elV, p["A"]), RF.majority(gV, elV, p["B"])
                if ga is not None and ga == gb and len(np.unique(s2V[gV == ga])) >= 2:
                    help_.add(ga)
        feats = {}
        for gid in harm | help_:
            feats[gid] = group_feats(gV, gid, s2V, valid, bI)
        out["variants"][v] = dict(G=G, newly_failing_m=nfail_m, newly_passing_d=npass_d, recs=recs,
                                  harmful=[dict(feats[g], group=g) for g in harm], helpful=[dict(feats[g], group=g) for g in help_])
    return s, out


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ims = IL.screen12()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, [(s,) for s in ims]))
    (OUT / "forensics.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Solve-based forensics: newly failing m pairs under the twelve region variants (the 12 train images; arm d; τ 0.30)", "",
         "Δ = change of the channel-mean log R patch median (variant − frozen) on the side that moved more; anchors = solver c (channel mean); "
         "G = image median shift of channel-mean log R.", "",
         "## Per variant", "",
         "| variant | newly failing m | newly passing d | moved side: median Δ / median |Δ| | moved side up (Δ > 0) | other side median |Δ| | "
         "anchor frozen → variant (median) | merged group: regions / pixels (median) | local / global | median image shift G |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in IL.VARS12:
        R = [r for s in ims for r in res[s]["variants"][v]["recs"]]
        nf = sum(res[s]["variants"][v]["newly_failing_m"] for s in ims)
        npd = sum(res[s]["variants"][v]["newly_passing_d"] for s in ims)
        kinds = Counter(r["kind"] for r in R)
        L.append(f"| {v} | {nf} | {npd} | {med([r['d'] for r in R]):+.3f} / {med([abs(r['d']) for r in R]):.3f} | {sum(r['d'] > 0 for r in R)}/{len(R)} | "
                 f"{med([abs(r['other']) for r in R if r['other'] is not None]):.3f} | {med([r['c_frozen'] for r in R]):.2f} → {med([r['c_variant'] for r in R]):.2f} | "
                 f"{med([r['group_regions'] for r in R]):.0f} / {med([r['group_pixels'] for r in R]):.0f} | {kinds['local']} / {kinds['global']} | "
                 f"{med([res[s]['variants'][v]['G'] for s in ims]):+.3f} |")
    allR = [dict(r, image=s, variant=v) for s in ims for v in IL.VARS12 for r in res[s]["variants"][v]["recs"]]
    L += ["", f"All variants: {len(allR)} newly failing m pairs; moved side's Δ median {med([r['d'] for r in allR]):+.3f}, "
          f"up in {sum(r['d'] > 0 for r in allR)} ({100 * np.mean([r['d'] > 0 for r in allR]):.0f} %); anchor change on the moved side "
          f"median {med([r['c_variant'] - r['c_frozen'] for r in allR if r['c_variant'] is not None and r['c_frozen'] is not None]):+.3f}; "
          f"group shift median {med([r['group_shift'] for r in allR]):+.3f}; local {sum(r['kind'] == 'local' for r in allR)}, global {sum(r['kind'] == 'global' for r in allR)}.", ""]
    L += ["## Per image (summed over the twelve variants)", "", "| image | scope | newly failing m | newly passing d | median G over variants | moved-side median Δ | moved side local / global |",
          "|---|---|---|---|---|---|---|"]
    rows = []
    for s in ims:
        V = res[s]["variants"]
        R = [r for v in IL.VARS12 for r in V[v]["recs"]]
        rows.append((s, res[s]["scope"], sum(V[v]["newly_failing_m"] for v in IL.VARS12), sum(V[v]["newly_passing_d"] for v in IL.VARS12),
                     med([V[v]["G"] for v in IL.VARS12]), med([r["d"] for r in R]), sum(r["kind"] == "local" for r in R), sum(r["kind"] == "global" for r in R)))
    for r in sorted(rows, key=lambda x: -x[2]):
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:+.3f} | {r[5]:+.3f} | {r[6]} / {r[7]} |")
    for sc in ("the42", "the38"):
        sr = [r for r in rows if r[1] == sc]
        L.append(f"\n{sc}: newly failing m {sum(r[2] for r in sr)}, newly passing d {sum(r[3] for r in sr)}.")
    # merged-group features
    L += ["", "## Merged groups: harmful (hold the moved side of a newly failing m pair) vs helpful (join a newly passing d pair); medians over (variant, group)", "",
          "| scope | kind | groups | pixels | base regions | brightness IQR (log I) | member regions' brightness spread (log I) |", "|---|---|---|---|---|---|---|"]
    J = {}
    for sc in ("the42", "the38"):
        for kind in ("harmful", "helpful"):
            G_ = [g for s in ims if res[s]["scope"] == sc for v in IL.VARS12 for g in res[s]["variants"][v][kind]]
            J[f"{sc}|{kind}"] = dict(n=len(G_), pixels=med([g["pixels"] for g in G_]), regions=med([g["regions"] for g in G_]),
                                     bright_iqr=med([g["bright_iqr"] for g in G_]), region_spread=med([g["region_spread"] for g in G_]))
            j = J[f"{sc}|{kind}"]
            L.append(f"| {sc} | {kind} | {j['n']} | {j['pixels']:.0f} | {j['regions']:.0f} | {j['bright_iqr']:.3f} | {j['region_spread']:.3f} |")
    (OUT / "summary.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
