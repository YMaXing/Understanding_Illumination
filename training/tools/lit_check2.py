#!/usr/bin/env python3
"""Lit check with label-free levels only (METRICS.md addendum "label-free lit levels only"; ANALYSIS ONLY; TRAIN ONLY):
per image and channel, P90 / P95 / P99 of first-pass log L (arm d, frozen regions); above = any channel > level + m.
Grader env:  training/grade.sh tools/lit_check2.py
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import iter_link as IL  # noqa: E402
import variant_forensics as VF  # noqa: E402
import absorption as AB  # noqa: E402

OUT = CM.OUT / "lit_check"
PCTS = (90, 95, 99)
MARGINS = (0.1, 0.2)


def logL(run, s):
    with np.load(VF.RUNS / run / s / f"{s}_optimum.npz") as z:
        return z["log_L"].astype(np.float64)


def pmed(X, valid, e):
    H, W = valid.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = valid[ys, xs]
    return np.median(X[ys, xs][v], 0) if v.any() else None


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, = job
    ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    img = RFM.ML().load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    L3 = logL(VF.FROZEN, s)
    lev = {p: np.percentile(L3[valid], p, axis=0) for p in PCTS}
    pix = {f"{p}|{m}": [int(valid.sum()), int(((L3 > lev[p] + m).any(-1) & valid).sum())] for p in PCTS for m in MARGINS}
    R60 = RF.load_rows(*RF.VALID["rerank60"])["d_soft_conf.g_none.r_frozen"][s]
    pairs = []
    for r in R60:
        if r["kind"] in ("i", "m", "d_R") and r["el0.30"]:
            meds = [pmed(L3, valid, ann[r["id"]][e]) for e in ("A", "B")]
            pairs.append(dict(kind=r["kind"], fail=bool(r["fail0.30"]),
                              above={f"{p}|{m}": bool(any(x is not None and (x > lev[p] + m).any() for x in meds)) for p in PCTS for m in MARGINS}))
    var = []
    if s in IL.screen12():
        F = json.loads((VF.OUT / "forensics.json").read_text())[s]
        R = RF.load_rows(IL.RV12, [VF.FROZEN] + [f"d_soft_conf.g_none.r_{v}" for v in IL.VARS12])
        fr_rows = {r["id"]: r for r in R[VF.FROZEN][s]}
        yF = VF.solve(VF.FROZEN, s)[0].mean(-1)
        ybase = {b: AB.y_of(run, s) for b, run in AB.SOLVE.items()}
        for v in IL.VARS12:
            run = f"d_soft_conf.g_none.r_{v}"
            gV, elV, s2 = VF.bundle(run, s)
            yb = ybase[IL.BASE[v]]
            own, merged = AB.levels(s2, elV, yb), AB.levels(gV, elV, yb)
            nreg = {int(g): len(np.unique(s2[gV == g])) for g in np.unique(gV)}
            LV = logL(run, s)
            yV = VF.solve(run, s)[0].mean(-1)

            def rec(kind, e):
                r_, g = RF.majority(s2, elV, e), RF.majority(gV, elV, e)
                if r_ is None or g is None:
                    return None
                a, b = pmed(L3, valid, e), pmed(LV, valid, e)
                if a is None:
                    return None
                stt = AB.state(own, merged, r_, g) if nreg[g] >= 2 else "unmerged"
                return dict(kind=kind, state=stt, new={f"{p}|{m}": bool((b > lev[p] + m).any() and not (a > lev[p] + m).any()) for p in PCTS for m in MARGINS})
            for c in F["variants"][v]["recs"]:
                x = rec("m_fail", ann[c["id"]][c["side"]])
                if x:
                    var.append(x)
            for r_ in R[run][s]:
                if r_["kind"] == "d_R" and r_["el0.30"] and not r_["fail0.30"] and fr_rows[r_["id"]]["fail0.30"]:
                    p = ann[r_["id"]]
                    ds = [((abs(VF.pm(yV, valid, p[e]) - VF.pm(yF, valid, p[e])) if VF.pm(yF, valid, p[e]) is not None else -1), e) for e in ("A", "B")]
                    x = rec("d_pass", p[max(ds)[1]])
                    if x:
                        var.append(x)
    return s, dict(pix=pix, pairs=pairs, var=var)


def main():
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, [(s,) for s in ims]))
    L = ["# Lit check with label-free levels (P90 / P95 / P99 of first-pass log L per image and channel; arm d, frozen regions; 60 train images)", "",
         "Above = any channel's value (pixel) or patch median exceeds its level + margin.", "",
         "## Pixels and pairs", "",
         "| level | margin | pixels above | i failing / passing (passing i touched) | m failing / passing | m failing − passing | d failing / passing |", "|---|---|---|---|---|---|---|"]
    J, cells = {}, []
    for p in PCTS:
        for m in MARGINS:
            k = f"{p}|{m}"
            n = sum(r["pix"][k][0] for r in res.values())
            a = sum(r["pix"][k][1] for r in res.values())
            rt = {}
            for t in ("i", "m", "d_R"):
                F_ = [q["above"][k] for r in res.values() for q in r["pairs"] if q["kind"] == t and q["fail"]]
                P_ = [q["above"][k] for r in res.values() for q in r["pairs"] if q["kind"] == t and not q["fail"]]
                rt[t] = (100 * np.mean(F_), 100 * np.mean(P_), len(F_), len(P_))
            J[k] = dict(pixels=100 * a / n, **{t: dict(fail=v[0], pass_=v[1], n_fail=v[2], n_pass=v[3]) for t, v in rt.items()})
            cells.append((k, rt["m"][0] - rt["m"][1], rt["i"][1]))
            L.append(f"| P{p} | {m} | {100 * a / n:.1f} % | {rt['i'][0]:.1f} / {rt['i'][1]:.1f} % | {rt['m'][0]:.1f} / {rt['m'][1]:.1f} % | {rt['m'][0] - rt['m'][1]:+.1f} | "
                     f"{rt['d_R'][0]:.1f} / {rt['d_R'][1]:.1f} % |")
    L += ["", "## The twelve variants on the 12: moved side newly above (frozen levels)", "",
          "| level | margin | m_fail lowered | m_fail lifted | m_fail unchanged | m_fail all | d_pass all |", "|---|---|---|---|---|---|---|"]
    V = [x for r in res.values() for x in r["var"]]
    for p in PCTS:
        for m in MARGINS:
            k = f"{p}|{m}"
            sh = lambda kind, stt=None: (lambda Q: f"{100 * np.mean([x['new'][k] for x in Q]):.1f} % ({len(Q)})" if Q else "n/a")(
                [x for x in V if x["kind"] == kind and (stt is None or x["state"] == stt)])
            J[k]["var"] = {f"m_fail|{stt}": float(np.mean([x["new"][k] for x in V if x["kind"] == "m_fail" and x["state"] == stt] or [np.nan]))
                           for stt in ("lowered", "lifted", "unchanged")}
            J[k]["var"]["m_fail|all"] = float(np.mean([x["new"][k] for x in V if x["kind"] == "m_fail"]))
            J[k]["var"]["d_pass|all"] = float(np.mean([x["new"][k] for x in V if x["kind"] == "d_pass"]))
            L.append(f"| P{p} | {m} | {sh('m_fail', 'lowered')} | {sh('m_fail', 'lifted')} | {sh('m_fail', 'unchanged')} | {sh('m_fail')} | {sh('d_pass')} |")
    ok = [c for c in cells if c[2] <= 10]
    pick = max(ok, key=lambda c: (c[1], -c[2])) if ok else min(cells, key=lambda c: c[2])
    J["recommendation"] = dict(cell=pick[0], m_excess=pick[1], passing_i=pick[2], rule_cells_le10=[c[0] for c in ok])
    L += ["", f"**Recommendation (registered rule):** level P{pick[0].split('|')[0]}, margin {pick[0].split('|')[1]}: m failing − passing {pick[1]:+.1f} points, "
          f"passing i touched {pick[2]:.1f} %. Cells with passing i ≤ 10 %: {', '.join('P' + c[0].replace('|', ' / ') for c in ok) or 'none'}.", ""]
    (OUT / "labelfree.json").write_text(json.dumps(dict(J=J, per_image=res), indent=1, default=float))
    (OUT / "labelfree.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
