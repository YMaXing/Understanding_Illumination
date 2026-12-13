#!/usr/bin/env python3
""""Never brighter than lit" check (METRICS.md "'Never brighter than lit' check ..."; ANALYSIS ONLY; TRAIN ONLY).
Grader env:  training/grade.sh tools/lit_check.py
"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import iter_link as IL  # noqa: E402
import variant_forensics as VF  # noqa: E402
import absorption as AB  # noqa: E402
import chroma_drift as CD  # noqa: E402

OUT = CM.OUT / "lit_check"
MARGINS = (0.05, 0.1, 0.2)
SURF = CM.OUT / "surface_picker" / "masks"
FLAG = (18, 22, 23)


def lL_of(run, s):
    with np.load(VF.RUNS / run / s / f"{s}_optimum.npz") as z:
        return z["log_L"].astype(np.float64).mean(-1)


def patch_vals(X, valid, e):
    H, W = valid.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    return X[ys, xs][valid[ys, xs]]


def one(job):
    cv2.setNumThreads(1)
    s, = job
    st = CM.split_table()
    ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    img = RFM.ML().load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    lL = lL_of(VF.FROZEN, s)
    # lit levels
    lit_px = np.zeros(valid.shape, bool)
    n_lit = 0
    for p in ann.values():
        if p["type"] == "i" and p.get("lit_end") in ("A", "B"):
            e = p[p["lit_end"]]
            H, W = valid.shape
            r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
            lit_px[max(y - r, 0):min(y + r + 1, H), max(x - r, 0):min(x + r + 1, W)] = True
            n_lit += 1
    lit_px &= valid
    p90 = float(np.percentile(lL[valid], 90))
    levels = {"primary": float(np.median(lL[lit_px])) if n_lit >= 3 and lit_px.any() else p90, "p90": p90}
    # categories
    fr = RFM.read(RF.SHARED / "bundles" / RF.MAPS["frozen"], s)
    near_mat = RFM.near(fr["mat"], 3.0)
    with np.load(CD.DMS / f"{s}.npz") as z:
        dms = np.isin(z["label"], FLAG)
    surf = None
    if (SURF / f"{s}.png").exists():
        surf = cv2.imread(str(SURF / f"{s}.png"), cv2.IMREAD_UNCHANGED) > 0
    labs, inv, area = np.unique(fr["s2"].ravel(), return_inverse=True, return_counts=True)
    small = (area < 2000)[inv].reshape(fr["s2"].shape)
    cats = {"near material edge (3 px)": near_mat, "DMS46 glass / metal / mirror": dms, "small frozen region (< 2,000 px)": small}
    if surf is not None:
        cats["owner's glossy surfaces (13 glossy images)"] = surf
    pix = {}
    for lv, L0 in levels.items():
        for m in MARGINS:
            ab = (lL > L0 + m) & valid
            pix[f"{lv}|{m}"] = dict(n=int(valid.sum()), above=int(ab.sum()),
                                    cats={k: dict(n=int((c & valid).sum()), above=int((c & ab).sum())) for k, c in cats.items()})
    # pairs (arm d frozen solve, 60)
    R60 = RF.load_rows(*RF.VALID["rerank60"])["d_soft_conf.g_none.r_frozen"][s]
    pairs = []
    for r in R60:
        if r["kind"] not in ("i", "m", "d_R") or not r["el0.30"]:
            continue
        p = ann[r["id"]]
        meds = [patch_vals(lL, valid, p[e]) for e in ("A", "B")]
        meds = [float(np.median(v)) if len(v) else None for v in meds]
        pairs.append(dict(kind=r["kind"], fail=bool(r["fail0.30"]), med=meds))
    # variants (the 12)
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
            lV = lL_of(run, s)
            yV = VF.solve(run, s)[0].mean(-1)

            def rec(kind, e):
                r_, g = RF.majority(s2, elV, e), RF.majority(gV, elV, e)
                if r_ is None or g is None:
                    return None
                stt = AB.state(own, merged, r_, g) if nreg[g] >= 2 else "unmerged"
                a, b = patch_vals(lL, valid, e), patch_vals(lV, valid, e)
                if not len(a):
                    return None
                return dict(kind=kind, state=stt, fr=float(np.median(a)), va=float(np.median(b)), variant=v)
            for c in F["variants"][v]["recs"]:
                x = rec("m_fail", ann[c["id"]][c["side"]])
                if x:
                    var.append(x)
            for r_ in R[run][s]:
                f0 = fr_rows[r_["id"]]
                if r_["kind"] == "d_R" and r_["el0.30"] and not r_["fail0.30"] and f0["fail0.30"]:
                    p = ann[r_["id"]]
                    ds = []
                    for e in ("A", "B"):
                        a, c = VF.pm(yF, valid, p[e]), VF.pm(yV, valid, p[e])
                        ds.append((abs(c - a) if a is not None else -1, e))
                    x = rec("d_pass", p[max(ds)[1]])
                    if x:
                        var.append(x)
    return s, dict(levels=levels, n_lit_ends=n_lit, pix=pix, pairs=pairs, var=var, glossy=bool(st[s].get("glossy_pool")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, [(s,) for s in ims]))
    (OUT / "per_image.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# \"Never brighter than lit\": how often first-pass illumination exceeds the lit level (arm d, frozen regions; 60 train images)", "",
         f"Lit level: median channel-mean log L over the annotated lit ends of the image's i pairs ({sum(r['n_lit_ends'] >= 3 for r in res.values())} images); "
         f"the {sum(r['n_lit_ends'] < 3 for r in res.values())} with < 3 lit ends use the P90 of log L. Beside it: P90 for all.", ""]
    J = {}
    L += ["## Pixels above lit", "", "| lit level | margin | share of valid pixels above (pooled) | median per image | images with > 5 % above |", "|---|---|---|---|---|"]
    for lv in ("primary", "p90"):
        for m in MARGINS:
            k = f"{lv}|{m}"
            n = sum(r["pix"][k]["n"] for r in res.values())
            a = sum(r["pix"][k]["above"] for r in res.values())
            per = [r["pix"][k]["above"] / r["pix"][k]["n"] for r in res.values()]
            J[f"pix|{k}"] = dict(share=a / n, median=float(np.median(per)), over5=int(sum(x > 0.05 for x in per)))
            L.append(f"| {lv} | {m} | {100 * a / n:.1f} % | {100 * np.median(per):.1f} % | {sum(x > 0.05 for x in per)} |")
    L += ["", "## Where the above-lit pixels sit (primary lit level, margin 0.1): share of above-lit pixels in the category vs the category's share of valid pixels", "",
          "| category | share of above-lit pixels | share of all valid pixels | enrichment |", "|---|---|---|---|"]
    for cat in ("near material edge (3 px)", "DMS46 glass / metal / mirror", "small frozen region (< 2,000 px)", "owner's glossy surfaces (13 glossy images)"):
        rr = [r["pix"]["primary|0.1"] for r in res.values() if cat in r["pix"]["primary|0.1"]["cats"]]
        A = sum(x["above"] for x in rr)
        N = sum(x["n"] for x in rr)
        ca = sum(x["cats"][cat]["above"] for x in rr)
        cn = sum(x["cats"][cat]["n"] for x in rr)
        J[f"cat|{cat}"] = dict(share_above=ca / A if A else None, share_all=cn / N, images=len(rr))
        L.append(f"| {cat} ({len(rr)} images) | {100 * ca / max(A, 1):.1f} % | {100 * cn / N:.1f} % | {(ca / max(A, 1)) / (cn / N):.2f}× |")
    L += ["", "## Pairs with a patch above lit: failing vs passing (arm d frozen solve, eligible at τ*)", "",
          "| lit level | margin | type | failing: above / n | passing: above / n | failing − passing (points) |", "|---|---|---|---|---|---|"]
    verdict = {}
    for lv in ("primary", "p90"):
        for m in MARGINS:
            good = 0
            for k in ("i", "m", "d_R"):
                def ab(p):
                    L0 = res_lv[p["_s"]]
                    return any(x is not None and x > L0 + m for x in p["med"])
                res_lv = {s: r["levels"][lv] for s, r in res.items()}
                F_ = [dict(p, _s=s) for s, r in res.items() for p in r["pairs"] if p["kind"] == k and p["fail"]]
                P_ = [dict(p, _s=s) for s, r in res.items() for p in r["pairs"] if p["kind"] == k and not p["fail"]]
                fa, pa = sum(ab(p) for p in F_), sum(ab(p) for p in P_)
                d = 100 * (fa / max(len(F_), 1) - pa / max(len(P_), 1))
                good += d >= 5
                J[f"pairs|{lv}|{m}|{k}"] = dict(fail=(fa, len(F_)), pass_=(pa, len(P_)), diff=d)
                L.append(f"| {lv} | {m} | {'d' if k == 'd_R' else k} | {fa} / {len(F_)} ({100 * fa / max(len(F_), 1):.1f} %) | {pa} / {len(P_)} ({100 * pa / max(len(P_), 1):.1f} %) | {d:+.1f} |")
            verdict[f"{lv}|{m}"] = dict(a=good >= 2)
    L += ["", "## The twelve variants on the 12: moved side newly above lit (above under the variant's solve, not under frozen; frozen lit level)", "",
          "| margin | case | state | n | newly above | share |", "|---|---|---|---|---|---|"]
    V = [dict(x, _s=s) for s, r in res.items() for x in r["var"]]
    for m in MARGINS:
        rates = {}
        for kind in ("m_fail", "d_pass"):
            for stt in ("lowered", "lifted", "unchanged", "unmerged", "all"):
                Q = [x for x in V if x["kind"] == kind and (stt == "all" or x["state"] == stt)]
                if not Q:
                    continue
                na = sum(x["va"] > res[x["_s"]]["levels"]["primary"] + m and not x["fr"] > res[x["_s"]]["levels"]["primary"] + m for x in Q)
                rates[(kind, stt)] = na / len(Q)
                L.append(f"| {m} | {kind} | {stt} | {len(Q)} | {na} | {100 * na / len(Q):.1f} % |")
        verdict[f"primary|{m}"]["b"] = bool(rates.get(("m_fail", "all"), 0) >= 2 * rates.get(("d_pass", "all"), 0) and rates.get(("m_fail", "all"), 0) > 0)
        J[f"var|{m}"] = {f"{k[0]}|{k[1]}": v for k, v in rates.items()}
    L += ["", "## Verdict (registered: (a) failing − passing ≥ 5 points for ≥ 2 of 3 types; (b) m_fail newly above ≥ 2× d_pass; primary lit level)", ""]
    for m in MARGINS:
        v = verdict[f"primary|{m}"]
        L.append(f"- margin {m}: (a) {'yes' if v['a'] else 'no'}, (b) {'yes' if v.get('b') else 'no'} → {'worth adding' if v['a'] and v.get('b') else 'not worth adding'}")
    J["verdict"] = verdict
    (OUT / "results.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
