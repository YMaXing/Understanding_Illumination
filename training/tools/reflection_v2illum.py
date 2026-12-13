#!/usr/bin/env python3
"""Step 4 optional variant: V2's rule with the illuminant-drop chromaticity (one ISD per image; METRICS.md "Reflection
labels ...", step 4), δχ 0.10 and 0.15, candidate regions. Proxy prediction and guards only; writes no group map.
TRAIN ONLY. Grader env:  training/grade.sh tools/reflection_v2illum.py
"""

import dataclasses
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
import region_failure_report as RR  # noqa: E402
import chroma_drift as CD  # noqa: E402
import chroma_v2b as V2B  # noqa: E402

VARIANTS = {"v2illum_cand_c0.10_a200_g0.7": 0.10, "v2illum_cand_c0.15_a200_g0.7": 0.15}
OUT = CM.OUT / "reflection_labels"


def illum_chi(s, M_, ca, Dc):
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    isd = M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), -1)
    L = ca["s2"]
    setA = M_.interior_mask(L, 2) & valid
    n = CD.unit(np.median(isd[valid], 0))
    l = np.log(np.maximum(I, 1.0))
    b = l.mean(-1)
    mn = I.min(-1)
    e = I[valid & (mn >= np.percentile(mn[valid], 99.5))].mean(0)
    le = np.log(e / e.sum())
    proj = lambda x: x - (x * n).sum(-1, keepdims=True) * n
    chi = proj(l.reshape(-1, 3))
    lab, sel, bb = L.ravel(), setA.ravel(), b.ravel()
    order = np.argsort(lab[sel], kind="stable")
    px = np.flatnonzero(sel)[order]
    labs = lab[px]
    out = Dc.chi.copy()
    li = {int(x): i for i, x in enumerate(Dc.labels)}
    bounds = np.searchsorted(labs, Dc.labels), np.searchsorted(labs, Dc.labels, side="right")
    for r, (a, z) in enumerate(zip(*bounds)):
        p = px[a:z]
        if not len(p):
            continue
        c = chi[p]
        med = np.median(c, 0)
        ce = proj((le + (np.median(bb[p]) - le.mean()))[None])[0]
        keep = np.linalg.norm(c - ce, axis=1) >= np.linalg.norm(med - ce) - 0.05
        out[r] = np.median(c[keep], 0) if keep.any() else med
    return dataclasses.replace(Dc, chi=out)


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = RFM.ML()
    ca = RFM.read(RF.SHARED / "bundles" / RF.MAPS["cand"], s)
    with np.load(RFM.DESCR / f"{s}.npz") as z:
        Dc = M_.Descriptors(**{k: z[k] for k in z.files})
    D = illum_chi(s, M_, ca, Dc)
    adj = RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"])
    G = {v: RFM.apply_lut(ca["s2"], D.labels, RFM.link_groups(M_, D, M_.eligible(D, 200), dchi, 0.7, adj)) for v, dchi in VARIANTS.items()}
    return s, [dict(id=p["id"], **{f"rel_{v}": RF.relation(RF.majority(g, ca["el"], p["A"]), RF.majority(g, ca["el"], p["B"])) for v, g in G.items()}) for p in pairs]


def main():
    by, diff = V2B.jobs()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, sorted(by.items())))
    rel = {(s, r["id"]): r for s, v in res.items() for r in v}
    P, col, dpass, w, n = RR.load()
    for p in P:
        p.update(rel[(p["image"], p["id"])])
    ref = json.loads((RF.OUT / "group_maps" / "summary.json").read_text())["variants"]["v2_cand_c0.10_a200_g0.7"]
    v2b = json.loads((CM.OUT / "chroma_drift" / "v2b_predict.json").read_text())
    i213 = [p for p in P if p["kind"] == "i" and p["rel_candlink"] == "different" and p["cross_candlink"] == "other"]
    gl = lambda p: bool(CM.split_table()[p["image"]].get("glossy_pool"))
    L = ["# Step 4: V2 with illuminant-drop chromaticity (one ISD per image), proxy on 60 train images (no maps written)", "",
         "| variant | accuracy i / m / d (%) | d accuracy glossy / non-glossy | est. Δsplit / Δlong-range vs frozen | vs candlink | m in one group | different-material d in one group (of 40) | 'other'-split i rejoined |",
         "|---|---|---|---|---|---|---|---|"]
    rows = [("v2_cand_c0.10_a200_g0.7 (ref.)", ref, None), *[(k + " (one ISD)", v, None) for k, v in v2b.items()]]
    for nm, r, _ in rows:
        L.append(f"| {nm} | {r['acc']['i']:.1f} / {r['acc']['m']:.1f} / {r['acc']['d_R']:.1f} | – | {r['ds_fr']:+.2f} / {r['dl_fr']:+.2f} | {r['ds_cl']:+.2f} / {r['dl_cl']:+.2f} | "
                 f"{r['m_same']} | {r.get('diffmat_same')} | {r.get('i213')} |")
    J = {}
    for v in VARIANTS:
        acc = RR.acc(P, v)
        dg = 100 * np.mean([RR.rt(p, v) for p in P if p["kind"] == "d_R" and gl(p)])
        dn = 100 * np.mean([RR.rt(p, v) for p in P if p["kind"] == "d_R" and not gl(p)])
        s0, l0 = RR.est(P, "frozen", v, dpass, w)
        s1, l1 = RR.est(P, "candlink", v, dpass, w)
        ms = sum(p["kind"] == "m" and p[f"rel_{v}"] == "same" for p in P)
        ds = sum(rel[k][f"rel_{v}"] == "same" for k in diff)
        rj = sum(p[f"rel_{v}"] == "same" for p in i213)
        J[v] = dict(acc=acc, d_glossy=dg, d_nonglossy=dn, ds_fr=s0, dl_fr=l0, ds_cl=s1, dl_cl=l1, m_same=ms, diffmat_same=ds, i213=rj)
        L.append(f"| {v} | {acc['i']:.1f} / {acc['m']:.1f} / {acc['d_R']:.1f} | {dg:.1f} / {dn:.1f} | {s0:+.2f} / {l0:+.2f} | {s1:+.2f} / {l1:+.2f} | {ms} | {ds} | {rj} |")
    for v in ("candlink",):
        dg = 100 * np.mean([RR.rt(p, v) for p in P if p["kind"] == "d_R" and gl(p)])
        dn = 100 * np.mean([RR.rt(p, v) for p in P if p["kind"] == "d_R" and not gl(p)])
        L.append(f"\nReference d accuracy glossy / non-glossy: candlink {dg:.1f} / {dn:.1f}.")
    (OUT / "v2illum_predict.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "v2illum_predict.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
