#!/usr/bin/env python3
"""Variant V4: relaxed-boundary forced links on top of V2 (METRICS.md addendum "variant V4"; ANALYSIS ONLY; TRAIN
ONLY; maps in memory only, no grade read beyond region_failure's train rows). Grader env:

    training/grade.sh tools/region_failure_v4.py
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
import region_failure_report as RR  # noqa: E402

DCHI, AMIN, GUARD, FORCE = 0.10, 200, 0.7, 0.7
VARS = ("V2 cand", "V4 cand", "V2 frozen", "V4 frozen")


def boundary_shares(s2, w, nM):
    """{(a, b): (crack elements, relaxed-and-unmarked elements)} over 4-neighbour pixel pairs across regions."""
    keys, cov = [], []
    for a, b, wa, wb, ma, mb in ((s2[:, :-1], s2[:, 1:], w[:, :-1], w[:, 1:], nM[:, :-1], nM[:, 1:]),
                                 (s2[:-1], s2[1:], w[:-1], w[1:], nM[:-1], nM[1:])):
        d = a != b
        lo, hi = np.minimum(a, b)[d], np.maximum(a, b)[d]
        keys.append(lo * 10_000_000 + hi)
        cov.append((np.minimum(wa, wb)[d] < 0.5) & ~(ma[d] | mb[d]))
    k, c = np.concatenate(keys), np.concatenate(cov)
    u, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    cv = np.bincount(inv, weights=c.astype(float), minlength=len(u))
    return {(int(x // 10_000_000), int(x % 10_000_000)): (int(t), int(v)) for x, t, v in zip(u, n, cv)}


def components(labels, groups, forced):
    par = {int(l): int(l) for l in labels}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    first = {}
    for l, g in zip(labels, groups):
        if int(g) in first:
            union(first[int(g)], int(l))
        else:
            first[int(g)] = int(l)
    for a, b in forced:
        if a in par and b in par:
            union(a, b)
    return np.array([find(int(l)) for l in labels], np.int64)


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = RFM.ML()
    S = RF.SHARED / "bundles"
    fr, ca = RFM.read(S / RF.MAPS["frozen"], s), RFM.read(S / RF.MAPS["cand"], s)
    alpha = (RFM.SW / "phi1.5" / s / "bundle_depth_default" / f"{s}.npz").exists()
    cand_mat = RFM.read(RFM.SW / "phi1.5" / s / "bundle_depth_default", s)["mat"] if alpha else fr["mat"]
    w = CM.bundle_reader().read_bundle(S / "d_soft_conf.g_none.r_frozen", s)["w"].astype(np.float32)
    with np.load(RFM.DESCR / f"{s}.npz") as z:
        Dc = M_.Descriptors(**{k: z[k] for k in z.files})
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    Df = M_.describe(fr["s2"], M_.pixel_fields(img, M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)))
    maps, nforced = {}, {}
    for nm, base, D, mat in (("cand", ca, Dc, cand_mat), ("frozen", fr, Df, fr["mat"])):
        adj = RFM.s2_adjacency(base["s1"], base["s2"], base["rag"])
        g2 = RFM.link_groups(M_, D, M_.eligible(D, AMIN), DCHI, GUARD, adj)
        maps[f"V2 {nm}"] = (RFM.apply_lut(base["s2"], D.labels, g2), base["el"])
        sh = boundary_shares(base["s2"], w, RFM.near(mat))
        forced = [k for k, (t, v) in sh.items() if t > 0 and v / t >= FORCE]
        nforced[nm] = len(forced)
        g4 = components(D.labels, g2, forced)
        maps[f"V4 {nm}"] = (RFM.apply_lut(base["s2"], D.labels, g4), base["el"])
    out = []
    for p in pairs:
        rec = dict(image=s, id=p["id"])
        for nm, (g, el) in maps.items():
            rec[f"rel_{nm}"] = RF.relation(RF.majority(g, el, p["A"]), RF.majority(g, el, p["B"]))
        out.append(rec)
    return s, dict(forced=nforced, pairs=out)


def main():
    P_all = RF.load_pairs()
    st = CM.split_table()
    by = {}
    for p in P_all:
        by.setdefault(p["image"], []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
    diff = {}
    for s in RF.train_stems():
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                by.setdefault(s, []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
                diff[(s, p["id"])] = "the38" if st[s]["set"] == "draw54" else "the42"
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, sorted(by.items())))
    rel = {(s, r["id"]): r for s, v in res.items() for r in v["pairs"]}
    P, col, dpass, w, n = RR.load()
    for p in P:
        p.update({k: v for k, v in rel[(p["image"], p["id"])].items() if k.startswith("rel_V")})
    G = json.loads((RF.OUT / "guard_diffmat.json").read_text())
    gp = {(q["image"], q["id"]): q for q in G["pairs"]}
    L = ["# Variant V4: relaxed-boundary forced links (train, 60 images; proxy)", "",
         f"Forced links per image, median (total): cand {np.median([v['forced']['cand'] for v in res.values()]):.0f} "
         f"({sum(v['forced']['cand'] for v in res.values())}), frozen {np.median([v['forced']['frozen'] for v in res.values()]):.0f} "
         f"({sum(v['forced']['frozen'] for v in res.values())}).", ""]
    # check: V2 cand equals the grid's 'V2 c0.1 a200 guard0.7'
    mism = sum(p["rel_V2 cand"] != p["rel_V2 c0.1 a200 guard0.7"] for p in P)
    L += [f"Check: V2 on cand here vs the grid's V2 c0.1 a200 guard0.7: {mism} pair relations differ.", ""]
    i213 = [p for p in P if p["kind"] == "i" and p["rel_candlink"] == "different" and p["cross_candlink"] == "other"]
    a0 = RR.acc(P, "candlink")
    L += ["| variant | i acc | m acc | d acc | Δacc vs candlink i / m / d | est. Δsplit vs candlink | est. Δlong-range vs candlink | est. Δsplit vs frozen | "
          "est. Δlong-range vs frozen | m pairs in one group (vs candlink) | different-material d in one group (of 40) | of the 213 'other'-split i pairs rejoined |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for v in ("frozen", "candlink") + VARS:
        a = RR.acc(P, v)
        s1, l1 = RR.est(P, "candlink", v, dpass, w)
        s0, l0 = RR.est(P, "frozen", v, dpass, w)
        msame = sum(p["kind"] == "m" and p[f"rel_{v}"] == "same" for p in P)
        mcl = sum(p["kind"] == "m" and p["rel_candlink"] == "same" for p in P)
        dsame = sum((rel[k][f"rel_{v}"] if v.startswith("V") else gp[k][f"rel_{v}"]) == "same" for k in diff)
        rj = sum(p[f"rel_{v}"] == "same" for p in i213)
        J[v] = dict(acc=a, ds_cl=s1, dl_cl=l1, ds_fr=s0, dl_fr=l0, m_same=msame, diffmat_same=dsame, i213_rejoined=rj)
        L.append(f"| {v} | {a['i']:.1f} | {a['m']:.1f} | {a['d_R']:.1f} | {a['i'] - a0['i']:+.1f} / {a['m'] - a0['m']:+.1f} / {a['d_R'] - a0['d_R']:+.1f} | "
                 f"{s1:+.2f} | {l1:+.2f} | {s0:+.2f} | {l0:+.2f} | {msame} ({msame - mcl:+d}) | {dsame} ({100 * dsame / len(diff):.1f} %) | {rj} of {len(i213)} |")
    (RF.OUT / "v4.json").write_text(json.dumps(dict(variants=J, forced={s: v["forced"] for s, v in res.items()}), indent=1, default=float))
    (RF.OUT / "v4.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
