#!/usr/bin/env python3
"""Region building and linking: items 2-6 (METRICS.md "Region building and linking: failure-mode analysis", addendum
items 2-6; ANALYSIS ONLY; TRAIN ONLY). Grader env:

    training/grade.sh tools/region_failure_modes.py collect   # per-image maps, crossings, linking features, variants
    training/grade.sh tools/region_failure_modes.py report    # items 2-6 tables and proposals

Builds no bundle (variant maps exist only in memory), solves nothing, reads no val grade; writes only
training/outputs/region_failure/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402

PROJ = RF.PROJ
SW = PP.legacy("codebase-sobel") / "edge_pipeline" / "outputs" / "region_sweep"
C3 = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
LINK = PP.REPO / "edge_pipeline"
DESCR = LINK / "outputs" / "region_linking2" / "branchA" / "descr" / "map"
OUT = RF.OUT
DCHI = (0.04, 0.06, 0.08, 0.10)
AMIN = (50, 100, 200)
GUARD = (0.3, 0.5, 0.7)
KINDS = RF.KINDS


def ML():
    spec = importlib.util.spec_from_file_location("material_linking", LINK / "edge_pipeline" / "material_linking.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def near(mask, r=2.0):
    import cv2
    if not mask.any():
        return np.zeros(mask.shape, bool)
    d = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return d <= r


def read(bdir, s):
    b = CM.bundle_reader().read_bundle(bdir, s)
    r = b["region"]
    el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
    g = b["graph"]
    mat = np.zeros(r["s2"].shape, bool)
    sel = g["p_mat"] >= 0.5
    mat[g["rr"][sel], g["cc"][sel]] = True
    return dict(g=b["group_ids"].astype(np.int64), s2=r["s2"].astype(np.int64), s1=r["s1_units"].astype(np.int64), el=el,
                rag=r["rag"], mat=mat, link_table=r.get("link_table"))


def crossings(g, el, A, B, nD, nM):
    """Separating-boundary label of a pair along the A-B segment (0.5 px steps, nearest pixel, eligible pixels only)."""
    H, W = g.shape
    n = int(np.ceil(np.hypot(B["x"] - A["x"], B["y"] - A["y"]) / 0.5)) + 1
    xs = np.clip(np.rint(np.linspace(A["x"], B["x"], n)).astype(int), 0, W - 1)
    ys = np.clip(np.rint(np.linspace(A["y"], B["y"], n)).astype(int), 0, H - 1)
    k = el[ys, xs]
    xs, ys = xs[k], ys[k]
    if len(xs) < 2:
        return "off-segment"
    gv = g[ys, xs]
    ch = np.flatnonzero(gv[1:] != gv[:-1])
    if not len(ch):
        return "off-segment"
    dep = any(nD[ys[j], xs[j]] or nD[ys[j + 1], xs[j + 1]] for j in ch)
    mat = any(nM[ys[j], xs[j]] or nM[ys[j + 1], xs[j + 1]] for j in ch)
    return "depth" if dep else ("material" if mat else "other")


def s2_adjacency(s1, s2, rag):
    """{(a, b): [|Γ|, covered]} over s2 region pairs (a < b), from the S1 rag mapped to s2."""
    lut = np.zeros(int(s1.max()) + 1, np.int64)
    lut[s1.ravel()] = s2.ravel()
    out = {}
    for u, v, gl, cov, _ in rag:
        a, b = int(lut[u]), int(lut[v])
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        e = out.setdefault(key, [0, 0])
        e[0] += int(gl)
        e[1] += int(cov)
    return out


def link_groups(M_, D, el, dchi, guard=None, adj=None, cut=1.0):
    """Average-linkage groups (material_linking.link's rule), optionally with a covered-boundary guard."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000
    idx = np.flatnonzero(el)
    if len(idx) >= 2:
        T = M_.pair_terms(D, el)
        M = M_.normalised(T, dchi, None, None)
        if guard is not None and adj:
            pos = {int(D.labels[i]): j for j, i in enumerate(idx)}
            for (a, b), (gl, cov) in adj.items():
                if a in pos and b in pos and gl > 0 and cov / gl >= guard:
                    M[pos[a], pos[b]] = M[pos[b], pos[a]] = 1e6
        Z = linkage(squareform(M, checks=False), method="average")
        raw[idx] = fcluster(Z, t=cut, criterion="distance")
    first = {}
    for r in range(R):
        first.setdefault(int(raw[r]), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64)


def apply_lut(s2, labels, groups):
    lut = np.zeros(int(max(s2.max(), labels.max())) + 1, np.int64)
    lut[labels] = groups
    return lut[s2]


def one(job):
    import cv2
    from scipy.cluster.hierarchy import cophenet, linkage
    from scipy.spatial.distance import squareform
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = ML()
    S = RF.SHARED / "bundles"
    fr, ca, cl = read(S / RF.MAPS["frozen"], s), read(S / RF.MAPS["cand"], s), read(S / RF.MAPS["candlink"], s)
    alpha = (SW / "phi1.5" / s / "bundle_depth_default" / f"{s}.npz").exists()
    X = read(SW / "phi1.5" / s / "bundle", s) if alpha else fr
    cand_mat = read(SW / "phi1.5" / s / "bundle_depth_default", s)["mat"] if alpha else fr["mat"]
    with np.load(C3 / s / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz") as z:
        dm = z["depth_edge_mask"].astype(np.uint8)
    H, W = fr["g"].shape
    nD = near(cv2.resize(dm, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool))
    nMf, nMx, nMc = near(fr["mat"]), near(X["mat"]), near(cand_mat)
    # linking recompute on cached candidate descriptors
    with np.load(DESCR / f"{s}.npz") as z:
        Dc = M_.Descriptors(**{k: z[k] for k in z.files})
    grp = M_.link(Dc, 0.06, None, None, "average", 200)
    recomputed = apply_lut(ca["s2"], Dc.labels, grp)
    link_ok = bool(np.array_equal(recomputed, cl["g"]))
    el200 = M_.eligible(Dc, 200)
    idx = np.flatnonzero(el200)
    pos = {int(Dc.labels[i]): j for j, i in enumerate(idx)}
    if len(idx) >= 2:
        Mn = M_.normalised(M_.pair_terms(Dc, el200), 0.06, None, None)
        coph = squareform(cophenet(linkage(squareform(Mn, checks=False), method="average")))
    else:
        coph = np.zeros((len(idx), len(idx)))
    li = {int(l): i for i, l in enumerate(Dc.labels)}
    adj = s2_adjacency(ca["s1"], ca["s2"], ca["rag"])
    # variants (maps in memory)
    V = {}
    for dchi in DCHI:
        for amin in AMIN:
            el = M_.eligible(Dc, amin)
            V[f"V1 c{dchi} a{amin}"] = (apply_lut(ca["s2"], Dc.labels, link_groups(M_, Dc, el, dchi)), ca["el"])
            for gd in GUARD:
                V[f"V2 c{dchi} a{amin} guard{gd}"] = (apply_lut(ca["s2"], Dc.labels, link_groups(M_, Dc, el, dchi, gd, adj)), ca["el"])
    img = M_.load_rgb(C3 / s / "images" / f"{s}.tif")
    F = M_.pixel_fields(img, M_.load_isd(C3 / s / "isd" / f"{s}_isd.tiff", img.shape))
    for nm, src in (("frozen", fr), ("X", X)):
        Ds = M_.describe(src["s2"], F)
        V[f"V3 {nm} + link"] = (apply_lut(src["s2"], Ds.labels, M_.link(Ds, 0.06, None, None, "average", 200)), src["el"])
    V["V3 X"] = (X["g"], X["el"])
    out = []
    for p in pairs:
        A, B_ = p["A"], p["B"]
        rec = dict(image=s, id=p["id"])
        for nm, m in (("frozen", fr), ("X", X), ("cand", ca), ("candlink", cl)):
            ga, gb = RF.majority(m["g"], m["el"], A), RF.majority(m["g"], m["el"], B_)
            rec[f"rel_{nm}"] = RF.relation(ga, gb)
        rec["cross_frozen"] = crossings(fr["g"], fr["el"], A, B_, nD, nMf) if rec["rel_frozen"] == "different" else None
        rec["cross_X"] = crossings(X["g"], X["el"], A, B_, nD, nMx) if rec["rel_X"] == "different" else None
        rec["cross_cand"] = crossings(ca["g"], ca["el"], A, B_, nD, nMc) if rec["rel_cand"] == "different" else None
        rec["cross_candlink"] = crossings(cl["g"], cl["el"], A, B_, nD, nMc) if rec["rel_candlink"] == "different" else None
        ra, rb = RF.majority(ca["s2"], ca["el"], A), RF.majority(ca["s2"], ca["el"], B_)
        f = dict(ra=ra, rb=rb)
        if ra is not None and rb is not None and ra != rb and ra in li and rb in li:
            ia, ib = li[ra], li[rb]
            f.update(dchi=float(np.linalg.norm(Dc.chi[ia] - Dc.chi[ib])), area_min=int(min(Dc.area[ia], Dc.area[ib])),
                     area_max=int(max(Dc.area[ia], Dc.area[ib])), nint_min=int(min(Dc.n_int[ia], Dc.n_int[ib])),
                     eligible=bool(el200[ia] and el200[ib]),
                     height=float(0.06 * coph[pos[ra], pos[rb]]) if (ra in pos and rb in pos) else None)
            e = adj.get((min(ra, rb), max(ra, rb)))
            f["adjacent"] = e is not None
            f["covered_share"] = (e[1] / e[0]) if (e and e[0]) else None
        rec["feat"] = f
        for nm, (g, el) in V.items():
            rec[f"rel_{nm}"] = RF.relation(RF.majority(g, el, A), RF.majority(g, el, B_))
        out.append(rec)
    return s, dict(alpha=alpha, link_ok=link_ok, n_regions=int(len(Dc.labels)), pairs=out)


def cmd_collect(a):
    P = RF.load_pairs()
    by = {}
    for p in P:
        by.setdefault(p["image"], []).append(p)
    jobs = sorted(by.items())
    with ProcessPoolExecutor(min(a.workers, 4)) as ex:
        res = dict(ex.map(one, jobs))
    (OUT / "modes_collect.json").write_text(json.dumps(res))
    print("images", len(res), "alpha images", sum(v["alpha"] for v in res.values()), "link recompute equal on", sum(v["link_ok"] for v in res.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--workers", type=int, default=4)
    sp.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "collect":
        cmd_collect(a)
    else:
        import region_failure_report as RR
        RR.report()


if __name__ == "__main__":
    main()
