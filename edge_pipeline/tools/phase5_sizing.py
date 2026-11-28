#!/usr/bin/env python3
"""Phase 5 sizing (diagnostic, sizing only; DECISIONS.md 2026-11-27, Phase 4c review; METRICS.md "Phase 5 sizing
registrations" and "Phase 5 additions"). No adoption decision, no threshold tuned on labels.

    edge_pipeline/run.sh tools/phase5_sizing.py [--workers 8]

Per image (the 42 and the 38, reported separately): the working_default_regions_v1 bundle (w = working_default's w;
regions v1), the v1.1 i / b / m pairs with fresh descriptors (outputs/phase4b/labels.json), Study 1 classes
(labels.angle_classes) and pair-level theta (dperp.defs.pair_vector). One record per pair carries every indicator the
registrations use; aggregation (ratio-of-sums, |s(4)|-weighted and unweighted, 2000-draw image bootstrap per set) and
the candidate ranking table are built from the records.
Writes outputs/sizing/records.json (per-pair indicators; not printed), outputs/sizing/sizing.json, partH.md and
phase5.md. Printed output is aggregate only.
"""

import argparse
import csv
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "sizing"
LABELS = SRC.OUT / "phase4b" / "labels.json"
RB = SRC.OUT / "bundles" / "working_default_regions_v1"
WD = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
TAGS = ["h35sb:release", "h35sb:piece_drop"]
ARMS = {"all": "all", "off": "off", "release": "h35sb:release", "piece_drop": "h35sb:piece_drop"}
EXCL = "adke_neel_037"
PAIRS_CSV = SRC.IE_OUT / "dperp" / "pairs.csv"


def src_of(ti, tg, sel):
    """Source of a set of pixels: illum (all T_i < .5 <= T_g), geom (all T_g < .5 <= T_i), both (otherwise); None if empty."""
    if not sel.any():
        return None
    i_, g_ = ti[sel] < 0.5, tg[sel] < 0.5
    return "illum" if np.all(i_ & ~g_) else "geom" if np.all(g_ & ~i_) else "both"


def cells_on(w, L, zone, ti=None, tg=None):
    """Combined-metric cells at one pair's zone pixels: wrel, wrel_long, relax, relax_long (+ sources)."""
    zr, zc = zone
    w_ = w[zr, zc].astype(np.float64)
    l_ = L[zr, zc]
    rel = w_ < 0.5
    c = dict(wrel=bool(rel.any()), wrel_long=bool((rel & l_).any()), relax=float(np.mean(1 - w_)) if len(w_) else 0.0,
             relax_long=float(np.mean((1 - w_) * l_)) if len(w_) else 0.0)
    if ti is not None:
        t_i, t_g = ti[zr, zc], tg[zr, zc]
        c["src_rel"] = src_of(t_i, t_g, rel)
        c["src_long"] = src_of(t_i, t_g, rel & l_)
    return c


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    SRC.ie_path()
    import common as C
    import importance as IM
    import m_confusion as MC
    import validation as V
    sys.path.insert(0, str(SRC.IE / "dperp"))
    import defs as DF
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import writer as WR
    from edge_pipeline.graph import apply_deltas
    setname, stem, pairs = job
    cfg = CF.load(WD)
    b = BU.read(RB, stem)
    g = b.graph
    H, W = b.shape
    w, ti, tg = b.w, b.w_illum_term, b.w_geom_term
    pc = HA.policy_config(b)
    wc = pc.weight
    a1 = HA.illum_node_set(b)                                   # post-subtraction relaxed node set {a = 1}
    raw = g.raster(g.src["step"], False, bool)
    t_raw = PO.transfer(PO.illum_relaxation_edt(raw.astype(np.float32), wc.r0, wc.sigma), wc.gammas()[0], wc.w_min)
    unres = b.masks["unresolved"]
    d_unres = PO.dist_to(unres)
    mat = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    d_mat = PO.dist_to(mat)
    ev, _, prov = AD.load(setname, stem)
    occ = RE.upsample_nearest(ev.get("geom.depth_edge_mask"), (H, W))
    attr = ev.get("geom.attribution_net")
    hn, wn = attr.shape
    # long maps
    Zw = w < 0.5
    Lw = HA.long_map(Zw, HA.end_correction(None))
    Ld = HA.contour_long_on(Zw, a1)
    Zi = ti < 0.5
    Li = HA.long_map(Zi, HA.end_correction(None))
    # gate simulation
    glab, gn = ndi.label(tg < 0.5, structure=np.ones((3, 3), bool))
    has_a = np.zeros(gn + 1, bool)
    has_a[np.unique(glab[a1 & (glab > 0)])] = True
    has_raw = np.zeros(gn + 1, bool)
    has_raw[np.unique(glab[raw & (glab > 0)])] = True
    has_a[0] = has_raw[0] = False
    tg_gate = np.where(has_a[glab], tg, np.float32(1)).astype(np.float32)
    w_gate = np.clip(np.minimum(ti, tg_gate), wc.w_min, 1).astype(np.float32)
    Lg = HA.long_map(w_gate < 0.5, HA.end_correction(None))
    # regions
    ra = b.region["arrays"]
    s1, s2 = ra["s1_units"], ra["s2"]
    rag = ra["rag"]
    keep = {(int(u), int(v)): bool(k) for u, v, _, _, k in rag}
    flat1, flat2 = s1.ravel(), s2.ravel()
    first = {}                                                   # unit -> its S2 region (units lie in one region)
    for idx in np.unique(flat1, return_index=True)[1]:
        first[int(flat1[idx])] = int(flat2[idx])
    reg_cl = set()
    for (u, v), k in keep.items():
        if k and first[u] != first[v]:
            reg_cl.add((min(first[u], first[v]), max(first[u], first[v])))
    prm = pc.regions.builder
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g, prm)
    core = RE.unit_core(s1, im, prm)
    reg_units = {}
    for u, r in first.items():
        reg_units.setdefault(r, []).append(u)
    stat_cache = {}

    def reg_stats(r):
        if r not in stat_cache:
            idx = np.concatenate([core[u] for u in reg_units[r]]) if reg_units.get(r) else np.zeros(0, np.int64)
            stat_cache[r] = RE.stats_of(im, idx)
        return stat_cache[r]

    # piece_drop removed: regions v1 rebuilt on the release-only graph
    run = PL.run(CF.load(SRC.ROOT / "configs" / "working_default.yaml"), setname, stem)
    g_rel = run.graph0
    for s_ in run.steps:
        ds = [d for d in s_.result.deltas if d.tag == "release"]
        g_rel = apply_deltas(g_rel, ds, s_.may_modify, s_.result.examined, s_.name, s_.version)
    mat_rel = g_rel.raster(g_rel.labels["p_mat"] >= prm.tau_mat, False, bool)
    units, key = RE.load_s1(stem, prm, prov["inputs"])
    reg_pd = RE.build(units, mat_rel, None, None, im, prm, False, key)
    s2_pd = reg_pd.s2
    # attribution arms (final w and T_i)
    A = WR.arms(run, CF.load(SRC.ROOT / "configs" / "working_default.yaml"), TAGS)
    arm_maps = {}
    for nm, k in ARMS.items():
        aw, at = A[k]["w"], A[k]["w_illum_term"]
        arm_maps[nm] = ((aw, HA.long_map(aw < 0.5, 0.0)), (at, HA.long_map(at < 0.5, 0.0)))
    if not np.array_equal(A["all"]["w"], w):
        raise SystemExit(f"{stem}: arm 'all' differs from the bundle w")
    # theta inputs (as dperp/p0.py delta)
    img = C.load_rgb(SRC.set_config(setname)["img"][stem])
    isd_raw = cv2.imread(str(SRC.set_config(setname)["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64)
    Ls = IM.smooth(IM.lum(img), 4.0)
    Lc = DF.channel_logs(img, 4.0)
    img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 4.0)
    noise = C.estimate_noise_robust(img)
    ang = LB.angle_classes(setname, stem, pairs)
    recs = []
    crossed = {"i": np.zeros(g.n, bool), "b": np.zeros(g.n, bool), "m": np.zeros(g.n, bool)}
    node_idx = -np.ones((H, W), np.int64)
    node_idx[g.rr, g.cc] = np.arange(g.n)
    unres_nodes = unres[g.rr, g.cc]
    for p in pairs:
        q = dict(p["q"], image=stem, t=p["t"], type=p["type"])
        zr, zc, a_, u_ = V.band(q, (H, W), p["edge_pos"])
        zone = (zr, zc)
        r = dict(t=p["t"], type=p["type"], w4=p["w4"], cls=ang[p["t"]][1] if p["type"] in ("m", "b") else "",
                 angle=ang[p["t"]][0])
        th = DF.pair_vector(q, Ls, Lc, isd_raw, img_s, noise, 0.0, 4.0)
        r["theta"] = th["theta"]
        r["comb"] = cells_on(w, Lw, zone, ti, tg)
        r["cdiag"] = cells_on(w, Ld, zone, ti, tg)
        r["ti"] = cells_on(ti, Li, zone)
        r["gate"] = cells_on(w_gate, Lg, zone)
        r["raw_wrel"] = bool((t_raw[zr, zc] < 0.5).any())
        r["geom_any"] = bool((tg[zr, zc] < 0.5).any())
        # gate evidence and channel for pairs geometry alone relaxes
        rel = w[zr, zc] < 0.5
        gpx = rel & (tg[zr, zc] < 0.5)
        if r["comb"]["src_rel"] == "geom":
            comps = np.unique(glab[zr[gpx], zc[gpx]])
            comps = comps[comps > 0]
            r["ev_comp"] = "relaxed_node" if has_a[comps].any() else "raw_step" if has_raw[comps].any() else "none"
            loc = np.zeros((H, W), bool)
            loc[zr[gpx], zc[gpx]] = True
            loc = PO.dist_to(loc) <= 3.0
            r["ev_local"] = "relaxed_node" if (loc & a1).any() else "raw_step" if (loc & raw).any() else "none"
            ch = attr[(zr[gpx] * hn) // H, (zc[gpx] * wn) // W]
            vals, cnt = np.unique(ch, return_counts=True)
            j = int(np.argmax(cnt))
            r["channel"] = {0: "none_at_net", 1: "occlusion", 2: "fold", 3: "laplacian"}[int(vals[j])] if cnt[j] * 2 > len(ch) else "mixed"
        r["unres_zone"] = bool((d_unres[zr, zc] <= 3.0).any()) if unres.any() else False
        r["occl_cross"] = bool(len(MC.seg_hits(q, occ)))
        # unresolved nodes crossed by this pair (within 1 px of its segment)
        if unres.any():
            hits = MC.seg_hits(q, unres)
            if len(hits):
                crossed[p["type"]][node_idx[hits[:, 0], hits[:, 1]]] = True
        # regions v1 and the piece_drop-removed rebuild
        ar_, ac_, br_, bc_ = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        la, lb = RV.end_label(s2, ar_, ac_, int(q["half_a"])), RV.end_label(s2, br_, bc_, int(q["half_b"]))
        r["fm"] = bool(la > 0 and la == lb)
        r["isplit"] = not r["fm"]
        la2, lb2 = RV.end_label(s2_pd, ar_, ac_, int(q["half_a"])), RV.end_label(s2_pd, br_, bc_, int(q["half_b"]))
        r["fm_pd"] = bool(la2 > 0 and la2 == lb2)
        if p["type"] == "i" and r["isplit"]:
            L_ = float(np.hypot(br_ - ar_, bc_ - ac_))
            ts = np.arange(0, L_ + 1e-9, 0.5)
            u = (np.array([br_ - ar_, bc_ - ac_]) / max(L_, 1e-9))
            pr = np.clip(np.round(ar_ + ts * u[0]).astype(int), 0, H - 1)
            pcc = np.clip(np.round(ac_ + ts * u[1]).astype(int), 0, W - 1)
            lab2 = s2[pr, pcc]
            best = "d"
            for k in np.flatnonzero(lab2[1:] != lab2[:-1]) + 1:
                uu, vv = int(s1[pr[k - 1], pcc[k - 1]]), int(s1[pr[k], pcc[k]])
                e = (min(uu, vv), max(uu, vv))
                R1, R2 = int(lab2[k - 1]), int(lab2[k])
                ks = keep.get(e, False)
                near_mat = d_mat[pr[k], pcc[k]] <= prm.r_b + 1
                on_edge = abs(ts[k] - p["edge_pos"]) <= 2 + prm.r_b
                if ks and near_mat and on_edge:
                    cause = "a"
                elif ks or (min(R1, R2), max(R1, R2)) in reg_cl:
                    cause = "b"
                elif not (RE.region_distance(reg_stats(min(R1, R2)), reg_stats(max(R1, R2)), prm) <= prm.veto_threshold):
                    cause = "c"
                else:
                    cause = "d"
                best = min(best, cause)
            r["cause"] = best
        # attribution arms
        r["arms"] = {nm: dict(w=cells_on(m_[0][0], m_[0][1], zone), ti=cells_on(m_[1][0], m_[1][1], zone)) for nm, m_ in arm_maps.items()}
        recs.append(r)
    un = dict(n=int(unres_nodes.sum()), **{f"crossed_{k}": int((v & unres_nodes).sum()) for k, v in crossed.items()})
    un["crossed_none"] = int((unres_nodes & ~(crossed["i"] | crossed["b"] | crossed["m"])).sum())
    un["crossed_any"] = un["n"] - un["crossed_none"]
    return dict(set=setname, stem=stem, recs=recs, unresolved=un, step_nodes=int(g.src["step"].sum()),
                region_pd=dict(n_regions=int(reg_pd.stats["n_regions"]), n_regions_v1=int(s2.max())),
                bundle_hash=b.content_hash())


# ---------------------------------------------------------------- aggregation
def boot(n):
    return HA.boot_index(n)


def rate(res, den, num):
    """{w: {value, ci95}, u: ...} for sum(num & den) / sum(den) over pairs, per image ratio-of-sums bootstrap."""
    A = {"w": np.zeros((len(res), 2)), "u": np.zeros((len(res), 2))}
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                x = 1.0 if num(r) else 0.0
                A["w"][i] += (r["w4"] * x, r["w4"])
                A["u"][i] += (x, 1.0)
    idx = boot(len(res))
    out = {}
    for k in ("w", "u"):
        v = HA._ratio(A[k])
        out[k] = dict(value=v, ci95=HA.ci(HA._ratio(A[k], idx)) if A[k][:, 1].sum() else [float("nan")] * 2, n=int(A["u"][:, 1].sum()))
    return out


def cont(res, den, val):
    """Continuous: sum w * val / sum w (val in [0, 1])."""
    A = {"w": np.zeros((len(res), 2)), "u": np.zeros((len(res), 2))}
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                x = float(val(r))
                A["w"][i] += (r["w4"] * x, r["w4"])
                A["u"][i] += (x, 1.0)
    idx = boot(len(res))
    return {k: dict(value=HA._ratio(A[k]), ci95=HA.ci(HA._ratio(A[k], idx)), n=int(A["u"][:, 1].sum())) for k in ("w", "u")}


def paired(res, den, f_a, f_b, continuous=False):
    """A - B on the same pairs, paired bootstrap."""
    idx = boot(len(res))
    out = {}
    for k in ("w", "u"):
        Aa, Ab = np.zeros((len(res), 2)), np.zeros((len(res), 2))
        for i, R in enumerate(res):
            for r in R["recs"]:
                if den(r):
                    wt = r["w4"] if k == "w" else 1.0
                    xa, xb = float(f_a(r)), float(f_b(r))
                    Aa[i] += (wt * xa, wt)
                    Ab[i] += (wt * xb, wt)
        out[k] = dict(value=HA._ratio(Aa) - HA._ratio(Ab), ci95=HA.ci(HA._ratio(Aa, idx) - HA._ratio(Ab, idx)))
    return out


def auc(res, pos, neg, val):
    """Weighted (w4 products) and unweighted AUC(pos vs neg) of val, ties 1/2, image bootstrap (2000 draws)."""
    P, N = [], []
    for i, R in enumerate(res):
        for r in R["recs"]:
            v = val(r)
            if not np.isfinite(v):
                continue
            if pos(r):
                P.append((v, r["w4"], i))
            elif neg(r):
                N.append((v, r["w4"], i))
    if not P or not N:
        return {k: dict(value=float("nan"), ci95=[float("nan")] * 2) for k in ("w", "u")}
    P, N = np.array(P), np.array(N)
    o = np.argsort(N[:, 0], kind="stable")
    N = N[o]
    lo = np.searchsorted(N[:, 0], P[:, 0], "left")
    hi = np.searchsorted(N[:, 0], P[:, 0], "right")
    pi, ni = P[:, 2].astype(int), N[:, 2].astype(int)

    def one(mult, weighted):
        pw = (P[:, 1] if weighted else 1.0) * mult[pi]
        nw = (N[:, 1] if weighted else 1.0) * mult[ni]
        cw = np.concatenate([[0], np.cumsum(nw)])
        den = pw.sum() * nw.sum()
        return float((pw * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / den) if den else float("nan")
    idx = boot(len(res))
    out = {}
    for k, wtd in (("w", True), ("u", False)):
        bs = [one(np.bincount(row, minlength=len(res)).astype(float), wtd) for row in idx]
        out[k] = dict(value=one(np.ones(len(res)), wtd), ci95=np.nanpercentile(bs, [2.5, 97.5]).tolist(), n_pos=len(P), n_neg=len(N))
    return out


IB = lambda r: r["type"] in ("i", "b")
IS_M = lambda r: r["type"] == "m"
IS_I = lambda r: r["type"] == "i"
IS_B = lambda r: r["type"] == "b"
MB = lambda r: r["type"] in ("m", "b")


def summarize(res, meta):
    S = {}
    # --- baseline reproduction (must equal Phase 4b's combined baseline on regions-v1 bundles = working_default w)
    S["baseline"] = dict(recall_pf=rate(res, IB, lambda r: r["comb"]["wrel"]), conf_long_pf=rate(res, IS_M, lambda r: r["comb"]["wrel_long"]),
                         recall_cont=cont(res, IB, lambda r: r["comb"]["relax"]), conf_long_cont=cont(res, IS_M, lambda r: r["comb"]["relax_long"]))
    # --- source decomposition (merged band and contour diagnostic)
    dec = {}
    for nm, key, den, cell, srck in (("recall", "comb", IB, "wrel", "src_rel"), ("conf_long", "comb", IS_M, "wrel_long", "src_long"),
                                     ("conf_long_contour_diag", "cdiag", IS_M, "wrel_long", "src_long")):
        dec[nm] = {s: rate(res, den, lambda r, s=s, key=key, cell=cell, srck=srck: r[key][cell] and r[key][srck] == s)
                   for s in ("illum", "geom", "both")}
        dec[nm]["total"] = rate(res, den, lambda r, key=key, cell=cell: r[key][cell])
    S["source_decomposition"] = dec
    # --- gate sizing: pairs geometry alone relaxes, by evidence (component; local) and channel
    gs = {}
    for nm, den, cell in (("m_wrel", IS_M, "wrel"), ("m_wrel_long", IS_M, "wrel_long"), ("i_wrel", IS_I, "wrel"), ("b_wrel", IS_B, "wrel"),
                          ("ib_wrel", IB, "wrel")):
        geo = lambda r, cell=cell: r["comb"][cell] and r["comb"]["src_rel" if cell == "wrel" else "src_long"] == "geom"
        gs[nm] = dict(total=rate(res, den, geo))
        for evk in ("ev_comp", "ev_local"):
            gs[nm][evk] = {e: rate(res, den, lambda r, e=e, evk=evk, geo=geo: geo(r) and r.get(evk) == e)
                           for e in ("b_adjudicated", "relaxed_node", "raw_step", "none")}
        gs[nm]["channel"] = {c: rate(res, den, lambda r, c=c, geo=geo: geo(r) and r.get("channel") == c)
                             for c in ("occlusion", "fold", "laplacian", "mixed", "none_at_net")}
    S["gate_sizing"] = gs
    # --- unresolved nodes by crossing pair type
    def unres_tab(R_):
        n = sum(R["unresolved"]["n"] for R in R_)
        return dict(n=n, step_nodes=sum(R["step_nodes"] for R in R_),
                    **{k: sum(R["unresolved"][k] for R in R_) for k in ("crossed_i", "crossed_b", "crossed_m", "crossed_any", "crossed_none")})
    S["unresolved"] = dict(all=unres_tab(res), without_037=unres_tab([R for R in res if R["stem"] != EXCL]),
                           adke_neel_037=unres_tab([R for R in res if R["stem"] == EXCL]) if any(R["stem"] == EXCL for R in res) else None)
    S["unresolved"]["pairs_crossing"] = {t: rate(res, lambda r, t=t: r["type"] == t, lambda r: r["unres_zone"]) for t in ("i", "b", "m")}
    # --- attribution (valid forms only), final w and T_i
    att = {}
    for basis in ("w", "ti"):
        f = lambda arm, cell, basis=basis: (lambda r: r["arms"][arm][basis][cell])
        att[basis] = {
            "H35-SB leave-one-out": dict(recall=paired(res, IB, f("all", "wrel"), f("off", "wrel")), conf_long=paired(res, IS_M, f("all", "wrel_long"), f("off", "wrel_long"))),
            "release alone": dict(recall=paired(res, IB, f("release", "wrel"), f("off", "wrel")), conf_long=paired(res, IS_M, f("release", "wrel_long"), f("off", "wrel_long"))),
            "piece_drop leave-one-out": dict(recall=paired(res, IB, f("all", "wrel"), f("release", "wrel")), conf_long=paired(res, IS_M, f("all", "wrel_long"), f("release", "wrel_long"))),
        }
        for k, v in att[basis].items():
            for lam in (0.25, 0.5):
                v[f"D_{lam}"] = {kk: dict(value=v["recall"][kk]["value"] - lam * v["conf_long"][kk]["value"]) for kk in ("w", "u")}
    S["attribution"] = att
    # --- new registrations: i-split causes, lightness-like shares, theta
    S["i_split_causes"] = dict(total=rate(res, IS_I, lambda r: r["isplit"]),
                               **{c: rate(res, IS_I, lambda r, c=c: r["isplit"] and r.get("cause") == c) for c in ("a", "b", "c", "d")})
    S["region"] = dict(false_merge=rate(res, MB, lambda r: r["fm"]), false_merge_m=rate(res, IS_M, lambda r: r["fm"]),
                       false_merge_b=rate(res, IS_B, lambda r: r["fm"]), i_split=rate(res, IS_I, lambda r: r["isplit"]))
    S["lightness_share"] = dict(
        fm_m=rate(res, lambda r: IS_M(r) and r["fm"], lambda r: r["cls"] == "lightness"),
        fm_b=rate(res, lambda r: IS_B(r) and r["fm"], lambda r: r["cls"] == "lightness"),
        conf_long_m=rate(res, lambda r: IS_M(r) and r["comb"]["wrel_long"], lambda r: r["cls"] == "lightness"),
        classes={t: {c: sum(1 for R in res for r in R["recs"] if r["type"] == t and r["cls"] == c) for c in ("lightness", "chromatic", "nan")} for t in ("m", "b")})
    T = lambda r: MB(r) and r["cls"] == "lightness" and (r["fm"] or r["comb"]["wrel"])
    th_i = np.array([r["theta"] for R in res for r in R["recs"] if IS_I(r) and np.isfinite(r["theta"])])
    qs = {q: float(np.quantile(th_i, q)) for q in (0.90, 0.95, 0.99)}
    S["theta"] = dict(n_T=sum(1 for R in res for r in R["recs"] if T(r)), i_quantiles_rad=qs,
                      reach={f"q{q:.2f}": rate(res, T, lambda r, t=t: r["theta"] > t) for q, t in qs.items()},
                      auc_T_vs_i=auc(res, T, IS_I, lambda r: r["theta"]),
                      auc_lightness_m_vs_i=auc(res, lambda r: IS_M(r) and r["cls"] == "lightness", IS_I, lambda r: r["theta"]),
                      auc_chromatic_m_vs_i=auc(res, lambda r: IS_M(r) and r["cls"] == "chromatic", IS_I, lambda r: r["theta"]))
    # --- partH
    pa = {}
    sub = lambda r: r["raw_wrel"] and not r["ti"]["wrel"]
    pa["a_b_subtracted"] = dict(all=rate(res, IS_B, sub), raw_relaxed=rate(res, lambda r: IS_B(r) and r["raw_wrel"], sub),
                                geometry_relaxes=rate(res, lambda r: IS_B(r) and r["geom_any"], sub),
                                geometry_does_not=rate(res, lambda r: IS_B(r) and not r["geom_any"], sub),
                                **{f"class_{c}": rate(res, lambda r, c=c: IS_B(r) and r["cls"] == c, sub) for c in ("lightness", "chromatic", "nan")})
    geo_only = lambda cell: (lambda r: r["comb"][cell] and r["comb"]["src_rel" if cell == "wrel" else "src_long"] == "geom")
    pa["b_i_m_geometry_only"] = {cell: dict(all=rate(res, IS_M, geo_only(cell)),
                                            **{f"class_{c}": rate(res, lambda r, c=c: IS_M(r) and r["cls"] == c, geo_only(cell)) for c in ("lightness", "chromatic", "nan")})
                                 for cell in ("wrel", "wrel_long")}
    pa["b_ii_i_geometry_only"] = rate(res, IS_I, geo_only("wrel"))
    pa["b_ii_b_geometry_only"] = rate(res, IS_B, geo_only("wrel"))
    pa["b_iii_gated"] = dict(recall_pf=rate(res, IB, lambda r: r["gate"]["wrel"]), conf_long_pf=rate(res, IS_M, lambda r: r["gate"]["wrel_long"]),
                             recall_cont=cont(res, IB, lambda r: r["gate"]["relax"]), conf_long_cont=cont(res, IS_M, lambda r: r["gate"]["relax_long"]),
                             d_recall_pf=paired(res, IB, lambda r: r["gate"]["wrel"], lambda r: r["comb"]["wrel"]),
                             d_conf_long_pf=paired(res, IS_M, lambda r: r["gate"]["wrel_long"], lambda r: r["comb"]["wrel_long"]))
    S["partH"] = pa
    # --- candidate ceilings
    c = {}
    notrel = lambda r, b_="comb": not r[b_]["wrel"]
    cnt = lambda r, b_="comb": r[b_]["wrel_long"]
    def ceil_w(sel_ib=None, sel_m=None, risk_m=None):
        out = {}
        for basis in ("comb", "ti"):
            o = {}
            if sel_ib:
                o["recall"] = rate(res, IB, lambda r, b_=basis: sel_ib(r, b_) and notrel(r, b_))
            if sel_m:
                o["conf_long"] = rate(res, IS_M, lambda r, b_=basis: sel_m(r, b_) and cnt(r, b_))
            if risk_m:
                o["conf_risk"] = rate(res, IS_M, lambda r, b_=basis: risk_m(r, b_) and not cnt(r, b_))
            out["final_w" if basis == "comb" else "illum_term"] = o
        return out
    gate_rm = lambda r, b_: b_ == "comb" and r["comb"]["wrel_long"] and r["comb"]["src_long"] == "geom" and r.get("ev_comp") in ("raw_step", "none")
    gate_cost = lambda r, b_: b_ == "comb" and r["comb"]["wrel"] and r["comb"]["src_rel"] == "geom" and r.get("ev_comp") in ("raw_step", "none")
    c["step5_b_edge_policy"] = dict(weight=ceil_w(sel_ib=lambda r, b_: IS_B(r)),
                                    region=dict(false_merge=rate(res, MB, lambda r: IS_B(r) and r["fm"])))
    c["step6_gate_depth_option"] = dict(
        weight=dict(final_w=dict(conf_long=rate(res, IS_M, lambda r: gate_rm(r, "comb")),
                                 recall_cost=rate(res, IB, lambda r: gate_cost(r, "comb"))),
                    illum_term="n/a: the gate acts on the geometry term only",
                    simulation=dict(d_recall_pf=pa["b_iii_gated"]["d_recall_pf"], d_conf_long_pf=pa["b_iii_gated"]["d_conf_long_pf"])),
        region=dict(false_merge=rate(res, MB, lambda r: r["fm"] and r["occl_cross"]),
                    i_split_cost=rate(res, IS_I, lambda r: (not r["isplit"]) and r["occl_cross"])))
    c["step7_continuation_override"] = dict(weight=ceil_w(sel_ib=lambda r, b_: r["unres_zone"], risk_m=lambda r, b_: r["unres_zone"]),
                                            region="none (acts on w only)")
    c["step8_linking_pass2_anchor"] = dict(weight=dict(note="pass-2 adjudication of unresolved nodes: the step-7 sets (overlapping)"),
                                           region=dict(i_split=rate(res, IS_I, lambda r: r["isplit"]),
                                                       false_merge_lightness_m=rate(res, MB, lambda r: IS_M(r) and r["fm"] and r["cls"] == "lightness")))
    th = {}
    for q, tq in list(qs.items()) + [("all_T", -1.0)]:
        sel = lambda r, tq=tq: r["cls"] == "lightness" and r["theta"] > tq
        th[f"q{q:.2f}" if q != "all_T" else "bound_all_T"] = dict(
            weight=ceil_w(sel_m=lambda r, b_, sel=sel: sel(r)),
            recall_cost={"final_w": rate(res, IB, lambda r, tq=tq: r["comb"]["wrel"] and r["theta"] > tq) if q != "all_T" else None},
            region=dict(false_merge=rate(res, MB, lambda r, sel=sel: r["fm"] and sel(r))))
    c["theta_p_mat_resolver"] = th
    c["working_default_minus_piece_drop"] = dict(
        weight=dict(final_w={k: att["w"]["piece_drop leave-one-out"][k] for k in ("recall", "conf_long")},
                    illum_term={k: att["ti"]["piece_drop leave-one-out"][k] for k in ("recall", "conf_long")},
                    note="the values are piece_drop's leave-one-out; removing it changes recall and confusion_long by minus these"),
        region=dict(d_false_merge=paired(res, MB, lambda r: r["fm_pd"], lambda r: r["fm"]),
                    d_i_split=paired(res, IS_I, lambda r: not r["fm_pd"], lambda r: r["isplit"])))
    S["candidates"] = c
    return S


def glossy_metal(res42):
    """partH (c), the 42."""
    G = [R for R in res42 if R["set"] in SRC.GLOSSY_SETS]
    def num(R_, den, f):
        return sum(r["w4"] for R in R_ for r in R["recs"] if den(r) and f(r))
    out = {}
    for basis in ("comb", "ti"):
        tot = num(res42, IS_M, lambda r, b_=basis: r[b_]["wrel_long"])
        out[f"conf_long_share_glossy_{basis}"] = num(G, IS_M, lambda r, b_=basis: r[b_]["wrel_long"]) / tot if tot else float("nan")
        totr = num(res42, IB, lambda r, b_=basis: not r[b_]["wrel"])
        out[f"recall_failure_share_glossy_{basis}"] = num(G, IB, lambda r, b_=basis: not r[b_]["wrel"]) / totr if totr else float("nan")
    out["glossy_images"] = len(G)
    out["glossy_pair_weight_share"] = num(G, lambda r: True, lambda r: True) / num(res42, lambda r: True, lambda r: True)
    # bare metal / glass pairs
    marks = {}
    for f in (SRC.IE / "glossy_dev" / "strata" / "bare_metal.json", SRC.IE / "glossy_dev" / "strata" / "glass_side.json",
              SRC.IE / "glossy_confirm" / "strata" / "bare_metal.json", SRC.IE / "glossy_confirm" / "strata" / "glass_side.json"):
        d = json.loads(f.read_text())
        for p in d.get("pairs", []):
            if isinstance(p, dict) and "image" in p:
                marks[(p["image"], str(p["t"]))] = f"strata:{d['stratum']}"
    key = json.loads((SRC.IE_OUT / "precision_char" / "key.json").read_text())["key"]
    rev = json.loads((SRC.IE_OUT / "precision_char" / "review" / "exports" / "precision_review_dev_2026-11-24T19-05-40.json").read_text())["rec"]
    for rid, v in rev.items():
        if v.get("metal_glass") == "yes" and rid in key:
            marks.setdefault((key[rid]["image"], str(key[rid]["t"])), "review:metal_glass")
    allowed = {R["stem"] for R in res42}
    marks = {k: v for k, v in marks.items() if k[0] in allowed}
    hit = [(R["stem"], r) for R in res42 for r in R["recs"] if (R["stem"], r["t"]) in marks]
    tot_m = num(res42, IS_M, lambda r: r["comb"]["wrel_long"])
    tot_f = num(res42, IB, lambda r: not r["comb"]["wrel"])
    out["metal_glass"] = dict(
        marked_total=len(marks), matched_v11_pairs=len(hit),
        by_source={s: sum(1 for (st, r) in hit if marks[(st, r["t"])] == s) for s in sorted(set(marks.values()))},
        by_type={t: sum(1 for _, r in hit if r["type"] == t) for t in ("i", "b", "m")},
        conf_long_share=sum(r["w4"] for _, r in hit if IS_M(r) and r["comb"]["wrel_long"]) / tot_m if tot_m else float("nan"),
        recall_failure_share=sum(r["w4"] for _, r in hit if IB(r) and not r["comb"]["wrel"]) / tot_f if tot_f else float("nan"),
        m_conf_long_rate=(lambda m: sum(r["w4"] for _, r in m if r["comb"]["wrel_long"]) / sum(r["w4"] for _, r in m) if m else float("nan"))([x for x in hit if IS_M(x[1])]))
    return out


def theta_check(res42):
    with open(PAIRS_CSV, newline="") as f:
        rows, _ = SRC.admit_rows(csv.DictReader(f))
    ref = {(r["image"], r["t"]): float(r["theta"]) for r in rows if r.get("theta") not in (None, "", "nan")}
    n = eq = 0
    md = 0.0
    for R in res42:
        for r in R["recs"]:
            k = (R["stem"], r["t"])
            if k in ref and r["type"] in ("i", "b", "m"):
                n += 1
                d = abs(r["theta"] - ref[k])
                eq += d == 0.0
                md = max(md, d)
    return dict(n=n, equal=eq, max_abs_diff=md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    L = json.loads(LABELS.read_text())
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    r42 = [R for R in res if R["set"] != SRC.FRESH_SET]
    r38 = [R for R in res if R["set"] == SRC.FRESH_SET]
    meta = dict(labels_sha256=file_sha256(LABELS), bundles=str(RB.relative_to(SRC.CODEBASE)))
    S = {"the 42": summarize(r42, meta), "the 38": summarize(r38, meta)}
    S["the 42"]["partH"]["c_glossy"] = glossy_metal(r42)
    S["the 38"]["partH"]["c_glossy"] = "n/a: the 38 hold no glossy-pool image"
    S["theta_check_42"] = theta_check(r42)
    P4b = json.loads((SRC.OUT / "phase4b" / "report.json").read_text())["summary"]["baseline"]
    S["baseline_check"] = {nm: {f: S[nm]["baseline"][f]["w"]["value"] == P4b[nm]["combined"][f]["w"]["value"] for f in S[nm]["baseline"]}
                           for nm in ("the 42", "the 38")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps(res, default=float))
    txt = json.dumps(dict(summary=S, meta=meta), indent=1, default=float)
    (OUT / "sizing.json").write_text(txt)
    print(json.dumps(dict(baseline_check=S["baseline_check"], theta_check=S["theta_check_42"],
                          sizing_sha256=hashlib.sha256(txt.encode()).hexdigest()), indent=1))


if __name__ == "__main__":
    main()
