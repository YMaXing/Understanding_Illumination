#!/usr/bin/env python3
"""Report-only iteration screens (owner, 2026-12-14; not registered; no solves): readouts for items 1 and 2a-2d from
iter_geo.py, iter_sam_prep.py + SAM 2.1, and iter_pairs.py. Train 60 for screens, acharya_mrudula_039 (val) as a
diagnostic, the val pairs for 2d only; never test.

    illumination_edge/run.sh iter_report.py [geo|sam|lchk|rshadow|isd|all]

Graded outcomes: pipeline_study/eval/stage1_rerank60 rows (train; a_cfg3.snapshot20k and c_disc_conf.g_none.r_frozen)
and eval/stage6 rows (039; cfg3.batch20k and c), eligible and failing at tau* 0.30.
Rates and bootstrap as contour-on-d: rates over all train pairs of the type, image bootstrap 2000 (rng 0), 95% CI.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import json
import sys

import numpy as np

import contour_on_d as X
import iter_common as IC

OUT = X.OUT / "iter"
ROWS = {"train": IC.SHARED / "eval" / "stage1_rerank60" / "rows.json", "dev": IC.SHARED / "eval" / "stage6" / "rows.json"}
RUN = {"train": {"cfg3": "a_cfg3.snapshot20k", "c": "c_disc_conf.g_none.r_frozen"},
       "dev": {"cfg3": "cfg3.batch20k", "c": "c_disc_conf.g_none.r_frozen"}}
SIZING = PP.legacy("codebase") / "edge_pipeline" / "outputs" / "sizing" / "records.json"
R7 = X.OUT / "round7" / "rows.json"
DEV = IC.DEV
RHO = 0.5


def graded():
    """{arm: {(stem, id): (kind, eligible, failing)}} for train 60 + 039."""
    out = {a: {} for a in IC.ARMS}
    for sc, f in ROWS.items():
        d = json.loads(f.read_text())
        for arm, run in RUN[sc].items():
            for s, rr in d[run].items():
                if (sc == "dev") != (s == DEV):
                    continue
                for q in rr:
                    out[arm][(s, q["id"])] = (q["kind"], bool(q["el0.30"]), bool(q["el0.30"] and q["fail0.30"]))
    return out


def lightness():
    return {(s["stem"], "t=" + q["t"]) for s in json.loads(SIZING.read_text()) for q in s["recs"]
            if q["type"] in ("m", "b") and q["cls"] == "lightness"}


def boot_ci(stems, img, f):
    W = X.boot(sorted(stems), img)
    v = f(np.ones(len(img)))
    b = f(W)
    return float(v), X.ci(b)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def ang(a, b, unsigned=False):
    c = float(np.clip(np.dot(unit(a), unit(b)), -1, 1))
    if unsigned:
        c = abs(c)
    return float(np.degrees(np.arccos(c)))


# ---------------------------------------------------------------- item 1
def geo():
    P = json.loads((OUT / "geo" / "pairs.json").read_text())
    M = json.loads((OUT / "geo" / "images.json").read_text())
    gr = graded()
    tr = IC.stems()
    res = dict(images={k: sum(M[s][k] for s in tr) for k in ("groups", "boundaries", "depth_boundaries", "fold_boundaries",
                                                             "n_depth_strict", "n_depth_lenient", "n_any_strict", "n_any_lenient")},
               same_groups_cfg3_c=all(M[s]["same_groups_c"] for s in M), dev=M[DEV])
    names = ("depth_strict", "depth_lenient", "any_strict", "any_lenient")
    for arm in IC.ARMS:
        blk = {}
        for scope, ss in (("train", tr), ("dev", [DEV])):
            c = {}
            for s in ss:
                for p in P[s]:
                    k = gr[arm].get((s, p["id"]))
                    if k is None or k[0] != "d_R":
                        continue
                    tag = "fail" if k[2] else ("pass" if k[1] else "inel")
                    c[f"{tag}_n"] = c.get(f"{tag}_n", 0) + 1
                    c[f"{tag}_diff_groups"] = c.get(f"{tag}_diff_groups", 0) + (not p["same"])
                    c[f"{tag}_cross_depth_boundary"] = c.get(f"{tag}_cross_depth_boundary", 0) + ((not p["same"]) and p["cross_depth_any"])
                    for nm in names:
                        c[f"{tag}_cross_{nm}"] = c.get(f"{tag}_cross_{nm}", 0) + p[f"cross_{nm}"]
                        c[f"{tag}_fixed_{nm}"] = c.get(f"{tag}_fixed_{nm}", 0) + p[f"joined_{nm}"]
            blk[scope] = c
        res[f"long_range_{arm}"] = blk
    # sensitivity (information): depth share >= 0.5 with looser material / colour conditions, union-find recomputed
    import iter_geo as GEO
    Bd = json.loads((OUT / "geo" / "boundaries.json").read_text())
    sens = {}
    for mt in (0.0, 0.1, 0.25, 0.5, 1.0):
        for ct in (2.0, 4.0, float("inf")):
            key = f"mat{mt}_col{ct}"
            cnt = {"m_joined": 0, "i_joined": 0, **{f"{a}_fail_dR_fixed": 0 for a in IC.ARMS}, **{f"{a}_pass_dR_joined": 0 for a in IC.ARMS}, "boundaries": 0}
            for s in tr:
                uf = GEO.UF()
                for e, q in Bd[s].items():
                    if q["depth"] >= 0.5 and q["mat"] <= mt and q["dist"] <= ct:
                        u, v = map(int, e.split("-"))
                        uf.u(u, v)
                        cnt["boundaries"] += 1
                for p in P[s]:
                    j = p["ga"] != p["gb"] and uf.f(p["ga"]) == uf.f(p["gb"])
                    if p["type"] in ("m", "i"):
                        cnt[f"{p['type']}_joined"] += j
                    for a in IC.ARMS:
                        k = gr[a].get((s, p["id"]))
                        if k and k[0] == "d_R":
                            if k[2]:
                                cnt[f"{a}_fail_dR_fixed"] += j
                            elif k[1]:
                                cnt[f"{a}_pass_dR_joined"] += j
            sens[key] = cnt
    res["sensitivity_depth_only"] = sens
    for scope, ss in (("train", tr), ("dev", [DEV])):
        c = {}
        for s in ss:
            for p in P[s]:
                t = p["type"]
                c[f"{t}_n"] = c.get(f"{t}_n", 0) + 1
                c[f"{t}_diff_groups"] = c.get(f"{t}_diff_groups", 0) + (not p["same"])
                for nm in names:
                    c[f"{t}_joined_{nm}"] = c.get(f"{t}_joined_{nm}", 0) + p[f"joined_{nm}"]
        res[f"all_pairs_{scope}"] = c
    return res


# ---------------------------------------------------------------- pairs
def load_pairs(stems):
    out = {}
    for s in stems:
        out[s] = json.loads((OUT / "pairs" / f"{s}.json").read_text())
    return out


def lvl(v):
    return float(np.mean(v))


def level_control(r, rel, isel, k):
    """w^p level control losing exactly k relaxed i pairs in expectation: relaxed pairs below the k-th relaxed-i level
    are un-relaxed; at a tied level (the w floor makes r = 0.95 common) each tied pair is un-relaxed with the share that
    makes the expected i loss exactly k (random tie-breaking, in expectation). Returns (info, float share per pair)."""
    ctrl = np.zeros(len(r))
    if k <= 0:
        return dict(k=0), ctrl
    v = np.sort(r[isel & rel])
    t = v[k - 1]
    below = rel & (r < t)
    tie = rel & (r == t)
    nb, nt = int((below & isel).sum()), int((tie & isel).sum())
    f = (k - nb) / nt
    ctrl[below] = 1.0
    ctrl[tie] = f
    tau = t if f < 1 else (0.5 * (t + v[k]) if k < len(v) else 1.0)
    return dict(k=int(k), level=float(t), tie_i=nt, tie_share=float(f), p=float(np.log(0.5) / np.log(1.0 - min(tau, 1 - 1e-12)))), ctrl


def lchk():
    """2b: L checks on relaxed i / m pairs, train 60, per arm; w^p level control matched on lost i."""
    tr = IC.stems()
    D = load_pairs(tr + [DEV])
    gr = graded()
    res = {}
    for arm in IC.ARMS:
        rows = []
        for s in tr + [DEV]:
            A = D[s]["arms"][arm]
            nz = np.load(OUT / "pairs" / f"{s}_nodes.npz")
            dl = nz[f"{arm}/dl"]
            rng = {k: (np.percentile(dl, k[0]), np.percentile(dl, k[1])) if len(dl) >= 20 else None for k in ((5, 95), (10, 90), (25, 75))}
            for p in A["pairs"]:
                if p["type"] not in ("i", "m") or p["LA"] is None or p["LB"] is None:
                    continue
                la, lb = lvl(p["LA"]), lvl(p["LB"])
                bright, step = max(la, lb), abs(la - lb)
                g_ = gr[arm].get((s, p["id"]), ("", False, False))
                q = dict(image=s, id=p["id"], type=p["type"], r=p["r"], bright=bright, step=step, fail=g_[2],
                         **{f"lit{k}": bright - A["pct"][k] for k in ("90", "95", "99")})
                for k, v in rng.items():
                    q[f"out{k[0]}_{k[1]}"] = None if v is None else bool(step < v[0] or step > v[1])
                    q[f"hi{k[0]}_{k[1]}"] = None if v is None else bool(step > v[1])
                    q[f"lo{k[0]}_{k[1]}"] = None if v is None else bool(step < v[0])
                rows.append(q)
        flags = {f"lit_P{k}_d{d}": (lambda q, k=k, d=d: q[f"lit{k}"] > d) for k in ("90", "95", "99") for d in (0.0, 0.25)}
        for k in ("5_95", "10_90", "25_75"):
            flags[f"ratio_out_{k}"] = lambda q, k=k: bool(q[f"out{k}"])
            flags[f"ratio_hi_{k}"] = lambda q, k=k: bool(q[f"hi{k}"])
            flags[f"ratio_lo_{k}"] = lambda q, k=k: bool(q[f"lo{k}"])
        tr_rows = [q for q in rows if q["image"] != DEV]
        dv_rows = [q for q in rows if q["image"] == DEV]
        img = np.array([q["image"] for q in tr_rows])
        typ = np.array([q["type"] for q in tr_rows])
        r = np.array([q["r"] for q in tr_rows])
        rel = r >= RHO
        isel, msel = typ == "i", typ == "m"
        fail = np.array([q["fail"] for q in tr_rows], bool)
        mf = msel & fail
        out = dict(relaxed_m_failing=int((mf & rel).sum()), relaxed_i_failing=int((isel & fail & rel).sum()), n_i=int(isel.sum()), n_m=int(msel.sum()), relaxed_i=int((isel & rel).sum()), relaxed_m=int((msel & rel).sum()), settings={})
        dfail = {q["id"] for q in dv_rows if gr[arm].get((DEV, q["id"]), ("", 0, 0))[2] and q["type"] == "m"}
        for nm, fl in flags.items():
            F = np.array([fl(q) for q in tr_rows], bool) & rel
            k_i = int((F & isel).sum())
            pc, ctrl = level_control(r, rel, isel, k_i)

            def f(w, F=F, ctrl=ctrl):
                ca, la = X.rate(F & msel, msel, w), X.rate(F & isel, isel, w)
                cc, lc = X.rate(ctrl * msel, msel, w), X.rate(ctrl * isel, isel, w)
                cf, cfc = X.rate(F & mf, msel, w), X.rate(ctrl * mf, msel, w)
                return np.stack([ca - la, (ca - la) - (cc - lc), ca - cc, cf - la, (cf - la) - (cfc - lc), cf - cfc])
            W = X.boot(sorted(set(img)), img)
            pv, bv = f(np.ones(len(img))), f(W)
            fd = [q for q in dv_rows if q["r"] >= RHO and fl(q)]
            out["settings"][nm] = dict(
                flagged_m=int((F & msel).sum()), flagged_i=int((F & isel).sum()),
                share_relaxed_m=float((F & msel).sum() / max((msel & rel).sum(), 1)),
                share_relaxed_i=float((F & isel).sum() / max((isel & rel).sum(), 1)),
                net=dict(v=float(pv[0]), ci=X.ci(bv[0])), control=pc, control_m=float((ctrl * msel).sum()), control_i=float((ctrl * isel).sum()),
                arm_minus_control_m=float((F & msel).sum() - (ctrl * msel).sum()),
                arm_minus_control_net=dict(v=float(pv[1]), ci=X.ci(bv[1])),
                flagged_m_failing=int((F & mf).sum()), flagged_i_failing=int((F & isel & fail).sum()),
                per_image={s_: [int((F & mf & (img == s_)).sum()), int((F & isel & (img == s_)).sum())] for s_ in sorted(set(img))
                           if (F & (mf | isel) & (img == s_)).any()},
                control_m_failing=float((ctrl * mf).sum()), arm_minus_control_m_failing=float((F & mf).sum() - (ctrl * mf).sum()),
                net_failing=dict(v=float(pv[3]), ci=X.ci(bv[3])), arm_minus_control_net_failing=dict(v=float(pv[4]), ci=X.ci(bv[4])),
                dev039=dict(failing_m_flagged=sum(1 for q in fd if q["id"] in dfail), failing_m=len(dfail),
                            relaxed_i_flagged=sum(1 for q in fd if q["type"] == "i"),
                            relaxed_i=sum(1 for q in dv_rows if q["type"] == "i" and q["r"] >= RHO)))
        # distributions (information)
        for t in ("i", "m"):
            sel = (typ == t) & rel
            out[f"relaxed_{t}_quantiles"] = {k: np.percentile([q[k] for q, s_ in zip(tr_rows, sel) if s_], [10, 25, 50, 75, 90]).tolist()
                                             for k in ("lit95", "lit99", "step")}
        res[arm] = out
    return res


def rshadow():
    """2c: steps left in the solved R that follow the ISD within one frozen group, at the pair ends."""
    tr = IC.stems()
    D = load_pairs(tr + [DEV])
    gr = graded()
    res = {}
    TH, SS = (10, 15, 20, 30), (0.1, 0.2, 0.3)
    for arm in IC.ARMS:
        rows = []
        for s in tr + [DEV]:
            for p in D[s]["arms"][arm]["pairs"]:
                if p["type"] not in ("i", "m") or None in (p["RA"], p["RB"], p["nA"], p["nB"]):
                    continue
                k = gr[arm].get((s, p["id"]))
                if k is None:
                    continue
                dR = np.array(p["RA"]) - np.array(p["RB"])
                n = unit(np.array(p["nA"]) + np.array(p["nB"]))
                rows.append(dict(image=s, type=p["type"], fail=k[2], el=k[1], same=p["ga"] == p["gb"], mag=float(np.linalg.norm(dR)),
                                 ang=ang(dR, n, unsigned=True), relaxed=p["r"] >= RHO))
        trr = [q for q in rows if q["image"] != DEV]
        dvr = [q for q in rows if q["image"] == DEV]
        img = np.array([q["image"] for q in trr])
        pop = dict(i_fail=np.array([q["type"] == "i" and q["fail"] for q in trr]),
                   i_pass=np.array([q["type"] == "i" and q["el"] and not q["fail"] for q in trr]),
                   m_all=np.array([q["type"] == "m" for q in trr]),
                   m_fail=np.array([q["type"] == "m" and q["fail"] for q in trr]),
                   m_pass=np.array([q["type"] == "m" and q["el"] and not q["fail"] for q in trr]))
        same = np.array([q["same"] for q in trr])
        isel_ = np.array([q["type"] == "i" for q in trr])
        msel_ = np.array([q["type"] == "m" for q in trr])
        out = dict(n={k: int(v.sum()) for k, v in pop.items()}, single_group_share={k: float(same[v].mean()) for k, v in pop.items()}, settings={})
        for region in (True, False):
            for th in TH:
                for sm in SS:
                    F = np.array([(q["ang"] <= th) and (q["mag"] >= sm) and (q["same"] or not region) for q in trr])

                    N = F.sum() / len(F)                      # random control: the same share of i and m pairs flagged

                    def f(w, F=F, N=N):
                        ci_, mp_ = X.rate(F & pop["i_fail"], isel_, w), X.rate(F & pop["m_pass"], msel_, w)
                        rc = N * (X.rate(pop["i_fail"], isel_, w) - X.rate(pop["m_pass"], msel_, w))
                        return np.stack([X.rate(F & pop["i_fail"], pop["i_fail"], w), X.rate(F & pop["m_all"], pop["m_all"], w),
                                         ci_ - mp_, (ci_ - mp_) - rc])
                    W = X.boot(sorted(set(img)), img)
                    pv, bv = f(np.ones(len(img))), f(W)
                    Fd = [q for q in dvr if (q["ang"] <= th) and (q["mag"] >= sm) and (q["same"] or not region)]
                    out["settings"][f"{'region' if region else 'noregion'}_a{th}_s{sm}"] = dict(
                        recall_i_fail=dict(v=float(pv[0]), ci=X.ci(bv[0]), k=int((F & pop["i_fail"]).sum())),
                        false_hit_m=dict(v=float(pv[1]), ci=X.ci(bv[1]), k=int((F & pop["m_all"]).sum())),
                        hit_m_fail=int((F & pop["m_fail"]).sum()), hit_i_pass=int((F & pop["i_pass"]).sum()),
                        hit_m_pass=int((F & pop["m_pass"]).sum()), flagged=int(F.sum()),
                        net=dict(v=float(pv[2]), ci=X.ci(bv[2])), net_minus_random=dict(v=float(pv[3]), ci=X.ci(bv[3])),
                        dev039=dict(i_fail_hit=sum(1 for q in Fd if q["type"] == "i" and q["fail"]), i_fail=sum(1 for q in dvr if q["type"] == "i" and q["fail"]),
                                    m_hit=sum(1 for q in Fd if q["type"] == "m"), m=sum(1 for q in dvr if q["type"] == "m")))
        out["angle_quantiles"] = {k: np.percentile([q["ang"] for q, s_ in zip(trr, v) if s_], [10, 25, 50, 75, 90]).tolist() for k, v in pop.items()}
        out["mag_quantiles"] = {k: np.percentile([q["mag"] for q, s_ in zip(trr, v) if s_], [10, 25, 50, 75, 90]).tolist() for k, v in pop.items()}
        res[arm] = out
    return res


def isd():
    """2d: local ISD from confident L steps vs the stored ISD, at val pairs and on 084's blue paint (owner: val pairs).
    Local ISD at a pair: unit(mean of the unit lit-minus-dark log-I steps of the arm's confident L-step nodes within
    25 px of the pair midpoint), >= 5 nodes. Stored ISD: unit(n_A + n_B). Pair direction (shadow pairs): lI_A - lI_B, angles
    unsigned (the lit end is not always A)."""
    import iter_geo as GEO
    st = IC.split_table()
    val = sorted(s for s, r in st.items() if r["split"] == "val")
    D = load_pairs(val)
    RAD, KMIN = 25.0, 5
    res = {}
    for arm in IC.ARMS:
        recs = []
        node084 = None
        for s in val:
            nz = np.load(OUT / "pairs" / f"{s}_nodes.npz")
            r, c, dI, n, blue = (nz[f"{arm}/{k}"] for k in ("r", "c", "dI", "n", "blue"))
            u = dI / np.maximum(np.linalg.norm(dI, axis=1, keepdims=True), 1e-12)
            nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            a_n = np.degrees(np.arccos(np.clip((u * nn).sum(1), -1, 1)))
            if s == "taiwei_cui_084":
                node084 = {k: dict(n=int(m.sum()), median=float(np.median(a_n[m])) if m.any() else None,
                                   q25_75=np.percentile(a_n[m], [25, 75]).tolist() if m.any() else None)
                           for k, m in (("blue_paint", blue), ("other", ~blue))}
            geo = {p["id"]: p for p in GEO.annotations(s)}
            for p in D[s]["arms"][arm]["pairs"]:
                if p["type"] not in ("i", "m") or None in (p["IA"], p["IB"], p["nA"], p["nB"]):
                    continue
                g = geo[p["id"]]
                mx, my = 0.5 * (g["A"]["x"] + g["B"]["x"]), 0.5 * (g["A"]["y"] + g["B"]["y"])
                near = np.hypot(r - my, c - mx) <= RAD
                stored = unit(np.array(p["nA"]) + np.array(p["nB"]))
                q = dict(image=s, id=p["id"], type=p["type"], k=int(near.sum()), blue=bool(p["blueA"] and p["blueB"]))
                if near.sum() >= KMIN:
                    loc = unit(u[near].mean(0))
                    q["a_local_stored"] = ang(loc, stored)
                    q["a_nodes_stored_median"] = float(np.median(a_n[near]))
                if p["type"] == "i":
                    pd = np.array(p["IA"]) - np.array(p["IB"])
                    q["a_pair_stored"] = ang(pd, stored, unsigned=True)
                    if "a_local_stored" in q:
                        q["a_pair_local"] = ang(pd, loc, unsigned=True)
                recs.append(q)

        def summ(rr):
            out = dict(n=len(rr), with_local=sum("a_local_stored" in q for q in rr))
            for k in ("a_local_stored", "a_pair_stored", "a_pair_local"):
                v = [q[k] for q in rr if k in q]
                out[k] = dict(n=len(v), median=float(np.median(v)), q25_75=np.percentile(v, [25, 75]).tolist()) if v else None
            both = [q for q in rr if "a_pair_local" in q]
            if both:
                out["local_closer_to_pair"] = dict(n=len(both), share=float(np.mean([q["a_pair_local"] < q["a_pair_stored"] for q in both])),
                                                   median_gain_deg=float(np.median([q["a_pair_stored"] - q["a_pair_local"] for q in both])))
            return out
        P = dict(val_i=lambda q: q["type"] == "i", val_i_not084=lambda q: q["type"] == "i" and q["image"] != "taiwei_cui_084",
                 i_084_blue=lambda q: q["type"] == "i" and q["image"] == "taiwei_cui_084" and q["blue"],
                 i_084_other=lambda q: q["type"] == "i" and q["image"] == "taiwei_cui_084" and not q["blue"],
                 val_m=lambda q: q["type"] == "m", m_084_blue=lambda q: q["type"] == "m" and q["image"] == "taiwei_cui_084" and q["blue"])
        res[arm] = dict(populations={k: summ([q for q in recs if f(q)]) for k, f in P.items()}, nodes084=node084,
                        per_image_i={s: summ([q for q in recs if q["image"] == s and q["type"] == "i"]) for s in val})
    return res


def sam():
    """2a: SAM 2.1 base-plus on the tone-mapped solved R (phase8i_sam settings, CPU); an end's label = the majority SAM
    label in its patch (contour_on_d.patch_label, round 7's rule); split / separated = the ends' labels differ. Beside it:
    round 7's flag on the image (rows diff.bplus) for the same pairs."""
    import iter_geo as GEO
    tr = IC.stems()
    gr = graded()
    light = lightness()
    r7 = {(q["image"], q["id"]): q for q in json.loads(R7.read_text())}
    res = {}
    for arm in IC.ARMS:
        md = OUT / "sam_r" / arm / "masks"
        have = [s for s in tr if (md / f"{s}.npz").exists()]
        rows = []
        for s in have + ([DEV] if (md / f"{DEV}.npz").exists() else []):
            lab = np.load(md / f"{s}.npz")["label"]
            for p in GEO.annotations(s):
                if p["type"] not in ("i", "m"):
                    continue
                A = (int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
                B = (int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
                k = gr[arm].get((s, p["id"]), ("", False, False))
                q7 = r7.get((s, p["id"]))
                rows.append(dict(image=s, type=p["type"], fail=k[2], el=k[1], light=(s, p["id"]) in light,
                                 c_relaxed=None if q7 is None else q7["d"] >= 0.5, img=None if q7 is None else bool(q7["diff"]["bplus"]),
                                 R=X.patch_label(lab, *A) != X.patch_label(lab, *B)))
        cfail = {k_ for k_, v in gr["c"].items() if v[0] == "m" and v[2]}
        P = dict(i_all=lambda q: q["type"] == "i", i_c_relaxed=lambda q: q["type"] == "i" and q["c_relaxed"],
                 i_fail=lambda q: q["type"] == "i" and q["fail"], i_pass=lambda q: q["type"] == "i" and q["el"] and not q["fail"],
                 m_all=lambda q: q["type"] == "m", m_fail=lambda q: q["type"] == "m" and q["fail"],
                 m_fail_lightness=lambda q: q["type"] == "m" and q["fail"] and q["light"])
        trr = [q for q in rows if q["image"] != DEV]
        out = dict(images=len(have), populations={})
        for nm, f in P.items():
            rr = [q for q in trr if f(q)]
            ri = [q for q in rr if q["img"] is not None]
            out["populations"][nm] = dict(n=len(rr), R=float(np.mean([q["R"] for q in rr])) if rr else None,
                                          image=float(np.mean([q["img"] for q in ri])) if ri else None, n_image=len(ri),
                                          both=sum(q["R"] and q["img"] for q in ri), R_only=sum(q["R"] and not q["img"] for q in ri),
                                          image_only=sum(q["img"] and not q["R"] for q in ri))
        dv = [q for q in rows if q["image"] == DEV]
        out["dev039"] = dict(failing_m=sum(q["type"] == "m" and q["fail"] for q in dv), failing_m_sep_R=sum(q["type"] == "m" and q["fail"] and q["R"] for q in dv),
                             failing_m_sep_image=sum(q["type"] == "m" and q["fail"] and bool(q["img"]) for q in dv),
                             i=sum(q["type"] == "i" for q in dv), i_split_R=sum(q["type"] == "i" and q["R"] for q in dv),
                             i_split_image=sum(q["type"] == "i" and bool(q["img"]) for q in dv))
        res[arm] = out
    return res


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if what in ("geo", "all"):
        out["geo"] = geo()
    if what in ("lchk", "all"):
        out["lchk"] = lchk()
    if what in ("rshadow", "all"):
        out["rshadow"] = rshadow()
    if what in ("sam", "all"):
        out["sam"] = sam()
    if what in ("isd", "all"):
        out["isd"] = isd()
    (OUT / f"report_{what}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
