#!/usr/bin/env python3
"""Iterative linking, CPU part (METRICS.md "Iterative linking, CPU part"; ANALYSIS ONLY; TRAIN ONLY). Grader env:

    training/grade.sh tools/iter_link.py prep        # per image: region levels, patch medians (first pass), adjacency
    training/grade.sh tools/iter_link.py step2       # gate distributions (incl. the twelve solved variants' links)
    training/grade.sh tools/iter_link.py step3       # anchor-aware proxy validated on the 12
    training/grade.sh tools/iter_link.py step4 T...  # gated variants on the 60 (gate values t)
    training/grade.sh tools/iter_link.py write V V   # step 5 (only if step 3 validated)
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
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

OUT = CM.OUT / "iter_link"
RUN1 = RF.SHARED / "runs" / "d_soft_conf.g_none.r_frozen"
RV12 = RF.SHARED / "eval" / "regionvars12" / "rows.json"
VARS12 = ["v1_cand_c0.10_a200", "v1_cand_c0.08_a50", "v2_cand_c0.10_a200_g0.7", "v2_frozen_c0.10_a200_g0.7", "v3_frozen_tier2_c0.06_a200",
          "split_cand_far0.15", "split_cand_far0.20", "split_frozen_far0.15", "split_frozen_far0.20", "v4_frozen",
          "v2b_cand_c0.10_a200_g0.7", "v2b_cand_c0.15_a200_g0.7"]
BASE = {v: ("cand" if "_cand" in v else "frozen") for v in VARS12}
TAU = 0.30
Q = 0.95


def train_rows(path, runs):
    return RF.load_rows(path, runs)


def patch_median(X, valid, e):
    H, W = valid.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = valid[ys, xs]
    if not v.any():
        return None
    return np.median(X[ys, xs][v], 0)


def anchors(g, el, lR):
    """{group: (3,) inverted-CDF q-quantile of log R over the group's eligible pixels} (as loss.material)."""
    lab = g[el].ravel()
    vals = lR[el].reshape(-1, 3)
    out = {}
    order = np.argsort(lab, kind="stable")
    labs = lab[order]
    u, start, cnt = np.unique(labs, return_index=True, return_counts=True)
    for c in range(3):
        v = vals[order, c]
        for gi, s0, n in zip(u, start, cnt):
            k = max(int(np.ceil(np.round(Q * n * 1e9) / 1e9)) - 1, 0)
            out.setdefault(int(gi), np.zeros(3))[c] = np.partition(v[s0:s0 + n], k)[k]
    return out


def levels(s2, valid, y, M_):
    inner = M_.interior_mask(s2, 2) & valid
    lab, vals = s2[inner], y[inner]
    o = np.argsort(lab, kind="stable")
    u, st, n = np.unique(lab[o], return_index=True, return_counts=True)
    return {int(a): float(np.median(vals[o][s:s + k])) for a, s, k in zip(u, st, n)}


def image_inputs(s):
    M_ = RFM.ML()
    with np.load(RUN1 / s / f"{s}_optimum.npz") as z:
        lR = z["log_R"].astype(np.float64)
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    return M_, lR, np.log(np.maximum(img, 1.0)), valid


# ---------------------------------------------------------------- prep
def prep_one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_, lR, lI, valid = image_inputs(s)
    y = lR.mean(-1)
    S = RF.SHARED / "bundles"
    fr, ca = RFM.read(S / RF.MAPS["frozen"], s), RFM.read(S / RF.MAPS["cand"], s)
    lev = {"frozen": levels(fr["s2"], valid, y, M_), "cand": levels(ca["s2"], valid, y, M_)}
    adj = {"frozen": [list(k) for k in RFM.s2_adjacency(fr["s1"], fr["s2"], fr["rag"])], "cand": [list(k) for k in RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"])]}
    anc = anchors(fr["g"], fr["el"], lR)
    out = []
    for p in pairs:
        R_A, R_B = patch_median(lR, valid, p["A"]), patch_median(lR, valid, p["B"])
        I_A, I_B = patch_median(lI, valid, p["A"]), patch_median(lI, valid, p["B"])
        rec = dict(id=p["id"], cat=p["cat"])
        for b, m in (("frozen", fr), ("cand", ca)):
            rec[f"r_{b}"] = [RF.majority(m["s2"], m["el"], p["A"]), RF.majority(m["s2"], m["el"], p["B"])]
        rec["g_frozen"] = rec["r_frozen"]
        rec["R"] = None if R_A is None or R_B is None else [R_A.tolist(), R_B.tolist()]
        rec["I"] = None if I_A is None or I_B is None else [I_A.tolist(), I_B.tolist()]
        out.append(rec)
    return s, dict(levels={b: {str(k): v for k, v in L.items()} for b, L in lev.items()}, adj=adj,
                   anchors_frozen={str(k): v.tolist() for k, v in anc.items()}, pairs=out)


def all_pairs():
    """i, m, d_R pairs (pairs.json) and the different-material d pairs; per image."""
    by = defaultdict(list)
    for p in RF.load_pairs():
        by[p["image"]].append(dict(id=p["id"], A=p["A"], B=p["B"], cat=p["kind"]))
    for s in RF.train_stems():
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                by[s].append(dict(id=p["id"], A=p["A"], B=p["B"], cat="diffmat"))
    return by


def cmd_prep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    by = all_pairs()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(prep_one, sorted(by.items())))
    (OUT / "prep.json").write_text(json.dumps(res))
    print(len(res), "images")


def load_prep():
    return json.loads((OUT / "prep.json").read_text())


# ---------------------------------------------------------------- anchor-aware prediction
def predict_errors(prep, gmaps_fn, images, elig):
    """gmaps_fn(s) -> (g map, el) of the variant; returns per-pair predicted fail (τ 0.30) for i, m, d_R on eligible pairs.
    elig: {(s, id): kind} pairs eligible at τ*."""
    out = {}
    for s in images:
        P = prep[s]
        g, el, lR = gmaps_fn(s)
        anc_new = anchors(g, el, lR) if lR is not None else None
        anc_old = {int(k): np.array(v) for k, v in P["anchors_frozen"].items()}
        for p in P["pairs"]:
            k = elig.get((s, p["id"]))
            if k is None or p["R"] is None:
                continue
            R = [np.array(p["R"][0]), np.array(p["R"][1])]
            if anc_new is not None:
                for j, e in enumerate(("A", "B")):
                    g0 = p["g_frozen"][j]
                    g1 = p["gnew"][j] if "gnew" in p else None
                    if g0 is not None and g1 is not None and g0 in anc_old and g1 in anc_new:
                        R[j] = R[j] + (anc_new[g1] - anc_old[g0])
            dR = R[1] - R[0]
            if k == "m":
                dI = np.array(p["I"][1]) - np.array(p["I"][0])
                E = np.linalg.norm(dI - dR)
            else:
                E = np.linalg.norm(dR)
            out[(s, p["id"])] = (k, bool(E > TAU))
    return out


def rates(pred):
    er = {}
    for k in ("i", "m", "d_R"):
        v = [f for kk, f in pred.values() if kk == k]
        er[k] = 100 * np.mean(v) if v else np.nan
    return dict(ER_i=er["i"], ER_m=er["m"], split=(er["i"] + er["m"]) / 2, long_range=er["d_R"])


def assign_new(prep, s, g, el, ann):
    for p in prep[s]["pairs"]:
        a = ann[p["id"]]
        p["gnew"] = [RF.majority(g, el, a["A"]), RF.majority(g, el, a["B"])]


def ann_of(s, _cache={}):
    if s not in _cache:
        _cache[s] = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    return _cache[s]


def elig_pairs():
    return {(p["image"], p["id"]): p["kind"] for p in RF.load_pairs() if p["el030"] and p["kind"] in ("i", "m", "d_R")}


def screen12():
    return sorted(json.loads((CM.EDGE / "configs" / "pipeline_study" / "imagesets.json").read_text())["sets"]["screen12"])


# ---------------------------------------------------------------- step 3
def step3_one(job):
    s, = job
    prep = load_prep()
    M_, lR, lI, valid = image_inputs(s)
    S = RF.SHARED / "bundles"
    fr = RFM.read(S / RF.MAPS["frozen"], s)
    elig = elig_pairs()
    ann = ann_of(s)
    res = {}
    # frozen under the same model (anchors unchanged): gnew = g_frozen
    for p in prep[s]["pairs"]:
        p["gnew"] = p["g_frozen"]
    res["frozen"] = predict_errors({s: prep[s]}, lambda _: (fr["g"], fr["el"], lR), [s], elig)
    checks = {}
    for v in VARS12:
        b = CM.bundle_reader().read_bundle(S / f"d_soft_conf.g_none.r_{v}", s)
        r = b["region"]
        el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
        g = b["group_ids"].astype(np.int64)
        mine = np.load(RF.OUT / "group_maps" / v / f"{s}.npz")["group_ids"]
        checks[v] = bool(np.array_equal(g, mine))
        assign_new(prep, s, g, el, ann)
        res[v] = predict_errors({s: prep[s]}, lambda _: (g, el, lR), [s], elig)
        # simple relation for links / proxy
        res[f"rel|{v}"] = {p["id"]: [p["gnew"][0], p["gnew"][1]] for p in prep[s]["pairs"]}
    return s, dict(pred={k: {f"{kk[1]}": vv for kk, vv in d.items()} if not k.startswith("rel|") else d for k, d in res.items()}, checks=checks)


def cmd_step3(a):
    ims = screen12()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(step3_one, [(s,) for s in ims]))
    R = train_rows(RV12, ["d_soft_conf.g_none.r_frozen"] + [f"d_soft_conf.g_none.r_{v}" for v in VARS12])
    act = {}
    for run, rows in R.items():
        rr = [r for s in ims for r in rows[s]]
        er = lambda k: 100 * np.mean([r["fail0.30"] for r in rr if r["kind"] == k and r["el0.30"]])
        act[run] = dict(ER_i=er("i"), ER_m=er("m"), split=(er("i") + er("m")) / 2, long_range=er("d_R"))
    pr = {}
    for v in ["frozen"] + VARS12:
        allp = {}
        for s in ims:
            for pid, (k, f) in res[s]["pred"][v].items():
                allp[(s, pid)] = (k, f)
        pr[v] = rates(allp)
    # the simple group-relation proxy on the 12
    P, col, dpass, w, n = RR.load()
    P12 = [p for p in P if p["image"] in set(ims)]
    from collections import Counter
    n12 = Counter(p["kind"] for p in P12)
    w12 = {"i": 100 / (2 * n12["i"]), "m": 100 / (2 * n12["m"]), "d_R": 100 / n12["d_R"]}
    for p in P12:
        for v in VARS12:
            g = res[p["image"]]["pred"][f"rel|{v}"][p["id"]]
            p[f"rel_{v}"] = RF.relation(g[0], g[1])
    L = ["# Step 3: anchor-aware proxy vs the twelve variants' actual results on the 12 (train; arm d; τ 0.30)", "",
         f"Solved bundles' group_ids equal group_maps/: {all(all(r['checks'].values()) for r in res.values())}.", "",
         f"Frozen: predicted ER_m {pr['frozen']['ER_m']:.1f}, long-range {pr['frozen']['long_range']:.1f}, split {pr['frozen']['split']:.1f}; "
         f"actual ER_m {act['d_soft_conf.g_none.r_frozen']['ER_m']:.1f}, long-range {act['d_soft_conf.g_none.r_frozen']['long_range']:.1f}, split {act['d_soft_conf.g_none.r_frozen']['split']:.1f}.", "",
         "| variant | predicted ΔER_m | actual ΔER_m | predicted Δlong-range | actual Δlong-range | predicted Δsplit | actual Δsplit | simple proxy Δsplit / Δlong-range |",
         "|---|---|---|---|---|---|---|---|"]
    rows_ = []
    for v in VARS12:
        a_, f_ = act[f"d_soft_conf.g_none.r_{v}"], act["d_soft_conf.g_none.r_frozen"]
        d = {k: (pr[v][k] - pr["frozen"][k], a_[k] - f_[k]) for k in ("ER_m", "long_range", "split")}
        sp = RR.est(P12, "frozen", v, dpass, w12)
        rows_.append((v, d, sp))
        L.append(f"| {v} | {d['ER_m'][0]:+.1f} | {d['ER_m'][1]:+.1f} | {d['long_range'][0]:+.1f} | {d['long_range'][1]:+.1f} | {d['split'][0]:+.1f} | {d['split'][1]:+.1f} | {sp[0]:+.2f} / {sp[1]:+.2f} |")
    from scipy.stats import spearmanr
    J = {}
    for k in ("ER_m", "long_range", "split"):
        p_ = np.array([d[k][0] for _, d, _ in rows_])
        a_ = np.array([d[k][1] for _, d, _ in rows_])
        J[k] = dict(sign=int(np.sum(np.sign(p_) == np.sign(a_))), rho=float(spearmanr(p_, a_).statistic), pred=p_.tolist(), act=a_.tolist())
    sp_l = np.array([sp[1] for _, _, sp in rows_])
    J["simple_long_range"] = dict(sign=int(np.sum(np.sign(sp_l) == np.sign(J["long_range"]["act"]))), rho=float(spearmanr(sp_l, J["long_range"]["act"]).statistic))
    ok = all(J[k]["sign"] >= 10 and J[k]["rho"] >= 0.5 for k in ("ER_m", "long_range"))
    J["validates"] = ok
    L += ["", f"Sign agreement / Spearman ρ (predicted vs actual): ΔER_m {J['ER_m']['sign']}/12, ρ {J['ER_m']['rho']:+.2f}; "
          f"Δlong-range {J['long_range']['sign']}/12, ρ {J['long_range']['rho']:+.2f}; Δsplit {J['split']['sign']}/12, ρ {J['split']['rho']:+.2f}. "
          f"Simple proxy Δlong-range: {J['simple_long_range']['sign']}/12, ρ {J['simple_long_range']['rho']:+.2f}.",
          f"**Validates (registered: ≥ 10/12 signs and ρ ≥ 0.5 for both ΔER_m and Δlong-range): {'yes' if ok else 'no'}.**", ""]
    (OUT / "step3.json").write_text(json.dumps(dict(J=J, pred=pr, act=act, rows=[(v, d, sp) for v, d, sp in rows_]), indent=1, default=float))
    (OUT / "step3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    # links of the twelve variants on the 12, for step 2
    links = []
    rows = train_rows(RV12, ["d_soft_conf.g_none.r_frozen"] + [f"d_soft_conf.g_none.r_{v}" for v in VARS12])
    prep = load_prep()
    fail = {run: {(s, r["id"]): (r["kind"], r["el0.30"], r["fail0.30"]) for s in ims for r in rows[run][s]} for run in rows}
    for s in ims:
        pp = {p["id"]: p for p in prep[s]["pairs"]}
        for v in VARS12:
            base = BASE[v]
            lev = prep[s]["levels"][base]
            rel = res[s]["pred"][f"rel|{v}"]
            regs = defaultdict(set)                       # group -> base regions holding a patch
            reg_pairs = defaultdict(list)
            for pid, (ga, gb) in rel.items():
                ra, rb = pp[pid][f"r_{base}"]
                for gg, rr in ((ga, ra), (gb, rb)):
                    if gg is not None and rr is not None:
                        regs[gg].add(rr)
                if ga is not None and ga == gb and ra is not None and rb is not None and ra != rb:
                    reg_pairs[(min(ra, rb), max(ra, rb))].append(pid)
            for gg, rs in regs.items():
                rs = sorted(rs)
                for i in range(len(rs)):
                    for j in range(i + 1, len(rs)):
                        a1, b1 = rs[i], rs[j]
                        if str(a1) not in lev or str(b1) not in lev:
                            continue
                        pids = reg_pairs.get((a1, b1), [])
                        newfail_m = any(fail[f"d_soft_conf.g_none.r_{v}"].get((s, q), ("", False, False))[0] == "m"
                                        and fail[f"d_soft_conf.g_none.r_{v}"][(s, q)][1] and fail[f"d_soft_conf.g_none.r_{v}"][(s, q)][2]
                                        and not fail["d_soft_conf.g_none.r_frozen"][(s, q)][2] for q in pids)
                        joins_d = any(pp[q]["cat"] == "d_R" for q in pids)
                        joins_m = any(pp[q]["cat"] == "m" for q in pids)
                        links.append(dict(image=s, variant=v, dR=abs(lev[str(a1)] - lev[str(b1)]), newfail_m=newfail_m, joins_d=joins_d, joins_m=joins_m))
    (OUT / "links12.json").write_text(json.dumps(links))


# ---------------------------------------------------------------- step 2
def cmd_step2(a):
    prep = load_prep()
    R60 = RF.load_rows(*RF.VALID["rerank60"])["d_soft_conf.g_none.r_frozen"]
    fail = {(s, r["id"]): r["fail0.30"] for s, rr in R60.items() for r in rr}
    elig = elig_pairs()
    groups = defaultdict(list)
    for s, P in prep.items():
        lev = prep[s]["levels"]["frozen"]
        adj = {tuple(x) for x in prep[s]["adj"]["frozen"]}
        for p in P["pairs"]:
            ra, rb = p["r_frozen"]
            if ra is None or rb is None or ra == rb or str(ra) not in lev or str(rb) not in lev:
                continue
            d = abs(lev[str(ra)] - lev[str(rb)])
            if p["cat"] == "d_R" and (s, p["id"]) in elig:
                groups["same-material d split, passing" if not fail[(s, p["id"])] else "same-material d split, failing"].append(d)
            elif p["cat"] == "diffmat":
                groups["different-material d"].append(d)
            elif p["cat"] == "m" and (s, p["id"]) in elig and (min(ra, rb), max(ra, rb)) in adj:
                groups["m across adjacent regions"].append(d)
    links = json.loads((OUT / "links12.json").read_text())
    groups["variant links joining a same-material d pair (12)"] = [l["dR"] for l in links if l["joins_d"]]
    groups["variant links with a newly failing m pair (12)"] = [l["dR"] for l in links if l["newfail_m"]]
    groups["variant links joining an m pair, not newly failing (12)"] = [l["dR"] for l in links if l["joins_m"] and not l["newfail_m"]]
    groups["all variant links (12)"] = [l["dR"] for l in links]
    L = ["# Step 2: |ΔR̄| between a pair's two regions (first-pass arm d, frozen regions; links on their variant's base regions)", "",
         "| group | n | P10 | P25 | median | P75 | P90 | share ≤ 0.3 | ≤ 0.5 | ≤ 0.7 | ≤ 1.0 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for k, v in groups.items():
        v = np.array(v)
        q = np.percentile(v, [10, 25, 50, 75, 90]) if len(v) else [np.nan] * 5
        J[k] = dict(n=len(v), q=[float(x) for x in q], le={t: float(np.mean(v <= t)) for t in (0.3, 0.5, 0.7, 1.0)} if len(v) else {})
        L.append(f"| {k} | {len(v)} | " + " | ".join(f"{x:.3f}" for x in q) + " | " + " | ".join(f"{100 * np.mean(v <= t):.0f} %" for t in (0.3, 0.5, 0.7, 1.0)) + " |")
    L += ["", "Separation (AUC = P(|ΔR̄| of the second group > the first's); best Youden threshold t: keep links with |ΔR̄| ≤ t):", "",
          "| same-material set | different-lightness set | AUC | best t | J | same kept | different kept |", "|---|---|---|---|---|---|---|"]
    def sepr(A, Bv):
        A, Bv = np.array(A), np.array(Bv)
        au = CD.wauc(A, np.ones(len(A)), Bv, np.ones(len(Bv)))
        best = None
        for t in np.unique(np.concatenate([A, Bv])):
            j = np.mean(A <= t) - np.mean(Bv <= t)
            if best is None or j > best[1]:
                best = (float(t), float(j), float(np.mean(A <= t)), float(np.mean(Bv <= t)))
        return au, best
    for a1, b1 in (("same-material d split, failing", "m across adjacent regions"), ("same-material d split, failing", "different-material d"),
                   ("variant links joining a same-material d pair (12)", "variant links with a newly failing m pair (12)"),
                   ("same-material d split, passing", "m across adjacent regions")):
        au, b_ = sepr(groups[a1], groups[b1])
        J[f"sep|{a1}|{b1}"] = dict(auc=au, best=b_)
        L.append(f"| {a1} | {b1} | {au:.3f} | {b_[0]:.3f} | {b_[1]:.3f} | {100 * b_[2]:.0f} % | {100 * b_[3]:.0f} % |")
    (OUT / "step2.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "step2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- step 4
def gate_groups(M_, D, el, dchi, adj, lev, t):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000
    idx = np.flatnonzero(el)
    if len(idx) >= 2:
        labs = D.labels[idx]
        M = M_.pair_terms(D, el)["chi"] / dchi
        pos = {int(l): j for j, l in enumerate(labs)}
        for (a, b), (gl, cov) in adj.items():
            if a in pos and b in pos and gl > 0 and cov / gl >= 0.7:
                M[pos[a], pos[b]] = M[pos[b], pos[a]] = 1e6
        if t is not None:
            lv = np.array([lev.get(str(int(l)), np.nan) for l in labs])
            far = np.abs(lv[:, None] - lv[None]) > t
            far |= np.isnan(lv[:, None]) | np.isnan(lv[None])
            M[far] = 1e6
        np.fill_diagonal(M, 0.0)
        M = np.maximum(M, M.T)
        raw[idx] = fcluster(linkage(squareform(M, checks=False), method="average"), t=1.0, criterion="distance")
    first = {}
    for x in raw:
        first.setdefault(int(x), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64)


def vname(base, dchi, t):
    return f"gate_{base}_c{dchi:.2f}_t{'none' if t is None else f'{t:.2f}'}"


def step4_one(job):
    import cv2
    cv2.setNumThreads(1)
    s, ts, write = job
    prep = load_prep()
    M_, lR, lI, valid = image_inputs(s)
    S = RF.SHARED / "bundles"
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    isd = M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)
    F0 = M_.pixel_fields(img, isd)
    n_img = CD.unit(np.median(isd[F0["valid"]], 0))
    F = M_.pixel_fields(img, np.broadcast_to(n_img, isd.shape).copy())
    elig = elig_pairs()
    ann = ann_of(s)
    out, maps = {}, {}
    for base in ("cand", "frozen"):
        m = RFM.read(S / RF.MAPS[base], s)
        D = M_.describe(m["s2"], F)
        adj = RFM.s2_adjacency(m["s1"], m["s2"], m["rag"])
        lev = prep[s]["levels"][base]
        for dchi in (0.10, 0.15):
            for t in [None] + list(ts):
                v = vname(base, dchi, t)
                if write and v not in write:
                    continue
                g = RFM.apply_lut(m["s2"], D.labels, gate_groups(M_, D, M_.eligible(D, 200), dchi, adj, lev, t))
                assign_new(prep, s, g, m["el"], ann)
                pr = predict_errors({s: prep[s]}, lambda _: (g, m["el"], lR), [s], elig)
                out[v] = dict(pred={pid: kf for (_, pid), kf in pr.items()}, rel={p["id"]: p["gnew"] for p in prep[s]["pairs"]})
                if write:
                    maps[v] = g.astype(np.int32)
    if write:
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        files = {}
        for v, g in maps.items():
            d = RF.OUT / "group_maps" / v
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{s}.npz", group_ids=g)
            files[v] = sha(d / f"{s}.npz")
        return s, files
    return s, out


def cmd_step4(a):
    ts = [float(x) for x in a.t]
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(step4_one, [(s, ts, None) for s in ims]))
    prep = load_prep()
    elig = elig_pairs()
    # frozen under the model
    fro = {}
    for s in ims:
        for p in prep[s]["pairs"]:
            p["gnew"] = p["g_frozen"]
    fr_pred = {}
    for s in ims:
        fr = RFM.read(RF.SHARED / "bundles" / RF.MAPS["frozen"], s)
        _, lR, _, _ = image_inputs(s)
        fr_pred.update(predict_errors({s: prep[s]}, lambda _: (fr["g"], fr["el"], lR), [s], elig))
    base_r = rates(fr_pred)
    P, col, dpass, w, n = RR.load()
    diff = {(s, p["id"]) for s in ims for p in prep[s]["pairs"] if p["cat"] == "diffmat"}
    L = ["# Step 4: gated V2 (one ISD per image) variants on the 60 train images (anchor-aware prediction, simple proxy, guard)", "",
         f"Frozen under the anchor-aware model: ER_m {base_r['ER_m']:.1f}, split {base_r['split']:.1f}, long-range {base_r['long_range']:.1f}.", "",
         "| variant | anchor-aware Δsplit | ΔER_m | Δlong-range | simple proxy Δsplit / Δlong-range | accuracy i / m / d | m in one group | diff-material d in one group (of 40) |",
         "|---|---|---|---|---|---|---|---|"]
    J = {}
    variants = sorted(next(iter(res.values())).keys())
    for v in variants:
        pr = {(s, pid): tuple(kf) for s in ims for pid, kf in res[s][v]["pred"].items()}
        r = rates(pr)
        for p in P:
            g = res[p["image"]][v]["rel"][p["id"]]
            p[f"rel_{v}"] = RF.relation(g[0], g[1])
        sp = RR.est(P, "frozen", v, dpass, w)
        acc = RR.acc(P, v)
        ms = sum(p["kind"] == "m" and p[f"rel_{v}"] == "same" for p in P)
        dd = sum(RF.relation(*res[s][v]["rel"][pid]) == "same" for s, pid in diff)
        J[v] = dict(d_split=r["split"] - base_r["split"], d_ERm=r["ER_m"] - base_r["ER_m"], d_lr=r["long_range"] - base_r["long_range"],
                    simple=sp, acc=acc, m_same=ms, diffmat=dd)
        L.append(f"| {v} | {J[v]['d_split']:+.2f} | {J[v]['d_ERm']:+.2f} | {J[v]['d_lr']:+.2f} | {sp[0]:+.2f} / {sp[1]:+.2f} | {acc['i']:.1f} / {acc['m']:.1f} / {acc['d_R']:.1f} | {ms} | {dd} |")
    (OUT / "step4.json").write_text(json.dumps(dict(frozen=base_r, variants=J, t=ts), indent=1, default=float))
    (OUT / "step4.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_write(a):
    if not json.loads((OUT / "step3.json").read_text())["J"]["validates"]:
        raise SystemExit("step 3 did not validate; nothing written")
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(step4_one, [(s, [0.3, 0.5, 0.7, 1.0], set(a.variants)) for s in ims]))
    for v in a.variants:
        d = RF.OUT / "group_maps" / v
        man = {f"{s}.npz": res[s][v] for s in sorted(res)}
        (d / "manifest.json").write_text(json.dumps(dict(variant=v, n_images=len(man), files=man), indent=1, sort_keys=True))
        print(v, hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prep", "step2", "step3"):
        sp.add_parser(c)
    s4 = sp.add_parser("step4")
    s4.add_argument("t", nargs="+")
    w = sp.add_parser("write")
    w.add_argument("variants", nargs="+")
    a = ap.parse_args()
    dict(prep=cmd_prep, step2=cmd_step2, step3=cmd_step3, step4=cmd_step4, write=cmd_write)[a.cmd](a)


if __name__ == "__main__":
    main()
