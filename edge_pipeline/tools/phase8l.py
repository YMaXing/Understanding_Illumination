#!/usr/bin/env python3
"""Phase 8l (parallel; CPU only; train + val only): new cues for lightness-like material edges. Definitions: METRICS.md
"Phase 8l (parallel)". Outputs under outputs/phase8l/.

    edge_pipeline/run_cpu.sh tools/phase8l.py feat  [--workers 12]   # per-contour features (label-free)
    edge_pipeline/run_cpu.sh tools/phase8l.py tau                    # the grader's image step per pair (τ* qualification)
    edge_pipeline/run_cpu.sh tools/phase8l.py cues                   # Parts 1, 3, 6 separation; Parts 2 and 4 pooled score
    edge_pipeline/run_cpu.sh tools/phase8l.py part5 [--workers 12]   # witness linking on Phase 8k's units
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8l"
F8F = SRC.OUT / "phase8f" / "score" / "features"
R8G = SRC.OUT / "phase8g" / "records"
R8H = SRC.OUT / "phase8h" / "records"
J = SRC.OUT / "phase8j"
MK = J / "marks_v4"
SYN = J / "ext" / "synshadow"
TAU_STAR = 0.30
FPRS = (0.01, 0.05)
CONF_MARGIN, CONF_LEN = 2.0, 64
P1 = ("tex_dist", "tex_orient", "tex_mag")
P4_ADD = {"part1": ("tex_orient", "tex_mag", "both_smooth"), "part2": ("shadow_pdark", "shadow_pbright"), "part3": ("shadow_angle",)}


# ---------------------------------------------------------------- per-contour features
def _feat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import cues_8l as C8
    from edge_pipeline import regions_v4 as R4
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    valid = C.valid_mask(img)
    noise = C.estimate_noise_robust(img)
    L4 = IM.smooth(IM.lum(img), 4)
    lab, ids = CU.contours(ev.get("step.raw").astype(bool))
    with np.load(SYN / f"{stem}.npz") as z:
        prob = z["prob"].astype(np.float32)
    rr = R4.load_rho(stem)
    P = rr["pts"]
    tex = C8.texture_features(img, valid, lab, ids, noise, L4)
    side = C8.sidedness(prob, P)
    ori = C8.orientations(L4, lab, ids)
    dep = {}
    for s, c in zip(P["depth"], P["contour"]):
        if s < 0:
            dep.setdefault(int(c), []).append(float(s))
    rho = float(rr["rho"])
    out = {}
    for c in ids:
        c = int(c)
        f = dict(tex.get(c, {}))
        f.update({k: v for k, v in side.get(c, {}).items() if k != "n"})
        if c in ori:
            f["ori"], f["ori_R"], f["n_px"] = ori[c]
        if c in dep and np.isfinite(rho):
            f["depth_excess"] = abs(float(np.median(dep[c])) - rho)
        out[c] = f
    d = OUT / "features"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(dict(stem=stem, noise=noise, rho=rho, contours={str(k): v for k, v in out.items()}), default=float))
    return stem, len(out)


def cmd_feat(a):
    res = pool(_feat_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    print(len(res), sum(n for _, n in res))


# ---------------------------------------------------------------- the grader's image step
def cmd_tau(a):
    sys.path.insert(0, str(SRC.ROOT.parent / "metrics"))
    from core import api as API
    from core import pair_metrics as PM
    out = {}
    for sp in ("train", "val"):
        G = API.Grader(sp)
        for stem, I in G.images.items():
            d = {}
            for S in I["statics"]:
                dI = np.asarray(S["sIB"]["median"]) - np.asarray(S["sIA"]["median"])
                d[str(S["pair"]["id"]).replace("t=", "")] = float(PM.cn(dI))
            out[stem] = d
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tau.json").write_text(json.dumps(out))
    print(len(out), sum(len(v) for v in out.values()))


# ---------------------------------------------------------------- rows
def build_rows():
    """One row per v1.1 i / m / b pair with a valid Phase 8f feature row: the v4 features, the pair's contour features,
    hard flag, class, set, split, image step."""
    from edge_pipeline import shadow_score as SS
    jobs = SRC.jobs_42() + SRC.jobs_38()
    tau = json.loads((OUT / "tau.json").read_text())
    pid = json.loads((J / "ext" / "pidinet" / "features.json").read_text())
    man = json.loads((MK / "manifest.json").read_text())
    rows = []
    for s, st in jobs:
        F = json.loads((F8F / f"{st}.json").read_text())
        seg = json.loads((J / "seg" / "bplus" / f"{st}.json").read_text())["pairs"]
        cid = {r["t"]: r.get("cid") for r in json.loads((R8G / f"{st}.json").read_text())["pairs"]}
        h8 = {r["t"]: r.get("p4", {}).get("cls") for r in json.loads((R8H / f"{st}.json").read_text())["pairs"]}
        C = json.loads((OUT / "features" / f"{st}.json").read_text())["contours"]
        with np.load(MK / f"{st}.npz") as z:
            logit = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
        k = man["folds"][st]
        thr5 = man["thresholds"][k]["0.05"]
        conf = {int(c) for c, f in C.items() if f.get("n_px", 0) >= CONF_LEN and int(c) in logit and logit[int(c)] <= thr5 - CONF_MARGIN}
        from edge_pipeline import cues_8l as C8
        ori = {int(c): (f["ori"], f["ori_R"], f["n_px"]) for c, f in C.items() if "ori" in f}
        ang = C8.shadow_angle(ori, conf)
        for r in F["pairs"]:
            if r["type"] not in ("i", "m", "b") or not r.get("valid"):
                continue
            f = {kk: v for kk, v in r["f"].items() if kk in SS.FEATURES} | seg.get(r["t"], {}) | pid[st]["pairs"].get(r["t"], {})
            c = cid.get(r["t"])
            cf = C.get(str(c), {}) if c else {}
            for kk in ("tex_dist", "tex_orient", "tex_mag", "both_smooth", "shadow_pdark", "shadow_pbright", "shadow_sdiff", "depth_excess"):
                f[kk] = cf.get(kk, np.nan)
            f["shadow_angle"] = ang.get(int(c), np.nan) if c else np.nan
            rows.append(dict(stem=st, set="38" if s == SRC.FRESH_SET else "42", split=SRC.split_of(st), t=r["t"], type=r["type"], cls=r["cls"],
                             w4=float(r["w4"]), hard=h8.get(r["t"]) == "A", nI=tau[st].get(r["t"], np.nan), f=f, n_conf=len(conf)))
    stems = sorted({r["stem"] for r in rows} | {st for _, st in jobs})
    perm = np.random.default_rng(0).permutation(len(stems))
    fold = {stems[i]: int(np.flatnonzero(perm == i)[0]) % 5 for i in range(len(stems))}
    return rows, stems, fold


# ---------------------------------------------------------------- single-cue separation
def sep(rows, stems, pos, neg, key, direction=1):
    import phase8e as P8E
    si = {s: i for i, s in enumerate(stems)}
    P = [r for r in rows if pos(r)]
    N = [r for r in rows if neg(r)]
    v = lambda r: direction * r["f"].get(key, np.nan)
    Pn = [(si[r["stem"]], v(r)) for r in P if np.isfinite(v(r))]
    Nn = [(si[r["stem"]], v(r)) for r in N if np.isfinite(v(r))]
    out = dict(auc=P8E._auc_ci(Pn, Nn, len(stems)), n_pos=len(P), n_neg=len(N), cov_pos=len(Pn) / max(len(P), 1), cov_neg=len(Nn) / max(len(N), 1))
    nv = np.array([x for _, x in Nn])
    for f in FPRS:
        if len(nv):
            t = float(np.quantile(nv, 1 - f))
            c = [np.isfinite(v(r)) and v(r) > t for r in P]
            out[f"recall_{f:g}"] = float(np.mean(c)) if P else float("nan")
            out[f"recall_{f:g}_w"] = float(sum(r["w4"] * x for r, x in zip(P, c)) / max(sum(r["w4"] for r in P), 1e-12))
            out[f"fpr_{f:g}"] = float(np.mean(nv > t))
    return out


def sep_tables(rows, stems, key, direction=1, pos_types=None, extra=None):
    """{set: {population: {all | tau: separation}}} for hard edges and lightness-like m vs shadows (or pos_types)."""
    sets = dict(all=lambda r: True, **{"42": lambda r: r["set"] == "42", "38": lambda r: r["set"] == "38"})
    pops = pos_types or dict(hard=lambda r: r["hard"], lightness=lambda r: r["type"] == "m" and r["cls"] == "lightness")
    neg = lambda r: r["type"] == "i"
    q = lambda r: np.isfinite(r["nI"]) and r["nI"] > TAU_STAR
    ex = extra or (lambda r: True)
    out = {}
    for sn, sf in sets.items():
        out[sn] = {}
        for pn, pf in pops.items():
            out[sn][pn] = {qn: sep(rows, stems, lambda r: sf(r) and ex(r) and pf(r) and qf(r), lambda r: sf(r) and ex(r) and neg(r) and qf(r), key, direction)
                           for qn, qf in (("all", lambda r: True), ("tau", q))}
    return out


# ---------------------------------------------------------------- pooled score protocol
def pooled_cv(rows, fold, names, fitter=None):
    from edge_pipeline import shadow_score as SS
    fitter = fitter or (lambda V, y: SS.fit("gbt", V, y, names))
    X = SS.raw_matrix([r["f"] for r in rows], names)
    y = np.array([r["y"] for r in rows])
    st = np.array([r["stem"] for r in rows])
    fo = np.array([fold[s] for s in st])
    sc = np.zeros(len(rows))
    thr = []
    for k in range(5):
        tr = fo != k
        sc[~tr] = SS.score(fitter(X[tr], y[tr]), X[~tr])
        tst = sorted(set(st[tr]))
        ip = np.random.default_rng(1 + k).permutation(len(tst))
        ifo = {tst[i]: int(np.flatnonzero(ip == i)[0]) % 4 for i in range(len(tst))}
        idx_tr = np.flatnonzero(tr)
        ifa = np.array([ifo[s] for s in st[idx_tr]])
        inner = np.full(len(rows), np.nan)
        for j in range(4):
            a_, b_ = idx_tr[ifa != j], idx_tr[ifa == j]
            inner[b_] = SS.score(fitter(X[a_], y[a_]), X[b_])
        neg = inner[idx_tr][y[idx_tr] == 0]
        thr.append({f"{f:g}": float(np.quantile(neg, 1 - f)) for f in FPRS})
    caught = {f"{f:g}": np.array([sc[i] >= thr[fo[i]][f"{f:g}"] for i in range(len(rows))]) for f in FPRS}
    return dict(scores=sc, caught=caught, thresholds=thr)


def summarise(R, rows, stems, base=None):
    import phase8e as P8E
    si = {s: i for i, s in enumerate(stems)}
    img = np.array([si[r["stem"]] for r in rows])
    y = np.array([r["y"] for r in rows])
    hard = np.array([r["hard"] for r in rows]) & (y == 1)
    out = dict(auc=P8E._auc_ci([(img[i], R["scores"][i]) for i in np.flatnonzero(y == 1)], [(img[i], R["scores"][i]) for i in np.flatnonzero(y == 0)], len(stems)))
    for f, c in R["caught"].items():
        out[f"recall_{f}"] = float(c[y == 1].mean())
        out[f"fpr_{f}"] = float(c[y == 0].mean())
        out[f"hard_recall_{f}"] = float(c[hard].mean()) if hard.any() else float("nan")
        for sn in ("42", "38"):
            ms = np.array([r["set"] == sn for r in rows])
            out[f"recall_{f}_{sn}"] = float(c[(y == 1) & ms].mean())
            out[f"hard_recall_{f}_{sn}"] = float(c[hard & ms].mean()) if (hard & ms).any() else float("nan")
    out["n_hard"] = int(hard.sum())
    if base is not None:
        idx = HA.boot_index(len(stems))
        cnt = np.bincount(img[y == 1], minlength=len(stems)).astype(float)
        d = np.bincount(img[y == 1], weights=R["caught"]["0.05"][y == 1].astype(float) - base["caught"]["0.05"][y == 1].astype(float), minlength=len(stems))
        boots = [d[row].sum() / cnt[row].sum() for row in idx if cnt[row].sum()]
        g = float(R["caught"]["0.05"][y == 1].mean() - base["caught"]["0.05"][y == 1].mean())
        ci = HA.ci(boots)
        out["gain5"] = dict(gain=g, ci95=ci, qualifies=bool(g >= 0.03 and (ci[0] > 0 or ci[1] < 0)))
    return out


def cmd_cues(a):
    import phase8j as P8J
    from edge_pipeline import gbt_mono as GM
    from edge_pipeline import shadow_score as SS
    rows, stems, fold = build_rows()
    S = dict(n_rows=len(rows), counts={}, part1={}, part3={}, part6={})
    for sn in ("42", "38"):
        R_ = [r for r in rows if r["set"] == sn]
        S["counts"][sn] = dict(i=sum(r["type"] == "i" for r in R_), m_lightness=sum(r["type"] == "m" and r["cls"] == "lightness" for r in R_),
                               hard=sum(r["hard"] for r in R_), hard_lightness=sum(r["hard"] and r["cls"] == "lightness" for r in R_), b=sum(r["type"] == "b" for r in R_),
                               tau_i=sum(r["type"] == "i" and r["nI"] > TAU_STAR for r in R_), tau_m=sum(r["type"] == "m" and r["cls"] == "lightness" and r["nI"] > TAU_STAR for r in R_))
    # Part 1
    for k in P1:
        S["part1"][k] = sep_tables(rows, stems, k)
    bs = lambda r: r["f"].get("both_smooth") == 1.0
    nbs = lambda r: r["f"].get("both_smooth") == 0.0
    S["part1"]["tex_dist|both_smooth"] = sep_tables(rows, stems, "tex_dist", extra=bs)
    S["part1"]["tex_dist|not_smooth"] = sep_tables(rows, stems, "tex_dist", extra=nbs)
    S["part1"]["both_smooth_share"] = {t: float(np.mean([bs(r) for r in rows if (r["type"] == "i" if t == "i" else (r["hard"] if t == "hard" else r["type"] == "m" and r["cls"] == "lightness"))
                                                           and np.isfinite(r["f"].get("both_smooth", np.nan))])) for t in ("i", "hard", "lightness")}
    # Part 3
    S["part3"]["shadow_angle"] = sep_tables(rows, stems, "shadow_angle")
    S["part3"]["images_with_conf"] = int(len({r["stem"] for r in rows if r["n_conf"] >= 3}))
    # Part 6
    sl = lambda r: r["f"].get("shadow_pdark", np.nan) >= 0.7 and r["f"].get("shadow_pbright", np.nan) <= 0.3
    S["part6"]["depth_excess"] = sep_tables(rows, stems, "depth_excess", pos_types=dict(coinciding=lambda r: r["type"] == "b"), extra=sl)
    S["part6"]["shadow_like_share"] = {t: float(np.mean([sl(r) for r in rows if r["type"] == t])) for t in ("i", "b", "m")}
    # Parts 2 and 4: pooled protocol on lightness-like m vs i
    P = [dict(r, y=1.0 if r["type"] == "m" else 0.0) for r in rows if r["type"] == "i" or (r["type"] == "m" and r["cls"] == "lightness")]
    V4 = SS.FEATURES + P8J.SEG + ("ext_pidinet_mean",)
    runs = {"v4": pooled_cv(P, fold, V4)}
    prot = np.array([r["f"].get("shadow_pdark", np.nan) >= 0.7 and r["f"].get("shadow_pbright", np.nan) <= 0.3 for r in P])
    runs["v4+protect"] = dict(scores=runs["v4"]["scores"], thresholds=runs["v4"]["thresholds"], caught={f: c & ~prot for f, c in runs["v4"]["caught"].items()})
    n2 = V4 + P4_ADD["part2"]
    runs["v4+part2_mono"] = pooled_cv(P, fold, n2, lambda V, y: GM.fit(V, y, n2, {"shadow_pdark": -1}))
    runs["v4+part1"] = pooled_cv(P, fold, V4 + P4_ADD["part1"])
    runs["v4+part3"] = pooled_cv(P, fold, V4 + P4_ADD["part3"])
    S["pooled"] = {nm: summarise(R, P, stems, None if nm == "v4" else runs["v4"]) for nm, R in runs.items()}
    S["protect_share"] = dict(i=float(prot[[r["y"] == 0 for r in P]].mean()), m=float(prot[[r["y"] == 1 for r in P]].mean()))
    qual = [p for p, nm in (("part1", "v4+part1"), ("part2", "v4+part2_mono"), ("part3", "v4+part3")) if S["pooled"][nm]["gain5"]["qualifies"]]
    S["qualifying"] = qual
    if qual:
        names = V4 + tuple(x for p in qual for x in P4_ADD[p])
        fit = (lambda V, y: GM.fit(V, y, names, {"shadow_pdark": -1})) if "part2" in qual else None
        S["pooled"]["combined"] = summarise(pooled_cv(P, fold, names, fit), P, stems, runs["v4"])
        S["combined_features"] = list(names)
    txt = json.dumps(S, indent=1, default=float)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cues.json").write_text(txt)
    (OUT / "cues.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print((OUT / "cues.md").read_text())


def fmt(e):
    a = e["auc"]
    return (f"{a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | {e.get('recall_0.01', float('nan')):.3f} / {e.get('recall_0.05', float('nan')):.3f} | "
            f"{e.get('recall_0.05_w', float('nan')):.3f} | {e['n_pos']} / {e['n_neg']} | {e['cov_pos']:.2f} / {e['cov_neg']:.2f}")


def table(T, title):
    L = [f"**{title}**", "", "| set | positives | pairs | AUC [CI] | recall 1% / 5% | recall 5% (w) | n pos / neg | coverage pos / neg |", "|---|---|---|---|---|---|---|---|"]
    for sn in ("42", "38", "all"):
        for pn, D in T[sn].items():
            for qn in ("all", "tau"):
                L.append(f"| {sn} | {pn} | {'all' if qn == 'all' else 'τ*-qualifying'} | {fmt(D[qn])} |")
    return L + [""]


def render(S, sha):
    L = ["# Phase 8l: new cues for lightness-like material edges", "", f"cues.json SHA-256 `{sha}`.", "", f"Counts: {S['counts']}.", "", "## Part 1: texture continuity", ""]
    for k in P1:
        L += table(S["part1"][k], k)
    L += table(S["part1"]["tex_dist|both_smooth"], "tex_dist, both-smooth contours only")
    L += table(S["part1"]["tex_dist|not_smooth"], "tex_dist, contours not both smooth")
    L += [f"Both-smooth share (pairs with the feature): {S['part1']['both_smooth_share']}.", "", "## Part 3: shadow-direction consistency", "",
          f"Images with ≥ 3 confident shadow contours: {S['part3']['images_with_conf']} / 80.", ""]
    L += table(S["part3"]["shadow_angle"], "shadow_angle")
    L += ["## Part 6: depth excess, coinciding (b) vs shadow pairs on shadow-like contours", "", f"Shadow-like share of pairs: {S['part6']['shadow_like_share']}.", ""]
    L += table(S["part6"]["depth_excess"], "depth_excess")
    L += ["## Parts 2 and 4: pooled score (all 80, 5 folds by image)", "", f"Protected share (darker side ≥ 0.7, brighter ≤ 0.3): {S['protect_share']}.", "",
          "| score | AUC [CI] | recall 1% / 5% | FPR 1% / 5% | recall 5% 42 / 38 | hard recall 1% / 5% | hard 5% 42 / 38 | gain at 5% vs v4 [CI] | qualifies |",
          "|---|---|---|---|---|---|---|---|---|"]
    for nm, e in S["pooled"].items():
        g = e.get("gain5")
        L.append(f"| {nm} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | {e['recall_0.01']:.3f} / {e['recall_0.05']:.3f} | "
                 f"{e['fpr_0.01']:.3f} / {e['fpr_0.05']:.3f} | {e['recall_0.05_42']:.3f} / {e['recall_0.05_38']:.3f} | {e['hard_recall_0.01']:.3f} / {e['hard_recall_0.05']:.3f} | "
                 f"{e['hard_recall_0.05_42']:.3f} / {e['hard_recall_0.05_38']:.3f} | "
                 + (f"{g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {g['qualifies']} |" if g else "– | – |"))
    L += ["", f"Hard material edges in the pooled rows (lightness-like only): {S['pooled']['v4']['n_hard']}. Qualifying parts: {S['qualifying'] or 'none'}."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part 5: witness linking
def _p5_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    from edge_pipeline import linking as LK
    from edge_pipeline import linking_v2 as L2
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.provenance import LOCK
    from phase8a_linking import d_kind
    setname, stem, ibm = job
    prm = CF.load(SRC.ROOT / "configs" / "working_default_regions_v1.yaml").policy.regions.builder
    ev, g0, prov = AD.load(setname, stem)
    units, _ = RE.load_s1(stem, prm, prov["inputs"])
    b = BR.read_bundle(SRC.OUT / "bundles" / "working_default_regions_v1", stem, expect_env_hash=file_sha256(LOCK))
    rag = b["region"]["rag"]
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g0, prm)
    core = RE.unit_core(units, im, prm)
    K = int(units.max())
    N = LK.nodes(units, im, prm, {k: RE.stats_of(im, core[k]) for k in range(1, K + 1)}, core)
    z = np.load(SRC.OUT / "phase8k" / "state" / f"{stem}.npz")
    if not np.array_equal(z["units"], units):
        raise SystemExit(f"{stem}: Phase 8k units differ")
    st, part, anch = z["unit_state"], z["participating"], z["anchoring"]
    ids = np.flatnonzero(part)
    pos = -np.ones(K + 1, np.int64)
    pos[ids] = np.arange(len(ids))
    rr = R4.load_rho(stem)
    rho, anchor = float(rr["rho"]), float(rr["anchor"])
    man = json.loads((MK / "manifest.json").read_text())
    with np.load(MK / f"{stem}.npz") as zz:
        marked = set(int(i) for i in zz["ids"][zz["marks_0.01"].astype(bool)])
        logit = dict(zip(zz["ids"].tolist(), zz["logit"].tolist()))
    lab, _ = CU.contours(ev.get("step.raw"))
    npx = np.bincount(lab.ravel())
    thr5 = man["thresholds"][man["folds"][stem]]["0.05"]
    conf = {c for c, l in logit.items() if l <= thr5 - CONF_MARGIN and c < len(npx) and npx[c] >= CONF_LEN}
    cut = L2.marked_edges(units, rag, lab, marked, RE.gamma_triples)
    ks = rag[:, 4].astype(bool)
    cu = np.c_[rag[:, 0], rag[:, 1]].astype(np.int64)[ks | cut]
    cu = cu[(pos[cu[:, 0]] >= 0) & (pos[cu[:, 1]] >= 0)]
    d, kind, _, _, _ = L2.distance_matrix(N.level[ids], N.isd[ids], N.cov[ids], N.noise[ids], N.tg[ids], st[ids], anch[ids], prm, prm.floor, 2.0, 0.5,
                                          rho, anchor, np.c_[pos[cu[:, 0]], pos[cu[:, 1]]])
    # witnesses: RAG edges across a confident shadow contour, lit–shadowed anchoring units passing the lit–shadow test
    wedge = L2.marked_edges(units, rag, lab, conf, RE.gamma_triples)
    W_ = []
    for (u, v), w in zip(rag[:, :2].astype(int), wedge):
        if not w or pos[u] < 0 or pos[v] < 0 or not (anch[u] and anch[v]) or {int(st[u]), int(st[v])} != {1, 2}:
            continue
        i, j = pos[u], pos[v]
        if kind[i, j] == 2 and d[i, j] <= 1:
            W_.append((i, j) if st[u] == 1 else (j, i))
    n = len(ids)
    same = (kind == 1) & (d <= 1)
    np.fill_diagonal(same, True)
    if W_:
        A = np.zeros((n, len(W_)), bool)
        B = np.zeros((n, len(W_)), bool)
        for k_, (a_, b_) in enumerate(W_):
            A[:, k_] = same[:, a_]
            B[:, k_] = same[:, b_]
    ann, _ = LB.v11_file(stem)
    P = [dict(p) for p in ibm]
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            P.append(dict(t=LB.q_from_v11(p, stem)["t"], type=d_kind(p), q=LB.q_from_v11(p, stem), w4=1.0))
    recs = []
    for p in P:
        q = p["q"]
        ua = RV.end_label(units, int(round(float(q["a_row"]))), int(round(float(q["a_col"]))), int(q["half_a"]))
        ub = RV.end_label(units, int(round(float(q["b_row"]))), int(round(float(q["b_col"]))), int(q["half_b"]))
        if ua <= 0 or ub <= 0 or ua == ub or pos[ua] < 0 or pos[ub] < 0 or not (anch[ua] and anch[ub]) or {int(st[ua]), int(st[ub])} != {1, 2}:
            continue
        i, j = pos[ua], pos[ub]
        lit, sh = (i, j) if st[ua] == 1 else (j, i)
        allowed = bool(kind[i, j] == 2 and d[i, j] <= 1)
        wit = bool(allowed and W_ and (A[lit] & B[sh]).any())
        recs.append(dict(type=p["type"], allowed=allowed, witnessed=wit))
    return dict(stem=stem, set=setname, split=SRC.split_of(stem), n_witness=len(W_), n_conf=len(conf), recs=recs)


def cmd_part5(a):
    T = labels()
    res = pool(_p5_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    S = dict(witnesses=dict(total=sum(r["n_witness"] for r in res), median=float(np.median([r["n_witness"] for r in res])),
                            images_with=sum(r["n_witness"] > 0 for r in res)), tables={})
    for sn, R in (("42", [r for r in res if r["set"] != SRC.FRESH_SET]), ("38", [r for r in res if r["set"] == SRC.FRESH_SET]), ("all", res)):
        T_ = {}
        for t in ("d_L", "d_R", "m", "i"):
            X = [x for r in R for x in r["recs"] if x["type"] == t]
            T_[t] = dict(n=len(X), allowed=sum(x["allowed"] for x in X), witnessed=sum(x["witnessed"] for x in X),
                         rate_without=(sum(x["allowed"] for x in X) / len(X)) if X else float("nan"),
                         rate_with=(sum(x["witnessed"] for x in X) / len(X)) if X else float("nan"))
        T_["pooled_fl"] = {k: (T_["d_L"][k] + T_["m"][k]) / max(T_["d_L"]["n"] + T_["m"]["n"], 1) for k in ("allowed", "witnessed")}
        S["tables"][sn] = T_
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part5.json").write_text(txt)
    L = ["# Phase 8l Part 5: witness linking (Phase 8k units, tc2_d0.5)", "", f"part5.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"Witnesses: {S['witnesses']}.", "", "Pairs whose end units are anchoring, one lit and one shadowed:", "",
         "| set | pairs | n | lit–shadow link allowed (no witness needed) | allowed with a witness | rate without / with |", "|---|---|---|---|---|---|"]
    for sn, T_ in S["tables"].items():
        for t in ("d_L", "d_R", "m", "i"):
            x = T_[t]
            L.append(f"| {sn} | {t} | {x['n']} | {x['allowed']} | {x['witnessed']} | {x['rate_without']:.3f} / {x['rate_with']:.3f} |")
        L.append(f"| {sn} | pooled false links (d_L ∪ m) | {T_['d_L']['n'] + T_['m']['n']} | | | {T_['pooled_fl']['allowed']:.3f} / {T_['pooled_fl']['witnessed']:.3f} |")
    (OUT / "part5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("feat", "tau", "cues", "part5"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dict(feat=cmd_feat, tau=cmd_tau, cues=cmd_cues, part5=cmd_part5)[a.cmd](a)


if __name__ == "__main__":
    main()
