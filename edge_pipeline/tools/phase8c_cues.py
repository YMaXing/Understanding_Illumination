#!/usr/bin/env python3
"""Phase 8c (parallel; CPU only; train + val only): sizing of colour-blind cues for lightness edges. Definitions,
parameters and evaluation choices: METRICS.md "Phase 8c (parallel)". Builds no resolver and selects nothing.

    edge_pipeline/run_cpu.sh tools/phase8c_cues.py features [--workers 24]   # label-free per-pair features
    edge_pipeline/run_cpu.sh tools/phase8c_cues.py evaluate                  # separation, reach, the combination

features: per image (the 80), the cues of edge_pipeline/cues.py at every v1.1 i / b / m pair position (outputs/phase4b/
labels.json geometry), written to outputs/phase8c/features/<stem>.json. Pair types and classes are carried for the
evaluation only; no feature reads them.
evaluate: writes outputs/phase8c/{eval.json, eval.md}.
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
from edge_pipeline import cues as CU  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase8c"
FEAT = OUT / "features"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
TRACE = SRC.OUT / "phase8b" / "trace" / "records.json"
KS = (1, 3, 5)
G = np.ones(3) / np.sqrt(3)


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline.hashing import file_sha256
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs = job
    SRC.assert_allowed(stem)
    ev, _, prov = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    bad = np.zeros(valid.shape, bool)
    b = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))
    isd, s2 = b["isd"].astype(np.float64), b["region"]["s2"]
    raw, mat = ev.get("step.raw"), ev.get("mat.edges_h29")
    a2, a4, a8 = ev.get("step.abs_s2"), ev.get("step.abs_s4"), ev.get("step.abs_s8")
    spar = CU.s_par_map(ev.get("step.dlogrgb4"), isd)
    L4 = IM.smooth(IM.lum(img), 4.0)
    lab, ids = CU.contours(raw)
    cm = CU.contour_medians(lab, ids, spar)
    grp, md = {}, {}
    for K in KS:
        g = CU.normal_groups(ev.get("geom.n_hat"), ev.get("geom.normal_valid"), K, raw.shape) if K > 1 else None
        cg = CU.contour_groups(lab, ids, g, L4) if K > 1 else None
        grp[K], md[K] = g, CU.modes(cm, cg, K)
    xv = CU.crossing_values(lab, ids, mat, spar)
    Pv = p[valid].astype(np.float64)
    ang = LB.angle_classes(setname, stem, pairs)
    H, W = raw.shape
    out = []
    for pr in pairs:
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        ma, _, _ = AP.patch_stats(p, valid, bad, ar, ac, ha)
        mb, _, _ = AP.patch_stats(p, valid, bad, br, bc, hb)
        na, _, _ = AP.patch_stats(isd, valid, bad, ar, ac, ha)
        nb, _, _ = AP.patch_stats(isd, valid, bad, br, bc, hb)
        rec = dict(t=pr["t"], type=pr["type"], w4=float(pr["w4"]), cls=ang[pr["t"]][1],
                   la=RV.end_label(s2, ar, ac, ha), lb=RV.end_label(s2, br, bc, hb))
        if not (np.all(np.isfinite(ma)) and np.all(np.isfinite(mb)) and np.all(np.isfinite(na)) and np.all(np.isfinite(nb))):
            out.append(rec | dict(valid=False))
            continue
        nbar = na / np.linalg.norm(na) + nb / np.linalg.norm(nb)
        nbar /= np.linalg.norm(nbar)
        a_dark = ma.mean() <= mb.mean()
        dark, bright = (ma, mb) if a_dark else (mb, ma)
        dr, dc, dh = (ar, ac, ha) if a_dark else (br, bc, hb)
        spair = float((dark - bright) @ nbar)
        rec |= dict(valid=True, s_par=spair, isd_grey_deg=float(np.degrees(np.arccos(np.clip(nbar @ G, -1, 1)))))
        anchor = float(np.percentile(Pv @ nbar, CU.ANCHOR_Q))
        dv = float(dark @ nbar)
        for K in KS:
            mode, spread = md[K][-1]
            if K > 1:
                gp = grp[K][max(dr - dh, 0):dr + dh + 1, max(dc - dh, 0):dc + dh + 1].ravel()
                gp = gp[gp >= 0]
                if len(gp):
                    m2, s2_ = md[K].get(int(np.bincount(gp).argmax()), (np.nan, np.nan))
                    if np.isfinite(m2):
                        mode, spread = m2, s2_
            rec[f"R_raw_K{K}"] = abs(spair - mode) if np.isfinite(mode) else float("nan")
            rec[f"R_norm_K{K}"] = rec[f"R_raw_K{K}"] / max(spread, CU.SPREAD_FLOOR) if np.isfinite(mode) else float("nan")
            rec[f"R3_K{K}"] = float(dv + abs(mode) > anchor) if np.isfinite(mode) else float("nan")
            rec[f"mode_K{K}"] = mode
        L = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
        er, ec = ar + pr["edge_pos"] * u[0], ac + pr["edge_pos"] * u[1]
        rr, cc = CU.disc_pixels(raw, er, ec)
        rec |= CU.profile_features(a2, a4, a8, rr, cc)
        cl = lab[rr, cc]
        cl = cl[cl > 0]
        cid = int(np.bincount(cl).argmax()) if len(cl) else 0
        rec["X"] = xv[cid][0] if cid in xv else float("nan")
        rec["X_n_crossings"] = xv[cid][1] if cid in xv else 0
        rec["contour_px"] = int((lab == cid).sum()) if cid else 0
        out.append(rec)
    img_info = dict(n_contours=int(len(ids)), n_darkening=int(sum(1 for m_, _ in cm.values() if m_ < 0)),
                    modes={str(K): {str(k): v for k, v in md[K].items()} for K in KS}, n_x_contours=len(xv))
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, split=SRC.split_of(stem), image=img_info, pairs=out)))
    return stem


def cmd_features(a):
    T = labels()
    done = pool(_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    print(len(done), "images")


# ---------------------------------------------------------------- evaluation
SIGN = {**{f"R_raw_K{K}": 1 for K in KS}, **{f"R_norm_K{K}": 1 for K in KS}, **{f"R3_K{K}": 1 for K in KS},
        "p_r82": -1, "p_r42": -1, "p_peak": -1, "X": 1}
COMB = ["R_raw_K1", "R_norm_K1", "R_raw_K3", "R_norm_K3", "R_raw_K5", "R_norm_K5", "R3_K1", "p_r82", "p_r42", "p_peak", "X"]
C_REG = 1.0
FOLDS = 5
FPRS = (0.05, 0.10)
ANGLE_BINS = (("<5", 0, 5), ("5-10", 5, 10), (">10", 10, 1e9))


def is_target(r):
    return r["type"] == "m" and r["cls"] == "lightness"


def is_control(r):
    return r["type"] == "i"


def design(recs, stats=None):
    """Standardised design matrix: per COMB feature its (signed) value standardised by train statistics, 0 where missing,
    plus a missing indicator for each of the groups R (K1 mode), P and X."""
    cols = []
    for f in COMB:
        v = np.array([r.get(f, np.nan) if r["valid"] else np.nan for r in recs], float)
        cols.append(v)
    V = np.array(cols).T
    if stats is None:
        mu = np.nanmean(V, 0)
        sd = np.nanstd(V, 0)
        stats = (mu, np.where(sd > 0, sd, 1.0))
    Z = np.nan_to_num((V - stats[0]) / stats[1], nan=0.0)
    miss = np.array([[not np.isfinite(r.get("R_raw_K1", np.nan)) if r["valid"] else True,
                      not np.isfinite(r.get("p_r82", np.nan)) if r["valid"] else True,
                      not np.isfinite(r.get("X", np.nan)) if r["valid"] else True] for r in recs], float)
    return np.c_[Z, miss], stats


def combination(F):
    """5-fold cross-validated scores on the 60 train images (folds by image: rng(0) permutation, fold = position mod 5),
    and val scores from the model fit on all 60. Fit on targets (y = 1) and controls (y = 0), unweighted."""
    train = sorted(s for s, x in F.items() if x["split"] == "train")
    perm = np.random.default_rng(0).permutation(len(train))
    fold = {train[i]: int(np.flatnonzero(perm == i)[0]) % FOLDS for i in range(len(train))}
    score = {}

    def fit(stems):
        R = [r for s in stems for r in F[s]["pairs"] if is_target(r) or is_control(r)]
        X, st = design(R)
        y = np.array([1.0 if is_target(r) else 0.0 for r in R])
        w, b = CU.fit_logistic(X, y, C_REG)
        return w, b, st

    coefs = []
    for k in range(FOLDS):
        w, b, st = fit([s for s in train if fold[s] != k])
        coefs.append(w.tolist())
        for s in train:
            if fold[s] == k:
                X, _ = design(F[s]["pairs"], st)
                for r, z in zip(F[s]["pairs"], X @ w + b):
                    score[(s, r["t"])] = float(z)
    w, b, st = fit(train)
    for s, x in F.items():
        if x["split"] == "val":
            X, _ = design(x["pairs"], st)
            for r, z in zip(x["pairs"], X @ w + b):
                score[(s, r["t"])] = float(z)
    return score, dict(fold_of=fold, final_w=w.tolist(), final_b=float(b), cv_w=coefs, features=COMB + ["miss_R", "miss_P", "miss_X"])


def items(F, stems, val_of, sel):
    """[(image index, value, w4)] for the pairs passing sel with a finite value."""
    out = []
    for i, s in enumerate(stems):
        for r in F[s]["pairs"]:
            if sel(r):
                v = val_of(s, r)
                if v is not None and np.isfinite(v):
                    out.append((i, v, r["w4"]))
    return out


def auc_ci(P, N, n_img, weighted=False):
    p = np.array(P) if P else np.zeros((0, 3))
    n = np.array(N) if N else np.zeros((0, 3))
    if not len(p) or not len(n):
        return dict(value=float("nan"), ci95=[float("nan")] * 2, n_pos=len(p), n_neg=len(n))
    v = CU.auc(p[:, 1], n[:, 1], p[:, 2] if weighted else None, n[:, 2] if weighted else None)
    idx = HA.boot_index(n_img)
    bs = []
    pi, ni = p[:, 0].astype(int), n[:, 0].astype(int)
    for row in idx:
        c = np.bincount(row, minlength=n_img)
        wp, wn = c[pi] * (p[:, 2] if weighted else 1.0), c[ni] * (n[:, 2] if weighted else 1.0)
        if wp.sum() == 0 or wn.sum() == 0:
            continue
        bs.append(CU.auc(p[:, 1], n[:, 1], wp, wn))
    return dict(value=v, ci95=HA.ci(bs) if bs else [float("nan")] * 2, n_pos=len(p), n_neg=len(n))


def recall_at(P, N, fprs=FPRS):
    out = {}
    if not P or not N:
        return {str(f): dict(threshold=float("nan"), recall=float("nan"), fpr=float("nan")) for f in fprs}
    p, n = np.array([x[1] for x in P]), np.array([x[1] for x in N])
    for f in fprs:
        thr = float(np.quantile(n, 1 - f))
        out[str(f)] = dict(threshold=thr, recall=float((p > thr).mean()), fpr=float((n > thr).mean()))
    return out


def evaluate_cue(F, stems, val_of, extra_sel=lambda r: True):
    """AUC (unweighted primary, weighted), recall at FPR on targets vs controls; coverage; b and chromatic m."""
    n_img = len(stems)
    T = items(F, stems, val_of, lambda r: r["valid"] and is_target(r) and extra_sel(r))
    N = items(F, stems, val_of, lambda r: r["valid"] and is_control(r) and extra_sel(r))
    nT = sum(1 for s in stems for r in F[s]["pairs"] if is_target(r) and extra_sel(r))
    nN = sum(1 for s in stems for r in F[s]["pairs"] if is_control(r) and extra_sel(r))
    res = dict(auc=auc_ci(T, N, n_img), auc_w=auc_ci(T, N, n_img, True), recall=recall_at(T, N),
               coverage=dict(targets=len(T) / max(nT, 1), controls=len(N) / max(nN, 1), n_targets=nT, n_controls=nN))
    for nm, sel in (("b", lambda r: r["type"] == "b"), ("m_chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic")):
        B = items(F, stems, val_of, lambda r, sel=sel: r["valid"] and sel(r) and extra_sel(r))
        rb = {f: float(np.mean([x[1] > res["recall"][f]["threshold"] for x in B])) if B else float("nan") for f in res["recall"]}
        res[nm] = dict(auc_vs_controls=auc_ci(B, N, n_img)["value"], flagged_at_target_thresholds=rb, n=len(B))
    return res


def reach(F, stems, val_of, thresholds, trace):
    """At each threshold: the |s(4)|-weighted share of lightness-like region false merges (v1) flagged, and of Part T's b1
    splits whose defining m pair (a falsely merged m pair inside R1 or R2) is flagged."""
    out = {}
    for f, thr in thresholds.items():
        num = den = 0.0
        for s in stems:
            for r in F[s]["pairs"]:
                if is_target(r) and r["la"] > 0 and r["la"] == r["lb"]:
                    den += r["w4"]
                    v = val_of(s, r) if r["valid"] else None
                    num += r["w4"] * bool(v is not None and np.isfinite(v) and v > thr)
        bn = bd = bc = 0.0
        for s in stems:
            m_by_region = {}
            for r in F[s]["pairs"]:
                if r["type"] == "m" and r["la"] > 0 and r["la"] == r["lb"]:
                    v = val_of(s, r) if r["valid"] else None
                    m_by_region.setdefault(r["la"], []).append(bool(v is not None and np.isfinite(v) and v > thr))
            for t in trace.get(s, []):
                bd += t["w4"]
                fl = m_by_region.get(t["R1"], []) + m_by_region.get(t["R2"], [])
                bc += t["w4"] * bool(fl)
                bn += t["w4"] * any(fl)
        out[f] = dict(false_merges_lightness=num / den if den else float("nan"), b1_splits=bn / bd if bd else float("nan"),
                      b1_with_defining_m_pair=bc / bd if bd else float("nan"))
    return out


def cmd_evaluate(a):
    F = {}
    for p in sorted(FEAT.glob("*.json")):
        x = json.loads(p.read_text())
        SRC.assert_allowed(x["stem"])
        F[x["stem"]] = x
    Tr = json.loads(TRACE.read_text())
    trace = {R["stem"]: [dict(w4=r["w4"], R1=r["trace"]["R1"], R2=r["trace"]["R2"]) for r in R["recs"]
                         if r["type"] == "i" and r["cfg"]["v1"].get("tcls") == "b1" and r.get("trace")] for R in Tr}
    score, model = combination(F)
    glossy = {s: bool(SRC.split_table()[s].get("glossy_pool")) for s in F}
    sets = {"42": sorted(s for s, x in F.items() if x["set"] != SRC.FRESH_SET), "38": sorted(s for s, x in F.items() if x["set"] == SRC.FRESH_SET),
            "train_oof": sorted(s for s, x in F.items() if x["split"] == "train"), "val": sorted(s for s, x in F.items() if x["split"] == "val")}
    cues = {f: (lambda s, r, f=f: SIGN[f] * r.get(f, np.nan)) for f in SIGN}
    cues["combination"] = lambda s, r: score.get((s, r["t"]), np.nan)
    S = dict(model=model, per_set={}, images={s: F[s]["image"] for s in F})
    for st, stems in sets.items():
        P = {}
        names = ["combination"] if st in ("train_oof", "val") else list(cues)
        for nm in names:
            vo = cues[nm]
            e = evaluate_cue(F, stems, vo)
            e["by_angle"] = {b: evaluate_cue(F, stems, vo, lambda r, lo=lo, hi=hi: r.get("valid") and lo <= r["isd_grey_deg"] < hi)
                             for b, lo, hi in ANGLE_BINS}
            e["by_glossy"] = {g: evaluate_cue(F, [s for s in stems if glossy[s] == (g == "glossy")], vo) for g in ("glossy", "non_glossy")}
            e["reach"] = reach(F, stems, vo, {f: e["recall"][f]["threshold"] for f in e["recall"]}, trace)
            P[nm] = e
        S["per_set"][st] = P
    txt = json.dumps(S, indent=1, default=float)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(txt)
    (OUT / "eval.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps({st: {nm: round(v["auc"]["value"], 3) for nm, v in P.items()} for st, P in S["per_set"].items()}, indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8c: colour-blind cues for lightness edges (sizing only)", "", f"eval.json SHA-256 `{sha}`.",
         "Targets: lightness-like m pairs; controls: i pairs. AUC = P(target scores above control), unweighted [95% image-bootstrap CI]; "
         "weighted by |s(4)| alongside. Recall at control FPR 0.05 / 0.10. Combination: 5-fold CV by image on the 60 train images (out-of-fold "
         "scores), refit on all 60 for val; on the 42 and the 38 its scores are out-of-fold (train images) or held out (val images).", ""]
    for st, P in S["per_set"].items():
        L += [f"## {st}", "", "| cue | AUC | AUC (w) | recall @0.05 / @0.10 | coverage targets / controls | b: AUC, flagged @0.10 | chromatic m: AUC, flagged @0.10 | "
              "reach @0.05: LL false merges / b1 splits | reach @0.10 | b1 with a defining m pair |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in P.items():
            r = e["recall"]
            L.append(f"| {nm} | {f3(e['auc'])} | {e['auc_w']['value']:.3f} | {r['0.05']['recall']:.3f} / {r['0.1']['recall']:.3f} | "
                     f"{e['coverage']['targets']:.3f} / {e['coverage']['controls']:.3f} | {e['b']['auc_vs_controls']:.3f}, {e['b']['flagged_at_target_thresholds']['0.1']:.3f} | "
                     f"{e['m_chromatic']['auc_vs_controls']:.3f}, {e['m_chromatic']['flagged_at_target_thresholds']['0.1']:.3f} | "
                     f"{e['reach']['0.05']['false_merges_lightness']:.3f} / {e['reach']['0.05']['b1_splits']:.3f} | "
                     f"{e['reach']['0.1']['false_merges_lightness']:.3f} / {e['reach']['0.1']['b1_splits']:.3f} | {e['reach']['0.1']['b1_with_defining_m_pair']:.3f} |")
        L += ["", "By per-pair ISD angle from grey and by glossy (AUC [CI]; n targets / controls; recall @0.10):", "",
              "| cue | <5° | 5–10° | >10° | glossy | non-glossy |", "|---|---|---|---|---|---|"]
        for nm, e in P.items():
            cell = lambda x: f"{f3(x['auc'])}; {x['auc']['n_pos']}/{x['auc']['n_neg']}; {x['recall']['0.1']['recall']:.3f}"
            L.append(f"| {nm} | " + " | ".join(cell(e["by_angle"][b]) for b, _, _ in ANGLE_BINS) + " | "
                     + " | ".join(cell(e["by_glossy"][g]) for g in ("glossy", "non_glossy")) + " |")
        L.append("")
    m = S["model"]
    L += ["## Combination model (fit on all 60 train images; standardised features; L2, C = 1)", "",
          "| feature | weight |", "|---|---|"] + [f"| {f} | {w:+.3f} |" for f, w in zip(m["features"], m["final_w"])] + [f"| intercept | {m['final_b']:+.3f} |", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("features")
    p.add_argument("--workers", type=int, default=24)
    sub.add_parser("evaluate")
    a = ap.parse_args()
    dict(features=cmd_features, evaluate=cmd_evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
