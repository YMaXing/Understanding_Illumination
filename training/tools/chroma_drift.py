#!/usr/bin/env python3
"""Chromaticity drift of same-material regions (METRICS.md "Chromaticity drift of same-material regions"; ANALYSIS
ONLY; TRAIN ONLY). Grader env:

    training/grade.sh tools/chroma_drift.py collect
    training/grade.sh tools/chroma_drift.py report
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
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

OUT = CM.OUT / "chroma_drift"
VARS = ("a", "b", "c", "d", "e1", "e2", "f")
DMS = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8j" / "ext" / "dms46"
DMS_SET = {18, 22, 23}
ORACLE = PP.legacy("codebase-sobel") / "illumination_edge" / "outputs" / "isd_oracle" / "results.json"


def noise_params(img):
    sys.path.insert(0, str(CM.CODEBASE / "illumination_edge"))
    import common as IE
    return IE.estimate_noise_robust(img)


def unit(v):
    v = np.asarray(v, float)
    v = v / max(np.linalg.norm(v), 1e-12)
    return -v if v.sum() < 0 else v


def chi_med(l, n):
    """Median χ over pixels l (N,3) with ISD n ((3,) or (N,3))."""
    return np.median(l - (l * n).sum(-1, keepdims=True) * n, 0)


def seg_dist(p0, p1, q0, q1):
    """Closest approach of segments p0-p1 and q0-q1 (3D)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p0 + s * d1) - (q0 + t * d2)))


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = RFM.ML()
    ca = RFM.read(RF.SHARED / "bundles" / RF.MAPS["cand"], s)
    L = ca["s2"]
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    isd = M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)
    F = M_.pixel_fields(img, isd)
    I = img.astype(np.float64)
    sig = np.stack([np.sqrt(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) for c, (g, r2) in enumerate(noise_params(img))], -1)
    dark = (sig > 0.10).any(-1)
    setA = M_.interior_mask(L, 2) & F["valid"]
    setD = M_.interior_mask(L, 3) & F["valid"] & ~dark
    n_img = unit(np.median(isd[F["valid"]], 0))
    with np.load(RFM.DESCR / f"{s}.npz") as z:
        Dc = M_.Descriptors(**{k: z[k] for k in z.files})
    li = {int(l): i for i, l in enumerate(Dc.labels)}
    with np.load(DMS / f"{s}.npz") as z:
        dms = z["label"]
    l = F["l"]
    need = {r for p in pairs for r in (p["ra"], p["rb"])}
    R = {}
    for r in need:
        m = L == r
        pa, pd = np.flatnonzero((m & setA).ravel()), np.flatnonzero((m & setD).ravel())
        la, ld = l.reshape(-1, 3)[pa], l.reshape(-1, 3)[pd]
        na = isd.reshape(-1, 3)[pa]
        ys, xs = np.nonzero(m)
        rec = dict(la=la, ld=ld, nR=unit(na.mean(0)) if len(na) else None, cen=(float(ys.mean()), float(xs.mean())),
                   chi_a=Dc.chi[li[r]], b=float(Dc.b[li[r]]), n_a=len(pa), n_d=len(pd), dark_share=float(dark[m].mean()))
        if len(pa):
            rec["chi_b"] = chi_med(la, n_img)
            rec["chi_a_re"] = chi_med(la, na)
            c = np.median(la, 0)
            t = (la - c) @ rec["nR"]
            rec["seg"] = (c + np.percentile(t, 5) * rec["nR"], c + np.percentile(t, 95) * rec["nR"])
        if len(pd):
            rec["chi_d"] = chi_med(ld, isd.reshape(-1, 3)[pd])
            rec["chi_e1"] = chi_med(ld, n_img)
        R[r] = rec
    out = []
    for p in pairs:
        A, B_ = R[p["ra"]], R[p["rb"]]
        d = dict(image=s, id=p["id"], cat=p["cat"])
        d["a"] = float(np.linalg.norm(A["chi_a"] - B_["chi_a"]))
        ok_a, ok_d = A["n_a"] > 0 and B_["n_a"] > 0, A["n_d"] > 0 and B_["n_d"] > 0
        d["a_recompute_diff"] = float(np.abs(A["chi_a_re"] - A["chi_a"]).max()) if A["n_a"] else None
        d["b"] = float(np.linalg.norm(A["chi_b"] - B_["chi_b"])) if ok_a else None
        if ok_a:
            npair = unit(A["nR"] + B_["nR"])
            d["c"] = float(np.linalg.norm(chi_med(A["la"], npair) - chi_med(B_["la"], npair)))
            d["f"] = seg_dist(*A["seg"], *B_["seg"])
            d["angle"] = float(np.degrees(np.arccos(np.clip(A["nR"] @ B_["nR"], -1, 1))))
        else:
            d["c"] = d["f"] = d["angle"] = None
        d["d"] = float(np.linalg.norm(A["chi_d"] - B_["chi_d"])) if ok_d else None
        d["e1"] = float(np.linalg.norm(A["chi_e1"] - B_["chi_e1"])) if ok_d else None
        if ok_d:
            npair = unit(A["nR"] + B_["nR"])
            d["e2"] = float(np.linalg.norm(chi_med(A["ld"], npair) - chi_med(B_["ld"], npair)))
        else:
            d["e2"] = None
        d["db"] = abs(A["b"] - B_["b"])
        d["bmin"] = min(A["b"], B_["b"])
        d["centroid_px"] = float(np.hypot(A["cen"][0] - B_["cen"][0], A["cen"][1] - B_["cen"][1]))
        d["ab_px"] = float(np.hypot(p["A"]["x"] - p["B"]["x"], p["A"]["y"] - p["B"]["y"]))
        d["dark_share_max"] = max(A["dark_share"], B_["dark_share"])
        d["dms"] = bool(RFM_patch(dms, p["A"]) in DMS_SET or RFM_patch(dms, p["B"]) in DMS_SET)
        out.append(d)
    return s, out


def RFM_patch(lab, e):
    return RF.majority(lab, None, e)


def pairs_by_image():
    P, col, dpass, w, n = RR.load()
    by = {}
    cnt = {}
    for p in P:
        f = p["feat"]
        if "dchi" not in f:
            continue
        cat = None
        if p["kind"] == "d_R" and not RR.rt(p, "candlink") and p["rel_candlink"] == "different" and f.get("eligible") \
                and p["cross_candlink"] in ("material", "depth", "other"):
            cat = "d322"
        elif p["kind"] == "d_R" and p["rel_cand"] != "same" and p["rel_candlink"] == "same":
            cat = "d_linked"
        elif p["kind"] == "m" and f.get("adjacent"):
            cat = "m_adj"
        if cat:
            by.setdefault(p["image"], []).append(dict(id=p["id"], A=p["A"], B=p["B"], ra=f["ra"], rb=f["rb"], cat=cat))
            cnt[cat] = cnt.get(cat, 0) + 1
    G = json.loads((RF.OUT / "guard_diffmat.json").read_text())
    ann = {}
    for q in G["pairs"]:
        f = q["feat"]
        if "dchi" in f:
            s = q["image"]
            if s not in ann:
                ann[s] = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
            a = ann[s][q["id"]]
            by.setdefault(s, []).append(dict(id=q["id"], A=a["A"], B=a["B"], ra=f["ra"], rb=f["rb"], cat="diffmat"))
            cnt["diffmat"] = cnt.get("diffmat", 0) + 1
    return by, cnt


def cmd_collect(a):
    OUT.mkdir(parents=True, exist_ok=True)
    by, cnt = pairs_by_image()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, sorted(by.items())))
    (OUT / "pairs.json").write_text(json.dumps(dict(counts=cnt, pairs=[r for v in res.values() for r in v])))
    print(cnt)


# ---------------------------------------------------------------- report
def wauc(pos, wpos, neg, wneg):
    """Weighted P(neg > pos) + ½ ties."""
    v = np.concatenate([pos, neg])
    lab = np.concatenate([np.zeros(len(pos)), np.ones(len(neg))])
    wt = np.concatenate([wpos, wneg])
    o = np.argsort(v, kind="stable")
    v, lab, wt = v[o], lab[o], wt[o]
    tot = 0.0
    cpos = 0.0
    i = 0
    while i < len(v):
        j = i
        while j < len(v) and v[j] == v[i]:
            j += 1
        wp = wt[i:j][lab[i:j] == 0].sum()
        wn = wt[i:j][lab[i:j] == 1].sum()
        tot += wn * (cpos + 0.5 * wp)
        cpos += wp
        i = j
    W = wpos.sum() * wneg.sum()
    return tot / W if W > 0 else np.nan


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, [2.5, 97.5])] if len(x) else [None, None]


def spearman(x, y, w):
    xr, yr = np.repeat(x, w), np.repeat(y, w)
    if len(xr) < 3:
        return np.nan
    from scipy.stats import spearmanr
    return spearmanr(xr, yr).statistic


def report():
    D = json.loads((OUT / "pairs.json").read_text())
    P = D["pairs"]
    imgs = sorted({p["image"] for p in P})
    pos = {s: i for i, s in enumerate(imgs)}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(imgs), (10000, len(imgs)))
    C = np.stack([np.bincount(r, minlength=len(imgs)) for r in idx])
    cat = lambda c: [p for p in P if p["cat"] == c]
    d322, dl, dm, ma = cat("d322"), cat("d_linked"), cat("diffmat"), cat("m_adj")
    st = CM.split_table()
    L = ["# Chromaticity drift of same-material regions (train, candidate regions)", "",
         f"Pairs: the 322 = {len(d322)}; same-material linked {len(dl)}; different-material d {len(dm)}; m across adjacent regions {len(ma)}. "
         f"Variant a recompute vs cached χ: max |diff| {max(p['a_recompute_diff'] for p in P if p['a_recompute_diff'] is not None):.2e}.", "",
         "Distances in log units. AUC = P(reference pair's distance > same-material pair's) + ½ ties; same-material = the 322 ∪ linked. 95% image-bootstrap CIs (10,000, seed 0).", "",
         "| variant | 322 with a value | median distance of the 322 | share < 0.10 | share < 0.15 | median, same-material linked | median, different-material d | median, m adjacent | AUC vs different-material d | AUC vs m adjacent |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for v in VARS:
        def arr(Q):
            Q = [q for q in Q if q[v] is not None]
            return np.array([q[v] for q in Q]), np.array([pos[q["image"]] for q in Q])
        x, xi = arr(d322)
        s_, si = arr(d322 + dl)
        n_, ni = arr(dm)
        m_, mi = arr(ma)
        share = lambda t: (lambda Cb: (Cb[:, xi] * (x < t)).sum(1) / np.maximum(Cb[:, xi].sum(1), 1))
        bmed = np.array([np.median(np.repeat(x, c[xi])) if c[xi].sum() else np.nan for c in C[:2000]])
        s10, s15 = share(0.10)(C), share(0.15)(C)
        au_n = wauc(s_, np.ones(len(s_)), n_, np.ones(len(n_)))
        au_m = wauc(s_, np.ones(len(s_)), m_, np.ones(len(m_)))
        bn = [wauc(s_, c[si].astype(float), n_, c[ni].astype(float)) for c in C[:2000]]
        bm = [wauc(s_, c[si].astype(float), m_, c[mi].astype(float)) for c in C[:2000]]
        J[v] = dict(n=len(x), median=float(np.median(x)), median_ci=ci(bmed), s10=float(np.mean(x < 0.10)), s10_ci=ci(s10), s15=float(np.mean(x < 0.15)),
                    s15_ci=ci(s15), med_linked=float(np.median([q[v] for q in dl if q[v] is not None])), med_diff=float(np.median(n_)),
                    med_m=float(np.median(m_)), auc_diff=au_n, auc_diff_ci=ci(bn), auc_m=au_m, auc_m_ci=ci(bm))
        r = J[v]
        f2 = lambda a, c: f"{a:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
        L.append(f"| {v} | {r['n']} | {f2(r['median'], r['median_ci'])} | {100 * r['s10']:.1f} % [{100 * r['s10_ci'][0]:.1f}, {100 * r['s10_ci'][1]:.1f}] | "
                 f"{100 * r['s15']:.1f} % [{100 * r['s15_ci'][0]:.1f}, {100 * r['s15_ci'][1]:.1f}] | {r['med_linked']:.3f} | {r['med_diff']:.3f} | {r['med_m']:.3f} | "
                 f"{f2(r['auc_diff'], r['auc_diff_ci'])} | {f2(r['auc_m'], r['auc_m_ci'])} |")
    L += ["", "(AUC CIs and the median CI use the first 2,000 of the 10,000 resamples, for time; the shares use all 10,000.)", ""]
    # causes
    L += ["## Causes of drift (the 322, variant a)", "", "| cause | Spearman ρ [95% CI] | median distance by tercile of the cause (low / mid / high) |", "|---|---|---|"]
    x = np.array([p["a"] for p in d322])
    xi = np.array([pos[p["image"]] for p in d322])
    for nm, key in (("(i) |Δ median log brightness|", "db"), ("(ii) angle between the regions' ISDs (°)", "angle"),
                    ("(iii) centroid distance (px)", "centroid_px"), ("(iii) A–B length (px)", "ab_px"),
                    ("(iv) darker region's median log brightness", "bmin"), ("darker-pixel share (max of the two regions)", "dark_share_max")):
        y = np.array([p[key] if p[key] is not None else np.nan for p in d322])
        ok = np.isfinite(y)
        rho = spearman(x[ok], y[ok], np.ones(ok.sum(), int))
        br = [spearman(x[ok], y[ok], c[xi[ok]]) for c in C[:2000]]
        q = np.nanpercentile(y, [33.3, 66.7])
        t = [np.median(x[ok & (y <= q[0])]), np.median(x[ok & (y > q[0]) & (y <= q[1])]), np.median(x[ok & (y > q[1])])]
        J[f"cause|{key}"] = dict(rho=float(rho), ci=ci(br), terciles=[float(v) for v in t], cuts=[float(v) for v in q])
        c_ = ci(br)
        L.append(f"| {nm} | {rho:+.2f} [{c_[0]:+.2f}, {c_[1]:+.2f}] | {t[0]:.3f} / {t[1]:.3f} / {t[2]:.3f} (cuts {q[0]:.3g}, {q[1]:.3g}) |")
    gl = np.array([bool(st[p["image"]].get("glossy_pool")) for p in d322])
    dms = np.array([p["dms"] for p in d322])
    L += ["", f"(v) glossy: {gl.sum()} of the 322 ({100 * gl.mean():.0f} %), median {np.median(x[gl]):.3f} vs non-glossy {np.median(x[~gl]):.3f}. "
          f"DMS46-flagged: {dms.sum()} ({100 * dms.mean():.0f} %), median {np.median(x[dms]) if dms.any() else float('nan'):.3f} vs not {np.median(x[~dms]):.3f}.", ""]
    from collections import Counter
    cnt = Counter(p["image"] for p in d322)
    sel = json.loads(ORACLE.read_text())["selection"]
    S3, S4 = {r["stem"] for r in sel["3"]}, {r["stem"] for r in sel["4"]}
    top = cnt.most_common(5)
    L += [f"(vi) five images with the most of the 322: " + ", ".join(f"{s} {c} ({'S_4' if s in S4 else 'S_3' if s in S3 else 'not in S_3'}; "
                                                                        f"{'glossy' if st[s].get('glossy_pool') else 'non-glossy'}; median {np.median([p['a'] for p in d322 if p['image'] == s]):.3f})" for s, c in top)
          + f". Together {sum(c for _, c in top)} of {len(d322)} ({100 * sum(c for _, c in top) / len(d322):.0f} %). "
          f"Train images in S_3: {sorted(s for s in S3 if st[s]['split'] == 'train')}; their share of the 322: "
          f"{sum(c for s, c in cnt.items() if s in S3)} ({100 * sum(c for s, c in cnt.items() if s in S3) / len(d322):.0f} %).", ""]
    J["top5"] = top
    (OUT / "report.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("collect")
    sp.add_parser("report")
    a = ap.parse_args()
    cmd_collect(a) if a.cmd == "collect" else report()


if __name__ == "__main__":
    main()
