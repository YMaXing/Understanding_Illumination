#!/usr/bin/env python3
"""Phase 4.5 diagnostics before Phase 5 (nothing here is tuned on real pairs).

    illumination_edge/run.sh phase45_diag.py rule3   # real curves: recall read off at m-confusion 0.1 / 0.2 / 0.3
    illumination_edge/run.sh phase45_diag.py leak    # geom_v1_1 leak check on the real i pairs (+ montage)
    illumination_edge/run.sh phase45_diag.py isd     # ISD-error characterization on the real i pairs
    illumination_edge/run.sh phase45_diag.py gate    # two-hypothesis direction gate sweep (synthetic + real)
    illumination_edge/run.sh phase45_diag.py all
Outputs: outputs/scores/phase45/<cmd>.md (+ .json, montage PNG).

Comparison rule (user, Phase 4.5 review): every method is a curve (one threshold swept); recall on the real i+b
pairs is read off each curve at fixed real m-confusion levels (m-pair illumination rate 0.1, 0.2, 0.3) by linear
interpolation along the curve (recall made non-decreasing in confusion: the upper envelope). A level outside the
curve's range is "not reached" (no extrapolation). 95 % CIs: 2000 resamples of the 10 images (seed 0), the whole
curve recomputed per resample; "reach" = share of resamples in which the level is inside the curve. Paired
differences use the same resamples. No operating point is chosen on real pairs.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

import common as C
import operating_curves as OC
import pairs_score as PS

OUT = C.OUT / "scores" / f"phase45{PS.snap_suffix()}"
FROZEN = PS.snapshot()[1]["json"]
FROZEN_CSV = PS.snapshot()[1]["csv"]
LEVELS = (0.1, 0.2, 0.3)
E_GRID = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0]
P5_E = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0]      # Phase 5 contour-strength sweep (det/p5_sweep)
R_GRID = [1.4, 1.5, 1.6, 1.8, 2.0, 2.3, 2.7, 3.2, 4.0, 5.0, 6.5, 8.0, 10.0, 14.0]
G = np.ones(3) / np.sqrt(3)


def p4_params(**kw):
    return dict(json.loads((C.OUT / "p4" / "params.json").read_text()), **kw)


def method_families():
    """{method name: [(fam, x, P), ...]} - each method's real curve."""
    P, P2 = p4_params(), p4_params(k=2.0)
    return {
        "step_raw (r)": [("step:r", x, None) for x in R_GRID],
        "ref_w0.5 (r)": [("ref:r", x, None) for x in R_GRID],
        "ref without geom (r)": [("refnogeom:r", x, None) for x in R_GRID],
        "p4 (E)": [("p4:E", x, dict(P, lo=x, hi=x)) for x in E_GRID],
        "p4 k=2 (E)": [("p4k2:E", x, dict(P2, lo=x, hi=x)) for x in E_GRID],
        "p4 + geom (E)": [("p4+geom:E", x, dict(P, lo=x, hi=x)) for x in E_GRID],
        "p5 illum (e_c)": [("p5:e", x, dict(dir=f"p5_sweep/e{x:g}")) for x in P5_E],
        "p5 illum+amb (e_c)": [("p5c:e", x, dict(dir=f"p5_sweep/e{x:g}", cand=True)) for x in P5_E],
    }


def real_rows(fams, workers=8):
    rows = []
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for res in ex.map(partial(OC.eval_real, fams=fams), [p.stem for p in C.list_images()]):
            rows += res
    return rows


def curve_arrays(rows, fam):
    xs = sorted({r["x"] for r in rows if r["fam"] == fam})
    stems = sorted({r["stem"] for r in rows})
    A = {k: np.zeros((len(xs), len(stems), 2)) for k in ("real_ib", "real_m")}
    for r in rows:
        if r["fam"] == fam and r["set"] in A:
            A[r["set"]][xs.index(r["x"]), stems.index(r["stem"])] = (r["hit"], r["n"])
    return xs, stems, A


def read_level(ib, m, level):
    """ib, m: (n_points, 2) pooled (hit, n). Recall at m-confusion `level` on the upper envelope, or nan."""
    rec, conf = ib[:, 0] / np.maximum(ib[:, 1], 1), m[:, 0] / np.maximum(m[:, 1], 1)
    o = np.argsort(conf, kind="stable")
    c, r = conf[o], np.maximum.accumulate(rec[o])
    if level < c[0] - 1e-12 or level > c[-1] + 1e-12:
        return np.nan
    return float(np.interp(level, c, r))


def rule3_table(rows, fams_by_method, reps=2000, compare=None):
    stems = sorted({r["stem"] for r in rows})
    idx = np.random.default_rng(0).integers(0, len(stems), (reps, len(stems)))
    res, boot = {}, {}
    for name, fams in fams_by_method.items():
        fam = fams[0][0]
        xs, _, A = curve_arrays(rows, fam)
        ib, m = A["real_ib"], A["real_m"]
        full = {L: read_level(ib.sum(1), m.sum(1), L) for L in LEVELS}
        bs = {L: np.array([read_level(ib[:, k].sum(1), m[:, k].sum(1), L) for k in idx]) for L in LEVELS}
        boot[name] = bs
        rec0, conf0 = ib.sum(1)[:, 0] / ib.sum(1)[:, 1], m.sum(1)[:, 0] / m.sum(1)[:, 1]
        res[name] = dict(range_conf=[round(float(conf0.min()), 3), round(float(conf0.max()), 3)],
                         points=[dict(x=x, recall=round(float(a), 4), m_conf=round(float(b), 4)) for x, a, b in zip(xs, rec0, conf0)],
                         **{str(L): dict(recall=None if np.isnan(full[L]) else round(full[L], 4),
                                         ci=PS.ci(bs[L][np.isfinite(bs[L])]) if np.isfinite(bs[L]).any() else None,
                                         reach=round(float(np.isfinite(bs[L]).mean()), 3)) for L in LEVELS})
    diffs = {}
    for a, b in (compare or []):
        for L in LEVELS:
            d = boot[a][L] - boot[b][L]
            ok = np.isfinite(d)
            fa, fb = res[a][str(L)]["recall"], res[b][str(L)]["recall"]
            diffs[f"{a} - {b} @ {L}"] = dict(diff=None if fa is None or fb is None else round(fa - fb, 4),
                                            ci=PS.ci(d[ok]) if ok.any() else None, reach=round(float(ok.mean()), 3))
    return res, diffs


def rule3_md(res, diffs, title):
    L = [f"### {title}", "", "| method (swept threshold) | m-confusion range of the curve | recall @ m 0.1 [CI] (reach) | "
         "@ 0.2 | @ 0.3 |", "|---|---|---|---|---|"]
    for name, r in res.items():
        cells = []
        for lv in LEVELS:
            v = r[str(lv)]
            cells.append("not reached" if v["recall"] is None else f"{v['recall']:.3f} {v['ci']} ({v['reach']:.2f})")
        L.append(f"| {name} | {r['range_conf']} | " + " | ".join(cells) + " |")
    if diffs:
        L += ["", "| paired difference | value [CI] (reach) |", "|---|---|"]
        for k, v in diffs.items():
            L.append(f"| {k} | " + ("not reached" if v["diff"] is None else f"{v['diff']:+.3f} {v['ci']} ({v['reach']:.2f})") + " |")
    return L


# ---------------------------------------------------------------- rule 3
def cmd_rule3(args):
    fb = method_families()
    rows = real_rows([f for fams in fb.values() for f in fams], args.workers)
    CMP = [("p4 (E)", "ref without geom (r)"), ("p4 + geom (E)", "ref_w0.5 (r)"), ("p4 (E)", "step_raw (r)"),
           ("p4 k=2 (E)", "p4 (E)"), ("p5 illum (e_c)", "p4 (E)"), ("p5 illum+amb (e_c)", "p4 (E)"),
           ("p5 illum+amb (e_c)", "ref without geom (r)")]
    res, diffs = rule3_table(rows, fb, compare=CMP)
    L = ["# Rule 3: recall on real i+b pairs at fixed real m-confusion", "",
         "Frozen snapshot, all pairs, unweighted, centre rule. Phase 4 detections = illum OR ambiguous. ref:r / step:r "
         "sweep the step-contrast threshold r (1.4 = default) upward only, so the reference curves end at their default "
         "confusion. Phase 4 curves sweep lo = hi = E.", ""]
    L += rule3_md(res, diffs, "All methods, all images")
    rows_x = [r for r in rows if r["stem"] != "taiwei_cui_084"]
    res_x, diffs_x = rule3_table(rows_x, fb, compare=CMP)
    L += [""] + rule3_md(res_x, diffs_x, "All methods, without taiwei_cui_084 (9 images)")
    res = dict(all=res, without_084=res_x)
    diffs = dict(all=diffs, without_084=diffs_x)
    (OUT / "rule3.json").write_text(json.dumps(dict(results=res, diffs=diffs), indent=1))
    (OUT / "rule3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- leak check
def logb_profile(p, ra, ca, rb, cb):
    L = float(np.hypot(rb - ra, cb - ca))
    u = np.array([rb - ra, cb - ca]) / L
    s = np.arange(0, L + 1e-9, 0.5)
    lb = p.mean(-1).astype(np.float32)
    f = cv2.remap(lb, (ca + s * u[1]).astype(np.float32)[None], (ra + s * u[0]).astype(np.float32)[None],
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
    g = np.abs(np.gradient(ndi.gaussian_filter1d(f, 2.0)))
    inner = np.flatnonzero((s >= 2) & (s <= L - 2))
    ib = inner[np.argmax(g[inner])] if len(inner) else int(np.argmax(g))
    return s, u, float(s[ib])


def cmd_leak(args):
    frozen = json.loads(FROZEN.read_text())
    pairs = [q for q in frozen["pairs"] if q["type"] == "i"]
    data = {}
    rows = []
    for q in pairs:
        st = q["image"]
        if st not in data:
            img = C.load_rgb(C.IMAGE_DIR / f"{st}.tif")
            w, _ = C.load_geom(st, img.shape)
            data[st] = (img, C.log_rgb(img), C.dist_to(w < 0.5), w)
        img, p, D, w = data[st]
        s, u, sb = logb_profile(p, q["a_row"], q["a_col"], q["b_row"], q["b_col"])
        pts = np.stack([q["a_row"] + s * u[0], q["a_col"] + s * u[1]], 1)
        dval = ndi.map_coordinates(D, pts.T, order=0, mode="nearest")
        pr, pc = q["a_row"] + sb * u[0], q["a_col"] + sb * u[1]
        leak = bool(ndi.map_coordinates(D, [[pr], [pc]], order=0)[0] <= 2)
        far = np.abs(s - sb) > 4
        rows.append(dict(t=q["t"], image=st, patch_ok=bool(q.get("patch_ok")), leak=leak,
                         else_frac=float((dval[far] <= 2).mean()) if far.any() else np.nan,
                         else_any=bool((dval[far] <= 2).any()) if far.any() else False, pr=pr, pc=pc,
                         w_at=float(w[int(round(pr)), int(round(pc))])))
    L = ["# geom_v1_1 leak check on the real i pairs (frozen snapshot)", "",
         "Step location = maximum |gradient| of log brightness (mean log RGB) along the A-B segment (sampled every 0.5 px, "
         "smoothed sigma 1 px, inside [2, L-2]). Leak = a w < 0.5 pixel within 2 px of that location. Elsewhere = the "
         "share of segment points more than 4 px from the step location that are within 2 px of a w < 0.5 pixel "
         "(mean over pairs), and the share of pairs with any such point.", "",
         "| image | i pairs | leak at the step | elsewhere: share of points | elsewhere: pairs with any | patch_ok: leak |",
         "|---|---|---|---|---|---|"]
    for st in sorted({r["image"] for r in rows}) + ["all"]:
        R = [r for r in rows if st == "all" or r["image"] == st]
        Rok = [r for r in R if r["patch_ok"]]
        L.append(f"| {st} | {len(R)} | {np.mean([r['leak'] for r in R]):.3f} | {np.nanmean([r['else_frac'] for r in R]):.3f} | "
                 f"{np.mean([r['else_any'] for r in R]):.3f} | " +
                 (f"{np.mean([r['leak'] for r in Rok]):.3f} (n={len(Rok)})" if Rok else "-") + " |")
    lk = [r for r in rows if r["leak"]]
    L += ["", f"w at the step location for leak cases: median {np.median([r['w_at'] for r in lk]):.3f}, "
          f"share with w < 0.5 exactly at the step {np.mean([r['w_at'] < 0.5 for r in lk]):.3f}."]
    # montage of 30 random leak cases
    rng = np.random.default_rng(0)
    sel = [lk[i] for i in rng.permutation(len(lk))[:30]]
    tiles = []
    for r in sel:
        img, p, D, w = data[r["image"]]
        q = next(x for x in pairs if x["t"] == r["t"])
        cr, cc, h = int(round(r["pr"])), int(round(r["pc"])), 36
        H, W = w.shape
        r0, c0 = min(max(cr - h, 0), H - 2 * h), min(max(cc - h, 0), W - 2 * h)
        crop = C.tone(img[r0:r0 + 2 * h, c0:c0 + 2 * h], pct=99.0).astype(np.float32)
        mk = (w[r0:r0 + 2 * h, c0:c0 + 2 * h] < 0.5)
        crop[mk] = 0.55 * crop[mk] + 0.45 * np.array([255, 40, 40])
        t = cv2.resize(crop.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)[..., ::-1].copy()
        P = lambda rr, cc_: (int((cc_ - c0 + 0.5) * 3), int((rr - r0 + 0.5) * 3))
        cv2.line(t, P(q["a_row"], q["a_col"]), P(q["b_row"], q["b_col"]), (0, 230, 255), 1, cv2.LINE_AA)
        cv2.circle(t, P(r["pr"], r["pc"]), 5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(t, f"{r['image'][-3:]} w={r['w_at']:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    mont = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(OUT / "leak_montage.png"), mont)
    L += ["", "Montage (`leak_montage.png`): 30 random leak cases, 72x72 px crops x3 (tone-mapped per crop); red tint = w < 0.5, "
          "yellow = the A-B segment, green circle = the step location; label = image and w at the step."]
    (OUT / "leak.json").write_text(json.dumps([{k: v for k, v in r.items()} for r in rows], indent=1, default=float))
    (OUT / "leak.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- ISD error characterization
def decompose(m, n):
    """Signed angles (deg) of m relative to n: toward neutral g (+ = m closer to neutral) and perpendicular."""
    eg = G - (G @ n) * n
    eg /= np.linalg.norm(eg)
    ep = np.cross(n, eg)
    mt = m - (m @ n) * n
    c = m @ n
    return (float(np.degrees(np.arctan2(mt @ eg, c))), float(np.degrees(np.arctan2(mt @ ep, c))),
            float(np.degrees(np.arccos(np.clip(c, -1, 1)))))


def cmd_isd(args):
    frozen = json.loads(FROZEN.read_text())
    ok = {str(q["t"]): bool(q.get("patch_ok")) for q in frozen["pairs"]}
    with open(FROZEN_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["type"] == "i"]
    isd, geomd = {}, {}
    recs = []
    for r in rows:
        st = r["image"]
        if st not in isd:
            isd[st] = C.load_isd(st).astype(np.float64)
            w, _ = C.load_geom(st, isd[st].shape)
            geomd[st] = C.dist_to(w < 0.5)
        dp = np.array([float(r[f"dp_{c}"]) for c in "RGB"])
        m = dp / np.linalg.norm(dp)
        ar, ac, br, bc = (int(r[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        mr, mc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
        out = dict(image=st, patch_ok=ok.get(r["t"], False), step=float(np.linalg.norm(dp)),
                   dist_geom=float(geomd[st][mr, mc]))
        for loc, (rr, cc) in (("mid", (mr, mc)), ("A", (ar, ac)), ("B", (br, bc))):
            n = isd[st][rr, cc] / np.linalg.norm(isd[st][rr, cc])
            ag, ap, tot = decompose(m, n)
            out.update({f"{loc}_g": ag, f"{loc}_perp": ap, f"{loc}_tot": tot})
            if loc == "mid":
                out["theta"] = float(np.degrees(np.arccos(np.clip(n @ G, -1, 1))))
        recs.append(out)
    L = ["# ISD-error characterization (real i pairs, frozen snapshot, resize-512 map)", "",
         "m = unit step A - B (patch medians of log RGB; eq. 3), n = map ISD (midpoint unless stated). angle(m, n) is "
         "split into a signed component toward neutral g (+ = the measured ISD m is closer to neutral than the map) and "
         "a signed component perpendicular to the n-g direction. Bias share = share of the mean squared component "
         "removed by subtracting each image's mean component (i.e. sum_i n_i mu_i^2 / sum e^2).", ""]
    for scope in ("all", "patch_ok"):
        R = [x for x in recs if scope == "all" or x["patch_ok"]]
        L += [f"## {scope} (n = {len(R)})", "",
              "| image | n | theta = angle(n, g) | toward-g: median [IQR] | toward-g mean | perp: median [IQR] | perp mean | "
              "total median: mid / A / B |", "|---|---|---|---|---|---|---|---|"]
        for st in sorted({x["image"] for x in R}) + ["all"]:
            S = [x for x in R if st == "all" or x["image"] == st]
            q = lambda k: np.percentile([x[k] for x in S], [50, 25, 75]).round(2).tolist()
            L.append(f"| {st} | {len(S)} | {np.median([x['theta'] for x in S]):.2f} | {q('mid_g')[0]} [{q('mid_g')[1]}, {q('mid_g')[2]}] | "
                     f"{np.mean([x['mid_g'] for x in S]):+.2f} | {q('mid_perp')[0]} [{q('mid_perp')[1]}, {q('mid_perp')[2]}] | "
                     f"{np.mean([x['mid_perp'] for x in S]):+.2f} | {np.median([x['mid_tot'] for x in S]):.2f} / "
                     f"{np.median([x['A_tot'] for x in S]):.2f} / {np.median([x['B_tot'] for x in S]):.2f} |")
        stems = sorted({x["image"] for x in R})
        share = {}
        for comp in ("mid_g", "mid_perp"):
            e = np.array([x[comp] for x in R])
            mu = {s: np.mean([x[comp] for x in R if x["image"] == s]) for s in stems}
            share[comp] = sum(sum(1 for x in R if x["image"] == s) * mu[s] ** 2 for s in stems) / np.sum(e ** 2)
        e2 = np.sum([x["mid_g"] ** 2 + x["mid_perp"] ** 2 for x in R])
        comb = sum(sum(1 for x in R if x["image"] == s) * (np.mean([x["mid_g"] for x in R if x["image"] == s]) ** 2 +
                                                          np.mean([x["mid_perp"] for x in R if x["image"] == s]) ** 2)
                   for s in stems) / e2
        L += ["", f"Mean squared error explained by a per-image mean bias: toward-g {share['mid_g']:.2f}, perp "
              f"{share['mid_perp']:.2f}, combined {comb:.2f}. Global means: toward-g {np.mean([x['mid_g'] for x in R]):+.2f} deg, "
              f"perp {np.mean([x['mid_perp'] for x in R]):+.2f} deg.", "",
              "Spearman correlations (per pair):", ""]
        for a, b in (("mid_tot", "theta"), ("mid_g", "theta"), ("mid_tot", "dist_geom"), ("mid_tot", "step"),
                     ("mid_g", "step")):
            rho, pv = spearmanr([x[a] for x in R], [x[b] for x in R])
            L.append(f"- {a} vs {b}: rho {rho:+.2f} (p {pv:.2g})")
        img_mean = [(np.mean([x["mid_g"] for x in R if x["image"] == s]), np.median([x["theta"] for x in R if x["image"] == s]))
                    for s in stems]
        rho, pv = spearmanr([a for a, _ in img_mean], [b for _, b in img_mean])
        L.append(f"- per-image mean toward-g vs per-image theta (n = {len(stems)}): rho {rho:+.2f} (p {pv:.2g})")
        L += ["", "| distance to nearest w < 0.5 (px) | n | total median | toward-g median |", "|---|---|---|---|"]
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)):
            S = [x for x in R if lo <= x["dist_geom"] < hi]
            if S:
                L.append(f"| [{lo}, {hi if hi < 1e9 else 'inf'}) | {len(S)} | {np.median([x['mid_tot'] for x in S]):.2f} | "
                         f"{np.median([x['mid_g'] for x in S]):+.2f} |")
        qs = np.percentile([x["step"] for x in R], [0, 25, 50, 75, 100])
        L += ["", "| step size |dp| (log) | n | total median | toward-g median |", "|---|---|---|---|"]
        for lo, hi in zip(qs[:-1], qs[1:]):
            S = [x for x in R if lo <= x["step"] <= hi]
            L.append(f"| [{lo:.2f}, {hi:.2f}] | {len(S)} | {np.median([x['mid_tot'] for x in S]):.2f} | "
                     f"{np.median([x['mid_g'] for x in S]):+.2f} |")
        L.append("")
    (OUT / "isd.json").write_text(json.dumps(recs, indent=1))
    (OUT / "isd.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- two-hypothesis direction gate
def cmd_gate(args):
    cfgs = [(c, mg) for c in (3.4, 5.0, 6.0, 8.0) for mg in (0.0, 1.0, 2.0)]
    base = p4_params()
    point_fams = [("p4:E", 4.0, base)] + [(f"gate c{c:g} m{mg:g}:E", 4.0, dict(base, gate_c=c, gate_margin=mg)) for c, mg in cfgs]
    with open(OC.B2 / "manifest.csv") as f:
        v2 = [r for r in csv.DictReader(f) if r["set"] == "base"]
    jobs_s = [(str(OC.ST_L), r) for r in csv.DictReader(open(OC.ST_L / "manifest.csv"))] + \
             [(str(OC.ST_C), r) for r in csv.DictReader(open(OC.ST_C / "manifest.csv"))]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for res in ex.map(partial(OC.eval_v2, fams=point_fams), v2):
            rows += res
        for res in ex.map(partial(OC.eval_stress, fams=point_fams), jobs_s):
            rows += res
    fb = {"p4 (E), signature 1 as tuned": [("p4:E", x, dict(base, lo=x, hi=x)) for x in E_GRID]}
    for c, mg in cfgs:
        fb[f"gate c={c:g} margin={mg:g} (E)"] = [(f"gate c{c:g} m{mg:g}:E", x, dict(base, lo=x, hi=x, gate_c=c, gate_margin=mg))
                                                 for x in E_GRID]
    rrows = real_rows([f for fams in fb.values() for f in fams], args.workers)
    res, diffs = rule3_table(rrows, fb, compare=[(k, "p4 (E), signature 1 as tuned") for k in list(fb)[1:]])
    L = ["# Two-hypothesis direction gate (diagnostic; nothing re-tuned)", "",
         "Gate: illumination if angle(m, n) <= c and angle(m, g) - angle(m, n) >= margin, m = the measured step direction "
         "of the half-disk pair (orientation of max E), replacing signature 1 and the neutral/ambiguous rule; every other "
         "Phase 4 parameter as tuned. Synthetic numbers at the tuned E = 4.", "",
         "| config | v2 recall | v2 FA/1k | synthetic material-edge illum (lightness, albedo) | coincident recall | "
         "shadow-only recall |", "|---|---|---|---|---|---|"]
    for fam, _, _ in point_fams:
        g = lambda st: OC.pooled(rows, st, fam, 4.0)[0]
        Rv = [r for r in rows if r["set"] == "v2" and r["fam"] == fam]
        Rc = [r for r in rows if r["set"] in ("lightness", "albedo") and r["fam"] == fam]
        L.append(f"| {fam.split(':')[0]} | {g('v2'):.3f} | {1000 * sum(r['fa'] for r in Rv) / sum(r['n'] for r in Rv):.0f} | "
                 f"{sum(r['hit'] for r in Rc) / sum(r['n'] for r in Rc):.3f} ({g('lightness'):.3f}, {g('albedo'):.3f}) | "
                 f"{g('coincident'):.3f} | {g('shadow'):.3f} |")
    L += [""] + rule3_md(res, diffs, "Real pairs, rule 3 (each config swept over E), all images")
    rx = [r for r in rrows if r["stem"] != "taiwei_cui_084"]
    res_x, diffs_x = rule3_table(rx, fb, compare=[(k, "p4 (E), signature 1 as tuned") for k in list(fb)[1:]])
    L += [""] + rule3_md(res_x, {}, "Real pairs, rule 3, without taiwei_cui_084")
    res, diffs = dict(all=res, without_084=res_x), dict(all=diffs, without_084=diffs_x)
    (OUT / "gate.json").write_text(json.dumps(dict(results=res, diffs=diffs), indent=1))
    (OUT / "gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["rule3", "leak", "isd", "gate", "all"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ("rule3", "leak", "isd", "gate"):
        if args.cmd in (c, "all"):
            dict(rule3=cmd_rule3, leak=cmd_leak, isd=cmd_isd, gate=cmd_gate)[c](args)


if __name__ == "__main__":
    main()
