#!/usr/bin/env python3
"""Step 1 of the failure walkthrough: QUEUE.md A-C tables, E case diagnostics, check set F1-F24 (descriptive).

    illumination_edge/run.sh walkthrough.py step1      (after walkthrough.py cache and desc)
Writes walkthrough/step1/tables.md, cases.md, checkset.md and fig/*.png. Nothing here changes a detector or a label.
"""

import json
import math
import os
from collections import Counter

import cv2
import numpy as np

import common as C
import walkthrough as W

S1 = W.DOC / "step1"
FIG = S1 / "fig"
CHECK = [("F1", None, "R-ADD (its i pairs)"), ("F2", "1794176887209", "R-THIN"), ("F3", "1794165862685", "P-COLOURBLIND"),
         ("F4", "1794165859549", "P-OFFSET + P-LATENT"), ("F5", "1794165809557", "P-DARK + P-LATENT"),
         ("F6", "1794165888815", "P-PATCH"), ("F7", "1794165890548", "P-PATCH"), ("F9", "1794165901805", "P-PATCH"),
         ("F8", "1794165904072", "P-FAR"), ("F10", "1794165897383", "P-FAR + P-LABEL?"), ("F11", "1794177217055", "R-COINC"),
         ("F12", "1794166338440", "R-OFFSET + R-ADD"), ("F13", "1794166046021", "R-THIN"), ("F14", "1794171635191", "P-OFFSET"),
         ("F15", "1794171617879", "P-SAT"), ("F19", "1794171615774", "P-SAT"), ("F16", "1794171638908", "P-GATING"),
         ("F17", "1794166370214", "P-GATING"), ("F18", "1794166372733", "P-GATING"), ("F20", "1794166422173", "P-COLOURBLIND"),
         ("F21", "1794166444532", "P-COLOURBLIND"), ("F22", "1794171590032", "P-SEAM"), ("F23", "1794171588342", "P-SEAM"),
         ("F24", "1794166135247", "P-SEAM")]
WALL = ((309.0, 800.0), (243.0, 960.0))          # (row, col) endpoints of the 084 wall shadow edge


def load():
    R = {s: json.loads((W.OUT / f"desc_{s}.json").read_text()) for s in ("dev", "heldout")}
    return R


def pairs_dev():
    os.environ["PAIRS_SNAPSHOT"] = "v2"
    import pairs_score as PS
    return {q["t"]: q for q in PS.read_pairs(PS.snapshot()[1]["csv"])}


def item7(r):
    """Subtraction-failure class (QUEUE item 7, definitions as given) for an m confusion at the boundary."""
    if r["sat_touch"]:
        return "(o) saturation"
    if r["det_class"] == "no chroma evidence":
        return "(i) no chroma evidence"
    if r["fine_D"] >= W.HI and not r["support"]:
        return "(ii) coarse gating"
    if r["mat_offset"] is not None and 2 < r["mat_offset"] <= 5:
        return "(iii) offset"
    return "(iv) other"


def share(X, f):
    if not X:
        return "n/a"
    w = sum(r["w4"] for r in X)
    k = [r for r in X if f(r)]
    return f"{len(k)} ({len(k) / len(X):.2f} / {sum(r['w4'] for r in k) / max(w, 1e-12):.2f})"


def q3(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return "n/a"
    a = np.percentile(x, [25, 50, 75])
    return f"{a[1]:.1f} [{a[0]:.1f}, {a[2]:.1f}] (n {len(x)})"


# ---------------------------------------------------------------- tables A-C
def tables(D):
    L = ["# Step 1 tables (QUEUE.md A-C; descriptive)", "",
         "Counts with (unweighted share / |s(4)|-weighted share). dev = 10 original dev images, v2 snapshot (development set); "
         "held-out = the 15 scored images (spent). Every number is computed from `outputs/walkthrough/desc_<set>.json`.", ""]
    for name in ("dev", "heldout"):
        for lab, R in W.scopes(name, D[name]["recs"]):
            miss = [r for r in R if r["failure"] == "recall"]
            ib = [r for r in R if r["type"] != "m"]
            L += [f"## {lab}", "", "### A1. Recall misses split (i/b not hit)", "",
                  "| split | count (share of misses: unweighted / weighted) |", "|---|---|"]
            for k in ("removed by material subtraction", "fired nearby, gap or offset (1-3 px)", "did not fire (> 3 px)"):
                L.append(f"| {k} | {share(miss, lambda r, k=k: r['miss_split'] == k)} |")
            L += ["", "### A2. Thin-band descriptors (i/b pairs)", "",
                  "| | hits | misses |", "|---|---|---|",
                  f"| band width w (erf fit), median [IQR] | {q3([r['band_w_fit'] for r in ib if r['hit']])} | {q3([r['band_w_fit'] for r in miss])} |",
                  f"| \\|s(8)\\|/\\|s(2)\\|, median [IQR] | {q3([r['ratio82'] for r in ib if r['hit']])} | {q3([r['ratio82'] for r in miss])} |"]
            for th in (0.3, 0.4, 0.5):
                L.append(f"| thin at ratio < {th} | {share([r for r in ib if r['hit']], lambda r, th=th: r['ratio82'] < th)} | {share(miss, lambda r, th=th: r['ratio82'] < th)} |")
            L += [f"| w < 2 sigma* = 8 px | {share([r for r in ib if r['hit']], lambda r: r['band_w_fit'] is not None and r['band_w_fit'] < 8)} | "
                  f"{share(miss, lambda r: r['band_w_fit'] is not None and r['band_w_fit'] < 8)} |",
                  f"| thin (classifier rule) | {share([r for r in ib if r['hit']], W.thin_of)} | {share(miss, W.thin_of)} |",
                  f"| polarity dark band / bright band / step | " + " / ".join(str(sum(r['polarity'] == p for r in ib if r['hit'])) for p in ('dark band', 'bright band', 'step')) +
                  " | " + " / ".join(str(sum(r['polarity'] == p for r in miss)) for p in ('dark band', 'bright band', 'step')) + " |",
                  f"| paired-edge flag | {share([r for r in ib if r['hit']], lambda r: r['paired_edge'])} | {share(miss, lambda r: r['paired_edge'])} |", "",
                  "Misses: thin x split", "", "| split | thin (rule) | w < 8 px | median w |", "|---|---|---|---|"]
            for k in ("removed by material subtraction", "fired nearby, gap or offset (1-3 px)", "did not fire (> 3 px)"):
                X = [r for r in miss if r["miss_split"] == k]
                L.append(f"| {k} | {share(X, W.thin_of)} | {share(X, lambda r: r['band_w_fit'] is not None and r['band_w_fit'] < 8)} | {q3([r['band_w_fit'] for r in X])} |")
            m = [r for r in R if r["type"] == "m"]
            conf = [r for r in m if r["called"]]
            bnd = [r for r in conf if r["at_boundary"]]
            L += ["", "### B3/B5. Harm (share of all m pairs)", "", *W.MHDR, W.mrow("all", W.metrics(R)), "",
                  f"Standalone boundary confusion (no geometric cover) {share(m, lambda r: r['called'] and r['at_boundary'])} vs harm now: zone "
                  f"{share(m, lambda r: r['harmful'])}, strict {share(m, lambda r: r['harmful_strict'])}, weight-based {share(m, lambda r: r['harm_weight'])}; "
                  f"latent (at the boundary, covered by geometry) {share(m, lambda r: r['called'] and r['at_boundary'] and r['geom_cover'])}.", "",
                  "### B4. Geometry relaxes the m boundary (geom w < 0.5 within 2 px of the located boundary), by channel", "",
                  "| | all m pairs | m confused at the boundary |", "|---|---|---|",
                  f"| any channel | {share(m, lambda r: r['geom_zone'])} | {share(bnd, lambda r: r['geom_zone'])} |"]
            for chn in ("depth", "fold", "laplacian"):
                L.append(f"| {chn} | {share(m, lambda r, c=chn: c in r['geom_channels'])} | {share(bnd, lambda r, c=chn: c in r['geom_channels'])} |")
            L.append(f"| laplacian only | {share(m, lambda r: r['geom_channels'] == ['laplacian'])} | {share(bnd, lambda r: r['geom_channels'] == ['laplacian'])} |")
            L += ["", "### B6. Detector-based class (pair chroma gap / floor) x angle class, m confusions at the boundary", "",
                  "| | dark/noisy | lightness-like | chromatic |", "|---|---|---|---|"]
            for dc in ("no chroma evidence", "weak evidence", "evidence present"):
                L.append(f"| {dc} | " + " | ".join(str(sum(r['det_class'] == dc and r['angle_class'] == ac for r in bnd)) for ac in ("dark/noisy", "lightness-like", "chromatic")) + " |")
            L.append(f"\nSame with the detector's own fine D at the boundary (lo 2 / hi 4): " +
                     "; ".join(f"{dc} {sum(r['det_class_fine'] == dc for r in bnd)}" for dc in ("no chroma evidence", "weak evidence", "evidence present")) + ".")
            L += ["", "### B7. Subtraction-failure class (m confusions at the boundary; order o, i, ii, iii, iv)", "",
                  "| class | count (share / weighted) | harmful (zone) |", "|---|---|---|"]
            for c in ("(o) saturation", "(i) no chroma evidence", "(ii) coarse gating", "(iii) offset", "(iv) other"):
                X = [r for r in bnd if item7(r) == c]
                L.append(f"| {c} | {share(bnd, lambda r, c=c: item7(r) == c)} | {sum(r['harmful'] for r in X)} |")
            g = [r for r in bnd if item7(r) == "(ii) coarse gating"]
            o = [r for r in bnd if item7(r) == "(iii) offset"]
            L.append(f"\n(ii) band width median [IQR]: {q3([r['band_w_fit'] for r in g])}. Offset distribution, all at-boundary confusions with a "
                     f"material edge within 8 px: " + ", ".join(f"{lo}-{hi} px {sum(1 for r in bnd if r['mat_offset'] is not None and lo < r['mat_offset'] <= hi)}"
                                                             for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 8))) + ".")
            L += ["", "### B8. Subtraction radius 2 / 3 / 4 px and orientation-aware (parallel material contour within 4 px, < 20 deg)", "", *W.MHDR]
            for k, nm in (("r2", "radius 2 (frozen)"), ("r3", "radius 3"), ("r4", "radius 4"), ("orient", "radius 2 + parallel within 4 px")):
                L.append(W.mrow(nm, W.metrics(R, k)))
            L += ["", "### C9. Confusion three ways", "", "| m set | n | any-m confusion | boundary confusion | harmful zone | harmful strict |", "|---|---|---|---|---|---|"]
            for nm, X, key in (("all m pairs", m, None), ("patch_ok only", [r for r in m if r["patch_ok"]], None), ("detections inside patches excluded", m, "nopatch")):
                g_ = (lambda r, k: r[key][k]) if key else (lambda r, k: r[k] if k != "at_boundary" else r["called"] and r["at_boundary"])
                L.append(f"| {nm} | {len(X)} | {share(X, lambda r: g_(r, 'called'))} | {share(X, lambda r: g_(r, 'at_boundary'))} | "
                         f"{share(X, lambda r: g_(r, 'harmful'))} | {share(X, lambda r: g_(r, 'harmful_strict'))} |")
            L += ["", "### C10-C12. Metrics with and without cluttered / far-field / saturation-touching pairs", "", *W.MHDR,
                  W.mrow("all", W.metrics(R))]
            for nm, f in (("without cluttered (top decile raw-step density)", lambda r: not r["cluttered"]),
                          ("without far field (depth pct >= 90)", lambda r: not r["far90"]),
                          ("without far field (depth pct >= 80)", lambda r: not r["far80"]),
                          ("without saturation-touching", lambda r: not r["sat_touch"]),
                          ("only cluttered", lambda r: r["cluttered"]), ("only far field (>= 90)", lambda r: r["far90"]),
                          ("only saturation-touching", lambda r: r["sat_touch"])):
                L.append(W.mrow(nm, W.metrics([r for r in R if f(r)])))
            nanp = [r for r in R if r["angle_nan"]]
            L += ["", f"Pairs without an export QC angle: {len(nanp)}; of these saturation-touching {sum(r['sat_touch'] for r in nanp)}, "
                      f"with a patch >= 50% saturated {sum(max(r['sat_A'], r['sat_B']) >= 0.5 for r in nanp)}. Saturation-touching pairs with an angle: "
                      f"{sum(r['sat_touch'] and not r['angle_nan'] for r in R)}.", ""]
        L += [f"### C12. Share of step - material illumination pixels within 2 px of saturated pixels ({name})", "",
              "| image | illum px | share near saturation |", "|---|---|---|"]
        for im in D[name]["images"]:
            L.append(f"| {im['stem']} | {im['n_il']} | {im['sat_share']:.3f} |")
        L.append("")
    (S1 / "tables.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- profile figures
def profile_fig(name, q, r, path, ext=16.0, title=""):
    cfg = W.set_config(name)
    st = q["image"]
    import pairs_score as PS
    H, Wd = C.load_rgb(cfg["img"][st]).shape[:2]
    pr = W.load_probe(st, (H, Wd))
    t, rr, cc = W.line_samples(q, ext, step=0.25)
    a, b, Lseg, u = W.geo(q)
    Lp = W.samp(pr["L"].astype(np.float64), rr, cc)
    marks = []
    for m_, lab, col in ((np.load(cfg["raw"] / f"{st}.npz")["illum"], "raw", (0, 170, 220)),
                         (np.load(cfg["det"] / f"{st}.npz")["illum"], "s-m", (0, 120, 255)),
                         (np.load(cfg["det"] / f"{st}.npz")["material"], "mat", (220, 160, 0))):
        rr_, cc_, t_, _ = W.band_pixels(q, (H, Wd), tol=1.0, ext=ext)
        on = m_.astype(bool)[rr_, cc_]
        ts = np.sort(t_[on])
        if len(ts):
            for g in np.split(ts, np.flatnonzero(np.diff(ts) > 2) + 1):
                marks.append((float(np.mean(g)), lab, col))
    vl = marks + [(0.0, "A", (0, 150, 0)), (Lseg, "B", (150, 0, 150)), (r["edge_pos"], "edge", (0, 0, 0))]
    plot([("log luma L", t, Lp, (40, 40, 40))], FIG / "_a.png", f"{title} {st} t={q['t']} ({q['type']}): log luma along the segment",
         "t along A->B (px)", vlines=vl)
    ser, hl = [], [(math.log(W.R_STEP), "ln 1.4 (step test)", (0, 0, 200))]
    cols = {2: (0, 120, 255), 4: (0, 180, 0), 8: (200, 0, 0), 16: (120, 0, 160)}
    for sg in (2, 4, 8, 16):
        a_ = max(sg, 4.0)
        d = 3 * a_
        Sa = pr[f"Sa_{sg}"].astype(np.float64)
        P_ = W.samp(Sa, rr + d * u[0], cc + d * u[1])
        Q_ = W.samp(Sa, rr - d * u[0], cc - d * u[1])
        ser.append((f"step test s{sg} (d={d:.0f})", t, np.abs(P_ - Q_), cols[sg]))
    plot(ser, FIG / "_b.png", "two-sided step test |Sa(p+du) - Sa(p-du)| with the segment as normal", "t (px)", vlines=vl, hlines=hl)
    ser2 = [(f"Sobel/k s{sg}", t, W.samp(pr[f"mag_{sg}"].astype(np.float64), rr, cc) / pr[f"k_{sg}"], cols[sg]) for sg in (2, 4, 8, 16)]
    plot(ser2, FIG / "_c.png", "Canny magnitude / k (= log step for wide edges)", "t (px)", vlines=vl,
         hlines=[(math.log(W.R_LO), "ln 1.25 (Canny lo)", (0, 0, 200)), (math.log(W.R_HI), "ln 1.5 (Canny hi)", (0, 0, 120))])
    im = np.vstack([cv2.imread(str(FIG / f"_{k}.png")) for k in "abc"])
    cv2.imwrite(str(path), im)
    for k in "abc":
        (FIG / f"_{k}.png").unlink()
    return [m for m in marks]


def plot(*a, **k):
    W.plot(*a, **k)


def geom_fig(name, q, r, path, ext=16.0, title=""):
    cfg = W.set_config(name)
    st = q["image"]
    zg = np.load(cfg["geom"] / f"{st}.npz")
    import candidates as CA
    H, Wd = zg["w"].shape
    Hn, Wn = zg["D"].shape
    t, rr, cc = W.line_samples(q, ext, step=0.5)
    rn, cn = rr * Hn / H - 0.5 * (1 - Hn / H), cc * Wn / Wd - 0.5 * (1 - Wn / Wd)
    sm = lambda a: W.samp(a.astype(np.float64), rn, cn)
    lap = "laplacian_w_fallback" if "laplacian_w_fallback" in zg.files else "laplacian_w_net"
    vl = [(0.0, "A", (0, 150, 0)), (W.geo(q)[2], "B", (150, 0, 150)), (r["edge_pos"], "edge", (0, 0, 0))]
    plot([("depth D (m)", t, sm(zg["D"]), (40, 40, 40))], FIG / "_a.png", f"{title} {st} t={q['t']}: geom_v1_1 depth along the segment", "t (px)", vlines=vl)
    n = zg["n_hat"].astype(np.float64)
    plot([(f"n_{c}", t, sm(n[..., k]), col) for k, (c, col) in enumerate((("x", (0, 0, 200)), ("y", (0, 160, 0)), ("z", (200, 0, 0))))],
         FIG / "_b.png", "surface normal n_hat components", "t (px)", vlines=vl)
    gw = W.samp(zg["w"].astype(np.float64), rr, cc)
    il = np.load(cfg["det"] / f"{st}.npz")["illum"].astype(bool)
    amb = np.zeros_like(il)
    wi = 1 - (1 - CA.OUTPUT["w_min"]) * CA.soft_map(il, amb)
    plot([("w (combined)", t, gw, (0, 0, 0)), ("depth w_net", t, sm(zg["depth_w_net"]), (200, 0, 0)),
          ("fold w_net", t, sm(zg["fold_w_net"]), (0, 150, 0)), ("laplacian w_net", t, sm(zg[lap]), (0, 0, 200)),
          ("w_illum", t, W.samp(wi.astype(np.float64), rr, cc), (0, 140, 255))],
         FIG / "_c.png", "smoothness weights", "t (px)", vlines=vl, hlines=[(0.5, "0.5", (120, 120, 120))], ylim=(0, 1))
    im = np.vstack([cv2.imread(str(FIG / f"_{k}.png")) for k in "abc"])
    cv2.imwrite(str(path), im)
    for k in "abc":
        (FIG / f"_{k}.png").unlink()


def transition_widths(name, q, r):
    """10-90% widths (px) of the near edge (at the located edge) and the far edge of a band, from the unsmoothed log luma."""
    cfg = W.set_config(name)
    st = q["image"]
    H, Wd = C.load_rgb(cfg["img"][st]).shape[:2]
    pr = W.load_probe(st, (H, Wd))
    t, rr, cc = W.line_samples(q, 16.0, step=0.25)
    p = W.samp(pr["L"].astype(np.float64), rr, cc)
    g = np.gradient(p, 0.25)
    te = r["edge_pos"]
    near = np.abs(t - te) <= 3
    j = int(np.flatnonzero(near)[np.argmax(np.abs(g[near]))])
    sgn = np.sign(g[j])
    out = {}

    def width(j, sgn):
        lo_side = p[max(j - 24, 0):max(j - 12, 1)] if sgn > 0 else p[j + 12:j + 24]
        hi_side = p[j + 12:j + 24] if sgn > 0 else p[max(j - 24, 0):max(j - 12, 1)]
        if not len(lo_side) or not len(hi_side):
            return None
        lo, hi = float(np.median(lo_side)), float(np.median(hi_side))
        if hi - lo < 0.05:
            return None
        x10, x90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
        k0, k1 = j, j
        while k0 > 0 and (p[k0] > x10 if sgn > 0 else p[k0] < x90):
            k0 -= 1
        while k1 < len(p) - 1 and (p[k1] < x90 if sgn > 0 else p[k1] > x10):
            k1 += 1
        return float(t[k1] - t[k0])
    out["near"] = (float(t[j]), width(j, sgn))
    far = (np.abs(t - t[j]) >= 2) & (np.abs(t - t[j]) <= 14) & (np.sign(g) == -sgn)
    if far.any():
        k = int(np.flatnonzero(far)[np.argmax(np.abs(g[far]))])
        out["far"] = (float(t[k]), width(k, -sgn))
        out["stripe_width"] = abs(float(t[k] - t[j]))
    return out


# ---------------------------------------------------------------- cases
def cases(D, P):
    by = {r["t"]: r for r in D["dev"]["recs"]}
    L = ["# Step 1 case diagnostics (QUEUE.md E15-E24; dev v2)", ""]
    sup = {s: 3 * max(s, 4.0) for s in (2, 4, 8, 16)}
    L += ["## E15. F2 and F13: support radius vs band width", "",
          "The step detector's two-sided test compares the smoothed log luma d = 3 max(sigma, 4) px on either side of a Canny pixel "
          f"(d = {', '.join(f'{v:.0f} px at sigma {k}' for k, v in sup.items())}) and needs a difference >= ln 1.4 = 0.336. For a band "
          "narrower than d, the far sample on the band side lands beyond the band, back on the surround's level.", "",
          "| case | t | band width (erf fit) | stripe width (profile) | \\|s(8)\\|/\\|s(2)\\| | polarity | raw-step crossings (t) | located edge | d_raw | figure |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f, t in (("F2", "1794176887209"), ("F13", "1794166046021")):
        r = by[t]
        tw = transition_widths("dev", P[t], r)
        profile_fig("dev", P[t], r, FIG / f"E15_{f}_step_response.png", title=f)
        L.append(f"| {f} | {t} | {r['band_w_fit']:.1f} | {tw.get('stripe_width', float('nan')):.1f} | {r['ratio82']:.2f} | {r['polarity']} | "
                 f"{r['raw_crossings']} | {r['edge_pos']:.1f} | {r['d_raw']:.1f} | `fig/E15_{f}_step_response.png` |")
    L += ["", "## E16-E17. F4 and F5: geometry at the boundary", "",
          "| case | channels with w < 0.5 at the boundary | depth pct | w_illum min at boundary | at boundary | cat | harmful (zone / strict / weight) | standalone boundary confusion | figure |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f, t in (("F4", "1794165859549"), ("F5", "1794165809557")):
        r = by[t]
        geom_fig("dev", P[t], r, FIG / f"E16_{f}_geometry.png", title=f)
        L.append(f"| {f} | {', '.join(r['geom_channels']) or 'none'} | {r['depth_pct']:.0f} | {r['w_illum_min']:.2f} | {r['at_boundary']} | {r['cat']} | "
                 f"{r['harmful']} / {r['harmful_strict']} / {r['harm_weight']} | {r['called'] and r['at_boundary']} | `fig/E16_{f}_geometry.png` |")
    zg = np.load(C.GEOM_DIR / "taiwei_cui_070.npz")
    for f, t in (("F4", "1794165859549"), ("F5", "1794165809557")):
        q = P[t]
        Hn, Wn = zg["D"].shape
        a, b, Lsg, u = W.geo(q)
        e = a + by[t]["edge_pos"] * u
        rn, cn = int(e[0] * Hn / zg["w"].shape[0]), int(e[1] * Wn / zg["w"].shape[1])
        win = zg["depth_edge_mask"][max(rn - 3, 0):rn + 4, max(cn - 3, 0):cn + 4]
        L.append(f"\n{f}: depth_edge_mask within 3 net px of the boundary: {bool(win.any())}.")
    L += ["", "## E18. F6 / F7 / F9: detections inside the patches (item-9 variants)", "",
          "| case | cat | called | at boundary | after excluding detections inside the patches: called / at boundary / harmful | depth pct | figure |", "|---|---|---|---|---|---|---|"]
    for f, t in (("F6", "1794165888815"), ("F7", "1794165890548"), ("F9", "1794165901805")):
        r = by[t]
        n = r["nopatch"]
        L.append(f"| {f} | {r['cat']} | {r['called']} | {r['at_boundary']} | {n['called']} / {n['at_boundary']} / {n['harmful']} | {r['depth_pct']:.0f} | `fig/{f}_crop.png` |")
    L += ["", "## E19. F8 / F10: far field", "", "| case | depth pct | clutter (density / cluttered) | weight-based harm | dark side / shadow ref | bright side / lit ref | \\|dpar\\| / s_img | chroma gap |",
          "|---|---|---|---|---|---|---|---|"]
    for f, t in (("F8", "1794165904072"), ("F10", "1794165897383")):
        r = by[t]
        L.append(f"| {f} | {r['depth_pct']:.1f} | {r['clutter']:.3f} / {r['cluttered']} | {r['harm_weight']} | "
                 f"{r['I_dark']:.0f} / {r['shadow_ref']:.0f} = {r['I_dark'] / r['shadow_ref']:.2f} | {r['I_bright']:.0f} / {r['lit_ref']:.0f} = "
                 f"{r['I_bright'] / r['lit_ref']:.2f} | {abs(r['dpar']) / r['s_img']:.2f} | {r['chroma_gap']:.3f} |")
    profile_fig("dev", P["1794165897383"], by["1794165897383"], FIG / "E19_F10_profile.png", title="F10")
    L.append("\nF10 profile: `fig/E19_F10_profile.png`. References: s_img = median |dpar| of the image's i pairs; lit / shadow = median "
             "linear brightness of the i pairs' A / B patches.")
    L += ["", "## E20. F11: b pairs on the 075 grass / road edge (chained from t=1794177217055: midpoints within 60 px, same orientation within 30 deg)", "",
          "| t | eq. 3 step dp (A - B) | angle to ISD | d_raw | d_mat | hit | geom cover | channels | class |", "|---|---|---|---|---|---|---|---|---|"]
    mid = lambda q: np.array([(float(q["a_row"]) + float(q["b_row"])) / 2, (float(q["a_col"]) + float(q["b_col"])) / 2])
    ang = lambda q: math.degrees(math.atan2(float(q["b_row"]) - float(q["a_row"]), float(q["b_col"]) - float(q["a_col"]))) % 180
    bs = [t for t, q in P.items() if q["image"] == "taiwei_cui_075" and q["type"] == "b"]
    grp, todo = {"1794177217055"}, ["1794177217055"]
    while todo:
        x = todo.pop()
        for t in bs:
            if t not in grp and np.linalg.norm(mid(P[t]) - mid(P[x])) <= 60 and min(abs(ang(P[t]) - ang(P[x])), 180 - abs(ang(P[t]) - ang(P[x]))) <= 30:
                grp.add(t)
                todo.append(t)
    for t in sorted(grp):
        r, q = by[t], P[t]
        L.append(f"| {t} | {', '.join(f'{float(q[k]):+.2f}' for k in ('dp_R', 'dp_G', 'dp_B'))} | {r['angle_folded']:.1f} | {r['d_raw']:.1f} | {r['d_mat']:.1f} | "
                 f"{r['hit']} | {r['geom_zone']} | {', '.join(r['geom_channels'])} | {r['class']} |")
    L.append(f"\nOther b pairs in 075 not on this edge: {sorted(set(bs) - grp)}.")
    r = by["1794166338440"]
    marks = profile_fig("dev", P["1794166338440"], r, FIG / "E21_F12_step_response.png", title="F12")
    big = {name: [x for x in D[name]["recs"] if x["failure"] == "recall" and (x.get("S") or 0) > 1000] for name in ("dev", "heldout")}
    L += ["", "## E21. F12: raw-step response across the glossy rim", "",
          f"F12: raw step {r['d_raw']:.1f} px from the segment (nearest crossing of the extended line: {[round(m[0], 1) for m in marks if m[1] == 'raw']}); "
          f"located edge t = {r['edge_pos']:.1f}; material edge {r['d_mat']:.1f} px from the segment; best S {r['S']:.0f} counts, angle "
          f"{r['angle0']:.2f} -> {r['angle_S']:.2f} deg; patch A saturation {r['sat_A']:.2f}, zone max {r['max_zone']}. Figure: `fig/E21_F12_step_response.png`.", "",
          f"i/b misses with best S > 1000 counts: dev {len(big['dev'])} of {sum(x['failure'] == 'recall' for x in D['dev']['recs'])} "
          f"({Counter(x['image'] for x in big['dev']).most_common()}); held-out {len(big['heldout'])} of {sum(x['failure'] == 'recall' for x in D['heldout']['recs'])} "
          f"({Counter(x['image'] for x in big['heldout']).most_common()})."]
    L += ["", "## E22. F14-F19", "",
          "| case | item-7 class | fine D | coarse D | coarse support | material-to-step offset (px) | structure width (erf w / seam) | sat A / B / zone | zone max | valid frac fine / coarse | classifier |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, t in (("F14", "1794171635191"), ("F15", "1794171617879"), ("F16", "1794171638908"), ("F17", "1794166370214"),
                 ("F18", "1794166372733"), ("F19", "1794171615774")):
        r = by[t]
        L.append(f"| {f} | {item7(r)} | {r['fine_D']:.1f} | {r['coarse_D']:.1f} | {r['support']} | {fmtn(r['mat_offset'])} | "
                 f"{fmtn(r['band_w_fit'])} / {fmtn(r['seam_width'])} | {r['sat_A']:.2f} / {r['sat_B']:.2f} / {r['sat_zone']:.2f} | {r['max_zone']} | "
                 f"{r['valid_fine']:.2f} / {r['valid_coarse']:.2f} | {r['class_proposed']} |")
    L += ["", "## E23. F20 / F21: white road line", "",
          "| case | item-7 class | chroma gap | D_pair | erf band width | stripe width (profile) | polarity | 10-90% near edge (t, px) | 10-90% far edge (t, px) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f, t in (("F20", "1794166422173"), ("F21", "1794166444532")):
        r = by[t]
        tw = transition_widths("dev", P[t], r)
        L.append(f"| {f} | {item7(r)} | {r['chroma_gap']:.3f} | {r['D_pair']:.2f} | {fmtn(r['band_w_fit'])} | {fmtn(tw.get('stripe_width'))} | {r['polarity']} | "
                 f"{tw['near'][0]:.1f}, {fmtn(tw['near'][1])} | {fmtn(tw.get('far', (None, None))[0])}, {fmtn(tw.get('far', (None, None))[1])} |")
    L += ["", "## E24. F22-F24: seams", "",
          "| case | dark dip depth / width (px) / position | located boundary | raw-step crossings | paired edge (seam width) | step - material on a dip edge | geom cover / channels | harmful zone / strict / weight | figure |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f, t in (("F22", "1794171590032"), ("F23", "1794171588342"), ("F24", "1794166135247")):
        r = by[t]
        marks = profile_fig("dev", P[t], r, FIG / f"E24_{f}_profile.png", title=f)
        sm = [m[0] for m in marks if m[1] == "s-m"]
        on_edge = any(abs(x - (r["dip_pos"] - r["dip_width"] / 2)) <= 2 or abs(x - (r["dip_pos"] + r["dip_width"] / 2)) <= 2 for x in sm) if r["dip_pos"] is not None else False
        L.append(f"| {f} | {r['dip_depth']:.2f} / {fmtn(r['dip_width'])} / {fmtn(r['dip_pos'])} | {r['edge_pos']:.1f} | {r['raw_crossings']} | "
                 f"{r['paired_edge']} ({fmtn(r['seam_width'])}) | {on_edge} (s-m crossings {[round(x, 1) for x in sm]}) | {r['geom_zone']} / "
                 f"{', '.join(r['geom_channels']) or 'none'} | {r['harmful']} / {r['harmful_strict']} / {r['harm_weight']} | `fig/E24_{f}_profile.png` |")
    (S1 / "cases.md").write_text("\n".join(L) + "\n")


def fmtn(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def checkset(D, P):
    by = {r["t"]: r for r in D["dev"]["recs"]}

    def cross(p1, p2, p3, p4):
        d = lambda a, b, c: (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
        return d(p3, p4, p1) * d(p3, p4, p2) < 0 and d(p1, p2, p3) * d(p1, p2, p4) < 0
    f1 = sorted(t for t, q in P.items() if q["image"] == "taiwei_cui_084" and q["type"] in ("i", "b") and
                cross((float(q["a_row"]), float(q["a_col"])), (float(q["b_row"]), float(q["b_col"])), *WALL))
    rows = []
    for f, t, exp in CHECK:
        ts = f1 if f == "F1" else [t]
        for x in ts:
            r = by[x]
            rows.append((f, x, r["image"], r["type"], exp, r["class"], r["class_proposed"], r["flags"], r["w4"]))
    L = ["| case | t | type | your diagnosis | automatic (adopted rules) | all flags | (first-given order) |", "|---|---|---|---|---|---|---|"]
    for f, x, im, ty, exp, c, cp, fl, w in rows:
        L.append(f"| {f} | {x} | {ty} | {exp} | {c} | {', '.join(fl)} | {by[x].get('class_v0')} |")
    (S1 / "checkset.md").write_text("\n".join(L) + "\n")
    for f, x, *_ in rows:
        if not (FIG / f"{f}_crop.png").exists():
            W.crop("dev", P[x], by[x], FIG / f"{f}_{x[-4:]}_crop.png")
    return rows


def run(args):
    FIG.mkdir(parents=True, exist_ok=True)
    D = load()
    P = pairs_dev()
    tables(D)
    cases(D, P)
    rows = checkset(D, P)
    for f, x, im, ty, exp, c, cp, fl, w in rows:
        print(f, x, exp, "|", c, "|", ", ".join(fl))
    addendum()


# ---------------------------------------------------------------- addendum (2026-11-11 review)
def class_table(R, label):
    """Primary-class counts with unweighted and |s(4)|-weighted shares (recall and precision separately), plus all flags."""
    L = [f"### {label}", ""]
    for kind, order in (("recall", W.R_ORDER), ("precision", W.P_ORDER)):
        F = [r for r in R if r["failure"] == kind]
        wt = sum(r["w4"] for r in F)
        L += [f"{kind}: {len(F)} failures", "", "| class | primary: count (share / \\|s(4)\\|-weighted share) | carries the flag |", "|---|---|---|"]
        for c in order + [W.UNCL]:
            P_ = [r for r in F if r["class"] == c]
            nf = sum(c in r["flags"] for r in F)
            L.append(f"| {c} | {len(P_)} ({len(P_) / max(len(F), 1):.2f} / {sum(r['w4'] for r in P_) / max(wt, 1e-12):.2f}) | {nf if c != W.UNCL else '-'} |")
        if kind == "precision":
            for fl in ("P-LATENT", "P-LABEL?"):
                L.append(f"| flag {fl} | - | {sum(fl in r['flags'] for r in F)} |")
            L.append(f"\nharm now (zone rule) {sum(r['harmful'] for r in F)} / latent (at or near the boundary, covered by geometry) "
                     f"{sum(r['geom_cover'] and not r['harmful'] for r in F)}")
        L.append("")
    return L


def relabel_view(R, notes):
    """Records as labelled, and with the owner's pending label verdicts applied (e.g. m -> b): for the walkthrough tables."""
    out = []
    for r in R:
        v = (notes.get(r["t"]) or {}).get("label_verdict")
        if v and v != r["type"]:
            x = dict(r, type=v)
            x["failure"] = "" if (v in ("i", "b") and r["hit"]) else ("recall" if v in ("i", "b") else x["failure"])
            x["class"], x["flags"] = (None, []) if not x["failure"] else W.classify(x)
            x["relabelled_from"] = r["type"]
            out.append(x)
        else:
            out.append(r)
    return out


def sensitivity(D):
    L = ["## Threshold sensitivity (each threshold I set, x0.75 / x1 / x1.25; primary-class counts)", "",
         "near_max is the approved 2-4 px near-boundary rule (varied 3 / 4 / 5 px). The dark-dip test has five parameters, each varied alone.", ""]
    names = {"dip_depth": "seam: min dip depth (log)", "dip_rough_k": "seam: depth / flank roughness", "dip_wmax": "seam: max width (px)",
             "dip_edge_tol": "seam: step - material to dip edge (px)", "dip_below": "seam: below both sides (log)",
             "sat_valid": "P-SAT: min valid fraction", "thin_guard": "thin: ratio guard on the fitted width",
             "label_band": "LABEL?: reference band (x/÷)", "near_max": "near boundary: max |ds| (px)"}
    for k, nm in names.items():
        base = W.PARAMS[k]
        vals = ([3.0, 4.0, 5.0] if k == "near_max" else [base * 0.75, base, base * 1.25])
        if k == "label_band":
            vals = [1 + (base - 1) * 0.75, base, 1 + (base - 1) * 1.25]
        res = {}
        for name in ("dev", "heldout"):
            for v in vals:
                P = dict(W.PARAMS, **{k: v})
                cnt = Counter()
                for r in D[name]["recs"]:
                    if not r["failure"]:
                        continue
                    c, fl = W.classify(r, P=P, note=r.get("case_note"))
                    cnt[c] += 1
                    if "P-LABEL?" in fl:
                        cnt["flag P-LABEL?"] += 1
                res[(name, v)] = cnt
        keys = [c for c in W.R_ORDER + W.P_ORDER + [W.UNCL, "flag P-LABEL?"] if any(res[x].get(c) for x in res)]
        changed = [c for c in keys if len({res[(n, v)].get(c, 0) for v in vals for n in ("dev",)}) > 1 or
                   len({res[(n, v)].get(c, 0) for v in vals for n in ("heldout",)}) > 1]
        L += [f"### {nm} (base {base:g}; values {', '.join(f'{v:g}' for v in vals)})", ""]
        if not changed:
            L += ["No class count changes on either set.", ""]
            continue
        L += ["| class | dev " + " / ".join(f"{v:g}" for v in vals) + " | held-out " + " / ".join(f"{v:g}" for v in vals) + " |", "|---|---|---|"]
        for c in changed:
            L.append(f"| {c} | " + " / ".join(str(res[("dev", v)].get(c, 0)) for v in vals) + " | " +
                     " / ".join(str(res[("heldout", v)].get(c, 0)) for v in vals) + " |")
        L.append("")
    return L


def a2e(D, P):
    """QUEUE A2(e): thin i/b misses removed by subtraction (084 on dev): additive term vs the material detector firing
    on thin bands. Pair chroma gap / floor before and after the best neutral S, beside the material detector's own
    fine / coarse D and coarse support at the located edge."""
    import major_diag as MD
    import pairs_score as PS
    out = ["## A2(e). Thin misses removed by subtraction: additive term vs material detector on thin bands", "",
           "D_pair(S) = max(0, dperp - 0.06 |dpar|) / 0.03 from the patch medians with the best neutral S removed "
           "(log(A - S) - log(B - S), map ISD at the midpoint). 'additive explains it': D_pair(S) < lo = 2 although "
           "D_pair(0) >= lo, i.e. the chroma the material detector saw vanishes once S is removed. 'thin-band firing': "
           "chroma remains after S (D_pair(S) >= lo) or there was none to begin with, while the detector's fine D >= hi at the edge.", ""]
    cfg = W.set_config("dev")
    rows = []
    cache = {}
    for name in ("dev", "heldout"):
        cfgn = W.set_config(name)
        Pn = {q["t"]: q for q in cfgn["pairs"]}
        for r in D[name]["recs"]:
            if r["failure"] != "recall" or r["miss_split"] != "removed by material subtraction":
                continue
            q = Pn[r["t"]]
            st = r["image"]
            if (name, st) not in cache:
                img = C.load_rgb(cfgn["img"][st])
                isd = C.unit(cv2.imread(str(cfgn["isd"][st]), cv2.IMREAD_UNCHANGED).astype(np.float64))
                cache[(name, st)] = (img, isd)
            img, isd = cache[(name, st)]
            A = MD.patch(img, int(q["a_row"]), int(q["a_col"]), int(q["half_a"]))
            B = MD.patch(img, int(q["b_row"]), int(q["b_col"]), int(q["half_b"]))
            n = MD.mid_n(isd, q)

            def dpair(S):
                if A is None or B is None or S >= min(A.min(), B.min()):
                    return None
                d = np.log(A - S) - np.log(B - S)
                par = float(d @ n)
                perp = float(np.sqrt(max(d @ d - par ** 2, 0)))
                return max(0.0, perp - W.ALPHA * abs(par)) / W.FLOOR
            S = r.get("S") or 0.0
            d0, dS = dpair(0.0), dpair(S)
            thin = W.thin_of(r)
            if d0 is None:
                verdict = "n/a (patch unavailable)"
            elif d0 >= W.LO and dS is not None and dS < W.LO:
                verdict = "additive explains it"
            elif r["fine_D"] >= W.HI:
                verdict = "thin-band firing" if thin else "material detector fires (not thin)"
            else:
                verdict = "other"
            rows.append(dict(set=name, image=st, t=r["t"], thin=thin, w=r["band_w_fit"], ratio=r["ratio82"], S=S, d0=d0, dS=dS,
                             fine=r["fine_D"], coarse=r["coarse_D"], support=r["support"], cls=r["class"], verdict=verdict, w4=r["w4"]))
    for scope, f in (("dev 084, thin", lambda x: x["set"] == "dev" and x["image"] == "taiwei_cui_084" and x["thin"]),
                     ("dev 084, not thin", lambda x: x["set"] == "dev" and x["image"] == "taiwei_cui_084" and not x["thin"]),
                     ("dev other images", lambda x: x["set"] == "dev" and x["image"] != "taiwei_cui_084"),
                     ("held-out", lambda x: x["set"] == "heldout")):
        X = [x for x in rows if f(x)]
        c = Counter(x["verdict"] for x in X)
        med = lambda k: (f"{np.median([x[k] for x in X if x[k] is not None]):.1f}" if any(x[k] is not None for x in X) else "n/a")
        out.append(f"- **{scope}** ({len(X)} misses): " + ", ".join(f"{k} {v}" for k, v in c.most_common()) +
                   f". Medians: D_pair(0) {med('d0')}, D_pair(S) {med('dS')}, fine D {med('fine')}, coarse D {med('coarse')}, S {med('S')} counts; "
                   f"coarse support {sum(x['support'] for x in X)}/{len(X)}.")
    out += ["", "| set | image | t | thin | w (px) | S | D_pair(0) | D_pair(S) | fine D | coarse D | support | class | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in sorted(rows, key=lambda x: (x["set"], x["image"], -x["w4"])):
        fmt = lambda v: "n/a" if v is None else f"{v:.1f}"
        out.append(f"| {x['set']} | {x['image']} | {x['t']} | {x['thin']} | {fmt(x['w'])} | {x['S']:.0f} | {fmt(x['d0'])} | {fmt(x['dS'])} | "
                   f"{x['fine']:.1f} | {x['coarse']:.1f} | {x['support']} | {x['cls']} | {x['verdict']} |")
    return out


def addendum():
    D = load()
    P = pairs_dev()
    notes = json.loads(W.CASE_NOTES.read_text())
    L = ["# Step 1 addendum (owner review 2026-11-11): adopted order, recall classes weighted, sensitivity, A2(e)", "",
         "Adopted: precision order P-SAT, P-PATCH, P-FAR, P-SEAM, P-COLOURBLIND, P-DARK, P-GATING, P-OFFSET; detections 2-4 px "
         "off the boundary count as near it (mechanism classes). Primary class plus all flags. Case notes: `../case_notes.json`.", "",
         "## Class counts (adopted rules)", ""]
    for name in ("dev", "heldout"):
        for lab, R in W.scopes(name, D[name]["recs"]):
            L += class_table(R, lab)
            if name == "dev" and any(t in notes and notes[t].get("label_verdict") for t in (r["t"] for r in R)):
                L += class_table(relabel_view(R, notes), lab + ", with the owner's pending label verdicts applied (F10 m -> b)")
    L += sensitivity(D)
    L += a2e(D, P)
    (S1 / "addendum.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))
