#!/usr/bin/env python3
"""Step 3 (4): cue feasibility for P-COLOURBLIND (H27, H28, H30, H31). Descriptive; dev v2 only (held-out protected).

    illumination_edge/run.sh walkthrough_cues.py        # -> walkthrough/step3/cues.md (+ outputs/walkthrough/cues_dev.json)

Groups (dev v2 pairs, saturation-touching pairs excluded throughout):
  i            illumination pairs (type i)
  CB-angle     m pairs whose step is lightness-like (angle class: within 15 deg of the ISD, not dark/noisy)
  CB-detector  m pairs with no chroma evidence (pair chroma gap / floor < lo = 2)
  P-COLOURBLIND  m confusions whose primary class is P-COLOURBLIND (the focus)
AUC = P(cue of a colour-blind m pair > cue of an i pair) + 0.5 P(tie), for a cue oriented so that larger = more m-like;
95% CI from an image bootstrap (2000 draws, seed 0; images resampled, pairs pooled).
H27 scene shadow-step magnitude: x = | |dpar| - s_img | / s_img. s_img oracle = median |dpar| of the image's i pairs
    (leave-one-out for i pairs); automatic = median along-ISD step across long step - material contours (>= 4 sigma* = 16
    px, 8-connected), measured per contour pixel between log-RGB means 2-5 px on either side along its L_2 gradient
    normal, with that pixel's map ISD (also its 75th and 90th percentiles). Overall and on 070 / 079 / 082.
H28 lit / shadow reference availability: for the darker patch of a pair, does a reference exist elsewhere in the image
    (>= 20 px from both patches): a 7x7 window with in-plane chroma within 0.05 of it (pair ISD), log-luma texture within
    x/÷1.5, and brighter along the ISD by 0.7-1.3 x s_img (oracle)? Reported as availability rates per group (i, b, the
    colour-blind m groups) with image-bootstrap CIs; the cue for an m pair is "no reference" (AUC of availability).
H30 edge sharpness: 10-90% transition width of the unsmoothed log luma (the step detector's L) at the located edge;
    cue = -width (sharper = more m-like). Overall and excluding far-field pairs (depth percentile >= 90).
H31 thin-band polarity: among thin pairs (walkthrough.thin_of), polarity (dark band / bright band / step) x group.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W

OUT = W.DOC / "step3"


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = ndi.rank_filter if False else None
    order = np.argsort(allv, kind="mergesort")
    r = np.empty(len(allv))
    r[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    vals, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auc(recs, cue, pos_f, neg_f, reps=2000):
    imgs = sorted({r["image"] for r in recs})
    by = {s: [r for r in recs if r["image"] == s] for s in imgs}
    point = auc([cue(r) for r in recs if pos_f(r)], [cue(r) for r in recs if neg_f(r)])
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(reps):
        pick = rng.integers(0, len(imgs), len(imgs))
        X = [r for k in pick for r in by[imgs[k]]]
        bs.append(auc([cue(r) for r in X if pos_f(r)], [cue(r) for r in X if neg_f(r)]))
    bs = np.array(bs)
    bs = bs[np.isfinite(bs)]
    ci = [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])] if len(bs) else [float("nan")] * 2
    return point, ci, sum(pos_f(r) for r in recs), sum(neg_f(r) for r in recs)


def _cue_one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import major_edges as MJ
    stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    il = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    pr = W.load_probe(stem, (H, Wd))
    Lraw = pr["L"].astype(np.float64)
    L2 = IM.smooth(IM.lum(img), 2.0)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    # ---- H27 automatic s_img from long step - material contours
    long_ = MJ.long_only(il, 16)
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(long_)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny, cc + sgn * d * nx], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    dd = side[1] - side[-1]
    dpar_px = np.abs((dd * isd[rr, cc]).sum(1)) if len(rr) else np.zeros(0)
    s_auto = float(np.median(dpar_px)) if len(dpar_px) else float("nan")
    s_q = {q_: (float(np.percentile(dpar_px, q_)) if len(dpar_px) else float("nan")) for q_ in (75, 90)}
    i_dpar = {r["t"]: abs(r["dpar"]) for r in recs if r["type"] == "i" and np.isfinite(r["dpar"])}
    # ---- H28 reference grid: 7x7 windows on a stride-6 grid
    valid = np.all((img > 0) & (img < W.SAT_V), -1).astype(np.float32)
    k = (7, 7)
    vfrac = cv2.blur(valid, k)
    mean = np.stack([cv2.blur(lp[..., c].astype(np.float32), k) for c in range(3)], -1)
    Lm = cv2.blur(Lraw.astype(np.float32), k)
    tex = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), k) - Lm ** 2, 0))
    gr, gc = np.mgrid[3:H - 3:6, 3:Wd - 3:6]
    gr, gc = gr.ravel(), gc.ravel()
    ok = vfrac[gr, gc] >= 0.999
    gr, gc = gr[ok], gc[ok]
    G = mean[gr, gc].astype(np.float64)
    Gt = tex[gr, gc].astype(np.float64)
    out = []
    for r in recs:
        q = pairs[r["t"]]
        e = dict(t=r["t"], image=stem, type=r["type"], angle_class=r["angle_class"], det_class=r["det_class"], cls=r["class"],
                 sat=r["sat_touch"], far=r["far90"], thin=W.thin_of(r), polarity=r["polarity"], dpar=abs(r["dpar"]) if np.isfinite(r["dpar"]) else None)
        # H27
        others = [v for t, v in i_dpar.items() if t != r["t"]]
        e["s_oracle"] = float(np.median(others)) if others else None
        e["s_auto"] = s_auto
        e["s_auto75"], e["s_auto90"] = s_q[75], s_q[90]
        # H30: 10-90% transition width at the located edge (unsmoothed log luma along the segment)
        tt, r1, c1 = W.line_samples(q, 16.0, step=0.25)
        p = W.samp(Lraw, r1, c1)
        gp = np.gradient(p, 0.25)
        near = np.abs(tt - r["edge_pos"]) <= 3
        e["width"] = None
        if near.any():
            j = int(np.flatnonzero(near)[np.argmax(np.abs(gp[near]))])
            sgn = np.sign(gp[j])
            lo_side = p[max(j - 24, 0):max(j - 12, 1)] if sgn > 0 else p[j + 12:j + 24]
            hi_side = p[j + 12:j + 24] if sgn > 0 else p[max(j - 24, 0):max(j - 12, 1)]
            if len(lo_side) and len(hi_side):
                lo, hi = float(np.median(lo_side)), float(np.median(hi_side))
                if hi - lo >= 0.05:
                    x10, x90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
                    k0 = k1 = j
                    while k0 > 0 and (p[k0] > x10 if sgn > 0 else p[k0] < x90):
                        k0 -= 1
                    while k1 < len(p) - 1 and (p[k1] < x90 if sgn > 0 else p[k1] > x10):
                        k1 += 1
                    e["width"] = float(tt[k1] - tt[k0])
        # H28: reference for the darker patch
        ha, hb = int(q["half_a"]), int(q["half_b"])
        pa = lp[max(int(q["a_row"]) - ha, 0):int(q["a_row"]) + ha + 1, max(int(q["a_col"]) - ha, 0):int(q["a_col"]) + ha + 1].reshape(-1, 3).mean(0)
        pb = lp[max(int(q["b_row"]) - hb, 0):int(q["b_row"]) + hb + 1, max(int(q["b_col"]) - hb, 0):int(q["b_col"]) + hb + 1].reshape(-1, 3).mean(0)
        dark, (drow, dcol, dh) = (pa, (int(q["a_row"]), int(q["a_col"]), ha)) if pa.mean() < pb.mean() else (pb, (int(q["b_row"]), int(q["b_col"]), hb))
        mr, mc = int(round((int(q["a_row"]) + int(q["b_row"])) / 2)), int(round((int(q["a_col"]) + int(q["b_col"])) / 2))
        n = isd[mr, mc]
        tex_d = float(Lraw[max(drow - dh, 0):drow + dh + 1, max(dcol - dh, 0):dcol + dh + 1].std())
        e["ref"] = None
        if e["s_oracle"] and len(G):
            Dv = G - dark
            along = Dv @ n
            inpl = np.linalg.norm(Dv - along[:, None] * n[None], axis=1)
            far_ = (np.hypot(gr - int(q["a_row"]), gc - int(q["a_col"])) >= 20) & (np.hypot(gr - int(q["b_row"]), gc - int(q["b_col"])) >= 20)
            tr = Gt / max(tex_d, 1e-3)
            okr = far_ & (inpl < 0.05) & (along >= 0.7 * e["s_oracle"]) & (along <= 1.3 * e["s_oracle"]) & (tr >= 1 / 1.5) & (tr <= 1.5)
            e["ref"] = bool(okr.any())
        out.append(e)
    return stem, out, dict(s_auto=s_auto, s_auto75=s_q[75], s_auto90=s_q[90], s_oracle=float(np.median(list(i_dpar.values()))) if i_dpar else None, n_long=int(long_.sum()))


def main():
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_cue_one, [(s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]))
    E = [e for _, out, _ in res for e in out]
    info = {s: v for s, _, v in res}
    json.dump(dict(pairs=E, info=info), open(W.OUT / "cues_dev.json", "w"), default=float)
    E = [e for e in E if not e["sat"]]
    isI = lambda e: e["type"] == "i"
    groups = {"CB-angle (lightness-like m)": lambda e: e["type"] == "m" and e["angle_class"] == "lightness-like",
              "CB-detector (no chroma evidence)": lambda e: e["type"] == "m" and e["det_class"] == "no chroma evidence",
              "P-COLOURBLIND confusions": lambda e: e["type"] == "m" and e["cls"] == "P-COLOURBLIND"}
    L = ["# Step 3 (4): cue feasibility for P-COLOURBLIND (H27, H28, H30, H31; dev v2, descriptive)", "",
         "Held-out protected (dev only). Saturation-touching pairs excluded. Definitions: `walkthrough_cues.py` docstring. "
         "AUC > 0.5 means the cue ranks colour-blind m pairs above i pairs (separates them); 0.5 = no separation.", "",
         "## H27: scene shadow-step magnitude, x = | |dpar| - s_img | / s_img", "",
         "Per image s_img, oracle (median |dpar| of i pairs) vs automatic median / 75th / 90th percentile (long step - material contours): " +
         ", ".join(f"{s[-3:]} {v['s_oracle']:.2f} / {v['s_auto']:.2f} / {v['s_auto75']:.2f} / {v['s_auto90']:.2f}" for s, v in info.items() if v["s_oracle"]) + ".", "",
         "| group vs i pairs | s_img | AUC [95% CI] (n m / n i) | AUC on 070 / 079 / 082 only [CI] |", "|---|---|---|---|"]
    sub = [e for e in E if e["image"] in ("taiwei_cui_070", "taiwei_cui_079", "taiwei_cui_082")]
    for gname, gf in groups.items():
        for sname in ("s_oracle", "s_auto", "s_auto75", "s_auto90"):
            cue = lambda e, sn=sname: (abs(e["dpar"] - e[sn]) / e[sn]) if (e["dpar"] is not None and e[sn]) else np.nan
            keep = [e for e in E if np.isfinite(cue(e))]
            a, ci, npos, nneg = boot_auc(keep, cue, gf, isI)
            ks = [e for e in sub if np.isfinite(cue(e))]
            a2, ci2, _, _ = boot_auc(ks, cue, gf, isI)
            L.append(f"| {gname} | {dict(s_oracle='oracle', s_auto='auto (median)', s_auto75='auto (75th pct)', s_auto90='auto (90th pct)')[sname]} | {a:.3f} {ci} ({npos} / {nneg}) | {a2:.3f} {ci2} |")
    L += ["", "## H28: lit / shadow reference availability for the darker patch", "",
          "| group | pairs | reference available: share [95% CI] |", "|---|---|---|"]

    def share_ci(X):
        imgs = sorted({e["image"] for e in X})
        by = {s: [e for e in X if e["image"] == s] for s in imgs}
        v = np.mean([e["ref"] for e in X]) if X else float("nan")
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(imgs), len(imgs))
            Y = [e for k in pick for e in by[imgs[k]]]
            if Y:
                bs.append(np.mean([e["ref"] for e in Y]))
        return v, [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])] if bs else [float("nan")] * 2
    R28 = [e for e in E if e["ref"] is not None]
    for gname, gf in [("i pairs", isI), ("b pairs", lambda e: e["type"] == "b")] + list(groups.items()):
        X = [e for e in R28 if gf(e)]
        v, ci = share_ci(X)
        L.append(f"| {gname} | {len(X)} | {v:.3f} {ci} |")
    L.append("")
    for gname, gf in groups.items():
        a, ci, npos, nneg = boot_auc(R28, lambda e: 0.0 if e["ref"] else 1.0, gf, isI)
        L.append(f"- Cue 'no reference', {gname} vs i: AUC {a:.3f} {ci} ({npos} / {nneg}).")
    L += ["", "## H30: edge sharpness, 10-90% transition width (cue = -width; sharper = more m-like)", "",
          "| group vs i pairs | AUC [95% CI] (n m / n i) | excluding far-field (depth pct >= 90) | median width m / i (px) |", "|---|---|---|---|"]
    R30 = [e for e in E if e["width"] is not None]
    for gname, gf in groups.items():
        a, ci, npos, nneg = boot_auc(R30, lambda e: -e["width"], gf, isI)
        a2, ci2, n2p, n2n = boot_auc([e for e in R30 if not e["far"]], lambda e: -e["width"], gf, isI)
        wm = np.median([e["width"] for e in R30 if gf(e)]) if any(gf(e) for e in R30) else float("nan")
        wi = np.median([e["width"] for e in R30 if isI(e)])
        L.append(f"| {gname} | {a:.3f} {ci} ({npos} / {nneg}) | {a2:.3f} {ci2} ({n2p} / {n2n}) | {wm:.1f} / {wi:.1f} |")
    L += ["", "## H31: thin-band polarity among thin pairs", "",
          "| group (thin pairs only) | n | dark band | bright band | step |", "|---|---|---|---|---|"]
    T = [e for e in E if e["thin"]]
    for gname, gf in [("i pairs", isI), ("b pairs", lambda e: e["type"] == "b")] + list(groups.items()) + [("all m pairs", lambda e: e["type"] == "m")]:
        X = [e for e in T if gf(e)]
        c = {p: sum(e["polarity"] == p for e in X) for p in ("dark band", "bright band", "step")}
        n = max(len(X), 1)
        L.append(f"| {gname} | {len(X)} | {c['dark band']} ({c['dark band'] / n:.2f}) | {c['bright band']} ({c['bright band'] / n:.2f}) | {c['step']} ({c['step'] / n:.2f}) |")
    (OUT / "cues.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
