#!/usr/bin/env python3
"""P-COLOURBLIND soft rule on top of candidate 1 (descriptive what-if; dev v2 only, held-out protected).

    illumination_edge/run.sh walkthrough_rule.py      # -> walkthrough/step3/rule_colourblind.md

Candidate 1 (recorded 2026-11-11, not frozen): step - material with H29 material edges (coarse check skipped where
fine D >= 8; walkthrough_step3.h29_mask) + soft map plateau 1 px / fall-off sigma 1 px.

(a) s_img per image. Per pixel of the candidate-1 illumination mask on long contours (>= 16 px, 8-connected): the
    log-RGB means 2-5 px on either side along the L_2 gradient normal; their difference split along that pixel's map
    ISD (|dpar|) and in-plane (D = max(0, dperp - 0.06 |dpar|) / 0.03). A contour is shadow-like when, over its pixels,
    (1) ISD-consistent: median D < lo (2); (2) texture-equal: the two sides' log-luma std (5x5) ratio within x/÷1.5
    (median); (3) a lit / shadow reference exists (H28): a 7x7 window >= 20 px from the contour with in-plane chroma
    within 0.05 of its dark side, brighter along the ISD by 0.7-1.3 x the contour's median |dpar|, texture within
    x/÷1.5. s_img (shadow-like) = median |dpar| over the pixels of shadow-like contours (falls back to the 90th
    percentile when there is none). Reported beside the 75th / 90th / 95th percentiles of |dpar| over all long-contour
    pixels and the oracle (median |dpar| of the i pairs).
(b) Soft rule: every candidate-1 detection pixel gets m = exp(-(ln(step / s_img))^2 / (2 tau^2)), step = its own
    |dpar| (above), tau in {0.3, 0.5, 0.7}. The soft map becomes soft x m(nearest detection); w_illum = 1 - 0.95 soft.
    No pixel is removed.
(c) Thin polarity: detection pixels on a thin bright band (an opposite-polarity detection within 8 px in the direction
    the gradient points, i.e. into the brighter side) get m x 0.5.
Metrics (|s(4)|-weighted; per pair as in walkthrough_step3.evaluate). A soft rule changes relaxation strength, so the
centre-rule quantities use the **effective** detections (pixels with m >= 0.5, i.e. relaxed at least half as much as
before): centre-rule recall, any-m confusion, zone and strict harm. The weight-based quantities use w_illum directly:
weight-relaxed recall (w_illum < 0.5 in the edge zone) and weight harm. Geometry: geom_v1_1 w, and min(depth, fold) for
"Laplacian restricted". With and without 084; recall cost broken down by the i pair's |dpar|.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import walkthrough as W
import walkthrough_step3 as S3

OUT = W.DOC / "step3"
TAUS = (0.3, 0.5, 0.7)


def side_steps(mask, lp, isd, L2, Lraw):
    """Per mask pixel: |dpar|, in-plane D, side texture ratio, dark-side mean log RGB, unit normal."""
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(mask)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    sm = {}
    tx = {}
    texmap = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), (5, 5)) - cv2.blur(Lraw.astype(np.float32), (5, 5)) ** 2, 0))
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny, cc + sgn * d * nx], order=1, mode="nearest") for k in range(3)], 1)
        sm[sgn] = acc / 4
        tx[sgn] = ndi.map_coordinates(texmap, [rr + sgn * 3.5 * ny, cc + sgn * 3.5 * nx], order=1, mode="nearest")
    dd = sm[1] - sm[-1]                                  # bright side minus dark side (normal points dark -> bright)
    n = isd[rr, cc]
    par = (dd * n).sum(1)
    perp = np.sqrt(np.maximum((dd * dd).sum(1) - par ** 2, 0))
    D = np.maximum(0, perp - W.ALPHA * np.abs(par)) / W.FLOOR
    tr = tx[1] / np.maximum(tx[-1], 1e-4)
    return rr, cc, np.abs(par), D, tr, sm[-1], ny, nx


def bright_band(mask, L2):
    """Detection pixels on a thin bright band: an opposite-polarity detection within 8 px along +gradient."""
    H, Wd = mask.shape
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(mask)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    hit = np.zeros(len(rr), bool)
    for d in range(1, 9):
        r2 = np.clip(np.rint(rr + d * ny).astype(int), 0, H - 1)
        c2 = np.clip(np.rint(cc + d * nx).astype(int), 0, Wd - 1)
        hit |= mask[r2, c2] & ((gy[r2, c2] * ny + gx[r2, c2] * nx) < 0)
    out = np.zeros(mask.shape, bool)
    out[rr[hit], cc[hit]] = True
    return out


def bright_band_profile(mask, L2):
    """Profile analogue of the pair polarity (walkthrough._desc_one): along the normal, the bright side 8-14 px out
    returns to within half the step of the dark side (dark-side mean 2-5 px; bright-side mean 2-5 px)."""
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(mask)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    m_ = lambda ds: np.mean([ndi.map_coordinates(L2, [rr + d * ny, cc + d * nx], order=1, mode="nearest") for d in ds], 0)
    Lb, Ld = m_((2, 3, 4, 5)), m_((-2, -3, -4, -5))
    Lf = np.median([ndi.map_coordinates(L2, [rr + d * ny, cc + d * nx], order=1, mode="nearest") for d in range(8, 15)], 0)
    hit = np.abs(Lf - Ld) < 0.5 * np.abs(Lb - Ld)
    out = np.zeros(mask.shape, bool)
    out[rr[hit], cc[hit]] = True
    return out


def _one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import major_edges as MJ
    stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    il = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    il1, _, _ = S3.h29_mask(stem, raw)
    zg = np.load(cfg["geom"] / f"{stem}.npz")
    gw = zg["w"].astype(np.float32)
    up = lambda a: cv2.resize(a.astype(np.float32), (Wd, H), interpolation=cv2.INTER_LINEAR)
    w_nl = np.minimum(up(zg["depth_w_net"]), up(zg["fold_w_net"]))
    L2 = IM.smooth(IM.lum(img), 2.0)
    Lraw = W.load_probe(stem, (H, Wd))["L"].astype(np.float64)
    # ---- (a) s_img
    long_ = MJ.long_only(il1, 16)
    lab, nlab = ndi.label(long_, structure=np.ones((3, 3)))
    rr, cc, dpar, Dpx, tr, dark, ny, nx = side_steps(long_, lp, isd, L2, Lraw)
    labs = lab[rr, cc]
    # reference grid (as H28)
    valid = np.all((img > 0) & (img < W.SAT_V), -1).astype(np.float32)
    vfrac = cv2.blur(valid, (7, 7))
    mean = np.stack([cv2.blur(lp[..., c].astype(np.float32), (7, 7)) for c in range(3)], -1)
    Lm = cv2.blur(Lraw.astype(np.float32), (7, 7))
    tex = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), (7, 7)) - Lm ** 2, 0))
    gr, gc = np.mgrid[3:H - 3:6, 3:Wd - 3:6]
    gr, gc = gr.ravel(), gc.ravel()
    ok = vfrac[gr, gc] >= 0.999
    gr, gc = gr[ok], gc[ok]
    G, Gt = mean[gr, gc].astype(np.float64), tex[gr, gc].astype(np.float64)
    texmap5 = np.sqrt(np.maximum(cv2.blur((Lraw ** 2).astype(np.float32), (5, 5)) - cv2.blur(Lraw.astype(np.float32), (5, 5)) ** 2, 0))
    shadow_like = np.zeros(nlab + 1, bool)
    n_iso = n_tex = n_ref = 0
    for k in range(1, nlab + 1):
        sel = labs == k
        if sel.sum() < 16:
            continue
        isoc = np.median(Dpx[sel]) < W.LO
        texe = 1 / 1.5 <= np.median(tr[sel]) <= 1.5
        n_iso += isoc
        n_tex += isoc and texe
        if not (isoc and texe):
            continue
        s_c = float(np.median(dpar[sel]))
        dk = np.median(dark[sel], 0)
        nv = np.mean(isd[rr[sel], cc[sel]], 0)
        nv /= max(np.linalg.norm(nv), 1e-12)
        Dv = G - dk
        along = Dv @ nv
        inpl = np.linalg.norm(Dv - along[:, None] * nv[None], axis=1)
        cmask = lab == k
        dist_c = C.dist_to(cmask)
        far_ = dist_c[gr, gc] >= 20
        tdark = float(np.median(ndi.map_coordinates(texmap5, [rr[sel] - 3.5 * ny[sel], cc[sel] - 3.5 * nx[sel]], order=1, mode="nearest")))
        trr = Gt / max(tdark, 1e-3)
        okr = far_ & (inpl < 0.05) & (along >= 0.7 * s_c) & (along <= 1.3 * s_c) & (trr >= 1 / 1.5) & (trr <= 1.5)
        if okr.any():
            shadow_like[k] = True
            n_ref += 1
    spx = shadow_like[labs]
    q = {qq: float(np.percentile(dpar, qq)) if len(dpar) else float("nan") for qq in (75, 90, 95)}
    s_shadow = float(np.median(dpar[spx])) if spx.any() else q[90]
    i_dpar = [abs(r["dpar"]) for r in recs if r["type"] == "i" and np.isfinite(r["dpar"])]
    est = dict(oracle=float(np.median(i_dpar)) if i_dpar else float("nan"), shadow=s_shadow, q75=q[75], q90=q[90], q95=q[95],
               n_long=int(nlab), n_iso=int(n_iso), n_tex=int(n_tex), n_shadow=int(n_ref), shadow_fallback=not spx.any())
    # ---- (b), (c): per-detection multiplier on candidate 1
    dr, dc, dstep, _, _, _, _, _ = side_steps(il1, lp, isd, L2, Lraw)
    BB = {"det": bright_band(il1, L2), "profile": bright_band_profile(il1, L2)}
    bb = BB["det"]
    from scipy.ndimage import distance_transform_edt
    d, (ir, ic) = distance_transform_edt(~il1, return_indices=True)
    base_soft = np.where(d <= 1 + 3, np.exp(-np.maximum(d - 1, 0) ** 2 / 2), 0).astype(np.float32)   # plateau 1, sigma 1
    pairs = {qq["t"]: qq for qq in cfg["pairs"] if qq["image"] == stem}
    geo = {}
    for r in recs:
        qq = pairs[r["t"]]
        a, b, Lseg, u = W.geo(qq)
        zr, zc, zt, _ = W.band_pixels(qq, (H, Wd), tol=1.0)
        sel = np.abs(zt - r["edge_pos"]) <= 2
        geo[r["t"]] = (qq, a, u, zr[sel], zc[sel])
    smap = np.full((H, Wd), np.nan)
    smap[dr, dc] = dstep
    def zone_vals(pred, bmap):
        v, b_ = [], []
        for r in recs:
            if pred(r):
                zr_, zc_ = geo[r["t"]][3], geo[r["t"]][4]
                k = il1[zr_, zc_]
                v += list(smap[zr_[k], zc_[k]]); b_.append(bool(bmap[zr_[k], zc_[k]].any()) if k.any() else None)
        return v, [x for x in b_ if x is not None]
    for pk, bmap in BB.items():
        vi, bi = zone_vals(lambda r: r["type"] == "i", bmap)
        vc, bc = zone_vals(lambda r: r["failure"] == "precision" and r["class"] == "P-COLOURBLIND", bmap)
        vt, bt = zone_vals(lambda r: r["failure"] == "precision" and r["class"] == "P-COLOURBLIND" and W.thin_of(r), bmap)
        vit, bit = zone_vals(lambda r: r["type"] == "i" and W.thin_of(r), bmap)
        est[f"bb_{pk}"] = dict(i=(sum(bi), len(bi)), cb=(sum(bc), len(bc)), cb_thin=(sum(bt), len(bt)), i_thin=(sum(bit), len(bit)))
    est.update(oracle_px=float(np.median(vi)) if vi else float("nan"), cb_px=float(np.median(vc)) if vc else float("nan"))
    V = {"frozen (2/1)": (il, S3.soft_fixed(il, 2, 1)), "candidate 1": (il1, 1 - 0.95 * base_soft)}
    for sname in ("shadow", "q75", "q90", "q95"):
        for tau in TAUS:
            for pol in (None, "det", "profile"):
                if sname != "shadow" and tau != 0.5:
                    continue
                m = np.exp(-np.log(np.maximum(dstep, 0.01) / est[sname]) ** 2 / (2 * tau ** 2))
                if pol:
                    m = np.where(BB[pol][dr, dc], 0.5 * m, m)
                mmap = np.ones((H, Wd), np.float32)
                mmap[dr, dc] = m
                soft = base_soft * mmap[ir, ic]
                eff = il1.copy()
                eff[dr, dc] = m >= 0.5
                V[f"C1 + rule: s_img {sname}, tau {tau}" + (f", + polarity ({pol})" if pol else "")] = (eff, 1 - 0.95 * soft)
    out = {k: S3.evaluate(m_, wi, recs, geo, gw, w_nl) for k, (m_, wi) in V.items()}
    return stem, out, est


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, [(s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]))
    cells, est = {}, {}
    for stem, out, e in res:
        est[stem] = e
        for k, v in out.items():
            cells.setdefault(k, []).extend(v)
    json.dump(dict(cells=cells, est=est), open(W.OUT / "rule_colourblind_dev.json", "w"), default=float)
    by = {r["t"]: r for r in D}
    bad = [e["t"] for e in cells["frozen (2/1)"] if bool(e["hit"]) != bool(by[e["t"]]["hit"])]
    keys = list(cells)
    L = ["# P-COLOURBLIND soft rule on top of candidate 1 (dev v2; descriptive what-if)", "",
         "Held-out protected. Definitions: `walkthrough_rule.py` docstring. |s(4)|-weighted. Centre-rule quantities use the "
         "effective detections (m >= 0.5); weight-based ones use w_illum. Frozen check: " + ("ok" if not bad else f"{len(bad)} mismatches") + ".", "",
         "## (a) s_img estimates per image (log along-ISD step)", "",
         "| image | oracle (i pairs) | per-pixel oracle (i zones) | P-COLOURBLIND zones (per pixel) | shadow-like contours | 75th | 90th | 95th pct (all long contours) | long contours: all / ISD-consistent / + texture-equal / + reference |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s_, e in est.items():
        L.append(f"| {s_[-3:]} | {e['oracle']:.2f} | {e['oracle_px']:.2f} | {e['cb_px']:.2f} | {e['shadow']:.2f}{' (fallback)' if e['shadow_fallback'] else ''} | {e['q75']:.2f} | {e['q90']:.2f} | {e['q95']:.2f} | "
                 f"{e['n_long']} / {e['n_iso']} / {e['n_tex']} / {e['n_shadow']} |")
    er = {k: np.array([e[k] / e["oracle_px"] for e in est.values()]) for k in ("shadow", "q75", "q90", "q95")}
    bbl = []
    for pk in ("det", "profile"):
        t_ = {g: np.sum([e[f"bb_{pk}"][g] for e in est.values()], 0) for g in ("i", "i_thin", "cb", "cb_thin")}
        bbl.append(f"{pk}: i {t_['i'][0]} / {t_['i'][1]} (thin {t_['i_thin'][0]} / {t_['i_thin'][1]}); P-COLOURBLIND {t_['cb'][0]} / {t_['cb'][1]} (thin {t_['cb_thin'][0]} / {t_['cb_thin'][1]})")
    L += ["", "Ratio to the per-pixel oracle, median [min, max] over images: " + "; ".join(f"{k} {np.median(v):.2f} [{v.min():.2f}, {v.max():.2f}]" for k, v in er.items()) + ".",
          "Pairs (with a detection in the zone) whose zone has a bright-band detection pixel (rule c): " + "; ".join(bbl) + ".", ""]
    hdr = ["| variant | non-thin recall: centre (eff.) / weight-relaxed | thin recall: centre / weight | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted |",
           "|---|---|---|---|---|---|"]
    for lab_, X in (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"])):
        ts = {r["t"] for r in X}
        Ms = {k: S3.metrics(X, [e for e in cells[k] if e["t"] in ts]) for k in keys}
        c1 = Ms["candidate 1"]
        L += [f"## {lab_}", "", "Total (each row's own values; Δ vs candidate 1 for weight harm and non-thin weight-relaxed recall in brackets):", ""] + hdr
        for k in keys:
            M = Ms[k]
            dlt = "" if k in ("frozen (2/1)", "candidate 1") else f" [Δ harm_w {M['weight'] - c1['weight']:+.3f}, Δ rec_w non-thin {M['wrec_non'] - c1['wrec_non']:+.3f}]"
            L.append(f"| {k}{dlt} | {M['rec_non']:.3f} / {M['wrec_non']:.3f} | {M['rec_thin']:.3f} / {M['wrec_thin']:.3f} | {M['conf']:.3f} | "
                     f"{M['zone']:.3f} / {M['strict']:.3f} / {M['weight']:.3f} | {M['zone_nl']:.3f} / {M['strict_nl']:.3f} / {M['weight_nl']:.3f} |")
        # recall cost by i-pair step magnitude (weight-relaxed and effective centre)
        I = [r for r in X if r["type"] == "i" and np.isfinite(r["dpar"])]
        bins = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]
        sel_keys = [k for k in keys if k.startswith("C1 + rule: s_img shadow")]
        bin_keys = [k for k in sel_keys if "(det)" not in k] + [f"C1 + rule: s_img {q_}, tau 0.5" for q_ in ("q75", "q90", "q95")] + ["C1 + rule: s_img q75, tau 0.5, + polarity (profile)"]
        L += ["", "Recall cost by i-pair |dpar| (pair-level along-ISD step; weight-relaxed recall, |s|-weighted). Polarity (det) "
              "columns are in the JSON; they only add cost.", "",
              "| \\|dpar\\| bin | i pairs | candidate 1 | " + " | ".join(k.replace("C1 + rule: s_img ", "") for k in bin_keys) + " |",
              "|---|---|---|" + "---|" * len(bin_keys)]
        cb = {k: {e["t"]: e for e in cells[k]} for k in keys}
        for lo_, hi_ in bins:
            Y = [r for r in I if lo_ <= abs(r["dpar"]) < hi_]
            if not Y:
                continue
            wsum = sum(r["w4"] for r in Y)
            f = lambda k: sum(r["w4"] for r in Y if cb[k][r["t"]]["wrelax"]) / max(wsum, 1e-12)
            L.append(f"| {lo_}–{hi_ if hi_ < 99 else '∞'} | {len(Y)} | {f('candidate 1'):.3f} | " + " | ".join(f"{f(k):.3f}" for k in bin_keys) + " |")
        # per class harmful (weight rule) and zone (effective)
        F = [r for r in X if r["failure"] == "precision"]
        ck = ["frozen (2/1)", "candidate 1"] + [k for k in sel_keys if "polarity" not in k or k.endswith("(profile)")] + ["C1 + rule: s_img q75, tau 0.5", "C1 + rule: s_img q75, tau 0.5, + polarity (profile)"]
        L += ["", "Harmful confusions per class, zone (effective) / weight:", "",
              "| class | confusions | " + " | ".join(k.replace("C1 + rule: s_img shadow, ", "") for k in ck) + " |", "|---|---|" + "---|" * len(ck)]
        for c in W.P_ORDER + [W.UNCL]:
            Y = [r for r in F if r["class"] == c]
            if Y:
                L.append(f"| {c} | {len(Y)} | " + " | ".join(f"{sum(cb[k][r['t']]['zone'] for r in Y)} / {sum(cb[k][r['t']]['weight'] for r in Y)}" for k in ck) + " |")
        L.append("")
    rd = OUT / "rule_colourblind.reading.md"
    if rd.exists():
        L += [rd.read_text().rstrip()]
    (OUT / "rule_colourblind.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
