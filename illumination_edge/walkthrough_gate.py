#!/usr/bin/env python3
"""Step-size gates on top of candidate 1, head to head (descriptive what-if; dev v2 only, held-out protected).

    illumination_edge/run.sh walkthrough_gate.py [--workers 6]      # -> walkthrough/step3/gates.md

Candidate 1 (not frozen) = step - material with H29 material edges + soft map plateau 1 px / sigma 1 px.
Every gate multiplies each candidate-1 detection's relaxation by g in [0, 1]; the soft map becomes soft x g(nearest
detection) and w_illum = 1 - 0.95 soft. No pixel is removed.

Colour-blind rule (walkthrough_rule.py): step = the pixel's along-ISD log step (means 2-5 px either side along the L_2
gradient normal); s_img = the 75th or 90th percentile of that step over the image's long (>= 16 px) candidate-1
contours.
  two-sided  g = exp(-(ln(step / s_img))^2 / (2 tau^2))
  one-sided  g = 1 for step >= s_img, the same Gaussian below
  tau in {0.3, 0.5, 0.7}.
H36 (QUEUE 36): g = clip(|s_det| / s_ref, 0, 1); s_det = L_4(p + 8 n) - L_4(p - 8 n), L_4 = mean log channel smoothed
at sigma* = 4 (importance.lum / smooth), n the L_4 gradient normal (the pixel-level analogue of importance.pair_s);
s_ref = the image's median |s_det| over long (>= 16 px) contours of the mask it is applied to. Run on candidate 1, and
"alone" on frozen step - material with the frozen 2 / 1 map.

Decision statistic (HELDOUT_PROTOCOL.md 5a, applied descriptively to dev): D(lambda) = delta recall - lambda delta
confusion_long, |s(4)| weights, pooled ratios, image bootstrap (2000 draws, seed 0, paired), lambda 0.25 and 0.5.
  weight form (primary):   recall = i+b weight-relaxed (w_illum < 0.5 in the edge zone, +-2 px of the located edge);
                           confusion_long = m weight-relaxed in the edge zone where the nearest detection pixel lies on
                           a contour >= 16 px of the variant's mask.
  centre form (secondary): the pre-registered definition on the effective mask (pixels with g >= 0.5): i+b centre hit;
                           m centre hit by the effective mask's contours >= 16 px.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import walkthrough as W
import walkthrough_rule as WR
import walkthrough_step3 as S3

OUT = W.DOC / "step3"
TAUS = (0.3, 0.5, 0.7)
LONG = 16
LAMS = (0.25, 0.5)
BINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]
C1, FZ = "candidate 1", "frozen (2/1)"


def soft_map(mask, r0, sg, g=None):
    """w_illum and the 'nearest detection is on a long contour' map for a mask with per-pixel gate g."""
    d, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
    soft = np.where(d <= r0 + 3 * sg, np.exp(-np.maximum(d - r0, 0) ** 2 / (2 * sg ** 2)), 0).astype(np.float32)
    if g is not None:
        soft = soft * g[ir, ic]
    lg = __import__("major_edges").long_only(mask, LONG)
    return 1 - 0.95 * soft, lg[ir, ic]


def s4_det(mask, L4):
    gy, gx = np.gradient(L4.astype(np.float64))
    rr, cc = np.nonzero(mask)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    sp = lambda t: ndi.map_coordinates(L4, [rr + t * ny, cc + t * nx], order=1, mode="nearest")
    return rr, cc, np.abs(sp(8.0) - sp(-8.0))


def _one(job):
    cv2.setNumThreads(1)
    import common as C
    import importance as IM
    import m_confusion as MC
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
    lumL = IM.lum(img)
    L2, L4 = IM.smooth(lumL, 2.0), IM.smooth(lumL, 4.0)
    Lraw = W.load_probe(stem, (H, Wd))["L"].astype(np.float64)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    geo = {}
    for r in recs:
        q = pairs[r["t"]]
        a, b, Lseg, u = W.geo(q)
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - r["edge_pos"]) <= 2
        geo[r["t"]] = (q, a, u, zr[sel], zc[sel])
    # colour-blind step and s_img quantiles
    dr, dc, dstep, *_ = WR.side_steps(il1, lp, isd, L2, Lraw)
    long1 = MJ.long_only(il1, LONG)
    smap = np.zeros((H, Wd))
    smap[dr, dc] = dstep
    lv = smap[long1]
    s_img = {qq: float(np.percentile(lv, qq)) for qq in (75, 90)}
    info = dict(s_img=s_img)
    V = {}
    wi, nl = soft_map(il, 2, 1)
    V[FZ] = (il, wi, nl, il)
    wi, nl = soft_map(il1, 1, 1)
    V[C1] = (il1, wi, nl, il1)

    def gated(mask, r0, sg, rr, cc, g):
        gm = np.ones((H, Wd), np.float32)
        gm[rr, cc] = g
        wi_, nl_ = soft_map(mask, r0, sg, gm)
        eff = mask.copy()
        eff[rr, cc] = g >= 0.5
        return (mask, wi_, nl_, eff)

    lr = np.log(np.maximum(dstep, 0.01))
    for qq in (75, 90):
        for tau in TAUS:
            z = lr - np.log(s_img[qq])
            g2 = np.exp(-z ** 2 / (2 * tau ** 2))
            V[f"two-sided q{qq} τ{tau}"] = gated(il1, 1, 1, dr, dc, g2)
            V[f"one-sided q{qq} τ{tau}"] = gated(il1, 1, 1, dr, dc, np.where(z >= 0, 1.0, g2))
    # H36
    for name, mask, r0 in (("H36 on candidate 1", il1, 1), ("H36 alone (frozen 2/1)", il, 2)):
        rr, cc, sd = s4_det(mask, L4)
        sm4 = np.zeros((H, Wd))
        sm4[rr, cc] = sd
        s_ref = float(np.median(sm4[MJ.long_only(mask, LONG)]))
        info[f"s_ref {name}"] = s_ref
        V[name] = gated(mask, r0, 1, rr, cc, np.clip(sd / s_ref, 0, 1))
        if name.endswith("1"):
            iz = [(r["w4"], float(np.median(sm4[geo[r["t"]][3], geo[r["t"]][4]][mask[geo[r["t"]][3], geo[r["t"]][4]]])))
                  for r in recs if r["type"] == "i" and mask[geo[r["t"]][3], geo[r["t"]][4]].any()]
            info["s_det_vs_w4"] = iz
    out = {}
    for k, (mask, wi_, nl_, eff) in V.items():
        cell = S3.evaluate(eff, wi_, recs, geo, gw, w_nl)
        effl = MJ.long_only(eff, LONG)
        for r, e in zip(recs, cell):
            zr, zc = geo[r["t"]][3], geo[r["t"]][4]
            if r["type"] == "m":
                rel = (wi_[zr, zc] < 0.5) if len(zr) else np.zeros(0, bool)
                e["wconf"] = bool(rel.any())
                e["wconf_long"] = bool((rel & nl_[zr, zc]).any())
                e["hit_long"] = len(MC.seg_hits(geo[r["t"]][0], effl)) > 0
        out[k] = cell
    return stem, out, info


def pooled(X, by, key, stems):
    a = np.zeros((len(stems), 2))
    for r in X:
        a[stems.index(r["image"]), :] += (r["w4"] * bool(by[r["t"]][key]), r["w4"])
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, [(s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]))
    cells, info = {}, {}
    for stem, out, inf in res:
        info[stem] = inf
        for k, v in out.items():
            cells.setdefault(k, []).extend(v)
    json.dump(dict(cells=cells, info=info), open(W.OUT / "gates_dev.json", "w"), default=float)
    by_d = {r["t"]: r for r in D}
    bad = [e["t"] for e in cells[FZ] if bool(e["hit"]) != bool(by_d[e["t"]]["hit"])]
    keys = list(cells)
    cb = {k: {e["t"]: e for e in cells[k]} for k in keys}
    iz = np.array([x for s in info.values() for x in s["s_det_vs_w4"]])
    L = ["# Step-size gates on candidate 1: colour-blind rule (two- / one-sided) vs H36 (dev v2; descriptive)", "",
         "Held-out protected. Definitions: `walkthrough_gate.py` docstring. |s(4)|-weighted. Weight-based figures are "
         "primary; centre-rule figures (effective mask, g >= 0.5) secondary. Frozen check: " + ("ok" if not bad else f"{len(bad)} mismatches") + ".", "",
         "s_img (75th / 90th pct, log along-ISD step) per image: " + "; ".join(f"{s[-3:]} {v['s_img'][75]:.2f} / {v['s_img'][90]:.2f}" for s, v in info.items()) + ".",
         "H36 s_ref (candidate 1): " + "; ".join(f"{s[-3:]} {v['s_ref H36 on candidate 1']:.2f}" for s, v in info.items()) +
         f". Check: at i-pair zones, median |s_det| / |s(4)| = {np.median(iz[:, 1] / np.maximum(iz[:, 0], 1e-6)):.2f} (n {len(iz)}; "
         f"Spearman {__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(iz[:, 0], iz[:, 1])[0]:.2f}).", ""]
    for lab_, X in (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"])):
        stems = sorted({r["image"] for r in X})
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        ts = {r["t"] for r in X}
        IB = [r for r in X if r["type"] != "m"]
        M_ = [r for r in X if r["type"] == "m"]
        st = {}
        for k in keys:
            st[k] = {f: pooled(IB if f in ("wrelax", "hit") else M_, cb[k], f, stems) for f in ("wrelax", "hit", "wconf_long", "hit_long")}

        def ratio(a):
            return a[:, 0].sum() / max(a[:, 1].sum(), 1e-12), a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)

        def dstat(k, ref, rf, cf):
            (rv, rb), (rv0, rb0) = ratio(st[k][rf]), ratio(st[ref][rf])
            (cv, cb_), (cv0, cb0) = ratio(st[k][cf]), ratio(st[ref][cf])
            dr_, drb, dc_, dcb = rv - rv0, rb - rb0, cv - cv0, cb_ - cb0
            o = dict(dr=dr_, dc=dc_)
            for lam in LAMS:
                lo, hi = np.percentile(drb - lam * dcb, [2.5, 97.5])
                o[lam] = (dr_ - lam * dc_, lo, hi)
            return o

        Ms = {k: S3.metrics(X, [e for e in cells[k] if e["t"] in ts]) for k in keys}
        L += [f"## {lab_}", "", "### Decision statistics (each variant vs candidate 1; candidate 1 vs frozen)", "",
              "D(λ) with 95% image-bootstrap CI; ✓ = lower bound > 0. Δrecall / Δconfusion_long are the point changes.", "",
              "| variant | weight: Δrecall / Δconf_long | weight D(0.25) | weight D(0.5) | centre: Δrecall / Δconf_long | centre D(0.25) | centre D(0.5) |",
              "|---|---|---|---|---|---|---|"]
        fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
        for k in keys:
            if k == FZ:
                continue
            ref = FZ if k in (C1, "H36 alone (frozen 2/1)") else C1
            w_, c_ = dstat(k, ref, "wrelax", "wconf_long"), dstat(k, ref, "hit", "hit_long")
            nm = f"{k} vs {'frozen' if ref == FZ else 'C1'}"
            L.append(f"| {nm} | {w_['dr']:+.3f} / {w_['dc']:+.3f} | {fm(w_[0.25])} | {fm(w_[0.5])} | {c_['dr']:+.3f} / {c_['dc']:+.3f} | {fm(c_[0.25])} | {fm(c_[0.5])} |")
        L += ["", "### Totals", "",
              "| variant | non-thin recall: weight / centre | thin recall: weight / centre | conf_long: weight / centre | harm now: weight / zone / strict | harm, Laplacian restricted: weight / zone / strict |",
              "|---|---|---|---|---|---|"]
        for k in keys:
            M = Ms[k]
            cw, cc_ = ratio(st[k]["wconf_long"])[0], ratio(st[k]["hit_long"])[0]
            L.append(f"| {k} | {M['wrec_non']:.3f} / {M['rec_non']:.3f} | {M['wrec_thin']:.3f} / {M['rec_thin']:.3f} | {cw:.3f} / {cc_:.3f} | "
                     f"{M['weight']:.3f} / {M['zone']:.3f} / {M['strict']:.3f} | {M['weight_nl']:.3f} / {M['zone_nl']:.3f} / {M['strict_nl']:.3f} |")
        I = [r for r in X if r["type"] == "i" and np.isfinite(r["dpar"])]
        bl = [(lo_, hi_, [r for r in I if lo_ <= abs(r["dpar"]) < hi_]) for lo_, hi_ in BINS]
        bl = [b for b in bl if b[2]]
        L += ["", "### Weight-relaxed recall by i-pair |dpar| (pair-level along-ISD step; |s|-weighted)", "",
              "| variant | " + " | ".join(f"{lo_}–{hi_ if hi_ < 99 else '∞'} (n {len(Y)})" for lo_, hi_, Y in bl) + " |", "|---|" + "---|" * len(bl)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{sum(r['w4'] for r in Y if cb[k][r['t']]['wrelax']) / sum(r['w4'] for r in Y):.3f}" for _, _, Y in bl) + " |")
        F = [r for r in X if r["failure"] == "precision"]
        cls = [c for c in W.P_ORDER + [W.UNCL] if any(r["class"] == c for r in F)]
        L += ["", "### Harmful confusions per class (weight rule; count)", "",
              "| variant | " + " | ".join(f"{c} ({sum(r['class'] == c for r in F)})" for c in cls) + " |", "|---|" + "---|" * len(cls)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(str(sum(cb[k][r['t']]['weight'] for r in F if r["class"] == c)) for c in cls) + " |")
        L.append("")
    rd = OUT / "gates.reading.md"
    if rd.exists():
        L += [rd.read_text().rstrip()]
    (OUT / "gates.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
