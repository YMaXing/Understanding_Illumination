#!/usr/bin/env python3
"""Failure walkthrough, Step 3 (descriptive what-ifs; dev v2 + synthetic only, held-out protected for validation).

    illumination_edge/run.sh walkthrough_step3.py grid       # H33 x H32 joint grid -> walkthrough/step3/H33_H32.md

H33 x H32 joint grid on dev v2 (10 images, 871 pairs). The detector is step - material (frozen); only its soft map
and, for H32, its illumination mask change:
  plateau r0 in {1, 2, 3} px  x  Gaussian fall-off sigma in {1, 2, 3} px  x  thin-band dropping {off, on}
  w_illum = 1 - (1 - 0.05) soft, soft = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma, d = distance to
  the illumination mask (candidates.soft_map with these r0 / sigma). The frozen soft map is r0 2, sigma 1, dropping off.
Thin-band dropping (H32): remove step - material pixels that are (a) one edge of a paired opposite-polarity edge
(another step - material pixel within 8 px along the pixel's L_2 gradient normal, whose L_2 gradient points the other
way), or (b) thin by scale (pixel |s(8)| / |s(2)| < 0.4, importance.pixel_s; the pixel analogue of QUEUE item 2a).
Per pair (weights |s(4)|):
  i/b  centre-rule hit (illumination pixel within 1 px of the segment); weight-relaxed: w_illum < 0.5 somewhere in the
       edge zone (segment band, +-2 px along it around the located edge). Thin vs non-thin i/b by walkthrough.thin_of.
  m    any-m confusion (centre rule); harm zone / strict / weight exactly as the walkthrough (geometry = geom_v1_1 w), and
       the same with geometry = min(depth, fold) channels (Laplacian relaxation restricted).
Check: the frozen cell reproduces the walkthrough descriptors (hit, called, at boundary, three harm rules, both
geometries) on every pair.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import common as C
import walkthrough as W

OUT = W.DOC / "step3"
R0S, SIGS, DROPS = (1, 2, 3), (1, 2, 3), (False, True)
W_MIN = 0.05


def thin_pixels(il, L2, Ls2, Ls8, rule="or"):
    """H32 pixel rule: paired opposite-polarity edge within 8 px along the gradient normal, OR (first pass) / AND
    (stricter, 2026-11-11) thin by scale (|s(8)|/|s(2)| < 0.4)."""
    import importance as IM
    H, Wd = il.shape
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(il)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    paired = np.zeros(len(rr), bool)
    for d in range(1, 9):
        for sgn in (1, -1):
            r2 = np.clip(np.rint(rr + sgn * d * ny).astype(int), 0, H - 1)
            c2 = np.clip(np.rint(cc + sgn * d * nx).astype(int), 0, Wd - 1)
            hit = il[r2, c2] & ((gy[r2, c2] * ny + gx[r2, c2] * nx) < 0)
            paired |= hit
    s2 = IM.pixel_s(Ls2, rr, cc, 2.0)
    s8 = IM.pixel_s(Ls8, rr, cc, 8.0)
    by_scale = s8 / np.maximum(s2, 1e-9) < 0.4
    thin = (paired | by_scale) if rule == "or" else (paired & by_scale)
    out = np.zeros_like(il)
    out[rr[thin], cc[thin]] = True
    return out, int(paired.sum()), int(thin.sum())


def _grid_one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import m_confusion as MC
    stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    il = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    zg = np.load(cfg["geom"] / f"{stem}.npz")
    gw = zg["w"].astype(np.float32)
    up = lambda a: cv2.resize(a.astype(np.float32), (Wd, H), interpolation=cv2.INTER_LINEAR)
    w_nl = np.minimum(up(zg["depth_w_net"]), up(zg["fold_w_net"]))
    lum = IM.lum(img)
    L2 = IM.smooth(lum, 2.0)
    thin_px, n_paired, n_thin = thin_pixels(il, L2, L2, IM.smooth(lum, 8.0))
    masks = {False: il, True: il & ~thin_px}
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    geo = {}
    for r in recs:
        q = pairs[r["t"]]
        a, b, L, u = W.geo(q)
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - r["edge_pos"]) <= 2
        geo[r["t"]] = (q, a, u, zr[sel], zc[sel])
    out = {}
    for drop in DROPS:
        m_ = masks[drop]
        dist = C.dist_to(m_)
        det = {}
        for r in recs:
            q, a, u, zr, zc = geo[r["t"]]
            pts = MC.seg_hits(q, m_)
            hit = len(pts) > 0
            bp = np.zeros((0, 2), int)
            if hit and r["type"] == "m":
                tp = (pts[:, 0] - a[0]) * u[0] + (pts[:, 1] - a[1]) * u[1]
                bp = pts[np.abs(tp - r["edge_pos"]) <= 2]
            det[r["t"]] = (hit, bp)
        for r0 in R0S:
            for sg in SIGS:
                soft = np.where(dist <= r0 + 3 * sg, np.exp(-np.maximum(dist - r0, 0) ** 2 / (2 * sg ** 2)), 0).astype(np.float32)
                wi = 1 - (1 - W_MIN) * soft
                cellv = []
                for r in recs:
                    q, a, u, zr, zc = geo[r["t"]]
                    hit, bp = det[r["t"]]
                    e = dict(t=r["t"], hit=hit)
                    wz = wi[zr, zc] if len(zr) else np.ones(0)
                    if r["type"] != "m":
                        e["wrelax"] = bool(len(zr) and (wz < 0.5).any())
                    else:
                        at_b = bool(hit and len(bp))
                        e["at_b"] = at_b
                        for tag, gm in (("", gw), ("_nolap", w_nl)):
                            cov = bool(len(zr) and (gm[zr, zc] < 0.5).any())
                            e["zone" + tag] = at_b and not cov
                            e["strict" + tag] = at_b and bool((gm[bp[:, 0], bp[:, 1]] >= 0.5).any())
                            e["weight" + tag] = bool(len(zr) and ((wz < 0.5) & (gm[zr, zc] >= 0.5)).any())
                    cellv.append(e)
                out[(r0, sg, drop)] = cellv
    return stem, out, dict(n_il=int(il.sum()), n_paired=n_paired, n_thin=n_thin)


def evaluate(mask, wi, recs, geo, gw, w_nl):
    """Per-pair centre-rule hit, i/b weight-relaxed, and m harm (zone / strict / weight, both geometries)."""
    import m_confusion as MC
    cellv = []
    for r in recs:
        q, a, u, zr, zc = geo[r["t"]]
        pts = MC.seg_hits(q, mask)
        hit = len(pts) > 0
        e = dict(t=r["t"], hit=hit)
        wz = wi[zr, zc] if len(zr) else np.ones(0)
        if r["type"] != "m":
            e["wrelax"] = bool(len(zr) and (wz < 0.5).any())
        else:
            bp = np.zeros((0, 2), int)
            if hit:
                tp = (pts[:, 0] - a[0]) * u[0] + (pts[:, 1] - a[1]) * u[1]
                bp = pts[np.abs(tp - r["edge_pos"]) <= 2]
            at_b = bool(hit and len(bp))
            e["at_b"] = at_b
            for tag, gm in (("", gw), ("_nolap", w_nl)):
                cov = bool(len(zr) and (gm[zr, zc] < 0.5).any())
                e["zone" + tag] = at_b and not cov
                e["strict" + tag] = at_b and bool((gm[bp[:, 0], bp[:, 1]] >= 0.5).any())
                e["weight" + tag] = bool(len(zr) and ((wz < 0.5) & (gm[zr, zc] >= 0.5)).any())
        cellv.append(e)
    return cellv


def soft_fixed(mask, r0, sg):
    d = C.dist_to(mask)
    soft = np.where(d <= r0 + 3 * sg, np.exp(-np.maximum(d - r0, 0) ** 2 / (2 * sg ** 2)), 0).astype(np.float32)
    return 1 - (1 - W_MIN) * soft


def transition_plateau(mask, L):
    """Per detection pixel: half its 10-90% transition width (unsmoothed log luma along its gradient normal), 1-3 px."""
    from scipy import ndimage as ndi
    gy, gx = np.gradient(ndi.gaussian_filter(L, 1.0))
    rr, cc = np.nonzero(mask)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g                    # points dark -> bright
    ts = np.arange(-8, 8.01, 0.5)
    P = np.stack([ndi.map_coordinates(L, [rr + t * ny, cc + t * nx], order=1, mode="nearest") for t in ts], 1)
    lo, hi = np.median(P[:, :4], 1), np.median(P[:, -4:], 1)
    span = np.maximum(hi - lo, 1e-6)
    f = (P - lo[:, None]) / span[:, None]
    c = len(ts) // 2
    left = f[:, :c + 1][:, ::-1] <= 0.1                          # first sample at or below 10% going left from the centre
    right = f[:, c:] >= 0.9                                      # first at or above 90% going right
    kl = np.where(left.any(1), left.argmax(1), c)
    kr = np.where(right.any(1), right.argmax(1), len(ts) - 1 - c)
    width = (kl + kr) * 0.5
    return rr, cc, np.clip(width / 2, 1, 3), width


def soft_adaptive(mask, rr, cc, r0p, sg=1.0):
    from scipy import ndimage as ndi
    r0map = np.zeros(mask.shape, np.float32)
    r0map[rr, cc] = r0p
    d, (ir, ic) = ndi.distance_transform_edt(~mask, return_indices=True)
    r0n = r0map[ir, ic]
    soft = np.where(d <= r0n + 3 * sg, np.exp(-np.maximum(d - r0n, 0) ** 2 / (2 * sg ** 2)), 0).astype(np.float32)
    return 1 - (1 - W_MIN) * soft


def h29_mask(stem, raw):
    """H29: skip the coarse check where the fine strength is >= 2 x hi; then min length 10 as the detector; step -
    material with these material edges (raw & dist > 2)."""
    from scipy import ndimage as ndi
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    fine = me["fine"].astype(np.float32)
    fcand, support = sp["fcand"].astype(bool), sp["support"].astype(bool)
    pre = fcand & (support | (fine >= 2 * W.HI))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    mat2 = pre & (ln >= 10)[lab]
    return raw & ~(C.dist_to(mat2) <= 2), int(mat2.sum()), int(sp["final"].sum())


def _grid2_one(job):
    cv2.setNumThreads(1)
    import importance as IM
    stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    il = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    zg = np.load(cfg["geom"] / f"{stem}.npz")
    gw = zg["w"].astype(np.float32)
    up = lambda a: cv2.resize(a.astype(np.float32), (Wd, H), interpolation=cv2.INTER_LINEAR)
    w_nl = np.minimum(up(zg["depth_w_net"]), up(zg["fold_w_net"]))
    lum = IM.lum(img)
    L2, L8 = IM.smooth(lum, 2.0), IM.smooth(lum, 8.0)
    thin_or, _, n_or = thin_pixels(il, L2, L2, L8, "or")
    thin_and, _, n_and = thin_pixels(il, L2, L2, L8, "and")
    pr = W.load_probe(stem, (H, Wd))
    rr, cc, r0p, width = transition_plateau(il, pr["L"].astype(np.float64))
    il_h29, n_mat2, n_mat = h29_mask(stem, raw)
    assert np.array_equal(raw & ~(C.dist_to(np.load(W.CACHE / "me" / f"{stem}_supp.npz")["final"].astype(bool)) <= 2), il)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    geo = {}
    for r in recs:
        q = pairs[r["t"]]
        a, b, L, u = W.geo(q)
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - r["edge_pos"]) <= 2
        geo[r["t"]] = (q, a, u, zr[sel], zc[sel])
    V = {"frozen (2/1)": (il, soft_fixed(il, 2, 1)), "H33 1/1": (il, soft_fixed(il, 1, 1)),
         "H33 adaptive plateau, sigma 1": (il, soft_adaptive(il, rr, cc, r0p)),
         "H32 OR, 2/1": (il & ~thin_or, soft_fixed(il & ~thin_or, 2, 1)),
         "H32 AND, 2/1": (il & ~thin_and, soft_fixed(il & ~thin_and, 2, 1)),
         "H32 AND, 1/1": (il & ~thin_and, soft_fixed(il & ~thin_and, 1, 1)),
         "H29 coarse skip (fine >= 2 hi), 2/1": (il_h29, soft_fixed(il_h29, 2, 1)),
         "H29 + plateau 1 / sigma 1": (il_h29, soft_fixed(il_h29, 1, 1))}
    out = {k: evaluate(m_, wi, recs, geo, gw, w_nl) for k, (m_, wi) in V.items()}
    return stem, out, dict(n_il=int(il.sum()), n_or=n_or, n_and=n_and, plateau_med=float(np.median(r0p)) if len(r0p) else None,
                           width_med=float(np.median(width)) if len(width) else None, n_h29=int(il_h29.sum()), n_mat=n_mat, n_mat2=n_mat2)


def metrics(recs, cell):
    by = {e["t"]: e for e in cell}
    ib = [r for r in recs if r["type"] != "m"]
    m = [r for r in recs if r["type"] == "m"]
    wsh = lambda X, f: sum(r["w4"] for r in X if f(by[r["t"]])) / max(sum(r["w4"] for r in X), 1e-12)
    thin = [r for r in ib if W.thin_of(r)]
    non = [r for r in ib if not W.thin_of(r)]
    return dict(rec=wsh(ib, lambda e: e["hit"]), rec_thin=wsh(thin, lambda e: e["hit"]), rec_non=wsh(non, lambda e: e["hit"]),
                wrec=wsh(ib, lambda e: e["wrelax"]), wrec_thin=wsh(thin, lambda e: e["wrelax"]), wrec_non=wsh(non, lambda e: e["wrelax"]),
                conf=wsh(m, lambda e: e["hit"]), zone=wsh(m, lambda e: e["zone"]), strict=wsh(m, lambda e: e["strict"]),
                weight=wsh(m, lambda e: e["weight"]), zone_nl=wsh(m, lambda e: e["zone_nolap"]),
                strict_nl=wsh(m, lambda e: e["strict_nolap"]), weight_nl=wsh(m, lambda e: e["weight_nolap"]),
                n_thin=len(thin), n_non=len(non))


def cmd_grid(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    stems = cfg["stems"]
    jobs = [(s, cfg, [r for r in D if r["image"] == s]) for s in stems]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_grid_one, jobs))
    cells = {}
    info = {}
    for stem, out, inf in res:
        info[stem] = inf
        for k, v in out.items():
            cells.setdefault(k, []).extend(v)
    # check: the frozen cell reproduces the walkthrough descriptors
    by = {r["t"]: r for r in D}
    bad = []
    for e in cells[(2, 1, False)]:
        r = by[e["t"]]
        chk = [("hit", e["hit"], r["hit"])]
        if r["type"] == "m":
            chk += [("called", e["hit"], r["called"]), ("at_b", e["at_b"], bool(r["called"] and r["at_boundary"])),
                    ("zone", e["zone"], r["harmful"]), ("strict", e["strict"], r["harmful_strict"]), ("weight", e["weight"], r["harm_weight"]),
                    ("zone_nl", e["zone_nolap"], r["harm_nolap"]), ("strict_nl", e["strict_nolap"], r["harm_nolap_strict"]),
                    ("weight_nl", e["weight_nolap"], r["harm_weight_nolap"])]
        for nm, x, y in chk:
            if bool(x) != bool(y):
                bad.append((e["t"], nm, x, y))
    L = ["# Step 3 (1)+(2): H33 soft-map width x H32 thin-band dropping (dev v2; descriptive)", "",
         "Held-out protected: dev v2 only. Definitions: `walkthrough_step3.py` docstring. |s(4)|-weighted shares. Frozen soft map = "
         "plateau 2 px, fall-off sigma 1 px, dropping off (marked **frozen**).", "",
         f"Check: the frozen cell reproduces the walkthrough descriptors on all {len(cells[(2, 1, False)])} dev pairs: "
         + ("**yes**" if not bad else f"**NO** ({len(bad)} mismatches, e.g. {bad[:3]})") + ".", "",
         "Thin-band dropping removes, per image (paired-edge pixels / all thin pixels / all step - material pixels): " +
         ", ".join(f"{s[-3:]} {info[s]['n_paired']}/{info[s]['n_thin']}/{info[s]['n_il']}" for s in stems) + ".", ""]
    for lab, X in (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"])):
        ts = {r["t"] for r in X}
        L += [f"## {lab}", "",
              "| plateau | sigma | thin drop | i+b recall, centre rule: all / thin / non-thin | i+b weight-relaxed (w_illum < 0.5 at the edge): all / thin / non-thin | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted: zone / strict / weight |",
              "|---|---|---|---|---|---|---|---|"]
        for drop in DROPS:
            for r0 in R0S:
                for sg in SIGS:
                    M = metrics(X, [e for e in cells[(r0, sg, drop)] if e["t"] in ts])
                    fz = " **frozen**" if (r0, sg, drop) == (2, 1, False) else ""
                    L.append(f"| {r0}{fz} | {sg} | {'on' if drop else 'off'} | {M['rec']:.3f} / {M['rec_thin']:.3f} / {M['rec_non']:.3f} | "
                             f"{M['wrec']:.3f} / {M['wrec_thin']:.3f} / {M['wrec_non']:.3f} | {M['conf']:.3f} | "
                             f"{M['zone']:.3f} / {M['strict']:.3f} / {M['weight']:.3f} | {M['zone_nl']:.3f} / {M['strict_nl']:.3f} / {M['weight_nl']:.3f} |")
        M0 = metrics(X, [e for e in cells[(2, 1, False)] if e["t"] in ts])
        L += ["", f"({M0['n_thin']} thin / {M0['n_non']} non-thin i/b pairs.)", ""]
        # per primary class: harm (weight rule) at the frozen soft map, dropping off vs on
        F = [r for r in X if r["failure"] == "precision"]
        b0 = {e["t"]: e for e in cells[(2, 1, False)]}
        b1 = {e["t"]: e for e in cells[(2, 1, True)]}
        L += ["Per precision class at the frozen soft map (plateau 2, sigma 1): harmful confusions, zone / weight rule, dropping off -> on", "",
              "| class | confusions | zone off -> on | weight off -> on |", "|---|---|---|---|"]
        for c in W.P_ORDER + [W.UNCL]:
            Y = [r for r in F if r["class"] == c]
            if not Y:
                continue
            L.append(f"| {c} | {len(Y)} | {sum(b0[r['t']]['zone'] for r in Y)} -> {sum(b1[r['t']]['zone'] for r in Y)} | "
                     f"{sum(b0[r['t']]['weight'] for r in Y)} -> {sum(b1[r['t']]['weight'] for r in Y)} |")
        L.append("")
    (OUT / "H33_H32.md").write_text("\n".join(L) + "\n")
    json.dump({f"{k[0]}|{k[1]}|{int(k[2])}": v for k, v in cells.items()}, open(W.OUT / "step3_grid_dev.json", "w"))
    print("\n".join(L))
    if bad:
        raise SystemExit("frozen cell does not reproduce the walkthrough descriptors")


def cmd_grid2(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    stems = cfg["stems"]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_grid2_one, [(s, cfg, [r for r in D if r["image"] == s]) for s in stems]))
    cells, info = {}, {}
    for stem, out, inf in res:
        info[stem] = inf
        for k, v in out.items():
            cells.setdefault(k, []).extend(v)
    by = {r["t"]: r for r in D}
    bad = [e["t"] for e in cells["frozen (2/1)"] if bool(e["hit"]) != bool(by[e["t"]]["hit"]) or
           (by[e["t"]]["type"] == "m" and (bool(e["zone"]) != bool(by[e["t"]]["harmful"]) or bool(e["weight"]) != bool(by[e["t"]]["harm_weight"])))]
    json.dump(cells, open(W.OUT / "step3_grid2_dev.json", "w"))
    json.dump(info, open(W.OUT / "step3_grid2_info.json", "w"))
    print("frozen check:", "ok" if not bad else f"{len(bad)} mismatches")
    for s in stems:
        print(s, info[s])
    if bad:
        raise SystemExit(1)


def cmd_report2(args):
    """H32 (stricter rule) and H33 (adaptive plateau) -> step3/H32_AND_H33_adaptive.md; H29 -> step3/H29.md."""
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    cells = json.loads((W.OUT / "step3_grid2_dev.json").read_text())
    info = json.loads((W.OUT / "step3_grid2_info.json").read_text())
    scopes = (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"]))
    hdr = ["| variant | non-thin i+b recall (centre) | thin-pair recall (centre; loss intended) | i+b weight-relaxed: non-thin / thin | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted: zone / strict / weight |",
           "|---|---|---|---|---|---|---|"]

    def row(k, X):
        ts = {r["t"] for r in X}
        M = metrics(X, [e for e in cells[k] if e["t"] in ts])
        return (f"| {k} | {M['rec_non']:.3f} | {M['rec_thin']:.3f} | {M['wrec_non']:.3f} / {M['wrec_thin']:.3f} | {M['conf']:.3f} | "
                f"{M['zone']:.3f} / {M['strict']:.3f} / {M['weight']:.3f} | {M['zone_nl']:.3f} / {M['strict_nl']:.3f} / {M['weight_nl']:.3f} |")

    def classes(keys, X):
        F = [r for r in X if r["failure"] == "precision"]
        Ls = ["| class | confusions | " + " | ".join(f"{k}: zone / weight harmful" for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
        by = {k: {e["t"]: e for e in cells[k]} for k in keys}
        for c in W.P_ORDER + [W.UNCL]:
            Y = [r for r in F if r["class"] == c]
            if Y:
                Ls.append(f"| {c} | {len(Y)} | " + " | ".join(f"{sum(by[k][r['t']]['zone'] for r in Y)} / {sum(by[k][r['t']]['weight'] for r in Y)}" for k in keys) + " |")
        return Ls
    L = ["# Step 3 (1)+(2), second pass: H32 stricter rule and H33 adaptive plateau (dev v2; descriptive)", "",
         "Held-out protected. Same evaluation as `H33_H32.md`; the frozen row reproduces the walkthrough descriptors. |s(4)|-weighted.", "",
         "Pixels removed by the H32 rules (OR / AND) per image: " + ", ".join(f"{s_[-3:]} {v['n_or']}/{v['n_and']} of {v['n_il']}" for s_, v in info.items()) + ".",
         "Adaptive plateau (half the 10-90% transition width, 1-3 px), median per image: " + ", ".join(f"{s_[-3:]} {v['plateau_med']}" for s_, v in info.items()) + " px.", ""]
    keys = ["frozen (2/1)", "H33 1/1", "H33 adaptive plateau, sigma 1", "H32 OR, 2/1", "H32 AND, 2/1", "H32 AND, 1/1"]
    for lab, X in scopes:
        L += [f"## {lab}", ""] + hdr + [row(k, X) for k in keys] + ["", "Harmful confusions by class:", ""] + classes(keys, X) + [""]
    (OUT / "H32_AND_H33_adaptive.md").write_text("\n".join(L) + "\n")
    # H29
    L = ["# Step 3 (3): H29 coarse-check skip where the fine strength is >= 2 x hi (dev v2; descriptive)", "",
         "Material edges rebuilt from the detector's own stages (`walkthrough.py suppress`), with the coarse-support requirement "
         "waived where fine D >= 8, then the detector's min length 10; step - material = raw step minus pixels within 2 px of "
         "these material edges; frozen soft map. Held-out protected.", "",
         "Material-edge pixels, detector -> H29, per image: " + ", ".join(f"{s_[-3:]} {v['n_mat']} -> {v['n_mat2']}" for s_, v in info.items()) +
         ". Step - material pixels: " + ", ".join(f"{s_[-3:]} {v['n_il']} -> {v['n_h29']}" for s_, v in info.items()) + ".", ""]
    f0 = {e["t"]: e for e in cells["frozen (2/1)"]}
    f1 = {e["t"]: e for e in cells["H29 coarse skip (fine >= 2 hi), 2/1"]}
    for lab, X in scopes:
        ib = [r for r in X if r["type"] != "m"]
        m = [r for r in X if r["type"] == "m"]
        wsum = lambda Y: sum(r["w4"] for r in Y)
        lost = [r for r in ib if f0[r["t"]]["hit"] and not f1[r["t"]]["hit"]]
        gained = [r for r in ib if not f0[r["t"]]["hit"] and f1[r["t"]]["hit"]]
        L += [f"## {lab}", "", *hdr[:2], row("frozen (2/1)", X), row("H33 1/1", X), row("H29 coarse skip (fine >= 2 hi), 2/1", X),
              row("H29 + plateau 1 / sigma 1", X), "",
              f"- i/b pairs lost (hit -> miss): {len(lost)} (|s|-weighted share of all i/b {wsum(lost) / max(wsum(ib), 1e-12):.3f}; thin {sum(W.thin_of(r) for r in lost)}); gained: {len(gained)}."]
        for nm, k in (("confusion (any-m)", "hit"), ("zone harm", "zone"), ("strict harm", "strict"), ("weight harm", "weight")):
            fixed = [r for r in m if f0[r["t"]][k] and not f1[r["t"]][k]]
            new = [r for r in m if not f0[r["t"]][k] and f1[r["t"]][k]]
            L.append(f"- m pairs, {nm}: fixed {len(fixed)} (|s|-weighted {wsum(fixed) / max(wsum(m), 1e-12):.3f}), new {len(new)}.")
        G = [r for r in X if r["failure"] == "precision" and r["class"] == "P-GATING"]
        Gf = [r for r in G if not f1[r["t"]]["hit"]]
        Gh = [r for r in G if r["harmful"]]
        L.append(f"- P-GATING: {len(G)} confusions; no longer confused {len(Gf)} ({len(Gf) / max(len(G), 1):.2f}); harmful (zone) {len(Gh)} -> "
                 f"{sum(f1[r['t']]['zone'] for r in Gh)}.")
        L += ["", "By class (confusions no longer confused / zone-harmful fixed):", "", "| class | confusions | no longer confused | zone-harmful fixed |", "|---|---|---|---|"]
        F = [r for r in X if r["failure"] == "precision"]
        for c in W.P_ORDER + [W.UNCL]:
            Y = [r for r in F if r["class"] == c]
            if Y:
                L.append(f"| {c} | {len(Y)} | {sum(not f1[r['t']]['hit'] for r in Y)} | {sum(f0[r['t']]['zone'] and not f1[r['t']]['zone'] for r in Y)} |")
        L.append("")
    (OUT / "H29.md").write_text("\n".join(L) + "\n")
    print((OUT / "H32_AND_H33_adaptive.md").read_text())
    print((OUT / "H29.md").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("grid", "grid2", "report2"):
        g = sub.add_parser(nm)
        g.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    dict(grid=cmd_grid, grid2=cmd_grid2, report2=cmd_report2)[args.cmd](args)


if __name__ == "__main__":
    main()
