#!/usr/bin/env python3
"""Standalone recomputation of the material detector's fine-pass statistic at single pixels (diag_076, item 3-5).

Imports numpy, scipy and cv2 (TIFF reading only) - NOT material_edges.py, common.py or any project module. It reimplements
from the spec (material_edges.py docstring): per pixel and orientation t (edge normal (cos t, sin t) in (col, row)), two
half-disks of radius r with the band |s| <= guard removed, noise-weighted log-RGB means m_L, m_R and covariances S_L, S_R;
  dpar = u . (m_L - m_R)  (u = the pixel's unit ISD)    dmu = sqrt(|dm|^2 - dpar^2)
  T_s = tr S_s - u^T S_s u - 2 n_s / (k w_s)             (in-plane texture variance minus expected noise, clipped at 0)
  D_mu = max(0, dmu - alpha |dpar|) / sqrt(floor^2 + (T_L + T_R)/4)
  D_tex = 0.5 |ln((T_L/2 + floor^2) / (T_R/2 + floor^2))|        D = hypot(D_mu, D_tex), max over 8 orientations
Weights: w = (1 / var_log) / mean over valid pixels of (1 / var_log); var_log = mean_c (g_c I_c + r2_c) / I_c^2 from the
noise model var I_c = g_c I_c + r2_c, fitted (reimplemented) as material_edges.estimate_noise's spec: local variance of
the 3x3 high-pass residual (7x7, / 0.889), 5th percentile / 0.75 per log-spaced intensity bin (30 edges, > 2000 px), NNLS.
Float64 throughout (the detector uses float32 sums), so small relative differences are expected.

    python diag_076_indep.py IMG.tif ISD.tiff PIXELS.json OUT.json
PIXELS.json: {"crossing": [r, c], "boundary": [[r, c], ...] (in-plane trace), "raw_boundary": [[r, c], ...] (raw step contour;
used for the +-2 px exclusion when present), "trace_pixels": [...]}. Orientations with an empty half-disk are skipped;
half-disk pixel counts are reported (radius 2 with the detector's guard 1.5 leaves 1-2 pixels per side: degenerate).
"""

import json
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls

FLOOR, ALPHA, GUARD, RADIUS, N_OR = 0.03, 0.06, 1.5, 4.0, 8


def noise_model(img):
    params = []
    for c in range(3):
        x = img[..., c].astype(np.float64)
        resid = x - ndi.uniform_filter(x, 3)
        lv = ndi.uniform_filter(resid * resid, 7) / 0.889
        mu = ndi.uniform_filter(x, 7)
        ok = (mu > 5) & (mu < 65000)
        edges = np.geomspace(max(mu[ok].min(), 5), mu[ok].max(), 30)
        idx = np.digitize(mu, edges)
        xs, ys = [], []
        for b in range(1, len(edges)):
            m = ok & (idx == b)
            if m.sum() > 2000:
                xs.append(np.median(mu[m]))
                ys.append(np.percentile(lv[m], 5) / 0.75)
        coef, _ = nnls(np.stack([xs, np.ones(len(xs))], 1), np.array(ys))
        params.append((float(coef[0]), float(max(coef[1], 1.0))))
    return params


def side(p, w, valid, rows, cols):
    ww = w[rows, cols]
    pp = p[rows, cols]
    sw = ww.sum()
    m = (ww[:, None] * pp).sum(0) / sw
    S = (ww[:, None, None] * pp[:, :, None] * pp[:, None, :]).sum(0) / sw - np.outer(m, m)
    return m, S, sw, float(valid[rows, cols].sum())


def at_pixel(p, w, valid, k, u, r0, c0, radius=RADIUS, guard=GUARD, alpha=ALPHA, T_zero=False, exclude=None, orient=None):
    """Statistic at pixel (r0, c0) for every orientation; returns per-orientation dicts and the best. exclude(rr, cc) -> bool
    mask of pixels to drop from the TEXTURE term only (means unchanged)."""
    R = int(np.ceil(radius))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float64)
    disk = xx ** 2 + yy ** 2 <= radius ** 2
    out = []
    for o in range(N_OR) if orient is None else [orient]:
        t = o * np.pi / N_OR
        s = xx * np.cos(t) + yy * np.sin(t)
        res = {}
        if min((disk & (s > guard)).sum(), (disk & (s < -guard)).sum()) < 1:
            out.append(dict(orient=o, theta_deg=float(np.degrees(t)), skipped="an empty half-disk", D=float("-inf")))
            continue
        for nm, msk in (("L", disk & (s > guard)), ("R", disk & (s < -guard))):
            rr, cc = np.nonzero(msk)
            rr, cc = rr - R + r0, cc - R + c0
            m, S, sw, n = side(p, w, valid, rr, cc)
            T = max(np.trace(S) - u @ S @ u - 2 * n / (k * sw), 0.0)
            T_ex, n_keep = None, None
            if exclude is not None:
                keep = ~exclude(rr, cc)
                n_keep = int(keep.sum())
                if n_keep >= 2:
                    m2, S2, sw2, n2 = side(p, w, valid, rr[keep], cc[keep])
                    T_ex = max(np.trace(S2) - u @ S2 @ u - 2 * n2 / (k * sw2), 0.0)
            res[nm] = dict(m=m, T=T, T_ex=T_ex, n=n, npx=int(msk.sum()), n_keep=n_keep)
        dm = res["L"]["m"] - res["R"]["m"]
        dpar = float(u @ dm)
        dmu = float(np.sqrt(max(dm @ dm - dpar ** 2, 0)))

        def D_of(TL, TR):
            Dmu = max(dmu - alpha * abs(dpar), 0) / np.sqrt(FLOOR ** 2 + (TL + TR) / 4)
            Dtex = 0.5 * abs(np.log((TL / 2 + FLOOR ** 2) / (TR / 2 + FLOOR ** 2)))
            return float(Dmu), float(Dtex), float(np.hypot(Dmu, Dtex))
        TL, TR = (0.0, 0.0) if T_zero else (res["L"]["T"], res["R"]["T"])
        Dmu, Dtex, D = D_of(TL, TR)
        e = dict(orient=o, theta_deg=float(np.degrees(t)), dmu=dmu, dpar=dpar, T_L=TL, T_R=TR, T_sum=TL + TR, Dmu=Dmu, Dtex=Dtex, D=D,
                 n_L=res["L"]["npx"], n_R=res["R"]["npx"])
        if exclude is not None:
            e.update(n_keep_L=res["L"]["n_keep"], n_keep_R=res["R"]["n_keep"])
        if exclude is not None and res["L"]["T_ex"] is not None and res["R"]["T_ex"] is not None:
            e.update(T_L_ex=res["L"]["T_ex"], T_R_ex=res["R"]["T_ex"])
            e["Dmu_ex"], e["Dtex_ex"], e["D_ex"] = D_of(res["L"]["T_ex"], res["R"]["T_ex"])
        out.append(e)
    best = max(out, key=lambda e: e["D"])
    return dict(best=best, all=out)


def main():
    img_p, isd_p, pix_p, out_p = sys.argv[1:5]
    bgr = cv2.imread(img_p, cv2.IMREAD_UNCHANGED)
    img = np.ascontiguousarray(bgr[..., ::-1]).astype(np.float64)          # RGB
    isd = cv2.imread(isd_p, cv2.IMREAD_UNCHANGED).astype(np.float64)
    PX = json.loads(open(pix_p).read())
    noise = noise_model(img)
    valid = np.all((img > 0) & (img < 65000), -1)
    p = np.log(np.maximum(img, 1.0))
    var_log = np.mean([(g * img[..., c] + r2) / np.maximum(img[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], 0)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = float(inv[valid].mean())
    w = inv / k
    r0, c0 = PX["crossing"]
    u = isd[r0, c0] / np.linalg.norm(isd[r0, c0])
    B = np.array(PX.get("raw_boundary") or PX["boundary"], np.float64)   # the raw step contour (physical boundary) when given

    def near_boundary(rr, cc, band=2.0):
        d = np.min(np.hypot(rr[:, None] - B[None, :, 0], cc[:, None] - B[None, :, 1]), 1)
        return d <= band

    res = dict(noise=noise, k=k, pixel=[r0, c0], u=u.tolist())
    res["standard"] = at_pixel(p, w, valid, k, u, r0, c0, exclude=near_boundary)
    res["guard2"] = at_pixel(p, w, valid, k, u, r0, c0, guard=2.0)
    res["cf_T0"] = at_pixel(p, w, valid, k, u, r0, c0, T_zero=True)
    res["cf_alpha0"] = at_pixel(p, w, valid, k, u, r0, c0, alpha=0.0)
    res["cf_radius2"] = at_pixel(p, w, valid, k, u, r0, c0, radius=2.0)
    res["cf_radius2_guard075"] = at_pixel(p, w, valid, k, u, r0, c0, radius=2.0, guard=0.75)   # supplementary: two changes
    res["cf_radius8"] = at_pixel(p, w, valid, k, u, r0, c0, radius=8.0)
    # the same statistics along the traced boundary pixels (standard settings), for the +-10 px table cross-check
    res["trace"] = []
    for (rb, cb) in PX.get("trace_pixels", []):
        ub = isd[rb, cb] / np.linalg.norm(isd[rb, cb])
        res["trace"].append(dict(pixel=[rb, cb], **at_pixel(p, w, valid, k, ub, rb, cb)["best"]))
    open(out_p, "w").write(json.dumps(res, indent=1, default=float))
    print("written", out_p)


if __name__ == "__main__":
    main()
