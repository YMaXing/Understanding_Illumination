#!/usr/bin/env python3
"""Phase 0.4: per-image, per-channel noise model sigma_I^2 = a*I + b on the linear TIFF, fitted from flat patches.

    illumination_edge/run.sh study1/noise_model.py fit [--workers 6]

Method (per channel c):
  local mean      mu = 7x7 box mean of I_c
  local variance  lv = 7x7 box mean of r^2 / (1 - 1/9), r = I_c - 3x3 box mean of I_c (white-noise correction; the 3x3
                  high-pass also removes linear shading inside the window)
  flat patches    window unsaturated in every channel (7x7 max < 65000, min > 0) and low gradient: |grad G_1.5 * I_c|
                  (structure, mostly noise-free at sigma 1.5) at or below the 25th percentile of its intensity bin
  bins            30 log-spaced intensity bins with >= 8000 candidate pixels; per bin the median mu and the 10th
                  percentile of lv over its flat pixels, divided by Q10_WHITE (the same statistic on simulated white
                  Gaussian noise of unit variance), so the bin value estimates the variance. A low quantile because
                  residual texture only ever inflates lv (median-based first version: R^2 < 0.5 on 9 of 10 images,
                  bright bins up to 1000x the dark ones' var / I; kept in the log as fit_v1)
  fit             a, b >= 0 by robust least squares in log space (soft-L1, f_scale 0.1); one-sided trimming as
                  common.estimate_noise_robust: bins more than ln 1.5 above the fit are dropped and the fit repeated
                  (up to 6 times)
Quality, per channel: bins used / available; R^2 of log(var) on the kept bins and on all bins; median and max
|log(measured / model)| on the kept bins; a spatial-correlation check (the same statistic with a 5x5 high-pass,
/ (1 - 1/25) and its own white-noise quantile: white noise gives ratio 1, correlated noise (demosaicing, denoising) a
larger one; median over kept bins); and the model at the image's median intensity against material_edges.estimate_noise
and common.estimate_noise_robust.
Saved: outputs/study1/noise/<stem>.json, plus summary.json.

Log noise used downstream: sigma_i(p)^2 ~ (a I + b) / I^2 per channel; for log luma (Rec.709 weights w, eps as the step
detector) sigma_lnY^2 = sum_c w_c^2 (a_c I_c + b_c) / (Y + eps)^2  (log_luma_var).
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import s1common as S

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

import common as C

REC709 = np.array([0.2126, 0.7152, 0.0722])
NOISE_DIR = S.OUT / "noise"


def _lv(x, k):
    r = x - ndi.uniform_filter(x, k)
    return ndi.uniform_filter(r * r, 7) / (1 - 1 / k ** 2)


_QW = {}


def q_white(k, q=10, n=1024, seed=0):
    """q-th percentile of lv (k x k high-pass) on unit-variance white Gaussian noise."""
    if (k, q) not in _QW:
        x = np.random.default_rng(seed).standard_normal((n, n))
        _QW[(k, q)] = float(np.percentile(_lv(x, k)[8:-8, 8:-8], q))
    return _QW[(k, q)]


def fit_image(img, q=10, trim=np.log(1.5), iters=6):
    I = img.astype(np.float64)
    ok_win = (ndi.maximum_filter(I.max(-1), 7) < C.SAT) & (ndi.minimum_filter(I.min(-1), 7) > 0)
    q3, q5 = q_white(3, q), q_white(5, q)
    out = []
    for c in range(3):
        x = I[..., c]
        mu = ndi.uniform_filter(x, 7)
        lv3, lv5 = _lv(x, 3), _lv(x, 5)
        xs_ = ndi.gaussian_filter(x, 1.5)
        g = np.hypot(ndi.sobel(xs_, 0), ndi.sobel(xs_, 1)) / 8
        ok = ok_win & (mu > 5)
        edges = np.geomspace(max(mu[ok].min(), 5), mu[ok].max(), 31)
        idx = np.digitize(mu, edges)
        xs, ys, ys5, ns = [], [], [], []
        for b in range(1, len(edges)):
            m = ok & (idx == b)
            if m.sum() < 8000:
                continue
            flat = m & (g <= np.percentile(g[m], 25))
            xs.append(float(np.median(mu[flat])))
            ys.append(float(np.percentile(lv3[flat], q) / q3))
            ys5.append(float(np.percentile(lv5[flat], q) / q5))
            ns.append(int(flat.sum()))
        xs, ys, ys5 = np.array(xs), np.array(ys), np.array(ys5)
        keep = np.ones(len(xs), bool)
        p = np.array([max(np.median(ys / xs), 1e-4), max(ys.min() * 0.5, 1e-3)])
        for _ in range(iters):
            f = lambda pp: np.log(pp[0] * xs[keep] + pp[1]) - np.log(ys[keep])
            p = least_squares(f, p, bounds=([0, 0], [np.inf, np.inf]), loss="soft_l1", f_scale=0.1).x
            res = np.log(ys) - np.log(p[0] * xs + p[1])
            new = res < trim
            if new.sum() < 3 or (new == keep).all():
                break
            keep = new
        a, b = (float(v) for v in p)
        lr = np.log(ys) - np.log(a * xs + b)
        r2 = lambda m: float(1 - np.sum(lr[m] ** 2) / np.sum((np.log(ys[m]) - np.log(ys[m]).mean()) ** 2))
        Imed = float(np.median(x[ok]))
        out.append(dict(a=a, b=b, n_bins=int(len(xs)), n_bins_kept=int(keep.sum()), n_flat_px=int(sum(ns)),
                        r2_log_kept=r2(keep), r2_log_all=r2(np.ones(len(xs), bool)),
                        med_abs_log_resid=float(np.median(np.abs(lr[keep]))), max_abs_log_resid=float(np.max(np.abs(lr[keep]))),
                        corr_ratio_5x5_over_3x3=float(np.median(ys5[keep] / ys[keep])),
                        I_median=Imed, var_at_median=a * Imed + b,
                        bins=dict(I=xs.tolist(), var=ys.tolist(), var5=ys5.tolist(), n=ns, kept=keep.tolist())))
    me = C.ME.estimate_noise(img)
    rob = C.estimate_noise_robust(img)
    for c in range(3):
        Im = out[c]["I_median"]
        out[c]["ME_estimate_noise"] = dict(a=float(me[c][0]), b=float(me[c][1]), var_at_median=float(me[c][0] * Im + me[c][1]))
        out[c]["estimate_noise_robust"] = dict(a=rob[c][0], b=rob[c][1], var_at_median=rob[c][0] * Im + rob[c][1])
    return out


def load(stem):
    """[(a, b)] per channel."""
    z = json.loads((NOISE_DIR / f"{stem}.json").read_text())
    return [(ch["a"], ch["b"]) for ch in z["channels"]]


def log_rgb_var(img, ab):
    """(H, W, 3) per-channel log-noise variance (a I + b) / I^2 (I clipped at 1, as material_edges)."""
    I = img.astype(np.float64)
    return np.stack([(a * I[..., c] + b) / np.maximum(I[..., c], 1.0) ** 2 for c, (a, b) in enumerate(ab)], -1)


def log_luma_var(img, ab, eps_rel=1e-3):
    """(H, W) variance of ln(Y + eps), Y = Rec.709 luma of the linear image, eps = eps_rel * p99(Y) (as step_edges)."""
    I = img.astype(np.float64)
    Y = I @ REC709
    valid = C.valid_mask(img)
    eps = eps_rel * float(np.percentile(Y[valid], 99))
    vY = sum(REC709[c] ** 2 * (a * I[..., c] + b) for c, (a, b) in enumerate(ab))
    return vY / (np.maximum(Y, 0) + eps) ** 2


def _one(stem):
    cv2.setNumThreads(1)
    img = C.load_rgb(C.IMAGE_DIR / f"{stem}.tif")
    ch = fit_image(img)
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    (NOISE_DIR / f"{stem}.json").write_text(json.dumps(dict(stem=stem, model="var(I_c) = a*I_c + b", channels=ch), indent=1))
    return stem, ch


def cmd_fit(a):
    rows = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, ch in ex.map(_one, S.DEV_STEMS):
            rows[stem] = [{k: v for k, v in c.items() if k != "bins"} for c in ch]
            print(stem, "  ".join(f"{'RGB'[i]}: a={c['a']:.3g} b={c['b']:.3g} kept={c['n_bins_kept']}/{c['n_bins']} R2log={c['r2_log_kept']:.2f} "
                                  f"|lr|={c['med_abs_log_resid']:.3f} corr={c['corr_ratio_5x5_over_3x3']:.2f} "
                                  f"vs_rob={c['var_at_median'] / c['estimate_noise_robust']['var_at_median']:.2f}" for i, c in enumerate(ch)), flush=True)
    (NOISE_DIR / "summary.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    cmd_fit(a)


if __name__ == "__main__":
    main()
