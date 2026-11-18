#!/usr/bin/env python3
"""Phase 2 (target-independent part): measured noise energy of each U2 filter as a function of intensity, per image.
Replaces the white-noise kappa * sigma^2 (owner, Checkpoint 0 item 3). Dev 10 + the former held-out 15 (dev since
2026-11-18). No pair, target or detector output is read.

    illumination_edge/run.sh study1/noise_energy.py fit [--workers 5]
    illumination_edge/run.sh study1/noise_energy.py check [--workers 5]    # model vs direct bounds, coverage (no targets)
    (U2 uses noise_energy.estimates(stem, filt, Ybar); filt in FILTERS)

ESTIMATES USED BY U2 (owner, 2026-11-18; errors push U2 towards not firing):
  model     E_f(Y) = v(Y) * m_f(sigma_c): v = the calibrated finest-scale pixel variance of log luma per bin (q_lv3 x the
            simulated lv3 factor), interpolated piecewise-linearly in (ln Y, ln v) between bin centres; beyond the data the
            two-parameter fit's shape anchored at the edge bin (v_edge * fit(Y) / fit(Y_edge)); m_f = the simulated mean
            energy of filter f for unit-variance noise of correlation width sigma_c. This is the form validated by LoG
            sigma 1 (direct / model, median 1.07). [A first check run used the bare two-parameter v(Y) fit, which drops most
            bright bins and underestimates them up to ~50x (LoG 1 check 0.02-0.80); replaced before use.]
  envelope  the direct per-bin measurement E_f(bin) (q_f * F_f), interpolated piecewise-linearly in (ln Y, ln E) between
            bin centres; nearest bin beyond them. It is an upper bound on the noise energy (structure only inflates it).
  lit side            the model (lower: a lit-side overestimate would shrink E_lit and push S_tex up)
  dark side           upper = max(model, envelope) (an underestimate would raise E_dark and push S_tex up); dark-side
                      pixels with Ybar beyond the data (outside the first..last bin centre) are flagged
  D_pat textured test the upper bound on both sides (fewer sides count as textured, so D_pat is defined less often)
  E0 (untextured floor) 4 x the median of the upper estimate over the image's usable pixels (replaces 4 kappa median
            sigma^2; the upper estimate because a larger floor compresses S_tex towards 0)
The two-parameter fits below (fits{}) were the first, direct-measurement version; they are kept for the record and are not
used by U2.

Signal: log luma L = ln(max(Y, 0) + eps), Y = Rec.709 luma of the linear TIFF, eps = 1e-3 * p99(Y over valid pixels)
(as the step detector). Filters on L (scipy, reflect border):
  log1   LoG, sigma 1 (gaussian_laplace; not scale-normalised)         energy h^2
  log2   LoG, sigma 2                                                    energy h^2
  grad1  Gaussian-derivative gradient, sigma 1 (orientation histograms)  energy gx^2 + gy^2
Intensity: Ybar = 7x7 box mean of Y. Usable pixels: every pixel within 9 px valid (0 < I < 65000 in all channels).
Bins: 30 log-spaced Ybar bins with >= 8000 usable pixels. Flat pixels: |grad G_1.5 * L| at or below the bin's 25th
percentile.
Per bin and filter: q_f = 10th percentile over flat pixels of the 7x7 box mean of the filter energy.

Calibration for correlated noise (the Phase 0 check found 5x5 / 3x3 high-pass variance ratios of 1.25-1.48):
  noise model   per-pixel log-noise variance v(Ybar) with Gaussian spatial correlation of width sigma_c (white noise blurred
                by G_sigma_c, rescaled to unit variance)
  sigma_c       from the measured ratio r = q10(lv5) / q10(lv3) over flat pixels (lv_k = 7x7 mean of the squared k x k
                high-pass residual / (1 - 1/k^2)), median over bins; matched to the same statistic, with the same flat
                selection, on simulated fields over a sigma_c grid (sim_table.json; 1024^2, seed 0). r below the grid's
                minimum gives sigma_c = 0; above its maximum, the maximum; both are flagged.
  factor        F_f(sigma_c) = E[f^2] / q_f on the simulated field (the unconditional mean energy over the low quantile of
                flat windows, so the flat selection and the quantile are both calibrated)
  E_f(bin)      = q_f(bin) * F_f(sigma_c): the noise energy of filter f at that intensity, measured on the image
Fit per filter: E_f(Y) = (alpha Y + beta) / (Y + eps)^2, alpha, beta >= 0 (the log-domain form of var = a I + b), robust
least squares in log space (soft-L1, f_scale 0.1) with one-sided trimming (bins > ln 1.5 above the fit dropped, up to 6
rounds; texture only inflates). Range = [lowest, highest] kept bin centre. Lookup: the fit at Ybar clamped to the range;
pixels outside are flagged (never extrapolated).
Reported per image and filter: sigma_c and r, bins kept / bins, log R^2 on the kept bins, median |log residual|, the
flagged fraction of usable pixels, and the ratio of the measured energy to the white-noise prediction kappa_f * v at the
median intensity (v = the calibrated pixel variance of L from lv3; kappa_f = sum of squared filter weights).
Outputs: outputs/study1/noise_energy/<stem>.json, summary.json, sim_table.json, report.md.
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

OUT = S.OUT / "noise_energy"
REC709 = np.array([0.2126, 0.7152, 0.0722])
FILTERS = ("log1", "log2", "grad1")
SIGMA_C = [round(x, 2) for x in np.arange(0.0, 1.61, 0.1)]
Q, MIN_PX, NBINS, MARGIN = 10, 8000, 30, 9


def heldout_paths():
    M = {i["stem"]: i for i in json.loads((C.OUT / "heldout" / "manifest.json").read_text())["images"]}
    F = json.loads((C.ROOT / "heldout_frozen" / "frozen.json").read_text())
    return {s: M[s]["path"] for s in F["included"]}


def stems_paths():
    p = {s: str(C.IMAGE_DIR / f"{s}.tif") for s in S.DEV_STEMS}
    p.update(heldout_paths())
    return p


def filt(L, name):
    if name == "log1":
        return ndi.gaussian_laplace(L, 1.0, mode="reflect") ** 2
    if name == "log2":
        return ndi.gaussian_laplace(L, 2.0, mode="reflect") ** 2
    gx = ndi.gaussian_filter(L, 1.0, order=(0, 1), mode="reflect")
    gy = ndi.gaussian_filter(L, 1.0, order=(1, 0), mode="reflect")
    return gx * gx + gy * gy


def lv(x, k):
    r = x - ndi.uniform_filter(x, k)
    return ndi.uniform_filter(r * r, 7) / (1 - 1 / k ** 2)


def flatness(L):
    s = ndi.gaussian_filter(L, 1.5)
    return np.hypot(ndi.sobel(s, 0), ndi.sobel(s, 1)) / 8


def kappa(name, n=65):
    d = np.zeros((n, n))
    d[n // 2, n // 2] = 1.0
    return float(filt(d, name).sum())                      # sum of squared weights (gradient: both components)


def sim_table(n=1024, seed=0):
    p = OUT / "sim_table.json"
    if p.exists():
        return json.loads(p.read_text())
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, n))
    rows = []
    for sc in SIGMA_C:
        x = ndi.gaussian_filter(w, sc) if sc > 0 else w.copy()
        x /= x.std()
        g = flatness(x)
        inner = (slice(16, -16), slice(16, -16))
        flat = np.zeros_like(x, bool)
        flat[inner] = g[inner] <= np.percentile(g[inner], 25)
        r = float(np.percentile(lv(x, 5)[flat], Q) / np.percentile(lv(x, 3)[flat], Q))
        row = dict(sigma_c=sc, r=r, lv3_factor=float(1.0 / np.percentile(lv(x, 3)[flat], Q)))
        for f in FILTERS:
            e = filt(x, f)
            row[f] = float(e[inner].mean() / np.percentile(ndi.uniform_filter(e, 7)[flat], Q))
            row[f"mean_{f}"] = float(e[inner].mean())
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, indent=1))
    return rows


def fit_curve(Y, E, eps, trim=np.log(1.5), iters=6):
    keep = np.ones(len(Y), bool)
    p = np.array([max(np.median(E * (Y + eps) ** 2 / Y), 1e-12), max(np.min(E * (Y + eps) ** 2) * 0.5, 1e-12)])
    model = lambda q, y: (q[0] * y + q[1]) / (y + eps) ** 2
    for _ in range(iters):
        f = lambda q: np.log(model(q, Y[keep])) - np.log(E[keep])
        p = least_squares(f, p, bounds=([0, 0], [np.inf, np.inf]), loss="soft_l1", f_scale=0.1, x_scale="jac").x
        res = np.log(E) - np.log(model(p, Y))
        new = res < trim
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    lr = np.log(E) - np.log(model(p, Y))
    ss = np.sum((np.log(E[keep]) - np.log(E[keep]).mean()) ** 2)
    return dict(alpha=float(p[0]), beta=float(p[1]), kept=keep.tolist(), r2_log_kept=float(1 - np.sum(lr[keep] ** 2) / ss) if ss > 0 else float("nan"),
                med_abs_log_resid=float(np.median(np.abs(lr[keep]))), y_min=float(Y[keep].min()), y_max=float(Y[keep].max()))


def _one(job):
    cv2.setNumThreads(1)
    stem, path, table = job
    img = C.load_rgb(path)
    I = img.astype(np.float64)
    valid = C.valid_mask(img)
    Y = I @ REC709
    eps = 1e-3 * float(np.percentile(Y[valid], 99))
    L = np.log(np.maximum(Y, 0) + eps)
    use = ndi.minimum_filter(valid.astype(np.uint8), 2 * MARGIN + 1) > 0
    Yb = ndi.uniform_filter(Y, 7)
    g = flatness(L)
    W = {f: ndi.uniform_filter(filt(L, f), 7) for f in FILTERS}
    lv3, lv5 = lv(L, 3), lv(L, 5)
    ok = use & (Yb > 0)
    edges = np.geomspace(max(np.percentile(Yb[ok], 0.1), 1.0), Yb[ok].max(), NBINS + 1)
    idx = np.digitize(Yb, edges)
    bins = []
    for b in range(1, len(edges)):
        m = ok & (idx == b)
        if m.sum() < MIN_PX:
            continue
        fl = m & (g <= np.percentile(g[m], 25))
        bins.append(dict(Y=float(np.median(Yb[fl])), n=int(fl.sum()), q_lv3=float(np.percentile(lv3[fl], Q)),
                         r=float(np.percentile(lv5[fl], Q) / np.percentile(lv3[fl], Q)),
                         **{f"q_{f}": float(np.percentile(W[f][fl], Q)) for f in FILTERS}))
    r_meas = float(np.median([b["r"] for b in bins]))
    rs = np.array([t["r"] for t in table])
    sc = float(np.interp(r_meas, rs, [t["sigma_c"] for t in table]))
    flag_sc = "below grid (white)" if r_meas < rs.min() else "above grid" if r_meas > rs.max() else ""
    fac = {k: float(np.interp(sc, [t["sigma_c"] for t in table], [t[k] for t in table])) for k in list(FILTERS) + ["lv3_factor"]}
    Yc = np.array([b["Y"] for b in bins])
    out = dict(stem=stem, eps=eps, r_meas=r_meas, sigma_c=sc, sigma_c_flag=flag_sc, factors=fac, bins=bins, fits={}, n_usable=int(ok.sum()))
    v = np.array([b["q_lv3"] for b in bins]) * fac["lv3_factor"]
    out["pixel_var_fit"] = fit_curve(Yc, v, eps)
    Ymed = float(np.median(Yb[ok]))
    for f in FILTERS:
        E = np.array([b[f"q_{f}"] for b in bins]) * fac[f]
        ft = fit_curve(Yc, E, eps)
        ft["flagged_frac"] = float(((Yb[ok] < ft["y_min"]) | (Yb[ok] > ft["y_max"])).mean())
        Em = (ft["alpha"] * np.clip(Ymed, ft["y_min"], ft["y_max"]) + ft["beta"]) / (np.clip(Ymed, ft["y_min"], ft["y_max"]) + eps) ** 2
        pv = out["pixel_var_fit"]
        vm = (pv["alpha"] * np.clip(Ymed, pv["y_min"], pv["y_max"]) + pv["beta"]) / (np.clip(Ymed, pv["y_min"], pv["y_max"]) + eps) ** 2
        ft["ratio_to_white_kappa_v_at_median"] = float(Em / (kappa(f) * vm))
        ft["E_at_median"] = float(Em)
        out["fits"][f] = ft
    out["Y_median"] = Ymed
    # cross-check between filters: measured log2 / log1 energy per bin vs the calibrated model's ratio
    pred = np.interp(sc, [t["sigma_c"] for t in table], [t["mean_log2"] / t["mean_log1"] for t in table])
    meas = np.array([b["q_log2"] * fac["log2"] / (b["q_log1"] * fac["log1"]) for b in bins])
    out["check_log2_over_log1"] = dict(predicted=float(pred), measured_median=float(np.median(meas)))
    (OUT / f"{stem}.json").write_text(json.dumps(out, indent=1))
    return stem, out


_CACHE = {}


def _load(stem):
    if stem not in _CACHE:
        _CACHE[stem] = (json.loads((OUT / f"{stem}.json").read_text()), json.loads((OUT / "sim_table.json").read_text()))
    return _CACHE[stem]


def model_curve(stem, f, Ybar):
    """Model noise energy of filter f at Ybar (extrapolated beyond the data)."""
    z, T = _load(stem)
    pv, eps = z["pixel_var_fit"], z["eps"]
    m = float(np.interp(z["sigma_c"], [t["sigma_c"] for t in T], [t[f"mean_{f}"] for t in T]))
    Yc = np.array([b["Y"] for b in z["bins"]])
    vc = np.array([b["q_lv3"] for b in z["bins"]]) * z["factors"]["lv3_factor"]
    fit = lambda y: (pv["alpha"] * y + pv["beta"]) / (y + eps) ** 2
    Y = np.maximum(np.asarray(Ybar, np.float64), 1e-9)
    v = np.exp(np.interp(np.log(Y), np.log(Yc), np.log(vc)))
    lo, hi = Y < Yc[0], Y > Yc[-1]
    v = np.where(lo, vc[0] * fit(Y) / fit(Yc[0]), v)
    v = np.where(hi, vc[-1] * fit(Y) / fit(Yc[-1]), v)
    return v * m


def envelope_curve(stem, f, Ybar):
    """Direct per-bin measurement, interpolated in (ln Y, ln E); nearest bin beyond the data; plus the beyond-data mask."""
    z, _ = _load(stem)
    Yc = np.array([b["Y"] for b in z["bins"]])
    Ec = np.array([b[f"q_{f}"] for b in z["bins"]]) * z["factors"][f]
    Y = np.maximum(np.asarray(Ybar, np.float64), 1e-9)
    E = np.exp(np.interp(np.log(Y), np.log(Yc), np.log(Ec)))
    return E, (Y < Yc[0]) | (Y > Yc[-1])


def estimates(stem, f, Ybar):
    """dict(lit=model, dark=max(model, envelope), textured=max(model, envelope), dark_beyond=mask, E0=4 median upper)."""
    z, _ = _load(stem)
    mod = model_curve(stem, f, Ybar)
    env, beyond = envelope_curve(stem, f, Ybar)
    up = np.maximum(mod, env)
    return dict(lit=mod, dark=up, textured=up, dark_beyond=beyond, E0=4.0 * z["E_upper_median"][f])


def _check_one(job):
    """Per image, no targets: model vs the direct measurements per bin; LoG 1 check; usable pixels beyond the data; E0."""
    cv2.setNumThreads(1)
    stem, path = job
    z = json.loads((OUT / f"{stem}.json").read_text())
    img = C.load_rgb(path)
    valid = C.valid_mask(img)
    Y = img.astype(np.float64) @ REC709
    Yb = ndi.uniform_filter(Y, 7)
    use = (ndi.minimum_filter(valid.astype(np.uint8), 2 * MARGIN + 1) > 0) & (Yb > 0)
    _CACHE.pop(stem, None)
    out = dict(stem=stem, sigma_c=z["sigma_c"])
    Yc = np.array([b["Y"] for b in z["bins"]])
    z["E_model_median"], z["E_upper_median"] = {}, {}
    for f in FILTERS:
        mod = model_curve(stem, f, Yc)
        direct = np.array([b[f"q_{f}"] for b in z["bins"]]) * z["factors"][f]
        ratio = mod / direct
        out[f] = dict(model_over_direct_median=float(np.median(ratio)), bins_model_above_direct=int((ratio > 1).sum()), n_bins=len(Yc),
                      max_model_over_direct=float(ratio.max()), Y_of_max=float(Yc[int(np.argmax(ratio))]))
        z["E_model_median"][f] = float(np.median(model_curve(stem, f, Yb[use])))
        z["E_upper_median"][f] = float(np.median(np.maximum(model_curve(stem, f, Yb[use]), envelope_curve(stem, f, Yb[use])[0])))
    beyond = (Yb[use] < Yc[0]) | (Yb[use] > Yc[-1])
    out["beyond_data_frac"] = float(beyond.mean())
    out["E_model_median"], out["E_upper_median"] = z["E_model_median"], z["E_upper_median"]
    (OUT / f"{stem}.json").write_text(json.dumps(z, indent=1))
    return stem, out


def cmd_check(a):
    P = stems_paths()
    rows = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, o in ex.map(_check_one, list(P.items())):
            rows[stem] = o
    exceed = {f: {s: r[f] for s, r in rows.items() if r[f]["bins_model_above_direct"] > 0} for f in ("log2", "grad1")}
    log1 = {s: r["log1"]["model_over_direct_median"] for s, r in rows.items()}
    res = dict(rows=rows, model_exceeds_direct_upper_bound=exceed, log1_check_model_over_direct=log1)
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    for f in ("log2", "grad1"):
        print(f"{f}: images where the model exceeds the direct upper bound in >= 1 bin: {len(exceed[f])} / {len(rows)}")
        for s, r in exceed[f].items():
            print(f"   {s}: {r['bins_model_above_direct']} / {r['n_bins']} bins, max x{r['max_model_over_direct']:.2f} at Y {r['Y_of_max']:.0f}")
    print("log1 check (model / direct, median per image):", {s: round(v, 2) for s, v in log1.items()})
    print("usable pixels beyond the data (dark-side flag rate if all were dark):", {s: round(r["beyond_data_frac"], 4) for s, r in rows.items()})


def energy(stem, f, Ybar):
    """First version (direct two-parameter fit, clamped to the kept bins); kept for the record, not used by U2."""
    z = json.loads((OUT / f"{stem}.json").read_text())
    ft, eps = z["fits"][f], z["eps"]
    Yc = np.clip(Ybar, ft["y_min"], ft["y_max"])
    return (ft["alpha"] * Yc + ft["beta"]) / (Yc + eps) ** 2, (Ybar < ft["y_min"]) | (Ybar > ft["y_max"])


def cmd_fit(a):
    OUT.mkdir(parents=True, exist_ok=True)
    table = sim_table()
    P = stems_paths()
    rows = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, o in ex.map(_one, [(s, p, table) for s, p in P.items()]):
            rows[stem] = dict(set="dev10" if stem in S.DEV_STEMS else "former_heldout15", r=o["r_meas"], sigma_c=o["sigma_c"], flag=o["sigma_c_flag"],
                              n_bins=len(o["bins"]), check=o["check_log2_over_log1"],
                              fits={f: {k: v for k, v in o["fits"][f].items() if k != "kept"} | dict(kept=f"{sum(o['fits'][f]['kept'])}/{len(o['bins'])}")
                                    for f in FILTERS})
            print(stem, f"r {o['r_meas']:.3f} sigma_c {o['sigma_c']:.2f}{' [' + o['sigma_c_flag'] + ']' if o['sigma_c_flag'] else ''}  " +
                  "  ".join(f"{f}: kept {sum(o['fits'][f]['kept'])}/{len(o['bins'])} R2 {o['fits'][f]['r2_log_kept']:.2f} "
                            f"flag {o['fits'][f]['flagged_frac']:.3f} x{o['fits'][f]['ratio_to_white_kappa_v_at_median']:.2f}" for f in FILTERS), flush=True)
    (OUT / "summary.json").write_text(json.dumps(dict(kappa={f: kappa(f) for f in FILTERS}, images=rows), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--workers", type=int, default=5)
    c = sub.add_parser("check")
    c.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    {"fit": cmd_fit, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
