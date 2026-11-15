#!/usr/bin/env python3
"""Material/texture boundaries from per-pixel ISD log-chromaticity.

    uv run python material_edges.py IMAGES ISD_DIR OUTPUT_DIR [--alpha A --floor F --lo L --hi H]

IMAGES: linear uint16 RGB .tif file or folder; ISD_DIR: <stem>_isd.tiff maps
(e.g. from make_isd_and_logchroma.py). Writes <stem>_medges.png (thin binary
boundaries), <stem>_mstrength.tiff (float32 soft strength) and an overlay PNG.

Idea: split the log-RGB difference between two neighbouring regions into its
component along the local ISD n (shadow, shading, and most lightness) and the
in-plane remainder (chromaticity). A boundary is a material/texture boundary
only if the in-plane part is large compared with (a) the regions' own chroma
spread (texture), (b) sensor noise, and (c) the leak a pure shadow step would
produce, alpha * |along-ISD step|.

For every pixel and orientation, two half-disks (with a guard band around the
dividing line) give noise-weighted log-RGB means m_L, m_R and covariances
S_L, S_R; with dm = m_L - m_R:

  dpar  = n . dm                                   along-ISD gap
  dperp = sqrt(|dm|^2 - dpar^2)                    in-plane gap
  T_s   = tr S_s - n^T S_s n - noise_s             in-plane texture variance
  D_mu  = max(0, dperp - alpha*|dpar|) / sqrt(floor^2 + (T_L + T_R)/4)
  D_tex = 0.5 * |log((T_L/2 + floor^2) / (T_R/2 + floor^2))|
  D     = sqrt(D_mu^2 + D_tex^2), max over orientations

These are rotation-invariant in-plane quantities, so no plane basis or anchor
is needed and the per-pixel ISD cannot create coordinate-frame jumps. All
statistics come from convolving 11 moment images with half-disk kernels.
A coarse pass at half resolution decides where boundaries exist (suppressing
responses inside textures); a fine full-resolution pass localizes them; then
non-maximum suppression, hysteresis and a minimum length.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls


# ---------------------------------------------------------------- noise model
def estimate_noise(img, sat=65000):
    """Per-channel var(I) = g*I + r2 from the low envelope of local variance."""
    params = []
    for c in range(3):
        x = img[..., c].astype(np.float64)
        resid = x - ndi.uniform_filter(x, 3)
        lv = ndi.uniform_filter(resid * resid, 7) / 0.889   # independent-noise correction
        mu = ndi.uniform_filter(x, 7)
        ok = (mu > 5) & (mu < sat)
        edges = np.geomspace(max(mu[ok].min(), 5), mu[ok].max(), 30)
        idx = np.digitize(mu, edges)
        xs, ys = [], []
        for b in range(1, len(edges)):
            m = ok & (idx == b)
            if m.sum() > 2000:
                xs.append(np.median(mu[m]))
                ys.append(np.percentile(lv[m], 5) / 0.75)  # ~5th pct of chi2_49/49
        coef, _ = nnls(np.stack([xs, np.ones(len(xs))], 1), np.array(ys))
        params.append((coef[0], max(coef[1], 1.0)))
    return params


# ---------------------------------------------------------- half-disk kernels
def half_disk_kernels(radius, n_orient, guard=0.0):
    """Left/right half-disk masks per orientation, excluding a band |s| <= guard
    around the dividing line (keeps penumbra / channel-misalignment pixels out)."""
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    disk = xx ** 2 + yy ** 2 <= radius ** 2
    thetas = np.arange(n_orient) * np.pi / n_orient
    pairs = []
    for t in thetas:   # edge normal u = (cos t, sin t) in (x, y) = (col, row)
        s = xx * np.cos(t) + yy * np.sin(t)
        thr = max(guard, 1e-9)
        pairs.append(((disk & (s > thr)).astype(np.float64), (disk & (s < -thr)).astype(np.float64)))
    return pairs, thetas


def conv(f, k):
    return cv2.filter2D(f, cv2.CV_32F, k.astype(np.float32), borderType=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------- detector
IU = np.triu_indices(3)


def _side(sums):
    """sums: [w, w*p(3), w*p*p^T(6 upper-tri), count] -> mean (3 arrays), cov dict, sw, n."""
    sw = np.maximum(sums[0], 1e-9)
    m = [sums[1 + c] / sw for c in range(3)]
    S = {(a, b): sums[4 + k] / sw - m[a] * m[b] for k, (a, b) in enumerate(zip(*IU))}
    return m, S, sw, sums[10]


def _inplane_trace(S, u):
    """tr(B^T S B) = tr(S) - n^T S n for any orthonormal basis B of the plane _|_ n."""
    tr = S[0, 0] + S[1, 1] + S[2, 2]
    nSn = sum(u[..., a] * u[..., b] * S[(min(a, b), max(a, b))] for a in range(3) for b in range(3))
    return tr - nSn


def boundary_strength(img, isd, radius=5.0, n_orient=8, alpha=0.06, floor=0.03,
                      guard=1.5, noise=None):
    """Per-pixel boundary strength D (max over orientations) and its orientation.

    Only rotation-invariant in-plane quantities are used, so no plane basis is
    needed: |B^T d|^2 = |d|^2 - (n.d)^2 and tr(B^T S B) = tr S - n^T S n.
    """
    H, W, _ = img.shape
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), axis=-1)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)                                  # numerical centering

    noise = noise or estimate_noise(img)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2
                        for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = inv[valid].mean()
    w = inv / k                                                 # w_i * var_i = 1/k

    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)

    chans = [w] + [w * p[..., c] for c in range(3)] + \
            [w * p[..., a] * p[..., b] for a, b in zip(*IU)] + [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]   # p is centred, so float32 is enough
    u = u.astype(np.float32)
    pairs, thetas = half_disk_kernels(radius, n_orient, guard)

    best, best_t, best_mu, best_par = (np.zeros((H, W), np.float32) for _ in range(4))
    for t, (kL, kR) in zip(thetas, pairs):
        mL, SL, wL, nL = _side([conv(f, kL) for f in chans])
        mR, SR, wR, nR = _side([conv(f, kR) for f in chans])
        dm = [a - b for a, b in zip(mL, mR)]
        dpar = sum(u[..., c] * dm[c] for c in range(3))         # along-ISD gap
        dmu = np.sqrt(np.maximum(sum(x * x for x in dm) - dpar ** 2, 0))   # in-plane gap
        # in-plane texture variance minus expected noise (2 dims x mean sample var)
        TL = np.maximum(_inplane_trace(SL, u) - 2 * nL / (k * wL), 0)
        TR = np.maximum(_inplane_trace(SR, u) - 2 * nR / (k * wR), 0)
        gap = np.maximum(dmu - alpha * np.abs(dpar), 0)
        Dmu = gap / np.sqrt(floor ** 2 + (TL + TR) / 4)
        Dtex = 0.5 * np.abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        D = np.hypot(Dmu, Dtex)
        upd = D > best
        best[upd], best_t[upd] = D[upd], t
        best_mu[upd], best_par[upd] = dmu[upd], np.abs(dpar)[upd]
    best[~valid] = 0
    return dict(strength=best, theta=best_t, dmu=best_mu, dpar=best_par, valid=valid)


def thin_edges(strength, theta, lo, hi, min_len=0):
    """Non-maximum suppression along the edge normal + hysteresis (+ length filter)."""
    H, W = strength.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(theta), np.cos(theta)
    a = ndi.map_coordinates(strength, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(strength, [rr - dy, cc - dx], order=1, mode="nearest")
    nms = strength * ((strength >= a) & (strength >= b))
    lab, n = ndi.label(nms > lo, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[nms > hi])] = True
    if min_len:
        keep &= np.bincount(lab.ravel(), minlength=n + 1) >= min_len
    keep[0] = False
    return keep[lab]


def detect(img, isd, alpha=0.06, floor=0.03, fine_radius=4.0, coarse_radius=6.0,
           lo=2.0, hi=4.0, snap=3, min_len=10, n_orient=8):
    """Coarse scale (half resolution) decides where boundaries exist, which
    suppresses responses inside textures; fine scale (full resolution) localizes
    them. Returns soft strength, coarse/fine strengths and thin binary edges."""
    H, W = img.shape[:2]
    noise = estimate_noise(img)
    fine = boundary_strength(img, isd, fine_radius, n_orient, alpha, floor,
                             guard=1.5, noise=noise)

    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    coarse = boundary_strength(small, small_isd, coarse_radius, n_orient, alpha, floor,
                               guard=1.0, noise=[(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(coarse["strength"])
    Tc = (np.arctan2(up(np.sin(2 * coarse["theta"])), up(np.cos(2 * coarse["theta"]))) / 2) % np.pi

    coarse_edges = thin_edges(Sc, Tc, lo, hi, min_len)
    support = cv2.dilate(coarse_edges.astype(np.uint8), np.ones((2 * snap + 1,) * 2, np.uint8)) > 0
    edges = thin_edges(fine["strength"], fine["theta"], lo, lo, 0) & support
    lab, n = ndi.label(edges, structure=np.ones((3, 3)))
    if n:
        edges &= (np.bincount(lab.ravel(), minlength=n + 1) >= min_len)[lab] & (lab > 0)
    strength = np.where(support, fine["strength"], 0).astype(np.float32)
    return dict(edges=edges, strength=strength, coarse_edges=coarse_edges,
                fine_strength=fine["strength"], coarse_strength=Sc,
                valid=fine["valid"])


def _tone(x):
    x = x.astype(np.float32)
    return (np.clip(x / np.percentile(x, 99.5), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help=".tif/.tiff file or folder (linear RGB)")
    ap.add_argument("isd_dir", type=Path, help="folder with <stem>_isd.tiff")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--alpha", type=float, default=0.06,
                    help="max in-plane/along-ISD ratio treated as illumination (default 0.06)")
    ap.add_argument("--floor", type=float, default=0.03,
                    help="intra-material chroma spread floor, log units (default 0.03)")
    ap.add_argument("--lo", type=float, default=2.0)
    ap.add_argument("--hi", type=float, default=4.0)
    args = ap.parse_args()

    paths = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.dtype != np.uint16:
            print(f"{p.name}: skipped (need 3-channel uint16 linear RGB)")
            continue
        img = img[..., ::-1].copy()                                    # BGR -> RGB
        isd = cv2.imread(str(args.isd_dir / f"{p.stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
        if isd is None or isd.shape != img.shape:
            print(f"{p.name}: skipped (missing or mismatched ISD map)")
            continue
        r = detect(img, isd, alpha=args.alpha, floor=args.floor, lo=args.lo, hi=args.hi)
        cv2.imwrite(str(args.output_dir / f"{p.stem}_medges.png"), r["edges"].astype(np.uint8) * 255)
        cv2.imwrite(str(args.output_dir / f"{p.stem}_mstrength.tiff"), r["strength"],
                    [cv2.IMWRITE_TIFF_COMPRESSION, 1])
        ov = (_tone(img)[..., ::-1] * 0.55).astype(np.uint8)
        ov[r["edges"]] = (0, 255, 255)
        cv2.imwrite(str(args.output_dir / f"{p.stem}_medges_overlay.png"), ov)
        print(f"{p.name}: {r['edges'].mean():.2%} boundary pixels")


if __name__ == "__main__":
    main()
