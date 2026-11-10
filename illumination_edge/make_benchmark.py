#!/usr/bin/env python3
"""Synthetic cast-shadow benchmark: inject physically modelled shadows into real linear RGB images.

    illumination_edge/run.sh make_benchmark.py [--out outputs/benchmark] [--variants 6] [--seed 0]

Model (two illuminants, per channel c): I_c = R_c (L_A,c + gamma L_D,c). On one material the lit-minus-shadow log
step is v = log(1 + L_D/L_A) = s * n_inj, so with r = exp(v) - 1

    log I' = log I - v + log(1 + gamma_eff * r)          (gamma_eff = 1 lit, 0 umbra)

which reproduces the penumbra curvature in log space. gamma_inj = 1 - blur(occluder, sigma = w / 2.563), so the
10-90 % width of the penumbra is w px. A shadow cannot darken an already-shadowed surface, so the injection is gated
by a soft "lit" mask: gamma_eff = 1 - lit * (1 - gamma_inj).

n_inj = R(delta) n_isd, a rotation by delta about an axis perpendicular to the image-mean ISD (random azimuth); the
detector later gets the unrotated ISD map, so delta is its ISD error. Every variant has a delta = 0 twin
("<id>_d0") with the same occluder, s, w and noise draw, and a step-variation twin ("<id>_sv": same occluder, w,
delta and noise draw, but s(x) = s * m_surface * (1 + a f(x)): a smooth +-20-30 % modulation and a per-surface
multiplier that steps where the shadow crosses a geometric edge, geom_v1_1 w < 0.5). Phase 5 is evaluated on _sv.

Noise compensation per channel: darkening by k = I'/I scales the existing noise variance by k^2, but a real sensor
at I' has g I' + r2. Gaussian noise of variance max(0, g I' + r2 - k^2 (g I + r2)) is added, with (g, r2) from
common.estimate_noise_robust on the original (same floor statistic as material_edges.estimate_noise, robust
log-space fit; --noise-model me selects the original fit). Then clip to [0, 65535] and round to uint16.

Outputs under --out:
  images/<id>.tif             injected image (uint16 LZW, same layout as the originals); ids <stem>__v<j>[_d0|_sv]
  gt/<stem>__v<j>.npz         ground truth shared by a variant and its _d0 twin (see GT_KEYS)
  gt/<stem>__v<j>_sv.npz      the same plus s_field, regions, sjump_edge
  previews/<stem>__v<j>.png   original | injected | gamma + centreline | lit mask   (+ <id>_sv.png)
  lit/<stem>_lit.png          lit-mask preview per source image
  manifest.csv, summary.json
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

W_TO_SIGMA = 2.0 * 1.2816            # 10-90 % width of a Gaussian-blurred step = 2.563 sigma
TYPES_CYCLE = ("blob", "polygon", "bars", "blob", "polygon", "dappled")
GT_KEYS = """gamma (float16, gamma_eff), gamma_inj (float16, before lit gating), lit (float16 soft lit mask),
umbra (gamma_eff < 0.05), penumbra (0.05 <= gamma_eff <= 0.95), centerline (thin gamma_inj = 0.5 isoline on lit,
valid, non-border pixels), gate_edge (where the lit gating, not the occluder, makes the transition: don't-care for
false alarms), score_valid (valid in original, >= BORDER px from the frame), plus scalars s, w, delta, axis, type,
seed and provenance. iso_nonlit: the occluder isoline on non-lit pixels (no change was injected there; scored as
the rate of NEW illumination detections). _sv variants add s_field (float16 step map), regions (geom_v1_1 w >= 0.5
components) and sjump_edge (region boundaries inside the shadow: don't-care for false alarms)."""
BORDER = 8


# ------------------------------------------------------------------ lit criterion
def lit_mask(img, isd, sky, tau=0.6, tau_global=1.2, bin_size=0.08, window=201, min_bin_px=300,
             min_area_frac=0.004, exclude=None):
    """Soft mask of pixels that look directly lit.

    A cast shadow shifts log RGB along n only, so the in-plane log chroma is shadow-invariant. Pixels are binned by
    in-plane chroma (a proxy for "same material"); within each bin, a pixel is called lit if its smoothed log
    luminance is within tau of the brightest same-chroma pixel in a window x window neighbourhood (eroded 3x3 first,
    so isolated speculars/noise can't set the reference) AND within tau_global of the bin's image-wide 98th
    percentile (catches shadows larger than the window; the looser tolerance allows albedo differences within one
    chroma). Invalid pixels, sky and rare chroma bins are not lit. Then small islands of either label are flipped,
    and manual exclusion polygons (masks/<stem>_exclude.json) are forced to "not lit".
    """
    H, W = img.shape[:2]
    valid = C.valid_mask(img)
    p = C.log_rgb(img)
    vf = valid.astype(np.float32)
    den = np.maximum(cv2.blur(vf, (5, 5)), 1e-6)
    ps = np.stack([cv2.blur((p[..., c] * vf).astype(np.float32), (5, 5)) / den for c in range(3)], -1)
    L = ps.mean(-1).astype(np.float32)

    n = isd.astype(np.float64)
    q = ps - (ps * n).sum(-1, keepdims=True) * n                   # in-plane part, per-pixel ISD
    nm = C.unit(n[valid].mean(0))
    e1 = np.cross(nm, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nm, e1)
    c1, c2 = q @ e1, q @ e2
    ok = valid & ~sky & (cv2.erode(vf, np.ones((5, 5), np.uint8)) > 0)
    b1 = np.floor(c1 / bin_size).astype(np.int64)
    b2 = np.floor(c2 / bin_size).astype(np.int64)
    key = (b1 - b1[ok].min()) * 100000 + (b2 - b2[ok].min())
    keys, inv, counts = np.unique(key[ok], return_inverse=True, return_counts=True)
    lab = np.full((H, W), -1, np.int64)
    lab[ok] = inv

    h2, w2 = H // 2, W // 2
    win = max(3, (window // 2) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (win, win))
    lit = np.zeros((H, W), bool)
    for b in np.flatnonzero(counts >= min_bin_px):
        m = lab == b
        Lb = np.where(m, L, -np.inf).astype(np.float32)
        Lb = cv2.erode(Lb, np.ones((3, 3), np.uint8))               # drop isolated bright outliers
        Lb_s = cv2.resize(np.where(np.isfinite(Lb), Lb, -1e3), (w2, h2), interpolation=cv2.INTER_NEAREST)
        Lb_s = np.maximum(Lb_s, cv2.resize(np.where(np.isfinite(Lb), Lb, -1e3), (w2, h2), interpolation=cv2.INTER_AREA))
        ref = cv2.resize(cv2.dilate(Lb_s, kern), (W, H), interpolation=cv2.INTER_NEAREST)
        gref = np.percentile(L[m], 98)                              # shadows larger than the window
        lit |= m & (L >= ref - tau) & (L >= gref - tau_global)
    # Illumination is spatially coherent: small "not lit" islands inside lit surroundings are dark materials
    # (signage, grilles, joints), and small "lit" islands inside shadow are bright materials. Flip both.
    lit = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    amin = int(min_area_frac * H * W)
    for _ in range(2):
        for target in (False, True):
            m = (lit == target).astype(np.uint8)
            nlab, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            small = np.zeros(nlab, bool)
            small[1:] = stats[1:, cv2.CC_STAT_AREA] < amin
            lit[small[lab_cc]] = not target
    lit &= valid & ~sky
    if exclude is not None:
        lit &= ~exclude                                            # manual "not lit" polygons (masks/)
    return np.clip(cv2.GaussianBlur(lit.astype(np.float32), (0, 0), 1.5), 0, 1) * valid


# ------------------------------------------------------------------ occluders
def soft_threshold(f, thr):
    """Anti-aliased f > thr via a first-order signed distance (pixels)."""
    gy, gx = np.gradient(f)
    return np.clip(0.5 + (f - thr) / (np.hypot(gx, gy) + 1e-9), 0, 1).astype(np.float32)


def smooth_field(rng, H, W, sigma):
    f = ndi.gaussian_filter(rng.standard_normal((H, W)), sigma, mode="wrap")
    return (f - f.mean()) / (f.std() + 1e-12)


def occ_blob(rng, H, W):
    sig = rng.uniform(25, 70)
    f = smooth_field(rng, H, W, sig)
    frac = rng.uniform(0.15, 0.45)
    return soft_threshold(f, np.quantile(f, 1 - frac)), dict(blob_sigma=sig, frac=frac)


def _poly_mask(H, W, pts_list, ss=16):
    m = np.zeros((H, W), np.uint8)
    pts = [np.round(np.asarray(p) * ss).astype(np.int32) for p in pts_list]
    cv2.fillPoly(m, pts, 255, lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255


def occ_polygon(rng, H, W):
    polys = []
    for _ in range(rng.integers(1, 3)):
        cx, cy = rng.uniform(-0.1, 1.1) * W, rng.uniform(-0.1, 1.1) * H
        R = rng.uniform(0.2, 0.55) * max(H, W)
        k = rng.integers(3, 9)
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = R * rng.uniform(0.5, 1.0, k)
        polys.append(np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1))
    return _poly_mask(H, W, polys), dict(n_poly=len(polys))


def occ_bars(rng, H, W):
    th = rng.uniform(0, np.pi)
    d = np.array([np.cos(th), np.sin(th)])            # bar direction (x, y)
    nrm = np.array([-d[1], d[0]])
    nb = int(rng.integers(1, 6))
    bw = rng.uniform(4, 30)
    gap = bw * rng.uniform(2, 8)
    c0 = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H])
    length = rng.uniform(0.4, 1.3) * np.hypot(H, W)
    polys = []
    for i in range(nb):
        c = c0 + nrm * (i - (nb - 1) / 2) * gap
        a, b = c - d * length / 2, c + d * length / 2
        h = nrm * bw / 2
        polys.append(np.stack([a + h, b + h, b - h, a - h]))
    return _poly_mask(H, W, polys), dict(n_bars=nb, bar_width=bw, bar_gap=gap)


def occ_dappled(rng, H, W):
    env, _ = occ_blob(rng, H, W)
    env = np.maximum(env, soft_threshold(smooth_field(rng, H, W, 60), 0.0))   # a larger canopy envelope
    sig = rng.uniform(3, 10)
    f = smooth_field(rng, H, W, sig)
    shade = rng.uniform(0.5, 0.75)                                            # shaded fraction under the canopy
    fleck = soft_threshold(f, np.quantile(f, shade))
    return env * (1 - fleck), dict(fleck_sigma=sig, shade_frac=shade)


OCCLUDERS = dict(blob=occ_blob, polygon=occ_polygon, bars=occ_bars, dappled=occ_dappled)


def gamma_from_occluder(occ, w):
    sig = w / W_TO_SIGMA
    return 1.0 - cv2.GaussianBlur(occ, (0, 0), sig, borderType=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ geometry of the ISD error
def rotation(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def random_perp_axis(rng, nm):
    e1 = np.cross(nm, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nm, e1)
    phi = rng.uniform(0, 2 * np.pi)
    return np.cos(phi) * e1 + np.sin(phi) * e2


# ------------------------------------------------------------------ step variation (_sv variants)
def geom_regions(w_geom, min_area_frac=0.005):
    """Label map of surfaces separated by geometric edges: 4-connected components of geom_v1_1 w >= 0.5 with area
    >= min_area_frac; every other pixel (edge bands, small pieces) takes the label of the nearest kept component."""
    m = (w_geom >= 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area_frac * m.size
    keep = big[lab]
    if not keep.any():
        return np.zeros(m.shape, np.int16)
    idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
    lab = lab[idx[0], idx[1]]
    return np.unique(lab, return_inverse=True)[1].reshape(m.shape).astype(np.int16)


def step_field(rng, s, regions, mod_range=(0.2, 0.3), region_range=(0.7, 1.3), sigma_range=(60.0, 150.0)):
    """s(x) = s * m_region(x) * (1 + a f(x)): (a) a smooth random field f in [-1, 1] (Gaussian-filtered noise,
    sigma_range px, scaled by its 99th |percentile|) with amplitude a in mod_range; (b) a per-surface multiplier,
    log-uniform in region_range, that changes s in a step where the shadow crosses a geometric edge."""
    H, W = regions.shape
    a = rng.uniform(*mod_range)
    sig = rng.uniform(*sigma_range)
    f = smooth_field(rng, H, W, sig)
    f = np.clip(f / np.percentile(np.abs(f), 99), -1, 1)
    mult = np.exp(rng.uniform(np.log(region_range[0]), np.log(region_range[1]), int(regions.max()) + 1))
    mr = cv2.GaussianBlur(mult[regions].astype(np.float32), (0, 0), 1.0)
    return (s * mr * (1 + a * f)).astype(np.float32), dict(mod_amp=a, mod_sigma=sig, region_mult=mult.round(4).tolist())


def region_boundary(regions):
    b = np.zeros(regions.shape, bool)
    b[:-1] |= regions[:-1] != regions[1:]
    b[:, :-1] |= regions[:, :-1] != regions[:, 1:]
    return b


def load_exclude(stem, exclude_dir, shape):
    p = Path(exclude_dir) / f"{stem}_exclude.json"
    if not p.exists():
        return None
    polys = json.loads(p.read_text())["polygons"]
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(q, np.int32) for q in polys], 1)
    return m > 0


# ------------------------------------------------------------------ injection
def inject(img, gamma_eff, n_inj, s, noise, z):
    """Return uint16 injected image and k = I'/I (before noise). s: scalar or (H, W) step field.
    z: standard normal (H, W, 3), shared by a variant's twins."""
    I = img.astype(np.float64)
    s = np.asarray(s, np.float64)
    v = (s[..., None] if s.ndim else s) * n_inj.astype(np.float64)
    r = np.expm1(v)
    k = np.exp(-v) * (1.0 + gamma_eff[..., None] * r)
    Ip = I * k
    out = Ip.copy()
    for c, (g, r2) in enumerate(noise):
        var_add = np.maximum(0.0, g * Ip[..., c] + r2 - k[..., c] ** 2 * (g * I[..., c] + r2))
        out[..., c] += np.sqrt(var_add) * z[..., c]
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16), k


# ------------------------------------------------------------------ previews
def _small(x, maxside=640):
    h, w = x.shape[:2]
    s = maxside / max(h, w)
    return cv2.resize(x, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def preview(orig, inj, gt, title, path):
    t0 = C.tone(orig)[..., ::-1]
    ref = np.percentile(orig.astype(np.float32), 99.5)                 # same exposure for both
    t1 = (np.clip(inj.astype(np.float32) / ref, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1]
    g = (gt["gamma"].astype(np.float32) * 255).astype(np.uint8)
    p2 = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    cl = cv2.dilate(gt["centerline"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    p2[cl] = (0, 0, 255)
    p2[(cv2.dilate(gt["gate_edge"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~cl] = (255, 160, 0)
    lit = gt["lit"].astype(np.float32)[..., None]
    p3 = (t0 * 0.6 + (lit * np.array([0, 140, 0]) + (1 - lit) * np.array([140, 0, 140])) * 0.4).astype(np.uint8)
    iso_all = C.isoline(gt["gamma_inj"].astype(np.float32))
    p3[cv2.dilate(iso_all.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 255)
    p3[cl] = (0, 0, 255)
    panels = [_small(x) for x in (t0, t1, p2, p3)]
    labels = ["original", "injected", "gamma_eff, red=GT centreline, blue=gate edge",
              "lit (green) / not lit (magenta); yellow=occluder isoline"]
    for pnl, lab in zip(panels, labels):
        cv2.rectangle(pnl, (0, 0), (pnl.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(pnl, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    top, bot = np.hstack(panels[:2]), np.hstack(panels[2:])
    bar = np.zeros((22, top.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([bar, top, bot]))


def preview_sv(orig, inj, gt, title, path):
    ref = np.percentile(orig.astype(np.float32), 99.5)
    t1 = (np.clip(inj.astype(np.float32) / ref, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1]
    sf = gt["s_field"].astype(np.float32)
    lo, hi = np.percentile(sf, [1, 99])
    p2 = cv2.applyColorMap((np.clip((sf - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    p2[cv2.dilate(region_boundary(gt["regions"]).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 255)
    p2[cv2.dilate(gt["centerline"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
    panels = [_small(t1), _small(p2)]
    for pnl, lab in zip(panels, ["injected (_sv)", f"s field {lo:.2f}-{hi:.2f} (viridis), white=geom regions, red=GT"]):
        cv2.rectangle(pnl, (0, 0), (pnl.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(pnl, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    top = np.hstack(panels)
    bar = np.zeros((22, top.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([bar, top]))


def save_gt(path, gt, **extra):
    keys = ("centerline", "iso_nonlit", "umbra", "penumbra", "gate_edge", "score_valid")
    np.savez_compressed(path, gamma=gt["gamma"].astype(np.float16), gamma_inj=gt["gamma_inj"].astype(np.float16),
                        lit=gt["lit"].astype(np.float16), **{k: gt[k] for k in keys}, keys_doc=GT_KEYS, **extra)


# ------------------------------------------------------------------ main
def latin_hypercube(rng, n, lo, hi):
    u = (rng.permutation(n) + rng.uniform(0, 1, n)) / n
    return lo + u * (hi - lo)


def build_gt(gamma_inj, lit, valid, w):
    gamma_eff = 1.0 - lit * (1.0 - gamma_inj)
    H, W = gamma_inj.shape
    score_valid = valid.copy()
    score_valid[:BORDER] = score_valid[-BORDER:] = False
    score_valid[:, :BORDER] = score_valid[:, -BORDER:] = False
    lit_core = cv2.erode((lit > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    iso = C.isoline(gamma_inj)
    centerline = iso & lit_core & score_valid
    gate_edge = (lit > 0.02) & (lit < 0.98) & (gamma_inj < 0.98)
    iso_nonlit = iso & (lit < 0.5) & score_valid                    # occluder isoline where nothing was injected
    return dict(gamma=gamma_eff, gamma_inj=gamma_inj, lit=lit, centerline=centerline, iso_all=iso,
                iso_nonlit=iso_nonlit,
                umbra=(gamma_eff < 0.05) & valid, penumbra=(gamma_eff >= 0.05) & (gamma_eff <= 0.95) & valid,
                gate_edge=gate_edge, score_valid=score_valid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=C.IMAGE_DIR)
    ap.add_argument("--isd-dir", type=Path, default=C.ISD_DIR, help="default: resize-512 ViT maps")
    ap.add_argument("--out", type=Path, default=C.OUT / "benchmark")
    ap.add_argument("--variants", type=int, default=6, help="variants per image (each also gets a delta=0 twin)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--s-range", type=float, nargs=2, default=(0.5, 3.5), help="log step |v|")
    ap.add_argument("--w-range", type=float, nargs=2, default=(1.0, 15.0), help="penumbra 10-90%% width, px")
    ap.add_argument("--delta-range", type=float, nargs=2, default=(0.0, 4.0), help="ISD error, degrees")
    ap.add_argument("--delta-quantiles", default=None,
                    help="instead of a uniform --delta-range: inverse-CDF knots 'u:deg,...' (piecewise linear), applied "
                         "to the same Latin-hypercube draws, so every other variant parameter stays identical. "
                         "Benchmark v2: 0:0,0.25:0.86,0.5:1.82,0.75:2.82,0.9:4.96,0.95:6.22,1:10 (the real patch_ok "
                         "i-pair ISD-error percentiles, resize-512 map, with the tail ended at 10 deg)")
    ap.add_argument("--candidates", type=int, default=8,
                    help="occluder draws per variant; the one with most GT centreline on lit pixels is kept")
    ap.add_argument("--lit-tau", type=float, default=0.6, help="lit if within tau (log) of same-chroma local max")
    ap.add_argument("--no-sky", action="store_true", help="don't exclude geom_v1_1's sky mask from the lit mask")
    ap.add_argument("--noise-model", choices=("robust", "me"), default="robust",
                    help="noise fit for the compensation: common.estimate_noise_robust (default) or "
                         "material_edges.estimate_noise (overestimates low-intensity noise 10-50x here)")
    ap.add_argument("--exclude-dir", type=Path, default=C.ROOT / "masks",
                    help="manual 'not lit' polygons, <stem>_exclude.json (default: masks/)")
    ap.add_argument("--sv-mod", type=float, nargs=2, default=(0.2, 0.3),
                    help="_sv variants: amplitude range of the smooth s modulation (default 0.2 0.3)")
    ap.add_argument("--sv-region", type=float, nargs=2, default=(0.7, 1.3),
                    help="_sv variants: per-surface s multiplier range, log-uniform (default 0.7 1.3)")
    ap.add_argument("--undernoise-flag", type=float, default=0.2,
                    help="flag a channel as under-noised if the robust fit's median log residual (I < 4000) "
                         "exceeds this (default 0.2)")
    ap.add_argument("--stems", nargs="*", help="restrict to these image stems")
    args = ap.parse_args()

    paths = C.list_images(args.images)
    if args.stems:
        paths = [p for p in paths if p.stem in args.stems]
    for sub in ("images", "gt", "previews", "lit"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    master = np.random.default_rng(args.seed)
    N = len(paths) * args.variants
    S = latin_hypercube(master, N, *args.s_range)
    Wd = latin_hypercube(master, N, *args.w_range)
    if args.delta_quantiles:
        kn = np.array([[float(x) for x in kv.split(":")] for kv in args.delta_quantiles.split(",")])
        D = np.interp(latin_hypercube(master, N, 0.0, 1.0), kn[:, 0], kn[:, 1])
    else:
        D = latin_hypercube(master, N, *args.delta_range)

    rows, t_start = [], time.time()
    for ii, p in enumerate(paths):
        stem = p.stem
        img = C.load_rgb(p)
        H, W = img.shape[:2]
        isd = C.load_isd(stem, args.isd_dir, img.shape)
        valid = C.valid_mask(img)
        w_geom, sky = C.load_geom(stem, img.shape)
        if args.no_sky:
            sky = np.zeros((H, W), bool)
        regions = geom_regions(w_geom)
        rbound = region_boundary(regions)
        noise = C.estimate_noise_robust(img) if args.noise_model == "robust" else C.ME.estimate_noise(img)
        nres = C.noise_fit_residual(img, noise)
        undernoised = "".join(ch for ch, r in zip("RGB", nres) if r > args.undernoise_flag)
        excl = load_exclude(stem, args.exclude_dir, img.shape)
        lit = lit_mask(img, isd, sky, tau=args.lit_tau, exclude=excl)
        nm = C.unit(isd[valid].astype(np.float64).mean(0))
        lp = (C.tone(img)[..., ::-1] * 0.6 + np.where(lit[..., None] > 0.5, [0, 140, 0], [140, 0, 140]) * 0.4)
        cv2.imwrite(str(args.out / "lit" / f"{stem}_lit.png"), _small(lp.astype(np.uint8), 768))
        print(f"{stem}: lit {np.mean(lit > 0.5):.1%} of pixels, sky {sky.mean():.1%}, "
              f"noise g/r2 " + " ".join(f"{g:.2f}/{r2:.0f}" for g, r2 in noise)
              + f", fit resid {np.round(nres, 2).tolist()}" + (f" UNDER-NOISED {undernoised}" if undernoised else "")
              + (f", manual exclusion {excl.mean():.1%}" if excl is not None else "") + f", {regions.max() + 1} geom regions")

        for j in range(args.variants):
            k = ii * args.variants + j
            vid = f"{stem}__v{j}"
            rng = np.random.default_rng([args.seed, ii, j])
            typ = TYPES_CYCLE[j % len(TYPES_CYCLE)]
            s, w, delta = float(S[k]), float(Wd[k]), float(D[k])

            best = None
            for cand in range(args.candidates):
                occ, info = OCCLUDERS[typ](rng, H, W)
                g_inj = gamma_from_occluder(occ, w)
                iso = C.isoline(g_inj)
                n_iso = int((iso & valid).sum())
                if n_iso == 0:
                    continue
                lit_frac = float((lit[iso & valid] > 0.5).mean())
                n_lit = int(((lit > 0.5) & iso & valid).sum())
                score = (lit_frac if n_lit >= 300 else lit_frac - 1.0)
                if best is None or score > best[0]:
                    best = (score, occ, info, g_inj, lit_frac, n_iso, cand)
            if best is None:
                print(f"  {vid}: no usable occluder, skipped")
                continue
            _, occ, info, g_inj, lit_frac, n_iso, cand = best
            gt = build_gt(g_inj.astype(np.float32), lit.astype(np.float32), valid, w)

            axis = random_perp_axis(rng, nm)
            Rm = rotation(axis, delta)
            n_inj = C.unit(isd.astype(np.float64) @ Rm.T)
            dev = np.degrees(np.arccos(np.clip((n_inj * isd).sum(-1), -1, 1)))[valid]
            z = rng.standard_normal((H, W, 3))

            common_row = dict(base=vid, stem=stem, src=str(p), isd=str(args.isd_dir / f"{stem}_isd.tiff"),
                              type=typ, s=round(s, 4), w=round(w, 4), centerline_px=int(gt["centerline"].sum()),
                              iso_px=n_iso, iso_lit_frac=round(lit_frac, 4),
                              iso_nonlit_px=int(gt["iso_nonlit"].sum()),
                              umbra_frac=round(float(gt["umbra"].mean()), 4),
                              penumbra_frac=round(float(gt["penumbra"].mean()), 4),
                              min_gamma=round(float(gt["gamma"].min()), 4), candidate=cand,
                              undernoised=undernoised, excluded=int(excl is not None))
            for twin, n_use, dl, st in ((vid, n_inj, delta, "base"), (vid + "_d0", isd.astype(np.float64), 0.0, "d0")):
                out, _ = inject(img, gt["gamma"], n_use, s, noise, z)
                C.save_rgb(args.out / "images" / f"{twin}.tif", out)
                rows.append(dict(id=twin, set=st, gt=f"gt/{vid}.npz", delta=round(dl, 4),
                                 delta_real_med=round(float(np.median(dev)), 4) if dl else 0.0,
                                 s_cl_min=round(s, 4), s_cl_max=round(s, 4), cross_px=0, **common_row))
                if st == "base":
                    inj_main = out
            meta = dict(w=w, delta=delta, axis=axis, type=typ, seed=args.seed, image_index=ii, variant=j,
                        noise=np.array(noise), noise_resid=np.array(nres), undernoised=undernoised,
                        isd=str(args.isd_dir / f"{stem}_isd.tiff"), src=str(p), info=json.dumps(info))
            save_gt(args.out / "gt" / f"{vid}.npz", gt, s=s, **meta)
            preview(img, inj_main, gt, f"{vid}  {typ}  s={s:.2f}  w={w:.1f}px  delta={delta:.2f}deg  "
                    f"centreline {int(gt['centerline'].sum())} px, {lit_frac:.0%} of isoline on lit",
                    args.out / "previews" / f"{vid}.png")

            # _sv: same occluder, w, delta, n_inj and noise draw; s varies smoothly and steps at geometric edges
            rng_sv = np.random.default_rng([args.seed, ii, j, 1])
            sf, sinfo = step_field(rng_sv, s, regions, tuple(args.sv_mod), tuple(args.sv_region))
            out, _ = inject(img, gt["gamma"], n_inj, sf, noise, z)
            C.save_rgb(args.out / "images" / f"{vid}_sv.tif", out)
            sj = (cv2.dilate(rbound.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) \
                & (gt["gamma_inj"] < 0.98) & (gt["lit"] > 0.02)
            cross = int((gt["centerline"] & (C.dist_to(rbound) <= 3)).sum())
            scl = sf[gt["centerline"]] if gt["centerline"].any() else np.array([s])
            rows.append(dict(id=vid + "_sv", set="sv", gt=f"gt/{vid}_sv.npz", delta=round(delta, 4),
                             delta_real_med=round(float(np.median(dev)), 4), s_cl_min=round(float(scl.min()), 4),
                             s_cl_max=round(float(scl.max()), 4), cross_px=cross, **common_row))
            gsv = dict(gt, s_field=sf, regions=regions)
            save_gt(args.out / "gt" / f"{vid}_sv.npz", gt, s=s, s_field=sf.astype(np.float16), regions=regions,
                    sjump_edge=sj, sv_info=json.dumps(sinfo), **meta)
            preview_sv(img, out, gsv, f"{vid}_sv  s={s:.2f} -> {scl.min():.2f}-{scl.max():.2f} on GT, "
                       f"mod {sinfo['mod_amp']:.0%}, {cross} GT px within 3 px of a geom-region boundary",
                       args.out / "previews" / f"{vid}_sv.png")
            print(f"  {vid}: {typ:8s} s={s:.2f} w={w:5.1f} delta={delta:.2f} | isoline {n_iso} px, "
                  f"{lit_frac:.0%} on lit -> centreline {int(gt['centerline'].sum())} px")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    base = [r for r in rows if r["set"] == "base"]
    iso_tot = sum(r["iso_px"] for r in base)
    summary = dict(
        n_images=len(paths), n_variants=len(base), n_ids=len(rows), seed=args.seed, isd_dir=str(args.isd_dir),
        lit_tau=args.lit_tau, sky_excluded=not args.no_sky, noise_model=args.noise_model,
        iso_on_lit_frac_pooled=sum(r["iso_px"] * r["iso_lit_frac"] for r in base) / iso_tot,
        iso_on_lit_frac_per_variant=dict(zip(*[["min", "p25", "median", "p75", "max"],
                                               np.percentile([r["iso_lit_frac"] for r in base],
                                                             [0, 25, 50, 75, 100]).round(3).tolist()])),
        centerline_px_total=sum(r["centerline_px"] for r in base),
        centerline_px_per_variant=dict(zip(*[["min", "median", "max"],
                                             np.percentile([r["centerline_px"] for r in base],
                                                           [0, 50, 100]).astype(int).tolist()])),
        types={t: sum(r["type"] == t for r in base) for t in OCCLUDERS},
        sets={st: sum(r["set"] == st for r in rows) for st in ("base", "d0", "sv")},
        sv_centerline_px_near_geom_boundary=sum(r["cross_px"] for r in rows if r["set"] == "sv"),
        undernoised={r["stem"]: r["undernoised"] for r in base if r["undernoised"]},
        runtime_s=round(time.time() - t_start, 1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
