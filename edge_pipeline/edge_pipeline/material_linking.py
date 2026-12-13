"""Material linking, tier 1 (METRICS.md "Region merge threshold and a first material-linking layer"). An offline step
after region building and before the loss: maps every region of a region map to a material group. Unlinked regions stay
singleton groups. Label-free: no annotation is read here.

Image data are handled with OpenCV and numpy only (cv2.imread IMREAD_UNCHANGED, cv2.erode / dilate, cv2.sepFilter2D).
The clustering runs on the per-region descriptor table (not image data) with scipy.cluster.hierarchy.

Per image:
  valid      all channels in (0, sat), sat = 65000 (the region builder's sat_threshold)
  interior   valid pixels whose 5 x 5 neighbourhood (Chebyshev radius 2, BORDER_REPLICATE) holds one region label only
             (the region eroded by 2 px)
  l          log RGB = log(max(I, 1)) (float64), n = the unit map ISD at the pixel (sobel_base.load_isd)
  chi        l - (l . n) n (3-vector, ISD-free chromaticity in the pixel's own plane)
  b          (l_R + l_G + l_B) / 3
  g, theta   |grad b| and atan2(gy, gx) mod pi from the k = 3 normalised Sobel kernels (sobel_base.deriv_kernels,
             BORDER_REFLECT_101), on the whole image
Per region (interior pixels): median l (3, recorded only), median chi (per component), median b, sigma_t = 1.4826 x
MAD(g) (floored at 1e-4), h = 8-bin histogram of theta on [0, pi) weighted by g. anchor = 95th percentile (numpy linear)
of b over the region's valid pixels (all, not only the interior).
A region links only if its area (all pixels) >= A_min and it has >= MIN_INTERIOR interior pixels.
Pair terms: d_chi = ||chi_a - chi_b||, d_b = |b_a - b_b|, d_s = |log(sigma_a / sigma_b)|, d_h = 1 - cos(h_a, h_b)
(1 when a histogram has no mass). Normalised D = max(d_chi / dchi, d_b / db, d_s / dt, d_h / 0.3); the b term is
dropped when db is None (tier 2), both texture terms when dt is None. A pair is a link candidate iff D <= 1.
Grouping: scipy linkage(method average | complete) on D, flat clusters at cophenetic distance <= 1 (fcluster
criterion 'distance', t = 1). Complete linkage: every pair in a group is a candidate.
Group ids: 1..G in the order of each group's smallest region label.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SAT = 65000.0
MIN_INTERIOR = 20
HIST_COS_MAX = 0.3
SIGMA_FLOOR = 1e-4
NBINS = 8
VERSION = "1.0"


def load_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint16:
        raise ValueError(f"{path}: need a 3-channel uint16 TIFF")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_isd(path, shape) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[:2] != tuple(shape[:2]):
        raise ValueError(f"{path}: ISD shape {None if raw is None else raw.shape} vs image {shape}")
    u = raw.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    u[u.sum(-1) < 0] *= -1
    return u


def interior_mask(L: np.ndarray, r: int = 2) -> np.ndarray:
    """Pixels whose (2r+1)^2 window holds a single label (labels < 2^24, exact in float32)."""
    if L.max() >= 2 ** 24:
        raise ValueError("too many labels for a float32 erosion")
    f = L.astype(np.float32)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    lo = cv2.erode(f, k, borderType=cv2.BORDER_REPLICATE)
    hi = cv2.dilate(f, k, borderType=cv2.BORDER_REPLICATE)
    return lo == hi


@dataclass
class Descriptors:
    labels: np.ndarray       # (R,) region labels, ascending
    area: np.ndarray         # (R,) pixels
    n_int: np.ndarray        # (R,) interior pixels
    med_l: np.ndarray        # (R, 3)
    chi: np.ndarray          # (R, 3)
    b: np.ndarray            # (R,)
    sigma: np.ndarray        # (R,)
    hist: np.ndarray         # (R, 8)
    anchor: np.ndarray       # (R,) 95th percentile of b over valid pixels

    def arrays(self) -> dict:
        return {k: getattr(self, k) for k in ("labels", "area", "n_int", "med_l", "chi", "b", "sigma", "hist", "anchor")}


def pixel_fields(img: np.ndarray, isd: np.ndarray) -> dict:
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < SAT), -1)
    l = np.log(np.maximum(I, 1.0))
    chi = l - (l * isd).sum(-1, keepdims=True) * isd
    b = l.mean(-1)
    kxx, kxy = cv2.getDerivKernels(1, 0, 3, normalize=True, ktype=cv2.CV_32F)
    kyx, kyy = cv2.getDerivKernels(0, 1, 3, normalize=True, ktype=cv2.CV_32F)
    b32 = np.ascontiguousarray(b.astype(np.float32))
    gx = cv2.sepFilter2D(b32, cv2.CV_32F, kxx, kxy, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)
    gy = cv2.sepFilter2D(b32, cv2.CV_32F, kyx, kyy, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)
    g = np.hypot(gx, gy)
    th = np.mod(np.arctan2(gy, gx), np.pi)
    hb = np.minimum((th / (np.pi / NBINS)).astype(np.int64), NBINS - 1)
    return dict(valid=valid, l=l, chi=chi, b=b, g=g, hbin=hb)


def describe(L: np.ndarray, F: dict) -> Descriptors:
    """Per-region descriptors of region map L (int, labels >= 1) from pixel_fields F."""
    inner = interior_mask(L) & F["valid"]
    lab = L.ravel()
    labels, area = np.unique(lab, return_counts=True)
    R = len(labels)
    pos = np.searchsorted(labels, lab)
    out = dict(n_int=np.zeros(R, np.int64), med_l=np.full((R, 3), np.nan), chi=np.full((R, 3), np.nan), b=np.full(R, np.nan),
               sigma=np.full(R, np.nan), hist=np.zeros((R, NBINS)), anchor=np.full(R, np.nan))
    l, chi, b, g, hb = (F[k].reshape(-1, *F[k].shape[2:]) for k in ("l", "chi", "b", "g", "hbin"))
    for sel_mask, key in ((inner.ravel(), "int"), (F["valid"].ravel(), "valid")):
        idx = np.flatnonzero(sel_mask)
        order = idx[np.argsort(pos[idx], kind="stable")]
        bounds = np.searchsorted(pos[order], np.arange(R + 1))
        for r in range(R):
            px = order[bounds[r]:bounds[r + 1]]
            if key == "valid":
                if len(px):
                    out["anchor"][r] = np.percentile(b[px], 95)
                continue
            out["n_int"][r] = len(px)
            if not len(px):
                continue
            out["med_l"][r] = np.median(l[px], 0)
            out["chi"][r] = np.median(chi[px], 0)
            out["b"][r] = np.median(b[px])
            gg = g[px]
            out["sigma"][r] = max(1.4826 * np.median(np.abs(gg - np.median(gg))), SIGMA_FLOOR)
            out["hist"][r] = np.bincount(hb[px], weights=gg, minlength=NBINS)
    return Descriptors(labels=labels.astype(np.int64), area=area.astype(np.int64), **out)


def pair_terms(D: Descriptors, sel: np.ndarray) -> dict:
    """Raw pair terms (n, n) among the selected regions."""
    chi, b, s, h = D.chi[sel], D.b[sel], np.log(D.sigma[sel]), D.hist[sel]
    nh = np.linalg.norm(h, axis=1)
    hn = h / np.maximum(nh, 1e-300)[:, None]
    cos = hn @ hn.T
    dh = 1.0 - cos
    zero = nh <= 0
    dh[zero, :] = 1.0
    dh[:, zero] = 1.0
    return dict(chi=np.linalg.norm(chi[:, None] - chi[None], axis=-1), b=np.abs(b[:, None] - b[None]),
                s=np.abs(s[:, None] - s[None]), h=np.clip(dh, 0.0, 2.0))


def eligible(D: Descriptors, a_min: int) -> np.ndarray:
    return (D.area >= a_min) & (D.n_int >= MIN_INTERIOR)


def normalised(T: dict, dchi: float, db: float | None, dt: float | None) -> np.ndarray:
    M = T["chi"] / dchi
    if db is not None:
        M = np.maximum(M, T["b"] / db)
    if dt is not None:
        M = np.maximum(M, np.maximum(T["s"] / dt, T["h"] / HIST_COS_MAX))
    np.fill_diagonal(M, 0.0)
    return np.maximum(M, M.T)


def link(D: Descriptors, dchi: float, db: float | None, dt: float | None, method: str, a_min: int, T: dict | None = None) -> np.ndarray:
    """Group of each region (aligned with D.labels), 1..G in the order of each group's smallest region label."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    if method not in ("average", "complete"):
        raise ValueError(method)
    el = eligible(D, a_min)
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000                  # singleton keys
    idx = np.flatnonzero(el)
    if len(idx) >= 2:
        T = T if T is not None else pair_terms(D, el)
        M = normalised(T, dchi, db, dt)
        Z = linkage(squareform(M, checks=False), method=method)
        raw[idx] = fcluster(Z, t=1.0, criterion="distance")
    first = {}
    for r in range(R):                              # labels ascend, so first occurrence = smallest label
        first.setdefault(int(raw[r]), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64)


def group_map(L: np.ndarray, D: Descriptors, groups: np.ndarray) -> np.ndarray:
    lut = np.zeros(int(D.labels.max()) + 1, np.int32)
    lut[D.labels] = groups
    return lut[L]


def anchor_shift(L: np.ndarray, D: Descriptors, groups: np.ndarray, b: np.ndarray, valid: np.ndarray, tol: float = 0.1) -> dict:
    """Regions whose anchor (95th pct of b over valid pixels) moves by more than tol when computed over the group."""
    gm = group_map(L, D, groups)
    sizes = np.bincount(groups)
    moved, multi = 0, 0
    for gid in np.flatnonzero(sizes >= 2):
        sel = valid & (gm == gid)
        if not sel.any():
            continue
        a = np.percentile(b[sel], 95)
        mem = np.flatnonzero(groups == gid)
        multi += len(mem)
        moved += int(np.sum(np.abs(D.anchor[mem] - a) > tol))
    return dict(moved=moved, in_multi=multi, n_regions=len(D.labels))
