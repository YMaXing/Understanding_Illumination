"""Classic Retinex baseline (owner, 2026-11-23): small log-I gradients go to L, the rest to R; ℓR is reintegrated
by a least-squares Poisson solve with a Neumann boundary.

    lR = classic_retinex(lI, threshold, mode="channel_norm")

Gradients are forward differences between 4-neighbours ("links"): gx[y, x] = ℓI[y, x+1] − ℓI[y, x] and
gy[y, x] = ℓI[y+1, x] − ℓI[y, x], per channel. A link goes to R when its magnitude is >= threshold, otherwise to L
(its R gradient is set to 0):
  mode channel_norm  magnitude = ‖g‖ = sqrt(mean over channels of g_c²) (the §2 channel norm): one decision per link,
                     shared by the three channels (default)
  mode per_channel   magnitude = |g_c|: each channel decides for itself (Land / Horn)
ℓR per channel = argmin_x Σ_links (x_q − x_p − g_R,pq)²: the normal equations are the graph Laplacian of the image
grid (no links leave the image: Neumann boundary), L x = Dᵀ g_R, solved exactly with the 2-D DCT-II, which
diagonalizes that Laplacian (eigenvalues (2 − 2cos(πk/H)) + (2 − 2cos(πl/W))). The constant is free (set to mean 0);
the metrics are invariant to it. threshold 0 gives ℓR = ℓI − mean (all-R); threshold = inf gives ℓR = 0 (all-L).
ℓI is used as the loader gives it (invalid pixels are not treated specially).
"""

import numpy as np
from scipy import fft


def link_gradients(lI):
    X = np.asarray(lI, np.float64)
    return X[:, 1:] - X[:, :-1], X[1:, :] - X[:-1, :]


def poisson_neumann(gx, gy):
    """Least-squares x (H, W) with x[:, 1:] − x[:, :-1] ≈ gx (H, W−1) and x[1:] − x[:-1] ≈ gy (H−1, W); mean 0."""
    H, W = gy.shape[0] + 1, gx.shape[1] + 1
    b = np.zeros((H, W))
    b[:, :-1] -= gx
    b[:, 1:] += gx
    b[:-1, :] -= gy
    b[1:, :] += gy
    lam = (2 - 2 * np.cos(np.pi * np.arange(H) / H))[:, None] + (2 - 2 * np.cos(np.pi * np.arange(W) / W))[None, :]
    bh = fft.dctn(b, type=2, norm="ortho")
    lam[0, 0] = 1.0
    xh = bh / lam
    xh[0, 0] = 0.0
    return fft.idctn(xh, type=2, norm="ortho")


def classic_retinex(lI, threshold, mode="channel_norm"):
    if threshold is None:
        raise ValueError("classic_retinex: no threshold (set baselines.retinex.threshold; it is picked on train by "
                         "tools/retinex_sweep.py)")
    gx, gy = link_gradients(lI)
    if mode == "channel_norm":
        kx = np.sqrt(np.mean(gx ** 2, axis=-1, keepdims=True)) >= threshold
        ky = np.sqrt(np.mean(gy ** 2, axis=-1, keepdims=True)) >= threshold
    elif mode == "per_channel":
        kx, ky = np.abs(gx) >= threshold, np.abs(gy) >= threshold
    else:
        raise ValueError(f"classic_retinex mode {mode!r}")
    gx, gy = np.where(kx, gx, 0.0), np.where(ky, gy, 0.0)
    return np.stack([poisson_neumann(gx[..., c], gy[..., c]) for c in range(gx.shape[-1])], axis=-1)


def kept_fraction(lI, threshold, mode="channel_norm"):
    """Share of links assigned to R (diagnostic for the sweep)."""
    gx, gy = link_gradients(lI)
    if mode == "channel_norm":
        mx = np.sqrt(np.mean(gx ** 2, axis=-1))
        my = np.sqrt(np.mean(gy ** 2, axis=-1))
    else:
        mx, my = np.abs(gx), np.abs(gy)
    return float(((mx >= threshold).sum() + (my >= threshold).sum()) / (mx.size + my.size))
