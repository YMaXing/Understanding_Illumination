"""Continuous base edge maps (Phase 1 of the continuous base detector; METRICS.md "Continuous base edge detector,
Phase 1"). Dense, log-ratio units, no NMS / hysteresis / thresholds / morphology / pruning.

The input is the step detector's own preprocessing (canny_edges.preprocess with StepConfig defaults: Rec.709 luma, log
domain, eps = 1e-3 p99, validity mask) and its own smoothing (canny_edges.smooth_and_gradient: mask-normalised
Gaussian, then Sobel). Every map is 0 at invalid pixels; nothing else is masked.

  exact_k(sigma)   measured peak of the Sobel magnitude on an ideal unit log step (replaces 8 / (sigma sqrt(2 pi)))
  sobel_fine       mag_2 / k_2
  sobel_max        max over sigma in SIGMAS of mag_sigma / k_sigma
  dc               max over (a, d) in DC_PAIRS of |S_a(p + d n) - S_a(p - d n)|, n = unit sigma-2 gradient direction
                   (step_edges.py:148's expression), bilinear, mode nearest (step_edges.py:150-156)
  step_soft        dc * tanh(sobel_fine / tau)
  logistic         s = 1 / (1 + exp(-(E - 0.30) / 0.05))
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi

from .canny_edges import preprocess, smooth_and_gradient
from .step_edges import StepConfig

SIGMAS = (2.0, 4.0, 8.0, 16.0)
DC_PAIRS = ((4.0, 12.0), (8.0, 24.0), (16.0, 48.0))
LOGISTIC_E0, LOGISTIC_W = 0.30, 0.05
STEP_N, STEP_COL = 512, 256          # ideal step plane size and step column
STEP_ROWS = slice(128, 384)          # rows read for the peak (away from the border)


def ideal_step(h: float = 1.0, diagonal: bool = False) -> np.ndarray:
    rr, cc = np.mgrid[0:STEP_N, 0:STEP_N]
    on = (rr + cc >= STEP_N) if diagonal else (cc >= STEP_COL)
    return np.where(on, float(h), 0.0)


def step_peak(sigma: float, h: float = 1.0, diagonal: bool = False) -> float:
    L = ideal_step(h, diagonal)
    mag = smooth_and_gradient(L, np.ones(L.shape, bool), float(sigma))[3]
    return float(mag[STEP_ROWS, 128:384].max())


@lru_cache(maxsize=None)
def exact_k(sigma: float) -> float:
    """Measured peak of mag on the ideal unit log step: mag / exact_k reads h for a step of log height h."""
    return step_peak(float(sigma), 1.0)


def k_asymptotic(sigma: float) -> float:
    return 8.0 / (sigma * np.sqrt(2.0 * np.pi))


def k_continuous(sigma: float) -> float:
    """4 [Phi(1.5 / sigma) - Phi(-0.5 / sigma)]: the continuous-Gaussian peak for a step between two pixels."""
    from scipy.stats import norm
    return float(4 * (norm.cdf(1.5 / sigma) - norm.cdf(-0.5 / sigma)))


def luma_log(image: np.ndarray):
    """(L float64 (H, W), valid bool (H, W)) exactly as the step detector's preprocessing (StepConfig defaults)."""
    planes, valid, _ = preprocess(image, StepConfig())
    return planes[0], valid


def maps(L: np.ndarray, valid: np.ndarray, tau: float | None = None) -> dict:
    """Dense maps (float32). step_soft only if tau is given."""
    out = {}
    per = {}
    for s in SIGMAS:
        S, gr, gc, mag, _ = smooth_and_gradient(L, valid, s)
        per[s] = (S, gr, gc, mag)
    out["sobel_fine"] = per[2.0][3] / exact_k(2.0)
    out["sobel_max"] = np.max(np.stack([per[s][3] / exact_k(s) for s in SIGMAS]), axis=0)
    _, gr, gc, _ = per[2.0]
    n = np.hypot(gr, gc) + 1e-12
    nr, nc = gr / n, gc / n
    H, W = L.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    dc = np.zeros((H, W))
    for a, d in DC_PAIRS:
        Sa = per[a][0] if a in per else smooth_and_gradient(L, valid, a)[0]
        P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
        Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
        dc = np.maximum(dc, np.abs(P - Q))
    out["dc"] = dc
    out["n_zero"] = np.array(int((np.hypot(gr, gc)[valid] == 0).sum()))
    if tau is not None:
        out["step_soft"] = dc * np.tanh(out["sobel_fine"] / tau)
    for k in ("sobel_fine", "sobel_max", "dc", "step_soft"):
        if k in out:
            out[k] = np.where(valid, out[k], 0).astype(np.float32)
    return out


def logistic(E: np.ndarray, e0: float = LOGISTIC_E0, w: float = LOGISTIC_W) -> np.ndarray:
    z = (np.asarray(E, np.float64) - e0) / w
    return (0.5 * (1 + np.tanh(z / 2))).astype(np.float32)   # = 1 / (1 + exp(-z)), overflow-free
