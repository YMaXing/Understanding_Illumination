"""Colour Retinex in the MIT intrinsic-images form (Grosse et al. 2009), for evaluation reference rows only (Phase 6
review ruling 5: never used in training). Registered in METRICS.md "Phase 7".

ℓY = log of the mean of the three channels (intensity); chromaticity ρ = I / Σ_c I_c. A forward 4-neighbour link goes to
R iff |ΔℓY| > T_Y or ‖Δρ‖₂ > T_ρ, otherwise to L. ℓR_Y is the least-squares Poisson reintegration of the R links with a
Neumann boundary (metrics/core/retinex.poisson_neumann, imported read-only); the grey shading ℓL = ℓY − ℓR_Y; colour
reflectance ℓR_c = ℓI_c − ℓL. The additive constant of ℓR_Y is free (the grader is invariant to per-channel offsets).
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as CM


def _poisson():
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.retinex import poisson_neumann
    return poisson_neumann


def colour_retinex(lI: np.ndarray, T_Y: float, T_rho: float) -> np.ndarray:
    I = np.exp(np.asarray(lI, np.float64))
    lY = np.log(np.maximum(I.mean(-1), 1e-12))
    rho = I / np.maximum(I.sum(-1, keepdims=True), 1e-12)
    gx, gy = lY[:, 1:] - lY[:, :-1], lY[1:, :] - lY[:-1, :]
    cx = np.linalg.norm(rho[:, 1:] - rho[:, :-1], axis=-1)
    cy = np.linalg.norm(rho[1:, :] - rho[:-1, :], axis=-1)
    kx = (np.abs(gx) > T_Y) | (cx > T_rho)
    ky = (np.abs(gy) > T_Y) | (cy > T_rho)
    lRY = _poisson()(np.where(kx, gx, 0.0), np.where(ky, gy, 0.0))
    lL = lY - lRY
    return np.asarray(lI, np.float64) - lL[..., None]
