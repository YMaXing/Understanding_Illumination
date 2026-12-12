"""alpha-scaled lightness channel (METRICS.md "Three uses of the ISD-to-grey angle alpha", item 1). numpy only.

At an edge centre: Delta = bright-flank minus dark-flank median log RGB (flanks t in [-12,-6], [6,12] of the edge-profile
sampler); u = projected grey axis of the per-pixel ISD n; c_imp = (Delta . u) / sin(alpha); leak guard k:
Delta . u >= |Delta| sin(k eps0). Call at (rho, k): c_imp >= ln rho and guard k.
"""

from __future__ import annotations

import numpy as np

from . import edge_profile as EP
from . import signed_lightness as SL

FL_L = EP.T <= -6
FL_R = EP.T >= 6
EPS0_DEG = 1.5205


def step_delta(P):
    """(N, 3) Delta oriented bright minus dark from profiles P (N, 49, 3) (as shadow_isd.filters)."""
    P = np.asarray(P, np.float64)
    mL, mR = np.median(P[:, FL_L, :], 1), np.median(P[:, FL_R, :], 1)
    right = mR.mean(1) > mL.mean(1)
    return np.where(right[:, None], mR - mL, mL - mR)


def c_imp(delta, n):
    """(c_imp, guard ratio Delta.u/|Delta|, alpha rad) for steps delta (N, 3) and unit ISDs n (N, 3)."""
    alpha, u, w, s = SL.frame(n)
    du = (np.asarray(delta, np.float64) * u).sum(-1)
    nd = np.linalg.norm(delta, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = du / s
        gr = np.where(nd > 0, du / nd, np.nan)
    return c, gr, alpha


def calls(c, gr, rho, k, eps0_deg=EPS0_DEG):
    """Boolean call: c_imp >= ln rho and Delta.u / |Delta| >= sin(k eps0)."""
    with np.errstate(invalid="ignore"):
        return (c >= np.log(rho)) & (gr >= np.sin(np.deg2rad(k * eps0_deg)))
