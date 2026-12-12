"""Signed lightness cue (METRICS.md "Signed lightness cue on the Sobel-base caches", item 1). numpy only.

  g = (1, 1, 1)/sqrt(3); n = unit ISD; alpha = arccos(n . g); u = unit(g - (g . n) n) (projected grey axis); w = n x u
  v_o = sign(v . n) v  (sign 0 -> +1)
  ell   = (v_o . u) / (|v| sin alpha)   1 for v || g (lightness), 0 for v || n (shadow)
  c_out = |v_o . w| / |v|               chromatic component outside the lightness-shadow plane
  NaN where sin alpha < 1e-6 or |v| == 0.
"""

from __future__ import annotations

import numpy as np

G = np.ones(3) / np.sqrt(3.0)
SIN_MIN = 1e-6


def frame(n):
    """(alpha, u, w, sin_alpha) for unit ISD(s) n (..., 3); u, w NaN where sin alpha < 1e-6."""
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    gn = n @ G
    alpha = np.arccos(np.clip(gn, -1.0, 1.0))
    up = G - gn[..., None] * n
    s = np.linalg.norm(up, axis=-1)
    ok = s >= SIN_MIN
    u = np.where(ok[..., None], up / np.where(ok, s, 1.0)[..., None], np.nan)
    w = np.cross(n, u)
    return alpha, u, w, np.where(ok, s, np.nan)


def features(v, n) -> dict:
    """ell, c_out, alpha for vector(s) v (..., 3) and unit ISD(s) n (..., 3)."""
    v = np.asarray(v, np.float64)
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    alpha, u, w, s = frame(n)
    sg = np.sign((v * n).sum(-1))
    sg = np.where(sg == 0, 1.0, sg)
    vo = v * sg[..., None]
    vm = np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ell = np.where(vm > 0, (vo * u).sum(-1) / (vm * s), np.nan)
        cout = np.where(vm > 0, np.abs((vo * w).sum(-1)) / vm, np.nan)
    return dict(ell=ell, c_out=cout, alpha=alpha, v_o=vo)
