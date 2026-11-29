"""Phase 8e Part E (parallel): sun-direction feasibility (METRICS.md "Phase 8e (parallel)"). Label-free; the pairs are used
only for the alignment AUC.

Fit, per image, at the network resolution of the DA3 maps (geom_v1_1 n_hat, normal_valid, D, sky_mask):
  y_p = log-RGB_p · n_med (n_med = the image's median bundle ISD; the image is area-downsampled to the network
  resolution), over valid-normal, non-sky, valid pixels of the large regions of v1 (S2 regions with ≥ 1% of the image
  area, nearest-downsampled), at most 20,000 pixels (regular stride).
  Model: y_p = c_r + log(1 + k · max(0, n_p · s)) (I ∝ R (E_sky + E_sun max(0, n·s)), k = E_sun / E_sky); c_r one per
  region. Grid: s on the upper hemisphere (s · up ≥ 0, up = (0, −1, 0): the normals' frame has y pointing down, checked
  on floors) in 2° steps of elevation (0–90°) and azimuth (0–358°); k ∈ {0.5, 1, 2, 4, 8, 16, 32, 64}. Per (s, k) the c_r are
  the region means of the residual.
  Fit quality: R²_gain = 1 − SSE_best / SSE_null (SSE_null: the region means alone). The fit fails if R²_gain < 0.05, or
  if fewer than 2,000 pixels or no large region remain.
Cast shadows: back-project D with the stage_a GeoCalib intrinsics at network resolution (f = (fx s_x + fy s_y) / 2,
  c = corner centre × s), or a 60° horizontal field of view if they are missing or the stored frame was rotated.
  For each pixel, march along s from its 3D point (40 steps, t = 0.05 … 2.0 × its depth); the pixel is shadowed if a
  step projects inside the image onto a non-sky pixel whose depth is smaller than the step's depth by more than
  0.02 × depth + 0.05.
Pair score: |shadowed share of end A's patch − end B's| (the patches at full resolution, the mask nearest-upsampled).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)   # 32, 64 added label-free: smoke fits hit 16
UP = np.array([0.0, -1.0, 0.0])
MIN_REGION_FRAC = 0.01
MAX_PX = 20000
MIN_PX = 2000
MIN_R2_GAIN = 0.05
FOV_DEG = 60.0


def directions(step_deg=2.0):
    """Unit vectors on the upper hemisphere (s · UP ≥ 0), elevation 0–90°, azimuth 0–358°, in the camera frame."""
    el = np.radians(np.arange(0, 90 + 1e-9, step_deg))
    az = np.radians(np.arange(0, 360, step_deg))
    E, A = np.meshgrid(el, az, indexing="ij")
    # camera frame: x right, y down, z forward; "up" = −y; horizontal plane spanned by x and z
    s = np.stack([np.cos(E) * np.cos(A), -np.sin(E), np.cos(E) * np.sin(A)], -1).reshape(-1, 3)
    return s, np.degrees(E).ravel(), np.degrees(A).ravel()


def fit_sun(y, normals, region):
    """y (P,), normals (P, 3), region (P,) int. Returns dict(s, k, r2_gain, sse, sse_null, elevation, azimuth)."""
    order = np.argsort(region, kind="stable")
    y, normals, region = y[order], normals[order], region[order]
    starts = np.flatnonzero(np.r_[True, region[1:] != region[:-1]])
    nr = np.diff(np.r_[starts, len(region)]).astype(float)
    ymean = np.add.reduceat(y, starts) / nr
    sse_null = float(((y - np.repeat(ymean, nr.astype(int))) ** 2).sum())
    S, el, az = directions()
    best = (np.inf, None, None)
    for k in KS:
        for a in range(0, len(S), 600):
            Sc = S[a:a + 600]
            G = np.log1p(k * np.maximum(0.0, normals @ Sc.T))          # (P, D)
            Rz = y[:, None] - G
            ss = (Rz ** 2).sum(0) - (np.add.reduceat(Rz, starts, axis=0) ** 2 / nr[:, None]).sum(0)
            j = int(np.argmin(ss))
            if ss[j] < best[0]:
                best = (float(ss[j]), a + j, k)
    sse, j, k = best
    return dict(s=S[j].tolist(), k=k, sse=sse, sse_null=sse_null, r2_gain=1 - sse / max(sse_null, 1e-12),
                elevation=float(el[j]), azimuth=float(az[j]))


def intrinsics(geom_npz: Path, shape_net):
    """(f, cx, cy, source) at network resolution, from the stage_a record beside the stage_b folder."""
    h, w = shape_net
    p = Path(geom_npz).parents[2] / "stage_a" / f"{Path(geom_npz).stem}.json"
    try:
        r = json.loads(p.read_text())
        if r["frames"].get("orientation_applied", 1) != 1:
            raise ValueError("rotated frame")
        g, n = r["geocalib"], r["network"]
        f = (g["fx"] * n["s_x"] + g["fy"] * n["s_y"]) / 2
        return f, g["cx_corner"] * n["s_x"], g["cy_corner"] * n["s_y"], "geocalib"
    except Exception:
        f = (w / 2) / np.tan(np.radians(FOV_DEG / 2))
        return f, w / 2, h / 2, "fixed_fov"


def shadow_mask(D, sky, s, f, cx, cy, n_steps=40):
    h, w = D.shape
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    Z = D.astype(np.float64)
    ok = np.isfinite(Z) & (Z > 0) & ~sky
    X, Y = (uu - cx) * Z / f, (vv - cy) * Z / f
    P = np.stack([X, Y, Z], -1)[ok]
    Dm = np.where(ok, Z, np.inf)
    shadow = np.zeros(len(P), bool)
    s = np.asarray(s, float)
    for t in np.linspace(0.05, 2.0, n_steps):
        Q = P + (t * P[:, 2])[:, None] * s
        z = Q[:, 2]
        front = z > 1e-3
        u = np.round(f * Q[:, 0] / np.where(front, z, 1) + cx).astype(int)
        v = np.round(f * Q[:, 1] / np.where(front, z, 1) + cy).astype(int)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dq = np.full(len(P), np.inf)
        dq[inside] = Dm[v[inside], u[inside]]
        shadow |= inside & (dq < z - (0.02 * z + 0.05))
    out = np.zeros((h, w), bool)
    out[ok] = shadow
    return out
