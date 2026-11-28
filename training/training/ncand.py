"""Phase 7c Part C n candidates (METRICS.md "Phase 7c"; evaluated, not adopted). Built once in the grader env and cached
so both envs read identical maps (the two envs carry different scipy versions).

    kinds: "bundle" (the bundle isd, the same for every arm), "img" (per-image ISD: the normalised mean of the map,
    oriented to a positive sum, broadcast to every pixel), "lp" (each component Gaussian-filtered at σ = 64 px, mode
    reflect, truncate 4, renormalised per pixel and oriented to a positive sum).
    n_map(kind, stem) -> (H, W, 3) float32
"""

from __future__ import annotations

import json

import numpy as np

from . import common as CM

KINDS = ("bundle", "img", "lp")
CACHE = CM.OUT / "phase7c" / "ncand"
ARM0 = CM.ARMS[0]                                   # isd is identical across the arms (checked in Phase 7c)


def _orient(v):
    s = v.sum(axis=-1, keepdims=True)
    return np.where(s < 0, -v, v)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build(stem: str) -> dict:
    from scipy.ndimage import gaussian_filter
    CM.assert_allowed(stem)
    n = CM.read_bundle(ARM0, stem)["isd"].astype(np.float64)
    img = _orient(_unit(n.reshape(-1, 3).mean(0)))
    raw = np.stack([gaussian_filter(n[..., c], sigma=64, mode="reflect", truncate=4.0) for c in range(3)], -1)
    lp = _orient(_unit(raw))
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{stem}.npz"
    np.savez_compressed(p, img=img.astype(np.float32), lp=lp.astype(np.float32))
    return dict(stem=stem, sha256=CM.sha256(p), img=img.tolist(), lp_min_norm_before=float(np.linalg.norm(raw, axis=-1).min()))


def n_map(kind: str, stem: str) -> np.ndarray:
    CM.assert_allowed(stem)
    if kind == "bundle":
        return CM.read_bundle(ARM0, stem)["isd"]
    z = np.load(CACHE / f"{stem}.npz")
    if kind == "img":
        H, W = CM.read_bundle(ARM0, stem)["isd"].shape[:2]
        return np.broadcast_to(z["img"], (H, W, 3)).astype(np.float32).copy()
    if kind == "lp":
        return z["lp"]
    raise ValueError(kind)


def manifest() -> dict:
    p = CACHE / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}
