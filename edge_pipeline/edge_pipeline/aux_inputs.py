"""Per-image policy inputs beyond the graph (Phase 8j): the adaptive band's per-node σ*_node and the extra material
raster. One loader for the pipeline and the harness, so both compute w the same way.

Band cache: outputs/phase8j/band/<stem>.npz (node_sigma float32 (N,): σ*_node, NaN off the step source or with no scale
available; aligned with the adapter graph's nodes) and
manifest.json (every per-image file's SHA-256); the policy pins manifest.json by band_cache_sha256. Written by
tools/phase8j.py band.
"""

from __future__ import annotations

import json

import numpy as np

from . import sources as SRC
from .hashing import file_sha256

BAND_DIR = SRC.OUT / "phase8j" / "band"


class AuxError(ValueError):
    pass


def set_of(stem: str) -> str:
    for s, t in SRC.jobs_42() + SRC.jobs_38():
        if t == stem:
            return s
    raise KeyError(stem)


def policy_aux(cfg, setname: str, stem: str, graph, ev=None) -> dict | None:
    """None unless the policy uses the adaptive band or extra material; else dict(node_sigma=..., extra_material=...)."""
    if cfg.band != "adaptive" and not cfg.extra_material:
        return None
    out = {}
    if cfg.band == "adaptive":
        man = BAND_DIR / "manifest.json"
        if file_sha256(man) != cfg.band_cache_sha256:
            raise AuxError("the band cache differs from the one the policy pins")
        M = json.loads(man.read_text())
        p = BAND_DIR / f"{stem}.npz"
        if file_sha256(p) != M["npz_sha256"][stem]:
            raise AuxError(f"{stem}: band file differs from the manifest")
        with np.load(p) as z:
            r = z["node_sigma"].astype(np.float32)
        if r.shape != (graph.n,):
            raise AuxError(f"{stem}: band file has {r.shape[0]} values for {graph.n} nodes")
        out["node_sigma"] = r
    if cfg.extra_material == "occlusion":
        if ev is None:
            from . import adapters as AD
            ev, _, _ = AD.load(setname, stem)
        m = ev.get("geom.depth_edge_mask").astype(bool)
        H, W = graph.shape
        h, w = m.shape
        out["extra_material"] = m[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]
    return out
