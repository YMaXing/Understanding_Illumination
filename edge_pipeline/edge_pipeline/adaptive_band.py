"""Phase 7g Part A, the PINNED scale-adaptive relaxation band (METRICS.md "PINNED DEFINITION: SCALE-ADAPTIVE RELAXATION
BAND", with its item-5 amendment). Built from policy's own functions; nothing in policy.py changes.

1. s(σ) per node for σ ∈ {2, 4, 8, 16}: export_fields step.abs_s2/4/8 at the node pixels, and s(16) recomputed in float32
   by illumination_edge.importance (lum → smooth(·, 16) → pixel_s at the nodes); see node_s16.
2. σ*_node = the smallest σ with |s(σ)| ≥ 0.9·max over the available scales (σ unavailable within 2σ px of the border).
3. σ* per contour (graph contour_id["step"]) = the median of σ*_node over its relaxed nodes (lower middle on ties).
4./5. r = σ*, kernel policy.kernel(d, r, 2/3) (cut-off r + 2); R_i = max over the r classes of
   policy.illum_relaxation_dilation (the general path); w_illum_term = transfer(R_i); w = clip(min(·, geom), 0.05, 1).
"""

from __future__ import annotations

import numpy as np

from . import policy as PO

SCALES = (2.0, 4.0, 8.0, 16.0)
SIGMA_K = 2.0 / 3.0


def relaxed_nodes(graph, cfg) -> np.ndarray:
    """a (N,) exactly as policy.evaluate computes it."""
    sup = PO.suppressed(graph, cfg.r_sub)
    return PO.evidence_ramp(np.where(sup, np.float32(0), graph.labels["p_illum"]).astype(np.float32), cfg.weight.evidence_ramp)


def node_s16(img, rr, cc):
    """s(16) at the nodes: illumination_edge.importance.pixel_s(smooth(lum(img), 16), rr, cc, 16), float32."""
    import importance as IM
    return IM.pixel_s(IM.smooth(IM.lum(img), 16.0), rr, cc, 16.0).astype(np.float32)


def node_sigma(graph, s_maps: dict, s16_nodes: np.ndarray) -> np.ndarray:
    """σ*_node (float32, N). s_maps: {2.0, 4.0, 8.0: (H, W) float32 |s| maps}; s16_nodes: (N,) float32."""
    H, W = graph.shape
    rr, cc = graph.rr.astype(np.int64), graph.cc.astype(np.int64)
    S = np.stack([s_maps[2.0][rr, cc], s_maps[4.0][rr, cc], s_maps[8.0][rr, cc], s16_nodes]).astype(np.float32)   # (4, N)
    border = np.minimum(np.minimum(rr, H - 1 - rr), np.minimum(cc, W - 1 - cc))
    avail = np.stack([border >= 2 * s for s in SCALES])
    A = np.where(avail, np.abs(S), np.float32(-np.inf))
    mx = A.max(0)
    hit = avail & (np.abs(S) >= np.float32(0.9) * mx[None])
    first = np.argmax(hit, axis=0)
    sig = np.asarray(SCALES, np.float32)[first]
    sig[~avail.any(0)] = 2.0
    return sig


def contour_sigma(graph, a: np.ndarray, sig_node: np.ndarray) -> dict:
    cid = graph.contour_id["step"]
    rel = a > 0
    out = {}
    for c in np.unique(cid[rel & (cid >= 0)]):
        v = np.sort(sig_node[rel & (cid == c)])
        out[int(c)] = float(v[(len(v) - 1) // 2])               # median, lower middle on ties
    return out


def relaxation(graph, a: np.ndarray, sig_contour: dict, force: float | None = None) -> np.ndarray:
    """R_i = max over r classes of illum_relaxation_dilation(a on that class's contours, r, 2/3). force: every σ* = force."""
    H, W = graph.shape
    cid = graph.contour_id["step"]
    rel = a > 0
    r_node = np.zeros(len(a), np.float32)
    for c, s in sig_contour.items():
        r_node[rel & (cid == c)] = s if force is None else force
    r_node[rel & (cid < 0)] = 2.0 if force is None else force   # relaxed nodes outside a step contour (none expected)
    R = np.zeros((H, W), np.float32)
    for r in np.unique(r_node[rel]):
        a_cls = np.where(rel & (r_node == r), a, np.float32(0)).astype(np.float32)
        R = np.maximum(R, PO.illum_relaxation_dilation(graph.raster(a_cls), float(r), SIGMA_K))
    return R


def weights(graph, w_geom: np.ndarray, cfg, s_maps: dict, s16_nodes: np.ndarray, force: float | None = None) -> dict:
    wc = cfg.weight
    a = relaxed_nodes(graph, cfg)
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("the pinned band expects a binary relaxation (as in these arms)")
    sig_node = node_sigma(graph, s_maps, s16_nodes)
    sig_c = contour_sigma(graph, a, sig_node)
    R = relaxation(graph, a, sig_c, force)
    g_i, g_g = wc.gammas()
    t_i = PO.transfer(R, g_i, wc.w_min)
    t_g = PO.geom_term(w_geom, g_g, wc.w_min) if cfg.geometry_term else np.ones(t_i.shape, np.float32)
    w = np.clip(np.minimum(t_i, t_g), float(wc.w_min), 1).astype(np.float32)
    return dict(w=w, w_illum_term=t_i, sigma_contour=sig_c, a=a)


# ---- Phase 7g addendum 2: the penumbra-fitted band (METRICS.md "Addendum 2 to Phase 7g") ----
def relaxation_r(graph, a: np.ndarray, r_contour: dict, force: float | None = None, path: str = "edt") -> np.ndarray:
    """R_i = max over r classes of policy.kernel(d, r, 2/3). path "edt": d = policy.dist_to(class nodes) (k decreases in
    d, so this is the max over the class's nodes); "dilation": policy.illum_relaxation_dilation (the check)."""
    H, W = graph.shape
    cid = graph.contour_id["step"]
    rel = a > 0
    r_node = np.zeros(len(a), np.float32)
    for c, r in r_contour.items():
        r_node[rel & (cid == c)] = r if force is None else force
    r_node[rel & (cid < 0)] = 2.0 if force is None else force
    R = np.zeros((H, W), np.float32)
    for r in np.unique(r_node[rel]):
        sel = rel & (r_node == r)
        if path == "edt":
            k = PO.kernel(PO.dist_to(graph.raster(sel, False, bool)), float(r), SIGMA_K)
        else:
            k = PO.illum_relaxation_dilation(graph.raster(np.where(sel, a, np.float32(0)).astype(np.float32)), float(r), SIGMA_K)
        R = np.maximum(R, k)
    return R


def weights_penumbra(graph, w_geom: np.ndarray, cfg, r_contour: dict, force: float | None = None, path: str = "edt") -> dict:
    wc = cfg.weight
    a = relaxed_nodes(graph, cfg)
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("the band expects a binary relaxation (as in these arms)")
    R = relaxation_r(graph, a, r_contour, force, path)
    g_i, g_g = wc.gammas()
    t_i = PO.transfer(R, g_i, wc.w_min)
    t_g = PO.geom_term(w_geom, g_g, wc.w_min) if cfg.geometry_term else np.ones(t_i.shape, np.float32)
    w = np.clip(np.minimum(t_i, t_g), float(wc.w_min), 1).astype(np.float32)
    return dict(w=w, w_illum_term=t_i, a=a, R=R)
