"""Phase 8e (parallel): extra keep-split rules on regions v1 (Part A: depth; Part C: score) and ratio-gated linking
(Part D). METRICS.md "Phase 8e (parallel)".

Candidate boundaries (Parts A and C): unit edges (RAG rows) with no material coverage (covered = 0) and step coverage
≥ 0.5 of |Γ| (Γ pixels within 2 px of a relaxed, unsuppressed illumination node). Such a boundary becomes a direct
keep-split (an added cannot-link, before the merge; v1's merge order is unchanged) if
  Part A ("depth"): its contour-level depth d_c differs from ρ by more than depth_keep_delta, where the contour is the
     majority contour of the Q2 darkening points within 4 px of its Γ and d_c is the median depth of all darkening points
     of that contour; with depth_keep_bound, also if the corrected bound fires: the darker unit's robust level · n̄ +
     |ρ| − anchor_med > 0 (n̄ = unit(isd_u + isd_v));
  Part C ("score"): its shadow_score model score exceeds the model file's threshold at score_fpr (a train image uses
     its out-of-fold model, a val image the model fit on all 60).
Part D (link): after the merge, unit links between linkable S1 units (area ≥ A_min, statistics and texture energy):
  d = max(D_mu / τ_c, D_tg / τ_c, min(|Δ·n̄| / 0.1, |s − ρ| / δ_link)) ≤ 1, with Δ = level_u − level_w, n̄ =
  unit(isd_u + isd_w), s = (dark − bright)·n̄ (the darker unit minus the brighter one): texture and chroma match, and
  either the same light (|Δ·n̄| ≤ 0.1) or a lit–shadow pair whose step matches the image's shadow depth. Unit groups by
  average or complete linkage cut at 1 (linking.cluster). Two S2 regions are linked when a unit link (one unit group,
  d ≤ 1) joins them; groups are the connected components, with the guard that no group holds two regions sharing a
  directly covered material boundary (a v1 keep_split unit edge between them; linking.guarded_groups). The bundle's
  group ids are the groups.
"""

from __future__ import annotations

import numpy as np

from . import linking as LK
from . import regions as RE
from . import split_trace as ST
from .policy import dist_to

SCORE_DIR = RE.SRC.OUT / "phase8e" / "score"


def candidates(units, R, relaxed, prm):
    """(T, rows' Γ pixel slices, step counts, candidate mask)."""
    T = RE.gamma_triples(units)
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(uv, R[:, :2]):
        raise RE.RegionError("Γ edges differ from the RAG")
    step = (dist_to(relaxed) <= 2.0).ravel()[T[:, 2]] if relaxed.any() else np.zeros(len(T), bool)
    stepc = np.bincount(inv, weights=step.astype(float), minlength=len(uv))
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uv) + 1))
    cand = (R[:, 3] == 0) & (stepc >= 0.5 * R[:, 2])
    return T, order, bounds, cand


def extra_keep(units, R, base, prm, extra):
    from scipy.spatial import cKDTree
    T, order, bounds, cand = candidates(units, R, extra["relaxed"], prm)
    W = units.shape[1]
    added = np.zeros(len(R), bool)
    rho, anchor = extra["rho"]["rho"], extra["rho"]["anchor"]
    info = dict(n_candidates=int(cand.sum()))
    if prm.extra_keep == "depth":
        if not np.isfinite(rho):
            return added, info | dict(rho_undefined=True)
        P = extra["rho"]["pts"]
        dk = P["depth"] < 0
        rc, dep, con = np.c_[P["pr"][dk], P["pc"][dk]].astype(float), P["depth"][dk], P["contour"][dk]
        cmed = {int(c): float(np.median(dep[con == c])) for c in np.unique(con)}
        tree = cKDTree(rc) if len(rc) else None
        n_depth = n_bound = 0
        for i in np.flatnonzero(cand):
            sel = order[bounds[i]:bounds[i + 1]]
            px = np.c_[T[sel, 2] // W, T[sel, 2] % W].astype(float)
            fire = False
            if tree is not None:
                hits = sorted({j for h in tree.query_ball_point(px, 4.0) for j in h})
                if hits:
                    c = int(np.bincount(con[hits]).argmax())
                    fire = abs(cmed[c] - rho) > prm.depth_keep_delta
                    n_depth += fire
            if not fire and prm.depth_keep_bound:
                a, b = base[int(R[i, 0])], base[int(R[i, 1])]
                if a.n and b.n:
                    n = a.isd + b.isd
                    n = n / max(np.linalg.norm(n), 1e-12)
                    dark = a if a.level.mean() <= b.level.mean() else b
                    fire = float(dark.level @ n) + abs(rho) - anchor > 0
                    n_bound += fire
            added[i] = fire
        info |= dict(n_depth=int(n_depth), n_bound=int(n_bound))
    elif prm.extra_keep == "score":
        from . import shadow_score as SS
        path = SCORE_DIR / f"model_{prm.score_model}.json"
        M = SS.load_model_file(path)
        stem = extra["stem"]
        m = M["fold_models"][M["folds"][stem]] if stem in M["folds"] else M["full"]
        t = M["thresholds"][f"{prm.score_fpr:g}"]
        ctx = SS.Context(extra["ev"], extra["rho"])
        tree = cKDTree(ctx.pts_rc) if len(ctx.pts_d) else None
        rows = np.flatnonzero(cand)
        feats = []
        for i in rows:
            sel = order[bounds[i]:bounds[i + 1]]
            px = np.c_[T[sel, 2] // W, T[sel, 2] % W]
            feats.append(SS.boundary_features(ctx, px, base[int(R[i, 0])], base[int(R[i, 1])], tree))
        if len(rows):
            sc = SS.score(m, SS.raw_matrix(feats))
            added[rows] = sc > t
        info |= dict(model_sha256=RE.file_sha256(path), threshold=t, fold=M["folds"].get(stem, "full"))
    info["n_added"] = int(added.sum())
    return added, info


def ratio_link(units, s2, rag, im, prm, base, rho):
    """Region-level groups (R + 1,) and counts."""
    core = {k: base[k].idx for k in base}
    N = LK.nodes(units, im, prm, base, core)
    ids = np.flatnonzero(N.linkable)
    K = int(units.max())
    reg_of = ST.region_of_units(units, s2)
    R = int(s2.max())
    if len(ids) < 2 or not np.isfinite(rho):
        return np.arange(R + 1, dtype=np.int32), dict(n_linkable=int(len(ids)), links_used=0)
    U, L = N.isd[ids], N.level[ids]
    n = U[:, None, :] + U[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    D = L[:, None, :] - L[None, :, :]
    dpar = (n * D).sum(-1)                                            # level_u − level_w along n̄
    darker_u = L.mean(1)[:, None] <= L.mean(1)[None, :]
    s = np.where(darker_u, dpar, -dpar)                               # (dark − bright)·n̄, ≤ 0 by construction
    light = np.minimum(np.abs(dpar) / prm.link_dpar_same, np.abs(s - rho) / prm.link_delta)
    d = np.maximum(np.maximum(LK.pairwise_dmu(N, ids, prm), LK.pairwise_dtg(N, ids, prm.floor)) / prm.link_tau_c, light)
    d = np.maximum(d, d.T)
    np.fill_diagonal(d, 0.0)
    ug = LK.cluster(ids, d, K, prm.link_method, 1.0)
    links = LK.region_links(ids, d, ug, reg_of)
    rg, info = LK.guarded_groups(R, links, 1, LK.cannot_regions(rag, reg_of))
    return rg, dict(info, n_linkable=int(len(ids)), n_region_links=len(links))
