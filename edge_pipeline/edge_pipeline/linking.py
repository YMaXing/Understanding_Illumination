"""Linking prototype (build step 8, phases 3–4; Phase 8a Part B, parallel; DECISIONS.md "Phase 8a (parallel)", METRICS.md
"Phase 8a (parallel): Part B"). A prototype: groups are written for evaluation only, never into a bundle.

Nodes: the S1 units of regions v1 (h 0.5; v2 does not change S1). A unit is linkable iff its area is ≥ A_min (the
builder's A_min_frac of the image) and it has a valid statistic; every other unit stays a singleton.
Link distance between linkable units u, v:
  D_mu   regions.region_distance on the units' robust statistics (regions.unit_stats: median core log-RGB, median core
         ISD, core covariance, noise), i.e. the shared ISD-aware level distance the S2 merge uses; vectorised here
         (`pairwise_dmu`, checked equal to region_distance in the tests).
  D_tg   (texture on; OPEN item, my proposal) a log-gradient texture match. Per unit, the in-plane log-gradient energy
         Tg_u = median_core ‖P⊥_{n_p} ∇ℓ_p‖², with ∇ℓ the central differences of log-RGB in x and y (core pixels whose 4
         neighbours are valid) and P⊥_{n_p} removing the component along the pixel's unit ISD (so shading and shadow
         gradients, which lie along n, do not count). No noise term: the per-pixel noise model (the S2 statistics' var)
         overstates the central-difference noise about tenfold on these images (label-free check, recorded in
         DECISIONS.md), so subtracting it zeroes Tg almost everywhere. The median keeps a few strong inner edges out.
         D_tg = ½·|ln((Tg_u/4 + f²)/(Tg_v/4 + f²))|, f = floor (0.03): the material detector's D_tex form on a
         per-component energy.
  d      = hypot(D_mu, D_tg) with texture on (the detector's D = hypot(D_mu, D_tex)); D_mu with texture off.
Linkage: scipy hierarchical clustering, method "average" or "complete" (never single), cut at distance ≤ t
(fcluster criterion "distance"). Group ids: 1..G over all units, singletons included; a unit's group is its cluster.
S2 mapping (OPEN item, my lean): an S2 region r joins unit group g iff the units of g cover ≥ 50% of r's core area (the
units' core pixels, regions.unit_core) and no other group does; otherwise r stays a singleton. S2 groups = regions joined
to the same g share one id.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from . import regions as RE

METHODS = ("average", "complete")


@dataclass
class Nodes:
    units: np.ndarray            # int32 (H, W), 1..K
    area: np.ndarray             # (K + 1,) pixels per unit (index 0 unused)
    core_n: np.ndarray           # (K + 1,) core pixels per unit
    linkable: np.ndarray         # (K + 1,) bool
    level: np.ndarray            # (K + 1, 3)
    isd: np.ndarray              # (K + 1, 3)
    cov: np.ndarray              # (K + 1, 3, 3)
    noise: np.ndarray            # (K + 1,)
    tg: np.ndarray               # (K + 1,) in-plane log-gradient energy (nan where undefined)


def grad_energy(im: RE.Image, idx_by_unit: dict) -> dict:
    """Per unit: (mean ‖P⊥_n ∇ℓ‖², mean var, count, median ‖P⊥_n ∇ℓ‖²) over core pixels whose 4 neighbours are valid."""
    H, W = im.H, im.W
    p = im.p.reshape(H, W, 3)
    u = im.u.reshape(H, W, 3)
    v = im.valid
    gx = np.zeros((H, W, 3))
    gy = np.zeros((H, W, 3))
    gx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) / 2
    gy[1:-1] = (p[2:] - p[:-2]) / 2
    ok = np.zeros((H, W), bool)
    ok[1:-1, 1:-1] = v[1:-1, 2:] & v[1:-1, :-2] & v[2:, 1:-1] & v[:-2, 1:-1] & v[1:-1, 1:-1]
    e = np.zeros((H, W))
    for g in (gx, gy):
        par = (g * u).sum(-1, keepdims=True)
        e += ((g - par * u) ** 2).sum(-1)
    e, ok = e.ravel(), ok.ravel()
    out = {}
    for k, idx in idx_by_unit.items():
        j = idx[ok[idx]]
        out[k] = ((float(e[j].mean()), float(im.var[j].mean()), int(len(j)), float(np.median(e[j]))) if len(j)
                  else (float("nan"), float("nan"), 0, float("nan")))
    return out


def nodes(units: np.ndarray, im: RE.Image, prm, base: dict | None = None, core: dict | None = None) -> Nodes:
    K = int(units.max())
    core = core if core is not None else RE.unit_core(units, im, prm)
    st = base if base is not None else {k: RE.stats_of(im, core[k]) for k in range(1, K + 1)}
    area = np.bincount(units.ravel(), minlength=K + 1)
    a_min = prm.A_min_frac * units.size
    lv, isd, nz = (np.full((K + 1, 3), np.nan) for _ in range(3))
    cov = np.full((K + 1, 3, 3), np.nan)
    noise = np.full(K + 1, np.nan)
    core_n = np.zeros(K + 1, np.int64)
    for k in range(1, K + 1):
        s = st[k]
        core_n[k] = s.n
        if s.n:
            lv[k], isd[k], cov[k], noise[k] = s.level, s.isd, s.cov, s.noise
    ge = grad_energy(im, {k: core[k] for k in range(1, K + 1)})
    tg = np.full(K + 1, np.nan)
    for k, (_, _, c, med) in ge.items():
        if c:
            tg[k] = med
    linkable = (area >= a_min) & (core_n > 0) & np.isfinite(tg)
    linkable[0] = False
    return Nodes(units, area, core_n, linkable, lv, isd, cov, noise, tg)


def pairwise_dmu(N: Nodes, ids: np.ndarray, prm) -> np.ndarray:
    """(n, n) regions.region_distance between the units `ids` (vectorised; same float64 formula)."""
    L, U, S, nz = N.level[ids], N.isd[ids], N.cov[ids], N.noise[ids]
    n = U[:, None, :] + U[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    dm = L[:, None, :] - L[None, :, :]
    dpar = (n * dm).sum(-1)
    dperp = np.sqrt(np.maximum((dm * dm).sum(-1) - dpar * dpar, 0.0))
    if prm.texture_term == "inplane_var":
        tr = np.trace(S, axis1=1, axis2=2)
        nSn_a = np.einsum("abi,aij,abj->ab", n, S, n)               # n_ab^T S_a n_ab
        nSn_b = np.einsum("abi,bij,abj->ab", n, S, n)
        Ta = np.maximum(tr[:, None] - nSn_a - nz[:, None], 0.0)
        Tb = np.maximum(tr[None, :] - nSn_b - nz[None, :], 0.0)
        T = Ta + Tb
    else:
        T = 0.0
    D = np.maximum(dperp - prm.alpha * np.abs(dpar), 0.0) / np.sqrt(prm.floor ** 2 + T / 4)
    np.fill_diagonal(D, 0.0)
    return D


def pairwise_dtg(N: Nodes, ids: np.ndarray, floor: float) -> np.ndarray:
    t = N.tg[ids] / 4 + floor ** 2
    return 0.5 * np.abs(np.log(t[:, None] / t[None, :]))


def distances(N: Nodes, prm, texture: bool) -> tuple[np.ndarray, np.ndarray]:
    ids = np.flatnonzero(N.linkable)
    D = pairwise_dmu(N, ids, prm)
    if texture:
        D = np.hypot(D, pairwise_dtg(N, ids, prm.floor))
    D = (D + D.T) / 2                                              # exact symmetry (einsum order)
    np.fill_diagonal(D, 0.0)
    return ids, D


def cluster(ids: np.ndarray, D: np.ndarray, K: int, method: str, t: float) -> np.ndarray:
    """(K + 1,) int32 group per unit (0 unused): linkable units by hierarchical clustering cut at distance t, every
    other unit its own singleton group. Ids are 1..G, numbered by each group's smallest unit id."""
    if method not in METHODS:
        raise ValueError(f"linkage {method!r} refused: average or complete only (never single)")
    lab = np.zeros(K + 1, np.int64)
    if len(ids) >= 2:
        Z = linkage(squareform(D, checks=False), method=method)
        lab[ids] = fcluster(Z, t=t, criterion="distance")
    elif len(ids) == 1:
        lab[ids] = 1
    nxt = int(lab.max()) + 1
    for k in range(1, K + 1):
        if lab[k] == 0:
            lab[k] = nxt
            nxt += 1
    # renumber by smallest unit id
    first = {}
    for k in range(1, K + 1):
        first.setdefault(int(lab[k]), k)
    order = {g: i + 1 for i, g in enumerate(sorted(first, key=first.get))}
    out = np.zeros(K + 1, np.int32)
    out[1:] = [order[int(g)] for g in lab[1:]]
    return out


def map_s2(s1: np.ndarray, s2: np.ndarray, core_n: np.ndarray, unit_group: np.ndarray, share: float = 0.5) -> tuple[np.ndarray, dict]:
    """(R + 1,) int32 S2-level group per region (0 unused), and counts. Region r joins unit group g iff g's units cover
    ≥ share of r's core area and no other group does; otherwise r is a singleton. Groups only count when non-trivial:
    a group of one unit is that unit's own group, and joining it changes nothing."""
    K = int(s1.max())
    R = int(s2.max())
    flat1, flat2 = s1.ravel(), s2.ravel()
    _, ix = np.unique(flat1, return_index=True)
    reg_of = np.zeros(K + 1, np.int64)
    reg_of[np.unique(flat1)] = flat2[ix]
    gsize = np.bincount(unit_group[1:])
    joined = {}
    n_tie = 0
    for r in range(1, R + 1):
        us = np.flatnonzero(reg_of == r)
        tot = core_n[us].sum()
        if tot == 0:
            continue
        gs, inv = np.unique(unit_group[us], return_inverse=True)
        sh = np.bincount(inv, weights=core_n[us]) / tot
        hit = np.flatnonzero(sh >= share)
        if len(hit) == 1:
            if gsize[gs[hit[0]]] > 1:                       # a one-unit group is that unit's own: nothing to join
                joined[r] = int(gs[hit[0]])
        elif len(hit) > 1:
            n_tie += 1
    out = np.zeros(R + 1, np.int64)
    nxt = 0
    key = {}
    for r in range(1, R + 1):
        k = ("g", joined[r]) if r in joined else ("r", r)
        if k not in key:
            nxt += 1
            key[k] = nxt
        out[r] = key[k]
    sizes = np.bincount(out[1:])
    return out.astype(np.int32), dict(n_regions=R, n_joined=len(joined), n_tie=n_tie, n_groups=int(nxt),
                                      n_multi_region_groups=int((sizes[1:] > 1).sum()))


# ---------------------------------------------------------------- Phase 8b Part L: lighting-safe linking
def lsafe_distance(N: Nodes, ids: np.ndarray, prm, dpar_max: float, tau_c: float) -> np.ndarray:
    """Normalised link distance for units at any distance (Phase 8b Part L): with n̄ = unit(isd_u + isd_w) and
    Δ = level_u − level_w, d = max(|Δ·n̄| / δ∥, D_mu / τ_c, D_tg / τ_c). The link test (same light, same material: all three
    conditions) is d ≤ 1."""
    U, L = N.isd[ids], N.level[ids]
    n = U[:, None, :] + U[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    dpar = np.abs((n * (L[:, None, :] - L[None, :, :])).sum(-1))
    D = np.maximum(np.maximum(dpar / dpar_max, pairwise_dmu(N, ids, prm) / tau_c), pairwise_dtg(N, ids, prm.floor) / tau_c)
    D = np.maximum(D, D.T)
    np.fill_diagonal(D, 0.0)
    return D


def region_links(ids: np.ndarray, D: np.ndarray, unit_group: np.ndarray, reg_of: np.ndarray) -> dict:
    """{(R1, R2): number of distinct unit links} over linkable unit pairs (u, w) in different S2 regions that are in one
    unit group and pass the link test (d ≤ 1)."""
    g = unit_group[ids]
    r = reg_of[ids]
    iu, ju = np.triu_indices(len(ids), 1)
    ok = (g[iu] == g[ju]) & (r[iu] != r[ju]) & (D[iu, ju] <= 1.0)
    a, b = np.minimum(r[iu][ok], r[ju][ok]), np.maximum(r[iu][ok], r[ju][ok])
    if not len(a):
        return {}
    pr, cnt = np.unique(np.c_[a, b], axis=0, return_counts=True)
    return {(int(x), int(y)): int(c) for (x, y), c in zip(pr, cnt)}


def guarded_groups(n_regions: int, links: dict, k: int, cannot: dict) -> tuple[np.ndarray, dict]:
    """Region-level groups: connected components of the region-link graph (links with ≥ k unit links), with the guard
    that no group may contain two regions sharing a direct covered material boundary (cannot: region -> set of regions).
    Links are added in a fixed order (more unit links first, then region ids); a link whose union would put a cannot pair
    in one group is skipped. Returns ((R + 1,) int32 group per region, counts)."""
    parent = list(range(n_regions + 1))
    members = {r: {r} for r in range(1, n_regions + 1)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    used = skipped = 0
    for (a, b), c in sorted(links.items(), key=lambda kv: (-kv[1], kv[0])):
        if c < k:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        small, big = (ra, rb) if len(members[ra]) <= len(members[rb]) else (rb, ra)
        if any(cannot.get(r, set()) & members[big] for r in members[small]):
            skipped += 1
            continue
        parent[small] = big
        members[big] |= members.pop(small)
        used += 1
    out = np.zeros(n_regions + 1, np.int64)
    key = {}
    for r in range(1, n_regions + 1):
        out[r] = key.setdefault(find(r), len(key) + 1)
    sizes = np.bincount(out[1:])
    return out.astype(np.int32), dict(links_used=used, links_skipped_guard=skipped, n_groups=len(key),
                                      n_multi_region_groups=int((sizes[1:] > 1).sum()))


def cannot_regions(rag: np.ndarray, reg_of: np.ndarray) -> dict:
    """Region pairs sharing a direct covered material boundary: a keep_split unit edge (v1 rule) between them."""
    out = {}
    for u, v, _, _, ks in rag:
        a, b = int(reg_of[int(u)]), int(reg_of[int(v)])
        if ks and a != b:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
    return out
