"""Linking v2 (Phase 8k, parallel; METRICS.md "Phase 8k (parallel)" and its amendment): unit-level groups that may join a
material's lit and shadowed parts, by complete linkage (no chaining). A prototype for evaluation; nothing is written into
a bundle.

Nodes: the S1 units of regions v1 with core statistics and the 8a texture energy (linking.nodes). Units with area ≥ A_min
are "anchoring"; smaller units only take same-light links and never anchor a group.
States from the SynShadow probability: lit (p ≤ 0.3), shadowed (p ≥ 0.7), uncertain.
Distance d (the link test passes iff d ≤ 1):
  same-light (both lit, both shadowed, or either uncertain): max(|Δ·n̄| / 0.2, D_mu / τ_c, D_tg / τ_c);
  lit–shadow (one lit, one shadowed; both anchoring): max(|s − ρ| / δ, D_mu / τ_c, D_tg / τ_c), with
  s = (ℓ_shadowed − ℓ_lit)·n̄ < 0 required; ∞ when ρ is undefined;
  cannot-links (∞): keep_split RAG edges, RAG edges across a step contour marked material, lit–shadow pairs for which the
  corrected brightness bound fires (darker·n̄ + |ρ| − anchor_med > 0).
Groups: scipy complete linkage cut at 1; a cluster without an anchoring unit is dissolved. Validation: lit–shadow pairs in
one group whose implied lit appearance (b_v + (ℓ_u − ℓ_v)·n̄) exceeds anchor_med become cannot-links, and the clustering
is rerun until none remain.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

LIT, SHADOW, UNCERTAIN = 1, 2, 3
P_LIT, P_SHADOW = 0.3, 0.7
DPAR_SAME = 0.2
BIG = 1e9
BLOCK, BLOCK_MIN, BLOCK_Q = 16, 32, 0.9


def unit_prob(prob: np.ndarray, core: dict, K: int) -> np.ndarray:
    """(K + 1,) mean shadow probability over each unit's core pixels (regions.unit_core); nan where it has none."""
    pf = prob.astype(np.float64).ravel()
    out = np.full(K + 1, np.nan)
    for k in range(1, K + 1):
        idx = core[k]
        if len(idx):
            out[k] = float(pf[idx].mean())
    return out


def states(p: np.ndarray) -> np.ndarray:
    s = np.full(p.shape, UNCERTAIN, np.int8)
    ok = np.isfinite(p)
    s[ok & (p <= P_LIT)] = LIT
    s[ok & (p >= P_SHADOW)] = SHADOW
    return s


def state_of_value(v: float) -> int:
    return int(states(np.array([v]))[0])


def pairwise_dmu_chunked(level, isd, cov, noise, prm, chunk: int = 256) -> np.ndarray:
    """linking.pairwise_dmu (regions.region_distance's D_mu form) for all node pairs, computed in row blocks."""
    n_ = len(level)
    D = np.zeros((n_, n_))
    tr = np.trace(cov, axis1=1, axis2=2)
    for a0 in range(0, n_, chunk):
        a1 = min(n_, a0 + chunk)
        n = isd[a0:a1, None, :] + isd[None, :, :]
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        dm = level[a0:a1, None, :] - level[None, :, :]
        dpar = (n * dm).sum(-1)
        dperp = np.sqrt(np.maximum((dm * dm).sum(-1) - dpar * dpar, 0.0))
        if prm.texture_term == "inplane_var":
            nSn_a = np.einsum("abi,aij,abj->ab", n, cov[a0:a1], n)
            nSn_b = np.einsum("abi,bij,abj->ab", n, cov, n)
            Ta = np.maximum(tr[a0:a1, None] - nSn_a - noise[a0:a1, None], 0.0)
            Tb = np.maximum(tr[None, :] - nSn_b - noise[None, :], 0.0)
            T = Ta + Tb
        else:
            T = 0.0
        D[a0:a1] = np.maximum(dperp - prm.alpha * np.abs(dpar), 0.0) / np.sqrt(prm.floor ** 2 + T / 4)
    np.fill_diagonal(D, 0.0)
    return D


def pair_geometry(level, isd):
    """(n̄ (n, n, 3) is not kept) Δ·n̄ = (ℓ_a − ℓ_b)·n̄ and the darker-minus-brighter step along n̄ for every pair."""
    n = isd[:, None, :] + isd[None, :, :]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    dpar = (n * (level[:, None, :] - level[None, :, :])).sum(-1)
    return n, dpar


def marked_edges(units: np.ndarray, rag: np.ndarray, contour_lab: np.ndarray, marked: set, gamma_triples) -> np.ndarray:
    """(n_edges,) bool: RAG edges separated by a marked contour. Γ pixels within 2 px of a contour pixel vote for the
    nearest contour pixel's contour; the edge is cut iff the majority contour is marked and its voters are ≥ 50% of |Γ|."""
    from scipy import ndimage as ndi
    out = np.zeros(len(rag), bool)
    if not marked or not (contour_lab > 0).any():
        return out
    d, (ir, ic) = ndi.distance_transform_edt(contour_lab == 0, return_indices=True)
    near = np.where(d <= 2.0, contour_lab[ir, ic], 0).ravel()
    T = gamma_triples(units)
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(uv, rag[:, :2].astype(np.int64)):
        raise ValueError("Γ edges differ from the RAG")
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uv) + 1))
    for i in range(len(uv)):
        cl = near[T[order[bounds[i]:bounds[i + 1]], 2]]
        g = len(cl)
        cl = cl[cl > 0]
        if not len(cl):
            continue
        bc = np.bincount(cl)
        c = int(bc.argmax())
        if c in marked and bc[c] >= 0.5 * g:
            out[i] = True
    return out


def block_brightness(idx: np.ndarray, p: np.ndarray, n: np.ndarray, W: int) -> float:
    """0.9-quantile (nearest rank) of 16 × 16 image-block brightness (block mean log-RGB · n) over the pixels idx;
    blocks need ≥ 32 of them; none qualifies: the mean over idx."""
    if not len(idx):
        return float("nan")
    r, c = idx // W, idx % W
    key = (r // BLOCK) * (W // BLOCK + 1) + (c // BLOCK)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    br = (p[idx] @ n)
    sums = np.bincount(inv.ravel(), weights=br, minlength=len(uk))
    ok = cnt >= BLOCK_MIN
    if not ok.any():
        return float(br.mean())
    vals = np.sort(sums[ok] / cnt[ok])
    return float(vals[int(np.ceil(BLOCK_Q * len(vals))) - 1])


def distance_matrix(level, isd, cov, noise, tg, state, anchoring, prm, floor, tau_c, delta, rho, anchor, cannot_idx):
    """The Phase 8k link distance between participating nodes and the cannot-link counts.
    cannot_idx: (m, 2) node index pairs (keep_split or marked-contour edges)."""
    n, dpar = pair_geometry(level, isd)
    dmu = pairwise_dmu_chunked(level, isd, cov, noise, prm)
    t = tg / 4 + floor ** 2
    dtg = 0.5 * np.abs(np.log(t[:, None] / t[None, :]))
    chroma = np.maximum(dmu, dtg) / tau_c
    sa, sb = state[:, None], state[None, :]
    same_ok = (sa == sb) | (sa == UNCERTAIN) | (sb == UNCERTAIN)
    ls_ok = ((sa == LIT) & (sb == SHADOW)) | ((sa == SHADOW) & (sb == LIT))
    ls_ok &= anchoring[:, None] & anchoring[None, :]
    # s = (ℓ_shadowed − ℓ_lit)·n̄: dpar is (ℓ_a − ℓ_b)·n̄, so s = dpar when a is the shadowed one
    s = np.where(sa == SHADOW, dpar, -dpar)
    d_same = np.maximum(np.abs(dpar) / DPAR_SAME, chroma)
    if np.isfinite(rho):
        d_ls = np.where(s < 0, np.maximum(np.abs(s - rho) / delta, chroma), np.inf)
    else:
        d_ls = np.full_like(d_same, np.inf)
    d = np.where(same_ok, d_same, np.where(ls_ok, d_ls, np.inf))
    info = dict(cand_same=int(np.triu(same_ok & (d_same <= 1), 1).sum()),
                cand_ls=int(np.triu(ls_ok & (d_ls <= 1), 1).sum()))
    # (c) the corrected bound on lit–shadow pairs: the darker node's level · n̄ + |ρ| − anchor_med > 0
    bound = np.zeros_like(ls_ok)
    if np.isfinite(rho) and np.isfinite(anchor):
        # the darker node along n̄ of a passing lit–shadow pair is the shadowed one (s < 0 is required)
        lv_a = (n * level[:, None, :]).sum(-1)
        lv_b = (n * level[None, :, :]).sum(-1)
        dark_lv = np.where(sa == SHADOW, lv_a, lv_b)
        bound = ls_ok & (dark_lv + abs(rho) - anchor > 0)
    info["bound_removed"] = int(np.triu(bound & ls_ok & (d_ls <= 1), 1).sum())
    d = np.where(bound, np.inf, d)
    if len(cannot_idx):
        a, b = cannot_idx[:, 0], cannot_idx[:, 1]
        info["cannot_removed"] = int((d[a, b] <= 1).sum())
        d[a, b] = np.inf
        d[b, a] = np.inf
    else:
        info["cannot_removed"] = 0
    d = np.maximum(d, d.T)
    np.fill_diagonal(d, 0.0)
    kind = np.where(ls_ok, 2, np.where(same_ok, 1, 0)).astype(np.int8)        # 1 same-light, 2 lit–shadow
    return d, kind, dpar, n, info


def complete_groups(d: np.ndarray, anchoring: np.ndarray) -> np.ndarray:
    """(n,) cluster label per node (0..), complete linkage cut at 1; clusters with no anchoring node are dissolved."""
    m = len(d)
    if m == 0:
        return np.zeros(0, np.int64)
    if m == 1:
        return np.zeros(1, np.int64)
    D = np.minimum(d, BIG)
    lab = fcluster(linkage(squareform(D, checks=False), method="complete"), t=1.0, criterion="distance").astype(np.int64)
    out = np.full(m, -1, np.int64)
    nxt = 0
    for g in np.unique(lab):
        mem = np.flatnonzero(lab == g)
        if len(mem) > 1 and anchoring[mem].any():
            out[mem] = nxt
            nxt += 1
    for i in np.flatnonzero(out < 0):
        out[i] = nxt
        nxt += 1
    return out


def validate(d, kind, state, level, n, bright, anchor, anchoring, max_rounds: int = 50):
    """Brightness-bound validation: lit–shadow pairs inside one group whose implied lit appearance of the shadowed node,
    b_v + (ℓ_u − ℓ_v)·n̄ (u lit, v shadowed; b_v = bright(v, n̄), its 0.9-quantile block brightness along n̄), exceeds
    anchor_med are cut, and the clustering is rerun until none remain.
    Returns (groups before, groups after, per-round removal counts)."""
    d = d.copy()
    g0 = complete_groups(d, anchoring)
    g = g0
    rounds = []
    if not np.isfinite(anchor):
        return g0, g0, rounds
    for _ in range(max_rounds):
        same = g[:, None] == g[None, :]
        ls = same & (kind == 2) & (d <= 1)
        ls = np.triu(ls, 1)
        a, b = np.nonzero(ls)
        bad = []
        for i, j in zip(a, b):
            u, v = (i, j) if state[i] == LIT else (j, i)          # u lit, v shadowed
            lift = level[u] @ n[u, v] - level[v] @ n[u, v]
            if bright(v, n[u, v]) + lift > anchor:
                bad.append((i, j))
        rounds.append(len(bad))
        if not bad:
            break
        for i, j in bad:
            d[i, j] = d[j, i] = np.inf
        g = complete_groups(d, anchoring)
    return g0, g, rounds


def weiszfeld(X: np.ndarray, w: np.ndarray, eps: float = 1e-3, tol: float = 1e-6, max_it: int = 10000) -> np.ndarray:
    """argmin_c Σ w_i sqrt(‖X_i − c‖² + eps²): the weighted geometric median (Charbonnier), Weiszfeld iterations to a
    relative change ≤ tol."""
    c = (w[:, None] * X).sum(0) / w.sum()
    for _ in range(max_it):
        r = np.sqrt(((X - c) ** 2).sum(1) + eps ** 2)
        a = w / r
        c2 = (a[:, None] * X).sum(0) / a.sum()
        if np.linalg.norm(c2 - c) <= tol * max(np.linalg.norm(c), 1e-12):
            return c2
        c = c2
    return c
