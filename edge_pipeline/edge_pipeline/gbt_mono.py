"""Phase 8l Part 2(b): the 8e numpy trees with a monotone constraint (METRICS.md "Phase 8l (parallel)").

Same hyperparameters, binning, loss and tree format as shadow_score.fit_gbt, so shadow_score.score scores the result.
mono: {column index: −1 (decreasing) or +1 (increasing)}. A split on a constrained column is admissible only if the
child values respect the direction; leaf values are clipped to bounds inherited from the ancestors; a constrained split
passes the midpoint of its children's values down as a bound (decreasing: upper bound for the right child, lower for
the left). Unconstrained splits pass their bounds unchanged.
"""

from __future__ import annotations

import numpy as np

from . import shadow_score as SS


def _val(G, H, lam, lo, hi):
    return float(np.clip(-G / (H + lam), lo, hi))


def _build(Xb, g, h, idx, depth, prm, gains, mono, lo, hi):
    G, Hs = g[idx].sum(), h[idx].sum()
    leaf = dict(value=_val(G, Hs, prm["lam"], lo, hi))
    if depth == 0 or len(idx) < 2 * prm["min_leaf"]:
        return leaf
    best = None
    lam = prm["lam"]
    for j in range(Xb.shape[1]):
        b = Xb[idx, j]
        nb = int(b.max()) + 1
        gl = np.cumsum(np.bincount(b, weights=g[idx], minlength=nb))[:-1]
        hl = np.cumsum(np.bincount(b, weights=h[idx], minlength=nb))[:-1]
        cl = np.cumsum(np.bincount(b, minlength=nb))[:-1]
        ok = (cl >= prm["min_leaf"]) & (len(idx) - cl >= prm["min_leaf"])
        if not ok.any():
            continue
        gain = gl ** 2 / (hl + lam) + (G - gl) ** 2 / (Hs - hl + lam) - G ** 2 / (Hs + lam)
        if j in mono:
            wl = np.clip(-gl / (hl + lam), lo, hi)
            wr = np.clip(-(G - gl) / (Hs - hl + lam), lo, hi)
            ok &= (wl >= wr) if mono[j] < 0 else (wl <= wr)
        gain = np.where(ok, gain, -np.inf)
        if not np.isfinite(gain).any():
            continue
        t = int(np.argmax(gain))
        if best is None or gain[t] > best[0]:
            best = (float(gain[t]), j, t)
    if best is None or best[0] <= 0:
        return leaf
    j, t = best[1], best[2]
    gains[j] += best[0]
    left = idx[Xb[idx, j] <= t]
    right = idx[Xb[idx, j] > t]
    llo, lhi, rlo, rhi = lo, hi, lo, hi
    if j in mono:
        wl = _val(g[left].sum(), h[left].sum(), lam, lo, hi)
        wr = _val(g[right].sum(), h[right].sum(), lam, lo, hi)
        mid = (wl + wr) / 2
        if mono[j] < 0:
            llo, rhi = mid, mid
        else:
            lhi, rlo = mid, mid
    return dict(feat=j, thr_bin=t, left=_build(Xb, g, h, left, depth - 1, prm, gains, mono, llo, lhi),
                right=_build(Xb, g, h, right, depth - 1, prm, gains, mono, rlo, rhi))


def fit_gbt_mono(X, y, mono: dict, prm=SS.GBT):
    edges = SS._bins(X, prm["n_bins"])
    Xb = np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(edges)], 1)
    p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    F = np.full(len(y), np.log(p0 / (1 - p0)))
    trees, gains = [], np.zeros(X.shape[1])
    for _ in range(prm["n_trees"]):
        p = 1 / (1 + np.exp(-F))
        t = _build(Xb, p - y, p * (1 - p), np.arange(len(y)), prm["depth"], prm, gains, mono, -np.inf, np.inf)
        trees.append(t)
        F += prm["lr"] * SS._pred_tree(t, Xb)
    return dict(edges=[e.tolist() for e in edges], init=float(np.log(p0 / (1 - p0))), trees=trees, lr=prm["lr"], gains=gains.tolist())


def fit(V, y, names, mono_names: dict):
    """A shadow_score-format "gbt" model on the raw matrix V (columns = names) with {name: direction} constraints."""
    X, med = SS.gbt_design(V, names=names)
    mono = {list(names).index(k): d for k, d in mono_names.items()}
    return dict(kind="gbt", med=med.tolist(), model=fit_gbt_mono(X, y, mono), names=list(names), mono=mono_names)
