"""Linking v3 (Phase 8m, parallel; METRICS.md "Phase 8m (parallel)"): two-stage grouping of fine pieces.

Stage 1: same-light clusters (lit–lit or shadowed–shadowed pieces; Phase 8k's same-light test; complete linkage cut at 1;
clusters without an anchoring piece dissolved). Stage 2: a shadowed cluster joins at most one lit cluster's group, by
ascending stage-2 distance, if the pair is witnessed, passes the lit–shadow test on cluster nodes and the brightness
validator, and no cannot-link connects its pieces with the group's. No chaining between lit clusters.
"""

from __future__ import annotations

import numpy as np

from . import linking_v2 as L2


def stage1_distance(d: np.ndarray, kind: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Phase 8k's distance restricted to same-state lit–lit / shadowed–shadowed pairs (∞ elsewhere)."""
    ok = (kind == 1) & (state[:, None] == state[None, :]) & np.isin(state, (L2.LIT, L2.SHADOW))[:, None]
    out = np.where(ok, d, np.inf)
    np.fill_diagonal(out, 0.0)
    return out


def cluster_nodes(lab: np.ndarray, anchoring: np.ndarray, level, isd, cov, noise, tg, state):
    """Cluster nodes for clusters (labels of lab) with ≥ 1 anchoring piece of state lit or shadowed: medians over the
    anchoring pieces. Returns dict of arrays plus members / anchors lists, and the cluster index per piece (−1 if none)."""
    members, anchors, rows = [], [], []
    of = -np.ones(len(lab), np.int64)
    for g in np.unique(lab):
        mem = np.flatnonzero(lab == g)
        an = mem[anchoring[mem]]
        if not len(an) or int(state[mem[0]]) not in (L2.LIT, L2.SHADOW):
            continue
        of[mem] = len(members)
        members.append(mem)
        anchors.append(an)
    k = len(members)
    C = dict(level=np.zeros((k, 3)), isd=np.zeros((k, 3)), cov=np.zeros((k, 3, 3)), noise=np.zeros(k), tg=np.zeros(k),
             state=np.zeros(k, np.int8))
    for i, an in enumerate(anchors):
        C["level"][i] = np.median(level[an], 0)
        u = np.median(isd[an], 0)
        C["isd"][i] = u / max(np.linalg.norm(u), 1e-12)
        C["cov"][i] = np.median(cov[an], 0)
        C["noise"][i] = np.median(noise[an])
        C["tg"][i] = np.median(tg[an])
        C["state"][i] = state[an[0]]
    return C, members, anchors, of


def join(cand: list, members: list, cannot: set, n_clusters: int):
    """cand: [(d, S, L)] passing stage 2. Greedy in ascending (d, S, L): S joins L's group if S is unjoined and no cannot
    pair (piece indices, frozenset) links S's pieces with the group's. Returns (group per cluster, joins [(S, L, d)])."""
    grp = np.arange(n_clusters)
    gmem = {i: set(members[i].tolist()) for i in range(n_clusters)}
    joined = set()
    out = []
    bad = {}
    for a, b in cannot:
        bad.setdefault(a, set()).add(b)
        bad.setdefault(b, set()).add(a)
    for d, S, L in sorted(cand):
        if S in joined:
            continue
        g = grp[L]
        if any(bad.get(p, set()) & gmem[g] for p in members[S].tolist()):
            continue
        grp[S] = g
        gmem[g] |= set(members[S].tolist())
        joined.add(S)
        out.append((S, L, d))
    return grp, out
