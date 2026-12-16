"""Phase 8a Part B: the linking prototype's pieces (synthetic; no labels, no image files)."""

import numpy as np
import pytest

from edge_pipeline import linking as LK
from edge_pipeline import policy as PO
from edge_pipeline import regions as RE

PRM = PO.RegionBuilderParams()


def rand_stats(rng, n=12):
    out = []
    for _ in range(n):
        A = rng.normal(size=(3, 3)) * 0.05
        u = rng.normal([0.6, 0.58, 0.52], 0.1)
        u /= np.linalg.norm(u)
        out.append(RE.Stats(np.arange(5), 5, rng.normal(-1, 0.4, 3), u, A @ A.T, float(rng.uniform(0, 1e-3))))
    return out


def as_nodes(st):
    K = len(st)
    N = LK.Nodes(np.ones((2, 2), np.int32), np.zeros(K + 1), np.zeros(K + 1, np.int64), np.ones(K + 1, bool),
                 np.zeros((K + 1, 3)), np.zeros((K + 1, 3)), np.zeros((K + 1, 3, 3)), np.zeros(K + 1), np.zeros(K + 1))
    for k, s in enumerate(st, 1):
        N.level[k], N.isd[k], N.cov[k], N.noise[k] = s.level, s.isd, s.cov, s.noise
    return N


@pytest.mark.parametrize("texture_term", ["inplane_var", "none"])
def test_pairwise_dmu_equals_region_distance(texture_term):
    import dataclasses
    prm = dataclasses.replace(PRM, texture_term=texture_term)
    st = rand_stats(np.random.default_rng(0))
    N = as_nodes(st)
    ids = np.arange(1, len(st) + 1)
    D = LK.pairwise_dmu(N, ids, prm)
    for i in range(len(st)):
        for j in range(len(st)):
            if i != j:
                assert D[i, j] == pytest.approx(RE.region_distance(st[i], st[j], prm), rel=1e-12, abs=1e-12)


def test_single_linkage_refused_and_cut_semantics():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 3, 15)
    D = np.abs(X[:, None] - X[None, :])
    ids = np.arange(1, 16)
    with pytest.raises(ValueError):
        LK.cluster(ids, D, 15, "single", 0.5)
    g = LK.cluster(ids, D, 15, "complete", 0.5)
    for a in range(1, 16):
        for b in range(1, 16):
            if g[a] == g[b]:
                assert D[a - 1, b - 1] <= 0.5 + 1e-12            # complete: every pair inside a group within t
    ga = LK.cluster(ids, D, 15, "average", 0.5)
    for k in np.unique(ga[1:]):
        m = np.flatnonzero(ga[1:] == k)
        if len(m) > 1:
            sub = D[np.ix_(m, m)]
            assert sub[np.triu_indices(len(m), 1)].mean() <= 0.5 + 1e-12


def test_unlinkable_units_are_singletons_and_ids_are_canonical():
    D = np.zeros((3, 3))
    g = LK.cluster(np.array([2, 4, 5]), D, 6, "average", 0.1)
    assert g[2] == g[4] == g[5]
    assert len({g[1], g[3], g[6], g[2]}) == 4
    assert list(g[1:]) == [1, 2, 3, 2, 2, 4]


def test_map_s2_majority_rule_and_ties():
    # 4 regions; units 1..8. Region 1 = units {1, 2}, region 2 = {3, 4}, region 3 = {5, 6}, region 4 = {7, 8}
    s1 = np.repeat(np.arange(1, 9, dtype=np.int32), 4).reshape(4, 8)
    s2 = ((s1 - 1) // 2 + 1).astype(np.int32)
    core = np.array([0, 10, 10, 30, 10, 10, 10, 10, 10])
    ug = np.array([0, 1, 2, 1, 3, 4, 5, 6, 1], np.int32)
    # region 1: g1 50%, g2 50% -> tie -> singleton; region 2: g1 75% -> joins g1; region 3: g4 50%, g5 50% -> tie;
    # region 4: g6 50%, g1 50% -> tie
    rg, info = LK.map_s2(s1, s2, core, ug)
    assert info["n_tie"] == 3 and info["n_joined"] == 1
    assert len(set(rg[1:])) == 4
    ug2 = np.array([0, 1, 1, 1, 3, 4, 5, 6, 1], np.int32)       # region 1 -> g1 (100%), region 2 -> g1 (100%)
    rg2, _ = LK.map_s2(s1, s2, core, ug2)
    assert rg2[1] == rg2[2] and len(set(rg2[1:])) == 3


def test_gradient_energy_ignores_shading_along_the_isd():
    H, W = 20, 24
    n = np.array([0.62, 0.58, 0.53])
    n /= np.linalg.norm(n)
    xx = np.arange(W)[None, :, None] * np.ones((H, 1, 1))
    base = np.array([800.0, 700.0, 600.0])
    shade = np.exp(0.05 * xx * n) * base                              # log I moves along n only
    tex = base * np.exp(0.05 * np.sin(xx) * np.array([1.0, -1.0, 0.0]))   # in-plane texture
    for img, zero in ((shade, True), (tex, False)):
        im = RE.Image(img, np.broadcast_to(n, (H, W, 3)).copy(), [(0.0, 0.0)] * 3, 65000)
        e = LK.grad_energy(im, {1: np.arange(H * W)})
        if zero:
            assert e[1][0] == pytest.approx(0.0, abs=1e-20) and e[1][3] == pytest.approx(0.0, abs=1e-20)
        else:
            assert e[1][0] > 1e-4 and e[1][3] > 1e-5
