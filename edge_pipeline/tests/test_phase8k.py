"""Phase 8k (parallel): linking v2 on synthetic nodes. No labels."""

import dataclasses
from pathlib import Path

import numpy as np

from edge_pipeline import config as CF
from edge_pipeline import linking as LK
from edge_pipeline import linking_v2 as L2

ROOT = Path(__file__).resolve().parents[1]
PRM = CF.load(ROOT / "configs" / "working_default_regions_v1.yaml").policy.regions.builder


def nodes(levels, states, anch=None):
    n = len(levels)
    lv = np.asarray(levels, float)
    isd = np.tile(np.ones(3) / np.sqrt(3), (n, 1))
    cov = np.tile(np.eye(3) * 1e-4, (n, 1, 1))
    nz = np.full(n, 1e-5)
    tg = np.full(n, 1e-3)
    st = np.asarray(states, np.int8)
    an = np.ones(n, bool) if anch is None else np.asarray(anch, bool)
    return lv, isd, cov, nz, tg, st, an


def test_chunked_dmu_equals_linking():
    rng = np.random.default_rng(0)
    K = 40
    N = LK.Nodes(None, np.full(K + 1, 100), np.full(K + 1, 50), np.ones(K + 1, bool), rng.normal(5, 1, (K + 1, 3)),
                 rng.normal(1, 0.1, (K + 1, 3)), np.tile(np.eye(3) * 0.01, (K + 1, 1, 1)), np.full(K + 1, 1e-4), np.ones(K + 1))
    N.isd /= np.linalg.norm(N.isd, axis=1, keepdims=True)
    ids = np.arange(1, K + 1)
    A = LK.pairwise_dmu(N, ids, PRM)
    B = L2.pairwise_dmu_chunked(N.level[ids], N.isd[ids], N.cov[ids], N.noise[ids], PRM, chunk=7)
    assert np.allclose(A, B)


def test_states_thresholds():
    assert L2.states(np.array([0.3, 0.31, 0.69, 0.7, np.nan])).tolist() == [1, 3, 3, 2, 3]


def test_complete_linkage_no_chaining_and_lit_shadow():
    g = np.ones(3) / np.sqrt(3)
    rho = -1.0
    # 0 lit, 1 shadowed by ρ, 2 lit but 0.15 above 0 along n (same-light ok with 0, lit–shadow with 1 off by 0.15),
    # 3 lit 0.3 above 0 (same-light with 2 only: chaining 0-2-3 must not happen)
    lv = [5 * g, 5 * g + rho * g, 5 * g + 0.15 * g, 5 * g + 0.30 * g]
    args = nodes(lv, [1, 2, 1, 1])
    d, kind, dpar, nbar, info = L2.distance_matrix(*args, PRM, PRM.floor, 2.0, 0.3, rho, 100.0, np.zeros((0, 2), int))
    assert kind[0, 1] == 2 and kind[0, 2] == 1
    assert d[0, 1] <= 1 and d[0, 2] <= 1 and d[2, 3] <= 1 and d[0, 3] > 1
    lab = L2.complete_groups(d, args[6])
    assert lab[0] == lab[1] and lab[3] != lab[0]
    # small units take only same-light links: node 1 small -> no lit–shadow link
    args2 = nodes(lv, [1, 2, 1, 1], anch=[1, 0, 1, 1])
    d2, *_ = L2.distance_matrix(*args2, PRM, PRM.floor, 2.0, 0.3, rho, 100.0, np.zeros((0, 2), int))
    assert not np.isfinite(d2[0, 1])
    # cannot-link
    d3, *_ = L2.distance_matrix(*args, PRM, PRM.floor, 2.0, 0.3, rho, 100.0, np.array([[0, 1]]))
    assert not np.isfinite(d3[0, 1]) and not np.isfinite(d3[1, 0])
    # the bound: darker level·n̄ + |ρ| > anchor -> cut
    an = float(lv[1] @ g) + abs(rho) - 0.01
    d4, _, _, _, inf4 = L2.distance_matrix(*args, PRM, PRM.floor, 2.0, 0.3, rho, an, np.zeros((0, 2), int))
    assert not np.isfinite(d4[0, 1]) and inf4["bound_removed"] >= 1


def test_dissolve_without_anchor_and_validation():
    g = np.ones(3) / np.sqrt(3)
    lv = [5 * g, 5.05 * g]
    args = nodes(lv, [1, 1], anch=[0, 0])
    d, *_ = L2.distance_matrix(*args, PRM, PRM.floor, 2.0, 0.3, -1.0, 100.0, np.zeros((0, 2), int))
    assert d[0, 1] <= 1
    lab = L2.complete_groups(d, args[6])
    assert lab[0] != lab[1]
    # validation: a lit–shadow pair whose implied lit appearance exceeds the anchor is cut
    lv = [5 * g, 5 * g - 1.0 * g]
    args = nodes(lv, [1, 2])
    d, kind, dpar, nbar, _ = L2.distance_matrix(*args, PRM, PRM.floor, 2.0, 0.3, -1.0, 100.0, np.zeros((0, 2), int))
    lvl = np.asarray(lv)
    g0, g1, rounds = L2.validate(d, kind, args[5], lvl, nbar, lambda v, n: float(lvl[v] @ n) + 0.5, float(lv[0] @ g) + 0.2, args[6])
    assert g0[0] == g0[1] and g1[0] != g1[1] and rounds == [1, 0]


def test_weiszfeld_median():
    X = np.array([[0.0, 0, 0], [1, 0, 0], [10, 0, 0]])
    c = L2.weiszfeld(X, np.ones(3), eps=1e-6)
    assert abs(c[0] - 1.0) < 1e-2


def test_block_brightness():
    W = 32
    p = np.zeros((32 * 32, 3))
    p[: 16 * 32] = 1.0                       # top half bright
    idx = np.arange(32 * 32)
    n = np.ones(3) / np.sqrt(3)
    assert abs(L2.block_brightness(idx, p, n, W) - np.sqrt(3)) < 1e-9
