"""Phase 8l (parallel): monotone trees and the contour cues on synthetic data. No labels."""

import numpy as np

from edge_pipeline import cues_8l as C8
from edge_pipeline import gbt_mono as GM
from edge_pipeline import shadow_score as SS


def data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * np.sin(3 * X[:, 1]) + 0.3 * rng.normal(size=n) > 0).astype(float)
    return X, y


def test_unconstrained_equals_fit_gbt():
    X, y = data()
    a = SS.fit_gbt(X, y)
    b = GM.fit_gbt_mono(X, y, {})
    assert np.allclose(SS.predict_gbt(a, X), SS.predict_gbt(b, X))


def test_monotone_decreasing():
    X, y = data()
    y = 1 - y                                         # decreasing in x0
    m = GM.fit_gbt_mono(X, y, {0: -1})
    grid = np.linspace(-3, 3, 61)
    for r in X[:20]:
        Z = np.tile(r, (len(grid), 1))
        Z[:, 0] = grid
        p = SS.predict_gbt(m, Z)
        assert np.all(np.diff(p) <= 1e-12)


def test_shadow_angle_and_ks():
    ori = {1: (0.0, 1.0, 100), 2: (0.05, 1.0, 100), 3: (np.pi - 0.05, 1.0, 100), 4: (np.pi / 2, 1.0, 100)}
    ang = C8.shadow_angle(ori, {1, 2, 3})
    assert ang[4] > 85 and 4 in ang and 1 not in ang          # contour 1 has only 2 other confident contours
    assert C8.ks_stat(np.arange(10.0), np.arange(10.0)) == 0.0
    assert C8.ks_stat(np.zeros(5), np.ones(5)) == 1.0
