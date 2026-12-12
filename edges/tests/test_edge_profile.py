"""Tests for edges/edge_profile.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_edge_profile.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import edge_profile as EP  # noqa: E402

T = EP.T


def one(p):
    return {k: v[0] for k, v in EP.descriptors(np.asarray(p, float)[None]).items()}


def test_sharp_step():
    d = one(np.where(T >= 0.25, 1.0, 0.0))
    assert abs(d["beta"] - 1 / 3) < 0.03
    assert d["c"] == 1.0 and d["L"] == 0 and d["R"] == 1
    assert d["w_e"] <= 0.5


def test_linear_ramp_is_beta0():
    d = one(0.05 * T)
    assert d["beta"] < 1e-9 or np.isnan(d["beta"]) is False and d["beta"] < 1e-9


def test_dark_band():
    p = -1.0 * (np.abs(T) <= 2.0)
    d = one(p)
    assert d["beta"] == 1.0 and d["pol"] == -1
    assert 4.0 <= d["W"] <= 5.0 and not d["W_cens"]
    assert d["w_e"] <= 0.5


def test_soft_band_width_and_edges():
    s = 2 / 2.5631
    p = -(norm.cdf((T + 3) / s) - norm.cdf((T - 3) / s))
    d = one(p)
    assert d["pol"] == -1 and d["beta"] > 0.99
    assert abs(d["W"] - 6.0) < 0.6
    assert 1.5 < d["w_e"] < 2.6


def test_symmetry_t_reversal():
    rng = np.random.default_rng(0)
    p = np.cumsum(rng.normal(size=(50, len(T))), 1)
    a = EP.descriptors(p)
    b = EP.descriptors(p[:, ::-1])
    for k in ("c", "beta", "pol", "W", "w_e"):
        assert np.allclose(a[k], b[k], equal_nan=True), k


def test_remap_profile_integer_samples():
    rng = np.random.default_rng(1)
    img = rng.normal(size=(64, 64, 3)).astype(np.float32)
    P = EP.sample_profiles(img, np.array([32]), np.array([32]), np.array([0.0]))
    want = img[32, 20:45, :]                     # t = -12 ... 12 at integer steps
    assert np.allclose(P[0, ::2], want, atol=1e-6)


def test_weighted_quantile():
    assert EP.weighted_quantile([3, 1, 2], [1, 1, 2], 0.75) == 2
    assert EP.weighted_quantile([3, 1, 2], [1, 1, 2], 0.8) == 3
    assert EP.weighted_quantile([3, 1, 2], [1, 1, 2], 0.5) == 2


def test_d_peak_finds_the_spike():
    rng = np.random.default_rng(2)
    c = np.r_[np.exp(rng.normal(np.log(3.0), 0.03, 2000)), np.exp(rng.uniform(np.log(0.5), np.log(8.0), 4000))]
    d = EP.d_peak(c, np.ones(len(c)))
    assert abs(d["D_peak"] - 3.0) < 0.1 and d["prominence"] > 2
