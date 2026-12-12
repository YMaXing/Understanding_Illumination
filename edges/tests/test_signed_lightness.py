"""Tests for edges/signed_lightness.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_signed_lightness.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import signed_lightness as SL  # noqa: E402

ISDS = [np.array([0.62, 0.59, 0.51]), np.array([0.45, 0.60, 0.66]), np.array([0.70, 0.55, 0.45])]


@pytest.mark.parametrize("n", ISDS)
@pytest.mark.parametrize("c", [0.3, -0.3, 2.0])
def test_lightness_and_shadow(n, c):
    n = n / np.linalg.norm(n)
    f = SL.features(c * SL.G, n)
    assert abs(f["ell"] - 1) < 1e-12 and abs(f["c_out"]) < 1e-12
    f = SL.features(c * n, n)
    assert abs(f["ell"]) < 1e-12 and abs(f["c_out"]) < 1e-12


@pytest.mark.parametrize("n", ISDS)
@pytest.mark.parametrize("eps_deg", [-3.0, 1.0, 2.0, 5.0])
def test_isd_error_leaks(n, eps_deg):
    n = n / np.linalg.norm(n)
    a, u, w, s = SL.frame(n)
    e = np.deg2rad(eps_deg)
    f = SL.features(0.7 * (n * np.cos(e) + u * np.sin(e)), n)
    assert abs(f["ell"] - np.sin(e) / np.sin(a)) < 1e-12


@pytest.mark.parametrize("n", ISDS)
def test_along_w_and_orientation(n):
    n = n / np.linalg.norm(n)
    a, u, w, s = SL.frame(n)
    f = SL.features(0.4 * w, n)
    assert abs(f["ell"]) < 1e-12 and abs(f["c_out"] - 1) < 1e-12
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = rng.normal(size=3)
        a1, a2 = SL.features(v, n), SL.features(-v, n)
        assert abs(a1["ell"] - a2["ell"]) < 1e-12 and abs(a1["c_out"] - a2["c_out"]) < 1e-12
        assert (a1["v_o"] @ n) >= 0


def test_grey_isd_is_nan_and_zero_v():
    f = SL.features(np.array([1.0, 0.0, 0.0]), SL.G)
    assert np.isnan(f["ell"]) and np.isnan(f["c_out"])
    f = SL.features(np.zeros(3), ISDS[0])
    assert np.isnan(f["ell"]) and np.isnan(f["c_out"])


def test_vectorised():
    n = np.stack([x / np.linalg.norm(x) for x in ISDS])
    v = np.stack([SL.G, n[1], -SL.G])
    f = SL.features(v, n)
    assert np.allclose(f["ell"], [1, 0, 1])
