"""Tests for edges/isd_recal.py and edges/texture.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_isd_texture.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import isd_recal as IR  # noqa: E402
from edges import texture as TX    # noqa: E402


def around(n, deg, k, rng):
    n = IR.unit(n)
    x = rng.normal(size=(k, 3))
    x -= (x @ n)[:, None] * n
    return IR.unit(n + np.deg2rad(deg) * x / np.sqrt(2))


def test_mean_shift_finds_the_near_mode():
    rng = np.random.default_rng(0)
    n1 = IR.unit([0.62, 0.59, 0.51])
    n2 = IR.unit(n1 + np.array([0.05, -0.03, 0.0]))
    d = np.r_[around(n1, 0.3, 500, rng), around(n2, 0.3, 300, rng), around(n1, 8, 500, rng)]
    w = np.ones(len(d))
    m, it, ok = IR.mean_shift(d, w, IR.unit(n1 + 0.01))
    assert ok and IR.angle_deg(m, n1) < 0.1
    assert IR.relative_density(d, w, m) > 1.5


def test_candidates_orient_and_cone():
    n = IR.unit([0.62, 0.59, 0.51])
    v = np.zeros((10, 10, 3))
    v[0, 0] = -3 * n                               # anti-aligned, strong: kept, oriented
    v[0, 1] = 3 * IR.unit(n + [0.5, 0, 0])          # strong, > 10 deg off: dropped
    v[5:, 5:] = 0.01 * n                            # weak
    nmap = np.broadcast_to(n, v.shape)
    d, w, r, c = IR.candidates(v, nmap)
    assert (r[0], c[0]) == (0, 0) and np.allclose(d[0], n) and not ((r == 0) & (c == 1)).any()


def test_tiles_and_blend():
    assert IR.tile_starts(768) == [0, 128, 256, 384, 512]
    assert IR.tile_starts(1023) == [0, 128, 256, 384, 512, 640, 767]
    modes = np.zeros((2, 2, 3))
    modes[..., 0] = 1
    modes[1, 1] = [0, 1, 0]
    m = IR.local_at(modes, np.array([0.0, 10.0]), np.array([0.0, 10.0]), [0, 10, 5, -5], [0, 10, 5, 50])
    assert np.allclose(m[0], [1, 0, 0]) and np.allclose(m[1], [0, 1, 0])
    assert np.allclose(np.linalg.norm(m, axis=1), 1)


def test_theta_dperp():
    n = IR.unit([1.0, 1, 1])
    th, dp = IR.theta_dperp(-2 * n, n)
    assert abs(th) < 1e-12 and dp < 1e-12


def test_texture_same_and_different():
    rng = np.random.default_rng(1)
    H = W = 120
    noise = rng.normal(size=(H, W)) * 0.05
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    b = (noise + 0.01 * xx).astype(np.float32)               # same texture both sides, with a ramp
    f = TX.features(b, 60, 60, 0.0)
    assert f["T_E"] < 0.25 and f["T_O"] < 0.1
    b2 = b.copy()
    b2[:, 60:] = (noise[:, 60:] * 3).astype(np.float32)      # 3x the energy on the +t side (t along x)
    f2 = TX.features(b2, 60, 60, 0.0)
    assert abs(f2["T_E"] - np.log(3)) < 0.35
    stripes = np.sin(xx * 1.3).astype(np.float32)
    stripes2 = np.where(xx >= 60, np.sin(yy * 1.3), stripes).astype(np.float32)
    f3 = TX.features(stripes2, 60, 60, 0.0)
    assert f3["T_O"] > 0.5
