"""Tests for edges/lightness_channel.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_lightness_channel.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import edge_profile as EP        # noqa: E402
from edges import lightness_channel as LC   # noqa: E402
from edges import shadow_isd as SI          # noqa: E402
from edges import signed_lightness as SL    # noqa: E402

N = np.array([0.62, 0.59, 0.51]) / np.linalg.norm([0.62, 0.59, 0.51])


def test_lightness_shadow_and_leak():
    a, u, w, s = SL.frame(N)
    c, gr, al = LC.c_imp(np.stack([0.7 * SL.G, 0.9 * N]), np.stack([N, N]))
    assert abs(c[0] - 0.7) < 1e-12 and abs(c[1]) < 1e-12
    eps = np.deg2rad(2.0)
    d = 1.5 * (N * np.cos(eps) + u * np.sin(eps))
    c, gr, al = LC.c_imp(d[None], N[None])
    assert abs(c[0] - 1.5 * np.sin(eps) / np.sin(a)) < 1e-12
    assert LC.calls(c, gr, 1.1, 1)[0] and not LC.calls(c, gr, 1.1, 2)[0]   # 2 deg passes k=1 (1.52), fails k=2 (3.04)


def test_step_delta_matches_shadow_isd():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(20, len(EP.T), 3)) + (EP.T[None, :, None] > 0) * rng.uniform(-1, 1, (20, 1, 3))
    d1 = LC.step_delta(P)
    d2 = SI.filters(P, np.tile(N, (20, 1)), np.ones(20))["delta"]
    assert np.allclose(d1, d2)
    assert (d1.mean(1) >= 0).all()


def test_ruler():
    c = np.array([np.log(1.5) - 1e-9, np.log(1.5)])
    gr = np.array([0.5, 0.5])
    assert list(LC.calls(c, gr, 1.5, 0)) == [False, True]
