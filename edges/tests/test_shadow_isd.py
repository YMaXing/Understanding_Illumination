"""Tests for edges/shadow_isd.py (metrics env):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --offline --frozen --project metrics \
        python -m pytest -q -p no:cacheprovider edges/tests/test_shadow_isd.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edges import edge_profile as EP  # noqa: E402
from edges import isd_recal as IR     # noqa: E402
from edges import shadow_isd as SI    # noqa: E402

N_TRUE = IR.unit([0.64, 0.58, 0.50])


def test_mean_shift_recovers_shadow_cluster_and_depth():
    rng = np.random.default_rng(0)
    sh = 1.2 * N_TRUE + rng.normal(scale=0.03, size=(300, 3))
    mat = rng.uniform(0.4, 2.0, (200, 1)) * IR.unit(SI.G + rng.normal(scale=0.05, size=(200, 3)))
    X = np.r_[sh, mat]
    w = np.ones(len(X))
    n_map = IR.unit(N_TRUE + np.array([0.02, -0.02, 0.0]))
    out = SI.estimate(X, w, n_map)
    assert out["fallback"] is None
    # A lightness cluster ~6.5 deg away at |Delta| ~ 1.2 lies ~0.14 log units off, inside h = 0.15, so it pulls the mode
    # by ~0.7 deg (a property of the registered bandwidth, reported); the estimate still moves to within 1 deg.
    assert IR.angle_deg(out["n_sel"], N_TRUE) < 1.0 and abs(out["D_sel"] - 1.2) < 0.05
    assert IR.angle_deg(out["n_sel"], N_TRUE) < IR.angle_deg(n_map, N_TRUE)
    assert out["share"] > 0.3


def test_fallbacks_and_cap():
    w = np.ones(10)
    assert SI.estimate(np.tile(N_TRUE, (10, 1)), w, N_TRUE)["fallback"] == "too few candidates"
    assert SI.estimate(np.tile(SI.G, (100, 1)), np.ones(100), IR.unit(SI.G + [0.01, 0, -0.01]))["fallback"] == "map near grey"
    far = IR.unit(N_TRUE + np.array([0.15, -0.1, 0.0]))
    capped = SI.cap_toward(N_TRUE, far)
    assert abs(IR.angle_deg(N_TRUE, capped) - 5.0) < 1e-9
    assert IR.angle_deg(capped, far) < IR.angle_deg(N_TRUE, far)


def test_rotation():
    a, b = N_TRUE, IR.unit(N_TRUE + [0.03, 0, -0.02])
    R = SI.rotation(a, b)
    assert np.allclose(R @ a, b) and np.allclose(R.T @ R, np.eye(3))
    assert np.allclose(SI.rotation(a, a), np.eye(3))


def test_filters_on_synthetic_profiles():
    t = EP.T
    base = np.array([9.0, 9.5, 10.0])
    step = np.array([0.6, 0.5, 0.4])
    P1 = base[None, :] - (t[:, None] < 0) * step[None, :]                     # clean step, dark on the left
    rng = np.random.default_rng(1)
    P2 = P1 + rng.normal(scale=0.2, size=P1.shape)                            # noisy flanks
    P3 = base[None, :] - (t[:, None] < 0) * np.array([0.6, 0.5, 0.2])[None, :]  # blue step too small
    f = SI.filters(np.stack([P1, P2, P3]), np.tile(N_TRUE, (3, 1)), np.array([1.0, 1.0, 2.5]))
    assert f["F1"][0] and f["F2"][0] and f["F3"][0] and np.allclose(f["delta"][0], step)
    assert not f["F2"][1]
    assert not f["F3"][2]
    assert np.allclose(f["s"], [1.0, 1.0, 0.0])


def test_edge_centres():
    vm = np.zeros((20, 20), np.float32)
    vm[:, 9], vm[:, 10], vm[:, 11] = 0.5, 1.0, 0.5
    m = SI.edge_centres(vm, np.zeros((20, 20), np.float32))
    assert m[:, 10].all() and not m[:, 9].any() and not m[:, 11].any()
