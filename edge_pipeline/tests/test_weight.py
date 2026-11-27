"""Weight function (ruling 1, 2026-11-26; Phase 3 gate): binary-a EDT path vs the frozen w_illum and vs the general
grey-dilation path; T at gamma 0.5 / 2 (floor, monotonicity, R clipped before T); gamma = 1 equals the frozen w_union."""

import numpy as np
import pytest

from edge_pipeline import policy as PO
from edge_pipeline import sources as SRC
from edge_pipeline.graph import EdgeGraph


def frozen():
    SRC.ie_path()
    import candidates_v2 as CV
    return CV


def random_masks(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        H, W = rng.integers(20, 90, 2)
        yield rng.random((H, W)) < rng.uniform(0.0, 0.08), rng.random((H, W)) < rng.uniform(0.0, 0.1), rng


def test_edt_path_equals_frozen_w_illum_bit_for_bit():
    CV = frozen()
    for m, _, _ in random_masks(40):
        R = PO.illum_relaxation_edt(m.astype(np.float32), 2.0, 1.0)
        assert np.array_equal(PO.transfer(R, 1.0, 0.05), CV.w_illum(m, 2.0, 1.0, 0.05))


def test_dilation_path_agrees_with_edt_on_binary_input():
    worst = 0.0
    for m, _, _ in random_masks(40, 1):
        a = m.astype(np.float32)
        e = PO.illum_relaxation_edt(a, 2.0, 1.0)
        d = PO.illum_relaxation_dilation(a, 2.0, 1.0)
        worst = max(worst, float(np.abs(e - d).max()))
    print("max |R_edt - R_dilation| on binary input:", worst)
    assert worst < 1e-6


def test_dilation_general_input():
    rng = np.random.default_rng(2)
    a = np.where(rng.random((40, 50)) < 0.05, rng.random((40, 50)), 0).astype(np.float32)
    R = PO.illum_relaxation_dilation(a, 2.0, 1.0)
    assert R.dtype == np.float32 and np.all(R >= a) and R.max() <= a.max() + 1e-7     # plateau r0 >= 0 keeps a(c)
    with pytest.raises(PO.PolicyError):
        PO.illum_relaxation_edt(a, 2.0, 1.0)


@pytest.mark.parametrize("gamma", [0.5, 2.0])
def test_transfer_floor_monotone_and_clip(gamma):
    R = np.linspace(-0.5, 1.5, 2001).astype(np.float32)          # includes values outside [0, 1]
    T = PO.transfer(R, gamma, 0.05)
    assert T.dtype == np.float32 and np.all(np.isfinite(T))      # (1 - R)^0.5 would be NaN for R > 1 without the clip
    assert T.min() >= np.float32(0.05) and T.max() <= 1
    assert np.all(np.diff(T) <= 0)                                # non-increasing in R
    assert np.array_equal(T, PO.transfer(np.clip(R, 0, 1), gamma, 0.05))   # R clipped to [0, 1] before T
    assert T[R <= 0].max() == 1 and np.allclose(T[R >= 1], 0.05)


@pytest.mark.parametrize("gamma", [0.5, 2.0])
def test_evaluate_floor_and_monotone_in_gamma_settings(gamma):
    for raw, mat, rng in random_masks(10, 3):
        g = EdgeGraph.from_masks(raw, mat)
        g.labels["p_illum"] = g.src["step"].astype(np.float32)
        g.labels["p_mat"] = g.src["mat"].astype(np.float32)
        gw = rng.uniform(-0.1, 1.2, raw.shape).astype(np.float32)     # out-of-range geometry: R_g is clipped
        cfg = PO.PolicyConfig(weight=PO.WeightConfig(gamma=gamma))
        o = PO.evaluate(g, gw, cfg)
        assert o.w.min() >= np.float32(0.05) and o.w.max() <= 1 and np.all(np.isfinite(o.w))
        assert np.all(o.w <= o.w_illum_term) and np.all(o.w <= o.w_geom_term)
        lower = PO.evaluate(g, np.clip(gw - 0.2, -1, 2).astype(np.float32), cfg)     # more geometric relaxation
        assert np.all(lower.w <= o.w)


def test_gamma_per_term_override():
    w = PO.WeightConfig(gamma=2.0, gamma_geom=1.0)
    assert w.gammas() == (2.0, 1.0)


def test_gamma_one_equals_frozen_w_union():
    CV = frozen()
    for raw, mat, rng in random_masks(20, 4):
        g = EdgeGraph.from_masks(raw, mat)
        g.labels["p_illum"] = g.src["step"].astype(np.float32)
        g.labels["p_mat"] = g.src["mat"].astype(np.float32)
        gw = rng.uniform(0.0, 1.0, raw.shape).astype(np.float16).astype(np.float32)
        o = PO.evaluate(g, gw, PO.PolicyConfig())
        il = raw & ~(PO.dist_to(mat) <= 2.0)
        assert np.array_equal(o.relaxed, il)
        wu = np.clip(np.minimum(gw, CV.w_illum(il, 2.0, 1.0, 0.05)), 0.05, 1).astype(np.float32)
        assert o.path == "edt" and np.array_equal(o.w, wu)
