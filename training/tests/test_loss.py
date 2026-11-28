"""Phase 7 Part A unit tests (DECISIONS.md 2026-11-27): S = 0 at constant a; the anchor carries no gradient; each mask is
applied; the vectorised quantile equals a reference loop; a constant shift of a leaves S and M unchanged (exact when n is
constant over the image; with a spatially varying ISD map it is not an exact null direction, which test_shift_with_real_n
measures); S equals the existing branch's IlluminationSmoothnessLoss."""

import subprocess
import types

import numpy as np
import pytest
import torch

from training import common as CM
from training import loss as LS

torch.manual_seed(0)


def rand_scene(H=24, W=32, K=5, seed=0, const_n=False):
    g = torch.Generator().manual_seed(seed)
    lI = torch.randn(1, 3, H, W, generator=g, dtype=torch.float64)
    n = torch.rand(1, 3, H, W, generator=g, dtype=torch.float64) + 0.2
    if const_n:
        n = torch.ones(1, 3, H, W, dtype=torch.float64)
    n = n / n.norm(dim=1, keepdim=True)
    w = torch.rand(1, 1, H, W, generator=g, dtype=torch.float64) * 0.95 + 0.05
    regions = torch.randint(0, K, (1, H, W), generator=g)
    elig = torch.rand(1, H, W, generator=g) > 0.2
    return lI, n, w, regions, elig


def test_S_zero_at_constant_a():
    lI, n, w, reg, el = rand_scene(const_n=True)
    for c in (0.0, 1.7, -3.2):
        a = torch.full((1, 1) + lI.shape[2:], c, dtype=torch.float64)
        assert float(LS.smoothness(a * n, w)) == pytest.approx(0.0, abs=1e-12)
    lI, n, w, reg, el = rand_scene()                       # any n: a = 0 gives log L = 0
    assert float(LS.smoothness(torch.zeros_like(lI[:, :1]) * n, w)) == 0.0


def test_anchor_has_no_gradient():
    lI, n, w, reg, el = rand_scene()
    lR = lI.clone().requires_grad_(True)
    M, anchors = LS.material(lR, reg, el, 0.95, return_anchor=True)
    M.backward()
    uniq, anc = anchors[0]
    lut = torch.full((int(reg.max()) + 1, 3), float("nan"), dtype=torch.float64)
    lut[uniq] = anc
    d = lI[0].permute(1, 2, 0) - lut[reg[0]]               # (H, W, 3)
    expect = (d / torch.sqrt(d * d + LS.EPS ** 2)) * el[0][..., None] / int(el.sum())
    assert torch.allclose(lR.grad[0].permute(1, 2, 0), expect, atol=1e-12)


@pytest.mark.parametrize("mask", ["band", "sky", "saturated", "small"])
def test_each_mask_excluded(mask):
    lI, n, w, reg, el = rand_scene()
    H, W = lI.shape[2:]
    masks = {k: torch.zeros(1, H, W, dtype=torch.bool) for k in ("band", "sky", "saturated", "small")}
    masks[mask][0, 5:12, 3:20] = True
    elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
    lR = lI.clone().requires_grad_(True)
    M0 = LS.material(lR, reg, elig)
    M0.backward()
    assert float(lR.grad[0, :, 5:12, 3:20].abs().max()) == 0.0          # no loss on masked pixels
    lR2 = lI.clone()
    lR2[0, :, 5:12, 3:20] += 50.0                                         # no effect on the anchor statistic either
    assert float(LS.material(lR2, reg, elig)) == pytest.approx(float(M0), abs=1e-12)


def test_loss_inputs_eligible_from_bundle_masks():
    stem = CM.stems("train")[0]
    li = CM.loss_inputs("working_default_regions_v1", stem)
    assert np.array_equal(li["eligible"], ~(li["band"] | li["sky"] | li["saturated"] | li["small"]))
    assert li["n"].dtype == np.float32 and li["regions"].min() >= 1


def test_vectorised_quantile_equals_reference_loop():
    rng = np.random.default_rng(1)
    for trial in range(20):
        P, K = int(rng.integers(1, 400)), int(rng.integers(1, 12))
        v = rng.standard_normal((P, 3))
        v[rng.random(P) < 0.2] = 0.5                                      # ties
        lab = rng.integers(0, K, P)                                       # non-connected by construction
        for q in (0.0, 0.5, 0.95, 1.0):
            got = LS.region_quantile(torch.tensor(v), torch.tensor(lab), K, q).numpy()
            for k in range(K):
                sel = lab == k
                ref = np.quantile(v[sel], q, axis=0) if sel.any() else np.full(3, np.nan)
                assert np.allclose(got[k], ref, equal_nan=True, atol=1e-12), (trial, q, k)


def test_constant_shift_of_a_leaves_S_and_M_unchanged():
    lI, n, w, reg, el = rand_scene(const_n=True)
    a = torch.randn(1, 1, *lI.shape[2:], dtype=torch.float64)
    t0 = LS.total_loss(lI, a, n, w, reg, el, 0.3)
    t1 = LS.total_loss(lI, a + 2.5, n, w, reg, el, 0.3)
    assert float(t1["S"]) == pytest.approx(float(t0["S"]), abs=1e-12)
    assert float(t1["M"]) == pytest.approx(float(t0["M"]), abs=1e-9)


def test_shift_with_real_n_is_not_an_exact_null_direction():
    """Documented, not a pass condition on equality: with a spatially varying ISD map, log L = (a + c)·n differs from
    a·n + const, so S and M move slightly. The size is recorded for the report."""
    stem = CM.stems("train")[0]
    li = CM.loss_inputs("working_default_regions_v1", stem)
    n = torch.tensor(li["n"], dtype=torch.float64).permute(2, 0, 1)[None]
    S0 = LS.smoothness(torch.zeros_like(n), torch.tensor(li["w"])[None, None].double())
    S1 = LS.smoothness(1.0 * n, torch.tensor(li["w"])[None, None].double())
    assert float(S0) == 0.0 and float(S1) > 0.0 and float(S1) < 0.05


def test_smoothness_equals_existing_branch():
    src = subprocess.run(["git", "show", "19a1abd:pipeline/losses.py"], cwd=CM.CODEBASE, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("branch_losses")
    exec(compile(src, "19a1abd:pipeline/losses.py", "exec"), mod.__dict__)
    ref = mod.IlluminationSmoothnessLoss()
    lI, n, w, reg, el = rand_scene(H=40, W=50, seed=3)
    lL = torch.randn_like(lI)
    assert float(LS.smoothness(lL, w)) == pytest.approx(float(ref(lL, w)), rel=1e-12)
