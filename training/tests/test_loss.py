"""Loss unit tests. Phase 7 Part A: S = 0 at constant a; a constant shift of a leaves S and M unchanged (exact when n is
constant; with the real ISD map it is not an exact null direction, which test_shift_with_real_n measures); S equals the
existing branch's IlluminationSmoothnessLoss. Phase 7b (ruling 2), for the exact pinball M: the finite-difference
gradient of F_r = min_c Σ ρ_q(x − c) equals the stop-gradient pinball gradient; the net push at the anchor is within one
pixel's weight of 0; the vectorised order-statistic anchor equals a reference loop (and numpy's inverted_cdf); the masks
are applied identically to the statistic and the loss."""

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


def F_exact(x, q):
    """F(x) = min_c Σ ρ_q(x − c), c minimised exactly by brute force over all candidate c (the minimum of a piecewise
    linear convex function lies at a data point)."""
    rho = lambda u: np.where(u >= 0, q * u, (q - 1.0) * u)
    return min(float(rho(x - c).sum()) for c in x)


@pytest.mark.parametrize("q", [0.95, 0.5, 0.8])
def test_fd_gradient_of_F_equals_stopgrad_pinball(q):
    rng = np.random.default_rng(int(q * 100))
    for trial in range(6):
        P = int(rng.integers(5, 60))
        x = rng.standard_normal((P, 3))
        lab = np.zeros(P, np.int64)
        lR = torch.tensor(x.T[None, :, :, None], dtype=torch.float64, requires_grad=True)       # (1, 3, P, 1)
        reg = torch.zeros(1, P, 1, dtype=torch.int64)
        el = torch.ones(1, P, 1, dtype=torch.bool)
        M, anchors = LS.material(lR, reg, el, q, return_anchor=True)
        (M * P).backward()                                                                     # un-normalised Σ ρ_q
        g = lR.grad[0, :, :, 0].numpy().T                                                       # (P, 3)
        anc = anchors[0][1].numpy()[0]
        h = 1e-6
        for c in range(3):
            assert F_exact(x[:, c], q) == pytest.approx(float(np.where(x[:, c] - anc[c] >= 0, q * (x[:, c] - anc[c]), (q - 1) * (x[:, c] - anc[c])).sum()), abs=1e-12)
            for i in range(P):
                xp, xm = x[:, c].copy(), x[:, c].copy()
                xp[i] += h
                xm[i] -= h
                fd = (F_exact(xp, q) - F_exact(xm, q)) / (2 * h)
                if x[i, c] == anc[c]:                    # the anchor pixel: a kink; FD lies in the subgradient interval
                    assert -(1 - q) - 1e-6 <= fd <= q + 1e-6
                else:
                    assert fd == pytest.approx(g[i, c], abs=1e-6), (q, trial, i, c)


@pytest.mark.parametrize("q", [0.95, 0.5, 0.9, 0.05])
def test_net_push_at_anchor_within_one_pixel(q):
    rng = np.random.default_rng(7)
    for N in list(range(1, 60)) + [100, 101, 1000]:
        x = rng.standard_normal(N)
        k = LS.order_index(torch.tensor([N]), q).item()
        c = np.sort(x)[k]
        push = float(np.where(x - c >= 0, q, q - 1.0).sum())                  # Σ_i ∂ρ_q(x_i − c)/∂x_i (this gradient)
        assert abs(push) <= 1.0 + 1e-12, (q, N, push)                          # one pixel's subgradient width: q + (1 − q)


def test_order_statistic_equals_reference_loop():
    rng = np.random.default_rng(1)
    for trial in range(30):
        P, K = int(rng.integers(1, 400)), int(rng.integers(1, 12))
        v = rng.standard_normal((P, 3))
        v[rng.random(P) < 0.2] = 0.5                                          # ties
        lab = rng.integers(0, K, P)                                           # non-connected by construction
        for q in (0.0, 0.05, 0.5, 0.95, 1.0):
            got = LS.region_order_stat(torch.tensor(v), torch.tensor(lab), K, q).numpy()
            for k in range(K):
                sel = lab == k
                if not sel.any():
                    assert np.isnan(got[k]).all()
                    continue
                N = int(sel.sum())
                idx = max(int(np.ceil(round(q * N, 9))) - 1, 0)
                ref = np.sort(v[sel], axis=0)[idx]
                assert np.array_equal(got[k], ref), (trial, q, k)
                if q > 0:
                    assert np.array_equal(got[k], np.quantile(v[sel], q, axis=0, method="inverted_cdf"))


@pytest.mark.parametrize("mask", ["band", "sky", "saturated", "small"])
def test_masks_applied_identically_to_statistic_and_loss(mask):
    lI, n, w, reg, el = rand_scene()
    H, W = lI.shape[2:]
    masks = {k: torch.zeros(1, H, W, dtype=torch.bool) for k in ("band", "sky", "saturated", "small")}
    masks[mask][0, 5:12, 3:20] = True
    elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
    lR = lI.clone().requires_grad_(True)
    M0, anc0 = LS.material(lR, reg, elig, return_anchor=True)
    M0.backward()
    assert float(lR.grad[0, :, 5:12, 3:20].abs().max()) == 0.0                # the loss ignores masked pixels
    uniq, anc = anc0[0]
    for j, r in enumerate(uniq.tolist()):                                       # the statistic uses exactly the same set
        sel = (reg[0] == r) & elig[0]
        ref = np.quantile(lI[0][:, sel].T.numpy(), 0.95, axis=0, method="inverted_cdf")
        assert np.array_equal(anc[j].numpy(), ref)
    lR2 = lI.clone()
    lR2[0, :, 5:12, 3:20] += 50.0
    M2, anc2 = LS.material(lR2, reg, elig, return_anchor=True)
    assert float(M2) == float(M0.detach()) and torch.equal(anc2[0][1], anc)


def test_loss_inputs_eligible_from_bundle_masks():
    stem = CM.stems("train")[0]
    li = CM.loss_inputs("working_default_regions_v1", stem)
    assert np.array_equal(li["eligible"], ~(li["band"] | li["sky"] | li["saturated"] | li["small"]))
    assert li["n"].dtype == np.float32 and li["regions"].min() >= 1


def test_constant_shift_of_a_leaves_S_and_M_unchanged():
    lI, n, w, reg, el = rand_scene(const_n=True)
    a = torch.randn(1, 1, *lI.shape[2:], dtype=torch.float64)
    t0 = LS.total_loss(lI, a, n, w, reg, el, 0.3)
    t1 = LS.total_loss(lI, a + 2.5, n, w, reg, el, 0.3)
    assert float(t1["S"]) == pytest.approx(float(t0["S"]), abs=1e-12)
    assert float(t1["M"]) == pytest.approx(float(t0["M"]), abs=1e-9)          # pinball + order statistic: exact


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


def test_amended_loss_matches_pd_solver_objective():
    """The U-Net's amended loss (stop-gradient form) equals pd_solver.stopgrad_objective at the same a."""
    import numpy as np
    from training import pd_solver as PD
    rng = np.random.default_rng(1)
    H, W = 10, 12
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3)); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 5) * 3 + (np.arange(W)[None] // 4)
    lI = rng.normal(-1, 0.3, (H, W, 3)); w = rng.uniform(0.05, 1, (H, W)); el = rng.uniform(size=(H, W)) > 0.2
    a = rng.normal(0, 0.5, (H, W))
    t = lambda x, dt=torch.float64: torch.as_tensor(x, dtype=dt)
    L = LS.amended_total_loss(t(lI).permute(2, 0, 1)[None], t(a)[None, None], t(n).permute(2, 0, 1)[None], t(w)[None, None],
                              t(reg, torch.int64)[None], t(el, torch.bool)[None], 0.3, 0.95, 1e-2, 1e-3)
    P = PD.Problem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, 0.95, 0.3, 1e-2, 1e-3, device="cpu")
    ref = PD.stopgrad_objective(P, t(a))
    assert abs(float(L["total"]) - ref["total"]) <= 1e-9 * abs(ref["total"])
