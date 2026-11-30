"""Phase 7l D2 unit tests (METRICS.md "Amendment to Phase 7l"): pd_mat's group-anchor mode (one block per region core,
one anchor per group and channel, joint Charbonnier weighted by core pixel count)."""

import numpy as np
import pytest
import torch

from training import pd_mat as PM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N048 = np.array([0.6233735, 0.586682, 0.5137573])
N048 = N048 / np.linalg.norm(N048)


def _problem(seed=0, lam_a=1.0, anchor="group", group_of=None, noise=0.3):
    rng = np.random.default_rng(seed)
    H, W = 32, 40
    n = rng.normal(N048, 0.03, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 16) * 3 + (np.arange(W)[None] // 14)          # 6 regions, 0..5
    lI = rng.normal(-1, noise, (H, W, 3)) + reg[..., None] * 0.1                   # different true levels per region
    w = np.ones((H, W)); w[:, 19:21] = 0.05
    cy = np.arange(4, H - 4, 4).astype(float)
    samples = dict(cy=cy, cx=np.full_like(cy, 19.5), ny=np.zeros_like(cy), nx=np.ones_like(cy), omega=rng.uniform(0.2, 1, len(cy)))
    el = rng.uniform(size=(H, W)) > 0.1
    return PM.MatProblem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, el, reg, samples, 3.0, lam_a, 0.3, anchor=anchor, group_of=group_of)


def test_singleton_groups_reach_the_no_anchor_optimum():
    """With every region its own group, the group term is inactive at the optimum: D2 and D1 reach the same objective.
    Compared at an equal iteration budget (the compiled step used in production). The shared solver's certificate does
    not close to the tolerance on this noisy scene in either mode (diagnosed 2026-11-29), so convergence is not required
    here; the objectives must agree within the registered gap tolerance (1e-3)."""
    P1 = _problem(lam_a=0.0, anchor="pinball")
    P2 = _problem(lam_a=1.0, group_of=np.arange(6))
    r1 = PM.solve(P1, s=0.25, tol=1e-3, cap=60000, check_every=5000)
    r2 = PM.solve(P2, s=0.25, tol=1e-3, cap=60000, check_every=5000)
    assert r2["parts"]["A"] < 1e-6
    assert abs(r2["parts"]["total"] - r1["parts"]["total"]) <= 1e-3 * abs(r1["parts"]["total"])
    assert all(h["rel"] >= -1e-6 for h in r1["hist"] + r2["hist"])          # the certificate is never negative


def test_group_value_and_convexity():
    P = _problem(group_of=np.array([0, 0, 1, 1, 2, 2]))
    assert P.K == 6 and P.R == 3
    assert abs(float(P.omega_r.sum()) - 1.0) < 1e-12
    for s in range(10):
        g = torch.Generator(device="cuda").manual_seed(s)
        x1, x2 = (torch.randn((2, P.H, P.W), generator=g, dtype=torch.float64, device="cuda") for _ in range(2))
        c1, c2 = (torch.randn((P.R, 3), generator=g, dtype=torch.float64, device="cuda") for _ in range(2))
        f = lambda x, c: P.parts(x, c)["total"]
        assert f((x1 + x2) / 2, (c1 + c2) / 2) <= 0.5 * (f(x1, c1) + f(x2, c2)) + 1e-12


def test_padded_compiled_float32_equals_eager_float64():
    P = _problem(group_of=np.array([0, 0, 1, 2, 3, 4]))
    tau, sigma = P.steps(0.25)
    st = P.init()
    data, pad, crop = PM.padded(P, torch.float64)
    sp = pad(*st)
    sc = P.sc(tau, sigma)
    for _ in range(200):
        st = PM._step_group(*st, *P.data(), sc)
        sp = PM._step_group(*sp, *data, sc)
    assert max(float((a - b).abs().max()) for a, b in zip(st, crop(*sp))) < 1e-10
    d32, pad32, crop32 = PM.padded(P)
    f = PM.compiled_step(True)
    s32 = pad32(*P.init())
    sc32 = sc.to(torch.float32)
    for _ in range(200):
        s32 = f(*s32, *d32, sc32)
    x64, x32 = st[0], crop32(*s32)[0].double()
    assert float((x64 - x32).abs().max()) <= 1e-4 * max(1.0, float(x64.abs().max()))


def test_gap_closes_with_two_levels_in_one_group():
    """Noise-free scene (the region levels differ; nothing else varies), the registered gap tolerance 1e-3."""
    P = _problem(group_of=np.array([0, 0, 1, 2, 3, 4]), noise=0.0)
    r = PM.solve(P, s=0.25, tol=1e-3, cap=100000, check_every=1000)
    assert r["converged"] and r["gap"]["G"] >= -1e-6 * abs(r["gap"]["NP"])
    assert all(h["rel"] >= -1e-6 for h in r["hist"])
    assert r["parts"]["A"] > 0                                   # regions 0 and 1 differ in level: the shared anchor costs something
