"""Phase 7l Part I unit tests (METRICS.md "Addendum 2 to Phase 7l"): coarse flattening (pd_smooth.SmoothParamProblem)."""

import numpy as np
import pytest
import torch

from training import loss as LS
from training import pd_param as PP
from training import pd_smooth as PS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N048 = np.array([0.6233735, 0.586682, 0.5137573])
N048 = N048 / np.linalg.norm(N048)


def _inputs(seed=0, H=24, W=30, noise=0.2):
    rng = np.random.default_rng(seed)
    n = rng.normal(N048, 0.03, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 12) * 3 + (np.arange(W)[None] // 10)
    lI = rng.normal(-1, noise, (H, W, 3)) + reg[..., None] * 0.2
    w = np.ones((H, W)); w[:, 14:16] = 0.05
    el = rng.uniform(size=(H, W)) > 0.15
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


def _P(sigma, dtype=torch.float64, **kw):
    lI, n, w, reg, el = _inputs(**kw)
    return PS.SmoothParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, sigma, kind="an_bg", device="cuda", dtype=dtype)


def test_adjoint_identity():
    P = _P(4.0)
    g = torch.Generator(device="cuda").manual_seed(0)
    z = torch.randn((3, P.H, P.W), generator=g, dtype=torch.float64, device="cuda")
    y = torch.randn((3, P.H, P.W), generator=g, dtype=torch.float64, device="cuda")
    assert abs(float((P.G(z) * y).sum() - (z * P.GT(y)).sum())) < 1e-10
    x = torch.randn((2, P.H, P.W), generator=g, dtype=torch.float64, device="cuda")
    ct = torch.randn((P.R, 3), generator=g, dtype=torch.float64, device="cuda")
    v = torch.randn((P.N, 3), generator=g, dtype=torch.float64, device="cuda")
    gx, gc = P.K2T(v)
    assert abs(float((P.K2(x, ct) * v).sum() - (x * gx).sum() - (ct * gc).sum())) < 1e-9


def test_objective_equals_direct_evaluation():
    lI, n, w, reg, el = _inputs()
    sig = 4.0
    P = _P(sig)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = 0.3 * torch.randn((2, P.H, P.W), generator=g, dtype=torch.float64, device="cuda")
    ct = P.warm_c()
    # direct: dense normalised Gaussian over the eligible mask (truncated at 4σ, as registered), numpy
    H, W = el.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = int(np.ceil(4 * sig))
    dy = yy.ravel()[:, None] - yy.ravel()[None]
    dx = xx.ravel()[:, None] - xx.ravel()[None]
    K = np.exp(-0.5 * (dy ** 2 + dx ** 2) / sig ** 2) * (np.abs(dy) <= r) * (np.abs(dx) <= r)
    m = el.ravel().astype(float)
    Gm = K * m[None] / (K @ m)[:, None]
    logL = P.Lmap(x).cpu().numpy().reshape(3, -1)
    logR = lI.reshape(3, -1) - logL
    sm = (Gm @ logR.T)[el.ravel()]
    c = (ct * P.isq[:, None]).cpu().numpy()[P.lab.cpu().numpy()]
    M = float(LS.pinball(torch.as_tensor(sm - c), 0.95).sum()) / P.N
    assert abs(P.objective(x, ct)["M"] - M) < 1e-9


def test_sigma_zero_is_the_flattening_reference_problem():
    lI, n, w, reg, el = _inputs()
    P0 = PS.SmoothParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, 0.0, kind="an_bg", device="cuda")
    Pr = PP.ParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, kind="an_bg", device="cuda")
    tau, sigma, lo, hi = PP.steps(Pr, 0.25)
    a, b = PP.init_state(P0), PP.init_state(Pr)
    for _ in range(300):
        a = P0.step(*a, tau, sigma, lo, hi)
        b = Pr.step(*b, tau, sigma, lo, hi)
    # equal to float64 rounding (the per-region sums use CUDA atomic adds, whose order varies run to run)
    assert max(float((u - v).abs().max()) for u, v in zip(a, b)) <= 1e-12


def test_compiled_step_equals_eager_step():
    P = _P(4.0, dtype=torch.float32)
    tau, sigma, lo, hi = PP.steps(P, 0.25)
    a = PP.init_state(P)
    b = [t.clone() for t in a]
    f = torch.compile(P.step, fullgraph=False, dynamic=False)
    for _ in range(200):
        a = P.step(*a, tau, sigma, lo, hi)
        b = f(*b, tau, sigma, lo, hi)
    assert max(float((u - v).abs().max()) for u, v in zip(a, b)) <= 1e-4


def test_gap_closes_on_a_noise_free_scene():
    Pg = _P(4.0, noise=0.0)
    Pf = _P(4.0, dtype=torch.float32, noise=0.0)
    r = PS.solve(Pf, Pg, s=0.25, tol=1e-3, cap=100000, check_every=1000, compile_step=False)
    assert r["converged"] and r["gap"]["G"] >= -1e-6 * abs(r["gap"]["NP"])
    assert all(h["rel"] >= -1e-6 for h in r["hist"])
