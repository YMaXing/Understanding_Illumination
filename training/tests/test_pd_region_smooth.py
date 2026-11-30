"""Phase 7m Part E unit tests (METRICS.md "Phase 7m, consolidated"): region-masked coarse flattening
(pd_region_smooth.RegionSmoothParamProblem)."""

import numpy as np
import pytest
import torch

from training import loss as LS
from training import pd_param as PP
from training import pd_region_smooth as PRS
from training import pd_smooth as PS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N048 = np.array([0.6233735, 0.586682, 0.5137573])
N048 = N048 / np.linalg.norm(N048)


def _inputs(seed=0, H=60, W=80, by=15, bx=20, noise=0.2, single=False):
    rng = np.random.default_rng(seed)
    n = rng.normal(N048, 0.03, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = np.zeros((H, W), np.int64) if single else (np.arange(H)[:, None] // by) * (W // bx + 1) + (np.arange(W)[None] // bx)
    lI = rng.normal(-1, noise, (H, W, 3)) + (reg[..., None] % 5) * 0.2
    w = np.ones((H, W)); w[:, 38:40] = 0.05
    el = rng.uniform(size=(H, W)) > 0.15
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


def _P(sigma=2.0, dtype=torch.float64, **kw):
    lI, n, w, reg, el = _inputs(**kw)
    return PRS.RegionSmoothParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, sigma, kind="an_bg", device="cuda", dtype=dtype)


def test_colouring_reuses_colours_and_is_valid():
    P = _P(2.0)
    assert P.n_colours < P.R
    lab = _inputs()[3]
    col = PRS.colour_regions(lab, 8)
    H, W = lab.shape
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            a = lab[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            b = lab[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            clash = (a != b) & (col[a] == col[b])
            assert not clash.any()


def test_adjoint_identity():
    P = _P(2.0)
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
    sig = 2.0
    P = _P(sig)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = 0.3 * torch.randn((2, P.H, P.W), generator=g, dtype=torch.float64, device="cuda")
    ct = P.warm_c()
    H, W = el.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = int(np.ceil(4 * sig))
    dy = yy.ravel()[:, None] - yy.ravel()[None]
    dx = xx.ravel()[:, None] - xx.ravel()[None]
    same = reg.ravel()[:, None] == reg.ravel()[None]
    K = np.exp(-0.5 * (dy ** 2 + dx ** 2) / sig ** 2) * (np.abs(dy) <= r) * (np.abs(dx) <= r) * same
    m = el.ravel().astype(float)
    Gm = K * m[None] / (K @ m)[:, None]
    logR = lI.reshape(3, -1) - P.Lmap(x).cpu().numpy().reshape(3, -1)
    sm = (Gm @ logR.T)[el.ravel()]
    c = (ct * P.isq[:, None]).cpu().numpy()[P.lab.cpu().numpy()]
    M = float(LS.pinball(torch.as_tensor(sm - c), 0.95).sum()) / P.N
    assert abs(P.objective(x, ct)["M"] - M) < 1e-9


def test_no_cross_region_response():
    P = _P(2.0)
    lab = torch.as_tensor(_inputs()[3], device="cuda")
    el = P.m[0] > 0
    ys, xs = torch.nonzero(el & (lab == 5), as_tuple=True)
    z = torch.zeros((3, P.H, P.W), dtype=torch.float64, device="cuda")
    z[:, ys[len(ys) // 2], xs[len(xs) // 2]] = 1.0
    out = P.G(z)
    assert float(out[:, (lab != 5)].abs().max()) == 0.0
    assert float(out[:, (lab == 5) & el].abs().max()) > 0.0


def test_single_region_equals_pd_smooth():
    lI, n, w, reg, el = _inputs(single=True)
    A = PRS.RegionSmoothParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, 2.0, kind="an_bg", device="cuda")
    B = PS.SmoothParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, 2.0, kind="an_bg", device="cuda")
    g = torch.Generator(device="cuda").manual_seed(2)
    z = torch.randn((3, A.H, A.W), generator=g, dtype=torch.float64, device="cuda")
    assert float((A.G(z) - B.G(z)).abs().max()) <= 1e-12
    assert float((A.GT(z) - B.GT(z)).abs().max()) <= 1e-12
    assert abs(A.gamma - B.gamma) <= 1e-12 and float((A.b - B.b).abs().max()) <= 1e-12


def test_compiled_float32_step_equals_float64_eager_step():
    P32 = _P(2.0, dtype=torch.float32)
    P64 = _P(2.0)
    tau, sigma, lo, hi = PP.steps(P64, 0.25)
    a = PP.init_state(P32)
    b = [t.to(torch.float64) for t in a]
    f = torch.compile(P32.step, fullgraph=False, dynamic=False)
    for _ in range(200):
        a = f(*a, tau, sigma, lo, hi)
        b = P64.step(*b, tau, sigma, lo, hi)
    assert max(float((u.to(torch.float64) - v).abs().max()) for u, v in zip(a, b)) <= 1e-4


def test_gap_closes_on_a_noise_free_scene():
    Pg = _P(2.0, noise=0.0)
    Pf = _P(2.0, dtype=torch.float32, noise=0.0)
    r = PRS.solve(Pf, Pg, s=0.25, tol=1e-3, cap=100000, check_every=1000, compile_step=False)
    assert r["converged"] and r["gap"]["G"] >= -1e-6 * abs(r["gap"]["NP"])
    assert all(h["rel"] >= -1e-6 for h in r["hist"])
