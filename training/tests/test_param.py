"""Phase 8a Part D: parameterisation variants (param.py, pd_param.py, the U-Net head). CPU only, float64, uncompiled.

Registered checks (DECISIONS.md "Phase 8a (parallel)"):
  1. the a·n case is recovered: D1 with b fixed at 0 (and kind "an") runs pd_solver's iteration (same step sizes, iterates
     equal to rounding) and reaches the same optimum, which also equals the Phase 7c stop-gradient objective;
  2. S and the masks behave as for a·n: the U-Net loss of D1 at b = 0 equals loss.amended_total_loss term for term; for
     every kind S = Q = 0 at a constant log L, the eligible set is the same, and nothing at an ineligible pixel enters M;
  3. D2 approaches D1 as μ grows (Phase 8b ruling 1: P⊥ on log L itself; the real, varying bundle n): D2's optimum rises
     monotonically to D1's (gap ≈ 1/μ, the Charbonnier penalty being smooth at 0) and its log L converges to D1's;
  4. finite-difference gradients: the U-Net loss for each kind (gradcheck; M away from the pinball kinks), the solver's
     smooth part, and the adjoints of K₁, K₂, K₃.
"""

import math

import numpy as np
import pytest
import torch

from training import loss as LS
from training import param as PM
from training import pd_param as PP
from training import pd_solver as PD
from training.unet import UNet

torch.set_num_threads(min(torch.get_num_threads(), 8))
ARGS = dict(q=0.95, lam=0.3, delta=1e-2, eta=1e-6)


def real_n(H, W, stem=None, stride=32):
    """An H × W sample of a real train bundle's isd (working_default_regions_v1, read through bundle_reader), taken every
    `stride` px (the resize-512 map is smooth: no 8 × 10 crop of it varies by even 1°), at the window with the largest
    angular spread on a 40-px grid. Skips the test if the bundle is not present."""
    from training import common as CM
    stem = stem or CM.stems("train")[0]
    try:
        n = CM.read_bundle("working_default_regions_v1", stem)["isd"].astype(np.float64)
    except FileNotFoundError:
        pytest.skip("bundle not present")
    best, arg = -1.0, None
    for r in range(0, n.shape[0] - H * stride, 40):
        for c in range(0, n.shape[1] - W * stride, 40):
            w = n[r:r + H * stride:stride, c:c + W * stride:stride].reshape(-1, 3)
            m = w.mean(0) / np.linalg.norm(w.mean(0))
            spread = float(np.degrees(np.arccos(np.clip(w @ m, -1, 1))).max())
            if spread > best:
                best, arg = spread, (r, c)
    r, c = arg
    return n[r:r + H * stride:stride, c:c + W * stride:stride].copy(), best


def data(seed=0, H=12, W=15, const_n=False, n_real=None):
    rng = np.random.default_rng(seed)
    if n_real is not None:
        n = n_real.copy()
    elif const_n:
        n = np.broadcast_to(np.array([0.66, 0.58, 0.47]), (H, W, 3)).copy()
    else:
        n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 6) * 3 + (np.arange(W)[None] // 5)
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.1
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


def pd_state(P):
    a = torch.zeros((P.H, P.W), dtype=torch.float64)
    yx = torch.zeros((P.C, P.H, P.W - 1), dtype=torch.float64)
    yy = torch.zeros((P.C, P.H - 1, P.W), dtype=torch.float64)
    y2 = torch.zeros((P.N, P.C), dtype=torch.float64)
    return a, P.warm_c(), yx, yy, y2


# ------------------------------------------------------------------ 1. the a·n case is recovered
@pytest.mark.parametrize("kind,fix", [("an", None), ("an_bg", (False, True))])
def test_an_iterates_equal_pd_solver(kind, fix):
    d = data()
    Pa = PD.Problem(*d, ARGS["q"], ARGS["lam"], ARGS["delta"], ARGS["eta"], device="cpu")
    Pp = PP.ParamProblem(*d, ARGS["q"], ARGS["lam"], ARGS["delta"], ARGS["eta"], kind=kind, fix=fix)
    assert Pp.normK2 == Pa.normK2 and Pp.L_f == Pa.L_f and Pp.N == Pa.N and Pp.R == Pa.R
    tau, sigma, lo, hi = PP.steps(Pp)
    st_a = pd_state(Pa)
    st_p = PP.init_state(Pp)
    for _ in range(2000):
        st_a = Pa.step(*st_a, tau, sigma, lo, hi)
        st_p = Pp.step(*st_p, tau, sigma, lo, hi)
    a, x = st_a[0], st_p[0]
    assert float((x[0] - a).abs().max()) <= 1e-10
    if kind == "an_bg":
        assert float(x[1].abs().max()) == 0.0
    assert float((st_p[1] - st_a[1]).abs().max()) <= 1e-10
    oa, op = Pa.objective(a, st_a[1]), Pp.objective(x, st_p[1])
    assert op["NP"] == pytest.approx(oa["NP"], rel=1e-12)
    ga, gp = Pa.gap_tight(a, *st_a[1:]), Pp.gap_tight(x, *st_p[1:])
    assert gp["G"] == pytest.approx(ga["G"], rel=1e-8, abs=1e-9)


def test_d1_b_fixed_reaches_the_an_optimum():
    d = data(1)
    Pa = PP.ParamProblem(*d, **ARGS, kind="an")
    P1 = PP.ParamProblem(*d, **ARGS, kind="an_bg", fix=(False, True))
    ra = PP.solve(Pa, tol=1e-7, cap=60000, check_every=500)
    r1 = PP.solve(P1, tol=1e-7, cap=60000, check_every=500)
    assert ra["converged"] and r1["converged"]
    assert float((ra["log_L"] - r1["log_L"]).abs().max()) <= 1e-6
    assert PP.c_optimality(P1, r1["x"], r1["c"])["n_violating"] == 0
    Pd = PD.Problem(*d, ARGS["q"], ARGS["lam"], ARGS["delta"], ARGS["eta"], device="cpu")
    sg = PD.stopgrad_objective(Pd, r1["x"][0])
    assert P1.objective(r1["x"], r1["ct"])["total"] == pytest.approx(sg["total"], rel=1e-4)


def test_log_L_kinds():
    torch.manual_seed(0)
    n = torch.rand(2, 3, 5, 6, dtype=torch.float64) + 0.2
    n = n / n.norm(dim=1, keepdim=True)
    a = torch.randn(2, 1, 5, 6, dtype=torch.float64)
    assert torch.equal(PM.log_L(a, n, "an"), a * n)
    ab = torch.cat([a, torch.zeros_like(a)], 1)
    assert torch.equal(PM.log_L(ab, n, "an_bg"), a * n)
    b = torch.randn_like(a)
    g = torch.full_like(n, 1 / math.sqrt(3))
    assert torch.allclose(PM.log_L(torch.cat([a, b], 1), n, "an_bg"), a * n + b * g, atol=0, rtol=1e-15)
    f = torch.randn(2, 3, 5, 6, dtype=torch.float64)
    assert torch.equal(PM.log_L(f, n, "free"), f)
    with pytest.raises(ValueError):
        PM.log_L(a, n, "an_bg")


# ------------------------------------------------------------------ 2. S and the masks behave as for a·n
def scene(H=16, W=20, K=5, seed=0, const_n=False):
    g = torch.Generator().manual_seed(seed)
    lI = torch.randn(1, 3, H, W, generator=g, dtype=torch.float64)
    n = torch.ones(1, 3, H, W, dtype=torch.float64) if const_n else torch.rand(1, 3, H, W, generator=g, dtype=torch.float64) + 0.2
    n = n / n.norm(dim=1, keepdim=True)
    w = torch.rand(1, 1, H, W, generator=g, dtype=torch.float64) * 0.95 + 0.05
    reg = torch.randint(0, K, (1, H, W), generator=g)
    el = torch.rand(1, H, W, generator=g) > 0.2
    return lI, n, w, reg, el


def test_d1_at_b0_equals_the_phase7c_loss():
    lI, n, w, reg, el = scene()
    a = torch.randn(1, 1, *lI.shape[2:], dtype=torch.float64)
    ref = LS.amended_total_loss(lI, a, n, w, reg, el, 0.3, 0.95, 1e-4, 1e-6)
    for kind, coef in (("an", a), ("an_bg", torch.cat([a, torch.zeros_like(a)], 1))):
        got = PM.amended_total_loss_param(lI, coef, n, w, reg, el, 0.3, 0.95, 1e-4, 1e-6, kind=kind)
        for k in ("S", "M", "Q", "total"):
            assert float(got[k]) == float(ref[k]), (kind, k)


@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_S_Q_zero_at_constant_log_L(kind):
    lI, n, w, reg, el = scene(const_n=True)
    k = PM.n_out(kind)
    coef = torch.ones(1, k, *lI.shape[2:], dtype=torch.float64) * torch.tensor([0.7, -1.3, 0.4][:k], dtype=torch.float64).reshape(1, k, 1, 1)
    out = PM.amended_total_loss_param(lI, coef, n, w, reg, el, 0.3, kind=kind, mu=(1.0 if kind == "free" else 0.0))
    assert float(out["S"]) == pytest.approx(0.0, abs=1e-12)
    assert float(out["Q"]) == pytest.approx(0.0, abs=1e-24)


@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_ineligible_pixels_never_enter_M(kind):
    lI, n, w, reg, el = scene()
    k = PM.n_out(kind)
    coef = torch.randn(1, k, *lI.shape[2:], dtype=torch.float64)
    m0 = PM.amended_total_loss_param(lI, coef, n, w, reg, el, 1.0, kind=kind)["M"]
    c2 = coef.clone()
    c2[:, :, ~el[0]] += torch.randn_like(c2[:, :, ~el[0]]) * 5
    lI2 = lI.clone()
    lI2[:, :, ~el[0]] = 123.0
    m1 = PM.amended_total_loss_param(lI2, c2, n, w, reg, el, 1.0, kind=kind)["M"]
    assert float(m1) == float(m0)


@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_solver_eligible_set_and_regions_do_not_depend_on_kind(kind):
    d = data()
    Pa = PD.Problem(*d, ARGS["q"], ARGS["lam"], ARGS["delta"], ARGS["eta"], device="cpu")
    Pp = PP.ParamProblem(*d, **ARGS, kind=kind)
    assert torch.equal(Pp.idx, Pa.idx) and torch.equal(Pp.lab, Pa.lab) and torch.equal(Pp.b, Pa.b)
    assert torch.equal(Pp.ax, Pa.ax) and torch.equal(Pp.ay, Pa.ay)


# ------------------------------------------------------------------ 3. D2 approaches D1 as μ grows
def test_d2_approaches_d1_as_mu_grows():
    nr, spread = real_n(8, 10)
    assert spread > 1.0                                                 # a genuinely varying n (degrees)
    d = data(2, H=8, W=10, n_real=nr)
    kw = dict(q=0.95, lam=0.3, delta=1e-2, eta=1e-3, eta_on="logL")
    r1 = PP.solve(PP.ParamProblem(*d, **kw, kind="an_bg"), tol=1e-7, cap=80000, check_every=500)
    assert r1["converged"]
    P1 = PP.ParamProblem(*d, **kw, kind="an_bg")
    f1 = P1.objective(r1["x"], r1["ct"])["total"]
    vals, dist, pen = [], [], []
    for mu in (0.0, 1e-1, 1.0, 10.0, 100.0):
        P2 = PP.ParamProblem(*d, **kw, kind="free", mu=mu)
        r2 = PP.solve(P2, tol=1e-7, cap=80000, check_every=500)
        assert r2["converged"], mu
        o = P2.objective(r2["x"], r2["ct"])
        vals.append(o["total"])
        pen.append(o["P"])
        dist.append(float((r2["log_L"] - r1["log_L"]).abs().max()))
        # D1's optimum is feasible for D2 with P = 0 (any n), so D2's optimum is never above it
        assert o["total"] <= f1 * (1 + 1e-6) + 1e-9
    assert all(b >= a - 3e-7 * abs(a) for a, b in zip(vals, vals[1:]))      # non-decreasing in μ (to solver tolerance)
    gaps = [(f1 - v) / abs(f1) for v in vals]
    assert all(b < a for a, b in zip(gaps[1:], gaps[2:]))                   # shrinking for μ ≥ 0.1 (≈ 1/μ: Charbonnier)
    assert gaps[-1] <= 2e-6
    assert all(b < a for a, b in zip(dist, dist[1:])) and dist[-1] <= 1e-4
    assert all(b < a for a, b in zip(pen, pen[1:])) and pen[-1] <= 1e-8


def test_perp_zero_on_span_with_varying_n():
    lI, n, w, reg, el = scene(const_n=False)                        # a random, varying n
    ab = torch.randn(1, 2, *n.shape[2:], dtype=torch.float64)
    assert float(PM.perp_penalty(PM.log_L(ab, n, "an_bg"), n)) == pytest.approx(0.0, abs=1e-12)
    f = torch.randn(1, 3, *n.shape[2:], dtype=torch.float64)
    assert float(PM.perp_penalty(f, n)) > 0.1


# ------------------------------------------------------------------ 4. finite-difference gradients
@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_gradcheck_loss_without_M(kind):
    lI, n, w, reg, el = scene(H=6, W=7)
    k = PM.n_out(kind)
    mu = 0.5 if kind == "free" else 0.0
    f = lambda c: PM.amended_total_loss_param(lI, c, n, w, reg, el, 0.0, 0.95, 1e-2, 1e-2, kind=kind, mu=mu)["total"]
    c0 = torch.randn(1, k, 6, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c0,), eps=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_fd_gradient_with_M_away_from_kinks(kind):
    """With the anchor detached, the gradient wrt a coefficient whose pixel is not an anchor and has no zero residual is
    the plain derivative; finite differences check it there (the anchor's own pixel is a pinball kink)."""
    lI, n, w, reg, el = scene(H=6, W=7, K=3)
    k = PM.n_out(kind)
    mu = 0.5 if kind == "free" else 0.0
    torch.manual_seed(1)
    c0 = torch.randn(1, k, 6, 7, dtype=torch.float64, requires_grad=True)
    lam = 0.7
    f = lambda c: PM.amended_total_loss_param(lI, c, n, w, reg, el, lam, 0.95, 1e-2, 1e-2, kind=kind, mu=mu)["total"]
    f(c0).backward()
    g = c0.grad.clone()
    with torch.no_grad():
        lR = lI - PM.log_L(c0, n, kind)
        _, anchors = LS.material(lR, reg, el, 0.95, return_anchor=True)
        uniq, anc = anchors[0]
        A = torch.full((1, 3, 6, 7), float("nan"), dtype=torch.float64)
        for j, r in enumerate(uniq.tolist()):
            A[:, :, reg[0] == r] = anc[j][None, :, None]
        near = ((lR - A).abs() < 1e-3).any(1)[0] & el[0]
    h, checked = 1e-7, 0
    for kk in range(k):
        for i in range(6):
            for j in range(7):
                if near[i, j]:
                    continue
                cp, cm = c0.detach().clone(), c0.detach().clone()
                cp[0, kk, i, j] += h
                cm[0, kk, i, j] -= h
                fd = (float(f(cp)) - float(f(cm))) / (2 * h)
                assert fd == pytest.approx(float(g[0, kk, i, j]), abs=2e-6), (kk, i, j)
                checked += 1
    assert checked >= 0.6 * k * 42


@pytest.mark.parametrize("kind,eta_on", [("an", "coef"), ("an_bg", "coef"), ("an_bg", "logL"), ("free", "coef"), ("free", "logL")])
def test_solver_smooth_gradient_fd(kind, eta_on):
    d = data(3, H=6, W=7)
    P = PP.ParamProblem(*d, q=0.95, lam=0.3, delta=0.2, eta=0.1, kind=kind, eta_on=eta_on,
                        mu=(0.5 if kind == "free" else 0.0))
    torch.manual_seed(0)
    x = torch.randn(P.k, 6, 7, dtype=torch.float64)
    g = P.f_grad(x)
    h = 1e-6
    for idx in [(0, 1, 2), (0, 5, 6), (P.k - 1, 3, 0), (P.k - 1, 2, 4)]:
        xp, xm = x.clone(), x.clone()
        xp[idx] += h
        xm[idx] -= h
        fd = (float(P.f_val(xp)[0]) - float(P.f_val(xm)[0])) / (2 * h)
        assert fd == pytest.approx(float(g[idx]), rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_adjoints(kind):
    d = data(4, H=6, W=7)
    P = PP.ParamProblem(*d, **ARGS, kind=kind, mu=(0.5 if kind == "free" else 0.0))
    torch.manual_seed(0)
    x = torch.randn(P.k, 6, 7, dtype=torch.float64)
    ct = torch.randn(P.R, 3, dtype=torch.float64)
    yx, yy = torch.randn(3, 6, 6, dtype=torch.float64), torch.randn(3, 5, 7, dtype=torch.float64)
    v = torch.randn(P.N, 3, dtype=torch.float64)
    zx, zy = P.K1(x)
    assert float((zx * yx).sum() + (zy * yy).sum()) == pytest.approx(float((x * P.K1T(yx, yy)).sum()), rel=1e-12)
    gx, gc = P.K2T(v)
    assert float((P.K2(x, ct) * v).sum()) == pytest.approx(float((x * gx).sum() + (ct * gc).sum()), rel=1e-12)
    if kind == "free":
        u = torch.randn(3, 6, 7, dtype=torch.float64)
        assert float((P.K3(x) * u).sum()) == pytest.approx(float((x * P.K3T(u)).sum()), rel=1e-12)


def test_operator_norm_bound_holds():
    for kind, mu in (("an", 0.0), ("an_bg", 0.0), ("free", 0.0), ("free", 0.5)):
        d = data(5, H=8, W=9)
        P = PP.ParamProblem(*d, **ARGS, kind=kind, mu=mu)
        torch.manual_seed(0)
        x, ct = torch.randn(P.k, 8, 9, dtype=torch.float64), torch.randn(P.R, 3, dtype=torch.float64)
        for _ in range(60):                                    # power iteration on KᵀK
            zx, zy = P.K1(x)
            gx, gc = P.K2T(P.K2(x, ct))
            gx = gx + P.K1T(zx, zy) + (P.K3T(P.K3(x)) if mu else 0)
            nrm = math.sqrt(float((gx ** 2).sum() + (gc ** 2).sum()))
            x, ct = gx / nrm, gc / nrm
        assert nrm <= P.normK2


# ------------------------------------------------------------------ the U-Net head
@pytest.mark.parametrize("kind", ["an", "an_bg", "free"])
def test_unet_head_starts_at_log_L_zero(kind):
    torch.manual_seed(0)
    k = PM.n_out(kind)
    net = UNet(base=8, depth=2, cap=32, cout=k).double()
    x = torch.randn(1, 3, 13, 17, dtype=torch.float64)
    out = net(x)
    assert out.shape == (1, k, 13, 17) and float(out.abs().max()) == 0.0
    n = torch.rand(1, 3, 13, 17, dtype=torch.float64) + 0.2
    n = n / n.norm(dim=1, keepdim=True)
    assert float(PM.log_L(out, n, kind).abs().max()) == 0.0
    lI = torch.randn(1, 3, 13, 17, dtype=torch.float64)
    reg = torch.zeros(1, 13, 17, dtype=torch.long)
    el = torch.ones(1, 13, 17, dtype=torch.bool)
    w = torch.ones(1, 1, 13, 17, dtype=torch.float64)
    L = PM.amended_total_loss_param(lI, out, n, w, reg, el, 0.3, kind=kind, mu=(0.1 if kind == "free" else 0.0))
    L["total"].backward()
    assert net.out.weight.grad is not None and float(net.out.weight.grad.abs().sum()) > 0
