"""Pipeline study, item 5 (METRICS.md "Pipeline study, GPU side"): the loss-term variants."""

import math

import numpy as np
import pytest
import torch

from training import pd_param as PP
from training import pd_terms as PT

G3 = np.ones(3) / np.sqrt(3)
N0 = np.array([0.62, 0.58, 0.53]) / np.linalg.norm([0.62, 0.58, 0.53])


def grid(H=12, W=15):
    y, x = np.mgrid[0:H, 0:W].astype(float)
    return y, x


def L_of(a):
    """log L = a·n with n constant and b = 0, as (3, H, W) float64."""
    return torch.as_tensor(a[None] * N0[:, None, None])


def case(seed=0, H=14, W=17):
    rng = np.random.default_rng(seed)
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 5) * 4 + (np.arange(W)[None] // 5) + 1
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.05
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


# ---- the registered term tests ----
@pytest.mark.parametrize("op", ["hessian", "laplacian"])
def test_linear_ramp_second_derivative_terms_are_zero(op):
    y, x = grid()
    L = L_of(0.3 * x - 0.2 * y + 1.0)
    w = torch.as_tensor(np.random.default_rng(0).uniform(0.05, 1, x.shape))
    assert PT.first_value(L, w) > 1e-3
    assert PT.second_value(L, w, op, 1.0) < 1e-12
    assert PT.second_value(L, w, op, 37.0) < 1e-12
    assert float(PT.d2(L, op).abs().max()) < 1e-12


def test_saddle_laplacian_zero_hessian_not():
    y, x = grid()
    L = L_of(0.01 * (x ** 2 - y ** 2))
    w = torch.ones(x.shape, dtype=torch.float64)
    assert float(PT.d2(L, "laplacian").abs().max()) < 1e-12
    assert PT.second_value(L, w, "laplacian", 1.0) < 1e-12
    hv = PT.d2(L, "hessian")
    # L_xx = 0.02 n, L_yy = −0.02 n, L_xy = 0: ‖H‖² = 2·0.02²·‖n‖²
    assert torch.allclose(hv.pow(2).sum(0), torch.full_like(hv[0], 2 * 0.02 ** 2), atol=1e-12)
    assert PT.second_value(L, w, "hessian", 1.0) > 1e-3


def test_terms_through_the_problem_objective():
    """The same tests through TermProblem: x = (a, 0) on a ramp gives S_second 0; on the saddle laplacian 0, hessian > 0."""
    lI, n, w, reg, el = case()
    H, W = w.shape
    n = np.broadcast_to(N0[:, None, None], (3, H, W)).copy()
    y, x = grid(H, W)
    for a, zero in ((0.3 * x - 0.2 * y, {"hessian": True, "laplacian": True}), (0.01 * (x ** 2 - y ** 2), {"hessian": False, "laplacian": True})):
        X = torch.as_tensor(np.stack([a, np.zeros_like(a)]))
        for op in ("hessian", "laplacian"):
            P = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=op, k=1.0)
            s2 = P.objective(X, P.warm_c())["S_second"]
            assert (s2 < 1e-12) if zero[op] else (s2 > 1e-4), (op, s2)


# ---- the first-derivative variant is configuration 3's iteration ----
def test_first_variant_equals_pd_param_iterates_exactly():
    lI, n, w, reg, el = case(3)
    P = PP.ParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, kind="an_bg")
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant="first")
    assert T.normK2 == P.normK2 and T.L_f == P.L_f
    assert PT.steps(T, 0.25) == PP.steps(P, 0.25)
    tau, sigma, lo, hi = PP.steps(P, 0.25)
    sp = PP.init_state(P)
    st = T.init4()
    for _ in range(60):
        sp = P.step(*sp, tau, sigma, lo, hi)
        st = T.step4(*st, tau, sigma, lo, hi)
    for a, b in zip(sp[:5], st[:5]):
        assert torch.equal(a, b)
    g1, g2 = P.gap_tight(*sp), T.gap_tight4(*st)
    assert g1["G"] == g2["G"] and g1["NP"] == g2["NP"]
    assert P.objective(sp[0], sp[1])["total"] == T.objective(st[0], st[1])["total"]


# ---- operators ----
@pytest.mark.parametrize("op", ["hessian", "laplacian"])
def test_adjoint(op):
    g = torch.Generator().manual_seed(1)
    C, H, W = 3, 11, 13
    l = torch.randn((C, H, W), generator=g, dtype=torch.float64)
    m = 9 if op == "hessian" else 3
    u = torch.randn((m, H - 2, W - 2), generator=g, dtype=torch.float64)
    assert abs(float((PT.d2(l, op) * u).sum() - (l * PT.d2t(u, op, C, H, W)).sum())) < 1e-10
    lI, n, w, reg, el = case(4)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=op, k=1.7)
    x = torch.randn((2, T.H, T.W), generator=g, dtype=torch.float64)
    u = torch.randn((m, T.H - 2, T.W - 2), generator=g, dtype=torch.float64)
    assert abs(float((T.K4(x) * u).sum() - (x * T.K4T(u)).sum())) < 1e-10


@pytest.mark.parametrize("op", ["hessian", "laplacian"])
def test_norm_bound_by_power_iteration(op):
    C, H, W = 1, 64, 64
    v = torch.randn((C, H, W), dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    for _ in range(400):
        v = PT.d2t(PT.d2(v, op), op, C, H, W)
        lam = float(v.norm())
        v = v / lam
    assert lam <= PT.D2_NORM2 + 1e-9
    assert lam > 0.95 * PT.D2_NORM2          # the bound is nearly tight


def test_problem_norm_bound_covers_all_blocks():
    lI, n, w, reg, el = case(5)
    for var in ("hessian", "laplacian", "mix"):
        T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=2.3)
        x = torch.randn((2, T.H, T.W), dtype=torch.float64, generator=torch.Generator().manual_seed(3))
        ct = torch.zeros((T.R, 3), dtype=torch.float64)
        for _ in range(300):
            zx, zy = T.K1(x)
            v2 = T.K2(x, ct)
            z4 = T.K4(x)
            gx2, gc = T.K2T(v2)
            gx = (T.K1T(zx, zy) if T.gamma > 0 else 0) + gx2 + T.K4T(z4)
            nrm = math.sqrt(float(gx.pow(2).sum() + gc.pow(2).sum()))
            x, ct = gx / nrm, gc / nrm
        assert nrm <= T.normK2 + 1e-9, (var, nrm, T.normK2)


# ---- the scale ----
@pytest.mark.parametrize("op", ["hessian", "laplacian"])
def test_scale_k_hits_the_target(op):
    rng = np.random.default_rng(6)
    H, W = 20, 23
    a = rng.normal(0, 0.2, (H, W)).cumsum(0).cumsum(1) * 0.05
    L = torch.as_tensor(np.stack([a, 0.5 * a, -a]))
    w = torch.as_tensor(rng.uniform(0.05, 1, (H, W)))
    r = PT.scale_k(L, w, op)
    assert r["k"] > 0
    assert abs(r["second_value"] - r["first_value"]) <= 1e-9 * r["first_value"]


def test_mix_value_equals_first_at_the_reference():
    lI, n, w, reg, el = case(7)
    rng = np.random.default_rng(7)
    x = torch.as_tensor(rng.normal(0, 0.3, (2,) + w.shape))
    Tf = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant="first")
    L = Tf.Lmap(x)
    k = PT.scale_k(L, torch.as_tensor(w), "hessian")["k"]
    Tm = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant="mix", k=k)
    Th = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant="hessian", k=k)
    sf = Tf.objective(x, Tf.warm_c())["S"]
    assert abs(Tm.objective(x, Tm.warm_c())["S"] - sf) <= 1e-9 * sf
    assert abs(Th.objective(x, Th.warm_c())["S"] - sf) <= 1e-9 * sf


# ---- the solver ----
@pytest.mark.parametrize("var", ["hessian", "laplacian", "mix"])
def test_gap_certificate_falls(var):
    lI, n, w, reg, el = case(8)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.0)
    # The second-derivative variants converge much more slowly than "first" (‖K‖² 132 against 20 here, and an affine
    # null space of the term): relative gap at 38k on this case: first 6e-4, mix 0.066, hessian 0.46, laplacian 0.48.
    r = PT.solve_ref(T, s=0.25, tol=1e-9, cap=10000, check_every=500)
    gaps = [h["rel"] for h in r["hist"]]
    assert all(g >= -1e-9 for g in gaps)                  # a valid certificate is non-negative
    assert gaps[-1] < 0.35 * gaps[0]
    assert gaps[-1] <= 1.1 * min(gaps)                     # primal–dual gaps wobble; no sustained rise


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("var", ["hessian", "laplacian", "mix"])
def test_padded_step_equals_reference(var):
    lI, n, w, reg, el = case(9)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.3, device="cuda")
    tau, sigma, lo, hi = PT.steps(T, 0.25)
    st = T.init4()
    data, pad, crop = PT.padded_terms(T, tau, sigma, lo, hi)
    sp = pad(*st)
    for _ in range(40):
        st = T.step4(*st, tau, sigma, lo, hi)
        sp = PT._step_terms(*sp, *data, op=T.op)
    for a, b in zip(st, crop(*sp)):
        assert float((a - b).abs().max()) < 1e-10


@cuda
@pytest.mark.parametrize("var", ["hessian", "laplacian", "mix"])
def test_compiled_solve_matches_reference(var):
    """solve_fast (float32, padded, compiled) against the float64 reference iteration at the same cap."""
    lI, n, w, reg, el = case(10, H=30, W=41)
    args = (lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6)
    Pf = PT.TermProblem(*args, variant=var, k=1.3, device="cuda", dtype=torch.float32)
    Pg = PT.TermProblem(*args, variant=var, k=1.3, device="cuda")
    r = PT.solve_fast(Pf, Pg, s=0.25, tol=1e-12, cap=2000, check_every=1000)
    ref = PT.solve_ref(Pg, s=0.25, tol=1e-12, cap=2000, check_every=1000)
    assert r["it"] == ref["it"] == 2000
    assert float((r["x"] - ref["x"]).abs().max()) < 1e-3
    o1, o2 = Pg.objective(r["x"], r["ct"])["total"], Pg.objective(ref["x"], ref["ct"])["total"]
    assert abs(o1 - o2) <= 1e-4 * abs(o2)


# ---- convergence remedies (registered 2026-12-12, before Stage 2) ----
def _KtSK(T, pc, x, ct):
    ab = PT.active_blocks(T)
    v2 = pc["s2"] * T.K2(x, ct)
    gx, gc = T.K2T(v2)
    if ab["k1"]:
        zx, zy = T.K1(x)
        gx = gx + T.K1T(pc["s1x"] * zx, pc["s1y"] * zy)
    if ab["k4"]:
        gx = gx + T.K4T(pc["s4"] * T.K4(x))
    return gx, gc


@pytest.mark.parametrize("var", ["first", "hessian", "laplacian", "mix"])
@pytest.mark.parametrize("s", [0.25, 1.0])
def test_pc_steps_satisfy_condat_vu(var, s):
    """KᵀΣK ⪯ T⁻¹ − (L_f / 2)·I: the largest eigenvalue of D^{-1/2} KᵀΣK D^{-1/2}, D = T⁻¹ − L_f/2, is ≤ 1."""
    lI, n, w, reg, el = case(11)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.9)
    pc = PT.pc_steps(T, s)
    Dx = 1 / pc["tx"] - T.L_f / 2
    Dc = 1 / pc["tc"]
    assert bool((Dx > 0).all())
    g = torch.Generator().manual_seed(0)
    x = torch.randn((2, T.H, T.W), generator=g, dtype=torch.float64)
    ct = torch.randn((T.R, T.C), generator=g, dtype=torch.float64)
    for _ in range(300):
        nrm = math.sqrt(float(x.pow(2).sum() + ct.pow(2).sum()))
        x, ct = x / nrm, ct / nrm
        gx, gc = _KtSK(T, pc, x / Dx.sqrt(), ct / Dc.sqrt())
        x, ct = gx / Dx.sqrt(), gc / Dc.sqrt()
        lam = math.sqrt(float(x.pow(2).sum() + ct.pow(2).sum()))
    assert lam <= 1.0 + 1e-9, lam


def test_power_norm_below_bound_and_close():
    lI, n, w, reg, el = case(12, H=40, W=50)
    for var in ("hessian", "laplacian", "mix"):
        T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.4)
        est = PT.power_norm2(T, 300)
        assert est <= T.normK2 + 1e-9
        assert est > 0.5 * T.normK2


@pytest.mark.parametrize("var", ["hessian", "laplacian", "mix"])
def test_pc_solve_gap_falls(var):
    lI, n, w, reg, el = case(8)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.0)
    pc = PT.pc_steps(T, 1.0)
    lo, hi = -T.lam * T.q, T.lam * (1 - T.q)
    st = T.init4()
    gaps = []
    for it in range(1, 6001):
        st = PT.step4_pc(T, *st, pc, lo, hi)
        if it % 500 == 0:
            gaps.append(T.gap_tight4(*st)["rel"])
    assert all(g >= -1e-9 for g in gaps)
    assert gaps[-1] < 0.35 * gaps[0]


@cuda
@pytest.mark.parametrize("var", ["first", "hessian", "laplacian", "mix"])
def test_padded_pc_step_equals_reference(var):
    lI, n, w, reg, el = case(13)
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant=var, k=1.3, device="cuda")
    tau, sigma, lo, hi = PT.steps(T, 0.25)
    pc = PT.pc_steps(T, 1.0)
    data, pad, crop = PT.padded_any(T, tau, sigma, lo, hi)
    Hp, Wp = data[0].shape[1:]
    pcd = PT.pad_pc(T, pc, Hp, Wp)
    st = T.init4()
    sp = pad(*st)
    for _ in range(40):
        st = PT.step4_pc(T, *st, pc, lo, hi)
        sp = PT._step_pc(*sp, *data, *pcd, op=T.op)
    for a, b in zip(st[:5], crop(*sp)[:5]):
        assert float((a - b).abs().max()) < 1e-10
    if T.op:
        assert float((st[5] - crop(*sp)[5]).abs().max()) < 1e-10


@cuda
def test_first_variant_constant_steps_equal_plain_iteration():
    """solve_conv's first-variant "bound" path (the pc step with constant τ, σ) is pd_param's iteration."""
    lI, n, w, reg, el = case(14)
    P = PP.ParamProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, kind="an_bg", device="cuda")
    T = PT.TermProblem(lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6, variant="first", device="cuda")
    tau, sigma, lo, hi = PP.steps(P, 0.25)
    cst = dict(tx=torch.full((2, T.H, T.W), tau, dtype=torch.float64, device="cuda"), tc=torch.full((T.R, T.C), tau, dtype=torch.float64, device="cuda"),
               s1x=torch.full((T.H, T.W - 1), sigma, dtype=torch.float64, device="cuda"), s1y=torch.full((T.H - 1, T.W), sigma, dtype=torch.float64, device="cuda"),
               s2=torch.full((T.N, T.C), sigma, dtype=torch.float64, device="cuda"), s4=torch.full((T.H - 2, T.W - 2), sigma, dtype=torch.float64, device="cuda"))
    data, pad, crop = PT.padded_any(T, tau, sigma, lo, hi)
    Hp, Wp = data[0].shape[1:]
    pcd = PT.pad_pc(T, cst, Hp, Wp)
    sp = pad(*(T.init4()[:5] + (None,)))
    st = PP.init_state(P)
    for _ in range(40):
        st = P.step(*st, tau, sigma, lo, hi)
        sp = PT._step_pc(*sp, *data, *pcd, op=None)
    for a, b in zip(st[:5], crop(*sp)[:5]):
        assert float((a - b).abs().max()) < 1e-10


@cuda
def test_continuation_never_passes_the_cap():
    """cont_factor continues to cont_factor · it_tol, but never past cap (amir_adnan_096's mix solve ran to 240k)."""
    lI, n, w, reg, el = case(15, H=24, W=31)
    args = (lI, n, w, reg, el, 0.95, 1.0, 1e-4, 1e-6)
    Pf = PT.TermProblem(*args, variant="mix", k=1.0, device="cuda", dtype=torch.float32)
    Pg = PT.TermProblem(*args, variant="mix", k=1.0, device="cuda")
    r = PT.solve_conv(Pf, Pg, mode="bound", tol=1e9, cap=3000, check_every=1000, stop=False, cont_factor=2)
    assert r["it_tol"] == 1000 and r["it"] == 2000
    r = PT.solve_conv(Pf, Pg, mode="bound", tol=1e9, cap=1500, check_every=1000, stop=False, cont_factor=2)
    assert r["it_tol"] == 1000 and r["it"] == 1500
