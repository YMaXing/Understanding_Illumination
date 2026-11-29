"""Phase 7f unit tests (METRICS.md "Phase 7f"): the synthetic texture + gradual albedo + cast shadow scene, the dead zone,
convexity, and the padded compiled step."""

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt

from training import pd_mat as PM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N048 = np.array([0.6233735, 0.586682, 0.5137573])            # the bundle ISD's mean direction (Phase 7c), normalised below
N048 = N048 / np.linalg.norm(N048)


def scene(H=256, W=256, seed=0):
    rng = np.random.default_rng(seed)
    seeds = rng.uniform(0, [W, H], (8, 2))
    yy, xx = np.mgrid[0:H, 0:W]
    reg = ((xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2).argmin(-1)
    logR = rng.uniform(-1.8, -0.4, (8, 3))[reg]
    for r in range(8):                                         # gradual albedo: 0.4 log units across the region
        m = reg == r
        th = rng.uniform(0, 2 * np.pi)
        proj = np.cos(th) * xx + np.sin(th) * yy
        p = proj[m]
        logR[m] += (0.4 * (proj[m] - p.min()) / max(np.ptp(p), 1))[:, None]
    for _ in range(2):                                         # texture: two sinusoids (0.1) + white noise (0.03)
        f = rng.uniform(0.05, 0.3, 2)
        ph = rng.uniform(0, 2 * np.pi, 3)
        logR += 0.1 * np.sin(f[0] * xx[..., None] + f[1] * yy[..., None] + ph)
    logR += rng.normal(0, 0.03, logR.shape)
    hard = ((xx - 90) ** 2 / 50 ** 2 + (yy - 110) ** 2 / 70 ** 2 <= 1) | ((xx > 150) & (xx < 220) & (yy > 40) & (yy < 200) & (xx - 150 < (yy - 40) * 0.6))
    sd = distance_transform_edt(hard) - distance_transform_edt(~hard)
    soft = np.clip(0.5 + sd / 3.0, 0, 1)
    a_true = -1.0 * soft
    lI = logR + a_true[..., None] * N048
    w = np.where(np.abs(sd) <= 2, 0.05, 1.0)
    # samples ~every 4 px along the boundary (inner boundary pixels on a 4 px grid lines), true normal = ∇sd
    gy, gx = np.gradient(sd)
    bd = np.argwhere(sd == 1)                                  # inner boundary pixels (edt gives ±1 next to the boundary)
    bd = bd[(bd[:, 0] % 4 == 0) | (bd[:, 1] % 4 == 0)][::2]
    nn = np.stack([gx[bd[:, 0], bd[:, 1]], gy[bd[:, 0], bd[:, 1]]], 1)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True).clip(1e-9)
    samples = dict(cy=bd[:, 0].astype(float), cx=bd[:, 1].astype(float), ny=nn[:, 1], nx=nn[:, 0], omega=np.ones(len(bd)))
    return dict(lI=lI, logR=logR, reg=reg, w=w, sd=sd, samples=samples)


def side_diff(P, logR):
    t = torch.as_tensor(np.ascontiguousarray(logR.transpose(2, 0, 1)), dtype=torch.float64, device="cuda")
    d = PM.Kc(PM.flatz(t), P.ip, P.wp, P.im, P.wm)
    return float(torch.median(torch.sqrt((d ** 2).mean(1))))


def test_layer1_alone_removes_shadows_keeps_texture():
    sc = scene()
    el = np.ones(sc["reg"].shape, bool)
    n = np.broadcast_to(N048, sc["lI"].shape)
    P = PM.MatProblem(sc["lI"].transpose(2, 0, 1), n.transpose(2, 0, 1), sc["w"], el, sc["reg"], sc["samples"], 3.0, 0.0)
    r = PM.solve(P, s=0.25, tol=1e-3, cap=30000)
    L = PM.Lmap(r["x"], P.n, P.g).cpu().numpy().transpose(1, 2, 0)
    R = sc["lI"] - L
    before, after = side_diff(P, sc["lI"]), side_diff(P, R)
    assert after < 0.1 * before, (before, after)
    far = np.abs(sc["sd"]) > 6
    rec, tru = R.mean(-1), sc["logR"].mean(-1)
    cs = []
    for k in range(8):
        m = far & (sc["reg"] == k)
        if m.sum() > 200:
            cs.append(np.corrcoef(rec[m] - rec[m].mean(), tru[m] - tru[m].mean())[0, 1])
    assert min(cs) >= 0.9, cs


def test_dead_zone_value_and_prox():
    q, eps = 0.95, 0.3
    rho = lambda u: q * np.maximum(u - eps, 0) + (1 - q) * np.maximum(-u - eps, 0)
    u = np.linspace(-eps, eps, 101)
    assert np.all(rho(u) == 0)
    # prox of σ g*, g*(y) = y·b + ε|y| on [−βq, β(1−q)], vs brute force
    beta, sigma, b = 2.0, 0.7, 0.4
    lo, hi = -beta * q, beta * (1 - q)
    ys = np.linspace(lo, hi, 200001)
    for v in np.linspace(-3, 3, 25):
        brute = ys[np.argmin(sigma * (ys * b + eps * np.abs(ys)) + 0.5 * (ys - v) ** 2)]
        va = v - sigma * b
        ours = np.clip(np.sign(va) * max(abs(va) - sigma * eps, 0), lo, hi)
        assert abs(brute - ours) < 1e-4


def test_layer2_ignores_deviations_within_eps():
    rng = np.random.default_rng(1)
    H, W = 48, 48
    reg = (np.arange(H)[:, None] // 24) * 2 + (np.arange(W)[None] // 24)
    base = rng.uniform(-1.5, -0.5, (4, 3))[reg]
    lI = base + rng.uniform(-0.25, 0.25, (H, W, 3)) * 0.4             # block means within ±0.1 of the region level
    n = np.broadcast_to(N048, lI.shape)
    P = PM.MatProblem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), np.ones((H, W)), np.ones((H, W), bool), reg,
                      dict(cy=[], cx=[], ny=[], nx=[], omega=[]), 0.0, 1.0, eps_dz=0.3)
    r = PM.solve(P, s=0.25, tol=1e-6, cap=5000, fast=False)
    assert P.parts(r["x"], r["ct"])["A"] == 0.0
    assert float(PM.Lmap(r["x"], P.n, P.g).abs().max()) < 1e-6


def _small(seed=0, lam_a=1.0):
    rng = np.random.default_rng(seed)
    H, W = 32, 40
    n = rng.normal(N048, 0.03, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 16) * 3 + (np.arange(W)[None] // 14)
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.1
    w = np.ones((H, W)); w[:, 19:21] = 0.05
    cy = np.arange(4, H - 4, 4).astype(float)
    samples = dict(cy=cy, cx=np.full_like(cy, 19.5), ny=np.zeros_like(cy), nx=np.ones_like(cy), omega=rng.uniform(0.2, 1, len(cy)))
    return PM.MatProblem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, rng.uniform(size=(H, W)) > 0.1, reg, samples, 3.0, lam_a, 0.3)


def test_midpoint_convexity():
    P = _small()
    for s in range(20):
        g = torch.Generator(device="cuda").manual_seed(s)
        x1, x2 = (torch.randn((2, P.H, P.W), generator=g, dtype=torch.float64, device="cuda") for _ in range(2))
        c1, c2 = (torch.randn((P.R, 3), generator=g, dtype=torch.float64, device="cuda") for _ in range(2))
        f = lambda x, c: P.parts(x, c)["total"]
        assert f((x1 + x2) / 2, (c1 + c2) / 2) <= 0.5 * (f(x1, c1) + f(x2, c2)) + 1e-12


def test_padded_step_equals_eager_and_gap_closes():
    P = _small()
    tau, sigma = P.steps(0.25)
    st = P.init()
    data, pad, crop = PM.padded(P, torch.float64)
    sp = pad(*st)
    sc = P.sc(tau, sigma)
    for _ in range(200):
        st = PM._step(*st, *P.data(), sc)
        sp = PM._step(*sp, *data, sc)
    assert max(float((a - b).abs().max()) for a, b in zip(st, crop(*sp))) < 1e-10
    r = PM.solve(P, s=0.25, tol=1e-5, cap=200000, fast=False, check_every=2000)
    assert r["converged"] and r["gap"]["G"] >= -1e-6 * abs(r["gap"]["NP"])
