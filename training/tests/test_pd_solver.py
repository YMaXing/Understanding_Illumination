"""Phase 7c B1: the joint (a, c) primal–dual solver on small synthetic problems (float64, uncompiled)."""

import numpy as np
import pytest
import torch

from training import pd_solver as PD

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def problem(q, lam, delta, eta=1e-6, seed=0, H=12, W=15):
    rng = np.random.default_rng(seed)
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 6) * 3 + (np.arange(W)[None] // 5)
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.1
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return PD.Problem(lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, q, lam, delta, eta)


@pytest.mark.parametrize("q,lam,delta", [(0.95, 10.0, 1e-2), (0.95, 0.3, 1e-2), (0.5, 10.0, 1e-1)])
def test_solver_reaches_saddle_point(q, lam, delta):
    P = problem(q, lam, delta)
    r = PD.solve(P, s=1.0, tol=1e-7, cap=60000, check_every=500, gap_kind="box")
    assert r["converged"]
    co = PD.c_optimality(P, r["a"], r["c"])
    assert co["n_violating"] == 0
    sg = PD.stopgrad_objective(P, r["a"])
    assert abs(P.objective(r["a"], r["ct"])["NP"] / P.N - sg["total"]) <= 1e-4 * abs(sg["total"])


def test_tight_gap_is_below_box_gap_and_nonnegative():
    P = problem(0.95, 0.3, 1e-2)
    r = PD.solve(P, s=1.0, tol=0, cap=2000, check_every=1000, gap_kind="box")
    y = r["y"]
    gb = P.gap(r["a"], r["ct"], *y)
    gt = P.gap_tight(r["a"], r["ct"], *y)
    assert -1e-9 <= gt["G"] <= gb["G"] + 1e-9


def test_repaired_dual_sums_to_zero_and_stays_in_box():
    P = problem(0.95, 0.3, 1e-2)
    y2 = (torch.rand((P.N, P.C), dtype=torch.float64, device="cuda") * 0.3) - 0.285
    yr = P.repair_y2(y2)
    s = torch.zeros((P.R, P.C), dtype=torch.float64, device="cuda").index_add_(0, P.lab, yr)
    assert float(s.abs().max()) < 1e-9
    assert float(yr.min()) >= -P.lam * P.q - 1e-12 and float(yr.max()) <= P.lam * (1 - P.q) + 1e-12
