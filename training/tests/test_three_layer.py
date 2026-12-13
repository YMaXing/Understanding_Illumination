"""Three-layer prototype (training/three_layer.py), CPU only: parity with the existing solver when M is empty, synthetic
recovery of S, R and L, and S ≥ 0 / S = 0 outside M.

Tolerances (stated before the tests were run):
  - parity: bit-equal x and c against pd_fast.solve's an_bg path (same operations, same order), one round, S ≡ 0.
  - synthetic (I = R·L + S + N(0, 5²), raw units, λ_S = 3σ = 15; R, L compared up to one global per-channel offset,
    the model's gauge):
      S: relative L1 error ≤ 15 % per channel (λ_S and the anchor's noise quantile bias S low by ≈ 7 %), peak within
         10 %, zero outside M exactly, non-zero at ≤ 1 % of M's pixels farther than 4 blob σ from the blob;
      R: per region, median |error| < 0.02 and 99th percentile < 0.1 (blob pixels included);
      L: median |error| < 0.02, 99th percentile < 0.1 (tests/test_pd_fast._recovers' rule);
      the ablation without S (K = 1) must fail the R rule in the blob's region (the test has power).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from training import pd_fast as PF
from training import pd_param as PP
from training import three_layer as TL

Q, LAM, DELTA, ETA, S_STEP = 0.95, 1.0, 1e-4, 1e-6, 0.25         # arm d's (phase7l_runs, pipeline_study.solve_image)
KW = dict(q=Q, lam=LAM, delta=DELTA, eta=ETA, s=S_STEP, device="cpu", compile_step=False)


# ---------------------------------------------------------------- unit pieces
def test_label_components_min_size_dilation_and_classes():
    lab = np.zeros((40, 40), np.uint8)
    lab[5:20, 5:20] = 18           # glass, 225 px: kept
    lab[5:20, 20:30] = 22          # metal touching it, 150 px: dropped (< 200)
    lab[25:40, 25:40] = 22         # metal, 225 px: kept
    lab[0:3, 30:33] = 23           # mirror, 9 px: dropped
    c = TL.label_components(lab, dilate=0)
    assert set(np.unique(c)) == {0, 1, 2}
    assert (c[5:20, 5:20] == 1).all() and (c[25:40, 25:40] == 2).all() and (c[5:20, 20:30] == 0).all()
    d = TL.label_components(lab)
    assert (d[c > 0] == c[c > 0]).all()                       # own pixels never change
    assert d[4, 10] == 1 and d[3, 10] == 1 and d[2, 10] == 0   # grown by 2 px, not 3
    # user-assisted: segments as classes, touching segments stay separate surfaces
    sam = np.zeros((30, 30), np.int32)
    sam[:, :15], sam[:, 15:] = 7, 9
    u = TL.label_components(sam, classes=(7, 9))
    assert len(np.unique(u[u > 0])) == 2


def test_link_groups_threshold():
    reg = np.zeros((10, 20), np.int64)
    reg[:, :10], reg[:, 10:] = 3, 8
    comp = np.zeros_like(reg)
    comp[:, :10] = 1                 # region 3 fully inside
    comp[:7, 10:] = 2                # region 8: 70 % inside component 2 → linked
    g, assign, gc = TL.link_groups(reg, comp)
    assert assign == {3: 1, 8: 2} and set(gc.values()) == {1, 2}
    comp[6, 10:] = 0                 # 60 %: not linked
    g, assign, gc = TL.link_groups(reg, comp)
    assert assign == {3: 1} and (g[:, 10:] == 8).all()
    # two regions in one component share one group label
    reg[:5, :10] = 4
    g, assign, gc = TL.link_groups(reg, comp)
    assert g[0, 0] == g[9, 0] and assign[3] == assign[4] == 1


def test_group_eligible_keeps_low_S_half():
    groups = np.full((4, 5), 9, np.int64)
    el = np.ones((4, 5), bool)
    S = np.zeros((4, 5, 3))
    S[0, :3] = 10.0                                            # 3 of 20 pixels with S > 0: median 0 → those 3 dropped
    e = TL.group_eligible(el, groups, {9: 1}, S)
    assert e.sum() == 17 and not e[0, :3].any()
    S = np.arange(60, dtype=float).reshape(4, 5, 3)            # all distinct: the top half (above the median) dropped
    e = TL.group_eligible(el, groups, {9: 1}, S)
    assert e.sum() == 10
    assert TL.group_eligible(el, groups, {}, S).all()          # unlinked regions untouched


@pytest.mark.parametrize("seed", range(5))
def test_s_update_nonnegative_and_zero_outside_M(seed):
    rng = np.random.default_rng(seed)
    H, W = 23, 31
    I = np.exp(rng.uniform(0, 10, (H, W, 3)))
    logL = rng.normal(0, 1, (H, W, 3))
    Rh = rng.normal(0, 1, (H, W, 3))
    has = rng.uniform(size=(H, W)) > 0.2
    M = rng.uniform(size=(H, W)) > 0.5
    S = TL.s_update(I, logL, Rh, has, M, lam_S=rng.uniform(0, 50))
    assert (S >= 0).all()
    assert (S[~M] == 0).all() and (S[~has] == 0).all()
    assert (S[M & has] > 0).any()


def test_anchor_map_missing_labels():
    groups = np.array([[1, 2], [5, 7]])
    A, has = TL.anchor_map(groups, np.array([1, 5]), np.array([[0.1, 0.2, 0.3], [1.0, 1.0, 1.0]]))
    assert has.tolist() == [[True, False], [True, False]]
    assert np.allclose(A[0, 0], [0.1, 0.2, 0.3]) and (A[0, 1] == 0).all()


# ---------------------------------------------------------------- parity on a small real crop (M empty)
CROP_STEM = "acharya_mrudula_048"                     # a train image
CROP = (slice(300, 348), slice(400, 464))


def real_crop():
    from training import common as CM
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import pipeline_study as PS
    bdir = PS.PS_BUNDLES / "d_soft_conf.g_none.r_frozen"
    if not (bdir / f"{CROP_STEM}.npz").exists():
        pytest.skip("arm d's bundle is not available")
    li = CM.loss_inputs(str(bdir), CROP_STEM)
    K, IO, cfg = CM.grader_modules()
    img = PS.CANON_IMG / CROP_STEM / "images" / f"{CROP_STEM}.tif"
    lI = IO.load_image(cfg, CROP_STEM, path=img)["lI"]
    y, x = CROP
    return lI[y, x], li["n"][y, x], li["w"][y, x], li["regions"][y, x], li["eligible"][y, x]


def test_parity_with_existing_solver_when_mask_empty(monkeypatch):
    lI, n, w, reg, el = real_crop()
    cap = 3000
    res = TL.decompose(lI, n, w, reg, el, np.zeros(reg.shape, np.int32), lam_S=15.0, cap=cap, **KW)
    assert len(res["rounds"]) == 1 and res["stopped"] == "S change"
    assert (res["S"] == 0).all() and (res["S_next"] == 0).all()
    # the existing solver, as pipeline_study.solve_image calls it (CPU: uncompiled step, no CUDA sync)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(PF, "compiled_bg", lambda: PF._step_bg)
    args = (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
    Pg = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    r = PF.solve("an_bg", Pf, Pg, Pg, reg, s=S_STEP, cap=cap, alt_every=None)
    assert np.array_equal(res["x"], r["x"].numpy())
    assert np.array_equal(res["c"], Pg.c_from_ct(r["ct"]).numpy())
    logL = r["x"][0].numpy()[..., None] * n + r["x"][1].numpy()[..., None] * TL.G3
    assert np.array_equal(res["log_L"], logL) and np.array_equal(res["log_R"], lI - logL)
    assert res["rounds"][0]["it"] == r["it"]


def test_warm_restart_from_own_state_continues():
    """A warm start from a run's final state equals continuing that run (state carried exactly; float32 iterates)."""
    lI, n, w, reg, el = real_crop()
    args = (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
    Pg = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    full = TL.solve_bg(Pf, Pg, s=S_STEP, tol=0.0, cap=2000, compile_step=False)
    half = TL.solve_bg(Pf, Pg, s=S_STEP, tol=0.0, cap=1000, compile_step=False)
    y2f = torch.zeros((Pg.H * Pg.W, 3), dtype=half["y2"].dtype)
    y2f[Pg.idx] = half["y2"]
    warm = dict(x=half["x"], uniq=Pg.uniq.numpy(), c=Pg.c_from_ct(half["ct"]).numpy(), yx=half["yx"], yy=half["yy"], y2_full=y2f)
    cont = TL.solve_bg(Pf, Pg, s=S_STEP, tol=0.0, cap=1000, compile_step=False, warm=warm)
    # c goes through float64 c = ct/√N_r and back: only rounding differences
    assert float((cont["x"] - full["x"]).abs().max()) < 1e-4
    assert abs(cont["gap"]["NP"] - full["gap"]["NP"]) <= 1e-5 * abs(full["gap"]["NP"])


# ---------------------------------------------------------------- synthetic recovery
SIG, LAM_S, BLOB_SIG = 5.0, 15.0, 2.0
BLOB_PEAK = np.array([1500.0, 1200.0, 600.0])


def scene(seed=0, H=40, W=56):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    n0 = np.array([0.62, 0.58, 0.53])
    n0 /= np.linalg.norm(n0)
    n = np.broadcast_to(n0, (H, W, 3)).copy()
    a = 0.5 * np.sin(np.pi * xx / W) + 0.2 * yy / H
    b = 0.3 * xx / W - 0.2
    logL = a[..., None] * n + b[..., None] * TL.G3
    reg = (yy >= H // 2).astype(np.int64) * 2 + (xx >= W // 2).astype(np.int64) + 1
    Rc = {1: [0.5, 0.3, 0.2], 2: [0.2, 0.4, 0.6], 3: [0.7, 0.7, 0.7], 4: [0.3, 0.5, 0.25]}
    R = np.stack([np.array(Rc[int(r)]) for r in reg.ravel()]).reshape(H, W, 3)
    cy, cx = 3 * H // 4, W // 4                                 # inside region 3
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    S = np.exp(-d2 / (2 * BLOB_SIG ** 2))[..., None] * BLOB_PEAK
    comp = np.zeros((H, W), np.int32)
    comp[reg == 3] = 1                                          # region 3 entirely inside component 1 (linked)
    comp[:6, W // 2:] = 2                                       # 30 % of region 2: inside M, not linked
    I = 4000.0 * R * np.exp(logL) + S + rng.normal(0, SIG, (H, W, 3))
    lI = np.log(np.maximum(I, 1.0))
    return dict(lI=lI, n=n, w=np.ones((H, W)), reg=reg, el=np.ones((H, W), bool), comp=comp, R=R, logL=logL, S=S,
                d2=d2, I=I)


def gauge_err(est, true):
    e = est - true
    return e - np.median(e.reshape(-1, 3), 0)


@pytest.fixture(scope="module")
def synth():
    sc = scene()
    res = TL.decompose(sc["lI"], sc["n"], sc["w"], sc["reg"], sc["el"], sc["comp"], lam_S=LAM_S, cap=20000, tol=1e-4, **KW)
    base = TL.decompose(sc["lI"], sc["n"], sc["w"], sc["reg"], sc["el"], sc["comp"], lam_S=LAM_S, cap=20000, tol=1e-4, K=1, **KW)
    return sc, res, base


def test_synthetic_recovers_S(synth):
    sc, res, _ = synth
    S = res["S"]
    M = sc["comp"] > 0
    assert (S >= 0).all() and (S[~M] == 0).all()
    for ch in range(3):
        rel = np.abs(S[..., ch] - sc["S"][..., ch]).sum() / sc["S"][..., ch].sum()
        assert rel <= 0.15, (ch, rel, res["rounds"])
        assert abs(S[..., ch].max() - sc["S"][..., ch].max()) <= 0.10 * sc["S"][..., ch].max()
    far = M & (sc["d2"] > (4 * BLOB_SIG) ** 2)
    assert (S.sum(-1)[far] > 0).mean() <= 0.01


def test_synthetic_recovers_R_and_L(synth):
    sc, res, base = synth
    eR = np.abs(gauge_err(res["log_R"], np.log(sc["R"]))).max(-1)
    eB = np.abs(gauge_err(base["log_R"], np.log(sc["R"]))).max(-1)
    for r in range(1, 5):
        m = sc["reg"] == r
        assert np.median(eR[m]) < 0.02 and np.percentile(eR[m], 99) < 0.1, (r, np.median(eR[m]), np.percentile(eR[m], 99))
    m3 = sc["reg"] == 3
    assert np.percentile(eB[m3], 99) >= 0.1                     # without S the blob stays in R: the test has power
    eL = np.abs(gauge_err(res["log_L"], sc["logL"])).max(-1)
    assert np.median(eL) < 0.02 and np.percentile(eL, 99) < 0.1


def test_synthetic_rounds_and_identity(synth):
    sc, res, _ = synth
    assert 2 <= len(res["rounds"]) <= TL.K_ROUNDS
    assert all(r["warm"] for r in res["rounds"][1:]) and not res["rounds"][0]["warm"]
    Ip = np.maximum(np.exp(sc["lI"]) - res["S"], TL.EPS_I)
    ok = np.exp(sc["lI"]) - res["S"] >= TL.EPS_I
    recon = np.exp(res["log_R"] + res["log_L"]) + res["S"]
    assert np.allclose(recon[ok], np.exp(sc["lI"])[ok], rtol=1e-9)
    assert np.allclose(np.exp(res["log_R"] + res["log_L"]), Ip, rtol=1e-9)
