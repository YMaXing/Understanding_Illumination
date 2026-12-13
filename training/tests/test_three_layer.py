"""Three-layer prototype (training/three_layer.py), CPU only, as amended (DECISIONS.md, amendment 2): parity with the
existing solver when M is empty (every round-1 option), synthetic recovery of S, R and L for round-1 options A and B,
S ≥ 0 / S = 0 outside M.

Tolerances (as registered on 2026-12-13, unchanged by amendment 2):
  - parity: bit-equal x and c against pd_fast.solve's an_bg path, one round, S ≡ 0.
  - synthetic (I = R·L + S + N(0, 5²), raw units, λ_S = 3σ = 15; R, L compared up to one global per-channel offset):
      S: relative L1 error ≤ 15 % per channel, peak within 10 %, zero outside M exactly, non-zero at ≤ 1 % of M's
         pixels farther than 4 blob σ from the blob;
      R: per region, median |error| < 0.02 and 99th percentile < 0.1;
      L: median |error| < 0.02, 99th percentile < 0.1.
Amendment 2 scene (no smooth illumination gradient, a known limit of arm d): flat L with a cast shadow band (log L
−0.7·n) crossing the masked surface on edges the weight relaxes (w 0.05), and the coloured S blob off the shadow.
  - precondition: arm d alone (M empty, no S) meets the R and L rules;
  - power: arm d alone (M empty) with the blob fails the L rule (the blob goes into L);
  - shadow (new): on M ∩ shadow, S non-zero at ≤ 1 % of pixels and Σ S there ≤ 1 % of the true Σ S; the recovered
    L step across the shadow edge inside M within 0.02 of the true step per channel.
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
    sam = np.zeros((30, 30), np.int32)                         # user-assisted: segments as classes, kept apart
    sam[:, :15], sam[:, 15:] = 7, 9
    u = TL.label_components(sam, classes=(7, 9))
    assert len(np.unique(u[u > 0])) == 2


def test_link_groups_threshold():
    reg = np.zeros((10, 20), np.int64)
    reg[:, :10], reg[:, 10:] = 3, 8
    comp = np.zeros_like(reg)
    comp[:, :10] = 1
    comp[:7, 10:] = 2                # 70 %: linked
    g, assign, gc = TL.link_groups(reg, comp)
    assert assign == {3: 1, 8: 2} and set(gc.values()) == {1, 2}
    comp[6, 10:] = 0                 # 60 %: not linked
    g, assign, gc = TL.link_groups(reg, comp)
    assert assign == {3: 1} and (g[:, 10:] == 8).all()
    reg[:5, :10] = 4                 # two regions in one component share one group label
    g, assign, gc = TL.link_groups(reg, comp)
    assert g[0, 0] == g[9, 0] and assign[3] == assign[4] == 1


def test_group_eligible_keeps_low_S_half():
    groups = np.full((4, 5), 9, np.int64)
    el = np.ones((4, 5), bool)
    S = np.zeros((4, 5, 3))
    S[0, :3] = 10.0
    e = TL.group_eligible(el, groups, {9: 1}, S)
    assert e.sum() == 17 and not e[0, :3].any()
    S = np.arange(60, dtype=float).reshape(4, 5, 3)
    assert TL.group_eligible(el, groups, {9: 1}, S).sum() == 10
    assert TL.group_eligible(el, groups, {}, S).all()


def test_body_anchor_is_median_of_small_S_pixels():
    rng = np.random.default_rng(0)
    lIp = rng.normal(0, 1, (6, 8, 3))
    logL = rng.normal(0, 0.1, (6, 8, 3))
    groups = np.full((6, 8), 5, np.int64)
    groups[:, 6:] = 2
    el = np.ones((6, 8), bool)
    S = np.zeros((6, 8, 3))
    S[0, :4] = 3.0
    cb = TL.body_anchor(lIp, logL, el, groups, {5: 1}, S)
    m = (groups == 5) & ~((np.arange(6)[:, None] == 0) & (np.arange(8)[None] < 4))
    assert set(cb) == {5} and np.allclose(cb[5], np.median((lIp - logL)[m], 0))
    assert np.allclose(TL.body_anchor(lIp, logL, el, groups, {5: 1}, None)[5], np.median((lIp - logL)[groups == 5], 0))


@pytest.mark.parametrize("seed", range(5))
def test_s_update_nonnegative_and_zero_outside_M(seed):
    rng = np.random.default_rng(seed)
    H, W = 23, 31
    I = np.exp(rng.uniform(0, 10, (H, W, 3)))
    has = rng.uniform(size=(H, W)) > 0.2
    M = rng.uniform(size=(H, W)) > 0.5
    S = TL.s_update(I, rng.normal(0, 1, (H, W, 3)), rng.normal(0, 1, (H, W, 3)), has, M, lam_S=rng.uniform(0, 50))
    assert (S >= 0).all() and (S[~M] == 0).all() and (S[~has] == 0).all() and (S[M & has] > 0).any()


def test_anchor_map_missing_labels():
    groups = np.array([[1, 2], [5, 7]])
    A, has = TL.anchor_map(groups, np.array([1, 5]), np.array([[0.1, 0.2, 0.3], [1.0, 1.0, 1.0]]))
    assert has.tolist() == [[True, False], [True, False]]
    assert np.allclose(A[0, 0], [0.1, 0.2, 0.3]) and (A[0, 1] == 0).all()


def small_case(seed=0, H=14, W=17):
    rng = np.random.default_rng(seed)
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 5) * 4 + (np.arange(W)[None] // 5) + 1
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.05
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA)


def test_qproblem_without_body_is_the_parent():
    args = small_case()
    P = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    Qp = TL.QParamProblem(*args, kind="an_bg", device="cpu")
    x = torch.randn((2, P.H, P.W), dtype=torch.float64) * 0.3
    ct = P.warm_c()
    assert torch.equal(Qp.warm_c(), ct)
    assert abs(Qp.objective(x, ct)["NP"] - P.objective(x, ct)["NP"]) <= 1e-12 * abs(P.objective(x, ct)["NP"])
    y2 = torch.rand((P.N, 3), dtype=torch.float64) - 0.5
    assert torch.allclose(Qp.repair_y2(y2), P.repair_y2(y2), atol=1e-14)


def test_qproblem_body_regions_pinball_and_step():
    args = small_case(1)
    Qp = TL.QParamProblem(*args, body_labels=(1, 6), kind="an_bg", device="cpu")
    x = torch.randn((2, Qp.H, Qp.W), dtype=torch.float64) * 0.3
    ct = Qp.warm_c()
    v = Qp.K2(x, ct)
    u = (Qp.b - v).numpy()
    qv = np.where(np.isin(Qp.uniq.numpy()[Qp.lab.numpy()], [1, 6]), 0.5, Q)[:, None]
    assert np.isclose(float(Qp.pinball_sum(v)), np.where(u >= 0, qv * u, (qv - 1) * u).sum(), rtol=1e-12)
    c = Qp.c_from_ct(ct).numpy()                               # warm start: region order statistic at each region's q
    b = Qp.b.numpy()
    for r, lab in enumerate(Qp.uniq.numpy()):
        vals = np.sort(b[Qp.lab.numpy() == r], 0)
        k = int(np.ceil((0.5 if lab in (1, 6) else Q) * len(vals) - 1e-9)) - 1
        assert np.allclose(c[r], vals[max(k, 0)])
    # the per-entry box step with constant bounds equals _step_bg
    P = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    tau, sigma, lo, hi = PP.steps(P, S_STEP)
    st = PP.init_state(P)[:5]
    data, pad, crop = PF.padded_bg(P, tau, sigma, lo, hi)
    data_inf, _, _ = PF.padded_bg(P, tau, sigma, -np.inf, np.inf)
    Np = data[2].shape[0]
    lo_p, hi_p = torch.full((Np, 1), lo, dtype=torch.float64), torch.full((Np, 1), hi, dtype=torch.float64)
    a, b_ = pad(*st), pad(*st)
    for _ in range(40):
        a = PF._step_bg(*a, *data)
        b_ = TL._step_bg_q(*b_, *data_inf, lo_p, hi_p)
    assert all(torch.equal(p, q) for p, q in zip(a, b_))


def test_stiffen_links_only_unrelaxed_links_inside_M():
    args = small_case(2)
    P = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    wx0, wy0, W0, ax0 = P.wx.clone(), P.wy.clone(), P.Wsum, P.ax.clone()
    M = np.zeros((P.H, P.W), bool)
    M[3:10, 2:12] = True
    nch = TL.stiffen_links(P, M)
    Mt = torch.as_tensor(M)
    inx = Mt[:, 1:] & Mt[:, :-1]
    sel = inx & (wx0 >= 0.5)
    assert nch > 0 and P.Wsum == W0
    assert torch.allclose(P.wx[sel], 10 * wx0[sel]) and torch.equal(P.wx[~sel], wx0[~sel])
    assert torch.equal(P.wx[inx & (wx0 < 0.5)], wx0[inx & (wx0 < 0.5)])
    assert torch.allclose(P.ax, P.N * P.wx / W0) and not torch.equal(P.ax, ax0)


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


@pytest.fixture(scope="module")
def existing_on_crop():
    lI, n, w, reg, el = real_crop()
    mp = pytest.MonkeyPatch()
    mp.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    mp.setattr(PF, "compiled_bg", lambda: PF._step_bg)
    args = (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
    Pg = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    r = PF.solve("an_bg", Pf, Pg, Pg, reg, s=S_STEP, cap=3000, alt_every=None)
    mp.undo()
    return (lI, n, w, reg, el), r, Pg


@pytest.mark.parametrize("round1", TL.ROUND1)
def test_parity_with_existing_solver_when_mask_empty(existing_on_crop, round1):
    (lI, n, w, reg, el), r, Pg = existing_on_crop
    res = TL.decompose(lI, n, w, reg, el, np.zeros(reg.shape, np.int32), lam_S=15.0, cap=3000, round1=round1, **KW)
    assert len(res["rounds"]) == 1 and res["stopped"] == "S change"
    assert (res["S"] == 0).all() and (res["S_next"] == 0).all()
    assert np.array_equal(res["x"], r["x"].numpy())
    assert np.array_equal(res["c"], Pg.c_from_ct(r["ct"]).numpy())
    logL = r["x"][0].numpy()[..., None] * n + r["x"][1].numpy()[..., None] * TL.G3
    assert np.array_equal(res["log_L"], logL) and np.array_equal(res["log_R"], lI - logL)
    assert res["rounds"][0]["it"] == r["it"]


def test_warm_restart_from_own_state_continues():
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
    assert float((cont["x"] - full["x"]).abs().max()) < 1e-4
    assert abs(cont["gap"]["NP"] - full["gap"]["NP"]) <= 1e-5 * abs(full["gap"]["NP"])


# ---------------------------------------------------------------- synthetic scene (amendment 2)
SIG, LAM_S, BLOB_SIG = 5.0, 15.0, 2.0
BLOB_PEAK = np.array([1500.0, 1200.0, 600.0])
SH_COLS, SH_DROP, W_EDGE = (15, 23), -0.7, 0.05
N0 = np.array([0.62, 0.58, 0.53]) / np.linalg.norm([0.62, 0.58, 0.53])


def scene(seed=0, H=40, W=56, with_S=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    n = np.broadcast_to(N0, (H, W, 3)).copy()
    shadow = (xx >= SH_COLS[0]) & (xx < SH_COLS[1])             # a vertical band across regions 1 and 3
    a = 0.2 + SH_DROP * shadow
    b = np.full((H, W), -0.1)
    logL = a[..., None] * n + b[..., None] * TL.G3
    reg = (yy >= H // 2).astype(np.int64) * 2 + (xx >= W // 2).astype(np.int64) + 1
    Rc = {1: [0.5, 0.3, 0.2], 2: [0.2, 0.4, 0.6], 3: [0.7, 0.7, 0.7], 4: [0.3, 0.5, 0.25]}
    R = np.stack([np.array(Rc[int(r)]) for r in reg.ravel()]).reshape(H, W, 3)
    cy, cx = 3 * H // 4, 6                                      # in region 3, 9 px from the shadow
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    S = np.exp(-d2 / (2 * BLOB_SIG ** 2))[..., None] * BLOB_PEAK * (1.0 if with_S else 0.0)
    comp = np.zeros((H, W), np.int32)
    comp[reg == 3] = 1                                          # region 3 inside component 1 (linked)
    comp[:6, W // 2:] = 2                                       # 30 % of region 2: inside M, not linked
    w = np.ones((H, W))
    for c0 in SH_COLS:                                          # the shadow edges are relaxed
        w[:, c0 - 1:c0 + 1] = W_EDGE
    I = 4000.0 * R * np.exp(logL) + S + rng.normal(0, SIG, (H, W, 3))
    return dict(lI=np.log(np.maximum(I, 1.0)), n=n, w=w, reg=reg, el=np.ones((H, W), bool), comp=comp, R=R, logL=logL, S=S,
                d2=d2, shadow=shadow)


def gauge_err(est, true):
    e = est - true
    return e - np.median(e.reshape(-1, 3), 0)


def rl_rule(sc, res):
    """The registered R and L rule: list of failures (empty = pass)."""
    bad = []
    eR = np.abs(gauge_err(res["log_R"], np.log(sc["R"]))).max(-1)
    for r in range(1, 5):
        m = sc["reg"] == r
        if not (np.median(eR[m]) < 0.02 and np.percentile(eR[m], 99) < 0.1):
            bad.append(("R", r, float(np.median(eR[m])), float(np.percentile(eR[m], 99))))
    eL = np.abs(gauge_err(res["log_L"], sc["logL"])).max(-1)
    if not (np.median(eL) < 0.02 and np.percentile(eL, 99) < 0.1):
        bad.append(("L", float(np.median(eL)), float(np.percentile(eL, 99))))
    return bad


def run(sc, comp, **kw):
    return TL.decompose(sc["lI"], sc["n"], sc["w"], sc["reg"], sc["el"], comp, lam_S=LAM_S, cap=20000, tol=1e-4, **(KW | kw))


def test_precondition_arm_d_alone_recovers_scene():
    sc = scene(with_S=False)
    res = run(sc, np.zeros_like(sc["comp"]))
    assert rl_rule(sc, res) == []


def test_power_arm_d_alone_puts_blob_into_L():
    sc = scene()
    res = run(sc, np.zeros_like(sc["comp"]))
    assert any(f[0] == "L" for f in rl_rule(sc, res))


@pytest.fixture(scope="module", params=["A", "B"])
def synth(request):
    sc = scene()
    return request.param, sc, run(sc, sc["comp"], round1=request.param)


def test_synthetic_recovers_S(synth):
    opt, sc, res = synth
    S = res["S"]
    M = sc["comp"] > 0
    assert (S >= 0).all() and (S[~M] == 0).all()
    for ch in range(3):
        rel = np.abs(S[..., ch] - sc["S"][..., ch]).sum() / sc["S"][..., ch].sum()
        assert rel <= 0.15, (opt, ch, rel, [r["S_l1_next"] for r in res["rounds"]])
        assert abs(S[..., ch].max() - sc["S"][..., ch].max()) <= 0.10 * sc["S"][..., ch].max(), (opt, ch)
    far = M & (sc["d2"] > (4 * BLOB_SIG) ** 2)
    assert (S.sum(-1)[far] > 0).mean() <= 0.01, opt


def test_synthetic_recovers_R_and_L(synth):
    opt, sc, res = synth
    assert rl_rule(sc, res) == [], opt


def test_synthetic_shadow_lands_in_L_not_S(synth):
    opt, sc, res = synth
    M = sc["comp"] > 0
    ms = M & sc["shadow"]
    S = res["S"]
    assert (S.sum(-1)[ms] > 0).mean() <= 0.01, opt
    assert S[ms].sum() <= 0.01 * sc["S"].sum(), opt
    lit = M & ~sc["shadow"] & (sc["d2"] > (4 * BLOB_SIG) ** 2)
    step = np.median(res["log_L"][ms], 0) - np.median(res["log_L"][lit], 0)
    assert np.all(np.abs(step - SH_DROP * N0) < 0.02), (opt, step, SH_DROP * N0)


def test_synthetic_rounds_and_identity(synth):
    opt, sc, res = synth
    assert 2 <= len(res["rounds"]) <= TL.K_ROUNDS
    assert all(r["warm"] for r in res["rounds"][1:]) and not res["rounds"][0]["warm"]
    I = np.exp(sc["lI"])
    ok = I - res["S"] >= TL.EPS_I
    assert np.allclose((np.exp(res["log_R"] + res["log_L"]) + res["S"])[ok], I[ok], rtol=1e-9)
    if opt == "A":
        assert res["rounds"][0]["n_masked_px_left_out"] == int((sc["comp"] > 0).sum())
    else:
        assert res["rounds"][0]["n_links_stiffened"] > 0
