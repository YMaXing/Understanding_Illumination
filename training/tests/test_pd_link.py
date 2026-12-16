"""Soft linking in the solver (training/pd_link.py), CPU only.

Tolerances (stated before the tests were run):
  - unit: the lift-only conjugate prox is the Moreau complement of the primal prox (checked by the primal prox's
    optimality against 200 random perturbations, ≥ −1e-12); both link proxes return exactly 0 at α = 0, and the symmetric one equals pd_solver._prox_charb_conj to 1e-12.
  - padded step: the padded link step equals the unpadded float64 reference step (LinkProblem.step) to 1e-10 after 40
    iterations, both forms (pd_fast's own padded-step rule).
  - parity: λ_link = 0 with a non-empty link list reproduces pd_fast.solve's an_bg path bit for bit (x, c, iterations),
    both forms, on a small real crop (cap 3,000; as the three-layer session's parity test).
  - real crop: acharya_mrudula_048 [128:176, 208:272] (train), arm d's bundle, V2-frozen link pairs (7 pairs, 9
    regions); float64, gap tolerance 1e-6, cap 30,000 (amended after a CPU experiment on this crop, before these tests
    were run: λ 10 and gap 1e-7 do not converge in 60,000 iterations; λ 0.01 already brings every linked pair within
    1.3e-3 here, the crop's groups being large shares of its 2,015 pixels):
      symmetric at λ 0.03 (3× that) reproduces the hard-merge solve of the same variant: max |Δ log R| ≤ 1e-3 (Part M's
        rule) and every member anchor within 1e-3 of its merged anchor, both after removing the best-fit global offset
        δ_a·n + δ_b·g (amended after the experiment: soft and hard solves differed by a uniform 0.052 in every anchor,
        the model's near-null offset, which only η E pins and which neither solve converges along in 30,000 iterations).
        Run at cap 90,000 (amended after its first run at 30,000 failed, 1.46e-3: a diagnostic at 90,000 gave 2.1e-4,
        so the miss was solve accuracy);
      lift-only never lowers an anchor: every group and channel c(λ) ≥ c(0) − 1e-3, and each solve's gap ≤ 1e-3.
        AMENDED twice. (1) After the experiment, with the gauge pin (the λ = 0 solve's means of a and b), to
        "≥ −(Σ_h s_h·max(Δ_h, 0) + 1e-3)" (s_h share, Δ_h lift). (2) That failed on its first run: −0.149 against
        −0.097 at λ 0.03; the compensation lands unevenly, on unlinked group 49 (−0.149) and group 89 (−0.124), while
        unlinked 87 rose by 0.07. Lift-only now carries the anchor floor c_g ≥ ĉ_g (registered, owner may veto), and the
        original 1e-3 rule applies;
      monotone in λ (grids 0 < λ₁ < … , both forms): the link penalty Σ w ρ does not increase (slack 1e-6 relative to
        its λ = 0 value); symmetric: no linked pair's anchor distance grows by more than 1e-3; lift-only: no group's
        anchor falls by more than 1e-3 plus the pin's compensation (as above) between consecutive λ.
  - AMENDMENT 3 (after the GPU batch softlit12, 9bef755: the six pin + floor lift arms did not converge, gap 5–41):
    lift-only is now the floor and the ceiling c_g ≤ max(ĉ_g, max over g's kept partners ĉ_h), with no pin (owner's
    hypothesis: the pin forces a compensating rise that the floor pushes onto unbounded pixels). The lift-only tests
    above run on this variant, tolerances unchanged (the pin compensation term is 0 without a pin). Added:
      convergence: on two screening crops (tools/soft_link_crops.py windows: taiwei_cui_075, acharya_mrudula_113,
        96 × 96, V2-frozen links), with ĉ from the crop's own λ = 0 solve (cap 20,000), lift-only at λ 1e-3 reaches a
        relative gap ≤ G = 0.0374725623221707 within 20,000 iterations (Stage 1's settings).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from training import pd_fast as PF
from training import pd_link as PL
from training import pd_param as PP

Q, LAM, DELTA, ETA, S_STEP = 0.95, 1.0, 1e-4, 1e-6, 0.25         # arm d's (phase7l_runs, pipeline_study.solve_image)
G3 = np.ones(3) / np.sqrt(3)
TOL_R, TOL_C = 1e-3, 1e-3
GAP_TOL, GAP_CAP = 1e-6, 30000
torch.set_num_threads(1)                                        # tiny arrays: thread sync dominates on a loaded host


# ---------------------------------------------------------------- unit pieces
def test_clique_pairs():
    p = PL.clique_pairs([1, 2, 3, 4, 5], [7, 7, 7, 8, 9])
    assert sorted(map(tuple, p.tolist())) == [(1, 2), (1, 3), (2, 3)]
    assert PL.clique_pairs([1, 2], [1, 2]).shape == (0, 2)


@pytest.mark.parametrize("seed", range(4))
def test_lift_prox(seed):
    g = torch.Generator().manual_seed(seed)
    C, T, sigma = 3, 50, 0.7
    v = torch.randn((C, T), generator=g, dtype=torch.float64)
    tgt = torch.randn((C, T), generator=g, dtype=torch.float64)
    al = torch.rand(T, generator=g, dtype=torch.float64) * 2
    y = PL._prox_lift_conj(v, tgt, al, sigma)
    z = (v - y) / sigma                                          # Moreau: z = prox_{h/σ}(v/σ)
    phi = lambda z: al * (torch.sqrt(torch.clamp(tgt - z, min=0).pow(2).sum(0) + PL.EPS ** 2) - PL.EPS) / sigma + 0.5 * (z - v / sigma).pow(2).sum(0)
    f0 = phi(z)
    for _ in range(200):
        d = torch.randn((C, T), generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-6, 0, generator=g))
        assert float((phi(z + d) - f0).min()) >= -1e-12
    assert float(y.max()) <= 1e-12                               # dom h* ⊂ {y ≤ 0}
    assert torch.equal(PL._prox_lift_conj(v, tgt, torch.zeros(T, dtype=torch.float64), sigma), torch.zeros_like(v))
    assert torch.equal(PL._prox_sym_conj(v, torch.zeros(T, dtype=torch.float64), sigma), torch.zeros_like(v))
    assert float((PL._prox_sym_conj(v, al, sigma) - PL.PF.PD._prox_charb_conj(v, al, sigma)).abs().max()) < 1e-12


def case(seed=0, H=14, W=17):
    rng = np.random.default_rng(seed)
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 5) * 4 + (np.arange(W)[None] // 5) + 1
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.05
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


@pytest.mark.parametrize("form", PL.FORMS)
def test_padded_step_equals_reference(form):
    lI, n, w, reg, el = case()
    pairs = PL.clique_pairs(np.arange(1, 13), [1, 1, 2, 1, 2, 2, 3, 3, 1, 4, 4, 4])
    R = len(np.unique(reg[el]))
    c_hat = np.random.default_rng(1).normal(0.0, 0.3, (R, 3))       # above the warm anchors: lift terms active
    P = PL.LinkProblem(lI, n, w, reg, el, Q, 0.3, 1e-2, 1e-3, pairs, 0.05, form=form, c_hat=c_hat, pin_x=[0.1, -0.2],
                       floor=form == "lift", ceiling=form == "lift")
    tau, sigma, lo, hi = PP.steps(P, 0.25)
    sig5 = P.sigma_lit(tau, sigma)
    y5 = torch.zeros((3, P.H, P.W), dtype=torch.float64)
    st = PP.init_state(P) + (torch.zeros((3, P.T), dtype=torch.float64), y5)
    data, pad, crop = PF.padded_bg(P, tau, sigma, lo, hi)
    ldata, pad4, crop4 = PL.padded_links(P, torch.float64)
    edata = PL.padded_extra(P, data[0], torch.float64, sig5)
    Hp, Wp = data[0].shape[1:]
    sp = pad(*st[:5]) + (pad4(st[6]), torch.zeros((3, Hp, Wp), dtype=torch.float64))
    f = PL.step_fn(form, compile_step=False, pin=P.pin is not None, flo=P.floor is not None)
    assert (P.floor is not None) == (P.ceil is not None) == (form == "lift") and P.pin is not None
    for _ in range(40):
        st = P.step(*st, tau, sigma, lo, hi, sig5)
        sp = f(*sp, *data, *ldata, *edata)
    ref = st[:5] + (st[6],)
    got = crop(*sp[:5]) + (crop4(sp[5]),)
    assert float(ref[5].abs().max()) > 0                         # the link duals moved
    for a, b in zip(ref, got):
        assert float((a - b).abs().max()) < 1e-10


# ---------------------------------------------------------------- a small real crop
CROP_STEM = "acharya_mrudula_048"
CROP = (slice(128, 176), slice(208, 272))
VARIANT = "d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7"


@pytest.fixture(scope="module")
def crop():
    return load_crop()


def load_crop():
    from training import common as CM
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import pipeline_study as PS
    bdir, vdir = PS.PS_BUNDLES / "d_soft_conf.g_none.r_frozen", PS.PS_BUNDLES / VARIANT
    if not (bdir / f"{CROP_STEM}.npz").exists() or not (vdir / f"{CROP_STEM}.npz").exists():
        pytest.skip("arm d's bundles are not available")
    li = CM.loss_inputs(str(bdir), CROP_STEM)
    lv = CM.loss_inputs(str(vdir), CROP_STEM)
    for k in ("w", "n", "eligible"):
        assert np.array_equal(li[k], lv[k])
    zv = np.load(vdir / f"{CROP_STEM}.npz")
    assert np.array_equal(zv["region/s2"].astype(np.int64), li["regions"])       # base groups = the variant's s2
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, CROP_STEM, path=PS.CANON_IMG / CROP_STEM / "images" / f"{CROP_STEM}.tif")["lI"]
    y, x = CROP
    reg, grp = li["regions"][y, x], lv["regions"][y, x]
    lut = dict(map(tuple, zv["region/link_table"].tolist()))
    u = np.unique(reg)
    pairs = PL.clique_pairs(u, [lut[v] for v in u])
    assert np.array_equal(np.vectorize(lut.get)(reg), grp)
    return dict(lI=lI[y, x], n=li["n"][y, x], w=li["w"][y, x], reg=reg, grp=grp, el=li["eligible"][y, x], pairs=pairs)


def solve_crop(cr, regions, pairs, lam, form="sym", c_hat=None, pin_x=None, dtype=torch.float64, cap=GAP_CAP, tol=GAP_TOL,
               floor=False, ceiling=False):
    args = (cr["lI"].transpose(2, 0, 1), cr["n"].transpose(2, 0, 1), cr["w"], regions, cr["el"], Q, LAM, DELTA, ETA, pairs, lam)
    Pf = PL.LinkProblem(*args, form=form, c_hat=c_hat, pin_x=pin_x, floor=floor, ceiling=ceiling, dtype=dtype)
    Pg = PL.LinkProblem(*args, form=form, c_hat=c_hat, pin_x=pin_x, floor=floor, ceiling=ceiling)
    r = PL.solve(Pf, Pg, s=S_STEP, tol=tol, cap=cap, compile_step=False)
    x = r["x"].numpy()
    lL = x[0][..., None] * cr["n"] + x[1][..., None] * G3
    return dict(r=r, P=Pg, c=Pg.c_from_ct(r["ct"]).numpy(), log_R=cr["lI"] - lL, pen=float(Pg.link_pen(r["ct"])))


@pytest.mark.parametrize("form", PL.FORMS)
def test_parity_lambda0(crop, form, monkeypatch):
    """λ_link = 0 with the crop's 7 links: bit-equal to pd_fast.solve's an_bg path (Pf float32, Pg float64)."""
    cap = 3000
    R = len(np.unique(crop["reg"][crop["el"]]))
    c_hat = np.full((R, 3), 5.0)                                  # lift targets far above every anchor: inert only at λ 0
    got = solve_crop(crop, crop["reg"], crop["pairs"], 0.0, form, c_hat, dtype=torch.float32, cap=cap, tol=PF.PD.TOL)
    assert got["P"].T > 0
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(PF, "compiled_bg", lambda: PF._step_bg)
    args = (crop["lI"].transpose(2, 0, 1), crop["n"].transpose(2, 0, 1), crop["w"], crop["reg"], crop["el"], Q, LAM, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
    Pg = PP.ParamProblem(*args, kind="an_bg", device="cpu")
    r = PF.solve("an_bg", Pf, Pg, Pg, crop["reg"], s=S_STEP, cap=cap, alt_every=None)
    assert torch.equal(got["r"]["x"], r["x"]) and torch.equal(got["r"]["ct"], r["ct"])
    assert got["r"]["it"] == r["it"] and got["r"]["gap"]["rel"] == r["gap"]["rel"]


@pytest.fixture(scope="module")
def base(crop):
    return solve_crop(crop, crop["reg"], crop["pairs"], 0.0)


def gauge_fit(d, n):
    """Least-squares δ_a, δ_b with d ≈ δ_a·n + δ_b·g over all pixels and channels (d, n: (H, W, 3))."""
    A = np.stack([n.reshape(-1), np.broadcast_to(G3, n.shape).reshape(-1)], 1)
    return np.linalg.lstsq(A, d.reshape(-1), rcond=None)[0]


def test_sym_large_lambda_reproduces_hard_merge(crop):
    hard = solve_crop(crop, crop["grp"], np.zeros((0, 2)), 0.0, cap=90000)
    soft = solve_crop(crop, crop["reg"], crop["pairs"], 0.03, "sym", cap=90000)
    d = soft["log_R"] - hard["log_R"]
    da, db = gauge_fit(d, crop["n"])
    off = da * crop["n"] + db * G3
    assert np.abs(d - off).max() <= TOL_R
    gu = hard["P"].uniq.numpy()
    lut = dict(zip(crop["reg"].ravel().tolist(), crop["grp"].ravel().tolist()))
    el = crop["el"]
    for i, lab in enumerate(soft["P"].uniq.numpy()):
        o = off[el & (crop["reg"] == lab)].mean(0)              # the offset's mean over the region (n varies a little)
        assert np.abs(soft["c"][i] - hard["c"][np.searchsorted(gu, lut[int(lab)])] - o).max() <= TOL_C


SYM_GRID = (0.0, 0.001, 0.003, 0.01, 0.03)
LIFT_GRID = (0.0, 0.003, 0.03, 0.3)


@pytest.fixture(scope="module")
def sym_path(crop, base):
    return [base] + [solve_crop(crop, crop["reg"], crop["pairs"], lam, "sym") for lam in SYM_GRID[1:]]


@pytest.fixture(scope="module")
def lift_path(crop, base):
    c0, pin = base["c"], base["r"]["x"].numpy().mean((1, 2))
    return [solve_crop(crop, crop["reg"], crop["pairs"], lam, "lift", c0, None, floor=True, ceiling=True) for lam in LIFT_GRID]


def test_lift_needs_the_gauge_pin(crop):
    with pytest.raises(ValueError):
        solve_crop(crop, crop["reg"], crop["pairs"], 0.01, "lift", np.zeros((9, 3)), None, cap=1)


def compensation(p, base):
    s = (p["P"].Nr / p["P"].N).numpy()
    return float((s * np.clip((p["c"] - base["c"]).max(1), 0, None)).sum())


def test_lift_never_lowers_an_anchor(base, lift_path):
    assert lift_path[-1]["pen"] < lift_path[0]["pen"]            # the term is active on this crop
    assert (lift_path[-1]["c"] - base["c"]).max() > 0.05         # and lifts something
    for p in lift_path:
        assert (p["c"] - base["c"]).min() >= -TOL_C
        assert p["r"]["gap"]["rel"] <= 1e-3                      # the certificate closes (Stage 1's G) with the floor


def test_lift_monotone_in_lambda(lift_path):
    pen0 = lift_path[0]["pen"]
    for a, b in zip(lift_path, lift_path[1:]):
        assert b["pen"] <= a["pen"] + 1e-6 * pen0
        assert (b["c"] - a["c"]).min() >= -(max(compensation(b, a), 0.0) + TOL_C)


def test_sym_monotone_in_lambda(sym_path):
    pen0 = sym_path[0]["pen"]
    assert sym_path[-1]["pen"] < 0.1 * pen0
    dist = lambda p: np.sqrt((p["P"].K4(p["r"]["ct"]) ** 2).sum(0)).numpy()
    for a, b in zip(sym_path, sym_path[1:]):
        assert b["pen"] <= a["pen"] + 1e-6 * pen0
        assert (dist(b) - dist(a)).max() <= TOL_C


# ---------------------------------------------------------------- convergence on two screening crops (amendment 3)
G_STAGE1 = 0.0374725623221707


@pytest.mark.parametrize("stem", ["taiwei_cui_075", "acharya_mrudula_113"])
def test_lift_converges_on_screening_crops(stem):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import soft_link_crops as SC
    from training import common as CM
    if not (SC.PS / "runs" / SC.GPU_RUN / stem).exists():
        pytest.skip("the softlit12 GPU solves are not available")
    li = CM.loss_inputs(str(SC.PS / "bundles" / SC.BASE), stem)
    pairs = np.load(SC.LINKS / f"{stem}.npz")["pairs"][:, :2].astype(np.int64)
    _, y0, x0, _, _ = SC.pick_window(stem, li["regions"], li["eligible"], pairs)
    Y, X = slice(y0, y0 + SC.WIN), slice(x0, x0 + SC.WIN)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, stem, path=CM.OUT / "phase7m" / "M" / "e2e_cfg3" / stem / "images" / f"{stem}.tif")["lI"][Y, X]
    reg, el = li["regions"][Y, X], li["eligible"][Y, X]
    pr = pairs[np.isin(pairs, np.unique(reg[el])).all(1)]
    cr = dict(lI=lI, n=li["n"][Y, X], w=li["w"][Y, X], el=el)
    base = solve_crop(cr, reg, pr, 0.0, cap=20000, tol=0.0)
    p = solve_crop(cr, reg, pr, 1e-3, "lift", base["c"], None, cap=20000, tol=G_STAGE1, floor=True, ceiling=True)
    assert p["r"]["gap"]["rel"] <= G_STAGE1
