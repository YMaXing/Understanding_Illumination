"""The "never brighter than lit" penalty (training/pd_link.py: lit_u, lam_lit), CPU only.

λ_lit · (1/N) Σ_p Σ_c ρ⁺(log L_c − u_c), u = ℓ_lit + m, with the x pin (the first pass's means of a and b).
Tolerances (stated before these tests were run):
  - unit: the lit conjugate prox is the Moreau complement of the primal prox (primal optimality against 200 random
    perturbations, ≥ −1e-12); it returns exactly 0 where the hinge is inactive and at λ_lit = 0; values in [0, λ_lit].
  - padded step: the padded step with the lit block equals the unpadded float64 reference (LinkProblem.step) to 1e-10
    after 40 iterations, with the hinge active.
  - huge margin (u = 1e6) on the real crop (acharya_mrudula_048 [128:176, 208:272], arm d's bundle, cap 3,000, Pf
    float32): bit-equal x, c, iterations and gap to the solve with λ_lit = 0 and the same pin. (The pin is part of the
    penalty's arm: an absolute level is otherwise met by lowering L everywhere. Without the penalty the pin only fixes
    the model's near-null offset.)
  - synthetic scene (40 × 56; two material regions; one ISD; a 4 × 4 patch 0.5 brighter in R inside its region's label;
    a shadow of channel-mean depth 1.0 in log L over a rectangle of the other region, smoothness weight 0.02 on its
    boundary band, as arm d's weight is low at detected illumination edges; noise σ 0.01 in log I). ℓ_lit = the
    per-channel 95th percentile of the unpenalised solve's log L; m = 0.1; λ_lit = 3; pin = that solve's means:
      power: unpenalised, the patch's R contrast (median channel-mean log R, patch minus the rest of its region) < 0.25;
      penalised: the contrast ≥ 0.5 − m − 0.05 (the patch keeps its level up to the margin);
      shadows still land in L: penalised, the shadow's median channel-mean log L lies 1.0 ± 0.1 below its region's lit
        part, and their median channel-mean log R agree within 0.05.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from training import pd_fast as PF
from training import pd_link as PL
from training import pd_param as PP

torch.set_num_threads(1)
Q, LAM, DELTA, ETA, S_STEP = 0.95, 1.0, 1e-4, 1e-6, 0.25
G3 = np.ones(3) / np.sqrt(3)
EPS = PL.EPS


@pytest.mark.parametrize("seed", range(3))
def test_lit_prox(seed):
    g = torch.Generator().manual_seed(seed)
    C, H, W, sigma, al = 3, 6, 7, 0.4, 1.7
    v = torch.randn((C, H, W), generator=g, dtype=torch.float64)
    u = torch.randn((C, 1, 1), generator=g, dtype=torch.float64) * 0.5
    y = PL._prox_lit_conj(v, u, al, sigma)
    z = (v - y) / sigma                                          # Moreau: z = prox_{h/σ}(v/σ)
    hp = lambda z: al * torch.where(z - u > 0, torch.sqrt((z - u) ** 2 + EPS ** 2) - EPS, torch.zeros_like(z))
    phi = lambda z: hp(z) / sigma + 0.5 * (z - v / sigma) ** 2
    f0 = phi(z)
    for _ in range(200):
        d = torch.randn((C, H, W), generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-6, 0, generator=g))
        assert float((phi(z + d) - f0).min()) >= -1e-12
    assert float(y.min()) >= 0 and float(y.max()) <= al + 1e-12
    inactive = v / sigma - u <= 0
    assert torch.equal(y[inactive], torch.zeros_like(y[inactive]))
    assert torch.equal(PL._prox_lit_conj(v, u, 0.0, sigma), torch.zeros_like(v))


def case(seed=0, H=14, W=17):
    rng = np.random.default_rng(seed)
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 5) * 4 + (np.arange(W)[None] // 5) + 1
    lI = rng.normal(-1, 0.3, (H, W, 3)) + reg[..., None] * 0.05
    w = rng.uniform(0.05, 1, (H, W))
    el = rng.uniform(size=(H, W)) > 0.2
    return lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el


def test_padded_lit_step_equals_reference():
    lI, n, w, reg, el = case()
    P = PL.LinkProblem(lI, n, w, reg, el, Q, 0.3, 1e-2, 1e-3, np.zeros((0, 2)), 0.0, lit_u=[-1.2, -1.1, -1.3], lam_lit=2.0,
                       pin_x=[0.05, -0.1])
    tau, sigma, lo, hi = PP.steps(P, 0.25)
    sig5 = P.sigma_lit(tau, sigma)
    st = PP.init_state(P) + (torch.zeros((3, 0), dtype=torch.float64), torch.zeros((3, P.H, P.W), dtype=torch.float64))
    data, pad, crop = PF.padded_bg(P, tau, sigma, lo, hi)
    ldata, pad4, crop4 = PL.padded_links(P, torch.float64)
    edata = PL.padded_extra(P, data[0], torch.float64, sig5)
    Hp, Wp = data[0].shape[1:]
    sp = pad(*st[:5]) + (pad4(st[6]), torch.zeros((3, Hp, Wp), dtype=torch.float64))
    f = PL.step_fn("sym", compile_step=False, pin=True, lit=True)
    for _ in range(40):
        st = P.step(*st, tau, sigma, lo, hi, sig5)
        sp = f(*sp, *data, *ldata, *edata)
    assert float(st[7].abs().max()) > 0                          # the lit duals moved
    for a, b in zip(st[:5] + (st[7],), crop(*sp[:5]) + (sp[6][:, :P.H, :P.W],)):
        assert float((a - b).abs().max()) < 1e-10


# ---------------------------------------------------------------- huge margin on the real crop
def solve(lI, n, w, reg, el, lit_u=None, lam_lit=0.0, pin_x=None, cap=3000, tol=1e-3, dtype=torch.float32):
    args = (lI.transpose(2, 0, 1), n.transpose(2, 0, 1), w, reg, el, Q, LAM, DELTA, ETA, np.zeros((0, 2)), 0.0)
    kw = dict(lit_u=lit_u, lam_lit=lam_lit, pin_x=pin_x)
    Pf = PL.LinkProblem(*args, dtype=dtype, **kw)
    Pg = PL.LinkProblem(*args, **kw)
    r = PL.solve(Pf, Pg, s=S_STEP, tol=tol, cap=cap, compile_step=False)
    x = r["x"].numpy()
    lL = x[0][..., None] * n + x[1][..., None] * G3
    return dict(r=r, log_L=lL, log_R=lI - lL, P=Pg)


def real_crop():
    from training import common as CM
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import pipeline_study as PS
    stem, (y, x) = "acharya_mrudula_048", (slice(128, 176), slice(208, 272))
    bdir = PS.PS_BUNDLES / "d_soft_conf.g_none.r_frozen"
    if not (bdir / f"{stem}.npz").exists():
        pytest.skip("arm d's bundle is not available")
    li = CM.loss_inputs(str(bdir), stem)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, stem, path=PS.CANON_IMG / stem / "images" / f"{stem}.tif")["lI"]
    return lI[y, x], li["n"][y, x], li["w"][y, x], li["regions"][y, x], li["eligible"][y, x]


def test_lit_needs_the_pin():
    lI, n, w, reg, el = real_crop()
    with pytest.raises(ValueError):
        solve(lI, n, w, reg, el, lit_u=np.zeros(3), lam_lit=1.0, cap=1)


def test_huge_margin_is_unpenalised_real_crop():
    lI, n, w, reg, el = real_crop()
    pin = np.array([0.1, -0.05])
    a = solve(lI, n, w, reg, el, pin_x=pin)
    b = solve(lI, n, w, reg, el, lit_u=np.full(3, 1e6), lam_lit=3.0, pin_x=pin)
    assert b["P"].lit_on
    assert torch.equal(a["r"]["x"], b["r"]["x"]) and torch.equal(a["r"]["ct"], b["r"]["ct"])
    assert a["r"]["it"] == b["r"]["it"] and a["r"]["gap"]["rel"] == b["r"]["gap"]["rel"]


# ---------------------------------------------------------------- the synthetic scene
H, W = 40, 56
PATCH = (slice(10, 14), slice(10, 14))
SHADOW = (slice(8, 32), slice(36, 50))
TRUE_CONTRAST, SHADOW_DEPTH, MARGIN, LAM_LIT, PCT = 0.5, 1.0, 0.1, 3.0, 95


@pytest.fixture(scope="module")
def scene():
    return make_scene()


def make_scene():
    rng = np.random.default_rng(0)
    n0 = np.array([0.62, 0.58, 0.53])
    n0 /= np.linalg.norm(n0)
    n = np.broadcast_to(n0, (H, W, 3)).copy()
    reg = np.where(np.arange(W)[None] < W // 2, 1, 2) * np.ones((H, 1), np.int64)
    logR = np.where(reg[..., None] == 1, np.log([0.25, 0.2, 0.15]), np.log([0.5, 0.45, 0.4]))
    logR[PATCH] += TRUE_CONTRAST
    logL = np.zeros((H, W, 3))
    logL[SHADOW] -= SHADOW_DEPTH * n0 * 3 / n0.sum()               # a shadow along the ISD, channel mean −1.0
    lI = logR + logL + rng.normal(0, 0.01, (H, W, 3))
    lit = np.ones((H, W), bool)
    lit[SHADOW] = False
    w = np.ones((H, W))
    inner = np.zeros((H, W), bool)
    inner[SHADOW[0].start + 1:SHADOW[0].stop - 1, SHADOW[1].start + 1:SHADOW[1].stop - 1] = True
    grow = np.zeros((H, W), bool)
    grow[SHADOW[0].start - 1:SHADOW[0].stop + 1, SHADOW[1].start - 1:SHADOW[1].stop + 1] = True
    w[grow & ~inner] = 0.02                                       # the shadow's boundary band (both sides)
    return dict(lI=lI, n=n, w=w, reg=reg, el=np.ones((H, W), bool), lit=lit)


def contrast(lR, reg):
    y = lR.mean(-1)
    rest = (reg == 1).copy()
    rest[PATCH] = False
    return float(np.median(y[PATCH]) - np.median(y[rest]))


@pytest.fixture(scope="module")
def synth(scene):
    return run_synth(scene)


def run_synth(scene):
    sc = scene
    kw = dict(cap=20000, tol=1e-5, dtype=torch.float64)
    free = solve(sc["lI"], sc["n"], sc["w"], sc["reg"], sc["el"], **kw)
    level = np.percentile(free["log_L"].reshape(-1, 3), PCT, axis=0)
    pin = free["r"]["x"].numpy().mean((1, 2))
    pen = solve(sc["lI"], sc["n"], sc["w"], sc["reg"], sc["el"], lit_u=level + MARGIN, lam_lit=LAM_LIT, pin_x=pin, **kw)
    return sc, free, pen, level


def test_synthetic_patch_keeps_its_R(synth):
    sc, free, pen, _ = synth
    assert contrast(free["log_R"], sc["reg"]) < 0.25                        # power: unpenalised lowers the patch
    assert contrast(pen["log_R"], sc["reg"]) >= TRUE_CONTRAST - MARGIN - 0.05


def test_synthetic_shadow_lands_in_L(synth):
    sc, _, pen, _ = synth
    yL = pen["log_L"].mean(-1)
    lit2 = sc["lit"] & (sc["reg"] == 2)
    depth = float(np.median(yL[lit2]) - np.median(yL[SHADOW]))
    assert abs(depth - SHADOW_DEPTH) <= 0.1
    yR = pen["log_R"].mean(-1)
    assert abs(float(np.median(yR[SHADOW]) - np.median(yR[lit2]))) <= 0.05
