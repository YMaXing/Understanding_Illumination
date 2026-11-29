"""Phase 7g Part C (METRICS.md "Phase 7g"): the synthetic scene for the deep-strip continuity loss. Must pass (correct
inputs) before any real image; the wrongly-relaxed lightness edge is run and reported (no pass criteria)."""

import json

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

from training import pd_mat as PM
from training import strips as ST

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
N = np.array([0.6233735, 0.586682, 0.5137573])
N = N / np.linalg.norm(N)
H = W = 320
SIGMAS = (6.0, 10.0)
SCALES = (2.0, 4.0, 8.0, 16.0)


def pinned_sigma(lI, nodes):
    """σ* of one contour by the pinned rule: s(σ) = importance.pixel_s(smooth(lum(img), σ), ·, σ) at the nodes, img =
    exp(log I + 8); σ*_node = the smallest σ with |s| ≥ 0.9·max over the available scales (border 2σ); σ* = lower median."""
    import sys
    from training import common as CM
    sys.path.insert(0, str(CM.CODEBASE / "illumination_edge"))
    import importance as IM
    img = np.exp(lI + 8.0)
    rr, cc = nodes[:, 0], nodes[:, 1]
    S = np.stack([IM.pixel_s(IM.smooth(IM.lum(img), s), rr, cc, s) for s in SCALES]).astype(np.float32)
    border = np.minimum(np.minimum(rr, H - 1 - rr), np.minimum(cc, W - 1 - cc))
    avail = np.stack([border >= 2 * s for s in SCALES])
    A = np.where(avail, np.abs(S), -np.inf)
    hit = avail & (np.abs(S) >= np.float32(0.9) * A.max(0)[None])
    sig = np.sort(np.asarray(SCALES)[np.argmax(hit, 0)])
    return float(sig[(len(sig) - 1) // 2])


def penumbra_r(lI, bmask, k):
    """Addendum 2: the band radius of one contour from the penumbra fit on the scene's own log-luminance (importance.lum of
    img = exp(log I + 8)), every 8th point of its ordered branches, r = min(max(2, 3σ_b − 2), 30)."""
    import importlib.util
    import sys
    from training import common as CM
    sys.path.insert(0, str(CM.CODEBASE / "illumination_edge"))
    import importance as IM
    spec = importlib.util.spec_from_file_location("ep_penumbra", CM.EDGE / "edge_pipeline" / "penumbra.py")
    PN = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PN)
    L = IM.lum(np.exp(lI + 8.0))
    brs, _ = ST._contours().branches(bmask)
    cmap = np.where(bmask, k, -1)
    sb = PN.contour_sigma_b(L, brs, cmap, {k})[k]
    return PN.radius(sb), sb


def band(d, r):
    return np.where(d <= r, 1.0, np.where(d <= r + 2, np.exp(-(d - r) ** 2 / (2 * (2 / 3) ** 2)), 0.0)).astype(np.float32)


def scene(seed=0, curved=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    seeds = rng.uniform(0, [W, H], (6, 2))
    reg = ((xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2).argmin(-1)
    logR = rng.uniform(-1.8, -0.5, (6, 3))[reg]
    for _ in range(2):
        f = rng.uniform(0.05, 0.3, 2)
        logR += 0.1 * np.sin(f[0] * xx[..., None] + f[1] * yy[..., None] + rng.uniform(0, 2 * np.pi, 3))
    logR += rng.normal(0, 0.03, logR.shape)
    ramp_r = int(np.bincount(reg.ravel()).argmax())             # the largest region carries the ramp
    m = reg == ramp_r
    t_ = (xx[m] - xx[m].min()) / max(np.ptp(xx[m]), 1)
    logR[m] += (0.5 * (t_ ** 2 if curved else t_))[:, None]
    # lightness edge: a vertical line splitting the second-largest region, +0.4 on its right
    lr = int(np.argsort(np.bincount(reg.ravel()))[-2])
    ml = reg == lr
    xline = int(np.median(xx[ml]))
    right = ml & (xx > xline)
    logR[right] += 0.4
    reg2 = reg.copy()
    reg2[right] = 6                                             # regions = true partition incl. the lightness edge
    ledge = ml & (xx == xline)
    # two shadows (hard masks), penumbra = Gaussian blur σ 6 and 10
    sh = [((xx - 100) ** 2 / 60 ** 2 + (yy - 120) ** 2 / 80 ** 2) <= 1, (xx > 170) & (xx < 290) & (yy > 60) & (yy < 280) & ((xx - 170) < (yy - 60) * 0.8)]
    a = np.zeros((H, W))
    sd = []
    for hard, s in zip(sh, SIGMAS):
        a += -1.0 * gaussian_filter(hard.astype(float), s)
        sd.append(distance_transform_edt(hard) - distance_transform_edt(~hard))
    lI = logR + a[..., None] * N
    prof = np.zeros((H, W))
    prof[m] = t_ ** 2 if curved else t_
    return dict(lI=lI, logR=logR, a=a, reg=reg2, sh=sh, sd=sd, ramp=m, ledge=ledge, right=right, ml=ml, xline=xline, prof=prof)


def inputs(sc, relax_ledge=False):
    yy, xx = np.mgrid[0:H, 0:W]
    step = np.zeros((H, W), bool)
    cmap = np.full((H, W), -1, np.int64)
    R = np.zeros((H, W), np.float32)
    lens, cutoff = [], {}
    for k, (sd, s) in enumerate(zip(sc["sd"], SIGMAS)):
        b = sd == 1
        step |= b
        cmap[b] = k
        lens.append(int(b.sum()))
        r, sb = penumbra_r(sc["lI"], b, k)
        cutoff[k] = r + 2
        sc.setdefault("r", {})[k] = r
        sc.setdefault("sigma_b", {})[k] = sb
        R = np.maximum(R, band(distance_transform_edt(~b), r))
    reg = sc["reg"]
    bnd = np.zeros((H, W), bool)
    bnd[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    bnd[1:, :] |= reg[1:, :] != reg[:-1, :]
    pmat = bnd.astype(np.float32)
    if relax_ledge:
        b = sc["ledge"]
        step |= b
        cmap[b] = 2
        lens.append(int(b.sum()))
        r, sb = penumbra_r(sc["lI"], b, 2)
        cutoff[2] = r + 2
        sc.setdefault("r", {})[2] = r
        sc.setdefault("sigma_b", {})[2] = sb
        R = np.maximum(R, band(distance_transform_edt(~b), r))
        pmat[b] = 0.0
        pmat[np.abs(xx - sc["xline"]) <= 1] = 0.0                # the wrongly relaxed edge carries no material evidence
    w = np.clip(1 - 0.95 * R, 0.05, 1).astype(np.float32)
    return dict(w=w, s2=reg, sky=np.zeros((H, W), bool), sat=np.zeros((H, W), bool), pmat=pmat, step_mask=step,
                contour_map=cmap, contour_len=np.array(lens), cutoff=cutoff)


def solve(sc, inp, D=32):
    smp = ST.samples(inp, D, "clip", extrapolate=True)                # Phase 7g addendum: edge-extrapolated reflectance
    n = np.broadcast_to(N, sc["lI"].shape)
    P = PM.MatProblem(sc["lI"].transpose(2, 0, 1), n.transpose(2, 0, 1), inp["w"], np.ones((H, W), bool), sc["reg"], smp, 3.0, 0.0)
    r = PM.solve(P, s=0.25, tol=1e-3, cap=30000)
    L = PM.Lmap(r["x"], P.n, P.g).cpu().numpy().transpose(1, 2, 0)
    return L, sc["lI"] - L, smp, r


def criteria(sc, L, R):
    cn = lambda v: float(np.sqrt(np.mean(np.square(v))))
    out = {}
    for k, (sd, s) in enumerate(zip(sc["sd"], SIGMAS)):
        umb, ring = sd > 3 * s, (sd < -3 * s) & (sd > -3 * s - 10)
        step = np.median(L[umb], 0) - np.median(L[ring], 0)
        true = np.median(sc["a"][umb]) * N - np.median(sc["a"][ring]) * N
        out[f"shadow{k}_err"] = cn(step - true)
    far = np.ones((H, W), bool)
    for sd, s in zip(sc["sd"], SIGMAS):
        far &= np.abs(sd) > 3 * s + 2
    reg = sc["reg"]
    rb = np.zeros((H, W), bool)
    rb[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    rb[1:, :] |= reg[1:, :] != reg[:-1, :]
    far &= distance_transform_edt(~rb) > 4
    hp = lambda X: X - np.stack([gaussian_filter(X[..., c], 3) for c in range(3)], -1)
    out["texture_ratio"] = float((hp(L)[far] ** 2).sum() / (hp(sc["lI"])[far] ** 2).sum())
    yy, xx = np.mgrid[0:H, 0:W]
    m = sc["ramp"] & far
    A_ = np.c_[sc["prof"][m], np.ones(m.sum())]                         # least squares on the ramp's own profile (linear or quadratic)
    slope = lambda Y: float(np.linalg.lstsq(A_, Y[m].mean(-1), rcond=None)[0][0])
    out["ramp_ratio"] = slope(R) / slope(sc["logR"])
    ys = np.nonzero(sc["ledge"] & far)[0] if (sc["ledge"] & far).any() else np.nonzero(sc["ledge"])[0]
    xl = sc["xline"]
    steps = [cn(R[y - 2:y + 3, xl + 4:xl + 9].reshape(-1, 3).mean(0) - R[y - 2:y + 3, xl - 8:xl - 3].reshape(-1, 3).mean(0)) for y in ys[::4]
             if 2 <= y < H - 3]
    out["ledge_step_ratio"] = float(np.median(steps)) / cn(0.4 * np.ones(3))
    out["pass"] = bool(max(out["shadow0_err"], out["shadow1_err"]) <= 0.05 and out["texture_ratio"] < 0.10 and out["ramp_ratio"] >= 0.9
                       and out["ledge_step_ratio"] >= 0.9)
    return out


@pytest.mark.parametrize("D", [32])
def test_correct_inputs_pass(D):
    sc = scene()
    L, R, smp, r = solve(sc, inputs(sc), D)
    out = criteria(sc, L, R)
    out.update(D=D, samples=int((smp["omega"] > 0).sum()), fallback=int(((smp["kind"] == "fallback") & (smp["omega"] > 0)).sum()), it=r["it"],
               converged=r["converged"], band_r=sc.get("r"), sigma_b=sc.get("sigma_b"))
    print("CORRECT", json.dumps(out))
    assert out["pass"], out


@pytest.mark.parametrize("D", [32])
def test_reported_wrong_relax_and_curved(D):
    sc = scene()
    L, R, smp, r = solve(sc, inputs(sc, relax_ledge=True), D)
    out = criteria(sc, L, R)
    out.update(D=D, band_r=sc.get("r"))
    print("WRONG-RELAX", json.dumps(out))                       # reported; no pass criteria
    sc = scene(curved=True)
    L, R, smp, r = solve(sc, inputs(sc), D)
    out = criteria(sc, L, R)
    out.update(D=D, band_r=sc.get("r"), sigma_b=sc.get("sigma_b"))
    print("CURVED", json.dumps(out))                            # reported; no pass criteria
