"""Phase 7j Part C (METRICS.md "Phase 7j"): the Phase 7g scene plus a coinciding edge (a third shadow whose boundary runs
along a region boundary), solved with the revised continuity (patches7j). Must pass before any real image."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_phase7g_synthetic as T7  # noqa: E402
from training import patches7j as P7J  # noqa: E402
from training import pd_mat as PM  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
H, W, N = T7.H, T7.W, T7.N


def scene():
    sc = T7.scene()
    yy, xx = np.mgrid[0:H, 0:W]
    reg = sc["reg"]
    used = set(np.unique(reg[sc["ramp"] | sc["ml"]]).tolist())
    for s_ in sc["sh"]:
        used |= set(np.unique(reg[s_]).tolist())
    cand = [r for r in np.argsort(-np.bincount(reg.ravel())) if r not in used] or [int(np.argsort(-np.bincount(reg.ravel()))[2])]
    r0 = int(cand[0])
    m0 = reg == r0
    ys, xs = np.nonzero(m0)
    hard3 = m0 & (yy < np.median(ys) + 30)                      # part of region r0, so its boundary follows r0's border
    soft3 = gaussian_filter(hard3.astype(float), 3.0)
    sc["a"] = sc["a"] - 1.0 * soft3
    sc["lI"] = sc["logR"] + sc["a"][..., None] * N
    sd3 = distance_transform_edt(hard3) - distance_transform_edt(~hard3)
    sc["sh"] = list(sc["sh"]) + [hard3]
    sc["sd"] = list(sc["sd"]) + [sd3]
    rb = np.zeros((H, W), bool)
    rb[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    rb[1:, :] |= reg[1:, :] != reg[:-1, :]
    near_rb = distance_transform_edt(~rb) <= 1.5
    stretch = (sd3 == 1) & near_rb
    sc["stretch"], sc["r0"] = stretch, r0
    return sc


def inputs(sc):
    step = np.zeros((H, W), bool)
    cmap = np.full((H, W), -1, np.int64)
    R = np.zeros((H, W), np.float32)
    lens, sigma_b = [], {}
    for k, sd in enumerate(sc["sd"]):
        b = sd == 1
        step |= b
        cmap[b] = k
        lens.append(int(b.sum()))
        _, sb = T7.penumbra_r(sc["lI"], b, k)
        sigma_b[k] = sb
        R = np.maximum(R, T7.band(distance_transform_edt(~b), 2.0))     # the narrow band: r 2, cut-off 4
    reg = sc["reg"]
    rb = np.zeros((H, W), bool)
    rb[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    rb[1:, :] |= reg[1:, :] != reg[:-1, :]
    pmat = (rb | sc["ledge"]).astype(np.float32)
    w = np.clip(1 - 0.95 * R, 0.05, 1).astype(np.float32)
    th = np.zeros((H, W), np.float32)
    inp = dict(w=w, s2=reg, sky=np.zeros((H, W), bool), sat=np.zeros((H, W), bool), pmat=pmat, step_mask=step, contour_map=cmap,
               contour_len=np.array(lens), theta=th)
    return inp, sigma_b


def test_revised_continuity_synthetic():
    sc = scene()
    inp, sigma_b = inputs(sc)
    n = np.broadcast_to(N, sc["lI"].shape)
    smp = P7J.samples(inp, sigma_b, set(), sc["lI"], n)
    P = PM.MatProblem(sc["lI"].transpose(2, 0, 1), n.transpose(2, 0, 1), inp["w"], np.ones((H, W), bool), sc["reg"], smp, 3.0, 0.0)
    r = PM.solve(P, s=0.25, tol=1e-3, cap=30000)
    L = PM.Lmap(r["x"], P.n, P.g).cpu().numpy().transpose(1, 2, 0)
    R = sc["lI"] - L
    out = T7.criteria(sc, L, R)
    # extra shadow plateaus (criteria() measures the first two); the coinciding shadow too
    cn = lambda v: float(np.sqrt(np.mean(np.square(v))))
    sd3 = sc["sd"][2]
    umb, ring = sd3 > 9, (sd3 < -9) & (sd3 > -19)
    step = np.median(L[umb], 0) - np.median(L[ring], 0)
    true = (np.median(sc["a"][umb]) - np.median(sc["a"][ring])) * N
    out["shadow2_err"] = cn(step - true)
    # the coinciding stretch: 5×5 medians at ±6 px along the shadow's outward normal
    gy, gx = np.gradient(sd3)
    pts = np.argwhere(sc["stretch"])[::4]
    mr, ml = [], []
    for y, x in pts:
        nv = np.array([gy[y, x], gx[y, x]])
        nv = nv / max(np.linalg.norm(nv), 1e-9)
        a_, b_ = np.rint([y, x] + 6 * nv).astype(int), np.rint([y, x] - 6 * nv).astype(int)
        if not (2 <= a_[0] < H - 2 and 2 <= a_[1] < W - 2 and 2 <= b_[0] < H - 2 and 2 <= b_[1] < W - 2):
            continue
        med = lambda X, p: np.median(X[p[0] - 2:p[0] + 3, p[1] - 2:p[1] + 3].reshape(-1, 3), 0)
        dR, dRt = med(R, a_) - med(R, b_), med(sc["logR"], a_) - med(sc["logR"], b_)
        dL = med(L, a_) - med(L, b_)
        dLt = (np.median(sc["a"][a_[0] - 2:a_[0] + 3, a_[1] - 2:a_[1] + 3]) - np.median(sc["a"][b_[0] - 2:b_[0] + 3, b_[1] - 2:b_[1] + 3])) * N
        if cn(dRt) > 1e-6:
            mr.append(cn(dR) / cn(dRt))
            ml.append(cn(dL - dLt))
    out["coinciding_points"] = len(mr)
    out["coinciding_material_kept"] = float(np.median(mr)) if mr else None
    out["coinciding_shadow_err"] = float(np.median(ml)) if ml else None
    out["override_samples"] = int(smp["override"].sum())
    out["samples_used"] = int((smp["omega"] > 0).sum())
    out["pass"] = bool(out["pass"] and out["shadow2_err"] <= 0.05 and mr and out["coinciding_material_kept"] >= 0.9 and out["coinciding_shadow_err"] <= 0.05
                       and int(sc["stretch"].sum()) >= 40)
    out["stretch_px"] = int(sc["stretch"].sum())
    print("PHASE7J-SYNTH", json.dumps(out))
    assert out["pass"], out
