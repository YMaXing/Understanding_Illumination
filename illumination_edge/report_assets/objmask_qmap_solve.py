"""Configuration 3 solve with a per-pixel anchor quantile (owner 2026-12-15, combo arm b; counterfactual, information
only; torch env, GPU; the training code is not modified):

    <Project>/codebase/training/run.sh <abs path of this file> <abs path of jobs_q.json>

Each job: {"name", "stem", "lam", "out", "regions": [npz, key], "w": [npz, key], "qmap": [npz, key]} (objmask_combo_jobs.py).
The solve is e2e_solve.solve_stem's (kind an_bg, the stored bundle's loss inputs with regions and w replaced, eligible as
stored, delta, eta, s, tolerance and the 20,000 cap as stored, the canonical image), with one change: the pinball quantile
is a per-eligible-pixel vector q_p = qmap[p] instead of the scalar 0.95. In the Condat-Vu iteration q enters only the
dual box of the material term, y2_p in [-lam q_p, lam (1 - q_p)] (pd_fast._step_bg's clamp); here that clamp takes
per-pixel bounds (a copy of _step_bg with tensor bounds), and the float64 problem used for the gap certificate and the
objective carries q as an (N, 1) tensor (ParamProblem's pinball, repair_y2 and gap use it elementwise). The anchor warm
start uses, per region, the q of the majority of its eligible pixels. Parity: with q_p = 0.95 everywhere this must
reproduce the corresponding scalar-q solve (checked by objmask_combo_report.py).
Per-pixel lambda (owner 2026-12-15, lambda_in sweep; METRICS.md "Scaled material weight inside rigid-object masks"):
an optional job key "lammap": [npz, key] gives lambda_p per pixel (default 1). The dual box becomes
[-lam lambda_p q_p, lam lambda_p (1 - q_p)]; in the float64 problem the pinball sum is weighted by lam lambda_p (with the
problem's own lam set to 1) and the dual repair uses the same per-pixel box. Without "lammap" the solve is as before.
GPU wait: mt_common.yield_gpu (free memory >= need; never while a pipeline-study worker runs). Resumes (skips done jobs).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

sys.path.insert(0, str(MT.CB / "training"))
sys.path.insert(0, str(MT.CB / "training" / "tools"))
import e2e_solve as ES  # noqa: E402

CANON = MT.CB / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"


def main():
    import torch
    from training import loss as LS
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    CM = ES.CM

    def step_q(x, ct, yx, yy, y2, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, lo_t, hi_t):
        kq, ke, tau, sigma = sc[0], sc[1], sc[2], sc[3]
        _, H, W = x.shape

        def Lmap(z):
            return z[0][None] * n + z[1][None] * g3

        def LT(u):
            return torch.stack([(u * n).sum(0), (u * g3).sum(0)])

        def D(l):
            return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]

        def DT(zx, zy):
            g = torch.zeros_like(n)
            g[:, :, 1:] += zx
            g[:, :, :-1] -= zx
            g[:, 1:, :] += zy
            g[:, :-1, :] -= zy
            return g

        ga = torch.stack([torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ne).sum(1))[:H * W].reshape(H, W),
                          torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ge).sum(1))[:H * W].reshape(H, W)])
        R_, C_ = ct.shape
        gc = torch.zeros((R_ * PD.REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, PD.REP, C_).sum(1) * isq[:, None]
        zx, zy = D(Lmap(x))
        fg = kq * LT(DT(wx * zx, wy * zy)) + ke * x
        x_new = x - tau * (fg + LT(DT(yx, yy)) + ga)
        ct_new = ct - tau * gc
        xb, cb = 2 * x_new - x, 2 * ct_new - ct
        zx, zy = D(Lmap(xb))
        yx = PD._prox_charb_conj(yx + sigma * zx, ax, sigma)
        yy = PD._prox_charb_conj(yy + sigma * zy, ay, sigma)
        Lb = Lmap(xb).reshape(3, -1)
        v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
        y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo_t), hi_t)
        return x_new, ct_new, yx, yy, y2

    f = torch.compile(step_q, fullgraph=True, dynamic=False)
    jobs = json.loads(Path(sys.argv[1]).read_text())
    for j in jobs:
        stem = MT.split_guard(j["stem"])
        out = Path(j["out"])
        if (out / f"{stem}_optimum.json").exists():
            print("skip (done)", j["name"], flush=True)
            continue
        MT.yield_gpu()
        img = CANON / stem / "images" / f"{stem}.tif"
        assert MT.sha(img) == MT.sha(MT.image_path(stem)), stem
        t0 = time.time()
        torch.manual_seed(0)
        li = CM.loss_inputs(str(MT.bundle_dir("cfg3", stem).resolve()), stem)
        rep = {k: np.load(j[k][0])[j[k][1]] for k in ("regions", "w")}
        qmap = np.load(j["qmap"][0])[j["qmap"][1]].astype(np.float64)
        lammap = np.load(j["lammap"][0])[j["lammap"][1]].astype(np.float64) if j.get("lammap") else np.ones_like(qmap)
        assert rep["regions"].shape == li["regions"].shape and rep["w"].shape == li["w"].shape == qmap.shape == lammap.shape
        regions, w = rep["regions"].astype(np.int64), rep["w"].astype(li["w"].dtype)
        K, IO, cfg = CM.grader_modules()
        lI = IO.load_image(cfg, stem, path=img)["lI"]
        lam = float(j["lam"])
        args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), w, regions, li["eligible"], 0.95, lam, ES.DELTA, ES.ETA)
        Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        qe = torch.as_tensor(qmap.reshape(-1), device="cuda")[Pg.idx]                       # (N,) per eligible pixel
        # warm start: per region, the q of the majority of its eligible pixels
        nhalf = torch.zeros(Pg.R, dtype=torch.float64, device="cuda").index_add_(0, Pg.lab, (qe < 0.75).double())
        q_reg_low = nhalf > 0.5 * Pg.Nr
        c_hi = LS.region_order_stat(Pg.b, Pg.lab, Pg.R, 0.95)
        c_lo = LS.region_order_stat(Pg.b, Pg.lab, Pg.R, 0.5)
        warm = torch.where(q_reg_low[:, None], c_lo, c_hi) * torch.sqrt(Pg.Nr)[:, None]
        le = (lam * torch.as_tensor(lammap.reshape(-1), device="cuda")[Pg.idx])[:, None].to(torch.float64)   # lam * lambda_p, (N, 1)
        Pg.q = qe[:, None].to(torch.float64)                                               # gap / objective / repair elementwise
        Pg.lam = 1.0                                                                       # the weight lives in le

        def pinball_sum(v, Pg=Pg, le=le):
            return (le * LS.pinball(Pg.b - v, Pg.q)).sum()

        def repair_y2(y2, Pg=Pg, le=le):
            lo, hi = -le * Pg.q, le * (1 - Pg.q)
            s_ = torch.zeros((Pg.R, Pg.C), dtype=y2.dtype, device=y2.device).index_add_(0, Pg.lab, y2)
            sp = s_[Pg.lab]
            slack = torch.where(sp > 0, y2 - lo, hi - y2)
            tot = torch.zeros_like(s_).index_add_(0, Pg.lab, slack)
            frac = torch.clamp(s_.abs() / tot.clamp_min(1e-30), max=1.0)
            return y2 - torch.sign(sp) * slack * frac[Pg.lab]
        Pg.pinball_sum = pinball_sum
        Pg.repair_y2 = repair_y2
        t_setup = time.time() - t0
        sigma = ES.S / math.sqrt(Pf.normK2)
        tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
        data, pad, crop = PF.padded_bg(Pf, tau, sigma, -lam * 0.95, lam * 0.05)
        x = torch.zeros((2, Pf.H, Pf.W), dtype=Pf.dt, device="cuda")
        ct = warm.to(Pf.dt)
        yx = torch.zeros((3, Pf.H, Pf.W - 1), dtype=Pf.dt, device="cuda")
        yy = torch.zeros((3, Pf.H - 1, Pf.W), dtype=Pf.dt, device="cuda")
        y2 = torch.zeros((Pf.N, 3), dtype=Pf.dt, device="cuda")
        st = pad(x, ct, yx, yy, y2)
        Np = st[4].shape[0]
        lo_t = torch.full((Np, 1), -lam * 0.95, dtype=Pf.dt, device="cuda")
        hi_t = torch.full((Np, 1), lam * 0.05, dtype=Pf.dt, device="cuda")
        lo_t[:Pf.N, 0] = (-le[:, 0] * qe).to(Pf.dt)
        hi_t[:Pf.N, 0] = (le[:, 0] * (1 - qe)).to(Pf.dt)
        d64 = lambda t: t.to(torch.float64)  # noqa: E731
        tc = time.time()
        f(*tuple(t.clone() for t in st), *data, lo_t, hi_t)
        torch.cuda.synchronize()
        compile_s = time.time() - tc
        t1 = time.time()
        it, G = 0, None
        while it < ES.FROZEN_CAP:
            st = f(*st, *data, lo_t, hi_t)
            it += 1
            if it % 1000 == 0 or it == ES.FROZEN_CAP:
                xc, ctc, yxc, yyc, y2c = crop(*st)
                y3 = torch.zeros((3, Pg.H, Pg.W), dtype=torch.float64, device="cuda")
                G = Pg.gap_tight(d64(xc), d64(ctc), d64(yxc), d64(yyc), d64(y2c), y3)
                if G["rel"] <= PD.TOL:
                    break
        torch.cuda.synchronize()
        xc, ctc, *_ = crop(*st)
        x64, ct64 = d64(xc), d64(ctc)
        ob = Pg.objective(x64, ct64)
        xn = x64.cpu().numpy()
        logL = xn[0][..., None] * li["n"].astype(np.float64) + xn[1][..., None] * ES.G3
        logR = lI - logL
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{stem}_optimum.npz", x=xn.astype(np.float32), c=(ct64 * Pg.isq[:, None]).float().cpu().numpy(),
                            log_R=logR.astype(np.float32), log_L=logL.astype(np.float32))
        rec = dict(stem=stem, model="an_bg", q="per-pixel map", q_inside_values=sorted(set(np.unique(qmap).round(4).tolist())), lam=lam,
                   lambda_map_values=sorted(set(np.unique(lammap).round(4).tolist())), lammap_sha256=MT.sha_arr(lammap),
                   s=ES.S, delta=ES.DELTA, eta=ES.ETA, cap=ES.FROZEN_CAP, it=it, converged=bool(G["rel"] <= PD.TOL), gap_rel=G["rel"],
                   P_over_N=ob["total"], S=ob["S"], M=ob["M"], seconds=time.time() - t1, compile_seconds=compile_s, setup_seconds=t_setup,
                   job=j, replaced={k: MT.sha_arr(v) for k, v in rep.items()}, qmap_sha256=MT.sha_arr(qmap), image=str(img))
        (out / f"{stem}_optimum.json").write_text(json.dumps(rec, indent=1, default=float))
        print(j["name"], "it", it, "gap %.2e" % G["rel"], "P/N %.6f" % ob["total"], "%.0fs" % (time.time() - t0), flush=True)
        del Pf, Pg
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
