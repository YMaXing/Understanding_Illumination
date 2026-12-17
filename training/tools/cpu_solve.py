#!/usr/bin/env python3
"""CPU solver feasibility (branch cpu-solve): configuration 3's first-derivative solve (pd_fast.solve, kind an_bg, the
harness's arguments) and one Hessian solve (pd_terms.solve_fast), run on the CPU with torch.compile's C++/OpenMP backend.
The solver code is used unchanged; the only shim is torch.cuda.synchronize -> no-op (it is called unconditionally in
pd_fast.solve / pd_terms.solve_fast and fails with no GPU). Never writes under <Project>/pipeline_study/.

    training/tools/cpu_solve.sh solve --threads 8 --stems amir_adnan_005 --out DIR [--variant first|hessian] [--cap N]
    training/grade.sh tools/cpu_solve.py grade --cpu DIR --gpu DIR --stems ... --out FILE      (grader env)
"""

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is pd_param here)
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def guard_out(out):
    from training import common as CM
    ps = (PJ.root("pipeline_study")).resolve()
    o = Path(out).resolve()
    if o == ps or ps in o.parents:
        raise SystemExit(f"{o}: refused (nothing is written under {ps})")
    return o


def setup(a):
    """Threads, the synchronize shim, and the step mode: "compiled" (torch.compile as the GPU path uses it), "eager" (the
    same step functions, uncompiled) or "compiled" with Inductor's realize thresholds set (--realize N), which stops the
    CPU backend from inlining the whole step into one kernel."""
    import functools
    import torch
    torch.set_num_threads(a.threads)
    torch.cuda.synchronize = lambda *_, **__: None          # CPU: nothing to synchronise
    from training import pd_fast as PF
    from training import pd_terms as PT
    if a.mode == "eager":
        PF.compiled_bg = lambda: PF._step_bg
        PT.compiled_terms = lambda op: functools.partial(PT._step_terms, op=op)
    elif a.realize is not None:
        import torch._inductor.config as IC
        IC.realize_opcount_threshold = a.realize
        for k in ("realize_reads_threshold", "realize_acc_reads_threshold"):
            v = getattr(IC, k, None)
            setattr(IC, k, a.realize if v is None else min(v, a.realize))
    return torch


def cmd_solve(a):
    out = guard_out(a.out)
    torch = setup(a)
    import pipeline_study as PS
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from training import pd_terms as PT
    from phase7l_runs import DELTA, ETA, Q, S
    assert not torch.cuda.is_available()
    t_proc = time.time()
    recs = []
    for i, stem in enumerate(a.stems):
        t0 = time.time()
        torch.manual_seed(0)
        li, prov = PS.arm_inputs(dict(PS.C3_ARM), stem)
        img = PS.CANON_IMG / stem / "images" / f"{stem}.tif"
        K, IO, cfg = PS.CM.grader_modules()
        lI = IO.load_image(cfg, stem, path=img)["lI"]
        args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, 1.0, DELTA, ETA)
        t_read = time.time() - t0
        scale = None
        if a.variant == "first":
            Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
            Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cpu")
            r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=a.cap, alt_every=None, snap=None)
        else:
            op = PT.VARIANTS[a.variant][2]
            xs = np.load(PS.SNAP / f"{stem}.npz")["x"].astype(np.float64)     # variant_scale's recipe, on CPU, not stored
            n = torch.as_tensor(li["n"].transpose(2, 0, 1).astype(np.float64))
            g = torch.as_tensor(PS.G3)[:, None, None]
            X = torch.as_tensor(xs)
            scale = PT.scale_k(X[0][None] * n + X[1][None] * g, torch.as_tensor(li["w"].astype(np.float64)), op)
            Pf = PT.TermProblem(*args, variant=a.variant, k=scale["k"], device="cpu", dtype=torch.float32)
            Pg = PT.TermProblem(*args, variant=a.variant, k=scale["k"], device="cpu")
            r = PT.solve_fast(Pf, Pg, s=S, tol=PD.TOL, cap=a.cap)
        x = r["x"].float().numpy()
        c = (r["ct"] * Pg.isq[:, None]).float().numpy()
        d = out / stem
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}_optimum.npz", x=x, c=c)
        rec = dict(stem=stem, variant=a.variant, mode=a.mode, realize=a.realize, threads=a.threads, torch_threads=torch.get_num_threads(), order=i, cap=a.cap,
                   it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], solve_seconds=r["seconds"],
                   compile_seconds=r["compile_seconds"], read_seconds=t_read, wall_seconds=time.time() - t0,
                   it_per_s=r["it"] / r["seconds"], scale=scale, gap_hist=r.get("hist"), H=int(li["w"].shape[0]),
                   W=int(li["w"].shape[1]), content_hash=prov["content_hash"], torch=torch.__version__,
                   tag=a.tag, t_start=t0, t_end=time.time(), pid=os.getpid())
        (d / f"{stem}_run.json").write_text(json.dumps(rec, indent=1, default=float))
        recs.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k not in ("gap_hist", "scale")}, default=float), flush=True)
    print(json.dumps(dict(process_wall=time.time() - t_proc, n=len(recs)), default=float), flush=True)


def cmd_profile(a):
    """Per-iteration time of configuration 3's step on CPU in the chosen mode (first call = compile, then --iters steps)."""
    torch = setup(a)
    import math
    import pipeline_study as PS
    from training import pd_fast as PF
    from training import pd_param as PP
    from phase7l_runs import DELTA, ETA, Q, S
    stem = a.stems[0]
    li, _ = PS.arm_inputs(dict(PS.C3_ARM), stem)
    K, IO, cfg = PS.CM.grader_modules()
    lI = IO.load_image(cfg, stem, path=PS.CANON_IMG / stem / "images" / f"{stem}.tif")["lI"]
    args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, 1.0, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cpu", dtype=torch.float32)
    sigma = S / math.sqrt(Pf.normK2)
    tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
    data, pad, crop = PF.padded_bg(Pf, tau, sigma, -Pf.lam * Pf.q, Pf.lam * (1 - Pf.q))
    st = pad(torch.zeros((2, Pf.H, Pf.W)), Pf.warm_c().float(), torch.zeros((3, Pf.H, Pf.W - 1)), torch.zeros((3, Pf.H - 1, Pf.W)),
             torch.zeros((Pf.N, 3)))
    res = dict(stem=stem, threads=a.threads, mode=a.mode, realize=a.realize, H=Pf.H, W=Pf.W, N=Pf.N, R=Pf.R, padded={k: list(v.shape) for k, v in zip(
        ("n", "g3", "ne", "ge", "idx", "lab", "isq", "b", "ax", "ay", "wx", "wy", "sc", "labk"), data)})
    t0 = time.time()
    f = PF.compiled_bg()
    s = f(*st, *data)
    res["first_call_s"] = time.time() - t0
    for nm in (a.mode,):
        t0 = time.time()
        for _ in range(a.iters):
            s = f(*s, *data)
        res[f"{nm}_s_per_it"] = (time.time() - t0) / a.iters
        print(nm, res[f"{nm}_s_per_it"], flush=True)
    print(json.dumps(res, indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


def cmd_compare(a):
    """max |Δ log R| and |Δ log L| (log R = log I − log L, same log I, so these are equal up to rounding) vs GPU x."""
    from training import common as CM
    import pipeline_study as PS
    res = dict(tolerance=PS.TOL_LOGR, per_image={})
    for s in a.stems:
        xc = np.load(Path(a.cpu) / s / f"{s}_optimum.npz")["x"]
        xg = np.load(Path(a.gpu) / s / f"{s}_optimum.npz")["x"]
        n = CM.loss_inputs(str(PS.C3B), s)["n"]
        Rc, Lc = PS.log_RL(s, xc, n)
        Rg, Lg = PS.log_RL(s, xg, n)
        res["per_image"][s] = dict(x_max_abs=float(np.abs(xc.astype(np.float64) - xg).max()),
                                   log_R_max_abs=float(np.abs(Rc - Rg).max()), log_L_max_abs=float(np.abs(Lc - Lg).max()))
    res["pass"] = all(v["log_R_max_abs"] <= PS.TOL_LOGR and v["log_L_max_abs"] <= PS.TOL_LOGR for v in res["per_image"].values())
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_grade(a):
    """Graded pairs (pipeline_study.grade_rows) for the CPU x vs the GPU x: elig / fail / bin at 0.10 and 0.30."""
    import pipeline_study as PS
    stems = list(a.stems)
    _, G = PS.grade_rows(lambda s: Path(a.gpu) / s / f"{s}_optimum.npz", stems)
    _, C = PS.grade_rows(lambda s: Path(a.cpu) / s / f"{s}_optimum.npz", stems)
    G, C = {r["id"]: r for r in G}, {r["id"]: r for r in C}
    res = dict(n_gpu=len(G), n_cpu=len(C), same_ids=set(G) == set(C))
    for t in ("0.10", "0.30"):
        keys = [f"elig_{t}", f"fail_{t}", f"bin_{t}"]
        diff = [dict(id=i, fields=[k for k in keys if C[i][k] != G[i][k]]) for i in G if i in C and any(C[i][k] != G[i][k] for k in keys)]
        res[f"tau_{t}"] = dict(n_pairs_changed=len(diff), changed=diff)
    res["nL_max_abs"] = float(max(abs(C[i]["nL"] - G[i]["nL"]) for i in G if i in C))
    res["nR_max_abs"] = float(max(abs(C[i]["nR"] - G[i]["nR"]) for i in G if i in C))
    res["pass"] = res["same_ids"] and all(res[f"tau_{t}"]["n_pairs_changed"] == 0 for t in ("0.10", "0.30"))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("solve")
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--stems", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="first", choices=["first", "hessian", "laplacian", "mix"])
    p.add_argument("--cap", type=int, default=20000)
    p.add_argument("--tag", default="")
    p.add_argument("--mode", default="compiled", choices=["compiled", "eager"])
    p.add_argument("--realize", type=int, default=None)
    p = sub.add_parser("profile")
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--stems", nargs="+", required=True)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--mode", default="compiled", choices=["compiled", "eager"])
    p.add_argument("--realize", type=int, default=None)
    p.add_argument("--out", required=True)
    for nm in ("compare", "grade"):
        p = sub.add_parser(nm)
        p.add_argument("--cpu", required=True)
        p.add_argument("--gpu", required=True)
        p.add_argument("--stems", nargs="+", required=True)
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd != "solve":
        guard_out(a.out)
    dict(solve=cmd_solve, profile=cmd_profile, compare=cmd_compare, grade=cmd_grade)[a.cmd](a)


if __name__ == "__main__":
    main()
