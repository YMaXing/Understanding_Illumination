#!/usr/bin/env python3
"""Report tables, owner ruling 5c: the solver's b2 and its step-size bound, read-only (no solve, nothing changed).

training/training/pd_param.py @ d05f4ac (last change 0a9c422), ParamProblem.__init__:
    b2 = self.basis_norm2()                      # max over pixels of the largest eigenvalue of B_p^T B_p
    self.normK2 = max(NORM_K2, 8 * b2 + 2 * b2 + (b2 if self.mu else 0.0))    # NORM_K2 = 10.0 (pd_solver.py)
and for kind "an_bg" (B_p = [n_p, g], g = (1, 1, 1)/sqrt(3)):
    lam_max = 0.5 * ((|n|^2 + 1) + sqrt((|n|^2 - 1)^2 + 4 (n.g)^2)),  b2 = max_p lam_max.
pd_fast.solve (the GPU path every study solve uses: e2e_solve / pipeline_study, kind "an_bg", mu 0) takes
sigma = s / sqrt(Pf.normK2), tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma), Pf = the float32 ParamProblem.

This script computes b2 and normK2 = max(10, 10 b2) per image from the stored isd of the train and val bundles (80
images; test bundles are not opened), in float32 (as Pf) and float64 (as Pg), for the bundles
d_soft_conf.g_none.r_frozen and c_disc_conf.g_none.r_frozen (all80 manifests recorded in DECISIONS @ d05f4ac as
a764f86f... and 5a0d3ff7...) and a_cfg3.g_none.r_frozen; each bundle .npz is checked against its manifest's
SHA-256, and the isd is checked identical across the three bundles.
Output: report/derived/solver/B_solver_b2.{json,md} in the codebase-report worktree.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")
PS = PP.root("pipeline_study")
EV = PS / "eval"
OUTD = PP.REPO / "report" / "derived" / "solver"
NORM_K2 = 10.0
BUNDLES = {"d_soft_conf.g_none.r_frozen": "a764f86f", "c_disc_conf.g_none.r_frozen": "5a0d3ff7", "a_cfg3.g_none.r_frozen": None}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def b2_of(n, dt):
    n = n.astype(dt)
    g = (np.ones(3, dt) / np.sqrt(dt(3.0))).astype(dt)
    nn2 = (n ** 2).sum(-1)
    ng = (n * g).sum(-1)
    lam = dt(0.5) * ((nn2 + 1) + np.sqrt((nn2 - 1) ** 2 + 4 * ng ** 2))
    return float(lam.max()), float(nn2.min()), float(nn2.max()), float(ng.min()), float(ng.max())


def main():
    fails = []
    for p, pre in ((EV / "stage1_rerank60" / "results.json", "64087bd3e99c3f5aa01f"), (EV / "stage6" / "results.json", "0cbee1117ae97fe52dc5")):
        h = sha(p)
        print(f"input {p} sha256 {h} recorded {pre} {'MATCH' if h.startswith(pre) else 'DIFFERS'}")
        fails += [] if h.startswith(pre) else [str(p)]
    stems = sorted(json.loads((EV / "stage1_rerank60" / "results.json").read_text())["scopes"]["train"]["images"]) + \
        sorted(json.loads((EV / "stage6" / "results.json").read_text())["scopes"]["val"]["images"])
    assert len(stems) == 80
    mans = {}
    for b, pre in BUNDLES.items():
        mp = PS / "manifests" / f"{b}__all80.json"
        h = sha(mp)
        ok = pre is None or h.startswith(pre)
        print(f"input {mp} sha256 {h} recorded {pre or '(not recorded; npz checked against it only)'} {'MATCH' if ok else 'DIFFERS'}")
        fails += [] if ok else [str(mp)]
        mans[b] = json.loads(mp.read_text())["files"]
    res = {}
    for s in stems:
        isd = {}
        for b in BUNDLES:
            f = PS / "bundles" / b / f"{s}.npz"
            key = f"bundles/{b}/{s}.npz"
            if mans[b].get(key) != sha(f):
                fails.append(f"npz hash {b}/{s}")
            with np.load(f) as z:
                isd[b] = z["isd"]
        ref = isd["d_soft_conf.g_none.r_frozen"]
        if not all(np.array_equal(ref, v) for v in isd.values()):
            fails.append(f"isd differs across bundles {s}")
        b32, nmin, nmax, ngmin, ngmax = b2_of(ref, np.float32)
        b64 = b2_of(ref, np.float64)[0]
        res[s] = dict(b2_float32=b32, b2_float64=b64, normK2_float32=max(NORM_K2, 10 * b32), normK2_float64=max(NORM_K2, 10 * b64),
                      norm2_n_min=nmin, norm2_n_max=nmax, n_dot_g_min=ngmin, n_dot_g_max=ngmax)
    if fails:
        print("CHECK FAILED", fails[:20])
        sys.exit(1)
    print("CHECKS PASSED: 240 bundle npz files match their manifests; isd identical across the three bundles")
    # validation: the mixed-loss solve records store normK2 (pd_terms.solve_conv info); compare with
    # max(10, 8 b2 + 2 b2 + 64 k^2 b2) from this script's b2 and the record's own k (pd_terms.py @ 35c2973, D2_NORM2 64)
    worst, nchk = 0.0, 0
    for s in stems:
        f = PS / "runs" / "d_soft_conf.g_none.r_frozen.l_mix" / s / f"{s}_optimum.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        nk = r.get("conv", {}).get("info", {}).get("normK2")
        if nk is None:
            continue
        b2 = res[s]["b2_float32"]
        pred = max(NORM_K2, 10 * b2 + 64.0 * r["scale"]["k"] ** 2 * b2)
        worst = max(worst, abs(pred - nk) / nk)
        nchk += 1
    print(f"validation: mixed-loss records with normK2: {nchk}; max relative difference from the formula {worst}")
    if nchk and worst > 1e-5:
        print("VALIDATION FAILED")
        sys.exit(1)
    b = np.array([r["b2_float32"] for r in res.values()])
    k = np.array([r["normK2_float32"] for r in res.values()])
    ne10 = [s for s, r in res.items() if r["normK2_float32"] != NORM_K2]
    summ = dict(n_images=len(res), b2_min=float(b.min()), b2_median=float(np.median(b)), b2_max=float(b.max()),
                normK2_min=float(k.min()), normK2_max=float(k.max()), n_normK2_not_10=len(ne10),
                norm2_n_range=[min(r["norm2_n_min"] for r in res.values()), max(r["norm2_n_max"] for r in res.values())],
                n_dot_g_range=[min(r["n_dot_g_min"] for r in res.values()), max(r["n_dot_g_max"] for r in res.values())])
    out = dict(script=Path(__file__).name, summary=summ, per_image=res)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "B_solver_b2.json").write_text(json.dumps(out, indent=1))
    L = ["# Ruling 5c (derived): b2 and normK2 = max(10, 10 b2) per train / val image (kind an_bg, mu 0)", "",
         f"- images: {summ['n_images']}; b2 (float32, as Pf) min {summ['b2_min']}, median {summ['b2_median']}, max {summ['b2_max']}",
         f"- normK2 min {summ['normK2_min']}, max {summ['normK2_max']}; images with normK2 != 10: {summ['n_normK2_not_10']} of {summ['n_images']}",
         f"- |n|^2 range {summ['norm2_n_range'][0]} .. {summ['norm2_n_range'][1]}; n.g range {summ['n_dot_g_range'][0]} .. {summ['n_dot_g_range'][1]}",
         "", "| image | b2 (float32) | normK2 |", "|---|---|---|"]
    L += [f"| {s} | {r['b2_float32']} | {r['normK2_float32']} |" for s, r in res.items()]
    (OUTD / "B_solver_b2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:6]))
    for p in ("B_solver_b2.json", "B_solver_b2.md"):
        print(f"output {OUTD / p} sha256 {sha(OUTD / p)}")


if __name__ == "__main__":
    main()
