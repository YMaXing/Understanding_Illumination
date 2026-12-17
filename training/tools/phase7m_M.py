#!/usr/bin/env python3
"""Phase 7m Part M (METRICS.md "Phase 7m, Part M"): from raw image to optimum, measured. Train + val only.

    taskset -c 0-3 training/grade.sh tools/phase7m_M.py repro            # item 1: runner on the 5, compared (grader env)
    taskset -c 0-3 training/grade.sh tools/phase7m_M.py time80           # item 2: runner on all 80, timed and compared
    taskset -c 0-3 training/grade.sh tools/phase7m_M.py batch            # item 2: the two GPU stages in batch over the 80
    taskset -c 0-3 training/run.sh   tools/phase7m_M.py iters            # item 3: 60k solves with snapshots (torch env)
    taskset -c 0-3 training/run.sh   tools/phase7m_M.py check5k          # item 3: separate cap-5,000 solves on 3 images
    taskset -c 0-3 training/grade.sh tools/phase7m_M.py grade_iters      # item 3: grading per cap
    taskset -c 0-3 training/grade.sh tools/phase7m_M.py posthoc          # amended E: configuration 3 − base on val (post hoc)
Every subcommand takes --config base|cfg3 (default cfg3, the frozen method; METRICS.md "Part M, amended"). Writes
outputs/phase7m/M/ (base: e2e/, iters/, *.json; configuration 3: e2e_cfg3/, iters_cfg3/, *_cfg3.json).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is another module here)
_PROJ = str(PJ.root("project")) + "/"  # worker processes run scripts under the project folder

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

OUT = CM.OUT / "phase7m" / "M"
E2E = OUT / "e2e"
RUN_C = CM.OUT / "phase7l" / "runs" / "C_an_bg__illum_only__lam1"
ARM = "illum_only_regions_v1"
SEED = 20261130
CAPS = (5000, 10000, 20000, 30000, 40000, 60000)
TOL_LOGR = 1e-3
G3 = np.ones(3) / np.sqrt(3)
X084 = "taiwei_cui_084"
CFGS = {"base": dict(e2e=OUT / "e2e", runs=RUN_C, bundle=CM.BUNDLES / ARM, iters=OUT / "iters", sfx=""),
        "cfg3": dict(e2e=OUT / "e2e_cfg3", runs=CM.OUT / "phase7m" / "L" / "runs" / "soft_score_merger_b4_g0.5",
                     bundle=CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5", iters=OUT / "iters_cfg3",
                     sfx="_cfg3")}
C = dict(CFGS["cfg3"], name="cfg3")
ITER_CANDIDATES = (5000, 10000, 20000, 30000)
ITER_TOL = 0.005


def five():
    tr = sorted(CM.stems("train"))
    return [tr[i] for i in sorted(np.random.default_rng(SEED).choice(len(tr), 5, replace=False))]


def edge():
    if str(CM.EDGE) not in sys.path:
        sys.path.insert(0, str(CM.EDGE))
    from edge_pipeline import sources as SRC
    from edge_pipeline.aux_inputs import set_of
    return SRC, set_of


def sub_env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e.update(PYTHONDONTWRITEBYTECODE="1", UV_OFFLINE="1", UV_FROZEN="1", UV_NO_SYNC="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return e


def run_runner(stem, img):
    W = C["e2e"] / stem
    if (W / f"{stem}_optimum.json").exists() and (W / "timing.json").exists():
        return
    W.mkdir(parents=True, exist_ok=True)
    with open(W / "runner.log", "w") as f:
        r = subprocess.run(["taskset", "-c", "0-3", str(CM.EDGE / "run.sh"), "tools/e2e_optimum.py", str(img), "--out", str(W),
                            "--config", C["name"], "--cap", "40000"],          # the registered Part M runs: cap 40,000
                           env=sub_env(), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"{stem}: runner failed; see {W / 'runner.log'}")


# ---------------------------------------------------------------- comparison
def cmp_arrays(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(equal=False, note=f"{a.dtype}{a.shape} vs {b.dtype}{b.shape}")
    if a.tobytes() == b.tobytes():
        return dict(equal=True)
    if a.dtype.kind in "fc":
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        return dict(equal=False, max_abs=float(np.nanmax(d)), n_diff=int((d > 0).sum()), n=int(d.size))
    return dict(equal=False, n_diff=int((a != b).sum()), n=int(a.size))


def cmp_npz(p_new, p_old):
    with np.load(p_new) as zn, np.load(p_old) as zo:
        kn, ko = set(zn.files), set(zo.files)
        out = {k: cmp_arrays(zn[k], zo[k]) for k in sorted(kn & ko)}
    return dict(all_equal=all(v["equal"] for v in out.values()) and kn == ko, keys_only_new=sorted(kn - ko),
                keys_only_saved=sorted(ko - kn), arrays={k: v for k, v in out.items() if not v["equal"]}, n_arrays=len(out))


def compare(stem):
    import cv2
    SRC, set_of = edge()
    setname = set_of(stem)
    sc = SRC.set_config(setname)
    W = C["e2e"] / stem
    probe_old = (SRC.FRESH / "step_probe" if setname == SRC.FRESH_SET else SRC.IE_OUT / "walkthrough" / "cache" / "step") / f"{stem}_step.npz"
    pairs = dict(raw=(W / "det" / "step_raw" / f"{stem}.npz", Path(sc["raw"]) / f"{stem}.npz"),
                 probe=(W / "probe" / f"{stem}_step.npz", probe_old),
                 geom=(W / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.npz", Path(sc["geom"]) / f"{stem}.npz"),
                 export=(W / "export" / f"{stem}.npz", SRC.export_dir(setname) / f"{stem}.npz"),
                 s1=(W / "regions" / "s1" / "h0.5_a16" / f"{stem}.npz", CM.EDGE / "outputs" / "regions" / "s1" / "h0.5_a16" / f"{stem}.npz"),
                 bundle=(W / "bundle" / f"{stem}.npz", C["bundle"] / f"{stem}.npz"))
    if C["name"] == "cfg3":
        pairs |= dict(v1bundle=(W / "bundle_v1" / f"{stem}.npz", CM.BUNDLES / ARM / f"{stem}.npz"),
                      rho=(W / "rho" / f"{stem}.npz", CM.EDGE / "outputs" / "phase8d_rev" / "rho" / f"{stem}.npz"),
                      cscore=(W / "cscores" / f"{stem}.npz", CM.EDGE / "outputs" / "phase8f" / "cscores" / f"{stem}.npz"))
    res = dict(stem=stem, set=setname)
    a = cv2.imread(str(W / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    b = cv2.imread(str(sc["isd"][stem]), cv2.IMREAD_UNCHANGED)
    res["isd"] = dict(all_equal=bool(a.tobytes() == b.tobytes() and a.shape == b.shape), arrays={"isd": cmp_arrays(a, b)})
    for k, (pn, po) in pairs.items():
        res[k] = cmp_npz(pn, po)
    bj_new = json.loads((W / "bundle" / f"{stem}.json").read_text())
    bj_old = json.loads((C["bundle"] / f"{stem}.json").read_text())
    res["bundle"]["content_hash_equal"] = bj_new["content_hash"] == bj_old["content_hash"]
    res["bundle"]["provenance_inputs_differing"] = sorted(k for k in bj_old["provenance"]["inputs"]
                                                          if bj_new["provenance"]["inputs"].get(k) != bj_old["provenance"]["inputs"][k])
    xn = np.load(W / f"{stem}_optimum.npz")
    xo = np.load(C["runs"] / f"{stem}.npz")["x"]
    res["x"] = cmp_arrays(xn["x"], xo)
    n_old = CM.read_bundle(str(C["bundle"]), stem)["isd"].astype(np.float64)
    lI = CM.log_I(stem)
    x64 = xo.astype(np.float64)
    logR_old = lI - (x64[0][..., None] * n_old + x64[1][..., None] * G3)
    xx = xn["x"].astype(np.float64)
    n_new = np.load(W / "bundle" / f"{stem}.npz")["isd"].astype(np.float64)
    logR_new = lI - (xx[0][..., None] * n_new + xx[1][..., None] * G3)
    res["log_R_max_abs"] = float(np.abs(logR_new - logR_old).max())
    jn = json.loads((W / f"{stem}_optimum.json").read_text())
    jo = json.loads((C["runs"] / f"{stem}.json").read_text())
    res["P_over_N"] = dict(new=jn["P_over_N"], saved=jo["P_over_N"], it_new=jn["it"], it_saved=jo["it"])
    res["stages_bitwise"] = {k: res[k]["all_equal"] for k in ["isd", *pairs]}
    res["pass"] = bool(res["x"]["equal"] or res["log_R_max_abs"] <= TOL_LOGR)
    return res


def image_of(stem):
    SRC, set_of = edge()
    return Path(SRC.set_config(set_of(stem))["img"][stem])


def cmd_repro(a):
    out = []
    for s in five():
        run_runner(s, image_of(s))
        out.append(compare(s))
        print(s, "pass" if out[-1]["pass"] else "FAIL", out[-1]["stages_bitwise"], "x equal", out[-1]["x"]["equal"],
              "max|dlogR| %.2e" % out[-1]["log_R_max_abs"], flush=True)
    R = dict(stems=five(), tolerance_log_R=TOL_LOGR, all_pass=all(r["pass"] for r in out), per_image=out)
    (OUT / f"repro{C['sfx']}.json").write_text(json.dumps(R, indent=1, default=float))
    print("all pass:", R["all_pass"], flush=True)
    if not R["all_pass"]:
        raise SystemExit("reproduction check FAILED: Part M stops here")


def cmd_time80(a):
    if not json.loads((OUT / f"repro{C['sfx']}.json").read_text())["all_pass"]:
        raise SystemExit("the reproduction check has not passed")
    stems = CM.stems("train") + CM.stems("val")
    for k, s in enumerate(stems):
        t0 = time.time()
        run_runner(s, image_of(s))
        print(k + 1, len(stems), s, "%.0fs" % (time.time() - t0), flush=True)
    rows, comp = [], []
    for s in stems:
        T = json.loads((C["e2e"] / s / "timing.json").read_text())
        J = json.loads((C["e2e"] / s / f"{s}_optimum.json").read_text())
        rows.append(dict(stem=s, stages={k: v["seconds"] for k, v in T["stages"].items()}, total=T["total_seconds"],
                         solve_iter_s=J["seconds"], solve_compile_s=J["compile_seconds"], solve_setup_s=J["setup_seconds"],
                         solve_import_s=J["import_seconds"], it=J["it"]))
        comp.append(compare(s))
    stages = list(rows[0]["stages"])
    q = lambda v: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(np.mean(v)))
    T0 = json.loads((C["e2e"] / stems[0] / "timing.json").read_text())["stages"]
    S = dict(n=len(rows), per_stage={k: dict(**q([r["stages"][k] for r in rows]), device=T0[k]["device"], learned=T0[k]["learned"]) for k in stages},
             total=q([r["total"] for r in rows]),
             solve_split={k: q([r[k] for r in rows]) for k in ("solve_import_s", "solve_setup_s", "solve_compile_s", "solve_iter_s")},
             reproduction=dict(n_x_equal=sum(c["x"]["equal"] for c in comp), n_pass=sum(c["pass"] for c in comp),
                               max_log_R_max_abs=max(c["log_R_max_abs"] for c in comp),
                               stage_bitwise={k: sum(c["stages_bitwise"][k] for c in comp) for k in comp[0]["stages_bitwise"]}))
    (OUT / f"time80{C['sfx']}.json").write_text(json.dumps(dict(summary=S, per_image=rows, comparison=comp), indent=1, default=float))
    print(json.dumps(S, indent=1, default=float), flush=True)


def cmd_batch(a):
    """The two GPU stages once over all 80 in one process each (one-time costs)."""
    stems = CM.stems("train") + CM.stems("val")
    B = OUT / "batch"
    imgs = B / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    for s in stems:
        l = imgs / f"{s}.tif"
        if not l.exists():
            l.symlink_to(image_of(s))
    LC, GR = CM.CODEBASE / "log_chromaticity", CM.CODEBASE / "geometry" / "dedicated"
    res = {}
    for nm, cmd, cwd in (("isd", ["uv", "run", "--offline", "--frozen", "--project", str(LC), "python", str(LC / "make_isd_and_logchroma.py"),
                                  str(imgs), str(B / "isd"), "--no-preview", "--device", "cuda"], LC),
                         ("geom", ["uv", "run", "--offline", "--frozen", "python", "-m", "illum_baseline", "infer", "-i", str(imgs),
                                   "-o", str(B / "geom"), "--no-viz"], GR)):
        t0 = time.time()
        with open(B / f"{nm}.log", "w") as f:
            r = subprocess.run(["taskset", "-c", "0-3", *cmd], cwd=cwd, env=sub_env(), stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f"batch {nm} failed")
        res[nm] = dict(total_s=time.time() - t0, n=len(stems), per_image_amortised_s=(time.time() - t0) / len(stems))
        print(nm, res[nm], flush=True)
    (OUT / "batch.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- item 3 (torch env)
def solve_one(stem, cap, snaps, cb_dir=None):
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S
    torch.manual_seed(0)
    li = CM.loss_inputs(str(C["bundle"]), stem)
    args = (CM.log_I(stem).transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, 1.0, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
    Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
    PF.SNAPS = tuple(snaps)
    snap_rec, cb_time = {}, [0.0]

    def cb(it, x64, c64):
        torch.cuda.synchronize()
        t_in = time.time()
        ob = Pg.objective(x64, c64 / Pg.isq[:, None])
        snap_rec[it] = dict(t_abs=t_in, cb_before=cb_time[0], P_over_N=float(ob["total"]),
                            x=x64.float().cpu().numpy(), c=c64.float().cpu().numpy())
        cb_time[0] += time.time() - t_in

    r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=cap, alt_every=None, snap=cb if snaps else None)
    t_ret = time.time()
    t0 = t_ret - r["seconds"]
    ob = Pg.objective(r["x"], r["ct"])
    final = dict(x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy(), P_over_N=float(ob["total"]))
    gaps = {h["it"]: h["rel"] for h in r["hist"]}
    out = {}
    for c in snaps or [cap]:
        if c in snap_rec:
            s = snap_rec[c]
            out[c] = dict(x=s["x"], c=s["c"], P_over_N=s["P_over_N"], it=c, gap_rel=gaps.get(c), converged=False,
                          seconds=s["t_abs"] - t0 - s["cb_before"])
        else:                                                  # stopped earlier (converged) or c == cap without snapshot
            out[c] = dict(x=final["x"], c=final["c"], P_over_N=final["P_over_N"], it=r["it"], gap_rel=r["gap"]["rel"],
                          converged=r["converged"], seconds=r["seconds"] - cb_time[0])
    if r["converged"]:
        for c in out:
            if out[c]["it"] == r["it"]:
                out[c]["converged"] = True
    del Pf, Pg, Pp
    torch.cuda.empty_cache()
    return out, dict(compile_seconds=r["compile_seconds"], it_final=r["it"], converged=r["converged"])


def cmd_iters(a):
    stems = CM.stems("train") + CM.stems("val")
    D = C["iters"]
    for k, s in enumerate(stems):
        if (D / "meta" / f"{s}.json").exists():
            continue
        out, meta = solve_one(s, max(CAPS), CAPS)
        for c, v in out.items():
            d = D / f"cap_{c}"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{s}.npz", x=v["x"], c=v["c"])
        (D / "meta").mkdir(parents=True, exist_ok=True)
        rec = dict(stem=s, **meta, caps={str(c): {kk: vv for kk, vv in v.items() if kk not in ("x", "c")} for c, v in out.items()})
        sv = np.load(C["runs"] / f"{s}.npz")["x"]
        rec["cap40k_equals_saved"] = bool(out[40000]["x"].tobytes() == sv.tobytes())
        rec["cap40k_max_abs_x"] = float(np.abs(out[40000]["x"].astype(np.float64) - sv.astype(np.float64)).max())
        li = CM.loss_inputs(str(C["bundle"]), s)
        lI = CM.log_I(s)
        lr = lambda x: lI - (x[0].astype(np.float64)[..., None] * li["n"].astype(np.float64) + x[1].astype(np.float64)[..., None] * G3)
        rec["cap40k_max_abs_log_R"] = float(np.abs(lr(out[40000]["x"]) - lr(sv)).max())
        (D / "meta" / f"{s}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(stems), s, "it", meta["it_final"], "conv" if meta["converged"] else "    ", "40k==saved", rec["cap40k_equals_saved"],
              " ".join("%dk %.1fs" % (c // 1000, out[c]["seconds"]) for c in CAPS), flush=True)


def cmd_check5k(a):
    D = C["iters"]
    res = {}
    for s in five()[:3]:
        out, _ = solve_one(s, 5000, ())
        snap = np.load(D / "cap_5000" / f"{s}.npz")["x"]
        res[s] = dict(equal=bool(out[5000]["x"].tobytes() == snap.tobytes()),
                      max_abs=float(np.abs(out[5000]["x"].astype(np.float64) - snap.astype(np.float64)).max()))
        print(s, res[s], flush=True)
    (OUT / f"check5k{C['sfx']}.json").write_text(json.dumps(res, indent=1))


def cmd_grade_iters(a):
    import phase7l as P7
    import phase7m_Lgrade as LG
    import phase7m_part0 as P0
    import phase7m_unetgrade as UG
    import sweep_grade as SG
    D = C["iters"]
    stems = CM.stems("train") + CM.stems("val")
    meta = {s: json.loads((D / "meta" / f"{s}.json").read_text()) for s in stems}
    res = dict(caps=list(CAPS), by_cap={})
    G = {sp: P7.grader(sp, [0.10, 0.30]) for sp in ("train", "val")}
    triv = {}
    from core import baselines as BL
    for sp, g in G.items():
        triv[sp] = UG.rows_of(g.grade({s: BL.predict("all_R", g.log_I[s], g.cfg) for s in g.stems}))
    for c in CAPS:
        blk = {}
        for sp, g in G.items():
            rows = UG.rows_of(g.grade(UG.preds(g, D / f"cap_{c}", str(C["bundle"]))))
            blk[sp] = LG.block(rows, g.stems, g.cfg)
            if sp == "val":
                keep = [s for s in g.stems if s != X084]
                sub = [r for r in rows if r["rec"]["image"] != X084]
                blk["val_no084"] = LG.block(sub, keep, g.cfg)
                tv = triv["val"]
                blk["val_diff_vs_trivial"] = SG.paired_split_diff(P0.diff_rows(rows, 0.30), P0.diff_rows(tv, 0.30), sorted(g.stems), seed=0, B=2000)
                blk["val_no084_diff_vs_trivial"] = SG.paired_split_diff(
                    P0.diff_rows(sub, 0.30), P0.diff_rows([r for r in tv if r["rec"]["image"] != X084], 0.30), sorted(keep), seed=0, B=2000)
        gapP = [(meta[s]["caps"][str(c)]["P_over_N"] - meta[s]["caps"]["60000"]["P_over_N"]) / meta[s]["caps"]["60000"]["P_over_N"] for s in stems]
        gr = [meta[s]["caps"][str(c)]["gap_rel"] for s in stems]
        sec = [meta[s]["caps"][str(c)]["seconds"] for s in stems]
        res["by_cap"][str(c)] = dict(
            grades={k: v for k, v in blk.items()},
            loss_gap_to_60k=dict(median=float(np.median(gapP)), p90=float(np.percentile(gapP, 90)), max=float(np.max(gapP))),
            duality_gap_rel=dict(median=float(np.median(gr)), p90=float(np.percentile(gr, 90))),
            n_converged=sum(meta[s]["caps"][str(c)]["converged"] for s in stems),
            solve_seconds=dict(median=float(np.median(sec)), p90=float(np.percentile(sec, 90))))
        b = res["by_cap"][str(c)]
        print(c, "train τ* %.4f val τ* %.4f val-084 τ* %.4f | 0.10 train %.4f val %.4f | loss gap med %.2e | conv %d | %.1fs" % (
            b["grades"]["train"]["0.30"]["split"]["value"], b["grades"]["val"]["0.30"]["split"]["value"],
            b["grades"]["val_no084"]["0.30"]["split"]["value"], b["grades"]["train"]["0.10"]["split"]["value"],
            b["grades"]["val"]["0.10"]["split"]["value"], b["loss_gap_to_60k"]["median"], b["n_converged"], b["solve_seconds"]["median"]), flush=True)
    res["cap40k_equals_saved"] = sum(meta[s]["cap40k_equals_saved"] for s in stems)
    res["cap40k_max_abs_x"] = max(meta[s]["cap40k_max_abs_x"] for s in stems)
    res["cap40k_max_abs_log_R"] = max(meta[s]["cap40k_max_abs_log_R"] for s in stems)
    res["cap40k_within_tolerance"] = sum(meta[s]["cap40k_max_abs_log_R"] <= TOL_LOGR for s in stems)
    ref = {sp: res["by_cap"]["60000"]["grades"][sp]["0.30"]["split"]["value"] for sp in ("train", "val")}
    qual = [c for c in ITER_CANDIDATES
            if all(abs(res["by_cap"][str(c)]["grades"][sp]["0.30"]["split"]["value"] - ref[sp]) <= ITER_TOL for sp in ("train", "val"))]
    res["iteration_rule"] = dict(rule=f"smallest of {list(ITER_CANDIDATES)} with train and val Split at τ* within {ITER_TOL} of the 60k solve",
                                 qualifying=qual, selected=(qual[0] if qual else 40000), fallback_40000=not qual)
    res["compile_seconds"] = dict(median=float(np.median([meta[s]["compile_seconds"] for s in stems])))
    (OUT / f"iters{C['sfx']}.json").write_text(json.dumps(res, indent=1, default=float))


def cmd_posthoc(a):
    """Amended E (post hoc): paired val Split difference configuration 3 − base at τ* and 0.10, with and without 084,
    from Part L's optima."""
    import phase7l as P7
    import phase7m_part0 as P0
    import phase7m_unetgrade as UG
    import sweep_grade as SG
    g = P7.grader("val", [0.10, 0.30])
    rows = {nm: UG.rows_of(g.grade(UG.preds(g, CFGS[nm]["runs"], str(CFGS[nm]["bundle"])))) for nm in ("base", "cfg3")}
    out = {}
    for st, keep in (("val", sorted(g.stems)), ("val_no084", sorted(s for s in g.stems if s != X084))):
        sub = {nm: [r for r in rows[nm] if r["rec"]["image"] in set(keep)] for nm in rows}
        out[st] = {f"{t:.2f}": SG.paired_split_diff(P0.diff_rows(sub["cfg3"], t), P0.diff_rows(sub["base"], t), keep, seed=0, B=2000)
                   for t in (0.10, 0.30)}
    out["label"] = "post hoc (not a registered test)"
    (OUT / "posthoc_cfg3_minus_base.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float), flush=True)


# ---------------------------------------------------------------- Part M rulings (METRICS.md "Part M rulings")
FROZEN_CAP = 20000
STAGE_FILES = dict(isd="isd/{s}_isd.tiff", step="det/_step/{s}.npz", raw="det/step_raw/{s}.npz",
                   smm="det/step_minus_material/{s}.npz", probe="probe/{s}_step.npz", geom="geom/stage_b/geom_v1_1/{s}.npz",
                   export="export/{s}.npz", s1="regions/s1/h0.5_a16/{s}.npz", v1bundle="bundle_v1/{s}.npz", rho="rho/{s}.npz",
                   cscore="cscores/{s}.npz", bundle="bundle/{s}.npz")
CANON_DIRS = ("isd", "det", "probe", "geom", "export", "regions", "bundle_v1", "rho", "cscores", "bundle")


def cmp_file(a, b):
    import cv2
    if not (a.exists() and b.exists()):
        return dict(all_equal=False, note=f"missing: {a if not a.exists() else b}")
    if a.suffix == ".tiff":
        x, y = cv2.imread(str(a), cv2.IMREAD_UNCHANGED), cv2.imread(str(b), cv2.IMREAD_UNCHANGED)
        return dict(all_equal=bool(x.shape == y.shape and x.tobytes() == y.tobytes()))
    return cmp_npz(a, b)


def log_R(stem, x, bundle_dir):
    n = CM.read_bundle(str(bundle_dir), stem)["isd"].astype(np.float64)
    x = x.astype(np.float64)
    return CM.log_I(stem) - (x[0][..., None] * n + x[1][..., None] * G3)


def cmd_batchcmp(a):
    """Batch-mode outputs against the per-image runner's (bitwise, every pre-solve file) and the solve against the 20k
    snapshot (max |Δ log R| ≤ 1e-3). Reported only."""
    root = Path(a.root)
    stems = CM.stems("train") + CM.stems("val")
    rows = []
    for s in stems:
        r = dict(stem=s, stages={})
        for k, pat in STAGE_FILES.items():
            r["stages"][k] = cmp_file(root / s / pat.format(s=s), C["e2e"] / s / pat.format(s=s))["all_equal"]
        bj_a = json.loads((root / s / "bundle" / f"{s}.json").read_text())
        bj_b = json.loads((C["e2e"] / s / "bundle" / f"{s}.json").read_text())
        r["bundle_content_hash_equal"] = bj_a["content_hash"] == bj_b["content_hash"]
        xa = np.load(root / s / f"{s}_optimum.npz")["x"]
        xs = np.load(C["iters"] / f"cap_{FROZEN_CAP}" / f"{s}.npz")["x"]
        r["x_equal_snapshot"] = bool(xa.tobytes() == xs.tobytes())
        r["log_R_max_abs_vs_snapshot"] = float(np.abs(log_R(s, xa, root / s / "bundle") - log_R(s, xs, C["bundle"])).max())
        rows.append(r)
    S = dict(n=len(rows), stage_bitwise={k: sum(r["stages"][k] for r in rows) for k in STAGE_FILES},
             bundle_content_hash_equal=sum(r["bundle_content_hash_equal"] for r in rows),
             x_equal_snapshot=sum(r["x_equal_snapshot"] for r in rows),
             log_R_max_abs_vs_snapshot=max(r["log_R_max_abs_vs_snapshot"] for r in rows),
             solve_within_tolerance=sum(r["log_R_max_abs_vs_snapshot"] <= TOL_LOGR for r in rows))
    (OUT / "batchcmp_cfg3.json").write_text(json.dumps(dict(summary=S, per_image=rows), indent=1, default=float))
    print(json.dumps(S, indent=1), flush=True)


def cmd_determinism(a):
    """Two solves at the frozen cap (A, B): max |Δ log R| and pass/fail flips at τ* and 0.10 (METRICS.md "Part M rulings" 3)."""
    import phase7l as P7
    import phase7m_unetgrade as UG
    A, B = Path(a.a), Path(a.b)
    stems = CM.stems("train") + CM.stems("val")
    bc = json.loads((OUT / "batchcmp_cfg3.json").read_text())["summary"]
    if bc["stage_bitwise"]["bundle"] != len(stems):
        raise SystemExit("the batch bundles do not equal the gated bundles on all 80 (batchcmp)")
    for nm, root in (("A", A), ("B", B)):
        d = OUT / f"det_{nm}_x"
        d.mkdir(parents=True, exist_ok=True)
        for s in stems:
            np.savez_compressed(d / f"{s}.npz", x=np.load(root / s / f"{s}_optimum.npz")["x"])
    dl = {}
    for s in stems:
        xa, xb = (np.load(r / s / f"{s}_optimum.npz")["x"] for r in (A, B))
        dl[s] = dict(x_equal=bool(xa.tobytes() == xb.tobytes()),
                     log_R_max_abs=float(np.abs(log_R(s, xa, A / s / "bundle") - log_R(s, xb, A / s / "bundle")).max()))
    res = dict(cap=FROZEN_CAP, n=len(stems), n_x_equal=sum(v["x_equal"] for v in dl.values()),
               log_R_max_abs=max(v["log_R_max_abs"] for v in dl.values()),
               log_R_max_abs_median_over_images=float(np.median([v["log_R_max_abs"] for v in dl.values()])), flips={})
    for sp in ("train", "val"):
        g = P7.grader(sp, [0.10, 0.30])
        # n from the gated configuration-3 bundles: the batch bundles equal them array for array (batchcmp, required above)
        ra, rb = (UG.rows_of(g.grade(UG.preds(g, OUT / f"det_{nm}_x", str(C["bundle"])))) for nm in ("A", "B"))
        res["flips"][sp] = {}
        for t in (0.30, 0.10):
            n_el = n_fl = 0
            by_kind = {}
            for x, y in zip(ra, rb):
                if (x["rec"]["image"], x["rec"]["kind"], x["rec"].get("a"), x["rec"].get("b")) != (y["rec"]["image"], y["rec"]["kind"], y["rec"].get("a"), y["rec"].get("b")):
                    raise SystemExit("grader rows differ in order between A and B")
                if x["J"][t]["exclusions"] or y["J"][t]["exclusions"]:
                    continue
                n_el += 1
                f = bool(x["J"][t]["pass_wide"]) != bool(y["J"][t]["pass_wide"])
                n_fl += f
                k = by_kind.setdefault(x["rec"]["kind"], [0, 0])
                k[0] += 1
                k[1] += f
            res["flips"][sp][f"{t:.2f}"] = dict(n_eligible=n_el, n_flipped=n_fl, by_kind={k: dict(n=v[0], flipped=v[1]) for k, v in by_kind.items()})
    res["per_image"] = dl
    (OUT / "determinism_cfg3.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1), flush=True)


def cmd_detcache(a):
    """Item 4: the raw step-detector files, runner against the saved set caches: arrays in one file only, shared arrays."""
    SRC, set_of = edge()
    out = []
    for s in CM.stems("train") + CM.stems("val"):
        st = set_of(s)
        pn, po = C["e2e"] / s / "det" / "step_raw" / f"{s}.npz", Path(SRC.set_config(st)["raw"]) / f"{s}.npz"
        r = cmp_npz(pn, po)
        out.append(dict(stem=s, set=st, saved=str(po), only_runner=r["keys_only_new"], only_saved=r["keys_only_saved"],
                        shared_differing=sorted(r["arrays"]), n_shared=r["n_arrays"], identical=r["all_equal"]))
    S = {}
    for x in out:
        k = (x["set"], tuple(x["only_runner"]), tuple(x["only_saved"]), tuple(x["shared_differing"]))
        S.setdefault(" | ".join([k[0], "runner only: " + ",".join(k[1]), "saved only: " + ",".join(k[2]),
                                 "shared differing: " + ",".join(k[3])]), []).append(x["stem"])
    R = dict(n=len(out), n_identical=sum(x["identical"] for x in out), groups={k: dict(n=len(v), stems=v) for k, v in S.items()},
             per_image=out)
    (OUT / "detcache.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: (v if k != "groups" else {g: d["n"] for g, d in v.items()}) for k, v in R.items() if k != "per_image"}, indent=1))


def cmd_contention(a):
    """Batch timing (ruling 2): per stage, the other processes the 20-s monitor log (batch_cfg3_contention.log) shows
    with ≥ 20% CPU (ps lifetime average) or on the GPU inside the stage's window (end = its timing file's mtime, start
    = end − wall). Our own processes (the batch driver, its workers and their children) are left out."""
    import datetime as dt
    root = Path(a.root)
    T = json.loads((root / "batch_timing.json").read_text())["stages"]
    samples, cur = [], None
    for line in (OUT / "batch_cfg3_contention.log").read_text().splitlines():
        if len(line) == 8 and line[2] == ":" and line[5] == ":":
            cur = dict(t=line, procs=[], gpu=[])
            samples.append(cur)
        elif cur is not None and line.strip() and not line.strip().startswith("PID"):
            parts = line.split(None, 3)
            if "," in line and "MiB" in line:
                cur["gpu"].append(line.strip())
            elif len(parts) == 4 and parts[1].replace(".", "").isdigit():
                cur["procs"].append(dict(pid=parts[0], cpu=float(parts[1]), el=parts[2], args=parts[3]))
    mine = ("e2e_batch", "claude", "torch/_inductor", "compile_worker", "nvidia-smi")
    # The log cuts each ps line at 220 characters, so a worker whose interpreter path is long loses the script name;
    # such a line is ours when its pid is ever seen next to e2e_batch, or when the process started (sample time −
    # elapsed) within 30 s of the stage start with an absolute script path (the driver starts the worker that way).
    # Two monitors appended to the same log for part of the run, so some lines are fragments: a fragment whose pid is
    # one of ours is ours.
    ours = {p["pid"] for smp in samples for p in smp["procs"] if "e2e_batch" in p["args"]}

    def elapsed(e):
        d, _, hms = e.rpartition("-")
        x = [int(v) for v in hms.split(":")]
        while len(x) < 3:
            x.insert(0, 0)
        return (int(d) if d else 0) * 86400 + x[0] * 3600 + x[1] * 60 + x[2]
    out = {}
    for st, v in T.items():
        end = (root / f"_timing_{st}.json").stat().st_mtime
        start = end - v["wall_seconds"]
        day = dt.date.fromtimestamp(end)
        hits = {}
        for smp in samples:
            hh, mm, ss = map(int, smp["t"].split(":"))
            ts = dt.datetime.combine(day, dt.time(hh, mm, ss)).timestamp()
            if start <= ts <= end:
                for p in smp["procs"]:
                    try:
                        born = ts - elapsed(p["el"])
                    except ValueError:
                        born = None
                    worker = (born is not None and -2 <= born - start <= 30 and " " + _PROJ in p["args"]
                              and p["args"].startswith(_PROJ))
                    if p["pid"] in ours or worker:
                        continue
                    if p["cpu"] >= 20 and not any(m in p["args"] for m in mine):
                        hits.setdefault(p["args"][:140], set()).add(smp["t"])
                for g in smp["gpu"]:
                    if not any(m in g for m in mine):
                        hits.setdefault("GPU: " + g, set()).add(smp["t"])
        out[st] = dict(start=dt.datetime.fromtimestamp(start).strftime("%H:%M:%S"), end=dt.datetime.fromtimestamp(end).strftime("%H:%M:%S"),
                       n_samples=sum(start <= dt.datetime.combine(day, dt.time(*map(int, s["t"].split(":")))).timestamp() <= end for s in samples),
                       foreign={k: sorted(v) for k, v in hits.items()})
        out[st]["status"] = "not monitored" if not out[st]["n_samples"] else ("clean" if not hits else "contended")
    (OUT / "batch_contention.json").write_text(json.dumps(out, indent=1))
    for st, v in out.items():
        print(f"{st:9s} {v['start']}-{v['end']} samples {v['n_samples']:3d} {v['status']} {'; '.join(list(v['foreign'])[:3])}")


def cmd_canon(a):
    """Item 4: the canonical cache = the runner's pre-solve outputs of the 80; manifest of (relative path, SHA-256)."""
    import hashlib
    rows = []
    for s in CM.stems("train") + CM.stems("val"):
        for d in CANON_DIRS:
            for p in sorted((C["e2e"] / s / d).rglob("*")):
                if p.is_file() and not p.is_symlink():
                    rows.append((str(p.relative_to(C["e2e"])), hashlib.sha256(p.read_bytes()).hexdigest()))
    rows.sort()
    txt = "\n".join(f"{r}  {h}" for r, h in rows) + "\n"
    (OUT / "canonical_cache_manifest.txt").write_text(txt)
    print(len(rows), "files; manifest sha256", hashlib.sha256(txt.encode()).hexdigest())


def main():
    global C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["five", "repro", "time80", "batch", "iters", "check5k", "grade_iters", "posthoc", "batchcmp",
                                    "determinism", "detcache", "canon", "contention"])
    ap.add_argument("--config", choices=sorted(CFGS), default="cfg3")
    ap.add_argument("--root", default=None, help="batchcmp: the batch-mode root")
    ap.add_argument("--a", default=None, help="determinism: run A's root")
    ap.add_argument("--b", default=None, help="determinism: run B's root")
    a = ap.parse_args()
    C = dict(CFGS[a.config], name=a.config)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "five":
        print(five())
        return
    dict(repro=cmd_repro, time80=cmd_time80, batch=cmd_batch, iters=cmd_iters, check5k=cmd_check5k, grade_iters=cmd_grade_iters,
         posthoc=cmd_posthoc, batchcmp=cmd_batchcmp, determinism=cmd_determinism, detcache=cmd_detcache, canon=cmd_canon, contention=cmd_contention)[a.cmd](a)


if __name__ == "__main__":
    main()
