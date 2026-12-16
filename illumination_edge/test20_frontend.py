#!/usr/bin/env python3
"""Pipeline study: the test front end for the 20 test images (owner-approved; DECISIONS.md 2026-12-13, test front end).
Image-only. Every command needs PIPELINE_TEST_FRONTEND set to the exact-set token (edge_pipeline/test_override.py);
each process admits the test stems through test_override.admits, which installs its annotation refusal first.

Calls the existing per-image functions with every output under a test-only root, so no file of the 80 is touched:
    TEST = edge_pipeline/outputs/test20/   (step6/, sobel_base/, soft_step_conf/, shadow_isd/, weights/, cone_sweep/,
                                            region_sweep/; reports in TEST/reports/)
The canonical e2e directories go where every consumer looks, codebase/training/outputs/phase7m/M/e2e_cfg3/<stem>
(new per-image directories only; isd and geom come from the GPU session, handoff/test20_frontend_gpu.md).

Order (env in brackets; run from the codebase-pipeline root):
    e2e       [any]       edge_pipeline/run.sh tools/e2e_optimum.py ... --stages probe det export s1 v1bundle rho cscore bundle
    links     [log_chr]   illumination_edge/run.sh test20_frontend.py links       # step6-shaped inputs (symlinks)
    runner    [log_chr]   illumination_edge/run.sh test20_frontend.py runner      # glossy_h35sb run (frozen h29_h35sb)
    tiffhash  [edges]     <edges python> illumination_edge/test20_frontend.py tiffhash
    sobel     [log_chr]   illumination_edge/run.sh test20_frontend.py sobel       # k3 / k7 / k9 caches + loader parity
    softstep  [edges]     <edges python> illumination_edge/test20_frontend.py softstep
    alpha     [log_chr]   illumination_edge/run.sh test20_frontend.py alpha       # shadow_isd est (label-free)
    weights   [log_chr]   illumination_edge/run.sh test20_frontend.py weights     # R of a, c, d; test manifests
    verify    [log_chr]   illumination_edge/run.sh test20_frontend.py verify      # fresh recompute vs the test manifests
    cone      [log_chr]   illumination_edge/run.sh test20_frontend.py cone        # cone masks phi 1.5 (alpha < 4.7)
    sweep     [metrics]   edge_pipeline/run.sh ../illumination_edge/test20_frontend.py sweep
    depth     [metrics]   edge_pipeline/run.sh ../illumination_edge/test20_frontend.py depth
    bundles   [metrics]   edge_pipeline/run.sh ../illumination_edge/test20_frontend.py bundles   # build + ready (test20)
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent            # illumination_edge/
CB = HERE.parent
P = PP.root("project")  # project folder (project_paths.py)
EDGE = CB / "edge_pipeline"
CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
VAL_SET = PP.legacy("codebase") / "image_data" / "val_set"
SHARED = PP.root("pipeline_study")
# Validation mode (train/val image only, no token): TEST20_VALIDATE_STEM names it and TEST20_ROOT a scratch root; every
# step then runs on that image and its outputs are compared with the stored files of the 80 (cmd validate).
VALIDATE = os.environ.get("TEST20_VALIDATE_STEM") or None
TEST = Path(os.environ["TEST20_ROOT"]) if VALIDATE else EDGE / "outputs" / "test20"
T6 = TEST / "step6"
TCACHE = TEST / "sobel_base"
TSS = TEST / "soft_step_conf"
TALPHA = TEST / "shadow_isd" / "shadow_isd_test20.json"
TW = TEST / "weights"
TCONE = TEST / "cone_sweep"
TSWEEP = TEST / "region_sweep"
REP = TEST / "reports"
TCFG = TEST / "configs" if VALIDATE else EDGE / "configs" / "pipeline_study_test20"
AC = 4.7
ARMS_W = ("a_cfg3", "c_disc_conf", "d_soft_conf")


def _to():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_test_override", EDGE / "edge_pipeline" / "test_override.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


TO = _to()


def stems():
    if VALIDATE:
        if VALIDATE in TO.test_stems():
            raise SystemExit("validation mode takes a train or val image only")
        return [VALIDATE]
    st = TO.test_stems()
    if not TO.active():
        raise SystemExit("PIPELINE_TEST_FRONTEND is not the exact-set token: refused")
    for s in st:
        if not TO.admits(s):
            raise SystemExit(f"{s}: not admitted")
    return st


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def report(name, obj):
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=str))
    print(f"{name}: {p} {sha(p)}")


def setup_ie():
    """log_chromaticity env: point the illumination_edge modules' roots at the test root (in this process)."""
    sys.path.insert(0, str(HERE))
    import cone_sweep as CS
    import sobel_base_run as SBR
    CS.S6 = SBR.S6 = T6
    SBR.CACHE = TCACHE
    CS.OUT = TCONE
    if VALIDATE and os.environ.get("TEST20_NO_CAP_REFERENCE") == "1":    # validation only: the reference mask absent
        import thin_veto as TV
        TV.MV = TEST / "no_material_variants_masks"
        TV.MV.mkdir(parents=True, exist_ok=True)
    if not VALIDATE:
        for s in TO.test_stems():
            TO.admits(s)


def alpha_map():
    return {s: v["alpha_map"] for s, v in json.loads(TALPHA.read_text()).items()}


# ---------------------------------------------------------------- e2e CPU stages
def cmd_e2e(a):
    st = stems()
    gpu = json.loads((SHARED / "manifests" / "test20_frontend_gpu.json").read_text())
    imgs = json.loads((SHARED / "manifests" / "test20_images.json").read_text())["images"]
    for s in st:
        if sha(VAL_SET / f"{s}.tif") != imgs[s]["sha256"]:
            raise SystemExit(f"{s}: image SHA-256 differs from test20_images.json")
        for rel in (f"isd/{s}_isd.tiff", f"geom/stage_b/geom_v1_1/{s}.npz"):
            if not (CANON / s / rel).exists():
                raise SystemExit(f"{s}: {rel} missing (GPU stage)")
    stages = a.stages or ["probe", "det", "export", "s1", "v1bundle", "rho", "cscore", "bundle"]
    env = dict(os.environ)

    def one(i_s):
        i, s = i_s
        cores = f"{4 * (i % a.workers)}-{4 * (i % a.workers) + 3}"
        log = CANON / s / "logs" / "test20_cpu_stages.log"
        with open(log, "w") as f:
            r = subprocess.run(["taskset", "-c", cores, str(EDGE / "run.sh"), "tools/e2e_optimum.py", str(VAL_SET / f"{s}.tif"),
                                "--out", str(CANON / s), "--set", "e2e", "--stages", *stages], cwd=CB, env=env,
                               stdout=f, stderr=subprocess.STDOUT)
        return s, r.returncode
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = dict(ex.map(one, list(enumerate(st))))
    bad = {s: c for s, c in res.items() if c}
    inv = {s: {rel: (sha(CANON / s / rel) if (CANON / s / rel).exists() else None) for rel in
               (f"isd/{s}_isd.tiff", f"det/step_raw/{s}.npz", f"probe/{s}_step.npz", f"geom/stage_b/geom_v1_1/{s}.npz",
                f"export/{s}.npz", f"bundle/{s}.npz", f"bundle/{s}.json")} for s in st}
    gate = {s: json.loads((CANON / s / "export" / f"{s}.json").read_text()).get("gate_pass") if (CANON / s / "export" / f"{s}.json").exists() else None
            for s in st}
    report("e2e_cpu", dict(stages=stages, failed=bad, wall_s=round(time.time() - t0), export_gate_pass=gate, inventory=inv,
                           gpu_manifest_sha256=sha(SHARED / "manifests" / "test20_frontend_gpu.json")))
    if bad or not all(gate.values()):
        raise SystemExit(f"e2e failed: {bad}; export gate {gate}")


# ---------------------------------------------------------------- step6-shaped inputs and the frozen runner
def cmd_links(a):
    st = stems()
    for s in st:
        for d, src in (("img", CANON / s / "images" / f"{s}.tif"), ("isd", CANON / s / "isd" / f"{s}_isd.tiff"),
                       ("raw", CANON / s / "det" / "step_raw" / f"{s}.npz"),
                       ("geom", CANON / s / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz")):
            dst = T6 / "inputs" / d / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                raise SystemExit(f"{src} missing")
            if dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)
    report("links", {s: {d: str((T6 / "inputs" / d).resolve()) for d in ("img", "isd", "raw", "geom")} for s in st})


def cmd_runner(a):
    st = stems()
    I = T6 / "inputs"
    r = subprocess.run([str(HERE / "run.sh"), "glossy_h35sb.py", "run", "--stems", *st, "--img-dir", str(I / "img"),
                        "--isd-dir", str(I / "isd"), "--raw-dir", str(I / "raw"), "--geom-dir", str(I / "geom"),
                        "--out", str(T6 / "runner"), "--workers", str(a.workers)], cwd=CB, env=dict(os.environ))
    if r.returncode:
        raise SystemExit("runner failed")
    report("runner", {s: sha(T6 / "runner" / "h29_h35sb" / f"{s}.npz") for s in st})


# ---------------------------------------------------------------- Sobel caches (and the tifffile loader parity)
def cmd_tiffhash(a):                       # edges env
    st = stems()
    sys.path.insert(0, str(CB))
    from edges.canny_edges import load_tiff
    import sobel_base_tiffhash as TH  # noqa: F401  (same arr_hash as the 80)
    out = {}
    for s in st:
        x, meta = load_tiff(T6 / "inputs" / "img" / f"{s}.tif")
        out[s] = dict(sha=TH.arr_hash(x), dtype=str(x.dtype), shape=list(x.shape), orientation_tag=meta["orientation_tag"])
    report("tifffile_hashes", out)


def _sobel_one(s):
    setup_ie()
    import sobel_base_run as SBR
    return SBR.build_one(("e2e", s))


def cmd_sobel(a):
    st = stems()
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = list(ex.map(_sobel_one, st))
    tf = json.loads((REP / "tifffile_hashes.json").read_text())
    for r in recs:
        t = tf[r["stem"]]
        r["parity"]["tifffile_equal"] = bool(t["sha"] == r["parity"]["sha"] and t["dtype"] == r["parity"]["dtype"]
                                             and t["shape"] == r["parity"]["shape"])
    keys = ("common_equal", "tifffile_equal", "isd_equal", "log_equal_common")
    summ = {k: sum(r["parity"][k] for r in recs) for k in keys}
    report("sobel", dict(summary=summ, ok=all(v == len(recs) for v in summ.values()), images={r["stem"]: r for r in recs}))
    if not all(v == len(recs) for v in summ.values()):
        raise SystemExit(f"loader / ISD parity failed {summ}")


# ---------------------------------------------------------------- soft-step maps (edges env)
def cmd_softstep(a):
    st = stems()
    sys.path.insert(0, str(HERE))
    import soft_step_maps as SSM
    SSM.S6, SSM.OUT = T6, TSS
    res = {}
    for s in st:
        res[s] = SSM.one(s)[1]
    report("softstep", dict(images=res, maps={s: sha(TSS / "maps" / f"{s}.npz") for s in st}))


# ---------------------------------------------------------------- alpha (label-free shadow_isd est)
def _alpha_one(s):
    setup_ie()
    import shadow_isd_run as SIR
    return SIR.est_one(("e2e", s))


def cmd_alpha(a):
    st = stems()
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(_alpha_one, st)}
    TALPHA.parent.mkdir(parents=True, exist_ok=True)
    TALPHA.write_text(json.dumps(recs, indent=1))
    report("alpha", dict(file=str(TALPHA), sha256=sha(TALPHA), alpha_map={s: r["alpha_map"] for s, r in recs.items()},
                         phi15=[s for s, r in recs.items() if r["alpha_map"] < AC]))


# ---------------------------------------------------------------- weights a, c, d (no pair gate; test manifests)
def _w_setup():
    setup_ie()
    sys.path.insert(0, str(EDGE))
    import pipeline_weights as PW
    import soft_step_conf as SSC  # noqa: F401
    return PW


def _R(s, arm):
    import numpy as np
    PW = _w_setup()
    import confidence_sub as CF
    import shadow_guards as SG
    WE, cf = PW.WE, PW.configs()
    if arm == "a_cfg3":
        R, _, _, _, gate = WE.frozen_export(s)
        return R, dict(gate=gate), WE.record(WE.load_weight_config())
    Rr, rgates, raw = CF.ridge_inputs(s, SG.image_data(s))
    if arm == "c_disc_conf":
        return PW.R_c(raw, Rr, cf[arm]["params"]), dict(ridge_gates=rgates), WE.record(cf[arm])
    f = TSS / "maps" / f"{s}.npz"
    p = dict(cf[arm]["params"])
    s_ = PW.SSC.reading(np.load(f)[p["soft_step"]["key"]], "c")
    R = (s_.astype(np.float64) * (1 - PW.conf_map(Rr, p["confidence"]))).astype(np.float32)
    return R, dict(s_soft=WE.sha(f), ridge_gates=rgates), WE.record(cf[arm])


def _weights_one(s):
    import numpy as np
    PW = _w_setup()
    WE = PW.WE
    out = {}
    for arm in ARMS_W:
        R, info, rec = _R(s, arm)
        d = TW / arm
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{s}.npz", R=R)
        (d / f"{s}.json").write_text(json.dumps(dict(stem=s, weight_config=rec, entry=WE.entry(R), info=info,
                                                     code=dict(test20_frontend=WE.sha(Path(__file__)),
                                                               pipeline_weights=WE.sha(Path(PW.__file__)),
                                                               weight_export=WE.sha(Path(WE.__file__)))), indent=1, default=str))
        out[arm] = dict(entry=WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"), info=info)
    return s, out


def cmd_weights(a):
    st = stems()
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_weights_one, st))
    PW = _w_setup()
    WE, cf = PW.WE, PW.configs()
    pins = {}
    for arm in ("c_disc_conf", "d_soft_conf"):
        ent = {s: dict(res[s][arm]["entry"], file_sha256=res[s][arm]["file_sha256"]) for s in st}
        man = TW / arm / "manifest.json"
        h = WE.write_manifest(WE.load_weight_config(PW.CFG_DIR / f"{arm}.json", require_pinned=False), ent, man)
        src = json.loads((PW.CFG_DIR / f"{arm}.json").read_text())
        src["reference"] = dict(manifest=str(man.relative_to(CB)) if man.is_relative_to(CB) else PP.portable(man), manifest_sha256=h,
                                note="test20 manifest (DECISIONS 2026-12-13, test front end); params identical to the registered configuration")
        (TCFG / "weights").mkdir(parents=True, exist_ok=True)
        (TCFG / "weights" / f"{arm}.json").write_text(json.dumps(src, indent=1) + "\n")
        pins[arm] = h
    gates_a = {s: res[s]["a_cfg3"]["info"]["gate"]["passed"] for s in st}
    report("weights", dict(manifests=pins, a_cfg3_gate=gates_a, images=res))
    if not all(gates_a.values()):
        raise SystemExit("a_cfg3 export gate failed")


def _verify_one(s):
    PW = _w_setup()
    WE = PW.WE
    out = {}
    for arm in ("c_disc_conf", "d_soft_conf"):
        cfg = WE.load_weight_config(TCFG / "weights" / f"{arm}.json")
        R, _, _ = _R(s, arm)
        out[arm] = WE.registered_gate(cfg, s, R)
    R, info, _ = _R(s, "a_cfg3")
    out["a_cfg3"] = dict(passed=bool(info["gate"]["passed"] and json.loads((TW / "a_cfg3" / f"{s}.json").read_text())["entry"] == WE.entry(R)))
    return s, out


def cmd_verify(a):
    """The owner's label-free replacement of the pair gate: every exported R reproduces from its source maps (fresh
    processes; R and shaped w within WE.R_TOL of the manifest-listed files)."""
    st = stems()
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_verify_one, st))
    ok = {arm: all(res[s][arm]["passed"] for s in st) for arm in ARMS_W}
    report("verify", dict(passed=ok, images=res))
    if not all(ok.values()):
        raise SystemExit(f"weight reproduction failed: {ok}")


# ---------------------------------------------------------------- region candidate: cone masks, sweep, depth bundles
def _cone_one(s):
    setup_ie()
    import cone_sweep as CS
    return CS.masks_one((s, {"1.5": [1.0]}))


def cmd_cone(a):
    st = [s for s in stems() if alpha_map()[s] < AC]
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        list(ex.map(_cone_one, st))
    d = TCONE / "masks" / "phi1.5_h1.0"
    man = TCONE / "masks_sha256.txt"
    man.write_text("".join(f"{sha(d / f'{s}.npz')}  ./phi1.5_h1.0/{s}.npz\n" for s in sorted(st)))
    src = json.loads((HERE / "detector_configs" / "cone_phi1.5.json").read_text())
    src["reference"] = dict(src["reference"], masks_dir=PP.portable(d), manifest=PP.portable(man), manifest_sha256=sha(man),
                            note="test20 cone masks (DECISIONS 2026-12-13, test front end); id and params identical")
    (TCFG / "detector_configs").mkdir(parents=True, exist_ok=True)
    (TCFG / "detector_configs" / "cone_phi1.5.json").write_text(json.dumps(src, indent=1) + "\n")
    report("cone", dict(stems=st, manifest_sha256=sha(man), config_sha256=sha(TCFG / "detector_configs" / "cone_phi1.5.json")))


def _metrics_setup():
    for p in (EDGE, EDGE / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import region_sweep as RS
    import region_variants as RV
    RS.ROOT = TSWEEP
    RS.CONFIGS = TCFG / "detector_configs"
    RV.det_root = lambda det: TSWEEP / det
    if not VALIDATE:
        for s in TO.test_stems():
            TO.admits(s)
    return RS, RV


def _stages_one(job):
    RS, _ = _metrics_setup()          # spawned worker: the test roots again
    return RS.stages_one(job)


def cmd_sweep(a):
    """region_sweep.run's steps (links, prep, export, s1, in-process stages) with the test root in every process."""
    st = stems()
    RS, _ = _metrics_setup()
    al = alpha_map()
    T = {}
    for phi in (1.5, 3.43):
        sel = [s for s in st if (al[s] < AC) == (phi == 1.5)]
        if not sel:
            continue
        J = [("e2e", s) for s in sel]
        RS.links()
        RS.prep(phi, sel)
        t = {}
        t0 = time.time()
        RS.export(phi, J, a.workers)
        t["export"] = time.time() - t0
        t0 = time.time()
        RS.s1(phi, J, a.workers)
        t["s1"] = time.time() - t0
        t0 = time.time()
        with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
            t["per_image_in_process"] = dict(ex.map(_stages_one, [(phi, n, s) for n, s in J]))
        t["in_process"] = time.time() - t0
        T[str(phi)] = t
    gate = {}
    for phi in ("1.5", "3.43"):
        for f in (TSWEEP / f"phi{phi}" / "_export").glob("*.json"):
            if f.name != "run_log.json":
                gate[f.stem] = json.loads(f.read_text()).get("gate_pass")
    report("sweep", dict(timing=T, export_gate_pass=gate))
    if not all(gate.values()):
        raise SystemExit(f"sweep export gate failed: {gate}")


def _depth_one(job):
    _, RV = _metrics_setup()
    return RV.depth_one(job)


def cmd_depth(a):
    st = stems()
    _metrics_setup()
    al = alpha_map()
    J = [("phi1.5" if al[s] < AC else "phi3.43", "default", "e2e", s) for s in st]
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_depth_one, J))
    report("depth", dict(seconds=res, bundles={s: sha(TSWEEP / j[0] / s / "bundle_depth_default" / f"{s}.npz") for j in J for s in [j[3]]}))


# ---------------------------------------------------------------- pipeline-study bundles (test20)
def _pb():
    for p in (EDGE, EDGE / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import pipeline_bundles as PB
    PB.OUTW, PB.ALPHA, PB.SWEEP, PB.CFG_DIR = TW, TALPHA, TSWEEP, TCFG
    if VALIDATE:
        PB.SHARED = TEST / "shared"            # never the real bundles / manifests / ready folders
    else:
        for s in TO.test_stems():
            TO.admits(s)
    return PB


def _pb_one(job):
    return _pb().build_one(job)


def cmd_bundles(a):
    st = stems()
    PB = _pb()
    sf = TEST / "test20_stems.txt"
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text("\n".join(st) + "\n")
    PB.STEMS_FILE = str(sf)
    plan = [(("a_cfg3", "c_disc_conf", "d_soft_conf"), "frozen"), (("d_soft_conf",), "cand")]
    J = [j for arms, reg in plan for j in PB.jobs_for(st, arms, ["none"], [reg])]
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_pb_one, J, chunksize=2))
    hs = {}
    for arms, reg in plan:
        hs.update(PB.ready("test20", list(arms), ["none"], [reg], flag_set="test20"))
    report("bundles", dict(built={f"{b}/{s}": (k, h) for s, b, k, h in res}, manifests=hs))


def cmd_validate(a):
    """Validation mode only: each driver output for the train / val image against the stored file of the 80 (arrays)."""
    import numpy as np
    if not VALIDATE:
        raise SystemExit("validate needs TEST20_VALIDATE_STEM and TEST20_ROOT")
    s = VALIDATE
    IE_OUT = HERE / "outputs"
    def same(x, y):
        return x.dtype == y.dtype and np.array_equal(x, y, equal_nan=bool(np.issubdtype(x.dtype, np.floating)))
    eq = lambda f, g, keys=None: all(same(np.load(f)[k], np.load(g)[k]) for k in (keys or np.load(g).files))
    out = {}
    out["runner_h29_h35sb"] = eq(T6 / "runner" / "h29_h35sb" / f"{s}.npz", IE_OUT / "cbase_p1" / "step6" / "runner" / "h29_h35sb" / f"{s}.npz")
    for k in (3, 7, 9):
        out[f"sobel_k{k}"] = eq(TCACHE / f"k{k}" / f"{s}.npz", EDGE / "outputs" / "sobel_base" / f"k{k}" / f"{s}.npz")
    out["softstep_s_w0.1"] = eq(TSS / "maps" / f"{s}.npz", IE_OUT / "soft_step_conf" / "maps" / f"{s}.npz", ["s_w0.1"])
    a80 = json.loads((IE_OUT / "shadow_isd" / "shadow_isd.json").read_text())[s]["alpha_map"]
    out["alpha_map"] = dict(driver=alpha_map()[s], stored=a80, equal=alpha_map()[s] == a80)
    for arm in ARMS_W:
        R1 = np.load(TW / arm / f"{s}.npz")["R"].astype(np.float64)
        R0 = np.load(EDGE / "outputs" / "pipeline_study" / "weights" / arm / f"{s}.npz")["R"].astype(np.float64)
        out[f"R_{arm}"] = dict(max_abs=float(np.max(np.abs(R1 - R0))), equal=bool(np.array_equal(R1, R0)))
    if a80 < AC:
        out["cone_phi1.5"] = eq(TCONE / "masks" / "phi1.5_h1.0" / f"{s}.npz",
                                PP.legacy("codebase-sobel") / "illumination_edge" / "outputs" / "cone_sweep" / "masks" / "phi1.5_h1.0" / f"{s}.npz")
    phi = "phi1.5" if a80 < AC else "phi3.43"
    f1 = TSWEEP / phi / s / "bundle_depth_default" / f"{s}.npz"
    f0 = EDGE / "outputs" / "region_sweep" / phi / s / "bundle_depth_default" / f"{s}.npz"
    if f1.exists():
        z1, z0 = np.load(f1), np.load(f0)
        out["region_cand_bundle"] = dict(same_keys=set(z1.files) == set(z0.files),
                                         unequal=[k for k in z0.files if k in z1.files and not np.array_equal(z1[k], z0[k])])
    for bid in ("a_cfg3.g_none.r_frozen", "c_disc_conf.g_none.r_frozen", "d_soft_conf.g_none.r_frozen", "d_soft_conf.g_none.r_cand"):
        f1, f0 = TEST / "shared" / "bundles" / bid / f"{s}.npz", SHARED / "bundles" / bid / f"{s}.npz"
        if f1.exists():
            z1, z0 = np.load(f1), np.load(f0)
            out[f"bundle_{bid}"] = [k for k in z0.files if not (k in z1.files and np.array_equal(z1[k], z0[k]))]
    report("validate", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("e2e", "links", "runner", "tiffhash", "sobel", "softstep", "alpha", "weights", "verify",
                                    "cone", "sweep", "depth", "bundles", "validate"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stages", nargs="*")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
