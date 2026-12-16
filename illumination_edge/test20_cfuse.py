#!/usr/bin/env python3
"""Pipeline study: test-export readiness for a cue-fusion final candidate (c_fuse_q02 / q05 / q10; c_fcomb once handed
off). DECISIONS 11b2899 (cutoff condition) and 81660a2. Image-only on test: runs under the test override token, every
output under the test root of test20_frontend.py (edge_pipeline/outputs/test20/), nothing of the 80 written.

    illumination_edge/run.sh test20_cfuse.py contour                 # ceiling-contour products on the test stems
    illumination_edge/run.sh test20_cfuse.py export --arm c_fuse_q02 # R (all-60 model), record, test manifest, test config
    illumination_edge/run.sh test20_cfuse.py verify --arm c_fuse_q02 # fresh recompute equals the files (R_TOL)
    edge_pipeline/run.sh ../illumination_edge/test20_cfuse.py bundles --arm c_fuse_q02   # bundles + ready flag (test20)
    ... validate --arm c_fuse_q02    # validation mode only: outputs against the stored files of the 80

Validation mode (TEST20_VALIDATE_STEM, TEST20_ROOT; a train / val image, no token) runs every step on that image into the
scratch root and compares: dense centres, contour labels and votes, mask C (with the contour session's files) and the
arm's R (with its registered R).

The contour products are contour_run.py's own functions (codebase-contour d483757b..., ceiling-contour b95ffba; every
dependency byte-identical to codebase-pipeline's), with OUT redirected: dense_one, contours_one, and mask C of setting
C_w40_g0_v0.3_L10 from the votes exactly as submask_one builds it (C only: c_fuse reads only C).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import importlib.util
import json
import multiprocessing
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test20_frontend as TF  # noqa: E402  (roots, token, validation mode)

P, CB, EDGE = TF.P, TF.CB, TF.EDGE
CONTOUR_RUN = PP.REPO / "illumination_edge" / "contour_run.py"
CONTOUR_RUN_SHA = "d483757b049d1dba"
SETTING_C = "C_w40_g0_v0.3_L10"
TCC = TF.TEST / "ceiling_contour"
TSAM = PP.root("pipeline_study") / "test20_sam"


def _cr():
    """contour_run.py from the contour worktree, with its outputs redirected to the test root."""
    TF.setup_ie()
    if TF.sha(CONTOUR_RUN)[:16] != CONTOUR_RUN_SHA:
        raise SystemExit("contour_run.py differs from the recorded d483757b...")
    spec = importlib.util.spec_from_file_location("contour_run", CONTOUR_RUN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.OUT = TCC
    return m


def _contour_one(s):
    import numpy as np
    CR = _cr()
    _, d = CR.dense_one(s)
    _, c = CR.contours_one(s)
    D = CR.load_dense(s)
    V, _ = CR.load_votes(s)
    Cm = CR.CV.to_mask(D["rows"], D["cols"], V[CR.SETS.index(SETTING_C)], tuple(D["shape"]))
    (TCC / "masks" / SETTING_C).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TCC / "masks" / SETTING_C / f"{s}.npz", C=Cm)
    return s, dict(dense=d, n_C=int(Cm.sum()))


def cmd_contour(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_contour_one, st))
    (TCC / "dense_sha256.txt").write_text("".join(f"{TF.sha(TCC / 'dense' / f'{s}.npz')}  ./dense/{s}.npz\n" for s in sorted(st)))
    TF.report("contour", dict(images=res, dense_manifest_sha256=TF.sha(TCC / "dense_sha256.txt")))


def _fuse_setup():
    """Point fuse_run's inputs at the test root (or, in validation mode, the validation root) for this process."""
    TF.setup_ie()
    import contour_on_d as X
    import floor_run as F
    import fuse_run as FR
    import sam_run as SR
    import common as C
    F.RAW = TF.T6 / "inputs" / "raw"
    ie_out = TF.TEST / "ie_out"
    ie_out.mkdir(parents=True, exist_ok=True)
    if not (ie_out / "soft_step_conf").exists():
        (ie_out / "soft_step_conf").symlink_to(TF.TSS)
    X.C = types.SimpleNamespace(**{k: getattr(C, k) for k in dir(C) if not k.startswith("__")})
    X.C.OUT = ie_out
    X.PB.ALPHA = TF.TALPHA
    X.DENSE, X.DENSE_MAN = TCC / "dense", TCC / "dense_sha256.txt"
    root = TF.TEST / "contour_root" / "illumination_edge" / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "ceiling_contour").exists():
        (root / "ceiling_contour").symlink_to(TCC)
    X.CONTOUR = TF.TEST / "contour_root"
    X.CMASK = FR.CMASK = TCC / "masks" / SETTING_C
    if not TF.VALIDATE:              # test: the test SAM maps; validation: the 80's cached maps
        SR.SAM = {"bplus": TSAM / "bplus" / "masks", "small": TSAM / "small" / "masks"}
    return X, F, FR


def _R(s, arm):
    import numpy as np
    X, F, FR = _fuse_setup()
    import pipeline_weights as PW
    WE = PW.WE
    cfg = json.loads((EDGE / "configs" / "pipeline_study" / "weights" / f"{arm}.json").read_text())
    p = cfg["params"]
    if arm.endswith("_step"):
        # step arms (deviation 9a6d23a, c85e707): the base arm's R, computed here as for the base, through
        # pipeline_weight_cstep.step (e_step's step, 888b9a8) at the configuration's r0 / k; float64, stored float32
        import pipeline_weight_cstep as CSTEP
        if CSTEP.BASE.get(arm) != p["base_arm"] or p["relax_rule"] != "soft_step":
            raise SystemExit(f"{arm}: not a registered step arm of {p['base_arm']}")
        Rb, info_b, _ = _R(s, p["base_arm"])
        R = CSTEP.step(Rb, float(p["step"]["r0"]), float(p["step"]["k"])).astype(np.float32)
        return R, dict(base=p["base_arm"], base_info=info_b, step=p["step"]), cfg
    if arm.startswith("c_fcomb_"):
        # c_fcomb (hand-off f7d5410): fuse_comb.node_map = fuse_run's 13 cues (same globals, redirected above) + 31 new
        # inputs read from fuse_comb.sem_root(stem): pipeline_study/test20_semseg for test stems, semseg otherwise
        import fuse_comb as FC
        model_dir = FC.MODEL_DIR
    else:
        FC, model_dir = None, FR.MODEL_DIR
    for name, h in p["model_files_sha256"].items():
        if WE.sha(model_dir / f"{name}.json") != h:
            raise SystemExit(f"{arm}: model file {name}.json differs from the pinned SHA-256")
    tc = json.loads((TF.TCFG / "weights" / "c_disc_conf.json").read_text())        # test (or validation) c manifest
    man_c = CB / tc["reference"]["manifest"]
    fc = man_c.parent / f"{s}.npz"
    if json.loads(man_c.read_text())["images"][s]["file_sha256"] != WE.sha(fc):
        raise SystemExit(f"{fc}: not the c file its manifest lists")
    Rc = np.load(fc)["R"]
    dense = {}
    for line in X.DENSE_MAN.read_text().splitlines():
        h, _, name = line.partition("  ")
        dense[Path(name.strip()).name] = h
    if FC is not None:
        R, info = FC.node_map(s, Rc, dict(dense=dense), p["q"])
    else:
        R, info = FR.node_map(s, Rc, dict(dense=dense), q=p["q"])
    return R, info, cfg


def _export_one(job):
    import numpy as np
    s, arm = job
    R, info, cfg = _R(s, arm)
    import pipeline_weights as PW
    WE = PW.WE
    d = TF.TW / arm
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{s}.npz", R=R)
    rec = WE.record(WE.load_weight_config(EDGE / "configs" / "pipeline_study" / "weights" / f"{arm}.json", require_pinned=False))
    (d / f"{s}.json").write_text(json.dumps(dict(stem=s, weight_config=rec, entry=WE.entry(R), info=info,
                                                 code=dict(test20_cfuse=WE.sha(Path(__file__)))), indent=1, default=str))
    return s, dict(entry=WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"), info=info)


def cmd_export(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_export_one, [(s, a.arm) for s in st]))
    TF.setup_ie()
    import pipeline_weights as PW
    WE = PW.WE
    src = EDGE / "configs" / "pipeline_study" / "weights" / f"{a.arm}.json"
    man = TF.TW / a.arm / "manifest.json"
    h = WE.write_manifest(WE.load_weight_config(src, require_pinned=False),
                          {s: dict(v["entry"], file_sha256=v["file_sha256"]) for s, v in res.items()}, man)
    cfg = json.loads(src.read_text())
    cfg["reference"] = dict(manifest=str(man.relative_to(CB)) if man.is_relative_to(CB) else str(man), manifest_sha256=h,
                            note="test20 manifest (DECISIONS 11b2899 readiness); params identical to the registered configuration")
    (TF.TCFG / "weights").mkdir(parents=True, exist_ok=True)
    (TF.TCFG / "weights" / f"{a.arm}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    TF.report(f"export_{a.arm}", dict(manifest=h, images=res))


def _verify_one(job):
    s, arm = job
    R, _, _ = _R(s, arm)
    import pipeline_weights as PW
    WE = PW.WE
    cfg = WE.load_weight_config(TF.TCFG / "weights" / f"{arm}.json")
    return s, WE.registered_gate(cfg, s, R)


def cmd_verify(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_verify_one, [(s, a.arm) for s in st]))
    ok = all(v["passed"] for v in res.values())
    TF.report(f"verify_{a.arm}", dict(passed=ok, images=res))
    if not ok:
        raise SystemExit(f"{a.arm}: weight reproduction failed")


def _pb_one(job):
    return TF._pb().build_one(job)


def cmd_bundles(a):
    st = TF.stems()
    PB = TF._pb()
    sf = TF.TEST / "test20_stems.txt"
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text("\n".join(st) + "\n")
    PB.STEMS_FILE = str(sf)
    J = PB.jobs_for(st, [a.arm], ["none"], ["frozen"])
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_pb_one, J))
    hs = PB.ready("test20", [a.arm], ["none"], ["frozen"], flag_set="test20")
    TF.report(f"bundles_{a.arm}", dict(built={f"{b}/{s}": (k, h) for s, b, k, h in res}, manifests=hs))


def cmd_validate(a):
    """Validation mode: the outputs for the train / val image against the stored files of the 80."""
    import numpy as np
    if not TF.VALIDATE:
        raise SystemExit("validate needs TEST20_VALIDATE_STEM and TEST20_ROOT")
    s = TF.VALIDATE
    ref = PP.legacy("codebase-contour") / "illumination_edge" / "outputs" / "ceiling_contour"
    same = lambda x, y: x.dtype == y.dtype and np.array_equal(x, y, equal_nan=bool(np.issubdtype(x.dtype, np.floating)))
    out = {}
    z1, z0 = np.load(TCC / "dense" / f"{s}.npz"), np.load(ref / "dense" / f"{s}.npz")
    out["dense"] = [k for k in z0.files if not (k in z1.files and same(z1[k], z0[k]))]
    z1, z0 = np.load(TCC / "contours" / f"{s}.npz"), np.load(ref / "contours" / f"{s}.npz")
    out["contours"] = [k for k in z0.files if not (k in z1.files and same(z1[k], z0[k]))]
    out["mask_C"] = bool(same(np.load(TCC / "masks" / SETTING_C / f"{s}.npz")["C"], np.load(ref / "masks" / SETTING_C / f"{s}.npz")["C"]))
    R1 = np.load(TF.TW / a.arm / f"{s}.npz")["R"]
    R0 = np.load(EDGE / "outputs" / "pipeline_study" / "weights" / a.arm / f"{s}.npz")["R"]
    out[f"R_{a.arm}"] = dict(equal=bool(np.array_equal(R1, R0)), max_abs=float(np.max(np.abs(R1.astype(np.float64) - R0))))
    TF.report(f"validate_cfuse_{a.arm}", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("contour", "export", "verify", "bundles", "validate"))
    ap.add_argument("--arm")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
