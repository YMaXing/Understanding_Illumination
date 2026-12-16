#!/usr/bin/env python3
"""Material-region outcomes for narrower ISD cones, Part B (METRICS.md "Material-region outcomes for narrower ISD cones,
Part B"). Metrics env (edge_pipeline/run.sh); the export runs in the log_chromaticity env and S1 in the edges env, as in
tools/e2e_optimum.py.

    edge_pipeline/run.sh tools/region_sweep.py time1 --phi 2.0 [--stem S]      # B2: one image, every stage, timed
    edge_pipeline/run.sh tools/region_sweep.py run --phi P [--workers 12]      # B3: export, s1, v1bundle, rho, cscore, bundle
    edge_pipeline/run.sh tools/region_sweep.py parity                          # B4 (phi 3.43 against the canonical cache)
    edge_pipeline/run.sh tools/region_sweep.py eval [--phis ...]               # B5, B6 (labelled)

Per cone: ROOT/phi<P>/<stem>/ in e2e_optimum.paths' layout. images, isd, det, probe and geom link to the canonical
configuration-3 cache (read-only); export and regions are per-cone shared folders. Nothing outside ROOT is written.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EDGE = HERE.parents[1]
CODEBASE = EDGE.parent
sys.path.insert(0, str(EDGE))
sys.path.insert(0, str(HERE.parent))
from edge_pipeline import sources as SRC  # noqa: E402

CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
MAIN_OUT = PP.legacy("codebase") / "edge_pipeline" / "outputs"
ROOT = SRC.OUT / "region_sweep"
IE = CODEBASE / "illumination_edge"
CONFIGS = IE / "detector_configs"
PHIS = (1.5, 2.0, 2.5, 3.0, 3.43)
UPSTREAM = ("images", "isd", "det", "probe", "geom")


def links():
    for name in ("phase8f", "phase8d_rev"):
        p = SRC.OUT / name
        if not (p.exists() or p.is_symlink()):
            p.symlink_to(MAIN_OUT / name)


def jobs():
    fg = json.loads((IE / "outputs" / "cbase_p1" / "step6" / "frozen_gates.json").read_text())
    return [(j["set"], j["stem"]) for j in fg["jobs"]]


def root(phi):
    return ROOT / f"phi{phi}"


def prep(phi, stems):
    R = root(phi)
    for d in ("_export", "_regions", "_in/img", "_in/isd", "_in/raw", "_in/geom", "_in/step"):
        (R / d).mkdir(parents=True, exist_ok=True)
    for s in stems:
        W = R / s
        W.mkdir(parents=True, exist_ok=True)
        for u in UPSTREAM:
            if not (W / u).is_symlink():
                (W / u).symlink_to(CANON / s / u)
        for u, tgt in (("export", R / "_export"), ("regions", R / "_regions")):
            if not (W / u).is_symlink():
                (W / u).symlink_to(tgt)
        for d, src in (("img", CANON / s / "images" / f"{s}.tif"), ("isd", CANON / s / "isd" / f"{s}_isd.tiff"),
                       ("raw", CANON / s / "det" / "step_raw" / f"{s}.npz"), ("geom", CANON / s / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz"),
                       ("step", CANON / s / "probe" / f"{s}_step.npz")):
            dst = R / "_in" / d / src.name
            if not dst.is_symlink():
                dst.symlink_to(src)


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e.update(PYTHONDONTWRITEBYTECODE="1", UV_OFFLINE="1", UV_FROZEN="1", UV_NO_SYNC="1")
    return e


def sh(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(list(map(str, cmd)), cwd=CODEBASE, env=env(), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}); see {log}")


def export(phi, J, workers):
    R = root(phi)
    cfg = [] if phi == 3.43 else ["--detector-config", CONFIGS / f"cone_phi{phi}.json"]
    by = {}
    for n, s in J:
        by.setdefault(n, []).append(s)
    for n, st in by.items():
        sh([IE / "run.sh", "export_fields.py", "paths", "--set", n, "--stems", *st, "--img-dir", R / "_in/img", "--isd-dir", R / "_in/isd",
            "--raw-dir", R / "_in/raw", "--geom-dir", R / "_in/geom", "--step-dir", R / "_in/step", "--out", R / "_export",
            "--workers", workers, *cfg], R / f"export_{n}.log")


def s1(phi, J, workers):
    R = root(phi)
    jobs_ = [dict(set=n, stem=s, image=str(R / s / "images" / f"{s}.tif"), raw=str(R / s / "det" / "step_raw" / f"{s}.npz"),
                  export=str(R / "_export" / f"{s}.npz"), geom=str(R / s / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz"),
                  probe=str(R / s / "probe" / f"{s}_step.npz")) for n, s in J]
    spec = dict(out=str(R / "_regions"), workers=workers, h_grid=[0.5], min_marker_area=16, jobs=jobs_,
                result=str(R / "_regions" / "s1_worker_result.json"))
    (R / "_regions" / "s1_jobs.json").write_text(json.dumps(spec, indent=1))
    sh(["uv", "run", "--offline", "--frozen", "--project", CODEBASE / "edges", "python", EDGE / "tools" / "s1_worker.py",
        R / "_regions" / "s1_jobs.json"], R / "s1.log")


def unpinned_config(EO, P, stem):
    """e2e_optimum.c3_config's route for an image outside the pinned manifest, for an image whose contour scores were
    recomputed under a changed detector: a work-folder manifest (pinned + this image's new entry) and a work-folder copy
    of the configuration-3 config whose score_cache_sha256 names it."""
    from edge_pipeline.hashing import file_sha256
    pinned = json.loads(EO.PINNED.read_text())
    mine = P["cscores"] / "thresholds.json"
    info = json.loads((P["cscores"] / f"{stem}.json").read_text())
    pinned["npz_sha256"] = dict(pinned["npz_sha256"], **{stem: info["npz_sha256"]})
    mine.write_text(json.dumps(pinned, indent=1))
    txt = EO.CONFIG_C3.read_text()
    old = file_sha256(EO.PINNED)
    if txt.count(old) != 1:
        raise SystemExit("the configuration-3 config does not pin the manifest it should")
    out = P["W"] / EO.CONFIG_C3.name
    out.write_text(txt.replace(old, file_sha256(mine)))
    return out


def stages_one(job):
    import cv2
    cv2.setNumThreads(1)
    phi, setname, stem = job
    import e2e_optimum as EO
    P = EO.paths(root(phi) / stem, stem, "cfg3")
    t = {}
    for name in ("v1bundle", "rho", "cscore"):
        t[name] = EO.stage(name, P, stem, setname, "cfg3")
    t0 = time.time()
    if phi == 3.43:
        EO.stage("bundle", P, stem, setname, "cfg3")
    else:
        EO.build(P, stem, setname, unpinned_config(EO, P, stem), P["bundle"], EO.CREATED_C3)
    t["bundle"] = time.time() - t0
    return stem, t


def run(phi, workers, stems=None):
    links()
    J = [j for j in jobs() if stems is None or j[1] in stems]
    prep(phi, [s for _, s in J])
    T = {}
    t0 = time.time()
    export(phi, J, workers)
    T["export"] = time.time() - t0
    t0 = time.time()
    s1(phi, J, workers)
    T["s1"] = time.time() - t0
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        per = dict(ex.map(stages_one, [(phi, n, s) for n, s in J]))
    T["in_process"] = time.time() - t0
    T["per_image_in_process"] = per
    (root(phi) / "timing.json").write_text(json.dumps(T, indent=1))
    print(json.dumps({k: v for k, v in T.items() if k != "per_image_in_process"}))
    return T


def parity():
    R = root(3.43)
    out = {}
    for _, s in jobs():
        e_new, e_ref = np.load(R / "_export" / f"{s}.npz"), np.load(CANON / s / "export" / f"{s}.npz")
        ex_ok = set(e_new.files) == set(e_ref.files) and all(np.array_equal(e_new[k], e_ref[k], equal_nan=True) for k in e_ref.files)
        b_new, b_ref = np.load(R / s / "bundle" / f"{s}.npz"), np.load(CANON / s / "bundle" / f"{s}.npz")
        bd_ok = {k: bool(np.array_equal(b_new[k], b_ref[k])) for k in ("group_ids", "region/s2", "region/s1_units")}
        out[s] = dict(export=bool(ex_ok), **bd_ok)
    ok = all(all(v.values()) for v in out.values())
    (ROOT / "parity.json").write_text(json.dumps(dict(ok=ok, images=out), indent=1))
    print("parity", "OK" if ok else "FAILED", sum(all(v.values()) for v in out.values()), "/", len(out))
    if not ok:
        raise SystemExit("PARITY FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["time1", "run", "parity", "eval", "tables"])
    ap.add_argument("--phi", type=float)
    ap.add_argument("--phis", type=float, nargs="*", default=list(PHIS))
    ap.add_argument("--stem", default="taiwei_cui_075")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "time1":
        T = run(a.phi, 1, stems={a.stem})
        (ROOT / f"time1_phi{a.phi}.json").write_text(json.dumps(T, indent=1))
    elif a.cmd == "run":
        run(a.phi, a.workers)
    elif a.cmd == "parity":
        parity()
    else:
        import region_sweep_eval as RE
        RE.evaluate(a.phis) if a.cmd == "eval" else RE.tables()


if __name__ == "__main__":
    main()
