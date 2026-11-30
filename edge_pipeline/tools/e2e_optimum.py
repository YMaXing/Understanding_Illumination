#!/usr/bin/env python3
"""Raw TIFF → R and L: the per-image optimum end to end (Phase 7m Part M, METRICS.md "Phase 7m, Part M").

    taskset -c 0-3 edge_pipeline/run.sh tools/e2e_optimum.py IMAGE.tif --out WORKDIR [--set NAME] [--stages ...]

Every stage is the existing command, called as tools/phase4b_caches.py calls it, for this one image (nothing is
re-implemented); all write into WORKDIR only:
  isd     log_chromaticity/make_isd_and_logchroma.py images isd --no-preview --device cuda   (learned: ISD ViT; GPU)
  det     illumination_edge candidates.py run --candidates step_minus_material --baselines      (frozen step detector; CPU)
  probe   illumination_edge/step_probe.py (edges env)                                           (CPU)
  geom    geometry/dedicated: python -m illum_baseline infer --no-viz (geom_v1_1)   (learned: DA3 metric large, GeoCalib; GPU)
  export  illumination_edge export_fields.py paths (the frozen h29 / H35-SB fields and their gate)           (CPU)
  s1      edge_pipeline/tools/s1_worker.py (h 0.5, minimum marker area 16; edges env)                       (CPU)
  bundle  pipeline.run -> writer.bundle_from_run -> write, configs/illum_only_regions_v1.yaml (this process; CPU).
          pipeline.run finds its inputs by set name, so this process points sources.set_config / export_dir and
          regions.s1_root at WORKDIR (no file is edited). The network test split is refused.
  solve   training/tools/e2e_solve.py (training/run.sh; the tools/phase7l_runs.py solve)                  (GPU)
Every uv call runs with UV_OFFLINE, UV_FROZEN and UV_NO_SYNC set and no bytecode is written, so log_chromaticity/,
image_data/ and the existing caches are only read. Writes WORKDIR/timing.json (per-stage wall seconds, device) and,
from the solve, WORKDIR/<stem>_R.tiff, <stem>_L.tiff (linear float32), <stem>_optimum.npz and <stem>_optimum.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
EDGE = HERE.parents[1]
CODEBASE = EDGE.parent
sys.path.insert(0, str(EDGE))
from edge_pipeline import sources as SRC  # noqa: E402

LOGCHROMA = CODEBASE / "log_chromaticity"
GEOMREPO = CODEBASE / "geometry" / "dedicated"
IE = CODEBASE / "illumination_edge"
CONFIG = EDGE / "configs" / "illum_only_regions_v1.yaml"
CREATED = "2026-11-27T00:00:00"                          # tools/phase4c_bundles.py CREATED
STAGES = ("isd", "det", "probe", "geom", "export", "s1", "bundle", "solve")
DEVICE = dict(isd="GPU", det="CPU", probe="CPU", geom="GPU", export="CPU", s1="CPU", bundle="CPU", solve="GPU")
LEARNED = dict(isd="ISD ViT (log_chromaticity/model/vit_12_linear.pth)",
               geom="Depth Anything 3 metric large + GeoCalib (stage A); stage B hand-designed")


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1", UV_FROZEN="1",
             UV_NO_SYNC="1")
    return e


def sh(cmd, cwd, log):
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        r = subprocess.run(list(map(str, cmd)), cwd=cwd, env=env(), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"stage failed ({r.returncode}); see {log}")
    return time.time() - t0


def guard(stem):
    t = SRC.split_table()
    if stem in t and t[stem]["split"] == "test":
        raise SystemExit(f"{stem} is in the network test split: refused")


def paths(W, stem):
    return dict(images=W / "images", image=W / "images" / f"{stem}.tif", isd=W / "isd", det=W / "det", raw=W / "det" / "step_raw",
                probe=W / "probe", geom=W / "geom", geom_b=W / "geom" / "stage_b" / "geom_v1_1", export=W / "export",
                regions=W / "regions", bundle=W / "bundle", logs=W / "logs")


def stage(name, P, stem, setname):
    if name == "isd":
        return sh(["uv", "run", "--offline", "--frozen", "--project", LOGCHROMA, "python", LOGCHROMA / "make_isd_and_logchroma.py",
                   P["images"], P["isd"], "--no-preview", "--device", "cuda"], LOGCHROMA, P["logs"] / "isd.log")
    if name == "det":
        return sh([IE / "run.sh", "candidates.py", "run", P["images"], "--isd-dir", P["isd"], "--out", P["det"],
                   "--candidates", "step_minus_material", "--baselines", "--workers", 1], CODEBASE, P["logs"] / "det.log")
    if name == "probe":
        P["probe"].mkdir(parents=True, exist_ok=True)
        return sh(["uv", "run", "--offline", "--frozen", "--project", CODEBASE / "edges", "python", IE / "step_probe.py",
                   "--out", P["probe"], "--workers", 1, P["image"]], CODEBASE, P["logs"] / "probe.log")
    if name == "geom":
        return sh(["uv", "run", "--offline", "--frozen", "python", "-m", "illum_baseline", "infer", "-i", P["images"], "-o", P["geom"],
                   "--no-viz"], GEOMREPO, P["logs"] / "geom.log")
    if name == "export":
        return sh([IE / "run.sh", "export_fields.py", "paths", "--set", setname, "--stems", stem, "--img-dir", P["images"],
                   "--isd-dir", P["isd"], "--raw-dir", P["raw"], "--geom-dir", P["geom_b"], "--step-dir", P["probe"],
                   "--out", P["export"], "--workers", 1], CODEBASE, P["logs"] / "export.log")
    if name == "s1":
        J = dict(out=str(P["regions"]), workers=1, h_grid=[0.5], min_marker_area=16,
                 jobs=[dict(set=setname, stem=stem, image=str(P["image"]), raw=str(P["raw"] / f"{stem}.npz"),
                            export=str(P["export"] / f"{stem}.npz"), geom=str(P["geom_b"] / f"{stem}.npz"),
                            probe=str(P["probe"] / f"{stem}_step.npz"))],
                 result=str(P["regions"] / "s1_worker_result.json"))
        P["regions"].mkdir(parents=True, exist_ok=True)
        (P["regions"] / "s1_jobs.json").write_text(json.dumps(J, indent=1))
        return sh(["uv", "run", "--offline", "--frozen", "--project", CODEBASE / "edges", "python", EDGE / "tools" / "s1_worker.py",
                   P["regions"] / "s1_jobs.json"], CODEBASE, P["logs"] / "s1.log")
    if name == "bundle":
        t0 = time.time()
        bundle(P, stem, setname)
        return time.time() - t0
    if name == "solve":
        return sh([CODEBASE / "training" / "run.sh", "tools/e2e_solve.py", "--bundle-dir", P["bundle"], "--stem", stem,
                   "--image", P["image"], "--out", P["image"].parents[1]], CODEBASE, P["logs"] / "solve.log")
    raise ValueError(name)


def bundle(P, stem, setname):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import writer as WR
    cfg_paths = dict(name=setname, stems=[stem], img={stem: P["image"]}, isd={stem: P["isd"] / f"{stem}_isd.tiff"},
                     det=P["det"] / "step_minus_material", raw=P["raw"], geom=P["geom_b"], pairs=[], sky_n=0, excluded_test=[])
    SRC.set_config = lambda name: cfg_paths                    # this process only: inputs from WORKDIR
    SRC.export_dir = lambda name: P["export"]
    RE.s1_root = lambda prm: P["regions"]
    known = SRC.split_table()
    real_assert = SRC.assert_allowed
    SRC.assert_allowed = lambda s: real_assert(s) if s in known else None     # the test split stays refused
    cfg = CF.load(CONFIG)
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(P["bundle"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--set", default=None, help="the image's set name (default: its own set if known, else e2e)")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    a = ap.parse_args()
    stem = a.image.stem
    guard(stem)
    if a.set is None:
        try:
            from edge_pipeline.aux_inputs import set_of
            a.set = set_of(stem)
        except KeyError:
            a.set = "e2e"
    W = a.out.resolve()
    P = paths(W, stem)
    for k in ("images", "logs"):
        P[k].mkdir(parents=True, exist_ok=True)
    if not P["image"].exists():
        P["image"].symlink_to(a.image.resolve())
    tf = W / "timing.json"
    T = json.loads(tf.read_text()) if tf.exists() else dict(stem=stem, set=a.set, image=str(a.image.resolve()), stages={})
    for name in a.stages:
        sec = stage(name, P, stem, a.set)
        T["stages"][name] = dict(seconds=sec, device=DEVICE[name], learned=LEARNED.get(name, "hand-designed"))
        tf.write_text(json.dumps(T, indent=1))
        print(f"{stem} {name:7s} {sec:7.1f} s  {DEVICE[name]}", flush=True)
    T["total_seconds"] = sum(v["seconds"] for v in T["stages"].values())
    tf.write_text(json.dumps(T, indent=1))
    print(f"{stem} total {T['total_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
