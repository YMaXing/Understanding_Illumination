#!/usr/bin/env python3
"""Batch-mode runner (METRICS.md "Part M rulings", item 2): the end-to-end runner's stages, each once over many images in
one process, so that each learned model is loaded once and the solver compiled once. Configuration 3 only.

    taskset -c 0-3 edge_pipeline/run.sh tools/e2e_batch.py --root ROOT [--stems S ...] [--cap 20000]
    taskset -c 0-3 edge_pipeline/run.sh tools/e2e_batch.py --root ROOT --solve-only --solve-out ROOT_B    # determinism

Default stems: the 80 train + val images (the test split is refused). Each image gets a work folder ROOT/<stem>/ with the
runner's layout (e2e_optimum.paths), so the outputs compare file by file with the per-image runner's. The stages run in
this order, each in a fresh process in its own environment (tools/e2e_batch_worker.py):
  isd, det_step, det_cand, probe, geom, export, s1, v1bundle, rho, cscore, bundle, solve
(det_step + det_cand together are the runner's det stage). For each stage the process's wall time is measured here; its
per-image call times come from the worker. Start-up = wall − Σ per-image calls (process start, imports, model loading;
for the solve also the compile, which is taken out of each image's call). Writes ROOT/batch_timing.json (and, with
--solve-only, the solve's timing under --solve-out).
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
sys.path.insert(0, str(HERE.parent))
from edge_pipeline import sources as SRC  # noqa: E402

WORKER = HERE.parent / "e2e_batch_worker.py"
LOGCHROMA = CODEBASE / "log_chromaticity"
GEOMREPO = CODEBASE / "geometry" / "dedicated"
EDGES = CODEBASE / "edges"
IE = CODEBASE / "illumination_edge"
STAGES = ("isd", "det_step", "det_cand", "probe", "geom", "export", "s1", "v1bundle", "rho", "cscore", "bundle", "solve")
UVR = ["uv", "run", "--offline", "--frozen"]


def cmd(stage):
    """(argv prefix, cwd) of the stage's environment, as the runner starts it."""
    if stage == "isd":
        return UVR + ["--project", str(LOGCHROMA), "python"], LOGCHROMA
    if stage in ("det_step", "probe", "s1"):
        return UVR + ["--project", str(EDGES), "python"], CODEBASE
    if stage in ("det_cand", "export"):
        return [str(IE / "run.sh")], CODEBASE
    if stage == "geom":
        return UVR + ["python"], GEOMREPO
    if stage == "solve":
        return [str(CODEBASE / "training" / "run.sh")], CODEBASE
    return [str(EDGE / "run.sh")], CODEBASE


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1", UV_FROZEN="1",
             UV_NO_SYNC="1")
    return e


def run_stage(stage, jobs, root, cap, out=None):
    pre, cwd = cmd(stage)
    jp, tp = root / f"_jobs_{stage}.json", root / f"_timing_{stage}.json"
    jp.write_text(json.dumps(dict(jobs=jobs, cap=cap, out=out), indent=1))
    t0 = time.time()
    with open(root / f"_log_{stage}.txt", "w") as f:
        r = subprocess.run(["taskset", "-c", "0-3", *pre, str(WORKER), stage, str(jp), str(tp)], cwd=cwd, env=env(),
                           stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if r.returncode:
        raise SystemExit(f"stage {stage} failed; see {root / f'_log_{stage}.txt'}")
    T = json.loads(tp.read_text())
    T["wall_seconds"] = wall
    comp = T.get("compile_seconds", {})
    T["warm_per_image"] = {s: v - comp.get(s, 0.0) for s, v in T["per_image"].items()}
    T["startup_seconds"] = wall - sum(T["warm_per_image"].values())
    print(f"{stage:9s} wall {wall:7.1f} s  start-up {T['startup_seconds']:6.1f} s  "
          f"warm median {sorted(T['warm_per_image'].values())[len(jobs) // 2]:6.2f} s", flush=True)
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stems", nargs="+", default=None)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--stages", nargs="+", default=list(STAGES))
    ap.add_argument("--solve-only", action="store_true")
    ap.add_argument("--solve-out", type=Path, default=None)
    a = ap.parse_args()
    if not a.root.is_absolute() or (a.solve_out is not None and not a.solve_out.is_absolute()):
        raise SystemExit("--root and --solve-out must be absolute paths (run.sh changes the directory)")
    from edge_pipeline.aux_inputs import set_of
    tab = SRC.split_table()
    stems = a.stems or sorted(s for s, r in tab.items() if r["split"] in ("train", "val"))
    bad = [s for s in stems if tab.get(s, {}).get("split") == "test"]
    if bad:
        raise SystemExit(f"refused (network test split): {bad}")
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in stems:
        st = set_of(s)
        img = Path(SRC.set_config(st)["img"][s])
        W = root / s
        (W / "images").mkdir(parents=True, exist_ok=True)
        (W / "logs").mkdir(exist_ok=True)
        if not (W / "images" / f"{s}.tif").exists():
            (W / "images" / f"{s}.tif").symlink_to(img.resolve())
        jobs.append(dict(stem=s, set=st, W=str(W), image=str(img)))
    if a.solve_only:
        ob = a.solve_out.resolve()
        ob.mkdir(parents=True, exist_ok=True)
        T = run_stage("solve", jobs, ob, a.cap, out={j["stem"]: str(ob / j["stem"]) for j in jobs})
        (ob / "batch_timing.json").write_text(json.dumps(dict(stems=stems, cap=a.cap, bundles_from=str(root), stages=dict(solve=T)), indent=1))
        return
    tf = root / "batch_timing.json"
    R = json.loads(tf.read_text()) if tf.exists() else dict(stems=stems, cap=a.cap, stages={})
    for st in a.stages:
        R["stages"][st] = run_stage(st, jobs, root, a.cap)
        tf.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
