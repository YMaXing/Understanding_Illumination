#!/usr/bin/env python3
"""One stage of the batch-mode runner over many images, in one process (edge_pipeline/tools/e2e_batch.py; METRICS.md
"Part M rulings", item 2). Started by e2e_batch.py in the stage's own environment, never by hand:

    <env python> tools/e2e_batch_worker.py STAGE JOBS.json TIMING.json

JOBS.json: dict(jobs=[dict(stem, set, W, image)], cap=..., out=None | {stem: dir}). Each image's work folder W has the
runner's layout (e2e_optimum.paths). Each stage calls the same per-image function the runner's command reaches, with the
same arguments, once per image:
  isd        make_isd_and_logchroma.main (argv as the runner), load_vit memoized (the ViT is loaded once)
  det_step   edges.run_canny_batch.main on the one-image input folder, as candidates.step_batch builds it (workers 1)
  det_cand   candidates.run on the image (the runner's names; its step_batch is a no-op here: det_step wrote _step)
  probe      step_probe.probe
  geom       illum_baseline cli.main(["infer", ...]) as the runner, Calibrator and DepthEstimator memoized (loaded once)
  export     export_fields._one on the runner's "paths" job (the frozen-file checks of cmd_run run once, first)
  s1         s1_worker.one on the runner's job (h 0.5, minimum marker area 16)
  v1bundle / rho / cscore / bundle   e2e_optimum.stage (in-process; lookups redirected per image)
  solve      e2e_solve.solve_stem (the solver compiled once per process; compile_seconds reported per image)
Writes TIMING.json: dict(stage, preload_seconds, per_image={stem: seconds}, compile_seconds={stem: ...} for the solve).
"""

import json
import os
import sys
import time
from pathlib import Path

T_START = time.time()
HERE = Path(__file__).resolve()
sys.path.pop(0)                                   # the tools folder would shadow same-named modules of other envs
EDGE = HERE.parents[1]
CODEBASE = EDGE.parent
LOGCHROMA = CODEBASE / "log_chromaticity"
GEOMREPO = CODEBASE / "geometry" / "dedicated"
IE = CODEBASE / "illumination_edge"
TRAINING = CODEBASE / "training"


def memo(f):
    cache = {}

    def g(*a):
        if a not in cache:
            cache[a] = f(*a)
        return cache[a]
    return g


def main():
    stage, jobs_p, timing_p = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    J = json.loads(jobs_p.read_text())
    jobs = J["jobs"]
    out = J.get("out") or {}
    T = dict(stage=stage, per_image={}, n=len(jobs))
    t0 = time.time()
    if stage == "isd":
        sys.path.insert(0, str(LOGCHROMA))
        os.chdir(LOGCHROMA)
        import make_isd_and_logchroma as M
        M.load_vit = memo(M.load_vit)
        M.load_vit("cuda")

        def call(j):
            W = Path(j["W"])
            sys.argv = ["make_isd_and_logchroma.py", str(W / "images"), str(W / "isd"), "--no-preview", "--device", "cuda"]
            M.main()
    elif stage == "det_step":
        sys.path.insert(0, str(CODEBASE))
        os.chdir(CODEBASE)
        import edges.run_canny_batch as RC

        def call(j):
            W = Path(j["W"])
            out_dir = W / "det" / "_step"
            src = out_dir.parent / f"{out_dir.name}_inputs"         # as candidates.step_batch
            src.mkdir(parents=True, exist_ok=True)
            p = W / "images" / f"{j['stem']}.tif"
            link = src / p.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(p.resolve())
            if RC.main(["--detector", "step", "--in", str(src), "--out", str(out_dir), "--workers", "1", "--overwrite"]):
                raise SystemExit(f"{j['stem']}: step detector failed")
    elif stage in ("det_cand", "probe", "export"):
        sys.path.insert(0, str(IE))
        os.chdir(CODEBASE)
        if stage == "det_cand":
            import candidates as CA
            import common as C
            CA.step_batch = lambda *a, **k: None
            names = ["step_minus_material"] + [b for b in CA.BASELINES if b != "ref_w0.5"]   # cmd_run without --geom-dir

            def call(j):
                W = Path(j["W"])
                CA.run(C.list_images(W / "images"), W / "isd", None, W / "det", names, False, 1, False)
        elif stage == "probe":
            import step_probe as SP

            def call(j):
                W = Path(j["W"])
                (W / "probe").mkdir(parents=True, exist_ok=True)
                SP.probe(str(W / "images" / f"{j['stem']}.tif"), str(W / "probe"))
        else:
            import export_fields as EF
            import glossy_h35sb as GS
            GS.check_frozen()
            EF.check_copy_source()
            excl = EF.test_split_stems()

            def call(j):
                W, s = Path(j["W"]), j["stem"]
                if s in excl:
                    raise SystemExit(f"refused (network test split): {s}")
                r = EF._one((j["set"], s, W / "images" / f"{s}.tif", W / "isd" / f"{s}_isd.tiff", W / "det" / "step_raw" / f"{s}.npz",
                             W / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz", str(W / "export"), str(W / "probe")))
                if not r[1]:
                    raise SystemExit(f"{s}: export gate failed {r[2]}")
    elif stage == "s1":
        sys.path.insert(0, str(EDGE / "tools"))
        os.chdir(CODEBASE)
        import s1_worker as S1

        def call(j):
            W, s = Path(j["W"]), j["stem"]
            job = dict(set=j["set"], stem=s, image=str(W / "images" / f"{s}.tif"), raw=str(W / "det" / "step_raw" / f"{s}.npz"),
                       export=str(W / "export" / f"{s}.npz"), geom=str(W / "geom" / "stage_b" / "geom_v1_1" / f"{s}.npz"),
                       probe=str(W / "probe" / f"{s}_step.npz"))
            (W / "regions").mkdir(parents=True, exist_ok=True)
            S1.one(job, W / "regions", [0.5], 16)
    elif stage == "geom":
        sys.path.insert(0, str(GEOMREPO))
        os.chdir(GEOMREPO)
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        from illum_baseline import calib, cli, depth
        from illum_baseline import stage_a as SA
        calib.Calibrator = memo(calib.Calibrator)
        depth.DepthEstimator = memo(depth.DepthEstimator)
        W0 = Path(jobs[0]["W"])
        args = cli.build_parser().parse_args(["infer", "-i", str(W0 / "images"), "-o", str(W0 / "geom"), "--no-viz"])
        cfg = cli._cfg(args)
        dev = SA.resolve_device(cfg.device)
        calib.Calibrator(cfg.geocalib.weights, cfg.geocalib.camera_model, dev, cfg.seed)
        depth.DepthEstimator(cfg.da3.model_id, cfg.da3.process_res, cfg.da3.process_res_method, dev, cfg.seed)

        def call(j):
            W = Path(j["W"])
            if cli.main(["infer", "-i", str(W / "images"), "-o", str(W / "geom"), "--no-viz"]):
                raise SystemExit(f"{j['stem']}: geometry failed")
    elif stage in ("v1bundle", "rho", "cscore", "bundle"):
        sys.path.insert(0, str(EDGE))
        sys.path.insert(0, str(EDGE / "tools"))
        import cv2  # noqa: F401
        import e2e_optimum as EO
        import phase8d  # noqa: F401
        import phase8f  # noqa: F401
        from edge_pipeline import pipeline  # noqa: F401

        def call(j):
            W, s = Path(j["W"]), j["stem"]
            EO.stage(stage, EO.paths(W, s, "cfg3"), s, j["set"], "cfg3")
    elif stage == "solve":
        sys.path.insert(0, str(TRAINING))
        sys.path.insert(0, str(TRAINING / "tools"))
        import torch
        import e2e_solve as ES
        torch.zeros(1, device="cuda")
        T["compile_seconds"], T["it"], T["converged"] = {}, {}, {}

        def call(j):
            W, s = Path(j["W"]), j["stem"]
            rec = ES.solve_stem(W / "bundle", s, W / "images" / f"{s}.tif", Path(out.get(s, W)), cap=J["cap"])
            T["compile_seconds"][s], T["it"][s], T["converged"][s] = rec["compile_seconds"], rec["it"], rec["converged"]
    else:
        raise SystemExit(f"unknown stage {stage}")
    T["preload_seconds"] = time.time() - t0
    T["import_seconds"] = t0 - T_START
    for j in jobs:
        t = time.time()
        call(j)
        T["per_image"][j["stem"]] = time.time() - t
        print(stage, j["stem"], "%.2f s" % T["per_image"][j["stem"]], flush=True)
    timing_p.write_text(json.dumps(T, indent=1))


if __name__ == "__main__":
    main()
