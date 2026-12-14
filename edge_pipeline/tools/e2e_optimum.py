#!/usr/bin/env python3
"""Raw TIFF → R and L: the per-image optimum end to end (Phase 7m Part M; METRICS.md "Phase 7m, Part M" and "Part M,
amended"). The default is the frozen method, configuration 3 (the soft score merger); --config base is the regions-v1
chain.

    taskset -c 0-3 edge_pipeline/run.sh tools/e2e_optimum.py IMAGE.tif --out WORKDIR [--config cfg3|base] [--set NAME]

Every stage is the existing command or function, called for this one image (nothing is re-implemented); all write into
WORKDIR only:
  isd       log_chromaticity/make_isd_and_logchroma.py --no-preview --device cuda        (learned: ISD ViT; GPU)
  det       illumination_edge candidates.py run --candidates step_minus_material --baselines (frozen step detector; CPU)
  probe     illumination_edge/step_probe.py (edges env)                                    (CPU)
  geom      geometry/dedicated: python -m illum_baseline infer --no-viz (geom_v1_1)  (learned: DA3 metric large, GeoCalib; GPU)
  export    illumination_edge export_fields.py paths (the frozen h29 / H35-SB fields and their gate)       (CPU)
  s1        edge_pipeline/tools/s1_worker.py (h 0.5, minimum marker area 16; edges env)                    (CPU)
  v1bundle  the regions-v1 bundle (configs/illum_only_regions_v1.yaml) -> WORKDIR/bundle_v1 (cfg3; its ISD feeds rho and
            cscore) or WORKDIR/bundle (base)                                                                (CPU)
  rho       tools/phase8d.py _rho_one: the label-free contour points, pair-scale depths and ρ (cfg3)           (CPU)
  cscore    tools/phase8f.py _cs_one: the score model (outputs/phase8f/score, chosen v1 GBT) on every step contour;
            a train image gets its out-of-fold model, any other image the full train-fitted model (cfg3)   (learned; CPU)
  bundle    configuration 3's bundle (configs/phase8f/C/illum_only_regions_v3_soft_b4_g0.5.yaml) -> WORKDIR/bundle (cfg3)
  solve     training/tools/e2e_solve.py (training/run.sh; the tools/phase7l_runs.py solve on WORKDIR/bundle, at the frozen
            cap 20,000 unless --cap)                                                                        (GPU)
pipeline.run and the two tools find their inputs by set name and module-level folders; this process points
sources.set_config / export_dir / assert_allowed (the test split stays refused), regions.s1_root, regions_v4.RHO_DIR,
regions_v5.CSCORES, phase8d.RHO / V1B and phase8f.CS / V1B at WORKDIR (no file is edited). The contour-score manifest:
for an image in the pinned manifest (outputs/phase8f/cscores/thresholds.json, the config's score_cache_sha256) the pinned
file is copied verbatim; for any other image WORKDIR gets the pinned manifest plus that image's entry and a copy of the
config whose score_cache_sha256 names it. Every uv call runs with UV_OFFLINE, UV_FROZEN and UV_NO_SYNC; no bytecode is
written. Writes WORKDIR/timing.json and, from the solve, <stem>_R.tiff, <stem>_L.tiff, <stem>_optimum.npz / .json.
"""

import argparse
import json
import os
import shutil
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

LOGCHROMA = CODEBASE / "log_chromaticity"
GEOMREPO = CODEBASE / "geometry" / "dedicated"
IE = CODEBASE / "illumination_edge"
CONFIG_V1 = EDGE / "configs" / "illum_only_regions_v1.yaml"
CONFIG_C3 = EDGE / "configs" / "phase8f" / "C" / "illum_only_regions_v3_soft_b4_g0.5.yaml"
PINNED = SRC.OUT / "phase8f" / "cscores" / "thresholds.json"
CREATED_V1 = "2026-11-27T00:00:00"                       # tools/phase4c_bundles.py CREATED
CREATED_C3 = "2026-11-28T00:00:00"                       # tools/phase8f.py CREATED
STAGES = dict(base=("isd", "det", "probe", "geom", "export", "s1", "v1bundle", "solve"),
              cfg3=("isd", "det", "probe", "geom", "export", "s1", "v1bundle", "rho", "cscore", "bundle", "solve"))
DEVICE = dict(isd="GPU", det="CPU", probe="CPU", geom="GPU", export="CPU", s1="CPU", v1bundle="CPU", rho="CPU", cscore="CPU",
              bundle="CPU", solve="GPU")
LEARNED = dict(isd="ISD ViT (log_chromaticity/model/vit_12_linear.pth)",
               geom="Depth Anything 3 metric large + GeoCalib (stage A); stage B hand-designed",
               cscore="fitted score model (outputs/phase8f/score/model_v1_gbt.json, gradient-boosted trees)")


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
    """The split guard: a test stem is refused unless the owner-approved narrow override admits it (sources.assert_allowed
    via test_override; image-only; the admission installs the process's annotation refusal). DECISIONS 2026-12-13."""
    t = SRC.split_table()
    if stem in t and t[stem]["split"] == "test":
        SRC.assert_allowed(stem)


def paths(W, stem, config):
    return dict(images=W / "images", image=W / "images" / f"{stem}.tif", isd=W / "isd", det=W / "det", raw=W / "det" / "step_raw",
                probe=W / "probe", geom=W / "geom", geom_b=W / "geom" / "stage_b" / "geom_v1_1", export=W / "export",
                regions=W / "regions", bundle=W / "bundle", bundle_v1=(W / "bundle_v1" if config == "cfg3" else W / "bundle"),
                rho=W / "rho", cscores=W / "cscores", v1b=W / "v1b", logs=W / "logs", W=W)


_ORIG = {}


def redirect(P, stem, setname):
    """This process only: point every by-name lookup at WORKDIR for this image (re-pointed on every call, so a batch
    process can loop over images; the originals are kept from the first call)."""
    import phase8d as P8D
    import phase8f as P8F
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import regions_v5 as R5
    if not _ORIG:
        _ORIG.update(assert_allowed=SRC.assert_allowed, known=SRC.split_table())
    cfg_paths = dict(name=setname, stems=[stem], img={stem: P["image"]}, isd={stem: P["isd"] / f"{stem}_isd.tiff"},
                     det=P["det"] / "step_minus_material", raw=P["raw"], geom=P["geom_b"], pairs=[], sky_n=0, excluded_test=[])
    SRC.set_config = lambda name: cfg_paths
    SRC.export_dir = lambda name: P["export"]
    known, real_assert = _ORIG["known"], _ORIG["assert_allowed"]
    SRC.assert_allowed = lambda s: real_assert(s) if s in known else None     # the test split stays refused
    RE.s1_root = lambda prm: P["regions"]
    R4.RHO_DIR = P["rho"]
    R5.CSCORES = P["cscores"]
    P8D.RHO, P8D.V1B = P["rho"], P["bundle_v1"]
    P["v1b"].mkdir(parents=True, exist_ok=True)
    link = P["v1b"] / "working_default_regions_v1"            # phase8f reads V1B / "working_default_regions_v1" for the ISD
    if not (link.is_symlink() or link.exists()):          # a dangling link (an interrupted run) also counts as present
        link.symlink_to(P["bundle_v1"])
    P8F.CS, P8F.V1B = P["cscores"], P["v1b"]


def build(P, stem, setname, config_path, out, created):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    redirect(P, stem, setname)
    cfg = CF.load(config_path)
    run = PL.run(cfg, setname, stem)
    WR.bundle_from_run(run, cfg, created=created).write(out)


def c3_config(P, stem):
    """The configuration-3 config for this image: the committed file when the image is in the pinned manifest, else a
    WORKDIR copy whose score_cache_sha256 names WORKDIR's manifest (pinned + this image)."""
    from edge_pipeline.hashing import file_sha256
    pinned = json.loads(PINNED.read_text())
    mine = P["cscores"] / "thresholds.json"
    if stem in pinned["npz_sha256"]:
        shutil.copyfile(PINNED, mine)
        return CONFIG_C3
    info = json.loads((P["cscores"] / f"{stem}.json").read_text())
    pinned["npz_sha256"] = dict(pinned["npz_sha256"], **{stem: info["npz_sha256"]})
    mine.write_text(json.dumps(pinned, indent=1))
    txt = CONFIG_C3.read_text()
    old = file_sha256(PINNED)
    if txt.count(old) != 1:
        raise SystemExit("the configuration-3 config does not pin the manifest it should")
    out = P["W"] / CONFIG_C3.name
    out.write_text(txt.replace(old, file_sha256(mine)))
    return out


def stage(name, P, stem, setname, config, cap=None):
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
    t0 = time.time()
    if name == "v1bundle":
        build(P, stem, setname, CONFIG_V1, P["bundle_v1"], CREATED_V1)
    elif name == "rho":
        redirect(P, stem, setname)
        import phase8d as P8D
        P8D._rho_one((setname, stem))
    elif name == "cscore":
        redirect(P, stem, setname)
        import phase8f as P8F
        P8F._cs_one((setname, stem))
    elif name == "bundle":
        build(P, stem, setname, c3_config(P, stem), P["bundle"], CREATED_C3)
    elif name == "solve":
        return sh([CODEBASE / "training" / "run.sh", "tools/e2e_solve.py", "--bundle-dir", P["bundle"], "--stem", stem,
                   "--image", P["image"], "--out", P["W"], *(["--cap", cap] if cap else [])], CODEBASE, P["logs"] / "solve.log")
    else:
        raise ValueError(name)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", choices=sorted(STAGES), default="cfg3")
    ap.add_argument("--set", default=None, help="the image's set name (default: its own set if known, else e2e)")
    ap.add_argument("--stages", nargs="+", default=None)
    ap.add_argument("--cap", type=int, default=None, help="solver cap (default: e2e_solve.FROZEN_CAP, 20,000)")
    a = ap.parse_args()
    stem = a.image.stem
    guard(stem)
    if a.set is None:
        try:
            from edge_pipeline.aux_inputs import set_of
            a.set = set_of(stem)
        except KeyError:
            a.set = "e2e"
    stages = a.stages or list(STAGES[a.config])
    bad = [s for s in stages if s not in STAGES[a.config]]
    if bad:
        raise SystemExit(f"stages {bad} are not part of --config {a.config}")
    W = a.out.resolve()
    P = paths(W, stem, a.config)
    for k in ("images", "logs"):
        P[k].mkdir(parents=True, exist_ok=True)
    if not P["image"].exists():
        P["image"].symlink_to(a.image.resolve())
    tf = W / "timing.json"
    T = json.loads(tf.read_text()) if tf.exists() else dict(stem=stem, set=a.set, config=a.config, image=str(a.image.resolve()), stages={})
    for name in stages:
        sec = stage(name, P, stem, a.set, a.config, a.cap)
        T["stages"][name] = dict(seconds=sec, device=DEVICE[name], learned=LEARNED.get(name, "hand-designed"))
        tf.write_text(json.dumps(T, indent=1))
        print(f"{stem} {name:8s} {sec:7.1f} s  {DEVICE[name]}", flush=True)
    T["total_seconds"] = sum(v["seconds"] for v in T["stages"].values())
    tf.write_text(json.dumps(T, indent=1))
    print(f"{stem} total {T['total_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
