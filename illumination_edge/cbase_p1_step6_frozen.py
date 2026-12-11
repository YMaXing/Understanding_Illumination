#!/usr/bin/env python3
"""Continuous base Phase 1, step 6, frozen side (METRICS.md "Phase 1, steps 5-6"): the frozen h29_h35sb runner and the
frozen exporter (default arm) on the 80 train + val images (the 42 and the 38, inputs from edge_pipeline sources.set_config),
run into outputs/cbase_p1/step6/ through per-stem input symlinks. Writes aux/<stem>.npz with G (dist_to(released
material) <= 2), w_illum (exporter), w_geom; checks gate 1 (exporter illum == runner illum) and the reference gate (runner
illum / material == an existing frozen run, where one exists).

    illumination_edge/run.sh cbase_p1_step6_frozen.py [--workers 12]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "edge_pipeline"))
from edge_pipeline import sources as SRC   # noqa: E402

OUT = C.OUT / "cbase_p1" / "step6"
REFS = [C.OUT / "study1" / "_frozen_runner" / "h29_h35sb", SRC.FRESH / "frozen_runner" / "h29_h35sb"]


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(Path(src).resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    cfgs = {n: SRC.set_config(n) for n in {n for n, _ in jobs}}
    inp = OUT / "inputs"
    for n, s in jobs:
        c = cfgs[n]
        link(c["img"][s], inp / "img" / f"{s}.tif")
        link(c["isd"][s], inp / "isd" / f"{s}_isd.tiff")
        link(Path(c["raw"]) / f"{s}.npz", inp / "raw" / f"{s}.npz")
        link(Path(c["geom"]) / f"{s}.npz", inp / "geom" / f"{s}.npz")
    stems = [s for _, s in jobs]
    io = ["--stems", *stems, "--img-dir", str(inp / "img"), "--isd-dir", str(inp / "isd"), "--raw-dir", str(inp / "raw"),
          "--geom-dir", str(inp / "geom")]
    w = str(a.workers)
    if not all((OUT / "runner" / "h29_h35sb" / f"{s}.npz").exists() for s in stems):
        subprocess.run([sys.executable, str(HERE / "glossy_h35sb.py"), "run", *io, "--out", str(OUT / "runner"), "--workers", w], check=True)
    if not all((OUT / "export" / "default" / f"{s}.npz").exists() for s in stems):
        subprocess.run([sys.executable, str(HERE / "export_weights.py"), "run", *io, "--out", str(OUT / "export"), "--arms", "default",
                        "--workers", w], check=True)
    (OUT / "aux").mkdir(parents=True, exist_ok=True)
    rep = dict(jobs=[dict(set=n, stem=s) for n, s in jobs], gate1={}, ref={})
    for n, s in jobs:
        rn = np.load(OUT / "runner" / "h29_h35sb" / f"{s}.npz")
        ex = np.load(OUT / "export" / "default" / f"{s}.npz")
        illum, mat = rn["illum"].astype(bool), rn["material"].astype(bool)
        rep["gate1"][s] = bool(np.array_equal(ex["illum"].astype(bool), illum))
        for r in REFS:
            if (r / f"{s}.npz").exists():
                z = np.load(r / f"{s}.npz")
                rep["ref"][s] = dict(ref=str(r), equal=bool(np.array_equal(z["illum"].astype(bool), illum)
                                                            and np.array_equal(z["material"].astype(bool), mat)))
                break
        gw = np.load(inp / "geom" / f"{s}.npz")["w"].astype(np.float32)
        np.savez_compressed(OUT / "aux" / f"{s}.npz", G=C.dist_to(mat) <= 2.0, w_illum=ex["w_illum"], w_geom=gw)
    ok = all(rep["gate1"].values()) and all(v["equal"] for v in rep["ref"].values())
    rep["ok"] = ok
    rep["n_ref_checked"] = len(rep["ref"])
    (OUT / "frozen_gates.json").write_text(json.dumps(rep, indent=1))
    print("gate 1:", sum(rep["gate1"].values()), "/", len(jobs), "| reference gate:",
          sum(v["equal"] for v in rep["ref"].values()), "/", len(rep["ref"]))
    if not ok:
        raise SystemExit("frozen-side gate failed")


if __name__ == "__main__":
    main()
