#!/usr/bin/env python3
"""Continuous base detector, Phase 1: the frozen side (METRICS.md "Continuous base edge detector, Phase 1").

Runs the frozen h29_h35sb runner and the frozen exporter (default arm) into outputs/cbase_p1/frozen/ (their own
outputs folder; no frozen file, output or cache is written), then derives with the frozen common.dist_to (cv2):
  G         dist_to(released material) <= 2.0                     the frozen gate (glossy_h35sb.py:96)
  d_bg      dist_to(illum | material)                             background = d_bg >= 20 (with validity, cbase_p1.py)
  R_frozen  k(dist_to(illum)), r0 2, sigma 1, candidates_v2.w_illum's own expression (float32)
and checks gate 1: the exporter's illum equals the runner's h29_h35sb illum.

    illumination_edge/run.sh cbase_p1_frozen.py [--stems taiwei_cui_084 taiwei_cui_070 taiwei_cui_075]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "cbase_p1"
STEMS = ["taiwei_cui_084", "taiwei_cui_070", "taiwei_cui_075"]
RAW_DIR = C.OUT / "det" / "step_raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="+", default=STEMS)
    a = ap.parse_args()
    fz = OUT / "frozen"
    io = ["--stems", *a.stems, "--img-dir", str(C.IMAGE_DIR), "--isd-dir", str(C.ISD_DIR), "--raw-dir", str(RAW_DIR),
          "--geom-dir", str(C.GEOM_DIR)]
    subprocess.run([sys.executable, str(HERE / "glossy_h35sb.py"), "run", *io, "--out", str(fz / "runner"), "--workers", "3"], check=True)
    subprocess.run([sys.executable, str(HERE / "export_weights.py"), "run", *io, "--out", str(fz / "export"), "--arms", "default",
                    "--workers", "3"], check=True)
    (fz / "aux").mkdir(parents=True, exist_ok=True)
    gate = {}
    for s in a.stems:
        rn = np.load(fz / "runner" / "h29_h35sb" / f"{s}.npz")
        ex = np.load(fz / "export" / "default" / f"{s}.npz")
        illum, mat = rn["illum"].astype(bool), rn["material"].astype(bool)
        gate[s] = bool(np.array_equal(ex["illum"].astype(bool), illum))
        d = C.dist_to(illum)
        R = np.where(d <= 2.0 + 3 * 1.0, np.exp(-np.maximum(d - 2.0, 0) ** 2 / (2 * 1.0 ** 2)), 0).astype(np.float32)
        w_geom = np.load(C.GEOM_DIR / f"{s}.npz")["w"].astype(np.float32)
        np.savez_compressed(fz / "aux" / f"{s}.npz", illum=illum, material=mat, G=C.dist_to(mat) <= 2.0,
                            d_bg=C.dist_to(illum | mat).astype(np.float32), R_frozen=R, w_union=ex["w_union"],
                            w_illum=ex["w_illum"], w_geom=w_geom)
        print(s, "gate 1 (exporter illum == runner illum):", gate[s], "| illum px", int(illum.sum()), "material px", int(mat.sum()))
    (fz / "gate1.json").write_text(json.dumps(gate, indent=1))
    if not all(gate.values()):
        raise SystemExit("gate 1 failed")


if __name__ == "__main__":
    main()
