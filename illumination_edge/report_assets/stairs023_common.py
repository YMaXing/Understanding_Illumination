"""Shared paths and hand-drawn masks for the amir_adnan_023 stairs diagnostic (val; development data; information only).

Read-only on every cache: the stored configuration-3 workdir, the pipeline-study runs and the review CSV are only read.
Everything is written under OUT. No test-split image or result is loaded (STEM is val in metrics/splits/split100.json).
Pure numpy + cv2, so every env (edges, edge_pipeline / metrics, torch) can import it.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CB = PP.legacy("codebase")                               # the training checkout: configuration 3's stored workdir and solver
STEM = "amir_adnan_023"
WORK = CB / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3" / STEM    # stored configuration-3 workdir (read-only)
PS = PP.root("pipeline_study")
RUNS = {"cfg3": WORK / f"{STEM}_optimum.npz",
        "d": PS / "runs" / "d_soft_conf.g_none.r_frozen" / STEM / f"{STEM}_optimum.npz",
        "c": PS / "runs" / "c_disc_conf.g_none.r_frozen" / STEM / f"{STEM}_optimum.npz"}
BUNDLES = {"cfg3": WORK / "bundle" / f"{STEM}.npz",
           "d": PS / "bundles" / "d_soft_conf.g_none.r_frozen" / f"{STEM}.npz",
           "c": PS / "bundles" / "c_disc_conf.g_none.r_frozen" / f"{STEM}.npz"}
PAIRS_CSV = PP.root("report_assets") / "review" / "val_pairs" / f"{STEM}_pairs.csv"
OUT = PP.root("report_assets") / "review" / "val_pairs" / f"{STEM}_stairs"
H, W = 1023, 768
CROP = (slice(600, 1023), slice(0, 768))                # rows y 600-1022, columns x 0-767 (the brief's x 0-768, y 600-1023)
DISTANT = ("t=1795060233174", "t=1795060243309", "t=1795060229431")

# Hand-drawn from full-resolution gridded crops of the input (x = column, y = row). The stairs: every step from the top
# step's front edge (y 701) to the image bottom, left image edge to the right handrail / plants / planter pot.
STAIR_POLY = [(0, 701), (712, 701), (712, 778), (700, 782), (668, 830), (650, 870), (650, 905), (667, 1022), (0, 1022)]
# The handrails and posts standing on the stairs (polylines, drawn 7 px wide); they are not stair surface.
RAIL_LINES = [
    [(243, 640), (200, 720), (165, 780), (145, 815), (128, 828), (122, 845), (122, 925), (145, 928)],   # left handrail
    [(148, 820), (148, 1002)], [(187, 750), (187, 925)], [(230, 680), (230, 825)], [(267, 640), (267, 747)],
    [(287, 640), (287, 705)],                                                                          # posts
]
RAIL_WIDTH = 7


def stair_masks():
    """(stairs, rail): stairs = inside STAIR_POLY and not on a rail; rail = the drawn rails inside the polygon."""
    import cv2
    poly = np.zeros((H, W), np.uint8)
    cv2.fillPoly(poly, [np.array(STAIR_POLY, np.int32)], 1)
    rail = np.zeros((H, W), np.uint8)
    for ln in RAIL_LINES:
        cv2.polylines(rail, [np.array(ln, np.int32)], False, 1, RAIL_WIDTH)
    poly, rail = poly.astype(bool), rail.astype(bool)
    return poly & ~rail, poly & rail


def pairs():
    import csv
    return list(csv.DictReader(open(PAIRS_CSV)))


def split_guard():
    sp = json.loads((CB / "metrics" / "splits" / "split100.json").read_text())
    s = {r["stem"]: r["split"] for r in sp["images"]}[STEM]
    if s != "val":
        raise SystemExit(f"{STEM} is {s}, not val: refused")
