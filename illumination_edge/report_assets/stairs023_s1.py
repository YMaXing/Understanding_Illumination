"""Stairs diagnostic, S1 units (edges env; counterfactual (c) input):

    cd <Project>/codebase && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project edges python <this file>

Runs configuration 3's own S1 worker (codebase/edge_pipeline/tools/s1_worker.py `one`, h 0.5, minimum marker area 16) on
the stored workdir's inputs twice:
  gate     exactly as stored: the units must equal the cached regions/s1/h0.5_a16 units, else stop;
  nodepth  the same with the geometry's depth_edge_mask set to all False in a copy of the geometry file (every other array
           copied unchanged), so the S1 surface has no occlusion ridges: the depth edges no longer bound S1 units.
Writes OUT/work/s1_gate/ and OUT/work/s1_nodepth/ only.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

sys.path.insert(0, str(SC.CB / "edge_pipeline" / "tools"))
import s1_worker  # noqa: E402


def job(geom):
    w = SC.WORK
    return dict(set="heldout", stem=SC.STEM, image=str(w / "images" / f"{SC.STEM}.tif"), raw=str(w / "det" / "step_raw" / f"{SC.STEM}.npz"),
                export=str(w / "export" / f"{SC.STEM}.npz"), geom=str(geom), probe=str(w / "probe" / f"{SC.STEM}_step.npz"))


def main():
    SC.split_guard()
    geom = SC.WORK / "geom" / "stage_b" / "geom_v1_1" / f"{SC.STEM}.npz"
    stored = np.load(SC.WORK / "regions" / "s1" / "h0.5_a16" / f"{SC.STEM}.npz")["units"]
    g = SC.OUT / "work" / "s1_gate"
    if g.exists():
        shutil.rmtree(g)
    r = s1_worker.one(job(geom), g, [0.5], 16)
    u = np.load(g / "s1" / "h0.5_a16" / f"{SC.STEM}.npz")["units"]
    print("gate", r, "units equal stored:", np.array_equal(u, stored))
    if not np.array_equal(u, stored):
        raise SystemExit("S1 gate failed: the stored units do not reproduce")
    n = SC.OUT / "work" / "s1_nodepth"
    if n.exists():
        shutil.rmtree(n)
    n.mkdir(parents=True)
    with np.load(geom) as z:
        arr = {k: z[k] for k in z.files}
    print("depth_edge_mask px (geometry resolution):", int(arr["depth_edge_mask"].sum()), arr["depth_edge_mask"].shape)
    arr["depth_edge_mask"] = np.zeros_like(arr["depth_edge_mask"])
    gp = n / f"{SC.STEM}_geom_nodepth.npz"
    np.savez(gp, **arr)
    r = s1_worker.one(job(gp), n, [0.5], 16)
    u2 = np.load(n / "s1" / "h0.5_a16" / f"{SC.STEM}.npz")["units"]
    print("nodepth", r, "units", int(stored.max()), "->", int(u2.max()))


if __name__ == "__main__":
    main()
