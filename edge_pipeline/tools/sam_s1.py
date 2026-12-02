#!/usr/bin/env python3
"""SAM object regions (METRICS.md "SAM object regions"): CONFIGURATION, NOT ORACLE. S1 rebuilt with the object-partition
boundary pixels added to S1's forced-max (ridge) set. Runs in the ../edges uv project (scikit-image), as s1_worker does.

    uv run --offline --frozen --project edges python edge_pipeline/tools/sam_s1.py STEM [STEM ...]

The cached surface (outputs/regions/surface/<stem>.npz, f with the ridges already at fmax) is read; the object boundary
(outputs/sam_regions/partition/<stem>.npz, key boundary) is set to fmax = f.max(); then tools/s1_worker.py's own h-loop
body runs for h 0.5, min_marker_area 16 (copied line for line). Gate: the same steps with no extra ridge reproduce the
cached units (outputs/regions/s1/h0.5_a16/<stem>.npz) byte for byte. Writes outputs/sam_regions/s1/<stem>.npz (units).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve()
EP = HERE.parents[1]
SURF = EP / "outputs" / "regions" / "surface"
S1C = EP / "outputs" / "regions" / "s1" / "h0.5_a16"
PART = EP / "outputs" / "sam_regions" / "partition"
OUT = EP / "outputs" / "sam_regions" / "s1"
H_, AREA = 0.5, 16


def s1_units(f, h=H_, area=AREA):
    """tools/s1_worker.py one(): the body of `for h in hs`, line for line, up to units."""
    from skimage.morphology import local_minima, reconstruction
    from skimage.segmentation import watershed
    res_ = 2 * np.finfo(np.float32).resolution * np.abs(f)
    rec = reconstruction((f + np.float32(h) + res_).astype(np.float32), f, method="erosion").astype(np.float32)
    mk = local_minima(rec, connectivity=2, allow_borders=True)
    lab, n = ndi.label(mk, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= area
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    markers = remap[lab]
    units = watershed(f, markers, connectivity=1).astype(np.int32)
    return units


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    for stem in sys.argv[1:]:
        with np.load(SURF / f"{stem}.npz") as z:
            f = z["f"].astype(np.float32)
        with np.load(S1C / f"{stem}.npz") as z:
            cached = z["units"].astype(np.int32)
        u0 = s1_units(f.copy())
        gate = bool(u0.tobytes() == cached.tobytes())
        with np.load(PART / f"{stem}.npz") as z:
            B = z["boundary"].astype(bool)
        f2 = f.copy()
        fmax = np.float32(f.max())
        new_ridge = B & (f2 < fmax)
        f2[B] = fmax
        u = s1_units(f2)
        np.savez_compressed(OUT / f"{stem}.npz", units=u)
        rec[stem] = dict(gate_reproduces_cached=gate, n_units_cached=int(cached.max()), n_units_new=int(u.max()),
                         boundary_px=int(B.sum()), new_ridge_px=int(new_ridge.sum()),
                         npz_sha256=hashlib.sha256((OUT / f"{stem}.npz").read_bytes()).hexdigest())
        print(stem, rec[stem], flush=True)
    (OUT / "s1.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
