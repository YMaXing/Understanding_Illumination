#!/usr/bin/env python3
"""Phase 6 Part B recipe check (read-only), run in the geometry/dedicated uv project so the geometry code's own
functions are used: illum_baseline.outputs.deliverable_w (bilinear cv2.resize of the upright network-resolution w,
clip to [w_min, 1], to the stored frame) and illum_baseline.io_tiff.to_upright.

    cd geometry/dedicated && uv run --offline --frozen python ../../edge_pipeline/tools/geom_recipe_worker.py JOBS.json OUT.json

Per image (stored geom_v1_1 npz + its stage-A frames record):
  w_net check   np.minimum.reduce of the cached channel w_net (depth, fold, laplacian; float16) vs the stored w_net
  w check       deliverable_w(that min as float64, upright_WxH, orientation, w_clip 0.05).astype(float16) vs stored w,
                bit for bit; mismatch count and max |diff|
  (geometry's own run computes the min in float64 before any float16 rounding; the cache holds only float16 channels)
With --nolap PATHDIR it also writes w_geom_nolap = the same recipe on depth and fold only (float16, stored frame), for
the images given, to PATHDIR/<stem>.npz. Writes nothing else; imports nothing from edge_pipeline.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geometry" / "dedicated"))   # illum_baseline is not installed
from illum_baseline.io_tiff import to_upright  # noqa: E402
from illum_baseline.outputs import deliverable_w  # noqa: E402

W_CLIP = 0.05


def one(job, nolap_dir):
    z = np.load(job["geom"])
    fr = json.loads(Path(job["stage_a_json"]).read_text())["frames"]
    o = int(fr["orientation_applied"])
    ch = {k: z[f"{k}_w_net"] for k in ("depth", "fold", "laplacian")}
    wn16 = np.minimum.reduce([ch[k] for k in ("depth", "fold", "laplacian")])
    r = dict(stem=job["stem"], orientation=o, w_net_equal=bool(np.array_equal(wn16, z["w_net"])))
    up = lambda a: to_upright(np.asarray(a), o)
    full = deliverable_w(up(wn16).astype(np.float64), tuple(fr["upright_WxH"]), o, W_CLIP).astype(np.float16)
    d = np.abs(full.astype(np.float64) - z["w"].astype(np.float64))
    r |= dict(w_equal=bool(np.array_equal(full, z["w"])), w_mismatch_px=int((full != z["w"]).sum()), w_px=int(full.size),
              w_max_abs_diff=float(d.max()), w_mismatch_lt05_flip=int(((full < 0.5) != (z["w"] < 0.5)).sum()))
    if nolap_dir:
        nl = deliverable_w(up(np.minimum(ch["depth"], ch["fold"])).astype(np.float64), tuple(fr["upright_WxH"]), o, W_CLIP).astype(np.float16)
        Path(nolap_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(nolap_dir) / f"{job['stem']}.npz", w=nl)
    return r


def main():
    J = json.loads(Path(sys.argv[1]).read_text())
    nolap = J.get("nolap_dir")
    res = [one(j, nolap) for j in J["jobs"]]
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(n=len(res), w_net_equal=sum(r["w_net_equal"] for r in res), w_equal=sum(r["w_equal"] for r in res),
                          mismatch_px=sum(r["w_mismatch_px"] for r in res), px=sum(r["w_px"] for r in res),
                          max_abs_diff=max(r["w_max_abs_diff"] for r in res),
                          lt05_flips=sum(r["w_mismatch_lt05_flip"] for r in res)), indent=1))


if __name__ == "__main__":
    main()
