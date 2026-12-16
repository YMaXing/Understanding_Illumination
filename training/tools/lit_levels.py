#!/usr/bin/env python3
"""Per-image lit levels for the "never brighter than lit" penalty (pd_link, lam_lit), label-free (CPU; reads existing
solves, solves nothing, reads no label).

    training/run_cpu.sh tools/lit_levels.py [--set screen12] [--percentile 95] [--out FILE]

ℓ_lit,c = the per-channel P-th percentile (numpy, linear) of first-pass log L_c over the image's eligible pixels (the
bundle masks), the first pass being arm d first derivative on frozen regions (runs/d_soft_conf.g_none.r_frozen, Stage 1
solves). P = 95 (owner, 2026-12-13, from the reflection session's lit_check/labelfree.md). Also per image: pin_x, the
first pass's means of a and b over all pixels (the penalty's gauge pin), and the share of eligible pixels above the
level + m for m 0.1 and 0.2 (information).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

PS = PP.root("pipeline_study")
RUN = "d_soft_conf.g_none.r_frozen"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="screen12")
    ap.add_argument("--percentile", type=int, default=95)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out_f = a.out or CM.OUT / "lit_penalty" / f"levels_p{a.percentile}_{a.set}.json"
    stems = json.loads((PS / "manifests" / "imagesets.json").read_text())["sets"][a.set]
    man = json.loads((PS / "manifests" / f"{RUN}__{a.set}.json").read_text())
    bdir = man["bundle_dir"] if Path(man["bundle_dir"]).is_absolute() else str(PS / man["bundle_dir"])
    out = dict(percentile=a.percentile, run=RUN, set=a.set, rule=__doc__, stems={})
    for s in stems:
        CM.assert_allowed(s)
        d = PS / "runs" / RUN / s
        rec = json.loads((d / f"{s}_optimum.json").read_text())
        if rec["status"] != "completed" or rec["content_hash"] != man["content_hashes"][s]:
            raise SystemExit(f"{d}: not a completed solve of the manifest's bundle")
        el = CM.loss_inputs(bdir, s)["eligible"]
        z = np.load(d / f"{s}_optimum.npz")
        lL = z["log_L"].astype(np.float64)
        level = np.percentile(lL[el], a.percentile, axis=0)
        out["stems"][s] = dict(lit_level=level.tolist(), pin_x=z["x"].astype(np.float64).mean((1, 2)).tolist(),
                               n_eligible=int(el.sum()),
                               above_share={f"{m:g}": float(((lL > level + m).any(-1) & el).sum() / el.sum()) for m in (0.1, 0.2)},
                               first_pass=str(d / f"{s}_optimum.npz"), first_pass_sha256=sha(d / f"{s}_optimum.npz"),
                               first_pass_it=rec["it"], first_pass_gap_rel=rec["gap_rel"], content_hash=rec["content_hash"])
        print(s, np.round(level, 3).tolist(), out["stems"][s]["above_share"], flush=True)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(out, indent=1))
    print(out_f, sha(out_f))


if __name__ == "__main__":
    main()
