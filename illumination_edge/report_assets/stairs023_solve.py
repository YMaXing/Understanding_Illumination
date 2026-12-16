"""Stairs diagnostic, counterfactual per-image solves (torch env, GPU), configuration 3 on amir_adnan_023 only:

    <Project>/codebase/training/run.sh <abs path of this file> [a b c]

The solve is training/tools/e2e_solve.solve_stem itself (kind an_bg, the stored constants, cap 20,000 as stored). Only
the loss inputs change: training.common.loss_inputs is wrapped so that, after reading the stored configuration-3 bundle,
the region (group) ids and the eligible mask are replaced by stairs023_regions.py's work/cf_inputs.npz:
  a  as stored (the inputs equal the bundle's; checked);
  b  every stair tread / riser region (>= 50% stair pixels) in one group; eligible unchanged;
  c  S2 rebuilt on the S1 units without depth-edge ridges; its band / small masks (eligible) with it.
Writes OUT/solves/<variant>/.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

sys.path.insert(0, str(SC.CB / "training"))
sys.path.insert(0, str(SC.CB / "training" / "tools"))
import e2e_solve as ES  # noqa: E402


def main():
    SC.split_guard()
    want = sys.argv[1:] or ["a", "b", "c"]
    cf = np.load(SC.OUT / "work" / "cf_inputs.npz")
    real = ES.CM.loss_inputs
    for v in want:
        def patched(bundle_dir, stem, v=v):
            li = real(bundle_dir, stem)
            if v == "a":
                assert np.array_equal(li["regions"], cf["regions_a"]) and np.array_equal(li["eligible"], cf["eligible_a"])
            li = dict(li, regions=cf[f"regions_{v}"].astype(np.int64), eligible=cf[f"eligible_{v}"].astype(bool))
            return li
        ES.CM.loss_inputs = patched
        rec = ES.solve_stem(SC.WORK / "bundle", SC.STEM, SC.WORK / "images" / f"{SC.STEM}.tif", SC.OUT / "solves" / v, cap=ES.FROZEN_CAP)
        print(v, "it", rec["it"], "P/N", rec["P_over_N"])
    ES.CM.loss_inputs = real


if __name__ == "__main__":
    main()
