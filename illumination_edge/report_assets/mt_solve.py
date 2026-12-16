"""Material term: counterfactual per-image solves (torch env, GPU). Jobs come from a JSON list written by a prep script:

    <Project>/codebase/training/run.sh <abs path of this file> <abs path of jobs.json> [--only NAME ...]

Each job: {"name", "stem", "arm" ("cfg3" | "d"), "q", "lam", "out", "regions": null | [npz, key], "eligible": null | [npz, key],
"w": null | [npz, key]} (w: the smoothness weight map, A4).
lam (default 1, as stored) multiplies the pinball weight; a job that drops pixels from the eligible set passes
N_new / N_stored, so that each remaining pixel's pinball term keeps the stored weight (M is a mean over eligible pixels).
The solve is training/tools/e2e_solve.solve_stem itself (kind an_bg, λ_m 1, δ, η, s and the gap tolerance as stored,
cap 20,000 as stored). Only the loss inputs change: training.common.loss_inputs is wrapped so that, after reading the arm's
stored bundle (configuration 3's stored workdir bundle, or the pipeline-study d bundle; content and env hashes checked by
the reader), the group ids and / or the eligible mask are replaced by the job's arrays; and e2e_solve's q (Q) is set to the
job's q (0.95 as stored unless a part-A variant says otherwise). The image is the canonical copy the pipeline-study
harness reads (e2e_cfg3/<stem>/images), checked byte-equal to the stored workdir's. Test-split stems are refused.
A job whose out/<stem>_optimum.json exists is skipped (resume).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

sys.path.insert(0, str(MT.CB / "training"))
sys.path.insert(0, str(MT.CB / "training" / "tools"))
import e2e_solve as ES  # noqa: E402

CANON = MT.CB / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
Q_STORED = ES.Q
LAM_STORED = ES.LAM


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    only = set(sys.argv[sys.argv.index("--only") + 1:]) if "--only" in sys.argv else None
    real = ES.CM.loss_inputs
    for j in jobs:
        if j["arm"] != "cfg3":                              # e2e_solve is configuration 3's solver; d goes through mt_solve_d.py
            continue
        if only and j["name"] not in only:
            continue
        stem = MT.split_guard(j["stem"])
        out = Path(j["out"])
        if (out / f"{stem}_optimum.json").exists():
            print("skip (done)", j["name"], flush=True)
            continue
        MT.yield_gpu()                                    # the GPU pipeline session goes first
        img = CANON / stem / "images" / f"{stem}.tif"
        assert MT.sha(img) == MT.sha(MT.image_path(stem)), f"{stem}: canonical image differs from the stored workdir's"
        rep = {}
        for k in ("regions", "eligible", "w"):
            if j.get(k):
                rep[k] = np.load(j[k][0])[j[k][1]]

        def patched(bundle_dir, s, rep=rep):
            li = real(bundle_dir, s)
            for k, v in rep.items():
                assert v.shape == li[k].shape, (k, v.shape, li[k].shape)
                li = dict(li, **{k: v.astype(np.int64 if k == "regions" else li[k].dtype if k == "w" else bool)})
            return li
        ES.CM.loss_inputs = patched
        ES.Q = float(j["q"])
        ES.LAM = float(j.get("lam", LAM_STORED))
        t0 = time.time()
        try:
            rec = ES.solve_stem(MT.bundle_dir(j["arm"], stem), stem, img, out, cap=ES.FROZEN_CAP)
        finally:
            ES.CM.loss_inputs = real
            ES.Q = Q_STORED
            ES.LAM = LAM_STORED
        meta = dict(job=j, wall_seconds=time.time() - t0, replaced={k: MT.sha_arr(v) for k, v in rep.items()},
                    bundle=str(MT.bundle_dir(j["arm"], stem)), image=str(img))
        (out / "job.json").write_text(json.dumps(meta, indent=1, default=float))
        print(j["name"], "it", rec["it"], "P/N %.6f" % rec["P_over_N"], "q", rec["q"], "lam", rec["lam"], "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
