"""Material term: arm-d counterfactual solves (torch env, GPU), generalising stairs023_solve_d.py:

    <Project>/codebase/training/run.sh <abs path of this file> <abs path of jobs.json> [--only NAME ...]

Each job with arm "d": {"name", "stem", "out", "regions": [npz, key]}. The solve is the pipeline-study harness's own
solve_image (tools/pipeline_study.py; arm file pipeline_study/arms/d_soft_conf.g_none.r_frozen.json, all80 manifest, cap
20,000 as stored). Only the group ids change: arm_inputs is wrapped so that, after the harness has read d's bundle
(content hash checked against its manifest), the regions are replaced by the job's array. Gates before the swap: d's
inputs hash to the arrays the stored d solve recorded, and d's regions equal configuration 3's stored group ids (so a
grouping formed on configuration 3's regions applies unchanged); eligible, w and n stay d's. Jobs with another arm are
skipped. A job whose <out>/<stem>/<stem>_optimum.json exists is skipped (resume). Test-split stems are refused.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

sys.path.insert(0, str(MT.CB / "training"))
sys.path.insert(0, str(MT.CB / "training" / "tools"))
import pipeline_study as PSM  # noqa: E402


def main():
    jobs = [j for j in json.loads(Path(sys.argv[1]).read_text()) if j["arm"] == "d"]
    only = set(sys.argv[sys.argv.index("--only") + 1:]) if "--only" in sys.argv else None
    arm = PSM.load_arm(MT.PS / "arms" / f"{MT.D_ARM}.json")
    _, _, arm["_manifest"] = PSM.bundle_ready(arm, "all80")
    real = PSM.arm_inputs
    for j in jobs:
        if only and j["name"] not in only:
            continue
        stem = MT.split_guard(j["stem"])
        out = Path(j["out"])
        if (out / stem / f"{stem}_optimum.json").exists():
            print("skip (done)", j["name"], flush=True)
            continue
        MT.yield_gpu()                                    # the GPU pipeline session goes first
        stored = json.loads((MT.stored_run("d", stem) / f"{stem}_optimum.json").read_text())["inputs"]
        cfg3_groups = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")["group_ids"]
        new = np.load(j["regions"][0])[j["regions"][1]].astype(np.int64)

        def patched(a, s, stored=stored, cfg3_groups=cfg3_groups, new=new, name=j["name"]):
            li, prov = real(a, s)
            assert prov["arrays_sha256"] == stored["arrays_sha256"], (prov["arrays_sha256"], stored["arrays_sha256"])
            assert prov["content_hash"] == stored["content_hash"] and prov["manifest"]["sha256"] == stored["manifest"]["sha256"]
            assert np.array_equal(li["regions"], cfg3_groups), "d's groups differ from configuration 3's"
            assert new.shape == li["regions"].shape
            li = dict(li, regions=new)
            prov = dict(prov, material_term=f"regions replaced ({name})",
                        arrays_sha256=dict(prov["arrays_sha256"], regions=PSM.sha_arr(new)))
            return li, prov

        PSM.arm_inputs = patched
        try:
            rec = PSM.solve_image(arm, stem, out, cap=PSM.FROZEN_CAP)
        finally:
            PSM.arm_inputs = real
        print(j["name"], "it", rec["it"], "P/N", rec["P_over_N"], "gap", rec["gap_rel"], flush=True)


if __name__ == "__main__":
    main()
