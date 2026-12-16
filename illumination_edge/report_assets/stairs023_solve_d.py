"""Stairs diagnostic, follow-up item 3: arm d on amir_adnan_023 with the oracle grouping (b) (torch env, GPU):

    <Project>/codebase/training/run.sh <abs path of this file>

The solve is the pipeline-study harness's own solve_image (tools/pipeline_study.py; arm file
pipeline_study/arms/d_soft_conf.g_none.r_frozen.json, variant first, cap 20,000 as stored). Only the group ids change:
arm_inputs is wrapped so that, after the harness has read d's bundle (content hash checked against its manifest), the
regions are replaced by work/cf_inputs.npz regions_b (every stair tread / riser region of configuration 3 in one group,
the same hand-drawn groups as (b)). Gate first: d's stored regions and eligible mask must equal configuration 3's
(regions_a, eligible_a), so (b)'s grouping applies unchanged; eligible, w and n stay d's. Writes OUT/solves/d_b/<stem>/.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

sys.path.insert(0, str(SC.CB / "training"))
sys.path.insert(0, str(SC.CB / "training" / "tools"))
import pipeline_study as PSM  # noqa: E402


def main():
    SC.split_guard()
    cf = np.load(SC.OUT / "work" / "cf_inputs.npz")
    import json
    arm = PSM.load_arm(SC.PS / "arms" / "d_soft_conf.g_none.r_frozen.json")
    _, _, arm["_manifest"] = PSM.bundle_ready(arm, "all80")         # as cmd_worker; the stored d solve used all80
    stored = json.loads((SC.RUNS["d"].parent / f"{SC.STEM}_optimum.json").read_text())["inputs"]
    real = PSM.arm_inputs

    def patched(a, stem):
        li, prov = real(a, stem)
        # gate: before the swap, d's inputs are exactly those of the stored d solve
        assert prov["arrays_sha256"] == stored["arrays_sha256"], (prov["arrays_sha256"], stored["arrays_sha256"])
        assert prov["content_hash"] == stored["content_hash"] and prov["manifest"]["sha256"] == stored["manifest"]["sha256"]
        assert np.array_equal(li["regions"], cf["regions_a"]), "d's groups differ from configuration 3's"
        assert np.array_equal(li["eligible"], cf["eligible_a"]), "d's eligible mask differs from configuration 3's"
        li = dict(li, regions=cf["regions_b"].astype(np.int64))
        prov = dict(prov, stairs023="regions replaced by cf_inputs.npz regions_b (oracle stair grouping)",
                    arrays_sha256=dict(prov["arrays_sha256"], regions=PSM.sha_arr(li["regions"])))
        return li, prov

    PSM.arm_inputs = patched
    rec = PSM.solve_image(arm, SC.STEM, SC.OUT / "solves" / "d_b", cap=PSM.FROZEN_CAP)
    PSM.arm_inputs = real
    print("d_b it", rec["it"], "P/N", rec["P_over_N"], "gap", rec["gap_rel"])


if __name__ == "__main__":
    main()
