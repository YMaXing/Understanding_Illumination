"""SAM 3 outline follow-up, Step 3: highlight-trimmed anchor, job list (owner 2026-12-15; registered in METRICS.md,
Diagnostics, "SAM 3 outline follow-up"; any numpy env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

On top of the split alone (t 0.5, shift 0; w, q 0.95 and the cap as stored). The regions trimmed are each split region
that lies inside a SAM 3 instance: the new region ids the split created (ids above the stored map's largest id). In each,
the top k % of its eligible pixels by input luminance (Rec. 709 luma of the linear input; floor(k * N_r / 100) pixels,
ties by flat index) leave the eligible set. lam = N_new / N_stored. Regions outside the instances unchanged.
k in {2, 5, 10, 20} (k = 0 is the split-alone solve). gade_surabhi_008 and amir_adnan_037: 8 solves (mt_solve.py).
Writes OUT/objmask/trim/work/<stem>_k<k>.npz (regions, eligible), jobs.json, plan.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

STEMS = ("gade_surabhi_008", "amir_adnan_037")
KS = (2, 5, 10, 20)


def main():
    od = MT.OUT / "objmask" / "trim" / "work"
    od.mkdir(parents=True, exist_ok=True)
    jobs, plan = [], {}
    for stem in STEMS:
        MT.split_guard(stem)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        stored = b["group_ids"].astype(np.int64)
        elig = ~(b["region/mask/band"] | b["region/mask/sky"] | b["region/mask/saturated"] | b["region/mask/small"]).astype(bool)
        reg = np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64)
        lum = MT.luminance(MT.load_linear(stem))
        inst_regions = [int(g) for g in np.unique(reg) if g > stored.max()]
        for k in KS:
            el = elig.copy()
            dropped = 0
            for g in inst_regions:
                idx = np.flatnonzero(((reg == g) & elig).ravel())
                nd = int(np.floor(k * len(idx) / 100))
                if nd == 0:
                    continue
                order = np.lexsort((idx, -lum.ravel()[idx]))                 # brightest first, ties by flat index
                el.ravel()[idx[order[:nd]]] = False
                dropped += nd
            lam = float(el.sum() / elig.sum())
            f = od / f"{stem}_k{k}.npz"
            np.savez_compressed(f, regions=reg.astype(np.int32), eligible=el)
            name = f"k{k}/{stem}"
            plan[name] = dict(instance_regions=len(inst_regions), dropped_px=dropped, lam=lam, eligible_sha256=MT.sha_arr(el))
            jobs.append(dict(name=name, stem=stem, arm="cfg3", q=0.95, lam=lam, out=str(MT.OUT / "objmask" / "trim" / "solves" / f"k{k}" / stem),
                             regions=[str(f), "regions"], eligible=[str(f), "eligible"], w=None))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
