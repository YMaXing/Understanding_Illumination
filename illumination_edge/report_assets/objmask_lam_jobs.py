"""Object masks, lambda_in sweep: job list (owner 2026-12-15; registered in METRICS.md, Diagnostics, "Scaled material weight
inside rigid-object masks, lambda_in"; information only; val only; any numpy env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

The 7 decision-scope images with rigid SAM 3 instances at t 0.5. Base = arm a without its cut: regions and w from arm a's
inputs (OUT/objmask/combo/work/<stem>_q095.npz for gade_surabhi_008 and amir_adnan_037; OUT/objmask/combo_full/work/
<stem>_matoff.npz otherwise; its eligible mask is not used), eligible mask as stored, q 0.95. lambda map: lambda_in inside
the rigid-object mask (arm a's mask set), 1 outside; lambda_in in {0.1, 0.25, 0.5}; plus the parity job lambda_in = 1 on
gade_surabhi_008 (must reproduce the lit-side +-6 px solve). Solved by objmask_qmap_solve.py.
Writes OUT/objmask/lam/work/<stem>_lam<l>.npz (regions, w, qmap, lammap), jobs.json, plan.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_jobs as OJ  # noqa: E402

RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}
LAMS = (0.1, 0.25, 0.5)
OM = MT.OUT / "objmask"


def main():
    od = OM / "lam" / "work"
    od.mkdir(parents=True, exist_ok=True)
    full = json.loads((OM / "combo_full" / "work" / "plan.json").read_text())
    stems = [s for s, v in full.items() if v.get("rigid_instances", 0) > 0]
    jobs, plan = [], {}
    for stem in stems:
        MT.split_guard(stem)
        src = OM / "combo" / "work" / f"{stem}_q095.npz" if stem in ("gade_surabhi_008", "amir_adnan_037") else OM / "combo_full" / "work" / f"{stem}_matoff.npz"
        base = np.load(src)
        reg, w = base["regions"], base["w"]
        z = np.load(OM / "masks" / "sam3" / f"{stem}.npz")
        excl = {2} if stem == "acharya_mrudula_094" else set()
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, excl)
        rigid = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
        inside = np.isin(inst, rigid)
        qmap = np.full(w.shape, 0.95)
        lams = list(LAMS) + ([1.0] if stem == "gade_surabhi_008" else [])
        for lv in lams:
            lm = np.where(inside, lv, 1.0)
            tag = f"lam{lv:g}" if lv != 1.0 else "parity_lam1"
            f = od / f"{stem}_{tag}.npz"
            np.savez_compressed(f, regions=reg, w=w, qmap=qmap, lammap=lm)
            jobs.append(dict(name=f"{tag}/{stem}", stem=stem, arm="cfg3", lam=1.0, out=str(OM / "lam" / "solves" / tag / stem),
                             regions=[str(f), "regions"], w=[str(f), "w"], qmap=[str(f), "qmap"], lammap=[str(f), "lammap"]))
        plan[stem] = dict(base=str(src).replace(str(MT.PROJECT), "<Project>"), rigid_instances=len(rigid), inside_px=int(inside.sum()),
                          regions_sha256=MT.sha_arr(reg), w_sha256=MT.sha_arr(w))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    print(len(jobs), "jobs:", [j["name"] for j in jobs])


if __name__ == "__main__":
    main()
