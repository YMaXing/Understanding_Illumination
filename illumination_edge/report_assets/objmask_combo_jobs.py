"""Object masks, combo follow-up: job list (owner 2026-12-15; information only; val only; any numpy env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

gade_surabhi_008 and amir_adnan_037. Base = the lit-side +-6 px variant (OUT/objmask/outline_lit/work/<stem>_lit6.npz:
regions = the t 0.5, shift 0 split, w = lit6). Rigid-object mask = the pixels of rigid SAM 3 instances (car, truck, van,
trash can, fire hydrant, bench) in the t 0.5, shift 0 instance label map.
  a. "matoff": the material term off inside every rigid-object mask (those pixels leave the eligible set); lam = N_new /
     N_stored (as A3, so every remaining pixel keeps its stored pinball weight; the material term is a mean over the
     eligible pixels). Solved by mt_solve.py (q 0.95).
  b. "q050": anchor quantile q = 0.5 on eligible pixels inside rigid-object masks, 0.95 elsewhere (per-pixel q map).
     Solved by objmask_qmap_solve.py (a counterfactual copy of configuration 3's solve loop with per-pixel pinball dual
     bounds; training code unchanged). Its parity check "q095": the same driver with q = 0.95 everywhere must reproduce
     the lit6 solve.
Writes OUT/objmask/combo/work/<stem>_<arm>.npz, jobs_matoff.json (mt_solve.py), jobs_q.json (objmask_qmap_solve.py), plan.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_jobs as OJ  # noqa: E402

STEMS = ("gade_surabhi_008", "amir_adnan_037")
RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}


def main():
    od = MT.OUT / "objmask" / "combo" / "work"
    od.mkdir(parents=True, exist_ok=True)
    jm, jq, plan = [], [], {}
    for stem in STEMS:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, set())
        rigid = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
        inside = np.isin(inst, rigid)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        elig = ~(b["region/mask/band"] | b["region/mask/sky"] | b["region/mask/saturated"] | b["region/mask/small"]).astype(bool)
        l6 = np.load(MT.OUT / "objmask" / "outline_lit" / "work" / f"{stem}_lit6.npz")
        reg, w = l6["regions"], l6["w"]
        # a
        el_a = elig & ~inside
        lam_a = float(el_a.sum() / elig.sum())
        fa = od / f"{stem}_matoff.npz"
        np.savez_compressed(fa, regions=reg, w=w, eligible=el_a)
        jm.append(dict(name=f"matoff/{stem}", stem=stem, arm="cfg3", q=0.95, lam=lam_a, out=str(MT.OUT / "objmask" / "combo" / "solves" / "matoff" / stem),
                       regions=[str(fa), "regions"], eligible=[str(fa), "eligible"], w=[str(fa), "w"]))
        # b and its parity check
        for arm, qin in (("q050", 0.5), ("q095", 0.95)):
            qmap = np.where(inside, qin, 0.95).astype(np.float64)
            fb = od / f"{stem}_{arm}.npz"
            np.savez_compressed(fb, regions=reg, w=w, qmap=qmap)
            jq.append(dict(name=f"{arm}/{stem}", stem=stem, arm="cfg3", lam=1.0, out=str(MT.OUT / "objmask" / "combo" / "solves" / arm / stem),
                           regions=[str(fb), "regions"], w=[str(fb), "w"], qmap=[str(fb), "qmap"]))
        plan[stem] = dict(rigid_instances=len(rigid), inside_px=int(inside.sum()), eligible_stored=int(elig.sum()),
                          eligible_inside=int((elig & inside).sum()), lam_matoff=lam_a)
    (od / "jobs_matoff.json").write_text(json.dumps(jm, indent=1))
    (od / "jobs_q.json").write_text(json.dumps(jq, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
