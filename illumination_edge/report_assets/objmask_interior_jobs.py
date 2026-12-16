"""Object masks, interior follow-up: job list (owner 2026-12-15; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

gade_surabhi_008 and amir_adnan_037 only (2 solves). Regions = the t 0.5, shift 0 split. Smoothness weight = the lit-side
+-6 px variant (OUT/objmask/outline_lit/work/<stem>_lit6.npz), plus the illumination-edge term switched off on every pixel
inside each rigid SAM 3 instance (labels car, truck, van, trash can, fire hydrant, bench; instance pixels = its pixels in the
t 0.5, shift 0 instance label map): w = clip(w_geom_term, 0.05, 1) there. Everything else as stored.
Writes OUT/objmask/interior/work/<stem>_interior.npz (regions, w), jobs.json and plan.json.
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
    od = MT.OUT / "objmask" / "interior" / "work"
    od.mkdir(parents=True, exist_ok=True)
    jobs, plan = [], {}
    for stem in STEMS:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, set())
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        lit6 = np.load(MT.OUT / "objmask" / "outline_lit" / "work" / f"{stem}_lit6.npz")
        reg, w6 = lit6["regions"], lit6["w"]
        assert np.array_equal(reg, np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"]), stem
        rigid = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
        inside = np.isin(inst, rigid)
        wn = np.where(inside, np.clip(b["w_geom_term"], 0.05, 1.0), w6).astype(w6.dtype)
        f = od / f"{stem}_interior.npz"
        np.savez_compressed(f, regions=reg, w=wn)
        name = f"interior/{stem}"
        plan[name] = dict(rigid_instances=len(rigid), inside_px=int(inside.sum()), raised_vs_lit6=int((wn > w6).sum()),
                          raised_vs_stored=int((wn > b["w"]).sum()), w_median_inside_stored=float(np.median(b["w"][inside])),
                          w_sha256=MT.sha_arr(wn), regions_sha256=MT.sha_arr(reg))
        jobs.append(dict(name=name, stem=stem, arm="cfg3", q=0.95, lam=1.0, out=str(MT.OUT / "objmask" / "interior" / "solves" / "interior" / stem),
                         regions=[str(f), "regions"], eligible=None, w=[str(f), "w"]))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: {q: v for q, v in x.items() if not q.endswith("sha256")} for k, x in plan.items()}, indent=1))


if __name__ == "__main__":
    main()
