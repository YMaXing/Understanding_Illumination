"""Object masks, combo arm a at full scale: job list (owner's go, 2026-12-15; information only; val only; any numpy + scipy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

The 19 decision-scope val images. Arm a ("matoff") = the lit-side +-6 px variant (objmask_lit_jobs.py's construction: the
t 0.5, shift 0 split; the illumination-edge term off within 6 px of lit-side outline pixels of every rigid SAM 3 instance)
plus the material term off inside every rigid-object mask, lam = N_new / N_stored (objmask_combo_jobs.py). SAM 3 instance 2
on acharya_mrudula_094 stays excluded (the owner's manual exclusion; it is a person, so not rigid anyway).
- Images with rigid instances and no solve yet get a job (gade_surabhi_008 and amir_adnan_037 are solved in
  OUT/objmask/combo/solves/matoff/).
- Images without rigid instances: arm a's inputs equal the split alone's, so the t 0.5, shift 0 solve is used (or the
  stored solve where that split equals the stored map). Listed in plan.json.
Writes OUT/objmask/combo_full/work/<stem>_matoff.npz, jobs.json, plan.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_jobs as OJ  # noqa: E402
import objmask_segments as SG  # noqa: E402

RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}
DONE = ("gade_surabhi_008", "amir_adnan_037")
BAND = 6


def main():
    from scipy import ndimage as ndi
    od = MT.OUT / "objmask" / "combo_full" / "work"
    od.mkdir(parents=True, exist_ok=True)
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    cellplan = json.loads((MT.OUT / "objmask" / "work" / "plan.json").read_text())["t0.5_s+0"]
    jobs, plan = [], {}
    for stem in S:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        excl = {2} if stem == "acharya_mrudula_094" else set()
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, excl)
        rigid = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
        if stem in DONE:
            plan[stem] = dict(source="OUT/objmask/combo/solves/matoff", rigid_instances=len(rigid))
            continue
        if not rigid:
            src = "stored" if cellplan[stem]["identical_to_stored"] else "OUT/objmask/solves/t0.5_s+0"
            plan[stem] = dict(source=src, rigid_instances=0)
            continue
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        reg = np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"]
        assert np.array_equal(OJ.split(b["group_ids"].astype(np.int64), inst)[0].astype(np.int32), reg), stem
        w, wg = b["w"], b["w_geom_term"]
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        s = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
        mI = (s["log_R"].astype(np.float64) + s["log_L"]).mean(-1)
        st = SG.step_map(b)
        lit_ol = np.zeros(w.shape, bool)
        all_ol = np.zeros(w.shape, bool)
        for k in rigid:
            C = SG.classify(inst == k, mI, valid, st)
            lit_ol |= C["ol"] & ~C["shadow"]
            all_ol |= C["ol"]
        d_all, (nr, nc) = ndi.distance_transform_edt(~all_ol, return_indices=True)
        band = lit_ol[nr, nc] & (d_all <= BAND)
        w6 = np.where(band, np.clip(wg, 0.05, 1.0), w).astype(w.dtype)
        inside = np.isin(inst, rigid)
        elig = ~(b["region/mask/band"] | b["region/mask/sky"] | b["region/mask/saturated"] | b["region/mask/small"]).astype(bool)
        el = elig & ~inside
        lam = float(el.sum() / elig.sum())
        f = od / f"{stem}_matoff.npz"
        np.savez_compressed(f, regions=reg, w=w6, eligible=el)
        jobs.append(dict(name=f"matoff/{stem}", stem=stem, arm="cfg3", q=0.95, lam=lam, out=str(MT.OUT / "objmask" / "combo_full" / "solves" / "matoff" / stem),
                         regions=[str(f), "regions"], eligible=[str(f), "eligible"], w=[str(f), "w"]))
        plan[stem] = dict(source="job", rigid_instances=len(rigid), lit_band_px=int(band.sum()), inside_px=int(inside.sum()),
                          eligible_removed=int((elig & inside).sum()), lam=lam, w_sha256=MT.sha_arr(w6), eligible_sha256=MT.sha_arr(el))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    print(len(jobs), "jobs")
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
