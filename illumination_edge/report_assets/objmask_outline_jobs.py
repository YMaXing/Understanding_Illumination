"""Object masks, outline follow-up 2 (owner's replacement brief, 2026-12-15): job list. Information only; val only; any
numpy + scipy env:

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

gade_surabhi_008 and amir_adnan_037 only. Regions = the t 0.5, shift 0 split (OUT/objmask/work/t0.5_s+0/<stem>_regions.npz;
reproduced here from the masks and checked). SAM 3 mask outlines of rigid objects (labels car, truck, van, trash can, fire
hydrant, bench; not person, bicycle, motorcycle) are treated as material edges in a band of pixels within 2 px (Euclidean)
of each such outline. Outline of instance k = the 4-neighbour crack of its pixels in the t 0.5, shift 0 instance label map
(highest score wins; objmask_jobs.instance_map).
In the band only (everything else, the eligible mask, q and the cap as stored):
  a. "mat": the illumination-edge term switched off: w = clip(w_geom_term, w_min, 1) (geometric term as stored; in
     configuration 3 the stored w equals w_illum_term exactly, and w_geom_term is the bundle's geometric term);
  b. "pin<w0>": w = max(stored w, w0), w0 in {0.25, 0.5, 1.0} (this also overrides any geometric relaxation).
8 solves. Writes OUT/objmask/outline/work/<stem>_<variant>.npz (regions, w), jobs.json and plan.json.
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
W0 = (0.25, 0.5, 1.0)
BAND = 2.0
W_MIN = 0.05


def crack(m):
    b = np.zeros(m.shape, bool)
    d = m[:-1] != m[1:]
    b[:-1] |= d
    b[1:] |= d
    d = m[:, :-1] != m[:, 1:]
    b[:, :-1] |= d
    b[:, 1:] |= d
    return b


def main():
    from scipy import ndimage as ndi
    od = MT.OUT / "objmask" / "outline" / "work"
    od.mkdir(parents=True, exist_ok=True)
    jobs, plan = [], {}
    for stem in STEMS:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, set())
        reg = np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"]
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        assert np.array_equal(OJ.split(b["group_ids"].astype(np.int64), inst)[0].astype(np.int32), reg), f"{stem}: split map does not reproduce"
        w, wi, wg = b["w"], b["w_illum_term"], b["w_geom_term"]
        assert np.array_equal(w, wi), f"{stem}: stored w is not the illumination term"
        rigid = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
        other = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) not in RIGID]
        ol = np.zeros(w.shape, bool)
        for k in rigid:
            ol |= crack(inst == k)
        band = ndi.distance_transform_edt(~ol) <= BAND
        variants = {"mat": np.where(band, np.clip(wg, W_MIN, 1.0), w)}
        for w0 in W0:
            variants[f"pin{w0}"] = np.where(band, np.maximum(w, np.float32(w0)), w)
        for v, wn in variants.items():
            wn = wn.astype(w.dtype)
            f = od / f"{stem}_{v}.npz"
            np.savez_compressed(f, regions=reg, w=wn)
            name = f"{v}/{stem}"
            plan[name] = dict(rigid_instances=[(k, str(z["labels"][k]), round(float(z["scores"][k]), 3)) for k in rigid],
                              non_rigid_instances=[(k, str(z["labels"][k]), round(float(z["scores"][k]), 3)) for k in other],
                              band_px=int(band.sum()), raised_px=int((wn > w).sum()), lowered_px=int((wn < w).sum()),
                              w_median_band_before=float(np.median(w[band])), w_median_band_after=float(np.median(wn[band])),
                              w_geom_term_band_min=float(wg[band].min()), w_geom_term_band_median=float(np.median(wg[band])),
                              w_sha256=MT.sha_arr(wn), regions_sha256=MT.sha_arr(reg))
            jobs.append(dict(name=name, stem=stem, arm="cfg3", q=0.95, lam=1.0, out=str(MT.OUT / "objmask" / "outline" / "solves" / v / stem),
                             regions=[str(f), "regions"], eligible=None, w=[str(f), "w"]))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    for k, v in plan.items():
        print(k, {q: v[q] for q in ("band_px", "raised_px", "lowered_px", "w_median_band_before", "w_median_band_after", "w_geom_term_band_min", "w_geom_term_band_median")})
    print("rigid", {s: plan[f"mat/{s}"]["rigid_instances"] for s in STEMS})
    print("not rigid", {s: plan[f"mat/{s}"]["non_rigid_instances"] for s in STEMS})


if __name__ == "__main__":
    main()
