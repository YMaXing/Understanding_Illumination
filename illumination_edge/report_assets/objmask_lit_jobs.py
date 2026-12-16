"""Object masks, lit-side follow-up: job list (owner 2026-12-15; information only; val only; any numpy + scipy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

gade_surabhi_008 and amir_adnan_037 only. Regions = the t 0.5, shift 0 split. For every rigid SAM 3 instance of that split
(labels car, truck, van, trash can, fire hydrant, bench; instance pixels = its pixels in the t 0.5, shift 0 instance label
map), the outline is split into shadow-side and lit-side segments (objmask_segments.classify, with the stored bundle's
illumination-edge nodes and log I = log R + log L of the stored solve). The illumination-edge term is switched off
(w = clip(w_geom_term, 0.05, 1)) on pixels within b px of a lit-side outline pixel (their nearest rigid outline pixel is
lit-side and lies within b px), b in {2, 6}; shadow-side segments and everything else as stored. 4 solves.
Writes OUT/objmask/outline_lit/work/<stem>_lit<b>.npz (regions, w), jobs.json, plan.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_jobs as OJ  # noqa: E402
import objmask_segments as SG  # noqa: E402

STEMS = ("gade_surabhi_008", "amir_adnan_037")
RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}
BANDS = (2, 6)


def main():
    from scipy import ndimage as ndi
    od = MT.OUT / "objmask" / "outline_lit" / "work"
    od.mkdir(parents=True, exist_ok=True)
    jobs, plan = [], {}
    for stem in STEMS:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, set())
        reg = np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"]
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        assert np.array_equal(OJ.split(b["group_ids"].astype(np.int64), inst)[0].astype(np.int32), reg), stem
        w, wg = b["w"], b["w_geom_term"]
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        s = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
        mI = (s["log_R"].astype(np.float64) + s["log_L"]).mean(-1)
        st = SG.step_map(b)
        lit_ol = np.zeros(w.shape, bool)
        all_ol = np.zeros(w.shape, bool)
        per = {}
        for k in [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]:
            C = SG.classify(inst == k, mI, valid, st)
            lit_ol |= C["ol"] & ~C["shadow"]
            all_ol |= C["ol"]
            per[k] = dict(label=str(z["labels"][k]), score=round(float(z["scores"][k]), 3), outline_px=C["n_outline"],
                          share_shadow=C["share_shadow"])
        d_all, (nr, nc) = ndi.distance_transform_edt(~all_ol, return_indices=True)
        nearest_lit = lit_ol[nr, nc]
        for bw in BANDS:
            band = nearest_lit & (d_all <= bw)
            wn = np.where(band, np.clip(wg, 0.05, 1.0), w).astype(w.dtype)
            f = od / f"{stem}_lit{bw}.npz"
            np.savez_compressed(f, regions=reg, w=wn)
            name = f"lit{bw}/{stem}"
            plan[name] = dict(instances=per, band_px=int(band.sum()), raised_px=int((wn > w).sum()),
                              outline_px=int(all_ol.sum()), lit_outline_px=int(lit_ol.sum()),
                              w_median_band_before=float(np.median(w[band])) if band.any() else None,
                              w_sha256=MT.sha_arr(wn), regions_sha256=MT.sha_arr(reg))
            jobs.append(dict(name=name, stem=stem, arm="cfg3", q=0.95, lam=1.0, out=str(MT.OUT / "objmask" / "outline_lit" / "solves" / f"lit{bw}" / stem),
                             regions=[str(f), "regions"], eligible=None, w=[str(f), "w"]))
    (od / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (od / "plan.json").write_text(json.dumps(plan, indent=1))
    for k, v in plan.items():
        print(k, {q: v[q] for q in ("band_px", "raised_px", "outline_px", "lit_outline_px", "w_median_band_before")})
        print("   ", {i: (x["label"], round(x["share_shadow"], 2)) for i, x in v["instances"].items()})


if __name__ == "__main__":
    main()
