"""Material term, A4 part 2 job list (any numpy + cv2 env; configuration 3 only; owner go 2026-12-14, 3 images):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Per image (amir_adnan_037, acharya_mrudula_079, gade_surabhi_008), all of the image's glossy polygons at once:
  band3 / band6 / band12   w = 1 (full smoothness) on a band of total width 3 / 6 / 12 px centred on each polygon outline
                           (pixels within (width - 1) / 2 px of the 1 px rasterised polyline); every other input as stored
  nomat                    polygon pixels dropped from the eligible set (no material term inside), lam = N_new / N_stored so
                           every other pixel keeps its stored pinball weight (as A3)
  band6_nomat              both
Writes OUT/work/A4/<stem>_cf.npz (w_band<k>, eligible_nomat, band<k>), OUT/work/A4/jobs.json; solves to OUT/solves/A4/<variant>/<stem>/.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

STEMS = ("amir_adnan_037", "acharya_mrudula_079", "gade_surabhi_008")
BANDS = (3, 6, 12)


def masks(stem, shape):
    """(outline (H, W) bool, polygon union (H, W) bool, {width: band mask})."""
    import cv2
    from scipy import ndimage as ndi
    out = np.zeros(shape, np.uint8)
    for p in MT.GLOSS_POLYS[stem].values():
        cv2.polylines(out, [np.array(p, np.int32)], True, 1, 1)
    outline = out.astype(bool)
    poly = MT.poly_mask(shape, list(MT.GLOSS_POLYS[stem].values()))
    d = ndi.distance_transform_edt(~outline)
    return outline, poly, {k: d <= (k - 1) / 2 for k in BANDS}


def main():
    wd = MT.OUT / "work" / "A4"
    wd.mkdir(parents=True, exist_ok=True)
    jobs = []
    for stem in STEMS:
        MT.split_guard(stem)
        z = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        w = z["w"]
        el = ~(z["region/mask/band"] | z["region/mask/sky"] | z["region/mask/saturated"] | z["region/mask/small"]).astype(bool)
        outline, poly, band = masks(stem, w.shape)
        cf = {f"w_band{k}": np.where(band[k], np.float32(1.0), w).astype(w.dtype) for k in BANDS}
        cf["eligible_nomat"] = el & ~poly
        cf.update({f"band{k}": band[k] for k in BANDS})
        cf["polygons"] = poly
        np.savez_compressed(wd / f"{stem}_cf.npz", **cf)
        f = str(wd / f"{stem}_cf.npz")
        lam = float(cf["eligible_nomat"].sum()) / float(el.sum())
        base = dict(stem=stem, arm="cfg3", regions=None, eligible=None, w=None, q=0.95, lam=1.0)
        for k in BANDS:
            jobs.append(dict(base, name=f"band{k}/{stem}", w=[f, f"w_band{k}"]))
        jobs.append(dict(base, name=f"nomat/{stem}", eligible=[f, "eligible_nomat"], lam=lam))
        jobs.append(dict(base, name=f"band6_nomat/{stem}", w=[f, "w_band6"], eligible=[f, "eligible_nomat"], lam=lam))
        print(stem, "band px", {k: int(band[k].sum()) for k in BANDS}, "w<1 in band6 before", int((w[band[6]] < 1).sum()),
              "polygon eligible px", int((el & poly).sum()), "lam %.4f" % lam)
    for j in jobs:
        j["out"] = str(MT.OUT / "solves" / "A4" / j["name"])
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
