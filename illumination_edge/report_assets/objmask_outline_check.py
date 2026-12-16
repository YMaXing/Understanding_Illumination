"""Object masks, outline follow-up 1 (owner 2026-12-15; read-only on stored results; val only; any numpy + scipy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

For the four criterion objects (gade_surabhi_008 dark grey car and bin, amir_adnan_037 silver and blue cars) and the
stored configuration 3 bundles / solves:
- mask = the object's best-matching SAM 3 instance at score >= 0.5 (objmask_check.py's choice); outline = its 4-neighbour
  crack pixels; band = pixels within 2 px (Euclidean) of the outline, both sides;
- smoothness weight w in the band: median; per outline pixel, the minimum of w within 2 px, and the share of outline
  pixels whose minimum is <= 0.1, split by source: w_illum_term <= 0.1 (illumination-edge relaxation) and w_geom_term
  <= 0.1 (geometric-edge relaxation). In configuration 3, w = w_illum_term exactly (geometry_term false; checked);
- the share of outline pixels within 2 px of an illumination-edge node of the detector (bundle graph nodes with
  src_step), and of those, not within 2 px of a material node (src_mat; the relax rule is step and not material);
- in the t 0.5, shift 0 cell: the share of the object's valid pixels in regions shared with its surroundings, with
  surroundings = outside the hand polygon (as objmask_report.py) and = outside the SAM 3 mask (>= 50 valid pixels
  outside either way).
Writes OUT/objmask/outline/check1.json and check1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
from objmask_check import crack  # noqa: E402

OBJS = [("gade_surabhi_008", "dark_grey_car"), ("gade_surabhi_008", "dark_bin"), ("amir_adnan_037", "silver_car"), ("amir_adnan_037", "blue_car")]
BAND = 2.0
LOW = 0.1
MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX


def shared_share(regions, inside, outside, valid):
    sh = 0
    for g in np.unique(regions[inside]):
        rm = regions == g
        if int((rm & outside & valid).sum()) >= MIN_OUT:
            sh += int((rm & inside).sum())
    return sh / int(inside.sum())


def main():
    from scipy import ndimage as ndi
    chk = json.loads((MT.OUT / "objmask" / "check" / "sam3" / "check.json").read_text())
    od = MT.OUT / "objmask" / "outline"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    for stem, obj in OBJS:
        MT.split_guard(stem)
        k = chk[f"{stem}/{obj}"]["t0.5"]["best"]
        z = np.load(MT.OUT / "objmask" / "masks" / "sam3" / f"{stem}.npz")
        m = z["masks"][k]
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        w, wi, wg = b["w"], b["w_illum_term"], b["w_geom_term"]
        assert np.array_equal(w, wi), f"{stem}: w differs from w_illum_term"
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        H, W = w.shape
        ol = crack(m)
        band = ndi.distance_transform_edt(~ol) <= BAND
        fp = np.ones((5, 5), bool)
        yy, xx = np.mgrid[-2:3, -2:3]
        fp = (yy ** 2 + xx ** 2) <= BAND ** 2
        wmin = ndi.minimum_filter(w, footprint=fp)
        wimin = ndi.minimum_filter(wi, footprint=fp)
        wgmin = ndi.minimum_filter(wg, footprint=fp)
        st = np.zeros((H, W), bool)
        sel = b["graph/src_step"].astype(bool)
        st[b["graph/rr"][sel], b["graph/cc"][sel]] = True
        mt = np.zeros((H, W), bool)
        selm = b["graph/src_mat"].astype(bool)
        mt[b["graph/rr"][selm], b["graph/cc"][selm]] = True
        near_st = ndi.distance_transform_edt(~st) <= BAND if st.any() else np.zeros((H, W), bool)
        near_mt = ndi.distance_transform_edt(~mt) <= BAND if mt.any() else np.zeros((H, W), bool)
        n = int(ol.sum())
        e = dict(instance=int(k), label=str(z["labels"][k]), score=float(z["scores"][k]), outline_px=n, band_px=int(band.sum()),
                 w_median_band=float(np.median(w[band])), w_mean_band=float(w[band].mean()),
                 share_outline_w_le_0_1=float((wmin[ol] <= LOW).mean()),
                 share_outline_illum_le_0_1=float((wimin[ol] <= LOW).mean()),
                 share_outline_geom_le_0_1=float((wgmin[ol] <= LOW).mean()),
                 w_geom_term_min_image=float(wg.min()),
                 share_outline_on_illum_edge=float(near_st[ol].mean()),
                 share_outline_on_illum_edge_not_material=float((near_st & ~near_mt)[ol].mean()))
        # t 0.5, shift 0 cell: shared regions
        reg = np.load(MT.OUT / "objmask" / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64)
        pm = MT.poly_mask((H, W), [MT.GLOSS_POLYS[stem][obj]])
        e["cell_t0.5_s0_shared_vs_polygon"] = shared_share(reg, pm & valid, ~pm, valid)
        e["cell_t0.5_s0_shared_vs_mask"] = shared_share(reg, pm & valid, ~m, valid)
        e["stored_shared_vs_polygon"] = shared_share(b["group_ids"].astype(np.int64), pm & valid, ~pm, valid)
        e["stored_shared_vs_mask"] = shared_share(b["group_ids"].astype(np.int64), pm & valid, ~m, valid)
        res[f"{stem}/{obj}"] = e
    (od / "check1.json").write_text(json.dumps(res, indent=1))
    L = ["# Smoothness weight along the SAM 3 mask outlines (stored configuration 3; val; information only)", "",
         "Band: within 2 px of the outline. Relaxed: minimum w within 2 px of an outline pixel <= 0.1. In configuration 3 w = w_illum_term"
         " (geometry_term false), so geometric-edge relaxation is zero by construction.", "",
         "| object (mask) | outline px | median w in band | outline relaxed (w <= 0.1) | by illumination term | by geometric term | outline on an illumination edge (not material) |",
         "|---|---|---|---|---|---|---|"]
    for k, e in res.items():
        L.append(f"| {k} ({e['label']} {e['score']:.2f}) | {e['outline_px']} | {e['w_median_band']:.2f} | {e['share_outline_w_le_0_1']:.2f} | "
                 f"{e['share_outline_illum_le_0_1']:.2f} | {e['share_outline_geom_le_0_1']:.2f} | {e['share_outline_on_illum_edge']:.2f} ({e['share_outline_on_illum_edge_not_material']:.2f}) |")
    L += ["", "Share of the object's valid pixels in regions shared with its surroundings (>= 50 valid px outside):", "",
          "| object | stored, outside polygon | t0.5 s0, outside polygon | stored, outside mask | t0.5 s0, outside mask |", "|---|---|---|---|---|"]
    for k, e in res.items():
        L.append(f"| {k} | {e['stored_shared_vs_polygon']:.2f} | {e['cell_t0.5_s0_shared_vs_polygon']:.2f} | {e['stored_shared_vs_mask']:.2f} | {e['cell_t0.5_s0_shared_vs_mask']:.2f} |")
    (od / "check1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
