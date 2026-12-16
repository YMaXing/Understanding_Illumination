"""Material anchor follow-up 3 (read-only on stored results; val only; edge_pipeline env):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

For each A4 object (mt_common.GLOSS_POLYS) and each of its shared regions in the stored configuration 3 solve (groups =
regions, r_frozen; shared = >= 50 valid pixels outside the polygon, as mt_anchor_followup.py): the folded angle to the
ISD of the boundary between the object part of the region (region inside the polygon) and the rest of the region.
Image and ISD: the set's paths (draw54) or, for e2e images, the stored workdir's (as e2e_optimum.redirect).
It is computed as labels.angle_classes computes a pair's QC angle, with the two patches replaced by the two sides of the
boundary:
- sides: region pixels inside the polygon within BAND px of the outside, and region pixels outside within BAND px of
  the polygon (Euclidean distance transform; valid pixels of common.valid_mask only); both need >= MIN_SIDE pixels;
- dp = median log-RGB (common.log_rgb) of the inside side minus the outside side; n = the unit ISD (common.load_isd)
  at the pixel nearest the centroid of the two sides; angle = degrees(atan2(|dp_perp|, dp . n)), folded = min(a, 180 - a);
  lightness-like when folded <= 15.
Also reported: |dp| (a near-zero step has no meaningful angle) and the same angle with the sides' whole extents.
Writes OUT/anchor/followup/boundary.json and boundary.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX
BAND = 5.0
MIN_SIDE = 20
FOLD = 15.0


def angle(dp, n):
    dpar = float(n @ dp)
    dperp = float(np.sqrt(max(dp @ dp - dpar ** 2, 0.0)))
    a = float(np.degrees(np.arctan2(dperp, dpar)))
    return min(a, 180 - a)


def main():
    from scipy import ndimage as ndi
    import stairs023_regions  # noqa: F401  (puts the training checkout's edge_pipeline on the path, as mt_b_regions.py)
    from edge_pipeline import labels as LB
    LB.SRC.ie_path()
    import common as C
    setnames = {s: v["setname"] for s, v in json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text()).items()}
    res = []
    for stem, objs in MT.GLOSS_POLYS.items():
        MT.split_guard(stem)
        if setnames[stem] == "e2e":                         # e2e images: the stored workdir's paths (as e2e_optimum.redirect)
            img_p, isd_p = MT.work(stem) / "images" / f"{stem}.tif", MT.work(stem) / "isd" / f"{stem}_isd.tiff"
        else:
            cfg = LB.SRC.set_config(setnames[stem])
            img_p, isd_p = Path(cfg["img"][stem]), Path(cfg["isd"][stem])
        img = C.load_rgb(img_p)
        p, cvalid = C.log_rgb(img), C.valid_mask(img)
        isd = C.load_isd(stem, isd_p.parent, img.shape).astype(np.float64)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups = b["group_ids"].astype(np.int64)
        if groups.shape != cvalid.shape:
            raise SystemExit(f"{stem}: group map {groups.shape} vs image {cvalid.shape}")
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        H, W = groups.shape
        for obj, poly in objs.items():
            pm = MT.poly_mask((H, W), [poly])
            d_out = ndi.distance_transform_edt(pm)      # inside: distance to the nearest outside pixel
            d_in = ndi.distance_transform_edt(~pm)      # outside: distance to the nearest inside pixel
            regs = []
            for g in np.unique(groups[pm & valid]):
                rm = groups == g
                n_in, n_out = int((rm & pm & valid).sum()), int((rm & ~pm & valid).sum())
                if n_out < MIN_OUT:
                    continue
                e = dict(region=int(g), n_in=n_in, n_out=n_out)
                for lab, A, B in (("band", rm & pm & cvalid & (d_out <= BAND), rm & ~pm & cvalid & (d_in <= BAND)),
                                  ("whole", rm & pm & cvalid, rm & ~pm & cvalid)):
                    if A.sum() < MIN_SIDE or B.sum() < MIN_SIDE:
                        e[lab] = None
                        continue
                    dp = np.median(p[A], axis=0) - np.median(p[B], axis=0)
                    rr, cc = np.nonzero(A | B)
                    v = isd[int(round(rr.mean())), int(round(cc.mean()))]
                    f = angle(dp, v / np.linalg.norm(v))
                    e[lab] = dict(folded=f, lightness=bool(f <= FOLD), step=float(np.linalg.norm(dp)), n_a=int(A.sum()), n_b=int(B.sum()))
                regs.append(e)
            regs.sort(key=lambda r: -r["n_in"])
            res.append(dict(stem=stem, object=obj, regions=regs))
    od = MT.OUT / "anchor" / "followup"
    (od / "boundary.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Boundary between each A4 object and the rest of its shared regions: folded angle to the ISD (configuration 3; val;"
         " information only)", "",
         f"Shared region: >= {MIN_OUT} valid pixels outside the polygon. Sides: {BAND:g} px bands either side of the polygon"
         " inside the region (whole: the sides' full extents). Lightness-like: folded <= 15 deg.", "",
         "| image | object | shared regions with an angle | lightness-like (band) | lightness-like (whole) | object px in lightness-like (band) |",
         "|---|---|---|---|---|---|"]
    for o in res:
        rb = [r for r in o["regions"] if r["band"]]
        rw = [r for r in o["regions"] if r["whole"]]
        nin = sum(r["n_in"] for r in rb)
        lin = sum(r["n_in"] for r in rb if r["band"]["lightness"])
        L.append(f"| {o['stem']} | {o['object']} | {len(rb)} of {len(o['regions'])} | {sum(r['band']['lightness'] for r in rb)} | "
                 f"{sum(r['whole']['lightness'] for r in rw)} of {len(rw)} | {lin} / {nin} |")
    L += ["", "| image | object | region | px in / out | band: folded, step | whole: folded, step |", "|---|---|---|---|---|---|"]
    for o in res:
        for r in o["regions"]:
            f = lambda x: "-" if x is None else f"{x['folded']:.1f}{' L' if x['lightness'] else ''}, {x['step']:.2f}"  # noqa: E731
            L.append(f"| {o['stem']} | {o['object']} | {r['region']} | {r['n_in']} / {r['n_out']} | {f(r['band'])} | {f(r['whole'])} |")
    (od / "boundary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
