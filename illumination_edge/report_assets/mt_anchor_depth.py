"""Material anchor follow-up 4: A4 outlines against geom_v1_1 depth edges (read-only on stored results; val only;
edge_pipeline env):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Depth edges: geom.depth_edge_mask of the stored configuration 3 workdir (geom/stage_b/geom_v1_1/<stem>.npz; the accepted
depth-channel candidates, half resolution), nearest-upsampled to full resolution exactly as edge_pipeline.pipeline.
region_inputs passes it to the region builder (regions.upsample_nearest). Each bundle's provenance is checked for
policy.regions.depth_edges_bound_regions = false.

Per A4 object (mt_common.GLOSS_POLYS):
- outline = the polygon's closed polyline rasterised in order (1 px, consecutive duplicates dropped); an outline pixel
  is ON a depth edge when within R_ON px (the builder's r_b = 2) of the upsampled mask; also reported at 4 px;
- outline share on a depth edge;
- crossings: for each shared region (configuration 3 region with >= 50 valid pixels outside the polygon, as before), an
  outline pixel is crossed when the region has a valid pixel within R_SIDE px of it both inside and outside the polygon;
  a crossing = a maximal run of crossed pixels along the closed outline (>= MIN_RUN px). Per crossing pixel: on (as
  above), gap (not on, but ON pixels within GAP_STEPS outline steps both before and after it), else away. A crossing's
  class is its majority class; the shares are reported too;
- angle at each crossing: as mt_anchor_boundary.py (labels.angle_classes' QC angle), with the sides restricted to the
  crossing: region pixels inside / outside the polygon within BAND px of the polygon boundary and within BAND px of the
  crossing's outline pixels (common.valid_mask; >= MIN_SIDE each); lightness-like when folded <= 15 deg.
Writes OUT/anchor/followup/depth.json and depth.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

MIN_OUT = MT.GLOSS_MIN_OVERLAP_PX
R_ON, R_ON2 = 2.0, 4.0
R_SIDE = 3.0
MIN_RUN = 3
GAP_STEPS = 10
BAND = 5.0
MIN_SIDE = 20
FOLD = 15.0


def outline_pixels(poly, H, W):
    pts = []
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        m = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, m, endpoint=False):
            r, c = int(round(y0 + t * (y1 - y0))), int(round(x0 + t * (x1 - x0)))
            if 0 <= r < H and 0 <= c < W and (not pts or pts[-1] != (r, c)):
                pts.append((r, c))
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return np.array(pts)


def runs(mask):
    """Maximal runs of True on a closed loop: list of index arrays."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    if not mask.any():
        return []
    start = int(np.argmin(mask))                 # a False position: unroll the loop from there
    idx = (np.arange(n) + start) % n
    out, cur = [], []
    for i in idx:
        if mask[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def angle(dp, n):
    dpar = float(n @ dp)
    dperp = float(np.sqrt(max(dp @ dp - dpar ** 2, 0.0)))
    a = float(np.degrees(np.arctan2(dperp, dpar)))
    return min(a, 180 - a)


def main():
    from scipy import ndimage as ndi
    import stairs023_regions  # noqa: F401  (puts the training checkout's edge_pipeline on the path)
    from edge_pipeline import labels as LB
    from edge_pipeline import regions as RE
    LB.SRC.ie_path()
    import common as C
    setnames = {s: v["setname"] for s, v in json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text()).items()}
    res, prov = [], {}
    for stem, objs in MT.GLOSS_POLYS.items():
        MT.split_guard(stem)
        bj = json.loads((MT.bundle_dir("cfg3", stem) / f"{stem}.json").read_text())
        flag = bj["provenance"]["config"]["policy"]["regions"]["depth_edges_bound_regions"]
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups = b["group_ids"].astype(np.int64)
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        H, W = groups.shape
        gz = MT.work(stem) / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.npz"
        dem_half = np.load(gz)["depth_edge_mask"].astype(bool)
        dem = RE.upsample_nearest(dem_half, (H, W))
        d_dem = ndi.distance_transform_edt(~dem) if dem.any() else np.full((H, W), np.inf)
        prov[stem] = dict(depth_edges_bound_regions=flag, geom_npz=str(gz).replace(str(MT.PROJECT), "<Project>"),
                          geom_npz_sha256=MT.sha(gz), mask_half_shape=list(dem_half.shape), mask_px_full=int(dem.sum()))
        if setnames[stem] == "e2e":
            img_p, isd_p = MT.work(stem) / "images" / f"{stem}.tif", MT.work(stem) / "isd" / f"{stem}_isd.tiff"
        else:
            cfg = LB.SRC.set_config(setnames[stem])
            img_p, isd_p = Path(cfg["img"][stem]), Path(cfg["isd"][stem])
        img = C.load_rgb(img_p)
        p, cvalid = C.log_rgb(img), C.valid_mask(img)
        isd = C.load_isd(stem, isd_p.parent, img.shape).astype(np.float64)
        for obj, poly in objs.items():
            pm = MT.poly_mask((H, W), [poly])
            d_out = ndi.distance_transform_edt(pm)
            d_in = ndi.distance_transform_edt(~pm)
            ol = outline_pixels(poly, H, W)
            r, c = ol[:, 0], ol[:, 1]
            on = d_dem[r, c] <= R_ON
            on2 = d_dem[r, c] <= R_ON2
            n = len(ol)
            # gap: not on, with ON pixels within GAP_STEPS steps both before and after (closed loop)
            gap = np.zeros(n, bool)
            if on.any():
                for i in np.nonzero(~on)[0]:
                    bef = on[(i - np.arange(1, GAP_STEPS + 1)) % n].any()
                    aft = on[(i + np.arange(1, GAP_STEPS + 1)) % n].any()
                    gap[i] = bef and aft
            cls = np.where(on, "on", np.where(gap, "gap", "away"))
            offs = [(dr, dc) for dr in range(-int(R_SIDE), int(R_SIDE) + 1) for dc in range(-int(R_SIDE), int(R_SIDE) + 1)
                    if dr * dr + dc * dc <= R_SIDE * R_SIDE]
            crossings = []
            for g in np.unique(groups[pm & valid]):
                rm = groups == g
                if int((rm & ~pm & valid).sum()) < MIN_OUT:
                    continue
                rin, rout = rm & pm & valid, rm & ~pm & valid
                has_in = np.zeros(n, bool)
                has_out = np.zeros(n, bool)
                for dr, dc in offs:
                    rr, cc = np.clip(r + dr, 0, H - 1), np.clip(c + dc, 0, W - 1)
                    has_in |= rin[rr, cc]
                    has_out |= rout[rr, cc]
                for run in runs(has_in & has_out):
                    if len(run) < MIN_RUN:
                        continue
                    seg = np.zeros((H, W), bool)
                    seg[r[run], c[run]] = True
                    near = ndi.distance_transform_edt(~seg) <= BAND
                    A = rm & pm & cvalid & (d_out <= BAND) & near
                    B = rm & ~pm & cvalid & (d_in <= BAND) & near
                    e = dict(region=int(g), n_px=int(len(run)), start=[int(r[run[0]]), int(c[run[0]])],
                             share_on=float((cls[run] == "on").mean()), share_gap=float((cls[run] == "gap").mean()),
                             share_away=float((cls[run] == "away").mean()))
                    e["class"] = max(("on", "gap", "away"), key=lambda k: (e[f"share_{k}"], k == "on"))
                    if A.sum() >= MIN_SIDE and B.sum() >= MIN_SIDE:
                        dp = np.median(p[A], axis=0) - np.median(p[B], axis=0)
                        rr, cc = np.nonzero(A | B)
                        v = isd[int(round(rr.mean())), int(round(cc.mean()))]
                        f = angle(dp, v / np.linalg.norm(v))
                        e.update(folded=f, lightness=bool(f <= FOLD), step=float(np.linalg.norm(dp)))
                    else:
                        e.update(folded=None, lightness=None, step=None)
                    crossings.append(e)
            crossings.sort(key=lambda x: -x["n_px"])
            res.append(dict(stem=stem, object=obj, outline_px=n, share_on=float(on.mean()), share_on4=float(on2.mean()),
                            share_gap=float(gap.mean()), crossings=crossings))
    od = MT.OUT / "anchor" / "followup"
    (od / "depth.json").write_text(json.dumps(dict(provenance=prov, objects=res), indent=1, default=float))
    L = ["# A4 outlines against geom_v1_1 depth edges; shared-region crossings (configuration 3; val; information only)", "",
         "depth_edges_bound_regions in the stored configuration 3 bundles: " + ", ".join(f"{s} {v['depth_edges_bound_regions']}" for s, v in prov.items()), "",
         f"On = within {R_ON:g} px of the upsampled depth_edge_mask (also {R_ON2:g} px); gap = not on, with on pixels within {GAP_STEPS} outline"
         f" steps on both sides; crossing = run of outline pixels with the region within {R_SIDE:g} px on both sides (>= {MIN_RUN} px).", "",
         "| image | object | outline px | on depth edge (2 px / 4 px) | in a gap | crossings | on / gap / away | lightness-like (of with an angle) |",
         "|---|---|---|---|---|---|---|---|"]
    for o in res:
        X = o["crossings"]
        k = {c: sum(x["class"] == c for x in X) for c in ("on", "gap", "away")}
        wa = [x for x in X if x["lightness"] is not None]
        L.append(f"| {o['stem']} | {o['object']} | {o['outline_px']} | {o['share_on']:.2f} / {o['share_on4']:.2f} | {o['share_gap']:.2f} | {len(X)} | "
                 f"{k['on']} / {k['gap']} / {k['away']} | {sum(x['lightness'] for x in wa)} of {len(wa)} |")
    L += ["", "| image | object | region | crossing px | start (row, col) | on / gap / away share | class | folded, step |", "|---|---|---|---|---|---|---|---|"]
    for o in res:
        for x in o["crossings"]:
            a = "-" if x["folded"] is None else f"{x['folded']:.1f}{' L' if x['lightness'] else ''}, {x['step']:.2f}"
            L.append(f"| {o['stem']} | {o['object']} | {x['region']} | {x['n_px']} | {x['start'][0]}, {x['start'][1]} | "
                     f"{x['share_on']:.2f} / {x['share_gap']:.2f} / {x['share_away']:.2f} | {x['class']} | {a} |")
    (od / "depth.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
