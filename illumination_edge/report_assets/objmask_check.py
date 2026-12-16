"""Object masks, step 2: mask check (owner 2026-12-15; read-only; val only; any numpy + scipy + cv2 env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> [backend]

Reads OUT/objmask/masks/<backend>/<stem>.npz (objmask_masks.py) and, per score threshold t in {0.3, 0.5} (instances
with score >= t):
a. per A4 object (mt_common.GLOSS_POLYS): IoU of the hand polygon with every instance; the best-matching instance
   (largest IoU), its label and score;
b. the 82 shared-region crossings of the A4 outlines, recomputed exactly as mt_anchor_depth.py (same helpers and
   constants; the count is asserted): a crossing is cut when >= half of its outline pixels lie within 2 px of a mask
   boundary (the 4-neighbour crack of the instance; also "any pixel" within 2 px); reported for the object's
   best-matching instance and for any instance's boundary;
c. per A4 object, the share of the best-matching instance's area outside the polygon; and one crop sheet of every
   instance with score >= 0.3 over the input (outline green >= 0.5, yellow 0.3-0.5; the A4 polygons magenta).
Writes OUT/objmask/check/<backend>/check.json, check.md and sheet.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_anchor_depth as AD  # noqa: E402  (outline_pixels, runs, R_SIDE, MIN_RUN, MIN_OUT: the 82 crossings' definition)

THRS = (0.3, 0.5)
CUT_PX = 2.0
N_CROSSINGS = 82


def crack(m):
    b = np.zeros_like(m)
    b[:-1] |= m[:-1] != m[1:]
    b[1:] |= m[:-1] != m[1:]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    b[:, 1:] |= m[:, :-1] != m[:, 1:]
    return b & m


def crossings(stem, poly, groups, valid):
    H, W = groups.shape
    pm = MT.poly_mask((H, W), [poly])
    ol = AD.outline_pixels(poly, H, W)
    r, c = ol[:, 0], ol[:, 1]
    n = len(ol)
    R = int(AD.R_SIDE)
    offs = [(dr, dc) for dr in range(-R, R + 1) for dc in range(-R, R + 1) if dr * dr + dc * dc <= AD.R_SIDE ** 2]
    out = []
    for g in np.unique(groups[pm & valid]):
        rm = groups == g
        if int((rm & ~pm & valid).sum()) < AD.MIN_OUT:
            continue
        rin, rout = rm & pm & valid, rm & ~pm & valid
        hi, ho = np.zeros(n, bool), np.zeros(n, bool)
        for dr, dc in offs:
            rr, cc = np.clip(r + dr, 0, H - 1), np.clip(c + dc, 0, W - 1)
            hi |= rin[rr, cc]
            ho |= rout[rr, cc]
        for run in AD.runs(hi & ho):
            if len(run) >= AD.MIN_RUN:
                out.append(dict(region=int(g), rr=r[run], cc=c[run]))
    return pm, out


def main():
    import cv2
    from scipy import ndimage as ndi
    backend = sys.argv[1] if len(sys.argv) > 1 else "gdino_sam2"
    md = MT.OUT / "objmask" / "masks" / backend
    od = MT.OUT / "objmask" / "check" / backend
    od.mkdir(parents=True, exist_ok=True)
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    res, tiles, n_cross = {}, [], 0
    for stem in S:
        MT.split_guard(stem)
        z = np.load(md / f"{stem}.npz")
        masks, scores, labels = z["masks"], z["scores"], z["labels"]
        lin = MT.load_linear(stem)
        rgb = (np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        polys = MT.GLOSS_POLYS.get(stem, {})
        # crop sheet tiles: every instance with score >= 0.3
        for k in np.argsort(-scores):
            if scores[k] < 0.3:
                continue
            m = masks[k]
            rr, cc = np.nonzero(m)
            if not len(rr):
                continue
            r0, r1 = max(0, rr.min() - 30), min(m.shape[0], rr.max() + 31)
            c0, c1 = max(0, cc.min() - 30), min(m.shape[1], cc.max() + 31)
            t = rgb[r0:r1, c0:c1].copy()[..., ::-1].copy()
            cr = ndi.binary_dilation(crack(m))[r0:r1, c0:c1]
            t[cr] = (0, 255, 0) if scores[k] >= 0.5 else (0, 255, 255)
            for p in polys.values():
                cv2.polylines(t, [np.array(p, np.int32) - [c0, r0]], True, (255, 0, 255), 1)
            s = 240 / max(t.shape[:2])
            t = cv2.resize(t, (max(1, int(t.shape[1] * s)), max(1, int(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
            tile = np.full((270, 240, 3), 255, np.uint8)
            tile[:t.shape[0], :t.shape[1]] = t
            cv2.putText(tile, f"{stem[-14:]} #{k} {labels[k]} {scores[k]:.2f}", (2, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
            tiles.append(tile)
        if not polys:
            continue
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups = b["group_ids"].astype(np.int64)
        valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
        assert groups.shape == masks.shape[1:], (stem, groups.shape, masks.shape)
        for obj, poly in polys.items():
            pm, X = crossings(stem, poly, groups, valid)
            n_cross += len(X)
            e = dict(crossings=len(X))
            for t in THRS:
                sel = np.flatnonzero(scores >= t)
                ious = [(float((masks[k] & pm).sum() / max(1, (masks[k] | pm).sum())), int(k)) for k in sel]
                best = max(ious) if ious else (0.0, None)
                f = dict(n_instances=len(sel), best_iou=best[0], best=best[1])
                if best[1] is not None:
                    k = best[1]
                    f.update(label=str(labels[k]), score=float(scores[k]),
                             share_mask_outside=float((masks[k] & ~pm).sum() / max(1, masks[k].sum())),
                             share_polygon_covered=float((masks[k] & pm).sum() / max(1, pm.sum())))
                    d_best = ndi.distance_transform_edt(~crack(masks[k]))
                else:
                    d_best = np.full(pm.shape, np.inf)
                anyb = np.zeros(pm.shape, bool)
                for k in sel:
                    anyb |= crack(masks[k])
                d_any = ndi.distance_transform_edt(~anyb) if anyb.any() else np.full(pm.shape, np.inf)
                cut = dict(best_major=0, best_anypx=0, any_major=0, any_anypx=0)
                per = []
                for x in X:
                    db, da = d_best[x["rr"], x["cc"]] <= CUT_PX, d_any[x["rr"], x["cc"]] <= CUT_PX
                    cut["best_major"] += int(db.mean() >= 0.5)
                    cut["best_anypx"] += int(db.any())
                    cut["any_major"] += int(da.mean() >= 0.5)
                    cut["any_anypx"] += int(da.any())
                    per.append(dict(region=x["region"], n_px=int(len(x["rr"])), share_cut_best=float(db.mean()), share_cut_any=float(da.mean())))
                f["cut"] = cut
                f["per_crossing"] = per
                e[f"t{t}"] = f
            res[f"{stem}/{obj}"] = e
    assert n_cross == N_CROSSINGS, f"{n_cross} crossings, expected {N_CROSSINGS}"
    # the sheet
    cols = 8
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * 270, cols * 240, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // cols) * 270:(i // cols + 1) * 270, (i % cols) * 240:(i % cols + 1) * 240] = t
    cv2.imwrite(str(od / "sheet.png"), sheet)
    (od / "check.json").write_text(json.dumps(res, indent=1, default=float))
    L = [f"# Object masks ({backend}): check against the A4 polygons and the 82 shared-region crossings (val; information only)", ""]
    for t in THRS:
        L += [f"## score >= {t}", "",
              "| object | instances in image | best IoU | label, score | mask area outside polygon | polygon covered | crossings | cut by best mask (>= half / any px) | cut by any mask (>= half / any px) |",
              "|---|---|---|---|---|---|---|---|---|"]
        tot = dict(best_major=0, best_anypx=0, any_major=0, any_anypx=0)
        for k, e in res.items():
            f = e[f"t{t}"]
            for q in tot:
                tot[q] += f["cut"][q]
            lab = "-" if f["best"] is None else f"{f['label']}, {f['score']:.2f}"
            out = "-" if f["best"] is None else f"{f['share_mask_outside']:.2f}"
            cov = "-" if f["best"] is None else f"{f['share_polygon_covered']:.2f}"
            L.append(f"| {k} | {f['n_instances']} | {f['best_iou']:.2f} | {lab} | {out} | {cov} | {e['crossings']} | "
                     f"{f['cut']['best_major']} / {f['cut']['best_anypx']} | {f['cut']['any_major']} / {f['cut']['any_anypx']} |")
        L += ["", f"Total of {N_CROSSINGS} crossings cut: best-matching mask {tot['best_major']} (>= half) / {tot['best_anypx']} (any px); "
              f"any mask {tot['any_major']} / {tot['any_anypx']}.", ""]
    L += [f"Crop sheet: sheet.png ({len(tiles)} instances with score >= 0.3; outline green >= 0.5, yellow 0.3-0.5; A4 polygons magenta)."]
    (od / "check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
