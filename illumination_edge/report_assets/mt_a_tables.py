"""Material term, parts A1 and A2 (any numpy + cv2 env; read-only on stored results):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

For each glossy image and each object polygon (mt_common.GLOSS_POLYS, drafts until the owner confirms them), every
configuration-3 group with >= GLOSS_MIN_OVERLAP_PX pixels inside the polygon:
A1  full-resolution crops (object bounding box + 24 px): input, configuration 3's stored R, the group outline over the
    input, and the group's anchor-setting pixels (eligible pixels with log R >= the stored anchor c; colour = in how many
    channels: 1 yellow, 2 orange, 3 red) over the input; plus a 3x nearest-neighbour strip of the four for viewing.
A2  one row per (object, group): pixel count (all / eligible / inside the polygon), the stored anchor per channel, the
    group's median log R over all its pixels, the 50th / 75th / 90th percentiles of log R over its eligible pixels (the
    anchor's pixel set), and per s in {0.5, 0.7, 0.85} the share of anchor-setting pixels that are highlight candidates
    (mt_common.highlight_candidates), per channel and for the union over channels.
Writes OUT/A1/<stem>/*.png and OUT/A2/groups.csv, OUT/A2/groups.md.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

CH = "rgb"
TOL = 1e-3     # log units: the stored log R is float32 and c comes from the solver's iterate; pixels within TOL of c count as at c


def main():
    import cv2
    (MT.OUT / "A2").mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in MT.GLOSSY:
        MT.split_guard(stem)
        z = np.load(MT.OUT / "work" / "A" / f"{stem}_prep.npz")
        groups, elig, uniq, c = z["groups"], z["eligible"], z["uniq"], z["c"]
        cidx = {int(g): i for i, g in enumerate(uniq)}
        logR = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")["log_R"].astype(np.float64)
        rgb = MT.load_linear(stem)
        base = MT.tone(rgb)
        Rt = MT.tone(np.exp(logR), ref=np.exp(logR)[elig])
        od = MT.OUT / "A1" / stem
        od.mkdir(parents=True, exist_ok=True)
        H, W = groups.shape
        for obj, poly in MT.GLOSS_POLYS[stem].items():
            pm = MT.poly_mask(groups.shape, [poly])
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            y0, y1 = max(min(ys) - 24, 0), min(max(ys) + 25, H)
            x0, x1 = max(min(xs) - 24, 0), min(max(xs) + 25, W)
            crop = (slice(y0, y1), slice(x0, x1))
            inside = np.bincount(groups[pm], minlength=int(groups.max()) + 1)
            gl = [int(g) for g in np.flatnonzero(inside >= MT.GLOSS_MIN_OVERLAP_PX)]
            pe = MT.crack(pm.astype(np.int32))
            for g in gl:
                gm = groups == g
                em = gm & elig
                row = dict(stem=stem, object=obj, group=g, px=int(gm.sum()), px_eligible=int(em.sum()), px_in_object=int(inside[g]),
                           share_of_group_in_object=round(inside[g] / gm.sum(), 3))
                med = np.median(logR[gm], axis=0)
                for k in range(3):
                    row[f"median_all_{CH[k]}"] = med[k]
                if g in cidx and em.any():
                    a = c[cidx[g]]
                    v = logR[em]
                    at = v >= a[None, :] - TOL               # anchor-setting = at or above the anchor, per channel
                    ab = v > a[None, :] + TOL                # strictly above
                    for k in range(3):
                        row[f"share_at_anchor_{CH[k]}"] = float((at[:, k] & ~ab[:, k]).mean())
                        row[f"share_above_anchor_{CH[k]}"] = float(ab[:, k].mean())
                    for k in range(3):
                        row[f"anchor_{CH[k]}"] = a[k]
                        for p in (50, 75, 90):
                            row[f"p{p}_{CH[k]}"] = float(np.percentile(v[:, k], p))
                    for s in MT.A_S:
                        hl = z[f"hl_{s}"][em]
                        for k in range(3):
                            row[f"hl_share_s{s}_{CH[k]}"] = float(hl[at[:, k]].mean()) if at[:, k].any() else float("nan")
                        u = at.any(1)
                        row[f"hl_share_s{s}_any"] = float(hl[u].mean()) if u.any() else float("nan")
                        ua = ab.any(1)
                        row[f"hl_share_above_s{s}_any"] = float(hl[ua].mean()) if ua.any() else float("nan")
                        row[f"hl_px_s{s}"] = int(hl.sum())
                    row["anchor_setting_px_any"] = int(at.any(1).sum())
                    nch = np.zeros(groups.shape, int)
                    nch[em] = at.sum(1)
                else:
                    nch = np.zeros(groups.shape, int)
                rows.append(row)
                # A1 crops
                outl = base.copy()
                outl[gm & ~MT.crack(gm.astype(np.int32))] = (0.55 * outl[gm & ~MT.crack(gm.astype(np.int32))] + 0.45 * np.array([255, 200, 0])).astype(np.uint8)
                outl[MT.crack(gm.astype(np.int32)) & gm] = (255, 255, 0)
                outl[pe] = (255, 0, 255)
                anc = (0.5 * base).astype(np.uint8)
                anc[gm] = base[gm]
                for n_, col in ((1, (0, 255, 255)), (2, (0, 140, 255)), (3, (0, 0, 255))):
                    anc[nch == n_] = col
                anc[pe] = (255, 0, 255)
                panels = [base[crop], Rt[crop], outl[crop], anc[crop]]
                for nm, p in zip(("input", "R_cfg3", "group_outline", "anchor_pixels"), panels):
                    cv2.imwrite(str(od / f"{obj}_g{g}_{nm}.png"), p)
                sep = np.full((panels[0].shape[0], 4, 3), 255, np.uint8)
                strip = np.concatenate(sum([[p, sep] for p in panels], [])[:-1], 1)
                cv2.imwrite(str(od / f"{obj}_g{g}_strip3x.png"), cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            print(stem, obj, "groups", gl, flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(MT.OUT / "A2" / "groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    f3 = lambda r, p: " ".join(f"{r[f'{p}_{ch}']:.2f}" if f"{p}_{ch}" in r else "-" for ch in CH)
    lines = ["| image | object | group | px (elig / in obj) | anchor r g b | median log R (all px) | p50 | p75 | p90 | at / above anchor (r) | "
             "hl share of at-or-above px, any ch: s 0.5 / 0.7 / 0.85 | same, above only |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hs = " / ".join(f"{r.get(f'hl_share_s{s}_any', float('nan')):.2f}" for s in MT.A_S)
        ha = " / ".join(f"{r.get(f'hl_share_above_s{s}_any', float('nan')):.2f}" for s in MT.A_S)
        aa = f"{r.get('share_at_anchor_r', float('nan')):.3f} / {r.get('share_above_anchor_r', float('nan')):.3f}"
        lines.append(f"| {r['stem']} | {r['object']} | {r['group']} | {r['px']} ({r['px_eligible']} / {r['px_in_object']}) | {f3(r, 'anchor')} | "
                     f"{f3(r, 'median_all')} | {f3(r, 'p50')} | {f3(r, 'p75')} | {f3(r, 'p90')} | {aa} | {hs} | {ha} |")
    (MT.OUT / "A2" / "groups.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
