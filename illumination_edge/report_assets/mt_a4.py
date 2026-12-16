"""Material term, A4 glossy follow-up, part 1 (no solves; any numpy + cv2 env; read-only on stored results):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> [solve_root [out_dir]]

For every glossy polygon (mt_common.GLOSS_POLYS: 037, 079, 004 and gade_surabhi_008), per arm (stored configuration 3,
stored d; with solve_root, also every A4 counterfactual solve under it):
- Ring: pixels 5-15 px outside the polygon (distance from the polygon mask, 5 <= d <= 15), kept where
    ground   = geometry normal valid and up-facing (n_hat_y < -0.8; camera y points down; normals nearest-sampled from half
               resolution),
    no other object = outside every other polygon of the image dilated by 5 px, and not saturated / sky (bundle masks),
    sunlit   = mean-channel log I >= the Otsu threshold of mean-channel log I over the ground pixels (not in any polygon)
               within 60 px of the polygon; the split is accepted only if the two Otsu classes' means differ by >= 0.5
               (else no lit / shaded split exists near the object and the ring is reported empty).
- Median log I, log L, log R inside vs ring (grey = channel mean, and per channel); the share of the inside - ring log I
  step carried by L: (L_in - L_ring) / (I_in - I_ring) on the medians.
- Relaxation 1 - w (w = the arm bundle's smoothness weight, 1 = full smoothness): mean on the polygon outline (the 1 px
  rasterised polyline) and inside the polygon.
- Region groups inside the polygon: count and the largest group's share of the polygon's pixels.
Writes OUT/A4/part1.csv, part1.md and OUT/A4/rings/<stem>_<object>.png (outline magenta; ring kept green; ring rejected:
not ground blue, other object / masked grey, not sunlit red).
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

STEMS = ("amir_adnan_037", "acharya_mrudula_079", "baskar_akilan_004", "gade_surabhi_008", "gade_surabhi_013")
EXTRA = {"acharya_mrudula_079": {"hood_reflection_g210": 210}}     # spread check only: one configuration-3 group as the mask
PCT = (50, 90, 98)
CH = "rgb"


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    k = int(np.argmax(w0 * w1 * (m0 - m1) ** 2))
    return float(c[k])


def arms(stem, solve_root):
    out = [("cfg3", MT.stored_run("cfg3", stem), MT.bundle_dir("cfg3", stem) / f"{stem}.npz"),
           ("d", MT.stored_run("d", stem), MT.bundle_dir("d", stem) / f"{stem}.npz")]
    if solve_root:
        for f in sorted(Path(solve_root).glob(f"*/{stem}/{stem}_optimum.npz")):
            out.append((f.parent.parent.name, f.parent, MT.bundle_dir("cfg3", stem) / f"{stem}.npz"))
    return out


def wmap_of(nm, bundle, stem):
    """The smoothness weight the solve used: the bundle's, or for a band variant the edited map (OUT/work/A4)."""
    if nm.startswith("band"):
        k = nm.split("_")[0].replace("band", "")
        return np.load(MT.OUT / "work" / "A4" / f"{stem}_cf.npz")[f"w_band{k}"].astype(np.float64)
    return np.load(bundle)["w"].astype(np.float64)


def spread_rows(stem, obj, m, nm, lI, lL, lR):
    """Percentiles 50 / 90 / 98 of log I, L, R inside the mask (grey = channel mean, and per channel), spreads p90 - p50 and
    p98 - p50, and the least-squares slope of log R on log I across the mask's pixels."""
    r = dict(stem=stem, object=obj, arm=nm, px=int(m.sum()))
    for c in ["grey"] + list(CH):
        sel = (lambda q: q[m].mean(-1)) if c == "grey" else (lambda q, k=CH.index(c): q[..., k][m])
        vi, vl, vr = sel(lI), sel(lL), sel(lR)
        for q, v in (("I", vi), ("L", vl), ("R", vr)):
            p = np.percentile(v, PCT)
            for pp, x in zip(PCT, p):
                r[f"{q}_p{pp}_{c}"] = float(x)
            r[f"{q}_s90_{c}"], r[f"{q}_s98_{c}"] = float(p[1] - p[0]), float(p[2] - p[0])
        a = vi - vi.mean()
        r[f"slope_R_on_I_{c}"] = float((a * (vr - vr.mean())).sum() / max((a * a).sum(), 1e-12))
    return r


def main():
    import cv2
    from scipy import ndimage as ndi
    solve_root = sys.argv[1] if len(sys.argv) > 1 else None
    od = Path(sys.argv[2]) if len(sys.argv) > 2 else MT.OUT / "A4"
    (od / "rings").mkdir(parents=True, exist_ok=True)
    rows, srows = [], []
    for stem in STEMS:
        MT.split_guard(stem)
        rgb = MT.load_linear(stem)
        H, W = rgb.shape[:2]
        lI = np.log(np.maximum(rgb, 1e-6))
        mI = lI.mean(-1)
        z = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        masked = z["region/mask/saturated"].astype(bool) | z["region/mask/sky"].astype(bool)
        geo = np.load(MT.work(stem) / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.npz")
        h, w_ = geo["normal_valid"].shape
        ri, ci = np.arange(H) * h // H, np.arange(W) * w_ // W
        ny = np.nan_to_num(geo["n_hat"][ri][:, ci][..., 1], nan=0.0)
        ground = geo["normal_valid"][ri][:, ci] & (ny < -0.8)
        polys = MT.GLOSS_POLYS[stem]
        pm = {o: MT.poly_mask((H, W), [p]) for o, p in polys.items()}
        anyp = np.zeros((H, W), bool)
        for m in pm.values():
            anyp |= m
        sols = [(nm, np.load(d / f"{stem}_optimum.npz"), wmap_of(nm, b, stem), nm in ("cfg3", "d")) for nm, d, b in arms(stem, solve_root)]
        groups = z["group_ids"]
        for obj, poly in polys.items():
            m = pm[obj]
            dist = ndi.distance_transform_edt(~m)
            ring0 = (dist >= 5) & (dist <= 15)
            others = np.zeros((H, W), bool)
            for o2, m2 in pm.items():
                if o2 != obj:
                    others |= ndi.binary_dilation(m2, iterations=5)
            win = (dist <= 60) & ~anyp & ground & ~masked
            thr = otsu(mI[win]) if win.sum() > 50 else np.nan
            sep = (mI[win & (mI >= thr)].mean() - mI[win & (mI < thr)].mean()) if np.isfinite(thr) else np.nan
            split_ok = bool(np.isfinite(sep) and sep >= 0.5)
            lit = (mI >= thr) if split_ok else np.zeros((H, W), bool)
            ring = ring0 & ground & ~others & ~masked & lit
            outline = np.zeros((H, W), np.uint8)
            cv2.polylines(outline, [np.array(poly, np.int32)], True, 1, 1)
            outline = outline.astype(bool)
            gi = groups[m]
            ug, cnt = np.unique(gi, return_counts=True)
            # picture
            base = MT.tone(rgb)
            pic = base.copy()
            pic[ring0 & ~ground] = (200, 80, 0)
            pic[ring0 & ground & (others | masked)] = (128, 128, 128)
            pic[ring0 & ground & ~others & ~masked & ~lit] = (0, 0, 255)
            pic[ring] = (0, 220, 0)
            pic[outline] = (255, 0, 255)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            crop = (slice(max(min(ys) - 40, 0), min(max(ys) + 41, H)), slice(max(min(xs) - 40, 0), min(max(xs) + 41, W)))
            cv2.imwrite(str(od / "rings" / f"{stem}_{obj}.png"), cv2.resize(np.ascontiguousarray(pic[crop]), None, fx=2, fy=2,
                                                                             interpolation=cv2.INTER_NEAREST))
            for nm, so, wmap, stored in sols:
                lR, lL = so["log_R"].astype(np.float64), so["log_L"].astype(np.float64)
                srows.append(spread_rows(stem, obj, m, nm, lI, lL, lR))
                row = dict(stem=stem, object=obj, arm=nm, px_inside=int(m.sum()), px_ring=int(ring.sum()),
                           otsu_thr=thr, otsu_sep=sep, lit_split=split_ok,
                           relax_outline=float((1 - wmap)[outline].mean()), relax_inside=float((1 - wmap)[m].mean()),
                           n_groups_inside=int(len(ug)), largest_group=int(ug[cnt.argmax()]), largest_group_share=float(cnt.max() / cnt.sum()))
                for q, nmq in ((lI, "I"), (lL, "L"), (lR, "R")):
                    gin = float(np.median(q[m].mean(-1)))
                    grg = float(np.median(q[ring].mean(-1))) if ring.any() else np.nan
                    row[f"{nmq}_in_grey"], row[f"{nmq}_ring_grey"] = gin, grg
                    for k in range(3):
                        row[f"{nmq}_in_{CH[k]}"] = float(np.median(q[..., k][m]))
                        row[f"{nmq}_ring_{CH[k]}"] = float(np.median(q[..., k][ring])) if ring.any() else np.nan
                for c in ["grey"] + list(CH):
                    dI = row[f"I_in_{c}"] - row[f"I_ring_{c}"]
                    dL = row[f"L_in_{c}"] - row[f"L_ring_{c}"]
                    row[f"dI_{c}"], row[f"dL_{c}"] = dI, dL
                    row[f"L_share_{c}"] = dL / dI if np.isfinite(dI) and abs(dI) > 1e-6 else np.nan
                rows.append(row)
            print(stem, obj, "ring px", int(ring.sum()), "lit split", split_ok, f"sep {sep:.2f}", flush=True)
        for obj, g in EXTRA.get(stem, {}).items():
            for nm, so, _, _ in sols:
                srows.append(spread_rows(stem, obj, groups == g, nm, lI, so["log_L"].astype(np.float64), so["log_R"].astype(np.float64)))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(od / "part1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    L = ["| image | object | arm | px in / ring | log I in − ring (grey) | log L in − ring (grey) | log R in − ring (grey) | L share of step (grey; r g b) | "
         "relax outline / inside | groups inside (largest share) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dR = r["R_in_grey"] - r["R_ring_grey"]
        L.append(f"| {r['stem']} | {r['object']} | {r['arm']} | {r['px_inside']} / {r['px_ring']} | {r['dI_grey']:+.2f} | {r['dL_grey']:+.2f} | {dR:+.2f} | "
                 f"{r['L_share_grey']:.2f} ({r['L_share_r']:.2f} {r['L_share_g']:.2f} {r['L_share_b']:.2f}) | "
                 f"{r['relax_outline']:.2f} / {r['relax_inside']:.2f} | {r['n_groups_inside']} ({r['largest_group_share']:.2f}) |")
    (od / "part1.md").write_text("\n".join(L) + "\n")
    keys = list(dict.fromkeys(k for r in srows for k in r))
    with open(od / "spread.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in srows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    S = ["| image | object | arm | px | spread p90−p50 I / L / R (grey) | spread p98−p50 I / L / R (grey) | slope R on I (grey; r g b) |",
         "|---|---|---|---|---|---|---|"]
    for r in srows:
        S.append(f"| {r['stem']} | {r['object']} | {r['arm']} | {r['px']} | {r['I_s90_grey']:.2f} / {r['L_s90_grey']:.2f} / {r['R_s90_grey']:.2f} | "
                 f"{r['I_s98_grey']:.2f} / {r['L_s98_grey']:.2f} / {r['R_s98_grey']:.2f} | {r['slope_R_on_I_grey']:.2f} "
                 f"({r['slope_R_on_I_r']:.2f} {r['slope_R_on_I_g']:.2f} {r['slope_R_on_I_b']:.2f}) |")
    (od / "spread.md").write_text("\n".join(S) + "\n")
    print("\n".join(S))
    print("\n".join(L))


if __name__ == "__main__":
    main()
