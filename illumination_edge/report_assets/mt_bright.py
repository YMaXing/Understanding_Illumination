"""Why do the blue car, the hydrant and the red car look bright in R? Read-only diagnosis (any numpy + scipy + cv2 env;
val only; no solves; information only):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Objects: the A4 polygons (mt_common.GLOSS_POLYS): amir_adnan_037 blue_car, acharya_mrudula_079 hydrant and red_car;
controls amir_adnan_037 silver_car, gade_surabhi_008 dark_grey_car. Arms: the stored configuration 3 (batch_cfg3), d and
c solves, i.e. the solves the val comparison page shows (Stage 6 checks: 20k runs, or earlier convergence, for these
three images). Regions, groups and band / sky / saturated / small masks are identical across the three arms (checked).
1. Faithfulness. Rings at 3-10 and 10-20 px outside the outline (Euclidean distance from the polygon), without pixels
   within 2 px of a detected illumination edge (bundle graph nodes with src_step; identical in the three arms), inside
   another A4 polygon of the image (dilated 5 px), or saturated / sky. Per channel: median log contrast object - ring in
   I, R, L. Median log L under the object minus the image's lit level, lit level = median of the arm's mean-channel
   log L over the brighter Otsu class of valid (non-sky, non-saturated) pixels.
2. Display. The page's mapping (val_page.py): input / its 99.5th percentile (all pixels and channels), clip [0, 1],
   gamma 1/2.2; R / p_R with p_R = the 99.5th percentile of exp(log R) pooled over all pixels and channels of the three
   arms; not shared with the input panel. Per panel: share of object pixels clipped (any channel >= 1; all three), and
   median displayed luminance of the object and of the 3-10 px ring.
3. Regions with >= 50 pixels inside the polygon (as A1): pixels inside, share of the object, share of the region inside;
   on the region's pixels inside the object, the median input log-chromaticity c = log I - mean_ch(log I) and brightness
   mean_ch(log I); distance |c - c_main| from the main region (largest share), |c| - |c_main| (negative = towards
   neutral), brightness - main; reflection-like flag = less saturated (|c| < |c_main|) and brighter. Each region's
   stored anchor per arm.
4. Per-channel anchors. Per region (eligible pixels, the anchor's set) and arm, for q in {0.50, 0.75, 0.90, 0.95}:
   A_q = per-channel inverted-CDF q-quantile of log R; P_q = mean log R of the pixels within +-1 % of the q-th rank of
   R luminance (Rec. 709 of exp(log R)). Brightness difference = mean_ch(A_q) - mean_ch(P_q); saturation difference =
   |A_q - mean_ch(A_q)| - |P_q - mean_ch(P_q)| (log-chroma norm; negative = the anchor is less saturated).
5. Reflection share. Linear RGB of the object's pixels (non-saturated). Lit = luminance >= the object's median. Body
   colour = mean of the top s % by HSV saturation among lit pixels, s in {5, 10, 20}; reflection colour = mean of the top
   b % by luminance, b in {1, 2, 5}; both unit-normalised. Per pixel, NNLS I = alpha body + beta refl (two unknowns,
   exact active-set solution). Share of linear R from the reflection term = sum lum(beta refl / L) / sum lum(R) (per arm;
   R = I / L); darkening = median over the object of mean-channel log R without the reflection term (I - beta refl,
   floored at 1e-6 relative) minus with it; also the linear darkening log(1 - share), the share of object pixels the fit
   assigns >= 95 % to the reflection term, the angle between the two colours and the fit's relative residual. Cells
   with an angle < 10 deg are marked ill-posed (the two colours are nearly collinear and the split is not identified).
Writes OUT/bright_objects/bright.json, bright.md and crops (object, I and the three R panels with the page's mapping).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

OBJECTS = [("amir_adnan_037", "blue_car"), ("acharya_mrudula_079", "hydrant"), ("acharya_mrudula_079", "red_car"),
           ("amir_adnan_037", "silver_car"), ("gade_surabhi_008", "dark_grey_car")]
CONTROLS = {("amir_adnan_037", "silver_car"), ("gade_surabhi_008", "dark_grey_car")}
ARMS = {"cfg3": None, "d": "d_soft_conf.g_none.r_frozen", "c": "c_disc_conf.g_none.r_frozen"}
RINGS = ((3, 10), (10, 20))
QS = (0.50, 0.75, 0.90, 0.95)
S_TOP = (5, 10, 20)
B_TOP = (1, 2, 5)
Y = np.array([0.2126, 0.7152, 0.0722])


def solve_dir(arm, stem):
    if arm == "cfg3":
        return MT.stored_run("cfg3", stem)
    chk = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["checks"][{"d": "final.d_long", "c": "info.c_long"}[arm]][stem]
    return MT.PS / "runs" / (ARMS[arm] + (".cap40k" if chk["it"] == 40000 else "")) / stem


def bundle(arm, stem):
    return np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz") if arm == "cfg3" else np.load(MT.PS / "bundles" / ARMS[arm] / f"{stem}.npz")


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])


def inv_q(v, q):
    v = np.sort(v)
    return v[max(int(np.ceil(q * len(v) - 1e-9)) - 1, 0)]


def nnls2(I, b, r):
    """Per-pixel NNLS of I (N, 3) on two non-negative basis colours b, r (3,): exact two-variable active set."""
    M = np.stack([b, r], 1)                                  # (3, 2)
    G = M.T @ M
    sol = I @ M @ np.linalg.inv(G).T                         # unconstrained (N, 2)
    a, be = sol[:, 0].copy(), sol[:, 1].copy()
    neg_a, neg_b = a < 0, be < 0
    a1 = np.maximum(I @ b / (b @ b), 0)                      # beta = 0
    b1 = np.maximum(I @ r / (r @ r), 0)                      # alpha = 0
    e_a = np.linalg.norm(I - a1[:, None] * b, axis=1)
    e_b = np.linalg.norm(I - b1[:, None] * r, axis=1)
    fix = neg_a | neg_b
    use_a = fix & (e_a <= e_b)
    use_b = fix & ~use_a
    a[use_a], be[use_a] = a1[use_a], 0.0
    a[use_b], be[use_b] = 0.0, b1[use_b]
    return a, be


def hsv_sat(rgb):
    mx, mn = rgb.max(-1), rgb.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-12), 0.0)


def tone(x, p):
    return np.clip(x / p, 0, 1) ** (1 / 2.2)


def main():
    import cv2
    from scipy import ndimage as ndi
    od = MT.OUT / "bright_objects"
    (od / "crops").mkdir(parents=True, exist_ok=True)
    out = {}
    cache = {}
    for stem, obj in OBJECTS:
        MT.split_guard(stem)
        if stem not in cache:
            rgb = MT.load_linear(stem)
            H, W = rgb.shape[:2]
            lI = np.log(np.maximum(rgb, 1e-6))
            b0 = bundle("cfg3", stem)
            groups = b0["group_ids"].astype(np.int64)
            masks = {k: b0[f"region/mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
            for arm in ("d", "c"):
                bb = bundle(arm, stem)
                assert np.array_equal(bb["group_ids"], groups), (stem, arm, "groups")
                assert all(np.array_equal(bb[f"region/mask/{k}"], masks[k]) for k in masks), (stem, arm, "masks")
                assert np.array_equal(bb["graph/src_step"], b0["graph/src_step"]) and np.array_equal(bb["graph/rr"], b0["graph/rr"])
            step = np.zeros((H, W), bool)
            st = b0["graph/src_step"].astype(bool)
            step[b0["graph/rr"][st], b0["graph/cc"][st]] = True
            near_step = ndi.distance_transform_edt(~step) <= 2.0
            elig = ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])
            valid = ~(masks["sky"] | masks["saturated"])
            sols = {}
            for arm in ARMS:
                d = solve_dir(arm, stem)
                z = np.load(d / f"{stem}_optimum.npz")
                sols[arm] = dict(lR=z["log_R"].astype(np.float64), lL=z["log_L"].astype(np.float64), c=z["c"].astype(np.float64), dir=str(d))
            uniq = np.unique(groups[elig])
            pI = np.percentile(rgb, 99.5)
            pR = np.percentile(np.concatenate([np.exp(sols[a]["lR"]).ravel() for a in ARMS]), 99.5)
            lit = {}
            for arm in ARMS:
                mL = sols[arm]["lL"].mean(-1)
                t = otsu(mL[valid])
                lit[arm] = np.median(sols[arm]["lL"][valid & (mL >= t)], axis=0)
            cache[stem] = dict(rgb=rgb, lI=lI, groups=groups, masks=masks, near_step=near_step, elig=elig, valid=valid,
                               sols=sols, uniq=uniq, pI=pI, pR=pR, lit=lit, H=H, W=W)
        C = cache[stem]
        rgb, lI, groups, sols = C["rgb"], C["lI"], C["groups"], C["sols"]
        H, W = C["H"], C["W"]
        pm = MT.poly_mask((H, W), [MT.GLOSS_POLYS[stem][obj]])
        others = np.zeros((H, W), bool)
        for o2, p2 in MT.GLOSS_POLYS[stem].items():
            if o2 != obj:
                others |= ndi.binary_dilation(MT.poly_mask((H, W), [p2]), iterations=5)
        dist = ndi.distance_transform_edt(~pm)
        objpx = pm & C["valid"]
        rec = dict(stem=stem, object=obj, control=(stem, obj) in CONTROLS, px=int(pm.sum()), px_valid=int(objpx.sum()),
                   solves={a: sols[a]["dir"] for a in ARMS})
        # ---- 1. faithfulness
        F = {}
        for lo, hi in RINGS:
            ring = (dist >= lo) & (dist <= hi) & ~C["near_step"] & ~others & C["valid"] & ~pm
            e = dict(ring_px=int(ring.sum()))
            for arm in ARMS:
                q = {}
                for nm, arr in (("I", lI), ("R", sols[arm]["lR"]), ("L", sols[arm]["lL"])):
                    q[f"d{nm}"] = (np.median(arr[objpx], axis=0) - np.median(arr[ring], axis=0)).tolist() if ring.any() else [np.nan] * 3
                q["L_obj_minus_lit"] = (np.median(sols[arm]["lL"][objpx], axis=0) - C["lit"][arm]).tolist()
                e[arm] = q
            F[f"{lo}-{hi}"] = e
        rec["faithfulness"] = F
        # ---- 2. display
        ring_d = (dist >= 3) & (dist <= 10) & ~C["near_step"] & ~others & C["valid"] & ~pm
        Dd = dict(mapping="input / p99.5(input); R / p99.5(exp log R pooled over cfg3, d, c); clip [0,1]; gamma 1/2.2; R not shared with input",
                  p_input=C["pI"], p_R=C["pR"])
        panels = {"I": rgb / C["pI"]}
        for arm in ARMS:
            panels[f"R_{arm}"] = np.exp(sols[arm]["lR"]) / C["pR"]
        for k, v in panels.items():
            vo = v[objpx]
            disp_lum = (np.clip(v, 0, 1) ** (1 / 2.2)) @ Y
            Dd[k] = dict(clip_any=float((vo >= 1).any(1).mean()), clip_all=float((vo >= 1).all(1).mean()),
                         disp_lum_obj=float(np.median(disp_lum[objpx])), disp_lum_ring=float(np.median(disp_lum[ring_d])))
        # the A1 / A3 / A4 crop sheets' mapping (mt_common.tone): input / its 99th percentile (all pixels and channels);
        # each R panel / the 99th percentile of its own exp(log R) over eligible pixels; clip [0, 1]; gamma 1/2.2
        crops_map = {"I": rgb / np.percentile(rgb, 99)}
        for arm in ARMS:
            eR = np.exp(sols[arm]["lR"])
            crops_map[f"R_{arm}"] = eR / np.percentile(eR[C["elig"]], 99)
        Dd["crop_sheets"] = {k: dict(clip_any=float((v[objpx] >= 1).any(1).mean()),
                                     disp_lum_obj=float(np.median(((np.clip(v, 0, 1) ** (1 / 2.2)) @ Y)[objpx])),
                                     disp_lum_ring=float(np.median(((np.clip(v, 0, 1) ** (1 / 2.2)) @ Y)[ring_d])))
                             for k, v in crops_map.items()}
        rec["display"] = Dd
        # ---- 3. regions
        cnt = np.bincount(groups[pm], minlength=int(groups.max()) + 1)
        regs = [int(g) for g in np.flatnonzero(cnt >= 50)]
        area = np.bincount(groups.ravel(), minlength=int(groups.max()) + 1)
        chroma = lI - lI.mean(-1, keepdims=True)
        bright = lI.mean(-1)
        main = max(regs, key=lambda g: cnt[g])
        cm = np.median(chroma[pm & (groups == main) & C["valid"]], axis=0)
        bm = np.median(bright[pm & (groups == main) & C["valid"]])
        R3 = []
        for g in sorted(regs, key=lambda g: -cnt[g]):
            m = pm & (groups == g) & C["valid"]
            if not m.any():
                continue
            cg = np.median(chroma[m], axis=0)
            bg = np.median(bright[m])
            e = dict(region=g, px_in_object=int(cnt[g]), share_of_object=float(cnt[g] / pm.sum()), share_of_region_inside=float(cnt[g] / area[g]),
                     chroma_dist_from_main=float(np.linalg.norm(cg - cm)), towards_neutral=float(np.linalg.norm(cg) - np.linalg.norm(cm)),
                     brightness_minus_main=float(bg - bm), main=(g == main))
            e["reflection_like"] = bool(g != main and e["towards_neutral"] < 0 and e["brightness_minus_main"] > 0)
            idx = np.searchsorted(C["uniq"], g)
            has = idx < len(C["uniq"]) and C["uniq"][idx] == g
            e["anchor"] = {a: (sols[a]["c"][idx].tolist() if has else None) for a in ARMS}
            # ---- 4. per-channel anchors on the region's eligible pixels
            me = (groups == g) & C["elig"]
            e["per_channel_anchor"] = {}
            if me.sum() >= 20:
                for arm in ARMS:
                    v = sols[arm]["lR"][me]
                    lum = np.exp(v) @ Y
                    order = np.argsort(lum)
                    n = len(v)
                    e["per_channel_anchor"][arm] = {}
                    for q in QS:
                        Aq = np.array([inv_q(v[:, k], q) for k in range(3)])
                        lo_i, hi_i = int(np.floor((q - 0.01) * n)), int(np.ceil((q + 0.01) * n))
                        sel = order[max(lo_i, 0):max(min(hi_i, n), max(lo_i, 0) + 1)]
                        Pq = v[sel].mean(0)
                        e["per_channel_anchor"][arm][str(q)] = dict(
                            brightness_diff=float(Aq.mean() - Pq.mean()),
                            saturation_diff=float(np.linalg.norm(Aq - Aq.mean()) - np.linalg.norm(Pq - Pq.mean())), A=Aq.tolist(), P=Pq.tolist())
            R3.append(e)
        rec["regions"] = R3
        # ---- 5. reflection share
        I = rgb[objpx]
        lum = I @ Y
        litm = lum >= np.median(lum)
        sat = hsv_sat(I)
        R5 = {}
        for s in S_TOP:
            ls = np.flatnonzero(litm)
            top_s = ls[np.argsort(sat[ls])[::-1][:max(1, int(round(len(ls) * s / 100)))]]
            body = I[top_s].mean(0)
            body /= np.linalg.norm(body)
            for b in B_TOP:
                top_b = np.argsort(lum)[::-1][:max(1, int(round(len(lum) * b / 100)))]
                refl = I[top_b].mean(0)
                refl /= np.linalg.norm(refl)
                al, be = nnls2(I, body, refl)
                refl_part = be[:, None] * refl[None, :]
                frac = np.maximum(I - refl_part, 1e-6 * np.maximum(I, 1e-12)) / np.maximum(I, 1e-12)
                body_part = al[:, None] * body[None, :]
                cell = dict(body=body.tolist(), refl=refl.tolist(),
                            angle_deg=float(np.degrees(np.arccos(np.clip(body @ refl, -1, 1)))),
                            fit_rel_residual=float(np.linalg.norm(I - body_part - refl_part) / np.linalg.norm(I)),
                            px_mostly_reflection=float(((refl_part @ Y) >= 0.95 * ((body_part + refl_part) @ Y + 1e-12)).mean()))
                cell["ill_posed"] = bool(cell["angle_deg"] < 10)
                for arm in ARMS:
                    L = np.exp(sols[arm]["lL"][objpx])
                    R = np.exp(sols[arm]["lR"][objpx])
                    cell[arm] = dict(share=float(((refl_part / L) @ Y).sum() / (R @ Y).sum()),
                                     darkening_linear=float(np.log(max(1e-12, 1 - ((refl_part / L) @ Y).sum() / (R @ Y).sum()))),
                                     darkening=float(np.median((sols[arm]["lR"][objpx] + np.log(frac)).mean(-1)) - np.median(sols[arm]["lR"][objpx].mean(-1))))
                R5[f"s{s}_b{b}"] = cell
        rec["reflection"] = R5
        out[f"{stem}/{obj}"] = rec
        # crops: I and the three R panels with the page's mapping, polygon outline in magenta
        xs, ys = [p[0] for p in MT.GLOSS_POLYS[stem][obj]], [p[1] for p in MT.GLOSS_POLYS[stem][obj]]
        crop = (slice(max(min(ys) - 30, 0), min(max(ys) + 31, H)), slice(max(min(xs) - 30, 0), min(max(xs) + 31, W)))
        outl = MT.crack(pm.astype(np.int32)) & pm
        tiles = []
        for k in ("I", "R_cfg3", "R_d", "R_c"):
            t = (tone(panels[k], 1.0) * 255 + 0.5).astype(np.uint8)
            t = np.ascontiguousarray(t[..., ::-1])
            t[outl] = (255, 0, 255)
            t = np.ascontiguousarray(t[crop])
            cv2.putText(t, k, (3, 12), 0, 0.4, (255, 255, 255), 1)
            tiles += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
        img = np.concatenate(tiles[:-1], 1)
        cv2.imwrite(str(od / "crops" / f"{stem}_{obj}_I_R.png"), cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        print(stem, obj, "done", flush=True)
    (od / "bright.json").write_text(json.dumps(out, indent=1, default=float))
    write_md(out, od)


def f3(v, nd=2):
    return " ".join(f"{x:+.{nd}f}" for x in v)


def write_md(out, od):
    md = ["# Bright objects in R: read-only diagnosis (val; information only; no solves)", ""]
    md += ["## 1. Faithfulness: median log contrast object − ring (r g b), and object log L − the image's lit level", ""]
    for ring in ("3-10", "10-20"):
        md += [f"Ring {ring} px", "", "| object | arm | ring px | ΔI | ΔR | ΔL | L − lit |", "|---|---|---|---|---|---|---|"]
        for k, r in out.items():
            e = r["faithfulness"][ring]
            for a in ARMS:
                q = e[a]
                md.append(f"| {k}{' (control)' if r['control'] else ''} | {a} | {e['ring_px']} | {f3(q['dI'])} | {f3(q['dR'])} | {f3(q['dL'])} | {f3(q['L_obj_minus_lit'])} |")
        md.append("")
    md += ["## 2. Display (the val page's mapping)", "", "| object | panel | divisor | clipped any / all | displayed lum object / ring |", "|---|---|---|---|---|"]
    for k, r in out.items():
        D = r["display"]
        for p in ("I", "R_cfg3", "R_d", "R_c"):
            div = D["p_input"] if p == "I" else D["p_R"]
            md.append(f"| {k} | {p} | {div:.4g} | {D[p]['clip_any']:.3f} / {D[p]['clip_all']:.3f} | {D[p]['disp_lum_obj']:.3f} / {D[p]['disp_lum_ring']:.3f} |")
    md += ["", "Crop sheets of A1 / A3 / A4 (each panel / its own 99th percentile; R over eligible pixels): clipped any; displayed lum object / ring", "",
           "| object | I | R_cfg3 | R_d | R_c |", "|---|---|---|---|---|"]
    for k, r in out.items():
        cs = r["display"]["crop_sheets"]
        md.append(f"| {k} | " + " | ".join(f"{cs[p]['clip_any']:.3f}; {cs[p]['disp_lum_obj']:.3f} / {cs[p]['disp_lum_ring']:.3f}" for p in ("I", "R_cfg3", "R_d", "R_c")) + " |")
    md += ["", "## 3. Regions covering each object (≥ 50 px inside)", "",
           "| object | region | px in obj | share of obj | share of region inside | chroma dist from main | towards neutral | brightness − main | reflection-like | anchor cfg3 (r g b) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in out.items():
        for e in r["regions"]:
            an = e["anchor"]["cfg3"]
            md.append(f"| {k} | {e['region']}{' (main)' if e['main'] else ''} | {e['px_in_object']} | {e['share_of_object']:.2f} | {e['share_of_region_inside']:.2f} | "
                      f"{e['chroma_dist_from_main']:.2f} | {e['towards_neutral']:+.2f} | {e['brightness_minus_main']:+.2f} | {'YES' if e['reflection_like'] else ''} | "
                      f"{' '.join(f'{x:.2f}' for x in an) if an else '-'} |")
    md += ["", "## 4. Per-channel anchor vs the colour at the q-th luminance rank (cfg3; brightness diff / saturation diff)", "",
           "| object | region | q 0.50 | q 0.75 | q 0.90 | q 0.95 |", "|---|---|---|---|---|---|"]
    for k, r in out.items():
        for e in r["regions"]:
            pa = e["per_channel_anchor"].get("cfg3")
            if pa:
                md.append(f"| {k} | {e['region']} | " + " | ".join(f"{pa[str(q)]['brightness_diff']:+.2f} / {pa[str(q)]['saturation_diff']:+.2f}" for q in QS) + " |")
    md += ["", "## 5. Reflection share of linear R and darkening without it (cfg3 / d / c), per grid cell", "",
           "| object | cell | angle (deg) | share cfg3 / d / c | median darkening cfg3 / d / c | linear darkening cfg3 | px mostly reflection | fit residual |",
           "|---|---|---|---|---|---|---|---|"]
    for k, r in out.items():
        for cell, c in r["reflection"].items():
            md.append(f"| {k} | {cell} | {c['angle_deg']:.1f}{' ILL-POSED' if c['ill_posed'] else ''} | {c['cfg3']['share']:.2f} / {c['d']['share']:.2f} / {c['c']['share']:.2f} | "
                      f"{c['cfg3']['darkening']:+.2f} / {c['d']['darkening']:+.2f} / {c['c']['darkening']:+.2f} | {c['cfg3']['darkening_linear']:+.2f} | "
                      f"{c['px_mostly_reflection']:.2f} | {c['fit_rel_residual']:.2f} |")
    (od / "bright.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
