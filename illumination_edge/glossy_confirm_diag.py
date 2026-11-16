#!/usr/bin/env python3
"""Glossy confirmation run: post-hoc H35-SB bound diagnostic for chosen pairs (descriptive; no re-scoring; frozen
labels, strata and arm outputs are only read).

    illumination_edge/run.sh glossy_confirm_diag.py --image acharya_mrudula_048 --t T1 T2 ...   # -> outputs/glossy_confirm_eval/diag_<image>/index.html

Per pair, on the H29 base (the frozen H35-SB code path, replicated and asserted equal to the frozen release):
  blockers        H29 + H35-SB material pixels within 2 px of the raw step pixels within 1 px of the segment (as the
                  first-failing diagnostic); their H35-SB surfaces (geom region x lit-side chroma cluster)
  surface mask    the surface's candidate pixels (H29 material within 2 px of the raw step)
  bound           S_max = 5th percentile, over the surface's candidate pixels, of 0.95 min(A, B) (smallest channel);
                  bound-setting pixels = the candidates with 0.95 min(A, B) <= S_max (the darkest 5 %); their darker
                  side's linear RGB (the side that sets min(A, B))
  fitted S        H35-SB's grid choice (40 steps up to S_max) and D at the blockers
  S needed        per blocker, the smallest neutral S (200 steps up to its own validity 0.95 min(A, B)) with D(S) < 2
                  and the direction cosine >= 0.5 (H35-SB's other release tests), vs the bound
  chromaticity    A / B patch medians (export CSV: log RGB), dp = A - B, the local ISD direction (the ISD map at the
                  segment midpoint, unit), angle(dp, n) and |dp_perp|; the CSV's own QC angle for reference
Crops: the pair window with blockers (orange), the surface's candidates (cyan) and bound-setting pixels (red); a full
image overview with the surface's candidates, its bound-setting pixels and the geom region outline (yellow); close crops
around the bound-setting pixel clusters (x4), plain and marked.
"""

import argparse
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import glossy_confirm_score as GCS


def b64(rgb, q=88):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--t", nargs="+", required=True)
    a = ap.parse_args()
    import glossy_h35sb as GH
    import major_edges as MJ
    import make_benchmark as MB
    import m_confusion as MC
    import walkthrough_h35 as WH
    GCS.check_frozen_labels()
    s = a.image
    import csv
    rows = {r["t"]: r for r in csv.DictReader(open(GCS.HERE / json.loads((GCS.FROZ / "frozen.json").read_text())["csv"]))}
    img = C.load_rgb(GCS.GLOSSY / f"{s}.tif")
    tone = C.tone(img)
    H, W = img.shape[:2]
    isd = cv2.imread(str(GCS.ISD / f"{s}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    raw = np.load(GCS.DET / "step_raw" / f"{s}.npz")["illum"].astype(bool)
    gw = np.load(GCS.GEOM / f"{s}.npz")["w"].astype(np.float32)
    Z = np.load(GCS.RUN / "arms" / f"{s}.npz")
    m29, m35 = Z["mat_h29"].astype(bool), Z["mat_h29_h35sb"].astype(bool)
    regions = MB.geom_regions(gw)
    cand = m29 & (C.dist_to(raw) <= GH.PARAMS["candidates_px"])
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, reg = WH.surfaces(P, regions, rr, cc)
    rel = GH.release_sb(P, surf)
    assert np.array_equal(WH.released_material(m29, rr, cc, rel), m35), "replica differs from the frozen arm"
    index = -np.ones((H, W), np.int64)
    index[rr, cc] = np.arange(len(rr))
    pmin = P["pmax"].min(1)
    u_isd = isd.astype(np.float64)
    u_isd /= np.maximum(np.linalg.norm(u_isd, axis=-1, keepdims=True), 1e-12)
    out_dir = C.OUT / "glossy_confirm_eval" / f"diag_{s}"
    out_dir.mkdir(parents=True, exist_ok=True)
    Hh = ["<!doctype html><html><meta charset='utf-8'><title>H35-SB bound diagnostic</title><style>body{font:13px system-ui;background:#111;color:#ddd;margin:16px}"
          "img{image-rendering:pixelated;margin:3px;vertical-align:top}table{border-collapse:collapse}td,th{border:1px solid #444;padding:3px 6px}"
          ".ph{color:#ffb000}</style><h1>H35-SB bound diagnostic, " + s + " <span class='ph'>(post hoc, descriptive)</span></h1>"
          "<p>Pair window: blockers orange, the surface's candidate pixels cyan, bound-setting pixels red; A green / B magenta. Overview: candidates cyan, "
          "bound-setting red circles, geom region outline yellow. Close crops: plain | marked.</p>"]
    report = {}
    for t in a.t:
        q = rows[t]
        R = MC.seg_hits(q, raw)
        near = np.zeros((H, W), bool)
        if len(R):
            near[R[:, 0], R[:, 1]] = True
        blk = m35 & (C.dist_to(near) <= 2) if len(R) else np.zeros((H, W), bool)
        bidx = index[blk]
        bidx = bidx[bidx >= 0]
        sids, cnt = np.unique(surf[bidx], return_counts=True) if len(bidx) else (np.array([], int), np.array([], int))
        # chromaticity
        la = np.array([float(q[f"a_log{c}"]) for c in "RGB"])
        lb = np.array([float(q[f"b_log{c}"]) for c in "RGB"])
        dp = la - lb
        mr, mc = int(round((float(q["a_row"]) + float(q["b_row"])) / 2)), int(round((float(q["a_col"]) + float(q["b_col"])) / 2))
        n = u_isd[mr, mc]
        dpar = float(dp @ n)
        perp = float(np.linalg.norm(dp - dpar * n))
        ang = float(np.degrees(np.arccos(np.clip(abs(dpar) / max(np.linalg.norm(dp), 1e-12), -1, 1))))
        chrom = dict(A_lin=np.exp(la).round(0).tolist(), B_lin=np.exp(lb).round(0).tolist(), A_rgb_share=(np.exp(la) / np.exp(la).sum()).round(3).tolist(),
                     B_rgb_share=(np.exp(lb) / np.exp(lb).sum()).round(3).tolist(), dp=dp.round(4).tolist(), isd_n=n.round(4).tolist(),
                     angle_dp_isd_deg=round(ang, 2), dperp=round(perp, 4), dpar=round(dpar, 4), csv_angle_deg=float(q["angle_deg"]), csv_dperp=float(q["dperp"]))
        R_ = dict(type=q["type"], n_raw_near_segment=int(len(R)), n_blockers=int(blk.sum()), chroma=chrom, surfaces=[])
        Hh.append(f"<h2>t = {t} ({q['type']} pair)</h2><p>A {chrom['A_lin']} (RGB share {chrom['A_rgb_share']}), B {chrom['B_lin']} (share {chrom['B_rgb_share']}); "
                  f"dp = A − B = {chrom['dp']}; local ISD n = {chrom['isd_n']}; angle(dp, n) {chrom['angle_dp_isd_deg']}°, |dp⊥| {chrom['dperp']} "
                  f"(export QC: {chrom['csv_angle_deg']:.2f}°, {chrom['csv_dperp']:.4f}). Raw step pixels near the segment: {len(R)}; blocking material pixels: {int(blk.sum())}.</p>")
        for sid, ncnt in sorted(zip(sids.tolist(), cnt.tolist()), key=lambda x: -x[1]):
            idx = np.flatnonzero(surf == sid)
            g = int(reg[idx[0]])
            smax = float(np.percentile(pmin[idx], GH.PARAMS["bound_pct"]))
            Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
            D = WH.D_of(P, idx, np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3)))
            k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
            bset = idx[pmin[idx] <= smax]
            # darker side of the bound-setting pixels
            A_, B_ = P["A"][bset], P["B"][bset]
            dark = np.where((np.log(A_).mean(1) < np.log(B_).mean(1))[:, None], A_, B_)
            share = dark / dark.sum(1, keepdims=True)
            # S needed at the blockers of this surface
            bl = bidx[surf[bidx] == sid]
            need = []
            for i in bl:
                grid = pmin[i] * np.arange(1, 201) / 200
                Dg = WH.D_of(P, np.array([i]), np.repeat(grid[:, None], 3, 1)[None])[0]
                ok = Dg < WH.TAU
                if ok.any():
                    js = np.flatnonzero(ok)
                    cos = np.array([WH._cos_rows(P, np.array([i]), np.full((1, 3), grid[j]))[0] for j in js])
                    js = js[cos >= WH.COS]
                need.append(float(grid[js[0]]) if ok.any() and len(js) else float("nan"))
            need = np.array(need)
            Dfit = D[np.searchsorted(idx, bl), k] if len(bl) else np.array([])
            E = dict(surface=int(sid), geom_region=g, n_candidates=int(len(idx)), n_blockers=int(ncnt), bound=round(smax, 1), fitted_S=round(float(Sk[k]), 1),
                     fitted_at_bound=bool(k == WH.NS - 1), D_at_fitted_S_blockers=np.round(Dfit, 2).tolist(),
                     S_needed_blockers=[None if not np.isfinite(x) else round(x, 1) for x in need],
                     S_needed_over_bound=[None if not np.isfinite(x) else round(x / max(smax, 1e-9), 2) for x in need],
                     n_bound_setting=int(len(bset)), bound_setting_dark_side_rgb_median=np.median(dark, 0).round(0).tolist(),
                     bound_setting_dark_side_share_median=np.median(share, 0).round(3).tolist(),
                     bound_setting_red_share_gt_0_5=int((share[:, 0] > 0.5).sum()), bound_setting_bbox=[int(rr[bset].min()), int(rr[bset].max()), int(cc[bset].min()), int(cc[bset].max())])
            R_["surfaces"].append(E)
            # crops: pair window
            S0 = int(max(96, np.hypot(float(q["a_row"]) - float(q["b_row"]), float(q["a_col"]) - float(q["b_col"])) + 40))
            r0, c0 = int(np.clip(mr - S0 // 2, 0, H - S0)), int(np.clip(mc - S0 // 2, 0, W - S0))
            win = tone[r0:r0 + S0, c0:c0 + S0].copy()
            sm = np.zeros((H, W), bool)
            sm[rr[idx], cc[idx]] = True
            bs = np.zeros((H, W), bool)
            bs[rr[bset], cc[bset]] = True
            mk = win.copy()
            mk[sm[r0:r0 + S0, c0:c0 + S0]] = (0, 220, 255)
            mk[blk[r0:r0 + S0, c0:c0 + S0]] = (255, 140, 0)
            mk[bs[r0:r0 + S0, c0:c0 + S0]] = (255, 0, 0)
            f = 3
            big = lambda x: cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
            p1, p2 = big(win), big(mk)
            for e, col in (("a", (80, 255, 80)), ("b", (255, 80, 255))):
                h = float(q.get(f"half_{e}") or q["half"])
                y, x = float(q[f"{e}_row"]) - r0, float(q[f"{e}_col"]) - c0
                for pp in (p1, p2):
                    cv2.rectangle(pp, (int((x - h) * f), int((y - h) * f)), (int((x + h + 1) * f), int((y + h + 1) * f)), col, 1)
            # overview
            sc = 640 / W
            ov = cv2.resize(tone, (640, int(round(H * sc))), interpolation=cv2.INTER_AREA).copy()
            regm = (regions == g).astype(np.uint8)
            cs, _ = cv2.findContours(cv2.resize(regm, (640, ov.shape[0]), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, (255, 230, 0), 1)
            for y, x in zip(rr[idx], cc[idx]):
                cv2.circle(ov, (int(x * sc), int(y * sc)), 1, (0, 220, 255), -1)
            for y, x in zip(rr[bset], cc[bset]):
                cv2.circle(ov, (int(x * sc), int(y * sc)), 4, (255, 0, 0), 1)
            cv2.rectangle(ov, (int(c0 * sc), int(r0 * sc)), (int((c0 + S0) * sc), int((r0 + S0) * sc)), (255, 255, 255), 1)
            # close crops of bound-setting clusters
            lab, nl = ndi.label(cv2.dilate(bs.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            close = []
            sizes = sorted([(int((bs & (lab == j)).sum()), j) for j in range(1, nl + 1)], reverse=True)[:6]
            for npx, j in sizes:
                ys, xs = np.nonzero(bs & (lab == j))
                cy, cx = int(ys.mean()), int(xs.mean())
                Sc = 48
                a0, b0 = int(np.clip(cy - Sc // 2, 0, H - Sc)), int(np.clip(cx - Sc // 2, 0, W - Sc))
                pl = tone[a0:a0 + Sc, b0:b0 + Sc].copy()
                mm = pl.copy()
                mm[bs[a0:a0 + Sc, b0:b0 + Sc]] = (255, 0, 0)
                close.append((npx, cy, cx, b64(cv2.resize(pl, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)), b64(cv2.resize(mm, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))))
            need_f = need[np.isfinite(need)]
            Hh.append(f"<h3>surface {sid} (geom region {g}): {len(idx)} candidates, {ncnt} of the pair's blockers</h3>"
                      f"<p>bound S_max = {smax:.1f}; fitted S = {Sk[k]:.1f}{' (at the bound)' if k == WH.NS - 1 else ''}; D at the fitted S on the blockers: {E['D_at_fitted_S_blockers']}; "
                      f"S needed (D &lt; 2 and cos ≥ 0.5) at the blockers: {E['S_needed_blockers']} = {E['S_needed_over_bound']} × bound"
                      f"{'' if len(need_f) == len(need) else ' (None = no S within the pixel validity passes)'}.<br>"
                      f"Bound-setting pixels: {len(bset)} (darkest 5 %), darker-side RGB median {E['bound_setting_dark_side_rgb_median']}, "
                      f"share median {E['bound_setting_dark_side_share_median']} (R share &gt; 0.5 in {E['bound_setting_red_share_gt_0_5']} of {len(bset)}).</p>"
                      f"<img src='{b64(p1)}'><img src='{b64(p2)}'><img src='{b64(ov)}' width='640'><br>"
                      + "".join(f"<span style='display:inline-block;margin:4px'><img src='{c[3]}'><img src='{c[4]}'><br>bound-setting cluster: {c[0]} px at row {c[1]}, col {c[2]}</span>" for c in close))
        report[t] = R_
    (out_dir / "index.html").write_text("\n".join(Hh))
    (out_dir / "diag.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("page:", out_dir / "index.html")


if __name__ == "__main__":
    main()
