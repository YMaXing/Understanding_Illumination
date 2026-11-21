#!/usr/bin/env python3
"""Trace one m pair through the material detector (owner request; per-pair output allowed for this pair only).

    illumination_edge/run.sh diagnostics/diag_076.py trace      # items 1, 2, 6 + crops -> outputs/diag_076/
    illumination_edge/run.sh diagnostics/diag_076_indep.py IMG ISD outputs/diag_076/pixels.json outputs/diag_076/indep.json
    illumination_edge/run.sh diagnostics/diag_076.py compare    # items 3-5 vs the detector -> outputs/diag_076/result.json

Pair: taiwei_cui_076, t = 1794166675999 (dev v2, type m). Read-only: detector and frozen code are imported, never edited.
Detector arrays come from study1/material_u1 (bit-exact copies of the frozen functions at alpha 0.06) and the stored
working-default output outputs/dperp/default/taiwei_cui_076.npz (frozen runner, Phase 0 parity).
Boundary trace: as m_confusion.seg_profile (the located-boundary rule the descriptors use): on lines parallel to the pair at
offsets s = -10..10 px along the boundary, the in-plane (ISD-perpendicular) log-RGB profile is smoothed (sigma 1 px) and
the boundary is its maximum gradient within +-6 px of the crossing.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "study1"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

import common as C  # noqa: E402

STEM, T = "taiwei_cui_076", "1794166675999"
OUT = C.OUT / "diag_076"
LO, MIN_LEN, H29_SKIP, SNAP = 2.0, 10, 8.0, 3


def cfg():
    import walkthrough as W
    c = W.set_config("dev")
    q = [q for q in c["pairs"] if str(q["t"]) == T][0]
    d = [r for r in json.loads((C.OUT / "walkthrough" / "desc_dev.json").read_text())["recs"] if str(r["t"]) == T][0]
    return c, q, d


def bil(F, r, c):
    return float(ndi.map_coordinates(F, [[r], [c]], order=1, mode="nearest")[0])


def cmd_trace(a):
    import material_u1 as MU
    import walkthrough as W
    OUT.mkdir(parents=True, exist_ok=True)
    c, q, d = cfg()
    img = C.load_rgb(c["img"][STEM])
    isd_file = cv2.imread(str(c["isd"][STEM]), cv2.IMREAD_UNCHANGED)
    isd_u = C.unit(isd_file.astype(np.float64))
    H, Wd = img.shape[:2]
    p = np.log(np.maximum(img.astype(np.float64), 1.0))
    raw = np.load(c["raw"] / f"{STEM}.npz")["illum"].astype(bool)
    dflt = np.load(C.OUT / "dperp" / "default" / f"{STEM}.npz")
    a_ = np.array([float(q["a_row"]), float(q["a_col"])])
    b_ = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b_ - a_))
    u = (b_ - a_) / L
    v = np.array([u[1], -u[0]])                                   # along the boundary (perpendicular to the pair)
    ep = float(d["edge_pos"])
    X = a_ + ep * u
    # ---- 1. locate
    zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
    rt = np.sort(zt[raw[zr, zc]])
    raw_groups = [float(np.mean(g)) for g in np.split(rt, np.flatnonzero(np.diff(rt) > 2) + 1)] if len(rt) else []
    import importance as IM
    _, te, _ = IM.pair_s(IM.smooth(IM.lum(img), 4.0), q, 4.0)
    dm_edt = C.dist_to(dflt["material"].astype(bool))
    d29_edt = C.dist_to(dflt["material_h29"].astype(bool))
    # boundary trace (seg_profile rule on parallel lines)
    trace = []
    ts = np.arange(ep - 6, ep + 6 + 1e-9, 0.5)
    for s in range(-10, 11):
        pts = a_[None] + ts[:, None] * u[None] + s * v[None]
        n = C.unit(np.array([bil(isd_file.astype(np.float64)[..., k], *X + s * v) for k in range(3)]))
        prof = np.stack([ndi.map_coordinates(p[..., k], [pts[:, 0], pts[:, 1]], order=1, mode="nearest") for k in range(3)], 1)
        perp = prof - (prof @ n)[:, None] * n
        gp = np.linalg.norm(np.gradient(ndi.gaussian_filter1d(perp, 2.0, axis=0), axis=0), axis=1)
        j = int(np.argmax(gp))
        trace.append(dict(s=s, t=float(ts[j]), point=(a_ + ts[j] * u + s * v).tolist(), in_plane_grad=float(gp[j] / 0.5)))
    P_ = np.array([t_["point"] for t_ in trace])
    for i, t_ in enumerate(trace):                                 # local boundary normal from +-3 neighbours (PCA)
        nb = P_[max(0, i - 3): i + 4]
        w_, V = np.linalg.eigh(np.cov((nb - nb.mean(0)).T))
        tang = V[:, -1]
        nrm = np.array([-tang[1], tang[0]])                       # (row, col)
        t_["normal_deg"] = float(np.degrees(np.arctan2(nrm[0], nrm[1])) % 180)   # angle in (x = col, y = row), mod 180
        t_["pixel"] = [int(round(t_["point"][0])), int(round(t_["point"][1]))]
    X_px = trace[10]["pixel"]
    locate = dict(pair=dict(a=a_.tolist(), b=b_.tolist(), length=L, direction_rowcol=u.tolist()),
                  crossing_edge_pos=ep, crossing_point=X.tolist(), crossing_pixel=X_px, boundary_t_at_s0=trace[10]["t"],
                  s4_edge_te=float(te), offset_te_minus_edgepos=float(te - ep),
                  raw_step_crossings_t=raw_groups, offsets_raw_minus_edgepos=[g - ep for g in raw_groups],
                  dist_crossing_to_final_material=float(dm_edt[tuple(X_px)]), dist_crossing_to_h29_material=float(d29_edt[tuple(X_px)]),
                  descriptor=dict(fine_D=d["fine_D"], coarse_D=d["coarse_D"], D_pair=d["D_pair"], class_=d["class"], flags=d["flags"],
                                  boundary_from=d["boundary_from"], mat_offset=d["mat_offset"], harmful=d["harmful"], w4=d["w4"]))
    # ---- 2. fine pass along the boundary (detector code, alpha 0.06)
    noise = C.ME.estimate_noise(img)
    fine = MU.boundary_strength(img, isd_file, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise, keep_all=True)
    A = fine["all"]
    thetas = np.degrees(fine["thetas"])
    Dall = [np.hypot(Dm, Dt) for Dm, Dt in zip(A["Dmu"], A["Dtex"])]
    med_isd = C.unit(np.median(isd_u[np.all((img > 0) & (img < 65000), -1)], 0))
    def fine_row(s, r, cc, normal_deg):
        o = int(np.argmax([Dx[r, cc] for Dx in Dall]))
        on = int(np.argmin([abs(((th - normal_deg) + 90) % 180 - 90) for th in thetas]))
        return dict(s=s, pixel=[r, cc], boundary_normal_deg=normal_deg, best_orient_deg=float(thetas[o]),
                    orient_minus_normal_deg=float(abs(((thetas[o] - normal_deg) + 90) % 180 - 90)),
                    dmu=float(A["dmu"][o][r, cc]), dpar=float(A["dpar"][o][r, cc]), T_sum=float(A["T"][o][r, cc]),
                    texture_den=float(np.sqrt(0.03 ** 2 + A["T"][o][r, cc] / 4)), Dmu=float(A["Dmu"][o][r, cc]), Dtex=float(A["Dtex"][o][r, cc]),
                    D=float(fine["strength"][r, cc]), D_gt_2=bool(fine["strength"][r, cc] > LO),
                    at_normal_orient=dict(orient_deg=float(thetas[on]), dmu=float(A["dmu"][on][r, cc]), dpar=float(A["dpar"][on][r, cc]),
                                          T_sum=float(A["T"][on][r, cc]), D=float(Dall[on][r, cc])),
                    isd_vs_median_deg=float(np.degrees(np.arccos(np.clip(isd_u[r, cc] @ med_isd, -1, 1)))))

    # (b) trace along the raw step contour (the luma step: the physical boundary of a lightness-like pair): 8-connected
    # geodesic distance <= 10 px from the raw pixel nearest the crossing; normal = sigma-2 log-luma gradient direction
    import importance as IM2
    L2 = IM2.smooth(IM2.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    rp = np.argwhere(raw)
    seed = tuple(rp[np.argmin(np.hypot(rp[:, 0] - X[0], rp[:, 1] - X[1]))])
    dist, frontier = {seed: 0}, [seed]
    while frontier:
        nxt = []
        for (r, cc) in frontier:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, cc + dc)
                    if nb not in dist and 0 <= nb[0] < H and 0 <= nb[1] < Wd and raw[nb] and dist[(r, cc)] + 1 <= 10:
                        dist[nb] = dist[(r, cc)] + 1
                        nxt.append(nb)
        frontier = nxt
    tang0 = np.array([-gx[seed], gy[seed]])                       # (row, col) tangent = perpendicular to the gradient
    tang0 /= max(np.linalg.norm(tang0), 1e-12)
    raw_rows = []
    for (r, cc), dd in sorted(dist.items(), key=lambda kv: (np.sign((np.array(kv[0]) - seed) @ tang0) * kv[1])):
        sgn = np.sign((np.array([r, cc]) - np.array(seed)) @ tang0)
        nd = float(np.degrees(np.arctan2(gy[r, cc], gx[r, cc])) % 180)
        raw_rows.append(fine_row(int(sgn * dd), int(r), int(cc), nd))
    raw_trace = dict(seed=[int(seed[0]), int(seed[1])], seed_offset_from_crossing_px=float(np.hypot(seed[0] - X[0], seed[1] - X[1])),
                     n_pixels=len(raw_rows), rows=raw_rows)
    rows, seen = [], set()
    for t_ in trace:
        r, cc = t_["pixel"]
        if (r, cc) in seen:
            continue
        seen.add((r, cc))
        rows.append(fine_row(t_["s"], r, cc, t_["normal_deg"]))
    # ---- 6. downstream at the crossing (H29 parts; material_u1 is bit-exact with the frozen functions at alpha 0.06)
    m29, m_sm, parts = MU.material_h29(img, isd_file, return_parts=True)
    assert np.array_equal(m29, dflt["material_h29"].astype(bool)), "H29 recompute != stored default"
    S, Th = parts["fine"]["strength"], parts["fine"]["theta"]
    rr, cc_ = np.mgrid[0:H, 0:Wd].astype(np.float32)
    aN = ndi.map_coordinates(S, [rr + np.sin(Th), cc_ + np.cos(Th)], order=1, mode="nearest")
    bN = ndi.map_coordinates(S, [rr - np.sin(Th), cc_ - np.cos(Th)], order=1, mode="nearest")
    ridge = (S >= aN) & (S >= bN)
    fcand = S * ridge > LO
    support = cv2.dilate(parts["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    f16 = parts["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= H29_SKIP))
    lab, _ = ndi.label(pre, structure=np.ones((3, 3)))
    ce = parts["coarse_edges"].astype(bool)
    cer, cec = np.nonzero(ce)
    r0, c0 = X_px
    cheb = int(np.min(np.maximum(np.abs(cer - r0), np.abs(cec - c0)))) if len(cer) else None
    Sc = parts["coarse_strength"]
    near = lambda m, rad=2: m[max(r0 - rad, 0): r0 + rad + 1, max(c0 - rad, 0): c0 + rad + 1]
    trace_px = [tuple(e["pixel"]) for e in rows]
    raw_px = [tuple(e["pixel"]) for e in raw_rows]
    zsel = np.abs(zt - ep) <= 2
    zr2, zc2 = zr[zsel], zc[zsel]
    wi = dflt["w_illum"]
    il = dflt["illum"].astype(bool)
    raw_near = [(int(r), int(c)) for r, c in zip(zr, zc) if raw[r, c] and abs(zt[(zr == r) & (zc == c)][0] - ep) <= 3]
    down = dict(
        fine_ridge=dict(D_at_crossing=float(S[r0, c0]), ridge_at_crossing=bool(ridge[r0, c0]), fcand_at_crossing=bool(fcand[r0, c0]),
                        fcand_within_2px=int(near(fcand).sum()), trace_pixels_D_gt_2=int(sum(S[p_] > LO for p_ in trace_px)),
                        trace_pixels_fcand=int(sum(fcand[p_] for p_ in trace_px)), trace_len=len(trace_px),
                        max_D_on_trace=float(max(S[p_] for p_ in trace_px)),
                        raw_trace_pixels_D_gt_2=int(sum(S[p_] > LO for p_ in raw_px)), raw_trace_pixels_fcand=int(sum(fcand[p_] for p_ in raw_px)),
                        raw_trace_len=len(raw_px), max_D_on_raw_trace=float(max(S[p_] for p_ in raw_px)),
                        raw_trace_nearest_coarse_edge_chebyshev_px=int(min(np.min(np.maximum(np.abs(cer - r_), np.abs(cec - c_))) for r_, c_ in raw_px)) if len(cer) else None),
        coarse=dict(coarse_D_at_crossing=float(Sc[r0, c0]), coarse_D_max_within_3px=float(near(Sc, 3).max()),
                    nearest_coarse_edge_chebyshev_px=cheb, support_radius_px=SNAP, in_support=bool(support[r0, c0]),
                    note="H29 support = 7x7 dilation of the coarse edges (Chebyshev distance <= 3)"),
        h29_skip=dict(fine_D_float16=float(f16[r0, c0]), skip_threshold=H29_SKIP, skip_applies=bool(f16[r0, c0] >= H29_SKIP)),
        cleanup=dict(pre_within_2px=int(near(pre).sum()),
                     piece_lengths_within_2px=sorted({int((lab == k).sum()) for k in np.unique(near(lab)) if k > 0}), min_len=MIN_LEN),
        h29_material=dict(within_2px=int(near(m29).sum()), dist_crossing=float(d29_edt[r0, c0])),
        h35sb=dict(final_material_within_2px=int(near(dflt["material"].astype(bool)).sum()), dist_crossing_final=float(dm_edt[r0, c0]),
                   released_within_5px=int((near(m29, 5) & ~near(dflt["material"].astype(bool), 5)).sum())),
        subtraction=dict(raw_pixels_near_crossing=raw_near, dist_raw_to_final_material=[float(dm_edt[r, c]) for r, c in raw_near],
                         remove_radius_px=2.0, raw_kept_as_illum=[bool(il[r, c]) for r, c in raw_near]),
        soft_map=dict(w_illum_zone_min=float(wi[zr2, zc2].min()), w_illum_zone_mean=float(wi[zr2, zc2].mean()),
                      zone_pixels=int(len(zr2)), relaxed_lt_05=bool((wi[zr2, zc2] < 0.5).any())))
    res = dict(locate=locate, fine_trace=rows, fine_trace_raw=raw_trace, downstream=down, noise_detector=noise)
    (OUT / "trace.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "pixels.json").write_text(json.dumps(dict(crossing=X_px, boundary=[t_["point"] for t_ in trace], trace_pixels=[e["pixel"] for e in rows] + [e["pixel"] for e in raw_rows],
                                                  raw_boundary=[e["pixel"] for e in raw_rows])))
    # crops for the figure
    R = 28
    sl = (slice(r0 - R, r0 + R + 1), slice(c0 - R, c0 + R + 1))
    o = rows[[e["s"] for e in rows].index(0)] if 0 in [e["s"] for e in rows] else rows[0]
    oi = int(np.argmin(np.abs(thetas - o["best_orient_deg"])))
    pairs_, _ = C.ME.half_disk_kernels(4.0, 8, 1.5)
    np.savez_compressed(OUT / "crops.npz", img=img[sl], fineD=S[sl], coarseD=Sc[sl], m29=m29[sl], mat=dflt["material"][sl],
                        raw=raw[sl], illum=il[sl], w_illum=wi[sl], kL=pairs_[oi][0], kR=pairs_[oi][1], origin=np.array([r0 - R, c0 - R]),
                        crossing=np.array(X_px), seg=np.array([a_, b_]), trace=P_, raw_trace=np.array([e["pixel"] for e in raw_rows]),
                        best_orient_deg=o["best_orient_deg"])
    print(json.dumps(dict(locate=locate, downstream=down), indent=1, default=float))
    print("raw trace seed", raw_trace["seed"], "offset", raw_trace["seed_offset_from_crossing_px"], "n", raw_trace["n_pixels"])
    for e in raw_rows:
        print("RAW", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "at_normal_orient"})
    for e in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "at_normal_orient"}, "| at normal orient:",
              {k: round(v, 4) for k, v in e["at_normal_orient"].items()})


def cmd_compare(a):
    tr = json.loads((OUT / "trace.json").read_text())
    ind = json.loads((OUT / "indep.json").read_text())
    x = next(e for e in tr["fine_trace"] if e["pixel"] == ind["pixel"])
    sb = ind["standard"]["best"]
    cmpd = {}
    for k_det, k_ind in (("dmu", "dmu"), ("dpar", "dpar"), ("T_sum", "T_sum"), ("Dmu", "Dmu"), ("Dtex", "Dtex"), ("D", "D")):
        dv, iv = x[k_det], sb[k_ind]
        cmpd[k_det] = dict(detector=dv, independent=iv, abs_err=abs(dv - iv), rel_err=abs(dv - iv) / max(abs(dv), 1e-12),
                           flag=abs(dv - iv) / max(abs(dv), 1e-12) > 0.01)
    same_orient = abs(x["best_orient_deg"] - sb["theta_deg"]) < 1e-6
    res = dict(crossing_pixel=ind["pixel"], same_best_orientation=same_orient, independent_vs_detector=cmpd,
               noise_detector=tr["noise_detector"], noise_independent=ind["noise"],
               texture_support=dict(rule="each half-disk separately: radius 4 disk, pixels with |s| <= 1.5 px from the dividing line "
                                         "(through the pixel centre, along the orientation) excluded; no window spans the boundary",
                                    standard=dict(T_L=sb["T_L"], T_R=sb["T_R"], D=sb["D"]),
                                    excluding_2px_band_around_traced_boundary=dict(T_L=sb.get("T_L_ex"), T_R=sb.get("T_R_ex"), D=sb.get("D_ex"),
                                                                                  pixels_kept_L_R=[sb.get("n_keep_L"), sb.get("n_keep_R")],
                                                                                  pixels_before_L_R=[sb.get("n_L"), sb.get("n_R")],
                                                                                  boundary="raw step contour (21 px)"),
                                    guard_2px=dict(D=ind["guard2"]["best"]["D"], T_sum=ind["guard2"]["best"]["T_sum"])),
               counterfactuals={k: dict(D=ind[k]["best"]["D"], D_gt_2=ind[k]["best"]["D"] > 2, orient_deg=ind[k]["best"]["theta_deg"],
                                        dmu=ind[k]["best"].get("dmu"), dpar=ind[k]["best"].get("dpar"), T_sum=ind[k]["best"].get("T_sum"),
                                        half_disk_px=[ind[k]["best"].get("n_L"), ind[k]["best"].get("n_R")],
                                        note=("degenerate: 1-2 pixels per half-disk with the detector's guard 1.5" if k == "cf_radius2" else
                                              "supplementary, two changes (radius x0.5 and guard x0.5)" if k == "cf_radius2_guard075" else None))
                                for k in ("cf_T0", "cf_alpha0", "cf_radius2", "cf_radius8", "cf_radius2_guard075")},
               trace_independent_vs_detector=[dict(pixel=e["pixel"], D_det=t_["D"], D_ind=e["D"], rel_err=abs(t_["D"] - e["D"]) / max(t_["D"], 1e-12))
                                              for e, t_ in zip(ind["trace"], tr["fine_trace"] + tr["fine_trace_raw"]["rows"])])
    (OUT / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    {"trace": cmd_trace, "compare": cmd_compare}[sys.argv[1]](None)
