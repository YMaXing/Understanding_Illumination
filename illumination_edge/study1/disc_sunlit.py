#!/usr/bin/env python3
"""Part F: sunlit-side evidence (DISCOVERY, NOT ADOPTION-ELIGIBLE; read-only, no detector change).

    illumination_edge/run.sh study1/disc_sunlit.py pairs [--workers 8]   # -> outputs/study1/discovery/sunlit.csv, sunlit_images.json
    illumination_edge/run.sh study1/disc_sunlit.py report                # -> partF.md, partF.json

All 46 images, frozen labels; populations, weights and bootstrap in study1/disc_eval.py. Definitions (mine unless
pre-listed by the owner; flagged in the report):

(a) Junction test
  contours         the working default's illumination mask (outputs/dperp/default), split into orientation-coherent
                   segments: 8-neighbours linked when their tangents (perpendicular to the sigma-2 log-luma gradient)
                   differ by < 20 deg
  segment stats    per pixel, along the gradient normal n: Delta = Lc(+8 n) - Lc(-8 n) (sigma-4 log channels, the s(4)
                   scale and offsets), s = L4(+8 n) - L4(-8 n); u = the per-pixel ISD. theta = atan2(median d_perp,
                   median |d_par|); |s(4)| = median s; material share = share of pixels within 2 px of the default's
                   material mask
  confident shadow (owner) theta <= 2 deg, length (pixels) >= 64, |s(4)| >= 0.5, not material (material share < 0.5)
  relaxing contour pairs with wrel = 1 only: the relaxed zone pixels (validation.band at edge_pos, w_illum < 0.5),
                   their nearest illumination pixels (seeds), the 8-connected illumination components holding them,
                   restricted to <= 60 px from the crossing (a + edge_pos u); confident segments other than the seeds'
                   own segments (dilated 1 px) are removed from it
  X-junction       confident-shadow pixels within 2.5 px of the relaxing contour, clustered within 6 px. At each: the
                   shadow tangent (PCA of its segment's pixels within 12 px) and the candidate tangent (PCA of the relaxing
                   contour's pixels within 12 px), >= 6 px each, crossing angle >= 45 deg; both lines must continue on
                   both sides of the other (>= 2 pixels beyond 3 px on each side)
  quadrants        pixels 5-15 px from the junction, >= 3 px from both lines, not within 1 px of any default
                   illumination or material pixel, unsaturated; >= 8 per quadrant; mean log RGB. Lit = the side of the
                   shadow line with the higher mean log luma
  (i)  (owner)     four distinct levels: all six pairwise |Delta| > 0.363 (the flat-surface |Delta| p90)
  (ii) (owner)     r = |Delta_lit - Delta_shadow| / |Delta|, Delta = candidate side + minus side - (log RGB), |Delta| =
                   the norm of the mean of the two; pass r <= 0.25. A pair passes if any junction passes.
(b) Log-texture contrast (all pairs)
  crossing a + te u; normal from the L4 gradient. Per side: disk of radius 6 centred 14 px from the crossing (8-20 px
  beyond it); high-pass log luma HP = L - G_2(L) (L unsmoothed, mean log channel); robust sd = 1.4826 MAD(HP);
  r_tex = sd(darker side) / sd(brighter side). Sensitivity r_tex_nc: sd^2 minus the expected white-noise HP variance
  (common.estimate_noise_robust, luma variance (1/9) sum_c (g I + r2) / I^2, times the HP filter's energy), floored at 0,
  plus 0.03^2 (Study 1b's b1 floor).
"""

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import s1common as S

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))
import common as C  # noqa: E402
import dpcommon as P  # noqa: E402

OUT = S.OUT / "discovery"
FLAT_ABS = 0.363
ST8 = np.ones((3, 3), bool)


def fold(a, b):
    return np.abs(((np.asarray(a) - b + 90.0) % 180.0) - 90.0)


def bil(F, r, c):
    return ndi.map_coordinates(F, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")


def pca_dir(pts):
    d = pts - pts.mean(0)
    w, v = np.linalg.eigh(d.T @ d)
    return v[:, -1]                                     # (dr, dc), unit


def hp_energy(sigma=2.0):
    k = np.zeros((41, 41))
    k[20, 20] = 1.0
    g = ndi.gaussian_filter(k, sigma)
    return float(((k - g) ** 2).sum())


def _one(job):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import defs as DF
    import importance as IM
    import validation as V
    setname, stem, prs = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, W = img.shape[:2]
    I = img.astype(np.float64)
    p = np.log(np.maximum(I, 1.0))
    valid = np.all((I > 0) & (I < 65000), -1)
    Lum = IM.lum(img).astype(np.float64)
    L4 = IM.smooth(Lum, 4.0).astype(np.float64)
    L2 = IM.smooth(Lum, 2.0).astype(np.float64)
    Lc = [x.astype(np.float64) for x in DF.channel_logs(img, 4.0)]
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    dz = np.load(P.OUT / "default" / f"{stem}.npz")
    il, mat = dz["illum"].astype(bool), dz["material"].astype(bool)
    wi = CV.w_illum(il, 2.0, 1.0)
    gy2, gx2 = np.gradient(L2)
    gy4, gx4 = np.gradient(L4)
    matd = C.dist_to(mat)
    excl = ndi.binary_dilation(il | mat, ST8)
    # ---- segments
    ir, ic = np.nonzero(il)
    n_il = len(ir)
    idx = -np.ones((H, W), np.int64)
    idx[ir, ic] = np.arange(n_il)
    gmag = np.hypot(gy2[ir, ic], gx2[ir, ic]) + 1e-12
    nr, nc = gy2[ir, ic] / gmag, gx2[ir, ic] / gmag
    tang = (np.degrees(np.arctan2(gy2[ir, ic], gx2[ir, ic])) + 90.0) % 180.0
    ea, eb = [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = ir + dr, ic + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        j = np.full(n_il, -1)
        j[ok] = idx[r2[ok], c2[ok]]
        ok &= j >= 0
        ok[ok] &= fold(tang[ok], tang[j[ok]]) < 20
        ea.append(np.flatnonzero(ok))
        eb.append(j[ok])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    nseg, seg = connected_components(sparse.coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(n_il, n_il)), directed=False)
    rp, cp, rm, cm = ir + 8 * nr, ic + 8 * nc, ir - 8 * nr, ic - 8 * nc
    Dl = np.stack([bil(Lc[k], rp, cp) - bil(Lc[k], rm, cm) for k in range(3)], 1)
    s_px = bil(L4, rp, cp) - bil(L4, rm, cm)
    u = isd[ir, ic]
    dpar = (Dl * u).sum(1)
    dperp = np.sqrt(np.maximum((Dl ** 2).sum(1) - dpar ** 2, 0))
    near_mat = matd[ir, ic] <= 2
    cnt = np.bincount(seg, minlength=nseg)
    conf = np.zeros(nseg, bool)
    seginfo = []
    order = np.argsort(seg)
    bounds = np.searchsorted(seg[order], np.arange(nseg + 1))
    for k in np.flatnonzero(cnt >= 64):
        ii = order[bounds[k]:bounds[k + 1]]
        th = float(np.degrees(np.arctan2(np.median(dperp[ii]), np.median(np.abs(dpar[ii])))))
        s4 = float(np.median(s_px[ii]))
        mf = float(near_mat[ii].mean())
        conf[k] = th <= 2 and abs(s4) >= 0.5 and mf < 0.5
        seginfo.append(dict(n=int(cnt[k]), theta=th, s4=s4, mat=mf))
    conf_px = conf[seg]
    cpts = np.c_[ir[conf_px], ic[conf_px]].astype(np.float64)
    cseg = seg[conf_px]
    ctree = cKDTree(cpts) if len(cpts) else None
    lab, _ = ndi.label(il, structure=ST8)
    if n_il:
        _, (nir, nic) = ndi.distance_transform_edt(~il, return_indices=True)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    noise = C.estimate_noise_robust(img)
    nv = sum((g * np.maximum(I[..., c], 1.0) + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)) / 9.0
    hpf = hp_energy(2.0)
    HP = Lum - IM.smooth(Lum, 2.0).astype(np.float64)
    yy, xx = np.mgrid[-6:7, -6:7]
    disk = yy ** 2 + xx ** 2 <= 36
    from collections import Counter
    why = Counter()
    rows = []
    for q in prs:
        t = q["t"]
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        uu = np.array([br - ar, bc - ac]) / max(np.hypot(br - ar, bc - ac), 1e-9)
        e = dict(set=setname, image=stem, t=t, n_conf_image=int(conf.sum()))
        # ---- (b) texture
        X = np.array([ar, ac]) + float(q["te"]) * uu
        g = np.array([bil(gy4, X[0], X[1])[0], bil(gx4, X[0], X[1])[0]])
        n = g / np.linalg.norm(g) if np.linalg.norm(g) > 1e-12 else uu
        side = {}
        for sg in (1, -1):
            cen = X + sg * 14 * n
            rr, cc = int(round(cen[0])) + yy[disk], int(round(cen[1])) + xx[disk]
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            rr, cc = rr[ok], cc[ok]
            ok = valid[rr, cc]
            rr, cc = rr[ok], cc[ok]
            if len(rr) < 30:
                side = None
                break
            h = HP[rr, cc]
            sd = 1.4826 * np.median(np.abs(h - np.median(h)))
            side[sg] = (float(Lum[rr, cc].mean()), float(sd), float(nv[rr, cc].mean() * hpf))
        if side:
            dk, bt = (side[1], side[-1]) if side[1][0] < side[-1][0] else (side[-1], side[1])
            e.update(r_tex=dk[1] / max(bt[1], 1e-9), sd_dark=dk[1], sd_bright=bt[1],
                     r_tex_nc=float(np.sqrt(max(dk[1] ** 2 - dk[2], 0) + 0.03 ** 2) / np.sqrt(max(bt[1] ** 2 - bt[2], 0) + 0.03 ** 2)))
        # ---- (a) junctions
        e.update(junction_eligible=0, covered=0, n_junc=0, covered_ext=0, n_junc_ext=0, conf_within_60=0, touch=0)
        if int(q["def_wrel"]) == 1 and t in D and n_il and ctree is not None:
            zr, zc, a_, u_ = V.band(q, (H, W), float(D[t]["edge_pos"]))
            rel = wi[zr, zc] < 0.5
            if rel.any():
                e["junction_eligible"] = 1
                Xc = a_ + float(D[t]["edge_pos"]) * u_
                sr, sc = nir[zr[rel], zc[rel]], nic[zr[rel], zc[rel]]
                comps = np.unique(lab[sr, sc])
                seedseg = np.unique(seg[idx[sr, sc]])
                inC = np.isin(lab[ir, ic], comps) & (np.hypot(ir - Xc[0], ic - Xc[1]) <= 60)
                other = conf_px & ~np.isin(seg, seedseg)
                if other.any():
                    om = np.zeros((H, W), bool)
                    om[ir[other], ic[other]] = True
                    om = ndi.binary_dilation(om, ST8)
                    inC &= ~om[ir, ic]
                cpix = np.c_[ir[inC], ic[inC]].astype(np.float64)
                cand = []
                if len(cpix):
                    hits = ctree.query_ball_point(cpix, 2.5)
                    hh = np.unique([j for hl in hits for j in hl]).astype(int)
                    hh = hh[~np.isin(cseg[hh], seedseg)] if len(hh) else hh
                    pts = cpts[hh]
                    used = np.zeros(len(hh), bool)
                    for k in range(len(hh)):
                        if used[k]:
                            continue
                        grp = (~used) & (np.hypot(pts[:, 0] - pts[k, 0], pts[:, 1] - pts[k, 1]) <= 6)
                        used |= grp
                        sid = np.bincount(cseg[hh[grp]]).argmax()
                        cand.append((pts[grp].mean(0), sid))
                rs, best = [], None
                why["pairs_with_candidates"] += bool(cand)
                nb = ctree.query_ball_point(Xc, 60.0)
                e["conf_within_60"] = int(any(cseg[j] not in seedseg for j in nb))
                e["touch"] = int(bool(cand))
                why["candidates"] += len(cand)
                for J, sid in cand[:20]:
                    sp = cpts[(cseg == sid) & (np.hypot(cpts[:, 0] - J[0], cpts[:, 1] - J[1]) <= 12)]
                    cp_ = cpix[np.hypot(cpix[:, 0] - J[0], cpix[:, 1] - J[1]) <= 12]
                    if len(sp) < 6 or len(cp_) < 6:
                        why["few_px"] += 1
                        continue
                    ts, tc = pca_dir(sp), pca_dir(cp_)
                    if np.degrees(np.arccos(min(1.0, abs(ts @ tc)))) < 45:
                        why["angle"] += 1
                        continue
                    ns, nc_ = np.array([-ts[1], ts[0]]), np.array([-tc[1], tc[0]])
                    dcs, dsc = (cp_ - J) @ ns, (sp - J) @ nc_
                    if min((dsc > 3).sum(), (dsc < -3).sum()) < 2:
                        why["shadow_ends_at_candidate"] += 1
                        continue
                    strict = min((dcs > 3).sum(), (dcs < -3).sum()) >= 2
                    why["strict_x" if strict else "t_junction_extrapolated"] += 1
                    r0, r1 = int(max(J[0] - 15, 0)), int(min(J[0] + 16, H))
                    c0, c1 = int(max(J[1] - 15, 0)), int(min(J[1] + 16, W))
                    RR, CC = np.mgrid[r0:r1, c0:c1]
                    RR, CC = RR.ravel(), CC.ravel()
                    d = np.c_[RR - J[0], CC - J[1]]
                    rad = np.hypot(d[:, 0], d[:, 1])
                    a1, a2 = d @ nc_, d @ ns
                    ok = (rad >= 5) & (rad <= 15) & (np.abs(a1) >= 3) & (np.abs(a2) >= 3) & ~excl[RR, CC] & valid[RR, CC]
                    Q = {}
                    for s1 in (1, -1):
                        for s2 in (1, -1):
                            m = ok & (np.sign(a1) == s1) & (np.sign(a2) == s2)
                            if m.sum() < 8:
                                break
                            Q[(s1, s2)] = p[RR[m], CC[m]].mean(0)
                    if len(Q) < 4:
                        why["quadrants"] += 1
                        continue
                    lit = 1 if Q[(1, 1)].mean() + Q[(-1, 1)].mean() > Q[(1, -1)].mean() + Q[(-1, -1)].mean() else -1
                    dl = Q[(1, lit)] - Q[(-1, lit)]
                    dsh = Q[(1, -lit)] - Q[(-1, -lit)]
                    r = float(np.linalg.norm(dl - dsh) / max(np.linalg.norm(0.5 * (dl + dsh)), 1e-9))
                    vals = list(Q.values())
                    mind = min(float(np.linalg.norm(vals[i] - vals[j])) for i in range(4) for j in range(i + 1, 4))
                    rs.append((r, mind, strict))
                for sfx, RS in (("", [x for x in rs if x[2]]), ("_ext", rs)):
                    if RS:
                        e.update({f"covered{sfx}": 1, f"n_junc{sfx}": len(RS), f"r_min{sfx}": min(x[0] for x in RS),
                                  f"mind_max{sfx}": max(x[1] for x in RS), f"pass_i{sfx}": int(any(x[1] > FLAT_ABS for x in RS)),
                                  f"pass_ii{sfx}": int(any(x[0] <= 0.25 for x in RS)),
                                  f"pass_both{sfx}": int(any(x[1] > FLAT_ABS and x[0] <= 0.25 for x in RS))})
        rows.append(e)
    return rows, dict(set=setname, image=stem, n_segments_ge64=len(seginfo), n_confident=int(conf.sum()), why=dict(why))


def cmd_pairs(a):
    import disc_eval as E
    R = E.rows_46()
    bys = {}
    for x in R:
        bys.setdefault((x["set"], x["image"]), []).append(x)
    jobs = []
    for s, st in P.all_jobs():
        qq = {str(q["t"]): q for q in P.set_config(s)["pairs"] if q["image"] == st}
        jobs.append((s, st, [dict(qq[x["t"]], t=x["t"], te=x["te"], def_wrel=x["def_wrel"]) for x in bys.get((s, st), [])]))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    rows = [r for rr, _ in res for r in rr]
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("set", "image", "t"), k))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sunlit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    (OUT / "sunlit_images.json").write_text(json.dumps([i for _, i in res], indent=1))
    print(dict(pairs=len(rows), eligible=sum(r["junction_eligible"] for r in rows), covered=sum(r["covered"] for r in rows),
               confident_total=sum(i["n_confident"] for _, i in res)))


def cmd_report(a):
    import disc_eval as E
    import disc_bands as DB
    F = {(r["set"], r["t"]): r for r in csv.DictReader(open(OUT / "sunlit.csv", newline=""))}
    R = E.rows_46()
    fl = lambda v: float(v) if v not in ("", None) else float("nan")
    for x in R:
        f = F[(x["set"], x["t"])]
        x.update(elig=int(f["junction_eligible"]), covered=int(f["covered"]), covered_ext=int(f["covered_ext"]), conf60=int(f["conf_within_60"]),
                 touch=int(f["touch"]), r_min_ext=fl(f.get("r_min_ext")), mind_max_ext=fl(f.get("mind_max_ext")),
                 pass_both_ext=int(f["pass_both_ext"]) if f.get("pass_both_ext") else 0, r_min=fl(f.get("r_min")), mind_max=fl(f.get("mind_max")),
                 pass_i=int(f["pass_i"] or 0) if f.get("pass_i") else 0, pass_ii=int(f["pass_ii"] or 0) if f.get("pass_ii") else 0,
                 pass_both=int(f["pass_both"] or 0) if f.get("pass_both") else 0, r_tex=fl(f.get("r_tex")), r_tex_nc=fl(f.get("r_tex_nc")))
    imgs = json.loads((OUT / "sunlit_images.json").read_text())
    res = dict(label="discovery, not adoption-eligible", sha256={f: P.sha(OUT / f) for f in ("sunlit.csv", "sunlit_images.json")},
               confident_per_image={f"{i['set']}|{i['image']}": i["n_confident"] for i in imgs}, junction={}, texture={}, reviewer={})
    G = E.groups(R)
    cls = ("lightness-like m", "lightness-like failures", "chromatic m", "i", "b")
    for excl in (False, True):
        tag = "without adke_neel_037" if excl else "all 46"
        GG = {g: [x for x in v if not (excl and x["image"] == E.EXCL)] for g, v in G.items()}
        J = {}
        for g in cls:
            v = GG[g]
            cov = [x for x in v if x["covered"]]
            J[g] = dict(relaxed=E.share(v, lambda x: x["elig"]), conf60=E.share(v, lambda x: x["conf60"]), touch=E.share(v, lambda x: x["touch"]),
                        covered_ext=E.share(v, lambda x: x["covered_ext"]), covered=E.share(v, lambda x: x["covered"]),
                        ext_vals=sorted((x["r_min_ext"], x["mind_max_ext"], x["pass_both_ext"]) for x in v if x["covered_ext"]),
                        covered_of_relaxed=E.share([x for x in v if x["elig"]], lambda x: x["covered"]),
                        pass_i=E.share(cov, lambda x: x["pass_i"]), pass_ii=E.share(cov, lambda x: x["pass_ii"]),
                        pass_both=E.share(cov, lambda x: x["pass_both"]),
                        r_min_q=DB.wq(np.array([x["r_min"] for x in cov]), np.array([x["w4"] for x in cov]), (10, 25, 50, 75, 90)) if cov else None,
                        r_min_unweighted=sorted(round(x["r_min"], 3) for x in cov) if 0 < len(cov) <= 40 else None)
        res["junction"][tag] = J
        T = {}
        for k in ("r_tex", "r_tex_nc"):
            T[k] = dict(auc={pos: E.auc(GG[pos], GG["i"], k) for pos in ("lightness-like m", "lightness-like failures", "chromatic m")},
                        spearman={g: E.spearman(GG[g], k, "theta_deg") for g in ("lightness-like m", "i")},
                        quantiles={g: DB.wq(np.array([x[k] for x in GG[g] if np.isfinite(x[k])]), np.array([x["w4"] for x in GG[g] if np.isfinite(x[k])]),
                                            (25, 50, 75)) for g in ("lightness-like m", "i", "chromatic m")})
            pool = [x for x in GG["lightness-like m"] + GG["i"] if np.isfinite(x[k])]
            cuts = np.percentile([abs(x["w4"]) for x in pool], [100 / 3, 200 / 3])
            T[k]["tertile_cuts_w4"] = cuts.tolist()
            T[k]["by_s4_tertile"] = {}
            for ti, (lo, hi) in enumerate(((-np.inf, cuts[0]), (cuts[0], cuts[1]), (cuts[1], np.inf))):
                f = lambda x: lo < abs(x["w4"]) <= hi
                T[k]["by_s4_tertile"][f"T{ti + 1}"] = E.auc([x for x in GG["lightness-like m"] if f(x)], [x for x in GG["i"] if f(x)], k)
        res["texture"][tag] = T
    # reviewer, 84 blind items
    cue = {f["t"]: dict(covered=int(f["covered"]), pass_both=int(f["pass_both"] or 0) if f.get("pass_both") else 0,
                        r_tex=fl(f.get("r_tex")), r_tex_nc=fl(f.get("r_tex_nc"))) for (st, t), f in F.items() if st == "dev"}
    B = E.blind_items(cue)
    lm = [x for x in B if x["type"] == "m" and x["stratum"] == "lightness"]
    ii = [x for x in B if x["type"] == "i" and x["st_primary"] != "indifferent"]
    res["reviewer"] = dict(
        junction=dict(covered={g: sum(x.get("covered", 0) for x in v) for g, v in (("lightness-like m", lm), ("i", ii), ("all 84", B))},
                      pass_both={g: sum(x.get("pass_both", 0) for x in v) for g, v in (("lightness-like m", lm), ("i", ii), ("all 84", B))},
                      by_dark_sun={lv: dict(covered=sum(x.get("covered", 0) for x in B if x["v"]["dark_sun"] == lv),
                                            pass_both=sum(x.get("pass_both", 0) for x in B if x["v"]["dark_sun"] == lv),
                                            n=sum(1 for x in B if x["v"]["dark_sun"] == lv)) for lv in ("yes", "no")}),
        texture={k: dict(lightness_m_vs_i=E.auc(lm, ii, k, wkey="wt"),
                         dark_sun_yes_vs_no=E.auc([x for x in B if x["v"]["dark_sun"] == "yes"], [x for x in B if x["v"]["dark_sun"] == "no"], k, wkey="wt"),
                         dark_sun_yes_vs_no_within_lightness_m=E.auc([x for x in lm if x["v"]["dark_sun"] == "yes"], [x for x in lm if x["v"]["dark_sun"] == "no"], k, wkey="wt"))
                 for k in ("r_tex", "r_tex_nc")})
    (OUT / "partF.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    write_md(res)


def write_md(res):
    import disc_eval as E
    cp = list(res["confident_per_image"].values())
    L = ["# Part F: sunlit-side evidence (discovery, not adoption-eligible)", "",
         "Read-only; the 46 images on frozen labels; no detector change. Definitions: `study1/disc_sunlit.py` docstring; "
         "populations, weights and bootstrap: `study1/disc_eval.py`. Weighted = |s(4)| (blind sub-deck: |s(4)| / π); 95% image "
         "bootstrap (2000, seed 0). i = i pairs excluding labels_v2 indifferent i pairs.", "",
         "**Data outputs (not committed; SHA-256):**"] + [f"- `outputs/study1/discovery/{f}`: `{h}`" for f, h in res["sha256"].items()] + [""]
    L += ["## (a) Junction test", "",
          f"**Confident shadow edges per image:** total {sum(cp)}; images with none {sum(1 for c in cp if c == 0)} of {len(cp)}; "
          f"median {int(np.median(cp))}, max {max(cp)}. Per image (set|image: n): " +
          ", ".join(f"{k}: {v}" for k, v in res["confident_per_image"].items() if v) + ".", ""]
    for tag, J in res["junction"].items():
        L += [f"### {tag}", "", "| class | relaxed (wrel = 1) | covered (≥ 1 X-junction) | covered among relaxed | (i) four levels | (ii) r ≤ 0.25 | (i) + (ii) | r_min, weighted p10 / p25 / p50 / p75 / p90 |",
              "|---|---|---|---|---|---|---|---|"]
        for g, e in J.items():
            q = " / ".join(f"{v:.2f}" for v in e["r_min_q"]) if e["r_min_q"] else "—"
            L.append(f"| {g} | {E.fsh(e['relaxed'])} | {E.fsh(e['covered'])} | {E.fsh(e['covered_of_relaxed'])} | {E.fsh(e['pass_i'])} | "
                     f"{E.fsh(e['pass_ii'])} | {E.fsh(e['pass_both'])} | {q} |")
        L += ["", "**Coverage funnel** (share of the class; k/n · weighted share [CI]):", "",
              "| class | relaxed | a confident shadow edge (not its own) within 60 px | one touches the relaxing contour | junction, candidate line extrapolated [mine] | strict X-junction |",
              "|---|---|---|---|---|---|"]
        for g, e in J.items():
            L.append(f"| {g} | {E.fsh(e['relaxed'])} | {E.fsh(e['conf60'])} | {E.fsh(e['touch'])} | {E.fsh(e['covered_ext'])} | {E.fsh(e['covered'])} |")
        L.append("")
        for g, e in J.items():
            if e["ext_vals"]:
                L.append(f"- extrapolated junctions, {g}: " + "; ".join(f"r {r:.2f}, smallest level gap {m:.2f}, (i) + (ii) {'pass' if pb else 'fail'}"
                                                                      for r, m, pb in e["ext_vals"]))
        L.append("")
        for g, e in J.items():
            if e["r_min_unweighted"]:
                L.append(f"- r_min, {g} (unweighted, all covered pairs): {', '.join(str(v) for v in e['r_min_unweighted'])}")
        L.append("")
    L += ["## (b) Log-texture contrast", ""]
    for tag, T in res["texture"].items():
        L += [f"### {tag}", "", "| statistic | contrast | n pos / n neg | AUC P(pos > i), weighted | unweighted |", "|---|---|---|---|---|"]
        for k, e in T.items():
            for pos, a in e["auc"].items():
                L.append(f"| {k} | {pos} vs i | {a['n_pos']} / {a['n_neg']} | {E.fmt(a)} | {E.fmt(a, 'unweighted')} |")
            for tt, a in e["by_s4_tertile"].items():
                L.append(f"| {k} | lightness-like m vs i, \\|s(4)\\| tertile {tt} | {a['n_pos']} / {a['n_neg']} | {E.fmt(a)} | {E.fmt(a, 'unweighted')} |")
        L += ["", "| statistic | weighted p25 / p50 / p75: lightness-like m · i · chromatic m | Spearman with θ, lightness-like m | Spearman with θ, i | |s(4)| tertile cuts |",
              "|---|---|---|---|---|"]
        for k, e in T.items():
            qs = " · ".join(" / ".join(f"{v:.2f}" for v in e["quantiles"][g]) for g in ("lightness-like m", "i", "chromatic m"))
            L.append(f"| {k} | {qs} | {E.frho(e['spearman']['lightness-like m'])} | {E.frho(e['spearman']['i'])} | "
                     + " / ".join(f"{v:.2f}" for v in e["tertile_cuts_w4"]) + " |")
        L.append("")
    rv = res["reviewer"]
    L += ["## Reviewer agreement (84 blind sub-deck items; |s(4)| / π weights)", "",
          "- **Junction test:** covered " + ", ".join(f"{g} {v}" for g, v in rv["junction"]["covered"].items()) +
          "; passing (i) + (ii) " + ", ".join(f"{g} {v}" for g, v in rv["junction"]["pass_both"].items()) + "; by the reviewer's "
          "\"darker side in direct sun\": " + "; ".join(f"{lv}: {d['covered']} covered of {d['n']}, {d['pass_both']} pass" for lv, d in rv["junction"]["by_dark_sun"].items()) + ".",
          ""]
    L += ["| statistic | lightness-like m vs i | dark side in sun: yes vs no (all blind) | yes vs no within lightness-like m |", "|---|---|---|---|"]
    for k, e in rv["texture"].items():
        L.append(f"| {k} | {E.fmt(e['lightness_m_vs_i'])} ({e['lightness_m_vs_i']['n_pos']}/{e['lightness_m_vs_i']['n_neg']}) | "
                 f"{E.fmt(e['dark_sun_yes_vs_no'])} ({e['dark_sun_yes_vs_no']['n_pos']}/{e['dark_sun_yes_vs_no']['n_neg']}) | "
                 f"{E.fmt(e['dark_sun_yes_vs_no_within_lightness_m'])} ({e['dark_sun_yes_vs_no_within_lightness_m']['n_pos']}/{e['dark_sun_yes_vs_no_within_lightness_m']['n_neg']}) |")
    L.append("")
    (OUT / "partF.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pairs")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(pairs=cmd_pairs, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
