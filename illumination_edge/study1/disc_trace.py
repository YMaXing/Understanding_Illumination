#!/usr/bin/env python3
"""Part G: where the material boundary is lost, per pair (DIAGNOSTIC; read-only, no detector change).

    illumination_edge/run.sh study1/disc_trace.py pairs [--workers 8]   # per pair -> outputs/study1/discovery/trace.csv
    illumination_edge/run.sh study1/disc_trace.py report                # -> partG.md, partG.json

The diag_076 trace generalised to every pair of the populations (diagnostics/diag_076.py: the same stage arrays from
study1/material_u1.material_h29(return_parts=True), bit-exact with the frozen functions at alpha 0.06 and asserted equal
to the stored H29 mask; the same raw-step contour BFS; the same constants LO 2, MIN_LEN 10, H29 skip 8, snap 3).

Populations (46 images, frozen labels + labels_v2; study1/disc_eval.py):
  lightness-like failures  m, export angle <= 15, relaxed (def_wrel_long = 1), not labels_v2 indifferent / unresolved
  chromatic failures       the same with angle > 15
  i relaxed / i not relaxed  i pairs (not labels_v2 indifferent) with def_wrel = 1 / 0
  all lightness-like m and all i are also measured (step 5)
Crossing X = a + edge_pos u (the located edge, as diag_076 and the relaxation cells); pixel X_px = round(X).
Neighbourhood N = Chebyshev <= 2 px around X_px (diag_076's "near").
Stages, in pipeline order; the first that empties N of the material boundary is recorded [definitions mine]:
  fine        no fine candidate (NMS ridge of fine D > 2) in N. Split: max fine D in N <= 2 ("fine D <= 2"), or > 2 but
              not on a ridge ("NMS")
  coarse      fine candidates in N, none confirmed: not within the 7x7 coarse support (Chebyshev <= 3 of a coarse edge)
              and fine D (float16) < 8 (no H29 skip)
  cleanup     confirmed candidates in N, all in pieces < 10 px
  H35-SB      H29 material in N, none left in the final material mask
  subtraction final material in N, but the pair is still relaxed: its relaxing illumination pixels lie > 2 px from the
              material (recorded: their distance)
  For i pairs the same chain gives how far the boundary gets; "material" = final material in N.
Contour: the raw step pixels 8-connected to the raw pixel nearest X (<= 3 px), geodesic distance; fine D at a contour
pixel = max over its 3x3 (the ridge may sit 1 px off). "Sustained" = the run of contour pixels with fine D > 2 connected to
the seed.
Point evaluator (counterfactuals, normal-constrained D): material_edges.boundary_strength's statistics recomputed at single
pixels in float64 from the same moment definitions (half-disks radius 4, guard 1.5, reflect border); parity with the
stored fine D map is reported.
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

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))
sys.path.insert(0, str(S.IE / "diagnostics"))
import common as C  # noqa: E402
import dpcommon as P  # noqa: E402
import diag_076 as DG  # noqa: E402

OUT = S.OUT / "discovery"
LO, MIN_LEN, H29_SKIP, SNAP = DG.LO, DG.MIN_LEN, DG.H29_SKIP, DG.SNAP
RAD, GUARD, ALPHA, FLOOR = 4.0, 1.5, 0.06, 0.03


def offsets(t, radius=RAD, guard=GUARD):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    disk = xx ** 2 + yy ** 2 <= radius ** 2
    s = xx * np.cos(t) + yy * np.sin(t)
    L, R = disk & (s > guard), disk & (s < -guard)
    return (np.c_[yy[L], xx[L]].astype(int), np.c_[yy[R], xx[R]].astype(int))


class Point:
    """boundary_strength's per-pixel statistics, recomputed in float64 at chosen pixels."""

    def __init__(self, img, isd_file, noise):
        I = img.astype(np.float64)
        self.H, self.W = I.shape[:2]
        self.valid = np.all((I > 0) & (I < 65000), -1)
        p = np.log(np.maximum(I, 1.0))
        p -= p[self.valid].mean(0)
        var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
        inv = np.where(self.valid, 1.0 / var_log, 0.0)
        self.k = inv[self.valid].mean()
        self.w = inv / self.k
        self.p = p
        u = isd_file.astype(np.float64)
        self.u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        self.thetas = np.arange(8) * np.pi / 8
        self.offs = [offsets(t) for t in self.thetas]

    def _refl(self, i, n):
        i = np.where(i < 0, -i - 1, i)
        return np.where(i >= n, 2 * n - i - 1, i)

    def _side(self, r, c, off):
        rr, cc = self._refl(r + off[:, 0], self.H), self._refl(c + off[:, 1], self.W)
        w, p, v = self.w[rr, cc], self.p[rr, cc], self.valid[rr, cc]
        sw = max(w.sum(), 1e-9)
        m = (w[:, None] * p).sum(0) / sw
        Sm = (w[:, None, None] * p[:, :, None] * p[:, None, :]).sum(0) / sw - np.outer(m, m)
        return m, Sm, sw, float(v.sum())

    def stats(self, r, c, off):
        u = self.u[r, c]
        mL, SL, wL, nL = self._side(r, c, off[0])
        mR, SR, wR, nR = self._side(r, c, off[1])
        dm = mL - mR
        dpar = float(u @ dm)
        dmu = float(np.sqrt(max(dm @ dm - dpar ** 2, 0)))
        TL = max(np.trace(SL) - u @ SL @ u - 2 * nL / (self.k * wL), 0)
        TR = max(np.trace(SR) - u @ SR @ u - 2 * nR / (self.k * wR), 0)
        return dmu, dpar, TL, TR

    @staticmethod
    def D(st, alpha=ALPHA, floor=FLOOR, texture=True):
        dmu, dpar, TL, TR = st
        if not texture:
            TL = TR = 0.0
        gap = max(dmu - alpha * abs(dpar), 0)
        den = np.sqrt(floor ** 2 + (TL + TR) / 4)
        Dmu = gap / den if den > 0 else (np.inf if gap > 0 else 0.0)
        if floor == 0 and (TL == 0 or TR == 0):
            Dtex = 0.0 if TL == TR else np.inf
        else:
            Dtex = 0.5 * abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        return float(np.hypot(Dmu, Dtex))

    def best(self, r, c, **kw):
        if not self.valid[r, c]:
            return 0.0, 0
        v = [self.D(self.stats(r, c, o), **kw) for o in self.offs]
        j = int(np.argmax(v))
        return v[j], j


def contour(raw, seed, maxd):
    """diag_076's raw-step BFS: {pixel: geodesic distance <= maxd}."""
    H, W = raw.shape
    dist, frontier = {seed: 0}, [seed]
    while frontier:
        nxt = []
        for (r, c) in frontier:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb not in dist and 0 <= nb[0] < H and 0 <= nb[1] < W and raw[nb] and dist[(r, c)] + 1 <= maxd:
                        dist[nb] = dist[(r, c)] + 1
                        nxt.append(nb)
        frontier = nxt
    return dist


def sustained(raw, Smax3, seed, cap=64):
    """Number of raw pixels connected to the seed through raw pixels with 3x3-max fine D > LO (capped)."""
    if Smax3[seed] <= LO:
        return 0
    H, W = raw.shape
    seen, frontier = {seed}, [seed]
    while frontier and len(seen) < cap:
        nxt = []
        for (r, c) in frontier:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb not in seen and 0 <= nb[0] < H and 0 <= nb[1] < W and raw[nb] and Smax3[nb] > LO:
                        seen.add(nb)
                        nxt.append(nb)
        frontier = nxt
    return len(seen)


def _one(job):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import importance as IM
    import material_u1 as MU
    import validation as V
    setname, stem, prs = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, W = img.shape[:2]
    isd_file = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    dz = np.load(P.OUT / "default" / f"{stem}.npz")
    il, fmat, m29s = dz["illum"].astype(bool), dz["material"].astype(bool), dz["material_h29"].astype(bool)
    m29, _, parts = MU.material_h29(img, isd_file, return_parts=True)
    assert np.array_equal(m29, m29s), f"H29 recompute != stored default ({stem})"
    Sf, Th = parts["fine"]["strength"], parts["fine"]["theta"]
    rr, cc_ = np.mgrid[0:H, 0:W].astype(np.float32)
    aN = ndi.map_coordinates(Sf, [rr + np.sin(Th), cc_ + np.cos(Th)], order=1, mode="nearest")
    bN = ndi.map_coordinates(Sf, [rr - np.sin(Th), cc_ - np.cos(Th)], order=1, mode="nearest")
    del rr, cc_
    fcand = (Sf * ((Sf >= aN) & (Sf >= bN))) > LO
    ce = parts["coarse_edges"].astype(bool)
    support = cv2.dilate(ce.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    f16 = parts["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= H29_SKIP))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    Sc = parts["coarse_strength"]
    Smax3 = ndi.maximum_filter(Sf, size=3)
    dfm = C.dist_to(fmat)
    cer, cec = np.nonzero(ce)
    wi = CV.w_illum(il, 2.0, 1.0)
    _, (nir, nic) = ndi.distance_transform_edt(~il, return_indices=True) if il.any() else (None, (None, None))
    rp = np.argwhere(raw)
    L4 = IM.smooth(IM.lum(img), 4.0).astype(np.float64)
    gy4, gx4 = np.gradient(L4)
    PT = Point(img, isd_file, parts["noise"])
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    rows = []
    parity = []
    for q in prs:
        t = q["t"]
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        a_ = np.array([ar, ac])
        u = (np.array([br, bc]) - a_) / max(np.hypot(br - ar, bc - ac), 1e-9)
        ep = float(D[t]["edge_pos"])
        X = a_ + ep * u
        r0, c0 = int(np.clip(round(X[0]), 0, H - 1)), int(np.clip(round(X[1]), 0, W - 1))
        sl = (slice(max(r0 - 2, 0), r0 + 3), slice(max(c0 - 2, 0), c0 + 3))
        near = lambda m: m[sl]
        e = dict(set=setname, image=stem, t=t, pop=q["pop"])
        e["fineD_x"] = float(Sf[r0, c0])
        e["fineD_N"] = float(near(Sf).max())
        # contour
        if len(rp):
            dd = np.hypot(rp[:, 0] - X[0], rp[:, 1] - X[1])
            j = int(np.argmin(dd))
            e["raw_offset"] = float(dd[j])
            if dd[j] <= 3:
                seed = tuple(int(v) for v in rp[j])
                c5 = contour(raw, seed, 5)
                e["fineD_contour5_max"] = float(max(Smax3[p_] for p_ in c5))
                e["sustained_px"] = sustained(raw, Smax3, seed)
        # stages
        fc, pr_, h29, fin = near(fcand).any(), near(pre).any(), near(m29).any(), near(fmat).any()
        sup = near(support).any()
        skip = (near(fcand) & ~near(support) & (near(f16) >= H29_SKIP)).any()
        pieces = sorted({int(ln[k]) for k in np.unique(near(lab)) if k > 0})
        if not fc:
            stage = "fine: D <= 2" if e["fineD_N"] <= LO else "fine: NMS"
        elif not pr_:
            stage = "coarse gate"
        elif not h29:
            stage = "cleanup"
        elif not fin:
            stage = "H35-SB"
        else:
            stage = "survives (final material in N)"
        e.update(stage=stage, support_N=int(sup), skip_N=int(skip), pieces=";".join(map(str, pieces)),
                 coarseD_x=float(Sc[r0, c0]), coarseD_max3=float(Sc[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4].max()),
                 coarse_cheb_x=int(np.min(np.maximum(np.abs(cer - r0), np.abs(cec - c0)))) if len(cer) else -1)
        fr, fcc = np.nonzero(near(fcand))
        if len(fr) and len(cer):
            fr, fcc = fr + sl[0].start, fcc + sl[1].start
            e["coarse_cheb_fcand"] = int(min(np.min(np.maximum(np.abs(cer - a), np.abs(cec - b))) for a, b in zip(fr, fcc)))
        # relaxation: distance of the relaxing illumination pixels to the final material
        zr, zc, _, _ = V.band(q, (H, W), ep)
        rel = wi[zr, zc] < 0.5
        e["relaxed_cell"] = int(rel.any())
        if rel.any() and nir is not None:
            sr, sc_ = nir[zr[rel], zc[rel]], nic[zr[rel], zc[rel]]
            e["relax_px_dist_to_material"] = float(dfm[sr, sc_].min())
        # point evaluator: parity, counterfactuals (over N), normal-constrained D at X_px
        Nr, Nc = np.mgrid[sl[0], sl[1]]
        Nr, Nc = Nr.ravel(), Nc.ravel()
        base = [PT.best(int(a), int(b)) for a, b in zip(Nr, Nc)]
        parity.append(max(abs(v - float(Sf[a, b])) for (v, _), a, b in zip(base, Nr, Nc)))
        if stage == "fine: D <= 2":
            for nm, kw in (("cf_T0", dict(texture=False)), ("cf_alpha0", dict(alpha=0.0)), ("cf_floor0", dict(floor=0.0))):
                e[nm] = float(max(PT.best(int(a), int(b), **kw)[0] for a, b in zip(Nr, Nc)))
        g = np.array([gy4[r0, c0], gx4[r0, c0]])
        tn = float(np.arctan2(g[0], g[1]) % np.pi)           # normal angle in (x = col, y = row), as the detector's thetas
        if PT.valid[r0, c0]:
            Dx, jb = PT.best(r0, c0)
            e["D_inc_x"] = Dx
            e["D_norm_x"] = PT.D(PT.stats(r0, c0, offsets(tn)))
            e["orient_minus_normal_deg"] = float(abs(((np.degrees(PT.thetas[jb] - tn)) + 90) % 180 - 90))
        rows.append(e)
    return rows, dict(set=setname, image=stem, parity_max_abs=float(max(parity)) if parity else None)


def populations():
    import disc_eval as E
    R = E.rows_46()
    G = E.groups(R)
    lm = G["lightness-like m"]
    cm = G["chromatic m"]
    pops = {"lightness-like failures": G["lightness-like failures"],
            "chromatic failures": [x for x in cm if x["def_wrel_long"] == 1 and x["v2"] not in ("indifferent", "unresolved")],
            "i relaxed": [x for x in G["i"] if x["def_wrel"] == 1], "i not relaxed": [x for x in G["i"] if x["def_wrel"] == 0],
            "lightness-like m": lm, "i": G["i"]}
    return R, pops


def cmd_pairs(a):
    R, pops = populations()
    tag = {}
    for nm in ("lightness-like failures", "chromatic failures", "i relaxed", "i not relaxed", "lightness-like m"):
        for x in pops[nm]:
            tag.setdefault((x["set"], x["t"]), nm)
    by = {}
    for x in R:
        if (x["set"], x["t"]) in tag:
            by.setdefault((x["set"], x["image"]), []).append(x)
    jobs = []
    for s, st in P.all_jobs():
        qq = {str(q["t"]): q for q in P.set_config(s)["pairs"] if q["image"] == st}
        jobs.append((s, st, [dict(qq[x["t"]], t=x["t"], pop=tag[(x["set"], x["t"])]) for x in by.get((s, st), [])]))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    rows = [r for rr, _ in res for r in rr]
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("set", "image", "t", "pop"), k))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "trace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    (OUT / "trace_images.json").write_text(json.dumps([i for _, i in res], indent=1))
    print(dict(pairs=len(rows), parity_max=max(i["parity_max_abs"] or 0 for _, i in res)))


STAGES = ("fine: D <= 2", "fine: NMS", "coarse gate", "cleanup", "H35-SB", "survives (final material in N)")


def cmd_report(a):
    import disc_bands as DB
    import disc_eval as E
    import p1
    T = {(r["set"], r["t"]): r for r in csv.DictReader(open(OUT / "trace.csv", newline=""))}
    R, pops = populations()
    fl = lambda v: float(v) if v not in ("", None) else float("nan")
    num = ("fineD_x", "fineD_N", "fineD_contour5_max", "sustained_px", "coarseD_x", "coarseD_max3", "coarse_cheb_x", "coarse_cheb_fcand",
           "relax_px_dist_to_material", "cf_T0", "cf_alpha0", "cf_floor0", "D_inc_x", "D_norm_x", "orient_minus_normal_deg", "raw_offset",
           "support_N", "skip_N", "relaxed_cell")
    for x in R:
        tr = T.get((x["set"], x["t"]))
        if tr:
            x["stage"] = tr["stage"]
            x["pieces"] = tr["pieces"]
            for k in num:
                x[k] = fl(tr.get(k))
    imgs = json.loads((OUT / "trace_images.json").read_text())
    res = dict(label="diagnostic", sha256={f: P.sha(OUT / f) for f in ("trace.csv", "trace_images.json")},
               parity_max_abs=max(i["parity_max_abs"] or 0 for i in imgs), stages={}, fine={}, coarse={}, subtraction={}, geometry={})
    main_pops = ("lightness-like failures", "chromatic failures", "i relaxed", "i not relaxed")
    for excl in (False, True):
        tag = "without adke_neel_037" if excl else "all 46"
        PP = {k: [x for x in v if "stage" in x and not (excl and x["image"] == E.EXCL)] for k, v in pops.items()}
        st = {}
        for nm in main_pops:
            v = PP[nm]
            st[nm] = {s: E.share(v, lambda x, s=s: x["stage"] == s) for s in STAGES}
            st[nm]["fine AND no coarse support in N"] = E.share(v, lambda x: x["stage"].startswith("fine") and x["support_N"] == 0)
            fv = [x for x in v if x["stage"].startswith("fine")]
            st[nm]["of fine-stage losses: no coarse support in N"] = E.share(fv, lambda x: x["support_N"] == 0)
            st[nm]["H29 skip used in N"] = E.share(v, lambda x: x["skip_N"] == 1)
        res["stages"][tag] = st
        fi, co, su = {}, {}, {}
        for nm in main_pops:
            v = PP[nm]
            f0 = [x for x in v if x["stage"] == "fine: D <= 2"]
            if f0:
                w = np.array([x["w4"] for x in f0])
                sf = np.array([x["fineD_N"] / LO for x in f0])
                fi[nm] = dict(n=len(f0), shortfall_w_p10_25_50_75_90=DB.wq(sf, w, (10, 25, 50, 75, 90)),
                              fineD_x_w_p50=DB.wq(np.array([x["fineD_x"] for x in f0]), w, (50,))[0],
                              contour5_n=int(sum(np.isfinite(x["fineD_contour5_max"]) for x in f0)),
                              contour5_max_w_p50=DB.wq(np.array([x["fineD_contour5_max"] for x in f0 if np.isfinite(x["fineD_contour5_max"])]),
                                                       np.array([x["w4"] for x in f0 if np.isfinite(x["fineD_contour5_max"])]), (50,))[0]
                              if any(np.isfinite(x["fineD_contour5_max"]) for x in f0) else float("nan"),
                              rescue={k: E.share(f0, lambda x, k=k: x[k] > LO) for k in ("cf_T0", "cf_alpha0", "cf_floor0")})
                fi[nm]["rescue"]["cf_floor0_finite"] = E.share(f0, lambda x: np.isfinite(x["cf_floor0"]) and x["cf_floor0"] > LO)
            cg = [x for x in v if x["stage"] == "coarse gate"]
            if cg:
                w = np.array([x["w4"] for x in cg])
                co[nm] = dict(n=len(cg), coarseD_x_w_p10_50_90=DB.wq(np.array([x["coarseD_x"] for x in cg]), w, (10, 50, 90)),
                              coarseD_max3_w_p10_50_90=DB.wq(np.array([x["coarseD_max3"] for x in cg]), w, (10, 50, 90)),
                              cheb_fcand_w_p10_50_90=DB.wq(np.nan_to_num(np.array([x["coarse_cheb_fcand"] for x in cg]), nan=999), w, (10, 50, 90)),
                              sustained16=E.share(cg, lambda x: x["sustained_px"] >= 16), sustained32=E.share(cg, lambda x: x["sustained_px"] >= 32))
            sv = [x for x in v if x["stage"] == "survives (final material in N)" and np.isfinite(x["relax_px_dist_to_material"])]
            if sv:
                w = np.array([x["w4"] for x in sv])
                su[nm] = dict(n=len(sv), dist_w_p10_50_90=DB.wq(np.array([x["relax_px_dist_to_material"] for x in sv]), w, (10, 50, 90)))
        res["fine"][tag], res["coarse"][tag], res["subtraction"][tag] = fi, co, su
        # 5. measurement geometry
        ge = {}
        for nm in main_pops + ("lightness-like m", "i"):
            v = [x for x in PP[nm] if np.isfinite(x.get("D_inc_x", np.nan))]
            if not v:
                continue
            w = np.array([x["w4"] for x in v])
            ge[nm] = dict(n=len(v), D_inc_w_p50=DB.wq(np.array([x["D_inc_x"] for x in v]), w, (50,))[0],
                          D_norm_w_p50=DB.wq(np.array([x["D_norm_x"] for x in v]), w, (50,))[0],
                          angle_w_p25_50_75=DB.wq(np.array([x["orient_minus_normal_deg"] for x in v]), w, (25, 50, 75)),
                          share_angle_gt_22=E.share(v, lambda x: x["orient_minus_normal_deg"] > 22.5),
                          share_inc_gt2=E.share(v, lambda x: x["D_inc_x"] > LO), share_norm_gt2=E.share(v, lambda x: x["D_norm_x"] > LO))
        pos = [x for x in PP["lightness-like m"] if np.isfinite(x.get("D_inc_x", np.nan))]
        neg = [x for x in PP["i"] if np.isfinite(x.get("D_inc_x", np.nan))]
        keep = pos + neg
        im_ = sorted({x["image"] for x in keep})
        ix = {s: i for i, s in enumerate(im_)}
        isp = np.zeros(len(keep), bool)
        isp[:len(pos)] = True
        A = {}
        for wtd in (True, False):
            w = np.array([x["w4"] if wtd else 1.0 for x in keep])
            Wt = p1.boot_weights(np.array([ix[x["image"]] for x in keep]), len(im_), w, np.random.default_rng(0))
            aa = {k: p1.Ranked(np.array([x[k] for x in keep]), isp, ~isp).metrics(Wt)["auc"] for k in ("D_inc_x", "D_norm_x")}
            ci = lambda z: [float(z[0]), float(np.nanpercentile(z[1:], 2.5)), float(np.nanpercentile(z[1:], 97.5))]
            A["weighted" if wtd else "unweighted"] = dict(incumbent=ci(aa["D_inc_x"]), normal=ci(aa["D_norm_x"]), delta_normal_minus_incumbent=ci(aa["D_norm_x"] - aa["D_inc_x"]))
        ge["auc_lightness_m_vs_i"] = dict(n_pos=len(pos), n_neg=len(neg), **A)
        res["geometry"][tag] = ge
    (OUT / "partG.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    write_md(res, {k: len([x for x in v if "stage" in x]) for k, v in pops.items()})


def write_md(res, npop):
    import disc_eval as E
    q = lambda v, f="{:.2f}": " / ".join(f.format(x) for x in v)
    L = ["# Part G: where the material boundary is lost (diagnostic)", "",
         "Read-only; the 46 images, frozen labels and labels_v2; no detector change. Code and definitions: `study1/disc_trace.py` "
         "(diag_076's trace, generalised). Weighted = |s(4)|; 95% image bootstrap (2000, seed 0). Cells: k/n · weighted share [CI].", "",
         "**Data outputs (not committed; SHA-256):**"] + [f"- `outputs/study1/discovery/{f}`: `{h}`" for f, h in res["sha256"].items()] + [""]
    L += ["**Populations:** " + "; ".join(f"{k} {v}" for k, v in npop.items()) + ".",
          f"**Point-evaluator parity** with the detector's fine D map over every N pixel: max |Δ| = {res['parity_max_abs']:.2e}.", ""]
    for tag in res["stages"]:
        L += [f"## {tag}", "", "### 1–2. First stage that empties N (Chebyshev ≤ 2 px around the crossing) of material", "",
              "| stage | " + " | ".join(res["stages"][tag]) + " |", "|---|" + "---|" * len(res["stages"][tag])]
        rowk = list(STAGES) + ["fine AND no coarse support in N", "of fine-stage losses: no coarse support in N", "H29 skip used in N"]
        for s in rowk:
            L.append(f"| {s} | " + " | ".join(E.fsh(res["stages"][tag][nm].get(s)) for nm in res["stages"][tag]) + " |")
        L += ["", "### 3. Fine-pass losses (fine D ≤ 2 in N)", "",
              "| population | n | shortfall max_N fine D / 2, weighted p10 / p25 / p50 / p75 / p90 | fine D at X (p50) | max over ±5 px contour (p50; n with a contour) | rescued by T = 0 | α = 0 | floor 0.03 → 0 | of which with finite D |",
              "|---|---|---|---|---|---|---|---|---|"]
        for nm, e in res["fine"][tag].items():
            L.append(f"| {nm} | {e['n']} | {q(e['shortfall_w_p10_25_50_75_90'])} | {e['fineD_x_w_p50']:.2f} | {e['contour5_max_w_p50']:.2f} ({e['contour5_n']}) | "
                     f"{E.fsh(e['rescue']['cf_T0'])} | {E.fsh(e['rescue']['cf_alpha0'])} | {E.fsh(e['rescue']['cf_floor0'])} | {E.fsh(e['rescue']['cf_floor0_finite'])} |")
        L += ["", "### 4. Coarse-gate losses", "",
              "| population | n | coarse D at X, p10 / p50 / p90 | max within 3 px | Chebyshev distance, fine candidate → nearest coarse edge (support ≤ 3), p10 / p50 / p90 | fine D > 2 sustained ≥ 16 px | ≥ 32 px |",
              "|---|---|---|---|---|---|---|"]
        for nm, e in res["coarse"][tag].items():
            L.append(f"| {nm} | {e['n']} | {q(e['coarseD_x_w_p10_50_90'])} | {q(e['coarseD_max3_w_p10_50_90'])} | {q(e['cheb_fcand_w_p10_50_90'], '{:.0f}')} | "
                     f"{E.fsh(e['sustained16'])} | {E.fsh(e['sustained32'])} |")
        L += ["", "**Material survives in N but the pair is relaxed** (distance of the relaxing illumination pixels to the final material; removal radius 2 px):", ""]
        for nm, e in res["subtraction"][tag].items():
            L.append(f"- {nm}: n {e['n']}, weighted p10 / p50 / p90 {q(e['dist_w_p10_50_90'], '{:.1f}')} px")
        ge = res["geometry"][tag]
        L += ["", "### 5. Measurement geometry at the crossing pixel", "",
              "| population | n | incumbent D (max over 8 orientations), p50 | normal-constrained D, p50 | angle D-max orientation vs normal, p25 / p50 / p75 (°) | angle > 22.5° | incumbent D > 2 | normal D > 2 |",
              "|---|---|---|---|---|---|---|---|"]
        for nm, e in ge.items():
            if nm == "auc_lightness_m_vs_i":
                continue
            L.append(f"| {nm} | {e['n']} | {e['D_inc_w_p50']:.2f} | {e['D_norm_w_p50']:.2f} | {q(e['angle_w_p25_50_75'], '{:.1f}')} | "
                     f"{E.fsh(e['share_angle_gt_22'])} | {E.fsh(e['share_inc_gt2'])} | {E.fsh(e['share_norm_gt2'])} |")
        a = ge["auc_lightness_m_vs_i"]
        f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
        f3s = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
        L += ["", f"**AUC, lightness-like m vs i** ({a['n_pos']} / {a['n_neg']}; P(D of m > D of i)):", "",
              "| weighting | incumbent D | normal-constrained D | paired ΔAUC (normal − incumbent) |", "|---|---|---|---|"]
        for k in ("weighted", "unweighted"):
            L.append(f"| {k} | {f3(a[k]['incumbent'])} | {f3(a[k]['normal'])} | {f3s(a[k]['delta_normal_minus_incumbent'])} |")
        L.append("")
    (OUT / "partG.md").write_text("\n".join(L), encoding="utf-8")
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
