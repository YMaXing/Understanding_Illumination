#!/usr/bin/env python3
"""Study 3, arm-B round 2 (owner, 2026-11-13): diagnostics and declared variants on the 25 development images
(descriptive; thresholds declared, not tuned; mask changes, so pass/fail D primary and continuous D secondary).

    illumination_edge/run.sh armb2.py compute [--workers 5]   # per-image masks, attributions, stretches -> outputs/armb2/
    illumination_edge/run.sh armb2.py report                   # -> walkthrough/armb2/report.md

Part B
  3  Mixed contours: for variants (i) and (ii) (precision_char.py definitions), every i / b pair relaxed under the base
     and not under the variant is attributed to the dropped units (contours for (i), sections for (ii)) that held
     the nearest detection of its relaxing zone pixels. A unit is "mixed" if it also carries an m pair or another
     b pair (a pair carries a unit if the nearest detection of one of its relaxing zone pixels lies in the unit).
     Share of the recall cost (|s(4)|-weighted) on mixed units.
  4  Shadows near material edges: i / b pairs whose located edge is within 8 px of a frozen material edge, and the
     i / b pairs lost by (ii) on step - material (precision_char variants.json): counts, recall-weight shares, |s(4)|
     quantiles, distance bins, thin flag (walkthrough.thin_of) and band width, transition width, geometry cover by
     channel now and with the Laplacian restricted, R-COINC flags; 084 separately.
Part C (each vs step - material and vs its own base; D(0.25) / D(0.5) with CIs; recall by |dpar| bin; harm by class;
with and without 084)
  5  H29h: H29 whose coarse hysteresis also accepts a coarse candidate component (coarse NMS > lo, 8-connected) that
     overlaps a strong fine seed: a fine NMS pixel above lo with fine strength >= 8, dilated 3 x 3 (coarse edges =
     the detector's own coarse edges plus seeded candidate components of >= 10 px). Arm-B cases recovered.
  6  Continuation override: on a base (step - material or H29) with material edges M, the subtracted raw-step pixels
     (within 2 px of M) form gaps (8-connected). A gap is not subtracted (restored) if it touches (3 x 3) a base-mask
     contour of >= 16 px with extended continuation (study1c.continuation from the contour pixel nearest its centroid:
     crosses a material edge or a strong raw edge with a constant along-ISD step within 20 % for >= 16 px each side).
     Recall gain (i+b, b alone), R-COINC misses recovered, confusion cost by class.
  7  Conditional on item 3 (>= 50 % of the cost on mixed units): (ii) per section (contours split at junctions, then
     runs of 12 px, each judged on its own local median evidence).
  8  Along-boundary decomposition: on each base's material contours that carry a step detection (raw step within 2 px),
     pixels ordered along the contour (geodesic double sweep); step vector across the contour (log-RGB means at 3-6 px
     along the contour normal, both sides) per pixel; windows of 12 consecutive pixels (stride 3), median vector;
     reference = the contour's lowest-dpar window; a window is marked if dpar >= dpar_ref + 0.5 s_cal (study1c's
     per-image calibrated shadow step) and |dperp - dperp_ref| <= 0.2 dperp_ref. A pair is on a marked stretch if its
     located edge is within 3 px of a marked window's pixels. For b pairs, also whether the same contour has an
     unshadowed window (dpar <= dpar_ref + 0.25 s_cal) within 50 px.
  9  Conditional on item 8 (>= 30 % of b pairs and <= 5 % of m pairs marked): do not subtract step pixels within 2 px of
     marked stretches.
"""

import argparse
import json
import multiprocessing
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import precision_char as PC
import study1b_cues as S1
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "armb2"
DOC = HERE / "walkthrough" / "armb2"
SEED_FINE, NEAR_MAT, WIN, STRIDE, MARK_K, PERP_TOL, UNSH_K, UNSH_R = 8.0, 8.0, 12, 3, 0.5, 0.2, 0.25, 50.0
ST8 = np.ones((3, 3))


def cells_of(mask, desc, pairs, gw):
    import candidates_v2 as CV
    import major_edges as MJ
    import validation as V
    wi = CV.w_illum(mask, 2.0, 1.0)
    lg = MJ.long_only(mask, 16)
    if mask.any():
        _, (ir, ic) = ndi.distance_transform_edt(~mask, return_indices=True)
        nl = lg[ir, ic]
    else:
        ir = ic = None
        nl = np.zeros(mask.shape, bool)
    c, near = {}, {}
    for t, r in desc.items():
        zr, zc, _, _ = V.band(pairs[t], mask.shape, r["edge_pos"])
        w_, n_l, g_ = wi[zr, zc].astype(np.float64), nl[zr, zc], gw[zr, zc] >= 0.5
        rel = w_ < 0.5
        c[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & n_l).any()), harm=bool((rel & g_).any()),
                    relax=float(np.mean(1 - w_)) if len(w_) else 0.0, relax_long=float(np.mean((1 - w_) * n_l)) if len(w_) else 0.0)
        if ir is not None and rel.any():
            near[t] = np.unique(ir[zr[rel], zc[rel]] * mask.shape[1] + ic[zr[rel], zc[rel]])
        else:
            near[t] = np.zeros(0, np.int64)
    return c, near


def variant_units(mask, mat, D, kind):
    """(new mask, unit label image of dropped units) for (i) contours / (ii) sections (precision_char thresholds)."""
    if kind == "i":
        lab, n = ndi.label(mask, structure=ST8)
    else:
        if not mat.any() or not mask.any():
            return mask.copy(), np.zeros(mask.shape, np.int32)
        dist, (ir, ic) = ndi.distance_transform_edt(~mat, return_indices=True)
        om, ot = PC.orientation(mask), PC.orientation(mat)
        dth = np.abs(((om - ot[ir, ic]) + np.pi / 2) % np.pi - np.pi / 2)
        lab, n = ndi.label(mask & (dist <= PC.PAR_DIST) & (np.degrees(dth) < PC.PAR_ANG), structure=ST8)
    if not n:
        return mask.copy(), np.zeros(mask.shape, np.int32)
    med = np.asarray(ndi.median(np.nan_to_num(D, nan=0.0), lab, index=np.arange(1, n + 1)))
    drop = np.concatenate([[False], med >= PC.EV_THR])
    units = np.where(drop[lab], lab, 0).astype(np.int32)
    return mask & ~drop[lab], units


def variant_ii_runs(mask, mat, D):
    """Item 7: (ii) per section: candidate pixels as (ii), split at junctions (pixels with > 2 candidate neighbours
    removed), then into runs of 12 px along each piece (geodesic order); each run judged on its own median evidence."""
    if not mat.any() or not mask.any():
        return mask.copy()
    dist, (ir, ic) = ndi.distance_transform_edt(~mat, return_indices=True)
    om, ot = PC.orientation(mask), PC.orientation(mat)
    dth = np.abs(((om - ot[ir, ic]) + np.pi / 2) % np.pi - np.pi / 2)
    cand = mask & (dist <= PC.PAR_DIST) & (np.degrees(dth) < PC.PAR_ANG)
    nb = ndi.convolve(cand.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - cand
    piece = cand & ~(nb > 2)
    lab, n = ndi.label(piece, structure=ST8)
    out = mask.copy()
    Dz = np.nan_to_num(D, nan=0.0)
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        rr, cc = np.nonzero(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        order = geo_order(rr, cc)
        for j in range(0, len(order), WIN):
            idx = order[j:j + WIN]
            if np.median(Dz[rr[idx], cc[idx]]) >= PC.EV_THR:
                out[rr[idx], cc[idx]] = False
    return out


def geo_order(rr, cc):
    """Pixel order along an 8-connected pixel set: BFS from the farthest pixel of a first sweep (double sweep)."""
    pts = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rr, cc))}

    def bfs(src):
        d = {src: 0}
        q = deque([src])
        while q:
            p = q.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    x = (p[0] + dr, p[1] + dc)
                    if x in pts and x not in d:
                        d[x] = d[p] + 1
                        q.append(x)
        return d
    start = next(iter(pts))
    d1 = bfs(start)
    far = max(d1, key=d1.get)
    d2 = bfs(far)
    rest = [p for p in pts if p not in d2]
    return np.array([pts[p] for p in sorted(d2, key=d2.get)] + [pts[p] for p in rest], dtype=np.int64)


def cont_ctx(img, isd, raw, mat, lp, L2):
    """study1c's continuation context (study1c._one, same formulas), for a given material mask."""
    import importance as IM
    import study1c as S1C
    H, Wd = raw.shape
    gy, gx = np.gradient(L2)
    theta = np.arctan2(gy, gx)
    gmag = np.hypot(gy, gx) + 1e-12
    ny, nx = gy / gmag, gx / gmag
    rr, cc = np.nonzero(raw)
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny[rr, cc], cc + sgn * d * nx[rr, cc]], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    step = np.full((H, Wd), np.nan)
    step[rr, cc] = np.abs(((side[1] - side[-1]) * isd[rr, cc]).sum(1))
    con = np.abs(ndi.map_coordinates(L2, [rr + 3 * ny[rr, cc], cc + 3 * nx[rr, cc]], order=1, mode="nearest") -
                 ndi.map_coordinates(L2, [rr - 3 * ny[rr, cc], cc - 3 * nx[rr, cc]], order=1, mode="nearest"))
    strong = np.zeros((H, Wd), bool)
    strong[rr[con >= np.log(1.25)], cc[con >= np.log(1.25)]] = True
    junc = np.zeros((H, Wd), bool)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            sh_s = np.zeros((H, Wd), bool)
            sh_t = np.zeros((H, Wd))
            ys, yd = slice(max(dr, 0), H + min(dr, 0)), slice(max(-dr, 0), H + min(-dr, 0))
            xs, xd = slice(max(dc, 0), Wd + min(dc, 0)), slice(max(-dc, 0), Wd + min(-dc, 0))
            sh_s[yd, xd] = strong[ys, xs]
            sh_t[yd, xd] = theta[ys, xs]
            junc |= raw & sh_s & (S1C.angdiff(sh_t, theta) >= np.radians(30))
    return dict(raw=raw, mat=mat, matd=C.dist_to(mat), step=step, theta=theta, strong=strong, junc=junc, cont_cache={})


def override(base, raw, mat, ctx):
    """Item 6: restore subtracted gaps touching a base contour (>= 16 px) with extended continuation."""
    import study1c as S1C
    gaps = raw & (C.dist_to(mat) <= 2) & ~base
    lab, n = ndi.label(base, structure=ST8)
    if not n:
        return base.copy(), 0, 0
    szs = np.bincount(lab.ravel(), minlength=n + 1)
    near_gap = cv2.dilate(gaps.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cand = np.unique(lab[near_gap & base])
    cont = np.zeros(n + 1, bool)
    objs = ndi.find_objects(lab)
    for k in cand:
        if k == 0 or szs[k] < 16:
            continue
        sl = objs[k - 1]
        rr, cc = np.nonzero(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        j = int(np.argmin(np.hypot(rr - rr.mean(), cc - cc.mean())))
        m_, r_ = S1C.continuation((int(rr[j]), int(cc[j])), ctx)
        cont[k] = bool(m_ or r_)
    glab, gn = ndi.label(gaps, structure=ST8)
    contm = cont[lab] & base
    touch = cv2.dilate(contm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    keep = np.unique(glab[touch & gaps])
    keep = keep[keep > 0]
    restored = np.isin(glab, keep)
    return base | restored, int(cont.sum()), int(restored.sum())


def stretches(mat, raw, lp, isd, s_cal):
    """Item 8: marked / unshadowed window pixels on material contours that carry a step detection."""
    H, Wd = mat.shape
    near_step = C.dist_to(raw) <= 2
    lab, n = ndi.label(mat, structure=ST8)
    ori = PC.orientation(mat)
    marked = np.zeros((H, Wd), bool)
    unsh = np.zeros((H, Wd), bool)
    info = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        rr, cc = np.nonzero(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        if len(rr) < WIN or not near_step[rr, cc].any():
            continue
        order = geo_order(rr, cc)
        rr, cc = rr[order], cc[order]
        th = ori[rr, cc]                                      # tangent (x, y) = (cos th, sin th); normal (row, col) = (cos th, -sin th)
        nr, nc = np.cos(th), -np.sin(th)
        side = {}
        for sg in (1, -1):
            acc = 0
            for d in (3, 4, 5, 6):
                acc = acc + np.stack([ndi.map_coordinates(lp[..., ch], [rr + sg * d * nr, cc + sg * d * nc], order=1, mode="nearest") for ch in range(3)], 1)
            side[sg] = acc / 4
        dd = side[1] - side[-1]
        u = isd[rr, cc]
        W_ = []
        for j in range(0, max(len(rr) - WIN + 1, 1), STRIDE):
            v = np.median(dd[j:j + WIN], 0)
            uu = np.median(u[j:j + WIN], 0)
            uu /= max(np.linalg.norm(uu), 1e-12)
            par = abs(float(v @ uu))
            perp = float(np.linalg.norm(v - (v @ uu) * uu))
            W_.append((j, par, perp))
        if not W_:
            continue
        j0, p0, q0 = min(W_, key=lambda x: x[1])
        mk = [(j, p, q) for j, p, q in W_ if p >= p0 + MARK_K * s_cal and abs(q - q0) <= PERP_TOL * q0]
        un = [(j, p, q) for j, p, q in W_ if p <= p0 + UNSH_K * s_cal]
        for j, _, _ in mk:
            marked[rr[j:j + WIN], cc[j:j + WIN]] = True
        for j, _, _ in un:
            unsh[rr[j:j + WIN], cc[j:j + WIN]] = True
        info.append(dict(n=int(len(rr)), windows=len(W_), marked=len(mk)))
    return marked, unsh, lab, info


def _image(job):
    cv2.setNumThreads(1)
    import importance as IM
    import make_benchmark as MB
    s, stem, s_cal, b_t = job
    cfg = W.set_config(s)
    desc = {str(r["t"]): r for r in json.loads(dict(PC.SETS)[s].read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    sm, mat = det["illum"].astype(bool), det["material"].astype(bool)
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    fine, Sc = me["fine"].astype(np.float32), me["coarse"].astype(np.float32)
    fcand, ccand = sp["fcand"].astype(bool), sp["ccand"].astype(bool)
    support = sp["support"].astype(bool)
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)

    def mat_from(sup):
        pre = fcand & (sup | (fine >= 2 * W.HI))
        lab_, n_ = ndi.label(pre, structure=ST8)
        ln = np.bincount(lab_.ravel(), minlength=n_ + 1)
        ln[0] = 0
        return pre & (ln >= 10)[lab_]
    mat29 = mat_from(support)
    h29 = raw & ~(C.dist_to(mat29) <= 2)
    # ---- item 5: coarse hysteresis seeded by strong fine edges
    clab, cn = ndi.label(ccand, structure=ST8)
    reach = np.zeros(cn + 1, bool)
    reach[np.unique(clab[ccand & (Sc > W.HI)])] = True
    clen = np.bincount(clab.ravel(), minlength=cn + 1)
    long_ = clen >= 10
    reach[0] = long_[0] = False
    ce0 = (reach & long_)[clab]
    ce_det = me["coarse_edges"].astype(bool)
    chk_coarse = int((ce0 ^ ce_det).sum())                 # px differing (float16 cache of the coarse strength at hi)
    seed = cv2.dilate((fcand & (fine >= SEED_FINE)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seeded = np.zeros(cn + 1, bool)
    seeded[np.unique(clab[ccand & seed])] = True
    seeded[0] = False
    ce1 = ce_det | (seeded & long_)[clab]                  # the detector's coarse edges plus seeded long candidate components
    sup1 = cv2.dilate(ce1.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    mat29h = mat_from(sup1)
    h29h = raw & ~(C.dist_to(mat29h) <= 2)
    masks = {"SM": sm, "H29": h29, "H29h": h29h}
    # ---- variants (i) / (ii) with units (item 3), (ii) per section (item 7)
    units = {}
    for bn, base, bmat in (("SM", sm, mat), ("H29", h29, mat29)):
        Db = PC.evidence_px(base, lp, isd, L2)
        for kind in ("i", "ii"):
            m_, u_ = variant_units(base, bmat, Db, kind)
            masks[f"{bn} + ({kind})"] = m_
            units[f"{bn} + ({kind})"] = u_
        masks[f"{bn} + (ii) per section"] = variant_ii_runs(base, bmat, Db)
    # ---- item 6: continuation override
    ov_info = {}
    for bn, base, bmat in (("SM", sm, mat), ("H29", h29, mat29)):
        ctx = cont_ctx(img, isd, raw, bmat, lp, L2)
        masks[f"{bn} + override"], nc_, nr_ = override(base, raw, bmat, ctx)
        ov_info[bn] = dict(contours_with_continuation=nc_, restored_px=nr_)
    # ---- item 8 / 9: along-boundary stretches
    st_info, pair_st = {}, {}
    for bn, base, bmat in (("SM", sm, mat), ("H29", h29, mat29)):
        mk, un, mlab, inf = stretches(bmat, raw, lp, isd, s_cal)
        st_info[bn] = dict(contours=len(inf), windows=int(sum(x["windows"] for x in inf)), marked=int(sum(x["marked"] for x in inf)),
                           marked_px=int(mk.sum()))
        dm = C.dist_to(mk) if mk.any() else np.full((H, Wd), np.inf)
        for t, r in desc.items():
            if r["type"] not in ("b", "m"):
                continue
            a_, b_, Lg, uu = W.geo(pairs[t])
            ep = a_ + r["edge_pos"] * uu
            er, ec = int(np.clip(round(ep[0]), 0, H - 1)), int(np.clip(round(ep[1]), 0, Wd - 1))
            on = bool(dm[er, ec] <= 3)
            un_near = None
            if r["type"] == "b":
                r0, r1, c0, c1 = max(er - 3, 0), er + 4, max(ec - 3, 0), ec + 4
                ks = np.unique(mlab[r0:r1, c0:c1])
                ks = ks[ks > 0]
                if len(ks):
                    rr_, cc_ = np.nonzero(np.isin(mlab, ks) & un)
                    un_near = bool(len(rr_) and (np.hypot(rr_ - er, cc_ - ec) <= UNSH_R).any())
            pair_st.setdefault(bn, {})[t] = dict(on_marked=on, unshadowed_within50=un_near)
        restore = raw & (C.dist_to(bmat) <= 2) & ~base & (C.dist_to(mk) <= 2 if mk.any() else np.zeros((H, Wd), bool))
        masks[f"{bn} + stretch keep"] = base | restore
    # ---- cells and attributions
    cells, near = {}, {}
    for nm, m_ in masks.items():
        cells[nm], nr = cells_of(m_, desc, pairs, gw)
        if nm in ("SM", "H29"):
            near[nm] = nr
    attrib = {}
    for vn, u_ in units.items():
        bn = vn.split(" + ")[0]
        uf = u_.ravel()
        carried = defaultdict(set)                 # unit -> pairs carried
        pu = {}
        for t, idx in near[bn].items():
            us = set(int(x) for x in uf[idx] if x > 0)
            pu[t] = sorted(us)
            for x in us:
                carried[x].add(t)
        attrib[vn] = dict(pair_units=pu, unit_pairs={str(k): sorted(v) for k, v in carried.items()})
    px = {nm: int(m_.sum()) for nm, m_ in masks.items()}
    return s, stem, cells, attrib, px, dict(coarse_check=chk_coarse, override=ov_info, stretches=st_info), pair_st


def cmd_compute(a):
    OUT.mkdir(parents=True, exist_ok=True)
    Z = json.loads((C.OUT / "study1c" / "data.json").read_text())
    sc = {k: v["s_cal"] for k, v in Z.items()}
    pooled = float(np.median([v for v in sc.values() if v]))
    jobs = [(s, st, sc.get(f"{s}|{st}") or pooled, None) for s, _ in PC.SETS for st in W.set_config(s)["stems"]]
    res = dict(cells={}, attrib={}, px={}, info={}, stretch_pairs={}, s_cal=sc, s_cal_pooled=pooled)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for s, st, cells, attrib, px, info, pst in ex.map(_image, jobs):
            k = f"{s}|{st}"
            for nm, c in cells.items():
                res["cells"].setdefault(nm, {}).update(c)
            res["attrib"][k], res["px"][k], res["info"][k] = attrib, px, info
            for bn, v in pst.items():
                res["stretch_pairs"].setdefault(bn, {}).update(v)
            print("armb2", k, "coarse check", info["coarse_check"], flush=True)
    (OUT / "data.json").write_text(json.dumps(res))


# ---------------------------------------------------------------- report
def cmd_report(a):
    import bundle_v2 as BV
    import study1c as S1C
    import study1d as S1D
    DOC.mkdir(parents=True, exist_ok=True)
    X = json.loads((OUT / "data.json").read_text())
    V1 = json.loads((PC.OUT / "variants.json").read_text())["cells"]
    cells = X["cells"]
    Z, desc0, keys, by_img = BV.dev_load()
    Rd, K, _ = PC.load_all()
    armB = {t for t, v in PC.arms_of(K, Rd).items() if v == "B"}
    G = PC.GLOSSY
    sc_all = (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]),
              ("pooled", keys), ("pooled excl. 084", [k for k in keys if G not in k]))
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    w4 = lambda t: Rd[t]["w4"]
    L = ["# Study 3, arm-B round 2: diagnostics and declared variants (25 development images; descriptive; nothing tuned)", "",
         "Definitions: `armb2.py` docstring. Weight-form cells from the frozen soft map 2 / 1 and study1c's zones. "
         f"Check: coarse hysteresis rebuilt from the cache reproduces the detector's coarse edges on "
         f"{sum(v['coarse_check'] == 0 for v in X['info'].values())} / {len(X['info'])} images (others differ by "
         f"{', '.join(str(v['coarse_check']) for v in X['info'].values() if v['coarse_check'])} px: the cache stores the coarse strength in float16); "
         f"H29h therefore adds seeded components to the detector's own coarse edges, so with the seed rule off it is the detector exactly; the rebuilt step − material and H29 cells equal "
         f"precision_char's (mismatches: SM {sum(cells['SM'][t] != V1['SM'][t] for t in V1['SM'])}, H29 {sum(cells['H29'][t] != V1['H29'][t] for t in V1['H29'])}).", ""]
    # ---------------- item 3
    L += ["## Part B, item 3: recall cost of (i) / (ii) on mixed contours", "",
          "Lost i / b pair: relaxed under the base, not under the variant. Its cost goes to the dropped units holding the nearest "
          "detection of its relaxing zone pixels; a unit is mixed if it also carries an m pair or another b pair.", "",
          "| variant | scope | lost i/b pairs | cost (\\|s\\|-weighted) | on mixed units: pairs / cost share | mixed via m pairs / via b pairs only | lost pairs with no dropped unit found |",
          "|---|---|---|---|---|---|---|"]
    mixed_share = {}
    for vn in ("SM + (i)", "SM + (ii)", "H29 + (i)", "H29 + (ii)"):
        bn = vn.split(" + ")[0]
        for scn, ks in (("pooled", keys), ("pooled excl. 084", [k for k in keys if G not in k])):
            lost, mixed, via_m, via_b, none_ = [], [], 0, 0, 0
            for k in ks:
                at = X["attrib"][k][vn]
                for r in by_img[k]:
                    t = r["t"]
                    if r["type"] == "m" or not (cells[bn][t]["wrel"] and not cells[vn][t]["wrel"]):
                        continue
                    lost.append(t)
                    us = at["pair_units"].get(t, [])
                    if not us:
                        none_ += 1
                        continue
                    others = {p for u in us for p in at["unit_pairs"].get(str(u), []) if p != t}
                    hm = any(Rd[p]["type"] == "m" for p in others)
                    hb = any(Rd[p]["type"] == "b" for p in others)
                    if hm or hb:
                        mixed.append(t)
                        via_m += hm
                        via_b += (hb and not hm)
            cs = sum(w4(t) for t in lost)
            share = sum(w4(t) for t in mixed) / max(cs, 1e-12)
            mixed_share[(vn, scn)] = share
            L.append(f"| {vn} | {scn} | {len(lost)} | {cs:.1f} | {len(mixed)} / {share:.2f} | {via_m} / {via_b} | {none_} |")
    run7 = mixed_share[("SM + (ii)", "pooled")] >= 0.5 or mixed_share[("H29 + (ii)", "pooled")] >= 0.5
    L += ["", f"Item 7 condition (≥ 50 % of (ii)'s cost on mixed units, pooled): SM {mixed_share[('SM + (ii)', 'pooled')]:.2f}, "
          f"H29 {mixed_share[('H29 + (ii)', 'pooled')]:.2f} → **{'met: item 7 reported below' if run7 else 'not met: item 7 not run (computed, not reported)'}**.", ""]
    # ---------------- item 4
    PP = json.loads((PC.OUT / "per_pair.json").read_text())
    pp = {t: o for v in PP.values() for t, o in v["pairs"].items()}
    IB = [r for k in keys for r in by_img[k] if r["type"] != "m"]
    tot = sum(r["w4"] for r in IB)
    near = [r for r in IB if pp[r["t"]].get("final_dist_px") is not None and pp[r["t"]]["final_dist_px"] <= NEAR_MAT]
    lost2 = [r for r in IB if V1["SM"][r["t"]]["wrel"] and not V1["SM + (ii)"][r["t"]]["wrel"]]
    q = lambda v: " / ".join(f"{x:.2f}" for x in np.percentile(v, [10, 50, 90])) if len(v) else "–"

    def desc_rows(nm, Y):
        D_ = [Rd[r["t"]] for r in Y]
        wy = sum(r["w4"] for r in Y)
        dist = [pp[r["t"]].get("final_dist_px") for r in Y]
        db = Counter("0–2" if d is not None and d <= 2 else "2–4" if d is not None and d <= 4 else "4–8" if d is not None and d <= 8 else "> 8" for d in dist)
        thin = [bool(W.thin_of(d)) for d in D_]
        cov = [bool(d.get("geom_zone")) for d in D_]
        cov_nl = [bool(d.get("geom_zone_nolap")) for d in D_]
        ch = Counter(c for d in D_ for c in (d.get("geom_channels") or []))
        coinc = sum("R-COINC" in (d.get("flags") or []) or d.get("class") == "R-COINC" for d in D_)
        par = sum("P-PARALLEL" in (d.get("flags") or []) for d in D_)
        major = sum(r["w4"] for r, th_, cv in zip(Y, thin, cov) if not th_ and not cv)
        thin_w = sum(r["w4"] for r, th_ in zip(Y, thin) if th_)
        cov_w = sum(r["w4"] for r, th_, cv in zip(Y, thin, cov) if cv and not th_)
        return [f"**{nm}:** {len(Y)} pairs (i {sum(d['type'] == 'i' for d in D_)}, b {sum(d['type'] == 'b' for d in D_)}); recall weight "
                f"{wy:.1f} = **{wy / tot:.3f}** of all i+b weight ({tot:.1f}).",
                f"- |s(4)| p10 / median / p90: {q([r['w4'] for r in Y])} (all shadows: {q([r['w4'] for r in IB])}).",
                f"- Distance from the located edge to the frozen material edge: " + ", ".join(f"{b_} px {db[b_]}" for b_ in ("0–2", "2–4", "4–8", "> 8")) + ".",
                f"- Thin band (walkthrough.thin_of): {sum(thin)} pairs; band width (fit) p10 / median / p90: {q([d['band_w_fit'] for d in D_ if d.get('band_w_fit') is not None])} px; "
                f"transition width p10 / median / p90: {q([pp[r['t']]['width'] for r in Y if pp[r['t']].get('width') is not None])} px.",
                f"- Geometry cover (w < 0.5 in the zone) now: {sum(cov)} pairs (channels: " + ", ".join(f"{c} {n}" for c, n in ch.most_common()) +
                f"); with the Laplacian restricted (depth and fold only): {sum(cov_nl)}.",
                f"- R-COINC flags: {coinc}; P-PARALLEL: {par} (an m-pair class, so it never applies to i / b pairs).",
                f"- **Weight split:** major (not thin, not geometry-covered) {major / max(wy, 1e-12):.2f}; thin {thin_w / max(wy, 1e-12):.2f}; "
                f"not thin but geometry-covered {cov_w / max(wy, 1e-12):.2f}.", ""]
    L += ["## Part B, item 4: shadows near material edges (descriptive)", ""]
    for nm, Y in (("i / b pairs within 8 px of a frozen material edge (all 25 images)", near),
                  ("same, excluding 084", [r for r in near if Rd[r["t"]]["image"] != G]),
                  ("same, 084 only", [r for r in near if Rd[r["t"]]["image"] == G]),
                  ("i / b pairs lost by (ii) on step − material (all 25 images)", lost2),
                  ("lost by (ii), excluding 084", [r for r in lost2 if Rd[r["t"]]["image"] != G]),
                  ("lost by (ii), 084 only", [r for r in lost2 if Rd[r["t"]]["image"] == G])):
        L += desc_rows(nm, Y)
    # ---------------- Part C tables
    names = {"SM": "step − material"}

    def part_c(title, comps, recall_arms, extra=None):
        out = [f"## {title}", "", "| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for nm, ref in comps:
            for scn, ks in sc_all:
                R_ = [r for k in ks for r in by_img[k]]
                o = S1C.stats(R_, cells[nm], cells[ref], ks)
                l25, l5 = S1D.loo(by_img, ks, cells[nm], cells[ref], 0.25), S1D.loo(by_img, ks, cells[nm], cells[ref], 0.5)
                co = PC.cstats(by_img, ks, cells[nm], cells[ref])
                out.append(f"| {nm} | {names.get(ref, ref)} | {scn} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | "
                           f"{fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} | {fm(co[0.25])} | {fm(co[0.5])} |")
        for scn, ks in (("pooled", keys), ("pooled excl. 084", [k for k in keys if G not in k])):
            R_ = [r for k in ks for r in by_img[k]]
            IB_ = [r for r in R_ if r["type"] != "m"]
            M_ = [r for r in R_ if r["type"] == "m" and Rd[r["t"]].get("failure") == "precision"]
            out += ["", f"Recall change by |dpar| bin ({scn}; |s|-weighted share of i+b pairs; gain = relaxed under the arm and not the "
                    f"reference, cost = the reverse):", "",
                    "| arm | vs | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'} gain / cost" for lo, hi in PC.DBINS) + " | i+b gain / cost |",
                    "|---|---|" + "---|" * (len(PC.DBINS) + 1)]
            for nm, ref in recall_arms:
                ca, cr = cells[nm], cells[ref]
                def gc(Y):
                    wy = max(sum(r["w4"] for r in Y), 1e-12)
                    g_ = sum(r["w4"] for r in Y if ca[r["t"]]["wrel"] and not cr[r["t"]]["wrel"]) / wy
                    c_ = sum(r["w4"] for r in Y if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / wy
                    return f"{g_:.3f} / {c_:.3f}"
                bins = [gc([r for r in IB_ if np.isfinite(Rd[r["t"]]["dpar"]) and lo <= abs(Rd[r["t"]]["dpar"]) < hi]) for lo, hi in PC.DBINS]
                out.append(f"| {nm} | {names.get(ref, ref)} | " + " | ".join(bins) + f" | {gc(IB_)} |")
            cls = sorted({Rd[r["t"]]["class"] or "–" for r in M_})
            out += ["", f"Weight-rule harm by primary class ({scn}; |s|-weighted, reference → arm):", "",
                    "| arm | vs | " + " | ".join(cls) + " | all |", "|---|---|" + "---|" * (len(cls) + 1)]
            for nm, ref in recall_arms:
                ca, cr = cells[nm], cells[ref]
                def hm(Y):
                    h0 = sum(r["w4"] for r in Y if cr[r["t"]]["harm"])
                    h1 = sum(r["w4"] for r in Y if ca[r["t"]]["harm"])
                    return f"{h0:.1f} → {h1:.1f}" if (h0 or h1) else "0"
                out.append(f"| {nm} | {names.get(ref, ref)} | " + " | ".join(hm([r for r in M_ if (Rd[r['t']]['class'] or '–') == c]) for c in cls) + f" | {hm(M_)} |")
        if extra:
            out += [""] + extra
        return out + [""]

    # item 5
    B_ = [t for t in armB]
    rec = lambda nm, ref: [t for t in B_ if cells[ref][t]["wrel"] and not cells[nm][t]["wrel"]]
    ex5 = [f"Arm-B cases (220, anchors excluded) no longer relaxed: H29h vs step − material {len(rec('H29h', 'SM'))} "
           f"(harmful {sum(Rd[t]['harm_weight'] for t in rec('H29h', 'SM'))}); vs H29 {len(rec('H29h', 'H29'))} "
           f"(harmful {sum(Rd[t]['harm_weight'] for t in rec('H29h', 'H29'))}); H29 vs step − material {len(rec('H29', 'SM'))}. "
           f"By stage (trace): " + ", ".join(f"{k} {v}" for k, v in Counter(PC.lost_stage(Rd[t]) for t in rec('H29h', 'H29')).most_common()) + ".",
           f"Step-mask pixels: H29 {sum(v['H29'] for v in X['px'].values())}, H29h {sum(v['H29h'] for v in X['px'].values())}."]
    L += part_c("Part C, item 5: H29h (coarse hysteresis seeded by strong fine edges)", [("H29h", "SM"), ("H29h", "H29"), ("H29", "SM")],
                [("H29h", "SM"), ("H29h", "H29"), ("H29", "SM")], ex5)
    # item 6
    ex6 = []
    for bn in ("SM", "H29"):
        nm = f"{bn} + override"
        IBr = [r for k in keys for r in by_img[k] if r["type"] != "m"]
        gain = [r for r in IBr if cells[nm][r["t"]]["wrel"] and not cells[bn][r["t"]]["wrel"]]
        gb = [r for r in gain if r["type"] == "b"]
        coinc = [r for r in gain if "R-COINC" in (Rd[r["t"]].get("flags") or [])]
        allcoinc = [r for r in IBr if "R-COINC" in (Rd[r["t"]].get("flags") or []) and not cells[bn][r["t"]]["wrel"]]
        bt = [r for r in IBr if r["type"] == "b"]
        inf = [v["override"][bn] for v in X["info"].values()]
        ex6 += [f"**{nm}:** contours with extended continuation {sum(i['contours_with_continuation'] for i in inf)}, restored pixels "
                f"{sum(i['restored_px'] for i in inf)}. i+b recall gained {len(gain)} pairs (|s|-weighted {sum(r['w4'] for r in gain) / tot:.3f} of i+b "
                f"weight); b alone {len(gb)} of {len(bt)} b pairs ({sum(r['w4'] for r in gb) / max(sum(r['w4'] for r in bt), 1e-12):.3f} of b weight); "
                f"R-COINC misses recovered {len(coinc)} of {len(allcoinc)} still missed under {names.get(bn, bn)}.", ""]
    L += part_c("Part C, item 6: continuation override in the subtraction", [("SM + override", "SM"), ("H29 + override", "SM"), ("H29 + override", "H29")],
                [("SM + override", "SM"), ("H29 + override", "H29")], ex6)
    # item 7
    if run7:
        L += part_c("Part C, item 7: (ii) per section (junction split, 12 px runs)", [("SM + (ii) per section", "SM"), ("H29 + (ii) per section", "SM"),
                    ("H29 + (ii) per section", "H29")], [("SM + (ii) per section", "SM"), ("H29 + (ii) per section", "H29")])
    # item 8
    L += ["## Part B / C, item 8: along-boundary decomposition (diagnostic)", "",
          f"s_cal per image from study1c (pooled fallback {X['s_cal_pooled']:.3f}); windows of {WIN} px, stride {STRIDE}; marked if dpar ≥ "
          f"dpar_ref + {MARK_K:g} s_cal and |dperp − dperp_ref| ≤ {PERP_TOL:g} dperp_ref.", "",
          "| base material | scope | contours with a step | windows | marked windows | b pairs on marked stretches | m pairs on marked stretches | confused m on marked | b pairs with an unshadowed window ≤ 50 px |",
          "|---|---|---|---|---|---|---|---|---|"]
    cond9 = {}
    for bn in ("SM", "H29"):
        P_ = X["stretch_pairs"][bn]
        for scn, ks in (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]), ("pooled", keys)):
            ts = [r["t"] for k in ks for r in by_img[k] if r["t"] in P_]
            bs = [t for t in ts if Rd[t]["type"] == "b"]
            ms = [t for t in ts if Rd[t]["type"] == "m"]
            mc = [t for t in ms if Rd[t].get("failure") == "precision"]
            inf = [X["info"][k]["stretches"][bn] for k in ks]
            fb = sum(P_[t]["on_marked"] for t in bs) / max(len(bs), 1)
            fmk = sum(P_[t]["on_marked"] for t in ms) / max(len(ms), 1)
            un = [P_[t]["unshadowed_within50"] for t in bs]
            L.append(f"| {names.get(bn, bn) if bn == 'SM' else 'H29'} | {scn} | {sum(i['contours'] for i in inf)} | {sum(i['windows'] for i in inf)} | "
                     f"{sum(i['marked'] for i in inf)} | {sum(P_[t]['on_marked'] for t in bs)} of {len(bs)} ({fb:.2f}) | "
                     f"{sum(P_[t]['on_marked'] for t in ms)} of {len(ms)} ({fmk:.2f}) | {sum(P_[t]['on_marked'] for t in mc)} of {len(mc)} | "
                     f"{sum(1 for x in un if x)} of {sum(1 for x in un if x is not None)} (no contour at the pair: {sum(1 for x in un if x is None)}) |")
            if scn == "pooled":
                cond9[bn] = (fb, fmk)
    run9 = all(fb >= 0.30 and fmk <= 0.05 for fb, fmk in cond9.values())
    L += ["", "Item 9 condition (≥ 30 % of b pairs and ≤ 5 % of m pairs on marked stretches, pooled): " +
          "; ".join(f"{names.get(bn, bn)}: b {fb:.2f}, m {fmk:.2f}" for bn, (fb, fmk) in cond9.items()) +
          f" → **{'met: item 9 reported below' if run9 else 'not met: item 9 not run (computed, not reported)'}**.", ""]
    if run9:
        L += part_c("Part C, item 9: keep step pixels on marked stretches", [("SM + stretch keep", "SM"), ("H29 + stretch keep", "SM"), ("H29 + stretch keep", "H29")],
                    [("SM + stretch keep", "SM"), ("H29 + stretch keep", "H29")])
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report"])
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
