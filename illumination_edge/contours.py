#!/usr/bin/env python3
"""Phase 5: contour-level illumination edges on top of the Phase 4 detector (design: PHASE5_DESIGN.md).

    illumination_edge/run.sh contours.py cache  [--workers 8]          # contour caches (v2, stress sets, originals)
    illumination_edge/run.sh contours.py tune   [--workers 8] [--n-configs 500]   # synthetic data only
    illumination_edge/run.sh contours.py apply  [--params P.json] [--tag p5]      # -> det/, det_v2/, det_stress*/
    illumination_edge/run.sh contours.py detect IMAGE --isd ISD.tiff [--params P.json]

1. Candidates: Phase 4 NMS pixels (cache) with E >= t_link, whatever their Phase 4 class.
2. Branches: the candidate mask is thinned to a 1-px skeleton (Zhang-Suen; Phase 4's NMS lines are up to 2-3 px
   thick); skeleton pixels with a crossing number >= 3 are junction pixels, the rest form branches, each ordered by
   walking it.
3. Contours: branch ends are joined when their tangents continue within 30 deg (greedy by angle, each end used once)
   and either both touch the same junction cluster or the second end lies -3..4 px ahead along the first's tangent
   and <= 3.5 px across it (gaps of <= 3 missing px; NMS lines of slanted edges come in shingled runs offset
   sideways). A chain of joined branches is a contour.
4. Per-contour features (per pixel: Phase 4's step Delta = dpar n + de1 e1 + de2 e2 in log RGB, n = map ISD):
     n_c        the contour's own ISD: unit steps (oriented to dpar >= 0) averaged inside a 10 deg window around
                the median map ISD, then twice inside 6 deg of the current estimate ("clean" pixels)
     clean      share of pixels within 6 deg of n_c; sigma_dir = median angle of clean pixels to n_c
     a_map      angle(n_c, median map ISD along the contour)
     margin     angle(n_c, neutral g) - a_map  (lightness-only steps lie along g)
     res_s      median |log s - running median_15(log s)| over clean pixels (s = Delta . n_c): step constancy,
                piecewise (a step change is not penalized away from it)
     K[j]       side-colour changes with a constant step: positions where the in-plane colour of either side
                (log RGB sampled 5 px off the contour, n_c projected out, running median 9) changes by more than
                0.05 / 0.10 / 0.20 over +-10 px while log s changes by < log 1.3 there (counted as separate events)
     flips      share of pixels whose side-consistent along-ISD step has the minority sign (two materials whose
                lightness order reverses; a shadow keeps its dark side)
     tex        median chi2 and median texture power max(V_L, V_R) along the contour
     density    median Phase 4 candidate density (E >= 1, 11x11 box) at the contour pixels (dense texture)
     E          median E
5. Classification (parameters tuned on synthetic data only):
     kept       L >= L_min, median E >= e_c, res_s <= tau_s, sigma_dir <= tau_dir, density <= tau_iso,
                flips <= tau_flip, clean >= 0.3, and no texture difference (not: power >= tau_pow_c and
                chi2 > tau_chi_c)
     illum      kept, a_map <= c_wide, and (A) margin >= m0 or (B) K[j] >= 1
     ambiguous  kept, a_map <= c_wide, neither A nor B (lightness-only: consistent with a shadow and an albedo change;
                texture equality can't separate them - albedo scaling preserves log texture exactly)
   Output pixels: illum contours - clean pixels plus non-clean runs of <= L_carry px that touch a clean section
   (step carried through coincident/mixed sections), or every pixel with out_all = 1; ambiguous contours - all. material = Phase 4's D edges
   (unchanged); everything else not output.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import common as C
import illum_edges as IE

G = np.ones(3) / np.sqrt(3)
T_LINKS = (1.5, 2.0, 3.0)
COL_T = (0.05, 0.10, 0.20)
CACHE = C.OUT / "p5" / "cache"
SETS = {   # name: (image dir, Phase 4 cache dir, manifest or None)
    "orig": (C.IMAGE_DIR, C.OUT / "p4" / "cache", None),
    "v2": (C.OUT / "benchmark_v2" / "images", C.OUT / "p4_v2" / "cache", C.OUT / "benchmark_v2" / "manifest.csv"),
    "v2x": (C.OUT / "benchmark_v2" / "images", C.OUT / "p4_v2" / "cache", C.OUT / "benchmark_v2" / "manifest.csv"),
    "neutral_shadow": (C.OUT / "stress_neutral_shadow" / "images", C.OUT / "stress_neutral_shadow" / "p4_cache",
                       C.OUT / "stress_neutral_shadow" / "manifest.csv"),
    "lightness": (C.OUT / "stress_lightness" / "images", C.OUT / "stress_lightness" / "p4_cache",
                  C.OUT / "stress_lightness" / "manifest.csv"),
    "coincident": (C.OUT / "stress_coincident" / "images", C.OUT / "stress_coincident" / "p4_cache",
                   C.OUT / "stress_coincident" / "manifest.csv"),
    "partial": (C.OUT / "stress_partial" / "images", C.OUT / "stress_partial" / "p4_cache",
                C.OUT / "stress_partial" / "manifest.csv"),
}
DEFAULTS = dict(t_link=2.0, L_min=15, e_c=4.0, tau_s=0.2, tau_dir=5.0, tau_iso=0.25, tau_flip=0.2, c_wide=8.0, m0=1.0,
                col_j=1, tau_chi_c=0.4, tau_pow_c=4e-4, L_carry=25, out_all=0)
MIN_FEAT_LEN = 5
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- 1-3: branches and contours
def _nbrs(m):
    """The 8 neighbours of every pixel in circular order P2..P9 (N, NE, E, SE, S, SW, W, NW)."""
    p = np.pad(m, 1)
    H, W = m.shape
    sl = lambda dr, dc: p[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
    return [sl(-1, 0), sl(-1, 1), sl(0, 1), sl(1, 1), sl(1, 0), sl(1, -1), sl(0, -1), sl(-1, -1)]


def thin(mask, max_iter=50):
    """Zhang-Suen thinning (numpy): Phase 4's NMS lines are up to 2-3 px thick; contours need a 1-px skeleton."""
    m = mask.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P = _nbrs(m)
            B = sum(P)
            A = sum(((P[k] == 0) & (P[(k + 1) % 8] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                c1, c2 = P[0] * P[2] * P[4], P[2] * P[4] * P[6]
            else:
                c1, c2 = P[0] * P[2] * P[6], P[0] * P[4] * P[6]
            rm = (m == 1) & (B >= 2) & (B <= 6) & (A == 1) & (c1 == 0) & (c2 == 0)
            if rm.any():
                m[rm] = 0
                changed = True
        if not changed:
            break
    return m.astype(bool)


def branches(mask):
    """Thin the candidates, then ordered branches (list of (k, 2) int arrays) and the junction-pixel mask. A
    junction pixel has a crossing number (0 -> 1 transitions around it) >= 3."""
    mask = thin(mask)
    P = _nbrs(mask.astype(np.uint8))
    cross = sum(((P[k] == 0) & (P[(k + 1) % 8] == 1)).astype(np.uint8) for k in range(8))
    junc = mask & (cross >= 3)
    body = mask & ~junc
    n, lab = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    out = []
    order = np.argsort(lab.ravel(), kind="stable")
    counts = np.bincount(lab.ravel(), minlength=n)
    starts = np.r_[0, np.cumsum(counts)]
    H, W = mask.shape
    for k in range(1, n):
        flat = order[starts[k]:starts[k + 1]]
        pts = [(int(f // W), int(f % W)) for f in flat]
        out.append(order_branch(pts))
    return out, junc


def order_branch(pts):
    S = set(pts)
    nbr = {p: [(p[0] + a, p[1] + b) for a, b in N8 if (p[0] + a, p[1] + b) in S] for p in pts}
    start = next((p for p in pts if len(nbr[p]) <= 1), pts[0])
    seq, seen, cur = [start], {start}, start
    while True:
        nxt = [q for q in nbr[cur] if q not in seen]
        if not nxt:
            break
        cur = min(nxt, key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))     # 4-neighbours first
        seq.append(cur)
        seen.add(cur)
    if len(seq) < len(pts):                                                       # leftovers (rare loops/spurs)
        seq += [p for p in pts if p not in seen]
    return np.array(seq, int)


def end_tangent(b, which, k=5):
    """Outward unit tangent (row, col) at branch end `which` (0 = first pixel, 1 = last)."""
    if len(b) == 1:
        return b[0], None
    if which == 0:
        p, q = b[0], b[min(k, len(b) - 1)]
    else:
        p, q = b[-1], b[max(len(b) - 1 - k, 0)]
    d = (p - q).astype(float)
    return p, d / max(np.linalg.norm(d), 1e-9)


def link(bs, junc, gap=3.0, max_turn=30.0):
    """Join branch ends through junction clusters and small gaps by tangent continuity -> list of contours."""
    ends = []                                                                      # (branch, which, point, tangent)
    for i, b in enumerate(bs):
        for w in (0, 1):
            if w == 1 and len(b) == 1:
                continue
            p, t = end_tangent(b, w)
            if t is not None:
                ends.append((i, w, p, t))
    if not ends:
        return [b for b in bs]
    P = np.array([e[2] for e in ends], float)
    Tn = np.array([e[3] for e in ends], float)
    cos_max = np.cos(np.radians(max_turn))
    # candidate end pairs: within (gap + junction cluster size) px; continuation: t_i . (-t_j) >= cos_max and the
    # displacement p_j - p_i roughly along t_i (unless they touch)
    jl, nj = ndi.label(junc, structure=np.ones((3, 3)))
    cand = []
    tree = cKDTree(P)
    for i, j in tree.query_pairs(gap + 4.0):
        if ends[i][0] == ends[j][0]:
            continue
        c = float(Tn[i] @ -Tn[j])
        if c < cos_max:
            continue
        d = P[j] - P[i]
        dist = np.linalg.norm(d)
        if dist > 1.5:
            # NMS output of a slanted edge comes in shingled runs offset sideways by a few px: accept a continuation
            # whose displacement is -3..gap+1 px along the tangent (small overlap allowed) and <= 3.5 px across it,
            # or any continuation through a junction cluster both ends touch
            along = float(d @ Tn[i])
            across = float(np.linalg.norm(d - along * Tn[i]))
            if not ((-3.0 <= along <= gap + 1) and across <= 3.5) and not shared_junction(P[i], P[j], jl):
                continue
        cand.append((1 - c, i, j))
    cand.sort()
    partner = {}
    for _, i, j in cand:
        if i in partner or j in partner:
            continue
        partner[i], partner[j] = j, i
    # walk chains of branches
    end_of = {(e[0], e[1]): k for k, e in enumerate(ends)}
    used, contours = set(), []
    for start in range(len(bs)):
        if start in used:
            continue
        # go to one end of the chain
        bi, w = start, 0
        seen_b = {bi}
        while True:
            k = end_of.get((bi, w))
            if k is None or k not in partner:
                break
            nb_, nw = ends[partner[k]][0], ends[partner[k]][1]
            if nb_ in seen_b:
                break
            seen_b.add(nb_)
            bi, w = nb_, 1 - nw
        # now (bi, w) is a free end: walk the chain from it
        seq, cur_b, enter = [], bi, w
        visited = set()
        while cur_b not in visited:
            visited.add(cur_b)
            b = bs[cur_b] if enter == 0 else bs[cur_b][::-1]
            seq.append(b)
            exit_w = 1 - enter if len(bs[cur_b]) > 1 else enter
            k = end_of.get((cur_b, exit_w))
            if k is None or k not in partner:
                break
            nb_, nw = ends[partner[k]][0], ends[partner[k]][1]
            cur_b, enter = nb_, nw
        used |= visited
        contours.append(np.vstack(seq))
    return contours


def shared_junction(p, q, jl):
    H, W = jl.shape
    def labs(x):
        r, c = int(round(x[0])), int(round(x[1]))
        return {int(jl[rr, cc]) for rr in range(max(r - 1, 0), min(r + 2, H)) for cc in range(max(c - 1, 0), min(c + 2, W))} - {0}
    return bool(labs(p) & labs(q))


# ---------------------------------------------------------------- 4: features
def unit_rows(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def ang(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def run_median(x, k):
    if len(x) < 3:
        return x.copy()
    return ndi.median_filter(x, size=min(k, len(x) | 1), mode="nearest")


def contour_features(cs, Fimg, pos, n_map, p_log, dens):
    """Per-contour feature dict + per-pixel clean flags (list of bool arrays)."""
    H, W = pos.shape
    feats, clean_list = [], []
    for cpts in cs:
        L = len(cpts)
        if L < MIN_FEAT_LEN:          # can never pass L_min (grid minimum 5): no features, never output
            feats.append(dict(L=L, E=0.0, a_map=99.0, margin=-99.0, clean=0.0, sigma_dir=99.0, res_s=9.0, flips=1.0,
                              K0=0, K1=0, K2=0, chi2=99.0, pow=0.0, density=1.0))
            clean_list.append(np.zeros(L, bool))
            continue
        k = pos[cpts[:, 0], cpts[:, 1]]
        f = {name: Fimg[name][k] for name in ("E", "theta", "dpar", "de1", "de2", "chi2", "VL", "VR")}
        n = n_map[cpts[:, 0], cpts[:, 1]]
        e1 = G - (n @ G)[:, None] * n
        e1 = unit_rows(e1)
        e2 = np.cross(n, e1)
        D = f["dpar"][:, None] * n + f["de1"][:, None] * e1 + f["de2"][:, None] * e2
        sgn = np.where(f["dpar"] < 0, -1.0, 1.0)
        m = unit_rows(D * sgn[:, None])
        nm = unit_rows(np.median(n, 0)[None])[0]
        # contour ISD: 10 deg window around the map, then twice 6 deg around the estimate
        nc = nm
        for win in (10.0, 6.0, 6.0):
            keep = ang(m, nc) <= win
            if keep.sum() < 2:
                break
            nc = unit_rows((m[keep] * f["E"][keep, None]).sum(0)[None])[0]
        a = ang(m, nc)
        clean = a <= 6.0
        s = np.maximum((D * sgn[:, None]) @ nc, 1e-4)
        ls = np.log(s)
        res_s = float(np.median(np.abs(ls - run_median(ls, 15))[clean])) if clean.any() else 9.0
        # side-consistent sign: contour normal from the ordering vs the half-disk normal (cos t, sin t) in (col, row)
        if L >= 3:
            tg = np.gradient(cpts.astype(float), axis=0)
            nu = np.stack([tg[:, 1], -tg[:, 0]], 1)                              # (row, col) normal
            u = np.stack([np.sin(f["theta"]), np.cos(f["theta"])], 1)            # half-disk normal in (row, col)
            side = np.sign((nu * u).sum(1))
            sd = np.sign(f["dpar"] * np.where(side == 0, 1, side))
            maj = np.sign(sd.sum()) or 1.0
            flips = float(np.mean(sd != maj))
            # side colours 5 px off the contour, n_c projected out
            nun = unit_rows(nu)
            K = side_changes(cpts, nun, p_log, nc, ls) if L >= 21 else [0, 0, 0]
        else:
            flips, K = 0.0, [0, 0, 0]
        feats.append(dict(L=L, E=float(np.median(f["E"])), a_map=float(ang(nc[None], nm)[0]),
                          margin=float(ang(nc[None], G)[0] - ang(nc[None], nm)[0]), clean=float(clean.mean()),
                          sigma_dir=float(np.median(a[clean])) if clean.any() else 99.0, res_s=res_s, flips=flips,
                          K0=K[0], K1=K[1], K2=K[2], chi2=float(np.median(f["chi2"])),
                          pow=float(np.median(np.maximum(f["VL"], f["VR"]))),
                          density=float(np.median(dens[cpts[:, 0], cpts[:, 1]]))))
        clean_list.append(clean)
    return feats, clean_list


def side_changes(cpts, nun, p_log, nc, ls, r=5.0, lag=10):
    H, W = p_log.shape[:2]
    out = []
    cols = []
    for sgn in (1, -1):
        rr = (cpts[:, 0] + sgn * r * nun[:, 0]).astype(np.float32)[None]
        cc = (cpts[:, 1] + sgn * r * nun[:, 1]).astype(np.float32)[None]
        v = cv2.remap(p_log, cc, rr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0].astype(np.float64)
        v = v - (v @ nc)[:, None] * nc
        cols.append(np.stack([run_median(v[:, j], 9) for j in range(3)], 1))
    n = len(ls)
    lsm = run_median(ls, 9)
    idx = np.arange(lag, n - lag)
    if not len(idx):
        return [0, 0, 0]
    dcol = np.maximum(*[np.linalg.norm(cv[idx + lag] - cv[idx - lag], axis=1) for cv in cols])
    dls = np.abs(lsm[idx + lag] - lsm[idx - lag])
    for t in COL_T:
        ev = (dcol > t) & (dls < np.log(1.3))
        out.append(int(np.sum(np.diff(np.r_[0, ev.astype(int)]) == 1)))     # separate events
    return out


def build_cache(job):
    """One image: contours + features for every t_link, from its Phase 4 cache."""
    cv2.setNumThreads(1)
    setname, name, isd_path = job
    img_dir, p4dir, _ = SETS[setname]
    out = CACHE / setname / f"{name}.npz"
    if out.exists():
        return name, None
    t0 = time.time()
    shape, idx, F, Dedges, _ = IE.load_cache(name, p4dir)
    H, W = shape
    pos = np.full(H * W, -1, np.int64)
    pos[idx] = np.arange(len(idx))
    pos = pos.reshape(H, W)
    img = C.load_rgb(Path(img_dir) / f"{name}.tif")
    p_log = C.log_rgb(img).astype(np.float32)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    n_map = C.unit(isd.astype(np.float64))
    allc = np.zeros(H * W, np.float32)
    allc[idx] = 1
    dens = cv2.blur(allc.reshape(H, W), (11, 11))
    data = {}
    for tl in T_LINKS:
        m = np.zeros(H * W, bool)
        m[idx[F["E"] >= tl]] = True
        bs, junc = branches(m.reshape(H, W))
        cs = link(bs, junc)
        feats, clean = contour_features(cs, F, pos, n_map, p_log, dens)
        lens = np.array([len(c) for c in cs], np.int32)
        data[f"t{tl:g}_pts"] = np.vstack(cs).astype(np.int16) if cs else np.zeros((0, 2), np.int16)
        data[f"t{tl:g}_len"] = lens
        data[f"t{tl:g}_clean"] = np.concatenate(clean) if clean else np.zeros(0, bool)
        for key in feats[0] if feats else []:
            data[f"t{tl:g}_f_{key}"] = np.array([x[key] for x in feats], np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, shape=np.array(shape), Dedges=np.packbits(Dedges.ravel()), runtime_s=time.time() - t0, **data)
    return name, time.time() - t0


def load_contours(setname, name, tl):
    z = np.load(CACHE / setname / f"{name}.npz")
    shape = tuple(int(x) for x in z["shape"])
    D = np.unpackbits(z["Dedges"])[:shape[0] * shape[1]].reshape(shape).astype(bool)
    pre = f"t{tl:g}_"
    feats = {k[len(pre) + 2:]: z[k] for k in z.files if k.startswith(pre + "f_")}
    return dict(shape=shape, D=D, pts=z[pre + "pts"].astype(np.int64), lens=z[pre + "len"], clean=z[pre + "clean"],
                f=feats)


# ---------------------------------------------------------------- 5: classification
def classify(cc, P):
    """Contour cache + params -> illum / ambiguous / material masks (+ per-contour labels)."""
    H, W = cc["shape"]
    f = cc["f"]
    n = len(cc["lens"])
    illum, amb = np.zeros((H, W), bool), np.zeros((H, W), bool)
    if n == 0:
        return dict(illum=illum, ambiguous=amb, material=cc["D"].copy(), labels=np.zeros(0, np.int8))
    # texture: a contour whose sides differ in texture (with enough power to tell) is rejected; texture equality is
    # NOT evidence against a lightness-only change (albedo scaling preserves log texture exactly, like a shadow)
    tex_diff = (f["pow"] >= P["tau_pow_c"]) & (f["chi2"] > P["tau_chi_c"])
    kept = (f["L"] >= P["L_min"]) & (f["E"] >= P["e_c"]) & (f["res_s"] <= P["tau_s"]) & \
           (f["sigma_dir"] <= P["tau_dir"]) & (f["density"] <= P["tau_iso"]) & (f["flips"] <= P["tau_flip"]) & \
           (f["clean"] >= 0.3) & ~tex_diff
    dir_ok = f["a_map"] <= P["c_wide"]
    evB = (f[f"K{int(P['col_j'])}"] >= 1) if int(P["col_j"]) >= 0 else np.zeros(n, bool)       # col_j < 0: B off
    ev = (f["margin"] >= P["m0"]) | evB
    lab = np.zeros(n, np.int8)
    lab[kept & dir_ok & ev] = 2
    lab[kept & dir_ok & ~ev] = 1
    starts = np.r_[0, np.cumsum(cc["lens"])]
    pix_lab = np.repeat(lab, cc["lens"])
    clean = cc["clean"]
    # illum pixels: clean + non-clean runs <= L_carry touching a clean section (per contour)
    carry = np.ones(len(clean), bool) if P.get("out_all", 0) else clean.copy()
    if P["L_carry"] > 0 and not P.get("out_all", 0):
        for i in np.flatnonzero(lab == 2):
            a, b = starts[i], starts[i + 1]
            cl = clean[a:b]
            if cl.all() or not cl.any():
                continue
            rl, rn = ndi.label(~cl)
            sizes = np.bincount(rl, minlength=rn + 1)
            ok = sizes <= P["L_carry"]
            ok[0] = False
            carry[a:b] |= ok[rl]
    pts = cc["pts"]
    sel_i = (pix_lab == 2) & carry
    illum[pts[sel_i, 0], pts[sel_i, 1]] = True
    sel_a = pix_lab == 1
    amb[pts[sel_a, 0], pts[sel_a, 1]] = True
    return dict(illum=illum, ambiguous=amb, material=cc["D"].copy(), labels=lab)


# ---------------------------------------------------------------- jobs over sets
def set_items(setname):
    img_dir, p4dir, man = SETS[setname]
    if man is None:
        return [(p.stem, C.ISD_DIR / f"{p.stem}_isd.tiff", p.stem) for p in C.list_images()]
    with open(man) as f:
        rows = [r for r in csv.DictReader(f) if setname != "v2" or r["set"] == "base"]
        if setname == "v2x":                                  # the d0 twins and _sv variants (evaluation only)
            rows = [r for r in rows if r["set"] != "base"]
    return [(r["id"], Path(r["isd"]), r["stem"]) for r in rows]


def run_cache(args):
    jobs = [(s, n, i) for s in SETS for n, i, _ in set_items(s)]
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        dts = [dt for _, dt in ex.map(build_cache, jobs) if dt is not None]
    print(f"contour caches: {len(jobs)} images ({len(dts)} computed, median {np.median(dts) if dts else 0:.2f} s per image "
          f"with {args.workers} workers for {len(T_LINKS)} t_link values), {time.time() - t:.0f} s")


def run_apply(args):
    P = dict(DEFAULTS, **(json.loads(Path(args.params).read_text()) if args.params else {}))
    dest = {"orig": C.OUT / "det" / args.tag, "v2": C.OUT / "det_v2" / args.tag, "v2x": C.OUT / "det_v2" / args.tag,
            "neutral_shadow": C.OUT / "det_stress_neutral_shadow" / args.tag,
            "lightness": C.OUT / "det_stress_lightness" / args.tag, "coincident": C.OUT / "det_stress_coincident" / args.tag,
            "partial": C.OUT / "det_stress_partial" / args.tag}
    for s, d in dest.items():
        d.mkdir(parents=True, exist_ok=True)
        names = [n for n, _, _ in set_items(s)]
        if s == "v2":
            names += [p.stem for p in C.list_images()]
        for n in names:
            cc = load_contours("orig" if (s == "v2" and n in {p.stem for p in C.list_images()}) else s, n, P["t_link"])
            # (each set is written to its folder; the v2 folder also gets the originals for "new detection" scoring)
            o = classify(cc, P)
            np.savez_compressed(d / f"{n}.npz", illum=o["illum"], ambiguous=o["ambiguous"], material=o["material"])
        (d / "params.json").write_text(json.dumps(P, indent=1))
    print(f"apply {args.tag}: {P}")


def detect(img, isd, P=None):
    """Full pipeline on one image: Phase 4 features -> contours -> classes (for timing and single images)."""
    P = dict(DEFAULTS, **(P or {}))
    t0 = time.time()
    idx, F, Dedges, Ffull, _ = IE.candidates(img, isd)
    H, W = img.shape[:2]
    pos = np.full(H * W, -1, np.int64)
    pos[idx] = np.arange(len(idx))
    pos = pos.reshape(H, W)
    allc = np.zeros(H * W, np.float32)
    allc[idx] = 1
    dens = cv2.blur(allc.reshape(H, W), (11, 11))
    m = np.zeros(H * W, bool)
    m[idx[F["E"] >= P["t_link"]]] = True
    bs, junc = branches(m.reshape(H, W))
    cs = link(bs, junc)
    feats, clean = contour_features(cs, F, pos, C.unit(isd.astype(np.float64)), C.log_rgb(img).astype(np.float32), dens)
    cc = dict(shape=(H, W), D=Dedges, pts=np.vstack(cs) if cs else np.zeros((0, 2), int),
              lens=np.array([len(c) for c in cs]), clean=np.concatenate(clean) if clean else np.zeros(0, bool),
              f={k: np.array([x[k] for x in feats]) for k in (feats[0] if feats else {})})
    o = classify(cc, P)
    return o, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--workers", type=int, default=8)
    a = sub.add_parser("apply")
    a.add_argument("--params")
    a.add_argument("--tag", default="p5")
    d = sub.add_parser("detect")
    d.add_argument("image")
    d.add_argument("--isd", required=True)
    d.add_argument("--params")
    t = sub.add_parser("tune")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--n-configs", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "cache":
        run_cache(args)
    elif args.cmd == "apply":
        run_apply(args)
    elif args.cmd == "detect":
        P = json.loads(Path(args.params).read_text()) if args.params else None
        cv2.setNumThreads(1)
        o, dt = detect(C.load_rgb(args.image), cv2.imread(args.isd, cv2.IMREAD_UNCHANGED), P)
        print(f"{dt:.2f} s; illum {o['illum'].sum()} ambiguous {o['ambiguous'].sum()} px")
    elif args.cmd == "tune":
        import contours_tune
        contours_tune.run(args)


if __name__ == "__main__":
    main()
