#!/usr/bin/env python3
"""Ceiling contour on arm d, and a contour ratio test (owner; pair-level diagnostic only; METRICS.md "Ceiling contour on
arm d, and a contour ratio test"). Train images only (60); no val image is read. log_chromaticity env:

    illumination_edge/run.sh contour_on_d.py run [--workers 4]     # task 1 and task 2 sizing
    illumination_edge/run.sh contour_on_d.py test [--workers 4]    # task 2 ratio test (refused unless the sizing bar passed)

Task 1: R_df = 0 where R_b - R_f > 1e-6 (f's subtraction lowers the discrete candidate's relaxation), else R_d; weight =
the registered shaping. Readouts against d alone: caught m, lost i, net, AUC, matched m false relaxation at d's i recall.
Task 2: d-relaxed k = 7 centres linked into curves (contour_vote, omega 40 g 0 + omega 20 g 11; >= 10 centres), crossings
with B = candidate m1 | frozen region boundary (transverse, two-sided), pair sizing within 3 px / 50 px.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import sobel_base_run as SBR

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

PROJECT = PP.root("project")  # project folder (project_paths.py)
CONTOUR = PP.legacy("codebase-contour")
_spec = importlib.util.spec_from_file_location("contour_vote", C.CODEBASE / "edges" / "contour_vote.py")  # = b95ffba
CV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CV)
sys.path.insert(0, str(C.CODEBASE / "edges"))
import sobel_base as SB  # noqa: E402

DENSE = CONTOUR / "illumination_edge" / "outputs" / "ceiling_contour" / "dense"
DENSE_MAN = DENSE.parent / "dense_sha256.txt"
M1_DIR = C.OUT / "thin_veto" / "masks" / "veto_w8_stageA"
M1_MAN = C.OUT / "thin_veto" / "masks_sha256.txt"
M1_MAN_SHA = "2b0e16e4eef43eee0833db255e8f30e1d332fb3cb33e7b2c9faea3773f85e9ff"
FROZEN = PB.SHARED / "bundles" / "d_soft_conf.g_none.r_frozen"
PRESCREEN = EP / "outputs" / "pipeline_study" / "geom_prescreen"
OUT = C.OUT / "contour_on_d"
ARMS = ("b_disc_cand", "d_soft_conf", "f_cand_ceiling")
TYPES = ("i", "m", "b")
RHO = 0.5
B_BOOT, SEED = 2000, 0
# task 2 (registered)
OMEGA_ADJ, OMEGA_GAP, G_GAP, L_MIN = 40.0, 20.0, 11, 10
HIT_LINK, TAN_R, TAN_K = 3.0, 6.0, 5
TRANS_DEG, COH_MIN = 30.0, 0.3
SIDE_R, SIDE_PROJ, SIDE_N, SIDE_DB = 20.0, 3.0, 3, 2.0
ON_CURVE, NEAR_X = 3.0, 50.0
SIZING_BAR = 0.20
STEP_T, STEP_SIG, EPS = 3.0, 1.0, 0.02


def sha(p):
    return WE.sha(p)


def manifests():
    """Per-arm file SHA-256 from each registered manifest (pinned in the arm's configuration)."""
    out = {}
    for a in ARMS:
        cfg = json.loads((PB.CFG_DIR / "weights" / f"{a}.json").read_text())
        man = C.CODEBASE / cfg["reference"]["manifest"]
        if sha(man) != cfg["reference"]["manifest_sha256"]:
            raise SystemExit(f"{a}: manifest is not the pinned one")
        out[a] = {s: e["file_sha256"] for s, e in json.loads(man.read_text())["images"].items()}
    if sha(M1_MAN) != M1_MAN_SHA:
        raise SystemExit("thin_veto manifest is not 2b0e16e4...")
    m1 = {}
    for line in M1_MAN.read_text().splitlines():
        h, _, name = line.partition("  ")
        m1[name.strip()] = h
    dense = {}
    for line in DENSE_MAN.read_text().splitlines():
        h, _, name = line.partition("  ")
        dense[Path(name.strip()).name] = h
    return dict(arms=out, m1=m1, dense=dense)


# ---------------------------------------------------------------- task 2 geometry (label-free)
def b_mask(stem, shape, man):
    f = M1_DIR / f"{stem}.npz"
    if man["m1"].get(f"./veto_w8_stageA/{stem}.npz") != sha(f):
        raise SystemExit(f"{f}: not the registered candidate mask")
    m1 = np.load(f)["m1"].astype(bool)
    g = np.load(FROZEN / f"{stem}.npz")["group_ids"]
    rb = np.zeros(g.shape, bool)
    rb[:, :-1] |= g[:, :-1] != g[:, 1:]
    rb[:-1, :] |= g[:-1, :] != g[1:, :]
    if m1.shape != shape or rb.shape != shape:
        raise SystemExit(f"{stem}: shape mismatch")
    return m1 | rb, m1, rb


def structure(Bm):
    """B's tangent orientation (rad, in (col, row)) and coherence from its structure tensor."""
    f = cv2.GaussianBlur(Bm.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.0).astype(np.float64)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.0).astype(np.float64)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.0).astype(np.float64)
    psi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)              # dominant gradient direction
    tr = jxx + jyy
    coh = np.where(tr > 1e-12, np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-12), 0.0)
    return psi + np.pi / 2, coh


def axial_mean(a):
    return 0.5 * np.arctan2(np.sin(2 * a).sum(), np.cos(2 * a).sum())


def group_hits(h):
    """Single linkage within HIT_LINK px of hit pixels h (n, 2) -> labels."""
    n = len(h)
    if n <= 1:
        return np.zeros(n, np.int64)
    hi = h.astype(np.int64)
    o = hi.min(0)
    hr, hc = hi[:, 0] - o[0], hi[:, 1] - o[1]
    idx = np.full((hr.max() + 1, hc.max() + 1), -1, np.int64)
    idx[hr, hc] = np.arange(n)                       # hits are unique pixels
    R_ = int(np.floor(HIT_LINK))
    E = []
    for dy in range(0, R_ + 1):
        for dx in range(-R_, R_ + 1):
            if (dy == 0 and dx <= 0) or dy * dy + dx * dx > HIT_LINK ** 2 + 1e-9:
                continue
            r2, c2 = hr + dy, hc + dx
            ok = (r2 < idx.shape[0]) & (c2 >= 0) & (c2 < idx.shape[1])
            i = np.nonzero(ok)[0]
            j = idx[r2[i], c2[i]]
            E.append(np.stack([i[j >= 0], j[j >= 0]], 1))
    return CV.components(n, np.concatenate(E))


def geometry(stem, relax_d, man, exact=False):
    """Nodes, curves, B and crossings for one image (label-free). exact: B distance by integer offsets (bit-reproducible;
    only distB > SIDE_DB is used)."""
    f = DENSE / f"{stem}.npz"
    if man["dense"].get(f.name) != sha(f):
        raise SystemExit(f"{f}: differs from dense_sha256.txt")
    D = np.load(f)
    shape = tuple(int(v) for v in D["shape"])
    if shape != relax_d.shape:
        raise SystemExit(f"{stem}: dense shape {shape} != R {relax_d.shape}")
    rows, cols, ang = D["rows"].astype(np.int64), D["cols"].astype(np.int64), D["ang"].astype(np.float64)
    sel = relax_d[rows, cols] >= RHO
    r, c, t = rows[sel], cols[sel], ang[sel]
    E = np.concatenate([CV.link_edges(r, c, t, shape, OMEGA_ADJ, 0), CV.link_edges(r, c, t, shape, OMEGA_GAP, G_GAP)])
    lab = CV.components(len(r), E)
    L = np.bincount(lab) if len(lab) else np.zeros(0, int)
    keep = L[lab] >= L_MIN if len(lab) else np.zeros(0, bool)
    # curve ids 0..K-1 over kept components; -1 elsewhere
    kc = np.unique(lab[keep])
    remap = np.full(len(L), -1, np.int64)
    remap[kc] = np.arange(len(kc))
    curve = remap[lab] if len(lab) else np.zeros(0, np.int64)
    Bm, m1, rb = b_mask(stem, shape, man)
    btan, bcoh = structure(Bm)
    if exact:
        k = int(SIDE_DB)
        H_, W_ = Bm.shape
        pad = np.zeros((H_ + 2 * k, W_ + 2 * k), bool)
        pad[k:k + H_, k:k + W_] = Bm
        near = np.zeros(len(r), bool)
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                if dy * dy + dx * dx <= SIDE_DB ** 2 + 1e-9:
                    near |= pad[r + k + dy, c + k + dx]
        distB = np.where(near, 0.0, np.inf)          # only distB > SIDE_DB is read
    else:
        dB = C.dist_to(Bm)
        distB = dB[r, c]
    # hits: centres in B, plus link segment pixels in B (links within kept curves)
    hit_rc, hit_k = [], []
    on = (curve >= 0) & Bm[r, c]
    hit_rc.append(np.stack([r[on], c[on]], 1))
    hit_k.append(curve[on])
    if len(E):
        e = E[(curve[E[:, 0]] >= 0)]
        dr, dc = r[e[:, 1]] - r[e[:, 0]], c[e[:, 1]] - c[e[:, 0]]
        ln = np.hypot(dr, dc)
        e, dr, dc, ln = e[ln > 1.5], dr[ln > 1.5], dc[ln > 1.5], ln[ln > 1.5]
        if len(e):
            ns = int(np.ceil(2 * ln.max())) + 1
            # sample every 0.5 px: u = j / (2 ln), j = 1 .. floor(2 ln) - 1
            j = np.arange(1, ns)[None, :]
            u = j / (2 * ln[:, None])
            valid = u < 1.0
            rr = np.rint(r[e[:, 0], None] + u * dr[:, None]).astype(np.int64)
            cc = np.rint(c[e[:, 0], None] + u * dc[:, None]).astype(np.int64)
            rr, cc = np.clip(rr, 0, shape[0] - 1), np.clip(cc, 0, shape[1] - 1)
            hb = valid & Bm[rr, cc]
            ii, jj = np.nonzero(hb)
            hit_rc.append(np.stack([rr[ii, jj], cc[ii, jj]], 1))
            hit_k.append(curve[e[ii, 0]])
    H = np.concatenate(hit_rc) if hit_rc else np.zeros((0, 2), np.int64)
    HK = np.concatenate(hit_k) if hit_k else np.zeros(0, np.int64)
    if len(H):
        u = np.unique(np.concatenate([HK[:, None], H], 1), axis=0)
        HK, H = u[:, 0], u[:, 1:]
    sites, sides = [], []
    for k in np.unique(HK):
        h = H[HK == k].astype(np.float64)
        g = group_hits(h)
        kn = np.nonzero(curve == k)[0]
        P = np.stack([r[kn], c[kn]], 1).astype(np.float64)
        for gi in range(int(g.max()) + 1 if len(g) else 0):
            hg = h[g == gi]
            q = hg[np.argmin(((hg - hg.mean(0)) ** 2).sum(1))]
            d = np.hypot(*(P - q).T)
            near = d <= TAN_R
            if not near.any():
                near = np.zeros(len(d), bool)
                near[np.argsort(d, kind="stable")[:TAN_K]] = True
            phi = axial_mean(t[kn][near] + np.pi / 2)            # K's tangent at q, in (col, row)
            qr, qc = int(q[0]), int(q[1])
            dtheta = float(CV._dang(np.array([btan[qr, qc]]), np.array([phi]))[0])
            transverse = bool(dtheta >= np.radians(TRANS_DEG) or bcoh[qr, qc] < COH_MIN)
            tv = np.array([np.sin(phi), np.cos(phi)])              # tangent as (row, col)
            proj = (P - q) @ tv
            ok = (d <= SIDE_R) & (np.abs(proj) >= SIDE_PROJ) & (distB[kn] > SIDE_DB)
            nneg, npos = int((ok & (proj < 0)).sum()), int((ok & (proj > 0)).sum())
            two = nneg >= SIDE_N and npos >= SIDE_N
            sites.append(dict(curve=int(k), q=[qr, qc], phi=float(phi), dtheta_deg=float(np.degrees(dtheta)),
                              coh=float(bcoh[qr, qc]), transverse=transverse, n_neg=nneg, n_pos=npos, two_sided=two,
                              crossing=bool(transverse and two), n_hits=int(len(hg))))
            sides.append((kn[ok & (proj < 0)], kn[ok & (proj > 0)]))
    stats = dict(centres=int(len(rows)), nodes=int(len(r)), curves=int(len(kc)),
                 nodes_on_curves=int((curve >= 0).sum()), B_px=int(Bm.sum()), m1_px=int(m1.sum()), rb_px=int(rb.sum()),
                 sites=len(sites), crossings=int(sum(s["crossing"] for s in sites)))
    comp_len = L[lab] if len(lab) else np.zeros(0, np.int64)
    return dict(r=r, c=c, t=t, curve=curve, distB=distB, sites=sites, stats=stats, sides=sides, comp_len=comp_len)


def pair_geo(x, G):
    """Pair at x (row, col): on a curve within ON_CURVE px; nearest crossing on those curves within NEAR_X px."""
    on = (G["curve"] >= 0) & (np.hypot(G["r"] - x[0], G["c"] - x[1]) <= ON_CURVE + 1e-9)
    ks = set(int(k) for k in np.unique(G["curve"][on]))
    best, bd = [], np.inf
    for si, s in enumerate(G["sites"]):
        if not s["crossing"] or s["curve"] not in ks:
            continue
        d = float(np.hypot(s["q"][0] - x[0], s["q"][1] - x[1]))
        if d > NEAR_X + 1e-9:
            continue
        if d < bd - 1e-9:
            best, bd = [si], d
        elif abs(d - bd) <= 1e-9:
            best.append(si)
    return dict(on_curve=bool(ks), on_xcurve=bool(best), nearest=best, nearest_d=(bd if best else None))


# ---------------------------------------------------------------- per image
def at7_map():
    out = {}
    for line in open(C.OUT / "sobel_base" / "pairs.jsonl"):
        q = json.loads(line)
        out[(q["image"], q["id"])] = q["at7"]
    return out


def one(job):
    stem, at7, man = job
    cv2.setNumThreads(1)
    R = {}
    for a in ARMS:
        f = PB.OUTW / a / f"{stem}.npz"
        if man["arms"][a][stem] != sha(f):
            raise SystemExit(f"{f}: not the registered R file")
        R[a] = np.load(f)["R"]
    Rb, Rd, Rf = R["b_disc_cand"], R["d_soft_conf"], R["f_cand_ceiling"]
    viol = float((Rf - Rb).max())
    M = (Rb.astype(np.float64) - Rf.astype(np.float64)) > 1e-6
    Rdf = np.where(M, np.float32(0), Rd).astype(Rd.dtype)
    relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
    relax_df = 1.0 - WE.shape(Rdf)[0].astype(np.float64)
    G = geometry(stem, relax_d, man)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rd.shape, bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        x = at7[(stem, p["id"])]
        pg = pair_geo(x, G)
        rows.append(dict(image=stem, id=p["id"], type=p["type"], d=float(relax_d[b[:, 0], b[:, 1]].max()),
                         df=float(relax_df[b[:, 0], b[:, 1]].max()), in_M=bool(M[b[:, 0], b[:, 1]].any()), at7=x, **pg))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "geometry").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "geometry" / f"{stem}.npz", r=G["r"], c=G["c"], t=G["t"], curve=G["curve"], distB=G["distB"])
    (OUT / "geometry" / f"{stem}.json").write_text(json.dumps(dict(stats=G["stats"], sites=G["sites"])))
    info = dict(rf_minus_rb_max=viol, M_px=int(M.sum()), M_and_d_relaxed_px=int((M & (relax_d >= RHO)).sum()),
                **G["stats"])
    return stem, rows, info


# ---------------------------------------------------------------- aggregation
def scopes_of(stems):
    st = PB.split_table()
    al = {s: v["alpha_map"] for s, v in json.loads(PB.ALPHA.read_text()).items()}

    def terc(a):
        return "low" if a < 4.70 else ("mid" if a < 7.20 else "high")
    sc = {"train": list(stems), "the42": [s for s in stems if st[s]["set"] != "draw54"],
          "the38": [s for s in stems if st[s]["set"] == "draw54"]}
    for t_ in ("low", "mid", "high"):
        sc[f"alpha_{t_}"] = [s for s in stems if terc(al[s]) == t_]
    return sc


def boot(stems, img):
    ix = {s: i for i, s in enumerate(stems)}
    idx = np.random.default_rng(SEED).integers(0, len(stems), (B_BOOT, len(stems)))
    cnt = np.stack([np.bincount(r, minlength=len(stems)) for r in idx]).astype(float)
    return cnt[:, np.array([ix[s] for s in img])]


def ci(v):
    v = np.asarray(v, float)
    if np.isfinite(v).mean() < 0.95:
        return [float("nan")] * 2
    return np.percentile(v[np.isfinite(v)], [2.5, 97.5]).tolist()


def rate(num, den, w):
    """Ratio of sums; w (n,) or (B, n)."""
    return (w * num).sum(-1) / np.maximum((w * den).sum(-1), 1e-300)


def task1(rows, scopes):
    out = {}
    for sc, stems in scopes.items():
        rr = [q for q in rows if q["image"] in stems]
        img = np.array([q["image"] for q in rr])
        typ = np.array([q["type"] for q in rr])
        d, df = np.array([q["d"] for q in rr]), np.array([q["df"] for q in rr])
        Wb = boot(stems, img)
        one_w = np.ones(len(rr))
        isel, msel, bsel = typ == "i", typ == "m", typ == "b"
        rd, rdf = d >= RHO, df >= RHO
        cm, li, nb = msel & rd & ~rdf, isel & rd & ~rdf, bsel & rd & ~rdf

        def blk(w):
            return dict(caught_m=rate(cm, msel, w), lost_i=rate(li, isel, w), net=rate(cm, msel, w) - rate(li, isel, w),
                        caught_of_relaxed_m=rate(cm, msel & rd, w), b_unrelaxed=rate(nb, bsel, w),
                        i_recall_d=rate(isel & rd, isel, w), mfr_d=rate(msel & rd, msel, w),
                        i_recall_df=rate(isel & rdf, isel, w), mfr_df=rate(msel & rdf, msel, w))
        pt, bt = blk(one_w), blk(Wb)
        m_ = isel | msel

        def auc(x, w):
            return CSN.weighted_auc(x[m_], isel[m_], (w[None] if w.ndim == 1 else w)[:, m_])

        def mfr(x, w):
            r0 = rate(isel & rd, isel, w)
            if rate(isel & (x > 0), isel, w) < r0:
                return float("nan")
            return CSN.matched_fr(x[isel], w[isel], x[msel], w[msel], r0)
        A_d, A_df = float(auc(d, one_w)[0]), float(auc(df, one_w)[0])
        Ab_d, Ab_df = auc(d, Wb), auc(df, Wb)
        M_d, M_df = mfr(d, one_w), mfr(df, one_w)
        Mb_d = np.array([mfr(d, Wb[k]) for k in range(B_BOOT)])
        Mb_df = np.array([mfr(df, Wb[k]) for k in range(B_BOOT)])
        res = dict(n_images=len(stems), n={t_: int((typ == t_).sum()) for t_ in TYPES},
                   counts=dict(caught_m=int(cm.sum()), lost_i=int(li.sum()), b_unrelaxed=int(nb.sum()),
                               d_relaxed_m=int((msel & rd).sum()), d_relaxed_i=int((isel & rd).sum()),
                               newly_relaxed=int((~rd & rdf).sum())),
                   **{k: dict(v=float(pt[k]), ci=ci(bt[k])) for k in pt},
                   auc_d=dict(v=A_d, ci=ci(Ab_d)), auc_df=dict(v=A_df, ci=ci(Ab_df)), d_auc=dict(v=A_df - A_d, ci=ci(Ab_df - Ab_d)),
                   mfr_matched_d=dict(v=M_d, ci=ci(Mb_d)), mfr_matched_df=dict(v=M_df, ci=ci(Mb_df)),
                   d_mfr_matched=dict(v=M_df - M_d, ci=ci(Mb_df - Mb_d)))
        out[sc] = res
    t = out["train"]["net"]
    out["bar"] = dict(rule="train net > 0 with the 95% CI excluding 0", net=t["v"], ci=t["ci"],
                      passed=bool(t["v"] > 0 and t["ci"][0] > 0))
    return out


def task2_sizing(rows, scopes, info):
    out = {}
    for sc, stems in scopes.items():
        rr = [q for q in rows if q["image"] in stems]
        img = np.array([q["image"] for q in rr])
        typ = np.array([q["type"] for q in rr])
        rd = np.array([q["d"] for q in rr]) >= RHO
        xc = np.array([q["on_xcurve"] for q in rr])
        oc = np.array([q["on_curve"] for q in rr])
        Wb = boot(stems, img)
        one_w = np.ones(len(rr))
        res = dict(n_images=len(stems))
        for name, den in (("wrong_m", (typ == "m") & rd), ("relaxed_i", (typ == "i") & rd),
                          ("all_m", typ == "m"), ("all_i", typ == "i")):
            res[name] = dict(n=int(den.sum()), on_xcurve=int((xc & den).sum()), on_curve=int((oc & den).sum()),
                             share=dict(v=float(rate(xc & den, den, one_w)), ci=ci(rate(xc & den, den, Wb))),
                             share_on_curve=dict(v=float(rate(oc & den, den, one_w)), ci=ci(rate(oc & den, den, Wb))))
        res["crossings_per_image_median"] = float(np.median([info[s]["crossings"] for s in stems]))
        res["curves_per_image_median"] = float(np.median([info[s]["curves"] for s in stems]))
        out[sc] = res
    s = out["train"]["wrong_m"]["share"]["v"]
    out["bar"] = dict(rule="train share of wrongly relaxed m on a crossing curve >= 0.20", share=s, passed=bool(s >= SIZING_BAR))
    return out


def prescreen_check(rows):
    meta = json.loads((PRESCREEN / "pair_meta.json").read_text())
    pv = np.load(PRESCREEN / "pair_values.npz")["d_soft_conf__none"]
    ref = {(m["image"], m["id"]): float(v) for m, v in zip(meta, pv)}
    diffs = [abs(q["d"] - ref[(q["image"], q["id"])]) for q in rows]
    return dict(n=len(diffs), max_abs=float(max(diffs)), passed=bool(max(diffs) <= 1e-6))


def fmt(x, p=1):
    return f"{100 * x['v']:+.{p}f} [{100 * x['ci'][0]:+.{p}f}, {100 * x['ci'][1]:+.{p}f}]"


def fmt0(x, p=1):
    return f"{100 * x['v']:.{p}f} [{100 * x['ci'][0]:.{p}f}, {100 * x['ci'][1]:.{p}f}]"


def tables(T1, T2, chk, info):
    L = ["# Ceiling contour on arm d, and the contour ratio test sizing (train only)", "",
         f"Pair check against the Stage 3 pre-screen's d values: {chk['n']} pairs, max |diff| {chk['max_abs']:.2e}, passed {chk['passed']}.",
         f"R_f <= R_b check: max(R_f - R_b) over the 60 = {max(v['rf_minus_rb_max'] for v in info.values()):.2e}.", "",
         "## Task 1: d + ceiling contour against d alone (relaxed = relaxation >= 0.5)", "",
         "Rates in % of all pairs of the type in the scope; 95% image-bootstrap CIs.", "",
         "| scope | imgs | n i / m / b | caught m (n) | lost i (n) | caught m % | lost i % | **net** % | caught / d-relaxed m % | b unrelaxed (n) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sc, r in T1.items():
        if sc == "bar":
            continue
        L.append(f"| {sc} | {r['n_images']} | {r['n']['i']} / {r['n']['m']} / {r['n']['b']} | {r['counts']['caught_m']} | "
                 f"{r['counts']['lost_i']} | {fmt0(r['caught_m'], 2)} | {fmt0(r['lost_i'], 2)} | **{fmt(r['net'], 2)}** | "
                 f"{fmt0(r['caught_of_relaxed_m'])} | {r['counts']['b_unrelaxed']} |")
    L += ["", "| scope | d i recall % | d m FR % | d+f i recall % | d+f m FR % | AUC d | AUC d+f | ΔAUC | matched m FR d % | matched m FR d+f % | Δ matched % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc, r in T1.items():
        if sc == "bar":
            continue
        dm = r["d_mfr_matched"]
        L.append(f"| {sc} | {100 * r['i_recall_d']['v']:.1f} | {100 * r['mfr_d']['v']:.1f} | {100 * r['i_recall_df']['v']:.1f} | "
                 f"{100 * r['mfr_df']['v']:.1f} | {r['auc_d']['v']:.4f} | {r['auc_df']['v']:.4f} | "
                 f"{r['d_auc']['v']:+.4f} [{r['d_auc']['ci'][0]:+.4f}, {r['d_auc']['ci'][1]:+.4f}] | "
                 f"{100 * r['mfr_matched_d']['v']:.2f} | {100 * r['mfr_matched_df']['v']:.2f} | "
                 + (fmt(dm, 2) if np.isfinite(dm["v"]) else "n/a") + " |")
    b = T1["bar"]
    L += ["", f"**Bar ({b['rule']}):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}] → "
          f"{'PASSES' if b['passed'] else 'FAILS'}.", "",
          "## Task 2: sizing (pairs on a d-relaxed curve, within 3 px, with a crossing of B within 50 px)", "",
          "| scope | imgs | wrongly relaxed m: n, on crossing curve % | d-relaxed i: n, % | all m % | all i % | wrong m on any curve % | relaxed i on any curve % | crossings / img (median) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sc, r in T2.items():
        if sc == "bar":
            continue
        L.append(f"| {sc} | {r['n_images']} | {r['wrong_m']['n']}, {fmt0(r['wrong_m']['share'])} | {r['relaxed_i']['n']}, "
                 f"{fmt0(r['relaxed_i']['share'])} | {fmt0(r['all_m']['share'])} | {fmt0(r['all_i']['share'])} | "
                 f"{fmt0(r['wrong_m']['share_on_curve'])} | {fmt0(r['relaxed_i']['share_on_curve'])} | {r['crossings_per_image_median']:.0f} |")
    b = T2["bar"]
    L += ["", f"**Bar ({b['rule']}):** {100 * b['share']:.1f}% → {'PASSES (build the test)' if b['passed'] else 'FAILS (stop)'}.", ""]
    return "\n".join(L)


def run(workers):
    man = manifests()
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60:
        raise SystemExit(f"train has {len(train)} images, not 60")
    at7 = at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man) for s in train]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    chk = prescreen_check(rows)
    if not chk["passed"]:
        raise SystemExit(f"d pair values differ from the pre-screen: {chk}")
    if max(v["rf_minus_rb_max"] for v in info.values()) > 1e-6:
        raise SystemExit("R_f > R_b somewhere")
    sc = scopes_of(train)
    T1 = task1(rows, sc)
    T2 = task2_sizing(rows, sc, info)
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    (OUT / "results.json").write_text(json.dumps(dict(check=chk, scopes={k: v for k, v in sc.items()}, task1=T1, task2_sizing=T2),
                                                  indent=1, default=float))
    md = tables(T1, T2, chk, info)
    (OUT / "tables.md").write_text(md)
    print(md)


# ---------------------------------------------------------------- round 2 (METRICS.md "Contour on d, round 2")
OUT2 = OUT / "round2"
ATTR_D = 5.0
T_GRID = (0.1, 0.2, 0.3)
L_GRID = (10, 20, 40, 80)
GATES = (4.70, 3.43)


def unrelax(R, r, c, zsel, extra=None):
    """R_d = 0 at pixels within ATTR_D of the node set Z = zsel and strictly nearer Z than the other nodes."""
    out = R.copy()
    if zsel.any():
        Zm = np.zeros(R.shape, bool)
        Zm[r[zsel], c[zsel]] = True
        Km = np.zeros(R.shape, bool)
        Km[r[~zsel], c[~zsel]] = True
        dz, dk = C.dist_to(Zm), C.dist_to(Km)
        out[(dz <= ATTR_D) & (dz < dk)] = 0
    if extra is not None:
        out[extra] = 0
    return out


def log_steps(stem, G):
    """delta per crossing site (log units), from side medians of Delta(p) = l(p + 3e) - l(p - 3e)."""
    img = SB.load_rgb(SBR.img_path(stem))
    ell = cv2.GaussianBlur(SB.log_image(img), (0, 0), STEP_SIG)
    r, c, t = G["r"], G["c"], G["t"]
    ex, ey = np.cos(t), np.sin(t)                                   # (col, row)

    def samp(dx, dy, idx):
        mx = (c[idx] + dx[idx]).astype(np.float32)[None, :]
        my = (r[idx] + dy[idx]).astype(np.float32)[None, :]
        return cv2.remap(ell, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float64)
    delta = {}
    for si, s in enumerate(G["sites"]):
        if not s["crossing"]:
            continue
        nq = np.array([np.cos(s["phi"] + np.pi / 2), np.sin(s["phi"] + np.pi / 2)])
        med = []
        for idx in G["sides"][si]:
            D_ = samp(STEP_T * ex, STEP_T * ey, idx) - samp(-STEP_T * ex, -STEP_T * ey, idx)
            sgn = np.where(ex[idx] * nq[0] + ey[idx] * nq[1] < 0, -1.0, 1.0)
            med.append(np.median(D_ * sgn[:, None], axis=0))
        delta[si] = float(np.linalg.norm(med[1] - med[0]))
    return delta


def one2(job):
    stem, at7, man = job
    cv2.setNumThreads(1)
    R = {}
    for a in ARMS:
        f = PB.OUTW / a / f"{stem}.npz"
        if man["arms"][a][stem] != sha(f):
            raise SystemExit(f"{f}: not the registered R file")
        R[a] = np.load(f)["R"]
    Rb, Rd, Rf = R["b_disc_cand"], R["d_soft_conf"], R["f_cand_ceiling"]
    M = (Rb.astype(np.float64) - Rf.astype(np.float64)) > 1e-6
    relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
    G = geometry(stem, relax_d, man)
    r, c = G["r"], G["c"]
    delta = log_steps(stem, G)
    dK = {}
    for si, v in delta.items():
        k = G["sites"][si]["curve"]
        dK[k] = max(dK.get(k, -np.inf), v)
    node_dK = np.array([dK.get(int(k), np.nan) if k >= 0 else np.nan for k in G["curve"]])
    maps = {"df": np.where(M, np.float32(0), Rd).astype(Rd.dtype)}
    for tt in T_GRID:
        maps[f"t{tt}"] = unrelax(Rd, r, c, np.nan_to_num(node_dK, nan=-1.0) > tt)
    Nm = np.zeros(Rd.shape, bool)
    Nm[r, c] = True
    stray = (relax_d >= RHO) & (C.dist_to(Nm) > ATTR_D)
    for L_ in L_GRID:
        maps[f"L{L_}"] = unrelax(Rd, r, c, G["comp_len"] < L_, stray)
    relax = {k: 1.0 - WE.shape(v)[0].astype(np.float64) for k, v in maps.items()}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rd.shape, bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        x = at7[(stem, p["id"])]
        near = (np.hypot(r - x[0], c - x[1]) <= ON_CURVE + 1e-9) & np.isfinite(node_dK)
        score = float(node_dK[near].max()) if near.any() else None
        rows.append(dict(image=stem, id=p["id"], type=p["type"], d=float(relax_d[b[:, 0], b[:, 1]].max()),
                         v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()}, covered=score is not None,
                         score=score))
    info = dict(crossings=len(delta), delta=sorted(delta.values()), curves_with_crossing=len(dK),
                stray_px=int(stray.sum()), relaxed_px=int((relax_d >= RHO).sum()),
                zeroed_px={k: int(((maps[k] == 0) & (Rd > 0)).sum()) for k in maps})
    return stem, rows, info


def alpha_map():
    return {s: v["alpha_map"] for s, v in json.loads(PB.ALPHA.read_text()).items()}


def compare(rows, stems, val, sel=None):
    """Common readouts of the variant values val (per row) against d, on the rows of stems (and sel)."""
    keep = [i for i, q in enumerate(rows) if q["image"] in stems and (sel is None or sel[i])]
    rr = [rows[i] for i in keep]
    img = np.array([q["image"] for q in rr])
    typ = np.array([q["type"] for q in rr])
    d = np.array([q["d"] for q in rr])
    x = np.array([val[i] for i in keep])
    Wb = boot(sorted(set(img)), img)
    one_w = np.ones(len(rr))
    isel, msel = typ == "i", typ == "m"
    rd, rx = d >= RHO, x >= RHO
    cm, li = msel & rd & ~rx, isel & rd & ~rx

    def blk(w):
        return dict(caught_m=rate(cm, msel, w), lost_i=rate(li, isel, w), net=rate(cm, msel, w) - rate(li, isel, w),
                    caught_of_relaxed_m=rate(cm, msel & rd, w), lost_of_relaxed_i=rate(li, isel & rd, w))
    pt, bt = blk(one_w), blk(Wb)
    mi = isel | msel

    def auc(v, w):
        return CSN.weighted_auc(v[mi], isel[mi], (w[None] if w.ndim == 1 else w)[:, mi])

    def mfr(v, w):
        r0 = rate(isel & rd, isel, w)
        if rate(isel & (v > 0), isel, w) < r0:
            return float("nan")
        return CSN.matched_fr(v[isel], w[isel], v[msel], w[msel], r0)
    A_d, A_x = float(auc(d, one_w)[0]), float(auc(x, one_w)[0])
    Ab_d, Ab_x = auc(d, Wb), auc(x, Wb)
    M_d, M_x = mfr(d, one_w), mfr(x, one_w)
    Mb_d = np.array([mfr(d, Wb[k]) for k in range(B_BOOT)])
    Mb_x = np.array([mfr(x, Wb[k]) for k in range(B_BOOT)])
    return dict(n_images=len(set(img)), n_i=int(isel.sum()), n_m=int(msel.sum()),
                counts=dict(caught_m=int(cm.sum()), lost_i=int(li.sum()), d_relaxed_m=int((msel & rd).sum()),
                            d_relaxed_i=int((isel & rd).sum()), newly_relaxed=int((~rd & rx).sum())),
                **{k: dict(v=float(pt[k]), ci=ci(bt[k])) for k in pt},
                auc_d=dict(v=A_d, ci=ci(Ab_d)), auc_x=dict(v=A_x, ci=ci(Ab_x)), d_auc=dict(v=A_x - A_d, ci=ci(Ab_x - Ab_d)),
                mfr_d=dict(v=M_d, ci=ci(Mb_d)), mfr_x=dict(v=M_x, ci=ci(Mb_x)), d_mfr=dict(v=M_x - M_d, ci=ci(Mb_x - Mb_d)))


def score_auc(rows, stems, sel):
    keep = [i for i, q in enumerate(rows) if q["image"] in stems and sel[i] and q["type"] in ("i", "m")]
    rr = [rows[i] for i in keep]
    if not rr:
        return None
    img = np.array([q["image"] for q in rr])
    pos = np.array([q["type"] == "m" for q in rr])
    sc = np.array([q["score"] for q in rr], float)
    Wb = boot(sorted(set(img)), img)
    return dict(n_i=int((~pos).sum()), n_m=int(pos.sum()), v=float(CSN.weighted_auc(sc, pos, np.ones((1, len(rr))))[0]),
                ci=ci(CSN.weighted_auc(sc, pos, Wb)))


def bar(res):
    n = res["net"]
    return dict(net=n["v"], ci=n["ci"], passed=bool(n["v"] > 0 and n["ci"][0] > -0.005))


def round2(workers):
    man = manifests()
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60:
        raise SystemExit(f"train has {len(train)} images, not 60")
    at7 = at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one2, [(s, {k: v for k, v in at7.items() if k[0] == s}, man) for s in train]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    chk = prescreen_check(rows)
    if not chk["passed"]:
        raise SystemExit(f"d pair values differ from the pre-screen: {chk}")
    r1 = {(q["image"], q["id"]): q["df"] for q in json.loads((OUT / "rows.json").read_text())}
    df_same = max(abs(q["v"]["df"] - r1[(q["image"], q["id"])]) for q in rows)
    sc = scopes_of(train)
    al = alpha_map()
    out = dict(check=chk, df_equals_round1_max_abs=df_same, task1={}, task2={}, task3={})
    # task 1
    for g in GATES:
        val = [q["v"]["df"] if al[q["image"]] <= g else q["d"] for q in rows]
        gated = [s for s in train if al[s] <= g]
        blk = dict(gated_images=gated, gated=compare(rows, gated, val))
        for k, stems in sc.items():
            blk[k] = compare(rows, stems, val)
        out["task1"][f"{g:.2f}"] = blk
    out["task1"]["bar"] = dict(setting="4.70", **bar(out["task1"]["4.70"]["train"]))
    # task 2
    cov = np.array([q["covered"] for q in rows])
    rel = np.array([q["d"] >= RHO for q in rows])
    for tt in T_GRID:
        val = [q["v"][f"t{tt}"] for q in rows]
        blk = {k: compare(rows, stems, val) for k, stems in sc.items()}
        blk["covered"] = compare(rows, train, val, cov)
        out["task2"][f"{tt}"] = blk
    out["task2"]["score_auc_covered"] = score_auc(rows, train, cov)
    out["task2"]["score_auc_covered_relaxed"] = score_auc(rows, train, cov & rel)
    out["task2"]["covered_n"] = {t_: int((cov & (np.array([q["type"] for q in rows]) == t_)).sum()) for t_ in ("i", "m")}
    best2 = max(T_GRID, key=lambda tt: out["task2"][f"{tt}"]["train"]["net"]["v"])
    out["task2"]["bar"] = dict(setting=f"{best2}", **bar(out["task2"][f"{best2}"]["train"]))
    # task 3
    for L_ in L_GRID:
        val = [q["v"][f"L{L_}"] for q in rows]
        out["task3"][f"{L_}"] = {k: compare(rows, stems, val) for k, stems in sc.items()}
    best3 = max(L_GRID, key=lambda L_: out["task3"][f"{L_}"]["train"]["net"]["v"])
    out["task3"]["bar"] = dict(setting=f"{best3}", **bar(out["task3"][f"{best3}"]["train"]))
    OUT2.mkdir(parents=True, exist_ok=True)
    (OUT2 / "rows.json").write_text(json.dumps(rows))
    (OUT2 / "info.json").write_text(json.dumps(info))
    (OUT2 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables2(out, info)
    (OUT2 / "tables.md").write_text(md)
    print(md)


def row2(name, r):
    dm = r["d_mfr"]
    return (f"| {name} | {r['n_images']} | {r['counts']['caught_m']} | {r['counts']['lost_i']} | {fmt0(r['caught_m'], 2)} | "
            f"{fmt0(r['lost_i'], 2)} | **{fmt(r['net'], 2)}** | {r['auc_x']['v']:.4f} | "
            f"{r['d_auc']['v']:+.4f} [{r['d_auc']['ci'][0]:+.4f}, {r['d_auc']['ci'][1]:+.4f}] | "
            f"{100 * r['mfr_x']['v']:.2f} | " + (fmt(dm, 2) if np.isfinite(dm["v"]) and np.isfinite(dm["ci"][0]) else "n/a") + " |")


HDR2 = ["| row | imgs | caught m | lost i | caught m % | lost i % | **net** points | AUC | ΔAUC vs d | matched m FR % | Δ matched |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]


def tables2(out, info):
    L = ["# Contour on d, round 2 (train only; in-sample screens)", "",
         f"Pair check (d vs the pre-screen): max |diff| {out['check']['max_abs']:.1e}; d + f equals round 1: max |diff| {out['df_equals_round1_max_abs']:.1e}.",
         "Rates in % of all pairs of the type in the row's scope; net = caught m rate − lost i rate; 95% image-bootstrap CIs. "
         "Screen bar: best setting's all-60 net > 0 and its lower CI bound > −0.5 points.", "",
         "## Task 1: α-gated ceiling contour on d", ""] + HDR2
    for g in ("4.70", "3.43"):
        b = out["task1"][g]
        L.append(row2(f"α ≤ {g}: gated images", b["gated"]))
        for k in ("train", "the42", "the38", "alpha_low", "alpha_mid", "alpha_high"):
            L.append(row2(f"α ≤ {g}: {'all 60' if k == 'train' else k}", b[k]))
    b = out["task1"]["bar"]
    L += ["", f"**Bar (α ≤ 4.70 on all 60):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}] → "
          f"{'PASSES' if b['passed'] else 'FAILS'}.", "", "## Task 2: contour ratio test on crossings", "",
          f"Covered pairs: i {out['task2']['covered_n']['i']}, m {out['task2']['covered_n']['m']}; crossings per image median "
          f"{np.median([v['crossings'] for v in info.values()]):.0f}; δ over all crossings: median "
          f"{np.median([x for v in info.values() for x in v['delta']]):.3f}, quartiles "
          f"{np.percentile([x for v in info.values() for x in v['delta']], [25, 75]).round(3).tolist()} log units.", ""]
    a, ar = out["task2"]["score_auc_covered"], out["task2"]["score_auc_covered_relaxed"]
    L += [f"AUC of δ (m vs i) on covered pairs: {a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] (i {a['n_i']}, m {a['n_m']}); "
          f"on covered pairs d relaxes: {ar['v']:.3f} [{ar['ci'][0]:.3f}, {ar['ci'][1]:.3f}] (i {ar['n_i']}, m {ar['n_m']}).", ""] + HDR2
    for tt in T_GRID:
        b = out["task2"][f"{tt}"]
        L.append(row2(f"t {tt}: covered pairs", b["covered"]))
        for k in ("train", "the42", "the38", "alpha_low", "alpha_mid", "alpha_high"):
            L.append(row2(f"t {tt}: {'all 60' if k == 'train' else k}", b[k]))
    b = out["task2"]["bar"]
    L += ["", f"**Bar (best t = {b['setting']}, all 60):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}] → "
          f"{'PASSES' if b['passed'] else 'FAILS'}.", "", "## Task 3: contour continuity", "",
          f"Relaxed pixels with no node within 5 px (zeroed at every L): median {np.median([v['stray_px'] / max(v['relaxed_px'], 1) for v in info.values()]) * 100:.1f}% per image.", ""] + HDR2
    for L_ in L_GRID:
        b = out["task3"][f"{L_}"]
        for k in ("train", "the42", "the38", "alpha_low", "alpha_mid", "alpha_high"):
            L.append(row2(f"L {L_}: {'all 60' if k == 'train' else k}", b[k]))
    b = out["task3"]["bar"]
    L += ["", f"**Bar (best L = {b['setting']}, all 60):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}] → "
          f"{'PASSES' if b['passed'] else 'FAILS'}.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- round 3 (METRICS.md "Contour on d, round 3")
OUT3 = OUT / "round3"
T3 = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
LOCAL_R = 15.0


def control_R(Rd, p):
    """R_c with shaping(R_c) = w_d^p (float64, stored float32)."""
    w = WE.shape(Rd)[0].astype(np.float64)
    return ((1.0 - w ** p) / 0.95).astype(np.float32)


def choose_p(rd_i, k):
    """tau between the k-th and (k+1)-th smallest relaxation of the d-relaxed i pairs (exactly k lost); p from tau."""
    v = np.sort(rd_i)
    lo, hi = v[k - 1], v[k]
    note = None
    if lo == hi:
        j = k
        while j < len(v) and v[j] == lo:
            j += 1
        lo, hi = v[j - 1], v[j]
        note = f"tie at r_(k); exact k impossible, {j} lost"
    tau = 0.5 * (lo + hi)
    return dict(k=int(k), tau=float(tau), p=float(np.log(0.5) / np.log(1.0 - tau)), r_k=float(lo), r_k1=float(hi), note=note)


def one3(job):
    stem, at7, man, p_g, p_h = job
    cv2.setNumThreads(1)
    R = {}
    for a in ARMS:
        f = PB.OUTW / a / f"{stem}.npz"
        if man["arms"][a][stem] != sha(f):
            raise SystemExit(f"{f}: not the registered R file")
        R[a] = np.load(f)["R"]
    Rd = R["d_soft_conf"]
    relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
    G = geometry(stem, relax_d, man)
    r, c = G["r"], G["c"]
    delta = log_steps(stem, G)
    dK = {}
    for si, v in delta.items():
        k = G["sites"][si]["curve"]
        dK[k] = max(dK.get(k, -np.inf), v)
    node_dK = np.array([dK.get(int(k), np.nan) if k >= 0 else np.nan for k in G["curve"]])
    # local: per node, the crossings of its own curve within LOCAL_R
    node_loc = np.full(len(r), np.nan)
    loc_sets = []
    for si, v in delta.items():
        s = G["sites"][si]
        near = (G["curve"] == s["curve"]) & (np.hypot(r - s["q"][0], c - s["q"][1]) <= LOCAL_R + 1e-9)
        loc_sets.append((v, near))
        node_loc[near] = np.fmax(node_loc[near], v)
    maps = {}
    for tt in T3:
        maps[f"W{tt}"] = unrelax(Rd, r, c, np.nan_to_num(node_dK, nan=-1.0) > tt)
        z = np.zeros(len(r), bool)
        for v, near in loc_sets:
            if v > tt:
                z |= near
        maps[f"Lo{tt}"] = unrelax(Rd, r, c, z)
    if p_g is not None:
        maps["ctl_g"] = control_R(Rd, p_g)
    maps["ctl_h"] = control_R(Rd, p_h)
    relax = {k: 1.0 - WE.shape(v)[0].astype(np.float64) for k, v in maps.items()}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rd.shape, bool)
    rows = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        x = at7[(stem, p["id"])]
        near = np.hypot(r - x[0], c - x[1]) <= ON_CURVE + 1e-9
        sw = node_dK[near & np.isfinite(node_dK)]
        sl = node_loc[near & np.isfinite(node_loc)]
        rows.append(dict(image=stem, id=p["id"], type=p["type"], d=float(relax_d[b[:, 0], b[:, 1]].max()),
                         v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()},
                         cov_W=bool(len(sw)), score_W=float(sw.max()) if len(sw) else None,
                         cov_Lo=bool(len(sl)), score_Lo=float(sl.max()) if len(sl) else None))
    return stem, rows, dict(crossings=len(delta))


def paired(rows, stems, va, vc):
    """arm - control: caught m (count, rate) and net, paired over the same resampled images."""
    keep = [i for i, q in enumerate(rows) if q["image"] in stems]
    img = np.array([rows[i]["image"] for i in keep])
    typ = np.array([rows[i]["type"] for i in keep])
    rd = np.array([rows[i]["d"] for i in keep]) >= RHO
    a, c_ = np.array([va[i] for i in keep]) >= RHO, np.array([vc[i] for i in keep]) >= RHO
    isel, msel = typ == "i", typ == "m"
    Wb = boot(sorted(set(img)), img)
    one_w = np.ones(len(keep))

    def f(w):
        ca, cc = rate(msel & rd & ~a, msel, w), rate(msel & rd & ~c_, msel, w)
        la, lc = rate(isel & rd & ~a, isel, w), rate(isel & rd & ~c_, isel, w)
        return ca - cc, (ca - la) - (cc - lc)
    pc, pn = f(one_w)
    bc, bn = f(Wb)
    return dict(caught_m_count=int((msel & rd & ~a).sum() - (msel & rd & ~c_).sum()),
                caught_m=dict(v=float(pc), ci=ci(bc)), net=dict(v=float(pn), ci=ci(bn)))


def round3(workers):
    man = manifests()
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    al = alpha_map()
    gated = [s for s in train if al[s] <= 4.70]
    r2 = {(q["image"], q["id"]): q for q in json.loads((OUT2 / "rows.json").read_text())}
    arm_g = {k: (q["v"]["df"] if al[q["image"]] <= 4.70 else q["d"]) for k, q in r2.items()}
    arm_h = {k: q["v"]["L20"] for k, q in r2.items()}
    lost = lambda arm: sum(1 for k, q in r2.items() if q["type"] == "i" and q["d"] >= RHO and arm[k] < RHO)
    k_g, k_h = lost(arm_g), lost(arm_h)
    pg = choose_p(np.array([q["d"] for q in r2.values() if q["type"] == "i" and q["d"] >= RHO and q["image"] in gated]), k_g)
    ph = choose_p(np.array([q["d"] for q in r2.values() if q["type"] == "i" and q["d"] >= RHO]), k_h)
    print("p_g", pg, "\np_h", ph, flush=True)
    at7 = at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one3, [(s, {k: v for k, v in at7.items() if k[0] == s}, man,
                                  pg["p"] if s in gated else None, ph["p"]) for s in train]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    # checks
    chk = dict(prescreen=prescreen_check(rows))
    chk["W_equals_round2"] = max(abs(q["v"][f"W{tt}"] - r2[(q["image"], q["id"])]["v"][f"t{tt}"]) for q in rows for tt in (0.1, 0.2, 0.3))
    for name, P, stems in (("ctl_g", pg["p"], gated), ("ctl_h", ph["p"], train)):
        dev = [abs(q["v"][name] - (1 - (1 - q["d"]) ** P)) for q in rows if q["image"] in stems]
        chk[f"{name}_analytic_max_abs"] = float(max(dev))
    out = dict(check=chk, p_g=pg, p_h=ph, task1={}, task2={})
    sc = scopes_of(train)
    # task 1
    for name, P, stems, arm in (("g", pg, gated, arm_g), ("h", ph, train, arm_h)):
        vc = [q["v"][f"ctl_{name}"] if q["image"] in stems else q["d"] for q in rows]
        va = [arm[(q["image"], q["id"])] for q in rows]
        blk = dict(all60=compare(rows, train, vc), arm_all60=compare(rows, train, va), paired_all60=paired(rows, train, va, vc))
        if name == "g":
            blk.update(affected=compare(rows, gated, vc), arm_affected=compare(rows, gated, va),
                       paired_affected=paired(rows, gated, va, vc))
        # caught m range over tau in (r_k, r_k+1]
        rr = [q for q in rows if q["image"] in stems and q["type"] == "m" and q["d"] >= RHO]
        dv = np.array([q["d"] for q in rr])
        blk["caught_m_range_same_lost_i"] = [int((dv < P["r_k"] + 1e-12).sum()), int((dv < P["r_k1"]).sum())]
        out["task1"][name] = blk
    # task 2
    cov = {v: np.array([q[f"cov_{v}"] for q in rows]) for v in ("W", "Lo")}
    rel = np.array([q["d"] >= RHO for q in rows])
    for v in ("W", "Lo"):
        for tt in T3:
            val = [q["v"][f"{v}{tt}"] for q in rows]
            blk = {k: compare(rows, stems, val) for k, stems in sc.items()}
            blk["covered"] = compare(rows, train, val, cov[v])
            out["task2"][f"{v}{tt}"] = blk
        for q in rows:
            q["score"] = q[f"score_{v}"]
        out["task2"][f"auc_{v}"] = dict(covered=score_auc(rows, train, cov[v]), covered_relaxed=score_auc(rows, train, cov[v] & rel),
                                        n_i=int((cov[v] & (np.array([q['type'] for q in rows]) == "i")).sum()),
                                        n_m=int((cov[v] & (np.array([q['type'] for q in rows]) == "m")).sum()))
    keys = [f"{v}{tt}" for v in ("W", "Lo") for tt in T3]
    best = max(keys, key=lambda k: out["task2"][k]["train"]["net"]["v"])
    out["task2"]["bar"] = dict(setting=best, **bar(out["task2"][best]["train"]))
    OUT3.mkdir(parents=True, exist_ok=True)
    for q in rows:
        q.pop("score", None)
    (OUT3 / "rows.json").write_text(json.dumps(rows))
    (OUT3 / "info.json").write_text(json.dumps(info))
    (OUT3 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables3(out)
    (OUT3 / "tables.md").write_text(md)
    print(md)


def tables3(out):
    ck = out["check"]
    L = ["# Contour on d, round 3 (train only; in-sample)", "",
         f"Checks: d vs pre-screen max |diff| {ck['prescreen']['max_abs']:.1e}; whole-contour t 0.1-0.3 vs round 2 max |diff| "
         f"{ck['W_equals_round2']:.1e}; control g vs 1 - (1 - r_d)^p max |diff| {ck['ctl_g_analytic_max_abs']:.1e}; control h "
         f"{ck['ctl_h_analytic_max_abs']:.1e}.", "", "## Task 1: level controls (w_d^p on the arm's images, matched on lost i)", ""]
    for name in ("g", "h"):
        P = out[f"p_{name}"]
        L.append(f"- control {name}: k = {P['k']} lost i, τ = {P['tau']:.4f} (between {P['r_k']:.4f} and {P['r_k1']:.4f}), "
                 f"**p = {P['p']:.4f}**" + (f" ({P['note']})" if P["note"] else "") +
                 f"; caught m over the same-lost-i interval: {out['task1'][name]['caught_m_range_same_lost_i']}")
    L += [""] + HDR2
    for name in ("g", "h"):
        b = out["task1"][name]
        L.append(row2(f"arm {name}: all 60", b["arm_all60"]))
        L.append(row2(f"control d_lvl_{name}: all 60", b["all60"]))
        if name == "g":
            L.append(row2("arm g: 17 affected", b["arm_affected"]))
            L.append(row2("control d_lvl_g: 17 affected", b["affected"]))
    L += ["", "| arm − control | caught m (count) | caught m, points [CI] | net, points [CI] |", "|---|---|---|---|"]
    for name, keys in (("g", ("paired_all60", "paired_affected")), ("h", ("paired_all60",))):
        for k in keys:
            d = out["task1"][name][k]
            L.append(f"| {name} {k.split('_')[1]} | {d['caught_m_count']:+d} | {fmt(d['caught_m'], 2)} | {fmt(d['net'], 2)} |")
    L += ["", "## Task 2: ratio test extended (W = whole contour, Lo = local 15 px)", ""]
    for v in ("W", "Lo"):
        a = out["task2"][f"auc_{v}"]
        L.append(f"- {v}: covered i {a['n_i']}, m {a['n_m']}; AUC of δ (m vs i) on covered {a['covered']['v']:.3f} "
                 f"[{a['covered']['ci'][0]:.3f}, {a['covered']['ci'][1]:.3f}]; on covered relaxed {a['covered_relaxed']['v']:.3f}")
    L += [""] + HDR2
    for v in ("W", "Lo"):
        for tt in T3:
            b = out["task2"][f"{v}{tt}"]
            L.append(row2(f"{v} t {tt}: covered", b["covered"]))
            L.append(row2(f"{v} t {tt}: all 60", b["train"]))
    b = out["task2"]["bar"]
    L += ["", f"**Bar (best of 12 = {b['setting']}, all 60):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, "
          f"{100 * b['ci'][1]:+.2f}] → {'PASSES' if b['passed'] else 'FAILS'}.", "",
          "Scopes (the 42, the 38, α terciles) for every setting are in results.json.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- round 4 (METRICS.md "Contour on d, round 4")
OUT4 = OUT / "round4"
STAGE6 = PB.SHARED / "eval" / "stage6" / "rows.json"
CMASK = CONTOUR / "illumination_edge" / "outputs" / "ceiling_contour" / "masks" / "C_w40_g0_v0.3_L10"
CCALLS = CONTOUR / "illumination_edge" / "outputs" / "ceiling_contour"
C_COL = [f"{k}_w{w}_g{g}_v{v}_L{L}" for k in "ABC" for w in (20, 40) for g in (0, 2) for v in (0.3, 0.5)
         for L in (10, 20)].index("C_w40_g0_v0.3_L10")


def patch_label(G, x, y, r):
    H, W = G.shape
    v = G[max(y - r, 0):min(y + r, H - 1) + 1, max(x - r, 0):min(x + r, W - 1) + 1].ravel()
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])


def diag_images():
    st = PB.split_table()
    rows = json.loads(STAGE6.read_text())["cfg3.batch20k"]
    if any(st[s]["split"] != "val" for s in rows):
        raise SystemExit("stage6 rows hold a non-val image")
    rk = []
    for s, rr in rows.items():
        m = [q for q in rr if q["kind"] == "m" and q["el0.30"]]
        f = [q for q in m if q["fail0.30"]]
        rk.append((-len(f) / max(len(m), 1), -len(f), s, len(f), len(m)))
    rk.sort()
    top = [x for x in rk if x[2] != "acharya_mrudula_039"][:3]
    return ["acharya_mrudula_039"] + [x[2] for x in top], {x[2]: dict(fail=x[3], eligible=x[4], ER_m=x[3] / max(x[4], 1)) for x in rk}, rows


def diag():
    stems, rates, grades = diag_images()
    man = manifests()
    at7 = at7_map()
    stored = [json.loads(l) for l in open(CCALLS / "pair_rows.jsonl")]
    calls = np.load(CCALLS / "pair_calls.npy")[:, C_COL]
    stored_call = {(r["image"], r["id"]): bool(v) for r, v in zip(stored, calls)}
    disc = np.zeros((5, 5), np.uint8)
    yy, xx = np.mgrid[-2:3, -2:3]
    disc[(yy * yy + xx * xx) <= 4] = 1
    out, per = [], {}
    for s in stems:
        fail = [q for q in grades[s] if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]]
        R = {}
        for a in ("a_cfg3", "c_disc_conf", "d_soft_conf", "b_disc_cand", "f_cand_ceiling"):
            f = PB.OUTW / a / f"{s}.npz"
            if a in man["arms"] and man["arms"][a][s] != sha(f):
                raise SystemExit(f"{f}: not the registered R file")
            R[a] = np.load(f)["R"]
        rel = {a: 1.0 - WE.shape(R[a])[0].astype(np.float64) for a in ("a_cfg3", "c_disc_conf", "d_soft_conf")}
        M = (R["b_disc_cand"].astype(np.float64) - R["f_cand_ceiling"].astype(np.float64)) > 1e-6
        Cm = np.load(CMASK / f"{s}.npz")["C"].astype(bool)
        Cd = cv2.dilate(Cm.astype(np.uint8), disc).astype(bool)
        G = np.load(PB.SHARED / "bundles" / "a_cfg3.g_none.r_frozen" / f"{s}.npz")["group_ids"]
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        P = {p["id"]: p for p in json.loads(txt)["pairs"]}
        ones = np.ones(Cm.shape, bool)
        for q in fail:
            p = P[q["id"]]
            b = MC.seg_hits(MT.qd(p), ones)
            x = at7[(s, q["id"])]
            la = patch_label(G, int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
            lb = patch_label(G, int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
            row = dict(image=s, id=q["id"], E=q["E"], ceiling_call=bool(Cd[x[0], x[1]]), stored_call=stored_call[(s, q["id"])],
                       f_removes=bool(M[b[:, 0], b[:, 1]].any()), same_group=la == lb, groups=[la, lb],
                       relax={a: float(v[b[:, 0], b[:, 1]].max()) for a, v in rel.items()})
            out.append(row)

    def cls(r, a):
        w, g = r["relax"][a] >= RHO, r["same_group"]
        return "both" if (w and g) else ("weight only" if w else ("region only" if g else "neither"))
    CL = ("weight only", "region only", "both", "neither")
    summ = {}
    for a in ("a_cfg3", "c_disc_conf", "d_soft_conf"):
        tab = {s: {k: sum(1 for r in out if r["image"] == s and cls(r, a) == k) for k in CL} for s in stems}
        tab["pooled"] = {k: sum(1 for r in out if cls(r, a) == k) for k in CL}
        summ[a] = tab
    pooled = summ["a_cfg3"]["pooled"]
    res = dict(images=stems, rates={s: rates[s] for s in stems}, n_failing=len(out),
               ceiling_call_matches_stored=all(r["ceiling_call"] == r["stored_call"] for r in out),
               ceiling_called=sum(r["ceiling_call"] for r in out), f_removes=sum(r["f_removes"] for r in out),
               same_group=sum(r["same_group"] for r in out),
               relaxed={a: sum(r["relax"][a] >= RHO for r in out) for a in ("a_cfg3", "c_disc_conf", "d_soft_conf")},
               classes=summ, dominant=max(CL, key=lambda k: pooled[k]),
               per_image={s: dict(n=sum(1 for r in out if r["image"] == s),
                                  ceiling_called=sum(r["ceiling_call"] for r in out if r["image"] == s),
                                  f_removes=sum(r["f_removes"] for r in out if r["image"] == s),
                                  same_group=sum(r["same_group"] for r in out if r["image"] == s),
                                  relaxed={a: sum(r["relax"][a] >= RHO for r in out if r["image"] == s)
                                           for a in ("a_cfg3", "c_disc_conf", "d_soft_conf")}) for s in stems})
    OUT4.mkdir(parents=True, exist_ok=True)
    (OUT4 / "diag_rows.json").write_text(json.dumps(out, indent=1))
    (OUT4 / "diag.json").write_text(json.dumps(res, indent=1))
    L = ["# Round 4, item 1: configuration 3's failing material pairs on val (development)", "",
         f"Ceiling call equals the stored pair_calls column on every pair: {res['ceiling_call_matches_stored']}.", "",
         "| image | ER_m cfg3 (fail / elig) | failing m | ceiling C calls edge | f removes on segment | same frozen group | relaxed cfg3 | relaxed c | relaxed d |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in stems:
        pi, rt = res["per_image"][s], rates[s]
        L.append(f"| {s} | {100 * rt['ER_m']:.0f}% ({rt['fail']} / {rt['eligible']}) | {pi['n']} | {pi['ceiling_called']} | {pi['f_removes']} | "
                 f"{pi['same_group']} | {pi['relaxed']['a_cfg3']} | {pi['relaxed']['c_disc_conf']} | {pi['relaxed']['d_soft_conf']} |")
    L.append(f"| pooled | | {len(out)} | {res['ceiling_called']} | {res['f_removes']} | {res['same_group']} | "
             f"{res['relaxed']['a_cfg3']} | {res['relaxed']['c_disc_conf']} | {res['relaxed']['d_soft_conf']} |")
    L += ["", "Attribution (relaxed ≥ 0.5 by the named weight; same group on configuration 3's frozen groups):", "",
          "| weight | image | weight only | region only | both | neither |", "|---|---|---|---|---|---|"]
    for a in ("a_cfg3", "c_disc_conf", "d_soft_conf"):
        for s in stems + ["pooled"]:
            t = summ[a][s]
            L.append(f"| {a} | {s} | {t['weight only']} | {t['region only']} | {t['both']} | {t['neither']} |")
    L += ["", f"**Dominant under configuration 3 (pooled): {res['dominant']}.**", ""]
    (OUT4 / "diag.md").write_text("\n".join(L))
    print("\n".join(L))


def cceil(workers):
    man = manifests()
    man["arms"]["c_disc_conf"] = {s: e["file_sha256"] for s, e in json.loads(
        (C.CODEBASE / json.loads((PB.CFG_DIR / "weights" / "c_disc_conf.json").read_text())["reference"]["manifest"]).read_text())["images"].items()}
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60:
        raise SystemExit("train is not 60")
    rows = []
    for s in train:
        R = {}
        for a in ("b_disc_cand", "c_disc_conf", "f_cand_ceiling"):
            f = PB.OUTW / a / f"{s}.npz"
            if man["arms"][a][s] != sha(f):
                raise SystemExit(f"{f}: not the registered R file")
            R[a] = np.load(f)["R"]
        Rc = R["c_disc_conf"]
        M = (R["b_disc_cand"].astype(np.float64) - R["f_cand_ceiling"].astype(np.float64)) > 1e-6
        rc = 1.0 - WE.shape(Rc)[0].astype(np.float64)
        rcf = 1.0 - WE.shape(np.where(M, np.float32(0), Rc).astype(Rc.dtype))[0].astype(np.float64)
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        ones = np.ones(Rc.shape, bool)
        for p in json.loads(txt)["pairs"]:
            if p["type"] not in TYPES:
                continue
            b = MC.seg_hits(MT.qd(p), ones)
            rows.append(dict(image=s, id=p["id"], type=p["type"], d=float(rc[b[:, 0], b[:, 1]].max()),
                             cf=float(rcf[b[:, 0], b[:, 1]].max()), _Rc=None))
    # check c against the pre-screen
    meta = json.loads((PRESCREEN / "pair_meta.json").read_text())
    pv = np.load(PRESCREEN / "pair_values.npz")["c_disc_conf__none"]
    ref = {(m["image"], m["id"]): float(v) for m, v in zip(meta, pv)}
    chk = max(abs(q["d"] - ref[(q["image"], q["id"])]) for q in rows)
    if chk > 1e-6:
        raise SystemExit(f"c pair values differ from the pre-screen: {chk}")
    k = sum(1 for q in rows if q["type"] == "i" and q["d"] >= RHO and q["cf"] < RHO)
    P = choose_p(np.array([q["d"] for q in rows if q["type"] == "i" and q["d"] >= RHO]), k)
    for q in rows:
        q.pop("_Rc")
        q["ctl"] = 1.0 - (1.0 - q["d"]) ** P["p"]           # pair readout of w_c^p (monotone in w; checked in round 3)
    sc = scopes_of(train)
    va = [q["cf"] for q in rows]
    vc = [q["ctl"] for q in rows]
    out = dict(check_c_vs_prescreen=chk, p=P, arm={k_: compare(rows, st_, va) for k_, st_ in sc.items()},
               control={k_: compare(rows, st_, vc) for k_, st_ in sc.items()}, paired=paired(rows, train, va, vc))
    lost_c = sum(1 for q in rows if q["type"] == "i" and q["d"] >= RHO and q["ctl"] < RHO)
    out["control_lost_i"] = lost_c
    out["bar"] = dict(setting="c_ceil", **bar(out["arm"]["train"]))
    OUT4.mkdir(parents=True, exist_ok=True)
    (OUT4 / "cceil_rows.json").write_text(json.dumps(rows))
    (OUT4 / "cceil.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Round 4, item 2: c + ceiling contour against c alone (train, 60)", "",
         f"c vs pre-screen max |diff| {chk:.1e}. Level control w_c^p: k = {P['k']} lost i, τ = {P['tau']:.4f}, p = {P['p']:.4f} "
         f"(control loses {lost_c} i)" + (f"; {P['note']}" if P["note"] else "") + ".", ""] + HDR2
    for k_ in sc:
        L.append(row2(f"c_ceil: {'all 60' if k_ == 'train' else k_}", out["arm"][k_]))
    for k_ in sc:
        L.append(row2(f"control c_lvl: {'all 60' if k_ == 'train' else k_}", out["control"][k_]))
    d_ = out["paired"]
    b = out["bar"]
    L += ["", f"Arm − control (all 60): caught m {d_['caught_m_count']:+d}, {fmt(d_['caught_m'], 2)} points; net {fmt(d_['net'], 2)}.", "",
          f"**Bar (all 60):** net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}] → {'PASSES' if b['passed'] else 'FAILS'}.", ""]
    (OUT4 / "cceil.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "test", "round2", "round3", "diag", "cceil"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.workers)
    elif a.cmd == "round2":
        round2(a.workers)
    elif a.cmd == "round3":
        round3(a.workers)
    elif a.cmd == "diag":
        diag()
    elif a.cmd == "cceil":
        cceil(a.workers)
    else:
        res = json.loads((OUT / "results.json").read_text())
        if not res["task2_sizing"]["bar"]["passed"]:
            raise SystemExit(f"sizing bar failed ({res['task2_sizing']['bar']['share']:.3f} < 0.20): the test is not built")
        raise SystemExit("ratio test: not implemented until the sizing bar passes")


if __name__ == "__main__":
    main()
