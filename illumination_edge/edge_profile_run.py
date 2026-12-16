#!/usr/bin/env python3
"""Edge-profile cue on the Sobel-base caches (METRICS.md "Edge-profile cue on the Sobel-base caches"). log_chromaticity env:

    illumination_edge/run.sh edge_profile_run.py synth                # item 6 (label-free)
    illumination_edge/run.sh edge_profile_run.py dfull [--workers 16] # item 3, label-free: writes dfull.json, opens no labels
    illumination_edge/run.sh edge_profile_run.py pairs [--workers 16] # items 3 (validation), 4, 5, 7 (labelled)
    illumination_edge/run.sh edge_profile_run.py tables

OpenCV and numpy only on image data; plots are drawn with cv2 and never read back.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import norm, pearsonr, spearmanr

import common as C
import sobel_base_run as SBR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import edge_profile as EP   # noqa: E402
from edges import sobel_base as SB     # noqa: E402
import m_confusion as MC               # noqa: E402

OUT = C.OUT / "edge_profile"
CACHE = SBR.CACHE
TAG = SBR.TAG
RHO = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8d_rev" / "rho"
FEATS = ("log_r", "w_e", "beta", "beta_pol", "log_q", "abs_log_q")
QS = (10, 25, 50, 75, 90)
SPOT = {"taiwei_cui_070": ["t=1794176887209", "t=1794165897383"],
        "taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171590032", "t=1794171588342", "t=1794166135247",
                           "t=1794171635191", "t=1794171617879"]}
SPOT_NOTE = {"t=1794176887209": "thin shadow", "t=1794165897383": "thin shadow under the car",
             "t=1794166422173": "asphalt / painted line", "t=1794166444532": "asphalt / painted line",
             "t=1794171590032": "manhole seam", "t=1794171588342": "manhole seam", "t=1794166135247": "manhole seam",
             "t=1794171635191": "postbox", "t=1794171617879": "postbox"}
BLUE, ORANGE = (0xe0, 0x7d, 0x25), (0x30, 0x72, 0xf4)          # BGR of #257de0, #f47230
INK, INK2, GRID = (0x22, 0x22, 0x22), (0x70, 0x70, 0x70), (0xe6, 0xe6, 0xe6)


def caches(stem, ks=(3, 7, 9)):
    return {k: SB.read_cache(CACHE, stem, k)[0] for k in ks}


# ================================================================ item 6: synthetic calibration
def synth():
    N, c0 = 256, 128.0
    n0, base = SBR.N0, SBR.BASE
    xx = np.mgrid[0:N, 0:N][1].astype(np.float64)
    o = (np.arange(8) + 0.5) / 8 - 0.5

    def area(f):
        return np.mean([f(xx + d) for d in o], 0)

    def band(width, edge):
        x1, x2 = c0 - width / 2, c0 + width / 2
        if edge == 0:
            return area(lambda x: ((x >= x1) & (x < x2)).astype(float))
        s = edge / 2.5631
        return norm.cdf((xx - x1) / s) - norm.cdf((xx - x2) / s)

    def step(w):
        return area(lambda x: (x >= c0).astype(float)) if w == 0 else norm.cdf((xx - c0) / (w / 2.5631))

    shapes = [(f"step w{w}", step(w)) for w in (0, 2, 4, 8)]
    shapes += [(f"dark band W{W} edge{e}", -band(W, e)) for W in (2, 4, 8) for e in (0, 2, 4)]
    shapes += [(f"step + dark band W{W} edge{e}", step(2) - band(W, e)) for W in (2, 4, 8) for e in (0, 2)]
    rows = []
    for name, f in shapes:
        Limg = SBR.plane(f, n0)
        m = {k: SB.detect(Limg, n0, k) for k in (3, 7, 9)}
        row = N // 2
        x = int(np.argmax(m[7]["vmag"][row, 40:-40])) + 40
        P = EP.sample_profiles(Limg, [row], [x], [m[7]["e_angle"][row, x]])
        d = {k: float(v[0]) for k, v in EP.descriptors(EP.project(P, n0[None])).items()}
        rows.append(dict(shape=name, x=x, r=float(m[3]["vmag"][row, x] / m[9]["vmag"][row, x]), **d))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synth.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['shape']:28s} beta {r['beta']:.3f} pol {r['pol']:+.0f} W {r['W']:.2f}{'+' if r['W_cens'] else ''} "
              f"w_e {r['w_e']:.2f} c {r['c']:.3f} r {r['r']:.3f}")


# ================================================================ item 3: D_full (label-free)
def dfull_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    img = SB.load_rgb(SBR.img_path(stem))
    logI = SB.log_image(img)
    isd = SB.load_isd(SBR.isd_path(stem), img.shape)
    c7 = caches(stem, (7,))[7]
    return dict(stem=stem, set=setname, **EP.d_full(logI, isd, c7))


def dfull(workers):
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = list(ex.map(dfull_one, J))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dfull.json").write_text(json.dumps({r["stem"]: r for r in recs}, indent=1))
    v = np.array([r["D_full"] for r in recs])
    print(f"D_full: n {len(v)}, NaN {int(np.isnan(v).sum())}, median {np.nanmedian(v):.3f}, range {np.nanmin(v):.3f}-{np.nanmax(v):.3f}")


# ================================================================ items 3 (validation), 4, 5, 7
def patch(arr, valid, x, y, r):
    H, W = valid.shape
    sl = (slice(max(y - r, 0), min(y + r, H - 1) + 1), slice(max(x - r, 0), min(x + r, W - 1) + 1))
    ok = valid[sl]
    return arr[sl][ok], int(ok.sum())


def pairs_one(job):
    cv2.setNumThreads(1)
    setname, stem, Dfull, at7 = job
    txt = subprocess.run(["git", "show", f"{TAG}:metrics/annotations/{stem}.json"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    img = SB.load_rgb(SBR.img_path(stem))
    H, W = img.shape[:2]
    logI = SB.log_image(img)
    l64 = C.log_rgb(img)
    valid = C.valid_mask(img)
    isd = SB.load_isd(SBR.isd_path(stem), img.shape)
    M = caches(stem)
    ones = np.ones((H, W), bool)
    rows, val, prof = [], [], {}
    sel = [p for p in ann["pairs"] if p["type"] in ("i", "m", "b")]
    pts = []
    for p in sel:
        q = dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])
        px = MC.seg_hits(q, ones)
        j = int(np.argmax(M[7]["vmag"][px[:, 0], px[:, 1]]))
        y, x = int(px[j, 0]), int(px[j, 1])
        if at7.get(p["id"]) != [y, x]:
            raise SystemExit(f"{stem} {p['id']}: argmax {[y, x]} != pairs.jsonl at7 {at7.get(p['id'])}")
        pts.append((y, x))
    if sel:
        rr = np.array([a for a, _ in pts])
        cc = np.array([b for _, b in pts])
        P = EP.sample_profiles(logI, rr, cc, M[7]["e_angle"][rr, cc])
        p_ = EP.project(P, isd[rr, cc])
        D = EP.descriptors(p_)
        v3, v9 = M[3]["vmag"][rr, cc].astype(np.float64), M[9]["vmag"][rr, cc].astype(np.float64)
        rr_ = np.divide(v3, v9, out=np.full(len(v3), np.nan), where=v9 > 0)
        for i, p in enumerate(sel):
            r = dict(image=stem, set=setname, id=p["id"], type=p["type"], at=[int(rr[i]), int(cc[i])],
                     cos7=float(M[7]["cos"][rr[i], cc[i]]), vmag7=float(M[7]["vmag"][rr[i], cc[i]]),
                     mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2, D_full=Dfull, r=float(rr_[i]),
                     **{k: (bool(v[i]) if k == "W_cens" else float(v[i])) for k, v in D.items()})
            r["q"] = r["c"] / Dfull if np.isfinite(Dfull) and Dfull > 0 else float("nan")
            rows.append(r)
            g = SBR.group_of(r["mx"], r["my"]) if stem == "taiwei_cui_084" else None
            if p["id"] in SPOT.get(stem, []) or g == "upper rail line":
                prof[p["id"]] = dict(p=p_[i].tolist(), P=P[i].astype(float).tolist())
    # D_full validation: i pairs' lit - dark along n from patch means
    for p in ann["pairs"]:
        if p["type"] != "i":
            continue
        le = p.get("lit_end")
        if le not in ("A", "B"):
            val.append(dict(id=p["id"], diff=None, reason="no lit_end"))
            continue
        dk = "B" if le == "A" else "A"
        a, na = patch(l64, valid, p[le]["x"], p[le]["y"], p[le]["r"])
        b, nb = patch(l64, valid, p[dk]["x"], p[dk]["y"], p[dk]["r"])
        ia, _ = patch(isd, valid, p[le]["x"], p[le]["y"], p[le]["r"])
        ib, _ = patch(isd, valid, p[dk]["x"], p[dk]["y"], p[dk]["r"])
        if not na or not nb:
            val.append(dict(id=p["id"], diff=None, reason="empty patch"))
            continue
        nb_ = np.concatenate([ia, ib]).astype(np.float64).mean(0)
        nb_ /= np.linalg.norm(nb_)
        val.append(dict(id=p["id"], diff=float((a.mean(0) - b.mean(0)) @ nb_)))
    return dict(stem=stem, set=setname, rows=rows, val=val, prof=prof, ann_sha256=hashlib.sha256(txt.encode()).hexdigest())


def oriented_auc(pos, neg, sign):
    pos = [sign * v for v in pos if np.isfinite(v)]
    neg = [sign * v for v in neg if np.isfinite(v)]
    return SBR.auc(pos, neg)


SCORES = {"r": ("r", -1.0, None), "w_e": ("w_e", 1.0, None), "beta": ("beta", 1.0, None),
          "polarity (beta>=0.5)": ("pol", -1.0, "band"), "|log q|": ("abs_log_q", -1.0, None),
          "max(0, log q)": ("pos_log_q", -1.0, None)}


def enrich(r):
    r["log_r"] = float(np.log(r["r"])) if np.isfinite(r["r"]) and r["r"] > 0 else float("nan")
    r["log_q"] = float(np.log(r["q"])) if np.isfinite(r["q"]) and r["q"] > 0 else float("nan")
    r["abs_log_q"] = abs(r["log_q"])
    r["pos_log_q"] = max(0.0, r["log_q"]) if np.isfinite(r["log_q"]) else float("nan")
    r["beta_pol"] = r["beta"] * r["pol"]
    return r


def subset(rows):
    m = [r["cos7"] for r in rows if r["type"] == "m" and np.isfinite(r["cos7"])]
    cut = float(np.median(m))
    return cut, [r for r in rows if r["type"] in ("i", "m") and np.isfinite(r["cos7"]) and r["cos7"] >= cut]


def auc_table(S, stems):
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    out = {}
    for name, (f, sg, filt) in SCORES.items():
        R = [r for r in S if (filt is None or (np.isfinite(r["beta"]) and r["beta"] >= 0.5))]
        I = [(r["image"], r[f]) for r in R if r["type"] == "i"]
        Mm = [(r["image"], r[f]) for r in R if r["type"] == "m"]
        a = oriented_auc([v for _, v in I], [v for _, v in Mm], sg)
        nn = sum(not np.isfinite(v) for _, v in I + Mm)
        e = dict(auc=a, n_i=sum(np.isfinite(v) for _, v in I), n_m=sum(np.isfinite(v) for _, v in Mm), n_nan=nn)
        if a is not None:
            pi = {s: [v for t, v in I if t == s] for s in stems}
            pm = {s: [v for t, v in Mm if t == s] for s in stems}
            bs = [x for b in idx for x in [oriented_auc([v for j in b for v in pi[stems[j]]], [v for j in b for v in pm[stems[j]]], sg)]
                  if x is not None]
            e["ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[name] = e
    return out


def fit_logreg(X, y, C=1.0, tol=1e-10):
    n, d = X.shape
    Xa = np.c_[X, np.ones(n)]
    w = np.zeros(d + 1)
    pen = np.r_[np.ones(d), 0.0]
    for _ in range(200):
        z = Xa @ w
        s = 0.5 * (1 + np.tanh(z / 2))
        g = pen * w + C * Xa.T @ (s - y)
        if np.linalg.norm(g) < tol:
            break
        Hm = np.diag(pen) + C * (Xa * (s * (1 - s))[:, None]).T @ Xa
        w -= np.linalg.solve(Hm, g)
    return w[:d], w[d]


def matrix(S):
    X = np.array([[r[f] for f in FEATS] for r in S], float)
    y = np.array([1.0 if r["type"] == "i" else 0.0 for r in S])
    ok = np.isfinite(X).all(1)
    return X[ok], y[ok], int((~ok).sum()), [r for r, k in zip(S, ok) if k]


def quant(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return {f"q{q}": float(np.percentile(v, q)) for q in QS} if len(v) else None


def thin_table(rows):
    T_ = [r for r in rows if np.isfinite(r["beta"]) and r["beta"] >= 0.5 and np.isfinite(r["W"]) and r["W"] <= 8 and not r["W_cens"]]
    out = {}
    lq = np.log(1.5)
    for t in ("i", "m", "b"):
        R = [r for r in T_ if r["type"] == t]
        if not R:
            out[t] = dict(n=0)
            continue
        cons = [r["pol"] == -1 and np.isfinite(r["log_q"]) and (abs(r["log_q"]) <= lq or (r["log_q"] < -lq and r["w_e"] >= r["W"] / 2))
                for r in R]
        out[t] = dict(n=len(R), dist={f: quant([r[f] for r in R]) for f in ("r", "w_e", "beta", "W", "c", "q", "log_q")},
                      share_pol_neg=float(np.mean([r["pol"] == -1 for r in R])),
                      share_q_gt_1_5=float(np.mean([np.isfinite(r["q"]) and r["q"] > 1.5 for r in R])),
                      share_q_near=float(np.mean([np.isfinite(r["log_q"]) and abs(r["log_q"]) <= lq for r in R])),
                      share_q_lt=float(np.mean([np.isfinite(r["log_q"]) and r["log_q"] < -lq for r in R])),
                      share_bidr=float(np.mean(cons)))
    return out


# ---------------------------------------------------------------- plots (cv2)
def _txt(img, s, org, scale=0.5, color=INK, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def scatter(S, path, title, xr, yr):
    Wd, Ht, l, r_, t_, b_ = 960, 740, 80, 220, 80, 70
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    X0, X1, Y0, Y1 = l, Wd - r_, t_, Ht - b_
    fx = lambda v: int(round(X0 + (v - xr[0]) / (xr[1] - xr[0]) * (X1 - X0)))
    fy = lambda v: int(round(Y1 - (v - yr[0]) / (yr[1] - yr[0]) * (Y1 - Y0)))
    for v in np.arange(np.ceil(xr[0] / 4) * 4, xr[1] + 1e-9, 4):
        cv2.line(img, (fx(v), Y0), (fx(v), Y1), GRID, 1)
        _txt(img, f"{v:g}", (fx(v) - 8, Y1 + 20), 0.45, INK2)
    for v in np.arange(np.ceil(yr[0]), yr[1] + 1e-9, 1.0):
        cv2.line(img, (X0, fy(v)), (X1, fy(v)), GRID, 1)
        _txt(img, f"{v:g}", (X0 - 34, fy(v) + 5), 0.45, INK2)
    for xx in range(X0, X1, 12):
        cv2.line(img, (xx, fy(0)), (min(xx + 6, X1), fy(0)), INK2, 1)
    _txt(img, "w_e (px)", ((X0 + X1) // 2 - 30, Ht - 25), 0.55)
    _txt(img, "log q = log(c / D_full)", (8, 58), 0.5, INK2)
    _txt(img, title, (X0, 25), 0.55)
    ok = [r for r in S if np.isfinite(r["w_e"]) and np.isfinite(r["log_q"])]
    order = np.random.default_rng(0).permutation(len(ok))
    ov = img.copy()
    for k in order:
        r = ok[k]
        px, py = fx(np.clip(r["w_e"], *xr)), fy(np.clip(r["log_q"], *yr))
        col = BLUE if r["type"] == "i" else ORANGE
        if np.isfinite(r["beta"]) and r["beta"] >= 0.5:
            cv2.circle(ov, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (px, py), 4, col, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(ov, (px - 6, py - 6), (px + 6, py + 6), (255, 255, 255), -1)
            cv2.rectangle(ov, (px - 4, py - 4), (px + 4, py + 4), col, -1)
    img = cv2.addWeighted(ov, 0.7, img, 0.3, 0)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), INK2, 1)
    lx, ly = X1 + 20, Y0 + 10
    for i, (lab, col, band) in enumerate([("i, band", BLUE, True), ("i, step", BLUE, False), ("m, band", ORANGE, True),
                                          ("m, step", ORANGE, False)]):
        y = ly + 28 * i
        if band:
            cv2.circle(img, (lx + 6, y), 5, col, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (lx + 1, y - 5), (lx + 11, y + 5), col, -1)
        _txt(img, lab, (lx + 22, y + 5), 0.5)
    _txt(img, "band: beta >= 0.5", (lx, ly + 130), 0.42, INK2)
    _txt(img, f"n = {len(ok)}; dropped {len(S) - len(ok)}", (lx, ly + 152), 0.42, INK2)
    _txt(img, "dashed: log q = 0", (lx, ly + 174), 0.42, INK2)
    cv2.imwrite(str(path), img)


def profile_plot(r, p, Wd=640, Ht=420, small=False):
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    l, rr, t, b = (40, 10, 34, 24) if small else (70, 20, 70, 50)
    X0, X1, Y0, Y1 = l, Wd - rr, t, Ht - b
    p = np.asarray(p)
    full = max(r["L"], r["R"]) - r["D_full"] if np.isfinite(r["D_full"]) else np.nan
    vals = [*p, r["L"], r["R"]] + ([full] if np.isfinite(full) else [])
    lo, hi = min(vals), max(vals)
    pad = 0.08 * (hi - lo + 1e-6)
    lo, hi = lo - pad, hi + pad
    fx = lambda v: int(round(X0 + (v + 12) / 24 * (X1 - X0)))
    fy = lambda v: int(round(Y1 - (v - lo) / (hi - lo) * (Y1 - Y0)))
    for v in (-12, -8, 0, 8, 12):
        cv2.line(img, (fx(v), Y0), (fx(v), Y1), GRID, 1)
        if not small:
            _txt(img, f"{v}", (fx(v) - 8, Y1 + 18), 0.42, INK2)
    if not small:
        for v in np.linspace(lo, hi, 5):
            _txt(img, f"{v:.2f}", (4, fy(v) + 4), 0.38, INK2)
    ell = 0.5 * (r["L"] + r["R"]) + (r["R"] - r["L"]) * EP.T / 20
    for i in range(0, len(EP.T) - 1, 2):
        cv2.line(img, (fx(EP.T[i]), fy(ell[i])), (fx(EP.T[i + 1]), fy(ell[i + 1])), INK2, 1, cv2.LINE_AA)
    cv2.line(img, (fx(-12), fy(r["L"])), (fx(-8), fy(r["L"])), INK2, 3)
    cv2.line(img, (fx(8), fy(r["R"])), (fx(12), fy(r["R"])), INK2, 3)
    if np.isfinite(full):
        for xx in range(X0, X1, 10):
            cv2.line(img, (xx, fy(full)), (min(xx + 5, X1), fy(full)), ORANGE, 2)
        if not small:
            _txt(img, "max(L,R) - D_full", (X1 - 150, fy(full) - 6), 0.42, INK)
    pts = np.array([[fx(t), fy(v)] for t, v in zip(EP.T, p)], np.int32)
    cv2.polylines(img, [pts], False, BLUE, 2, cv2.LINE_AA)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), INK2, 1)
    s1 = f"{r['image'][-3:]} {r['id']} {r['type']}"
    s2 = (f"beta {r['beta']:.2f} pol {r['pol']:+.0f} W {r['W']:.1f}{'+' if r['W_cens'] else ''} w_e {r['w_e']:.1f} "
          f"c {r['c']:.2f} q {r['q']:.2f} r {r['r']:.2f} cos {r['cos7']:.3f}")
    if small:
        _txt(img, s1, (4, 13), 0.36)
        _txt(img, s2.replace("cos", "\ncos").split("\n")[0], (4, 28), 0.32)
    else:
        _txt(img, s1 + f"  ({SPOT_NOTE.get(r['id'], '')})  D_full {r['D_full']:.2f}", (10, 24), 0.5)
        _txt(img, s2, (10, 50), 0.45)
        _txt(img, "t (px along e)", ((X0 + X1) // 2 - 40, Ht - 12), 0.45, INK2)
    return img


def pairs(workers):
    D = json.loads((OUT / "dfull.json").read_text())
    at7 = {}
    with open(SBR.OUT / "pairs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            at7.setdefault(r["image"], {})[r["id"]] = r["at7"]
    J = [(n, s, D[s]["D_full"], at7.get(s, {})) for n, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(pairs_one, J)}
    split = SBR.split_map()
    gl = {r["stem"]: r["glossy_pool"] for r in json.loads(SBR.SPLIT.read_text())["images"]}
    s42 = [s for n, s, _, _ in J if n != "draw54"]
    s38 = [s for n, s, _, _ in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    for s in allst:
        for r in recs[s]["rows"]:
            enrich(r)
            r["split"] = split[s]
            r["glossy"] = gl[s]
    res = dict(scope_stems=scopes)
    # D_full validation
    tab = []
    for s in allst:
        d = [v["diff"] for v in recs[s]["val"] if v["diff"] is not None]
        rho = None
        if (RHO / f"{s}.json").exists():
            rho = abs(json.loads((RHO / f"{s}.json").read_text())["rho_K1"][0])
        tab.append(dict(stem=s, set=recs[s]["set"], split=split[s], glossy=gl[s], D_full=D[s]["D_full"], n_cand=D[s]["n_cand"],
                        m_i=float(np.median(d)) if d else None, n_i=len(d), rho=rho))
    res["dfull_table"] = tab
    corr = {}
    for sc in ("the42", "the38", "all80"):
        T_ = [t for t in tab if t["stem"] in scopes[sc] and t["m_i"] is not None and np.isfinite(t["D_full"])]
        a, b = np.array([t["D_full"] for t in T_]), np.array([t["m_i"] for t in T_])
        e = dict(n=len(T_), pearson=float(pearsonr(a, b).statistic), spearman=float(spearmanr(a, b).statistic),
                 median_log_ratio=float(np.median(np.log(a / b))) if (b > 0).all() else None)
        Tr = [t for t in T_ if t["rho"] is not None]
        if Tr:
            ra, rb = np.array([t["rho"] for t in Tr]), np.array([t["m_i"] for t in Tr])
            e["rho_vs_m_i"] = dict(n=len(Tr), pearson=float(pearsonr(ra, rb).statistic), spearman=float(spearmanr(ra, rb).statistic))
            e["dfull_vs_rho_spearman"] = float(spearmanr([t["D_full"] for t in Tr], ra).statistic)
        corr[sc] = e
    res["dfull_corr"] = corr
    # scopes
    res["scopes"] = {}
    plots = OUT / "scatter"
    plots.mkdir(parents=True, exist_ok=True)
    allrows = [r for s in allst for r in recs[s]["rows"]]
    xr = (0.0, 24.0)
    lqs = [r["log_q"] for r in allrows if np.isfinite(r["log_q"])]
    yr = (float(np.floor(np.percentile(lqs, 0.5))), float(np.ceil(np.percentile(lqs, 99.5))))
    for sc, stems in scopes.items():
        rows = [r for s in stems for r in recs[s]["rows"]]
        cut, S = subset(rows)
        e = dict(n_images=len(stems), cos_cut=cut, n_subset={t: sum(r["type"] == t for r in S) for t in ("i", "m")},
                 n_all={t: sum(r["type"] == t for r in rows) for t in ("i", "m", "b")})
        e["auc"] = auc_table(S, stems)
        e["medians"] = {t: {f: quant([r[f] for r in S if r["type"] == t]) for f in ("r", "w_e", "beta", "c", "q", "log_q")}
                        for t in ("i", "m")}
        B = [r for r in rows if r["type"] == "b"]
        e["b"] = {"all": {f: quant([r[f] for r in B]) for f in ("r", "w_e", "beta", "c", "q", "log_q")},
                  "at_or_above_cut": {f: quant([r[f] for r in B if np.isfinite(r["cos7"]) and r["cos7"] >= cut])
                                      for f in ("r", "w_e", "beta", "c", "q", "log_q")},
                  "n": len(B), "n_above": sum(np.isfinite(r["cos7"]) and r["cos7"] >= cut for r in B)}
        e["thin_all"] = thin_table(rows)
        e["thin_subset"] = thin_table(S)
        p = plots / f"scatter_{sc}.png"
        scatter(S, p, f"{sc}: colour-ambiguous i / m (cos7 >= {cut:.4f})", xr, yr)
        e["scatter"] = str(p)
        res["scopes"][sc] = e
    # logistic regression: fit on train subset, evaluate on val subsets
    _, Str = subset([r for s in scopes["train"] for r in recs[s]["rows"]])
    X, y, ndrop, _ = matrix(Str)
    mu, sd = X.mean(0), X.std(0)
    w, b = fit_logreg((X - mu) / sd, y)
    lr = dict(features=list(FEATS), n_train=len(y), n_train_dropped=ndrop, mean=mu.tolist(), sd=sd.tolist(),
              coef_std=w.tolist(), intercept_std=float(b), coef_orig=(w / sd).tolist(), intercept_orig=float(b - (w * mu / sd).sum()))
    score = lambda Xv: ((Xv - mu) / sd) @ w + b
    lr["auc_train"] = SBR.auc(score(X)[y == 1], score(X)[y == 0])
    ev = {"val": scopes["val"], "val_without_084": scopes["val_without_084"],
          "val_and_42": [s for s in scopes["val"] if s in s42], "val_and_38": [s for s in scopes["val"] if s in s38]}
    lr["eval"] = {}
    for k, stems in ev.items():
        _, Sv = subset([r for s in stems for r in recs[s]["rows"]])
        Xv, yv, nd, _ = matrix(Sv)
        sv = score(Xv)
        lr["eval"][k] = dict(n_i=int(yv.sum()), n_m=int((1 - yv).sum()), n_dropped=nd, auc=SBR.auc(sv[yv == 1], sv[yv == 0]))
    res["logreg"] = lr
    # spot checks and plots
    sp = OUT / "spot"
    sp.mkdir(parents=True, exist_ok=True)
    spot = []
    for stem, ids in SPOT.items():
        for r in recs[stem]["rows"]:
            if r["id"] in ids:
                pth = sp / f"{stem}_{r['id'].replace('=', '')}.png"
                cv2.imwrite(str(pth), profile_plot(r, recs[stem]["prof"][r["id"]]["p"]))
                spot.append(dict(r, plot=str(pth), note=SPOT_NOTE[r["id"]]))
        if {r["id"] for r in spot if r["image"] == stem} != set(ids):
            raise SystemExit(f"spot pairs missing in {stem}")
    g84 = [dict(r, group=SBR.group_of(r["mx"], r["my"])) for r in recs["taiwei_cui_084"]["rows"]]
    g84 = [r for r in g84 if r["group"] == "upper rail line" and r["type"] in ("i", "m")]
    grids = {}
    for t in ("i", "m"):
        R = sorted([r for r in g84 if r["type"] == t], key=lambda r: r["mx"])
        tiles = [profile_plot(r, recs["taiwei_cui_084"]["prof"][r["id"]]["p"], 320, 210, small=True) for r in R]
        while len(tiles) % 6:
            tiles.append(np.full((210, 320, 3), 255, np.uint8))
        grid = np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0)
        pth = sp / f"taiwei_cui_084_upper_rail_line_{t}.png"
        cv2.imwrite(str(pth), grid)
        grids[t] = str(pth)
    sm = {}
    for t in ("i", "m"):
        R = [r for r in g84 if r["type"] == t]
        sm[t] = dict(n=len(R), **{f: quant([r[f] for r in R]) for f in ("r", "w_e", "beta", "W", "c", "q", "cos7")},
                     share_pol_neg=float(np.mean([r["pol"] == -1 for r in R])),
                     share_band=float(np.mean([r["beta"] >= 0.5 for r in R])),
                     share_thin=float(np.mean([r["beta"] >= 0.5 and r["W"] <= 8 and not r["W_cens"] for r in R])))
    res["spot"] = dict(named=spot, g084_rows=g84, g084_summary=sm, g084_grids=grids)
    res["labels"] = {s: recs[s]["ann_sha256"] for s in allst}
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("written", OUT / "results.json")


# ================================================================ tables
def f3(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def tables():
    L = []
    sy = json.loads((OUT / "synth.json").read_text())
    L += ["## Synthetic calibration (descriptors at the k = 7 argmax of the centre row)", "",
          "| shape | β | pol | W | w_e | c | r |", "|---|---|---|---|---|---|---|"]
    for r in sy:
        L.append(f"| {r['shape']} | {r['beta']:.3f} | {r['pol']:+.0f} | {r['W']:.2f}{'+' if r['W_cens'] else ''} | {r['w_e']:.2f} | "
                 f"{r['c']:.3f} | {r['r']:.3f} |")
    R = json.loads((OUT / "results.json").read_text())
    L += ["", "## D_full validation", "", "| scope | n | Pearson | Spearman | median log(D_full / m_i) | ρ vs m_i Spearman | D_full vs ρ Spearman |",
          "|---|---|---|---|---|---|---|"]
    for sc, e in R["dfull_corr"].items():
        L.append(f"| {sc} | {e['n']} | {e['pearson']:.3f} | {e['spearman']:.3f} | {f3(e['median_log_ratio'])} | "
                 f"{f3(e.get('rho_vs_m_i', {}).get('spearman'))} | {f3(e.get('dfull_vs_rho_spearman'))} |")
    L += ["", "| image | set | split | glossy | D_full | candidates | m_i (median i lit−dark along n) | n_i | D_full / m_i | |ρ| (8d) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in R["dfull_table"]:
        ratio = t["D_full"] / t["m_i"] if t["m_i"] else None
        L.append(f"| {t['stem']} | {t['set']} | {t['split']} | {'G' if t['glossy'] else ''} | {f3(t['D_full'])} | {t['n_cand']} | "
                 f"{f3(t['m_i'])} | {t['n_i']} | {f3(ratio, 2)} | {f3(t['rho'])} |")
    for sc, e in R["scopes"].items():
        L += ["", f"## {sc} ({e['n_images']} images); colour-ambiguous subset cos7 ≥ {e['cos_cut']:.4f}: i {e['n_subset']['i']}, "
              f"m {e['n_subset']['m']} (all: i {e['n_all']['i']}, m {e['n_all']['m']}, b {e['n_all']['b']})", "",
              "| score (oriented as BIDR predicts) | AUC | CI | n i / m | NaN |", "|---|---|---|---|---|"]
        for k, a in e["auc"].items():
            ci = f"[{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]" if "ci" in a else "—"
            L.append(f"| {k} | {f3(a['auc'])} | {ci} | {a['n_i']} / {a['n_m']} | {a['n_nan']} |")
        L += ["", "| type | " + " | ".join(f"{f} q25 / q50 / q75" for f in ("r", "w_e", "beta", "c", "q")) + " |", "|---|---|---|---|---|---|"]
        for t in ("i", "m"):
            md = e["medians"][t]
            L.append(f"| {t} | " + " | ".join(f"{f3(md[f]['q25'],2)} / {f3(md[f]['q50'],2)} / {f3(md[f]['q75'],2)}" for f in ("r", "w_e", "beta", "c", "q")) + " |")
        for lab, bb in (("b all", e["b"]["all"]), ("b ≥ cut", e["b"]["at_or_above_cut"])):
            if bb["r"]:
                L.append(f"| {lab} | " + " | ".join(f"{f3(bb[f]['q25'],2)} / {f3(bb[f]['q50'],2)} / {f3(bb[f]['q75'],2)}" for f in ("r", "w_e", "beta", "c", "q")) + " |")
        L.append(f"\n(b: {e['b']['n']} pairs, {e['b']['n_above']} at or above the cut)")
        for which in ("thin_all", "thin_subset"):
            L += ["", f"Thin stratum ({which}): β ≥ 0.5, W ≤ 8 px", "", "| type | n | pol −1 | q > 1.5 | |log q| ≤ log 1.5 | q < 1/1.5 | BIDR-consistent | q50 | w_e q50 | W q50 | r q50 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for t, x in e[which].items():
                if x["n"] == 0:
                    L.append(f"| {t} | 0 | | | | | | | | | |")
                    continue
                L.append(f"| {t} | {x['n']} | {x['share_pol_neg']:.2f} | {x['share_q_gt_1_5']:.2f} | {x['share_q_near']:.2f} | {x['share_q_lt']:.2f} | "
                         f"{x['share_bidr']:.2f} | {f3(x['dist']['q']['q50'],2)} | {f3(x['dist']['w_e']['q50'],1)} | {f3(x['dist']['W']['q50'],1)} | {f3(x['dist']['r']['q50'],2)} |")
    lr = R["logreg"]
    L += ["", "## Logistic regression (fit on the train subset; standardised features)", "",
          f"n train {lr['n_train']} (dropped {lr['n_train_dropped']}); train AUC {lr['auc_train']:.3f}", "",
          "| feature | mean | SD | coef (standardised) | coef (original units) |", "|---|---|---|---|---|"]
    for i, f in enumerate(lr["features"]):
        L.append(f"| {f} | {lr['mean'][i]:.3f} | {lr['sd'][i]:.3f} | {lr['coef_std'][i]:+.3f} | {lr['coef_orig'][i]:+.4f} |")
    L.append(f"| intercept | | | {lr['intercept_std']:+.3f} | {lr['intercept_orig']:+.4f} |")
    L += ["", "| eval | n i / m | dropped | AUC |", "|---|---|---|---|"]
    for k, e in lr["eval"].items():
        L.append(f"| {k} | {e['n_i']} / {e['n_m']} | {e['n_dropped']} | {f3(e['auc'])} |")
    L += ["", "## Spot checks", "", "| image | id | type | note | cos7 | β | pol | W | w_e | c | D_full | q | r | L | R |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]["named"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {r['note']} | {r['cos7']:.3f} | {r['beta']:.2f} | {r['pol']:+.0f} | "
                 f"{r['W']:.1f}{'+' if r['W_cens'] else ''} | {r['w_e']:.1f} | {r['c']:.3f} | {r['D_full']:.3f} | {r['q']:.2f} | {r['r']:.2f} | "
                 f"{r['L']:.2f} | {r['R']:.2f} |")
    L += ["", "| 084 upper rail line | n | pol −1 | band (β ≥ .5) | thin | β q50 | W q50 | w_e q50 | c q50 | q q25 / q50 / q75 | r q50 | cos7 q50 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, x in R["spot"]["g084_summary"].items():
        L.append(f"| {t} | {x['n']} | {x['share_pol_neg']:.2f} | {x['share_band']:.2f} | {x['share_thin']:.2f} | {x['beta']['q50']:.2f} | "
                 f"{x['W']['q50']:.1f} | {x['w_e']['q50']:.1f} | {x['c']['q50']:.3f} | {x['q']['q25']:.2f} / {x['q']['q50']:.2f} / {x['q']['q75']:.2f} | "
                 f"{x['r']['q50']:.2f} | {x['cos7']['q50']:.3f} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "dfull", "pairs", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"synth": synth, "tables": tables}.get(a.cmd, lambda: None)()
    if a.cmd == "dfull":
        dfull(a.workers)
    elif a.cmd == "pairs":
        pairs(a.workers)


if __name__ == "__main__":
    main()
