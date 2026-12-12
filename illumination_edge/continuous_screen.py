#!/usr/bin/env python3
"""Continuous Sobel-base relaxation, with and without a material term, screened against the discrete pipelines at pair
level (METRICS.md, same title). log_chromaticity env:

    illumination_edge/run.sh continuous_screen.py pairs [--stems S ...] [--workers 16]   # per-pair max relaxation, 216 + 2
    illumination_edge/run.sh continuous_screen.py eval [--workers 16]                    # AUC, rho, matched, frontier, spots
    illumination_edge/run.sh continuous_screen.py panels | tables

Decision scope: val without taiwei_cui_084 (c49faf1); val with 084 beside.
"""

import argparse
import json
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import common as C
import cone_sweep as CS
import m_confusion as MC
import material_trace as MT
import shadow_guards as SG
import sobel_base_run as SBR
import thin_veto as TV

SB = SG.SB
OUT = C.OUT / "continuous_screen"
DISC = OUT / "discrete"
KS, SIGS, GS = (7, 9), (0.05, 0.10, 0.20), ("cos100", "cos230", "cos460", "pshadow")
MATS = [("none", None)] + [(m, f) for m in ("frozen", "cand") for f in ("hard2", "hard4", "soft2", "soft3")]
RHOS = (0.3, 0.5, 0.7)
SCOPES = ("train", "val_without_084", "val", "the42", "the38")
CAND_M1 = C.OUT / "thin_veto" / "masks" / "veto_w8_stageA"
SPOT_IMGS = ["taiwei_cui_084", "taiwei_cui_070", "taiwei_cui_075", "baskar_akilan_013", "visaria_keval_069", "amir_adnan_071"]


def cfg_ids():
    return [f"k{k}_s{s}_{g}_{m}" + (f"_{f}" if f else "") for k in KS for s in SIGS for g in GS for m, f in MATS]


def parse(cid):
    p = cid.split("_")
    return dict(k=int(p[0][1:]), s=float(p[1][1:]), g=p[2], mat=p[3], form=p[4] if len(p) > 4 else None)


ALL = cfg_ids() + ["discrete_frozen", "discrete_cand"]


def relax(vmag, v, n, dist, c, model):
    """min(R, 0.95) at given pixels; vmag (N,), v (N,3), n (N,3) unit, dist {mat: (N,)}."""
    v = v.astype(np.float64)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    m = vmag.astype(np.float64) ** 2 / (vmag.astype(np.float64) ** 2 + c["s"] ** 2)
    if c["g"] == "pshadow":
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.stack([np.log(th), np.log(dp)], 1)
            z = ((X - np.array(model["mean"])) / np.array(model["sd"])) @ np.array(model["coef_std"]) + model["intercept_std"]
            g = np.where(np.isfinite(z), 1 / (1 + np.exp(-z)), np.where(np.isnan(z), 0.0, (z > 0).astype(float)))
    else:
        g = np.cos(th) ** int(c["g"][3:])
    R = m * g
    if c["mat"] != "none":
        d = dist[c["mat"]]
        if c["form"].startswith("hard"):
            R = np.where(d <= float(c["form"][4:]), 0.0, R)
        else:
            sd = float(c["form"][4:])
            R = R * (1 - np.exp(-d.astype(np.float64) ** 2 / (2 * sd * sd)))
    return np.minimum(np.nan_to_num(R), 0.95)


def load_img(stem):
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    caches = {k: SB.read_cache(SBR.CACHE, stem, k)[0] for k in KS}
    mf = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool)
    mc = np.load(CAND_M1 / f"{stem}.npz")["m1"].astype(bool)
    dist = {"frozen": C.dist_to(mf), "cand": C.dist_to(mc)}
    D = np.load(DISC / f"{stem}.npz")
    return isdu, caches, dist, D


def pairs_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    model = SG.colour_model()
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    isdu, caches, dist, D = load_img(stem)
    H, W = isdu.shape[:2]
    ones = np.ones((H, W), bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    seg = np.concatenate([np.full(len(b), j) for j, b in enumerate(bands)]) if bands else np.zeros(0, int)
    P = np.concatenate(bands) if bands else np.zeros((0, 2), int)
    rr, cc = P[:, 0], P[:, 1]
    n = isdu[rr, cc]
    dd = {k: v[rr, cc] for k, v in dist.items()}
    vals = np.zeros((len(pairs), len(ALL)), np.float32)

    def pmax(x):
        out = np.full(len(pairs), -1.0)
        np.maximum.at(out, seg, x)
        return out
    for j, cid in enumerate(cfg_ids()):
        c = parse(cid)
        ch = caches[c["k"]]
        vals[:, j] = pmax(relax(ch["vmag"][rr, cc], ch["v"][rr, cc], n, dd, c, model))
    vals[:, -2] = pmax(1 - D["w_frozen"][rr, cc].astype(np.float64))
    vals[:, -1] = pmax(1 - D["w_cand"][rr, cc].astype(np.float64))
    geo = pmax(1 - D["w_geom"][rr, cc].astype(np.float64)).astype(np.float32)
    meta = [dict(id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2) for p in pairs]
    return stem, vals, geo, meta, time.time() - t0


def pairs(workers, stems=None):
    J = [s for _, s in SBR.jobs() if stems is None or s in stems]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(pairs_one, J))
    wall = time.time() - t0
    if stems:
        print(f"{len(J)} images, wall {wall:.1f} s, per image {[round(r[4], 1) for r in res]} s; estimate for 80 with {workers} workers: "
              f"{np.mean([r[4] for r in res]) * 80 / workers / 60:.1f} min")
        return
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin[(r["image"], r["id"])] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    V = np.concatenate([r[1] for r in res])
    G = np.concatenate([r[2] for r in res])
    meta = [dict(image=s, thin=thin.get((s, m["id"]), False), **m) for s, _, _, M, _ in res for m in M]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pair_values.npz", V=V, G=G, ids=np.array(ALL))
    (OUT / "pair_meta.json").write_text(json.dumps(meta))
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=wall, per_image_s={r[0]: r[4] for r in res}), indent=1))
    print(f"{len(meta)} pairs x {len(ALL)} configurations; wall {wall / 60:.1f} min")


# ---------------------------------------------------------------- readouts
_D = {}


def _init():
    Z = np.load(OUT / "pair_values.npz")
    _D["V"], _D["G"] = Z["V"], Z["G"]
    meta = json.loads((OUT / "pair_meta.json").read_text())
    _D["meta"] = meta
    J = SBR.jobs()
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    _D["scopes"] = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"],
                    "val": val, "the42": s42, "the38": s38}
    _D["img"] = np.array([m["image"] for m in meta])
    _D["type"] = np.array([m["type"] for m in meta])
    _D["thin"] = np.array([m["thin"] for m in meta])


def weighted_auc(x, pos, w):
    """x (n,), pos (n,) bool, w (B, n) weights -> (B,) AUC = P(x_pos > x_neg) + 0.5 ties."""
    o = np.argsort(x, kind="stable")
    xs, ps, ws = x[o], pos[o], w[:, o]
    wn = ws * ~ps
    wp = ws * ps
    cn = np.cumsum(wn, 1)
    starts = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]
    ends = np.r_[starts[1:], len(xs)]
    gid = np.repeat(np.arange(len(starts)), ends - starts)
    below = np.where(starts[gid] > 0, cn[:, np.maximum(starts[gid] - 1, 0)], 0.0)
    ing = cn[:, ends[gid] - 1] - below
    num = (wp * (below + 0.5 * ing)).sum(1)
    den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore"):
        return num / den


def matched_fr(xi, wi, xm, wm, r0):
    """m false relaxation at the threshold where the weighted i recall equals r0 (linear between distinct i values)."""
    o = np.argsort(-xi, kind="stable")
    v, w = xi[o], wi[o]
    s = np.cumsum(w) / w.sum()
    k = int(np.searchsorted(s, r0 - 1e-12))
    if k >= len(v):
        t = v[-1]
    elif k == 0:
        t = v[0]
    else:
        f = (r0 - s[k - 1]) / max(s[k] - s[k - 1], 1e-12)
        t = v[k - 1] + f * (v[k] - v[k - 1])
    return float((wm * (xm >= t - 1e-12)).sum() / wm.sum())


def scope_setup(stems, B=2000):
    img_ix = {s: i for i, s in enumerate(stems)}
    sel = np.isin(_D["img"], stems)
    pi = np.array([img_ix[s] for s in _D["img"][sel]])
    idx = np.random.default_rng(0).integers(0, len(stems), (B, len(stems)))
    cnt = np.zeros((B, len(stems)))
    for b in range(B):
        cnt[b] = np.bincount(idx[b], minlength=len(stems))
    return sel, pi, cnt


def eval_cfg(j):
    if not _D:
        _init()
    V, G, T = _D["V"], _D["G"], _D["type"]
    cand, froz = len(ALL) - 1, len(ALL) - 2
    out = {}
    for sc, stems in _D["scopes"].items():
        sel, pi, cnt = scope_setup(stems)
        t = T[sel]
        im = (t == "i") | (t == "m")
        W1 = cnt[:, pi][:, im]
        e = {}
        for tag, X in (("plain", V[sel]), ("geo", np.maximum(V[sel], G[sel][:, None]))):
            x, xc = X[im, j].astype(np.float64), X[im, cand].astype(np.float64)
            pos = t[im] == "i"
            a = weighted_auc(x, pos, np.ones((1, len(x))))[0]
            ab = weighted_auc(x, pos, W1)
            acb = weighted_auc(xc, pos, W1)
            d = ab - acb
            ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
            r0 = float(np.mean(xc[pos] >= 0.5))
            frc = float(np.mean(xc[~pos] >= 0.5))
            mt = matched_fr(x[pos], np.ones(pos.sum()), x[~pos], np.ones((~pos).sum()), r0) - frc
            mb = []
            for b in range(W1.shape[0]):
                wb = W1[b]
                r0b = (wb[pos] * (xc[pos] >= 0.5)).sum() / wb[pos].sum()
                frcb = (wb[~pos] * (xc[~pos] >= 0.5)).sum() / wb[~pos].sum()
                mb.append(matched_fr(x[pos], wb[pos], x[~pos], wb[~pos], r0b) - frcb)
            e[tag] = dict(auc=dict(v=float(a), ci=ci(ab)), auc_minus_cand=dict(v=float(a - weighted_auc(xc, pos, np.ones((1, len(x))))[0]), ci=ci(d)),
                          matched=dict(v=float(mt), ci=ci(np.array(mb)), r0=r0, fr_cand=frc))
            if tag == "geo":
                break
            # rho readouts against frozen configuration 3 (ratio of sums over images)
            rho = {}
            for r in RHOS:
                per = np.zeros((len(stems), 6))
                xf = X[:, froz]
                for kk, (ty, col) in enumerate((("i", j), ("m", j))):
                    msk = t == ty
                    per[:, kk] = np.bincount(pi[msk], weights=(X[msk, col] >= r).astype(float), minlength=len(stems))
                    per[:, kk + 2] = np.bincount(pi[msk], weights=(xf[msk] >= r).astype(float), minlength=len(stems))
                    per[:, kk + 4] = np.bincount(pi[msk], minlength=len(stems))
                th = _D["thin"][sel] & (t == "i")
                tn = np.bincount(pi[th], minlength=len(stems)).astype(float)
                tr = np.bincount(pi[th], weights=(X[th, j] >= r).astype(float), minlength=len(stems))
                tot = lambda c: per[:, c].sum()
                rec, fr = tot(0) / tot(4), tot(1) / tot(5)
                drec, dfr = rec - tot(2) / tot(4), fr - tot(3) / tot(5)
                B_ = cnt @ per
                bn = (B_[:, 0] - B_[:, 2]) / B_[:, 4] - (B_[:, 1] - B_[:, 3]) / B_[:, 5]
                bt = (cnt @ tr) / (cnt @ tn)
                rho[str(r)] = dict(recall=float(rec), false_relax=float(fr), d_recall=float(drec), d_false_relax=float(dfr),
                                   net=dict(v=float(drec - dfr), ci=ci(bn)), thin=dict(v=float(tr.sum() / tn.sum()) if tn.sum() else None, ci=ci(bt)))
            e["rho"] = rho
        out[sc] = e
    return ALL[j], out


def evaluate(workers):
    _init()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        res = dict(ex.map(eval_cfg, range(len(ALL))))
    cont = cfg_ids()
    tr = lambda k, key: res[k]["train"]["plain"][key]["v"]
    hold_auc = lambda k: bool(res[k]["val_without_084"]["plain"]["auc_minus_cand"]["v"] > 0 and res[k]["val_without_084"]["plain"]["auc_minus_cand"]["ci"][0] > 0)
    hold_m = lambda k: bool(res[k]["val_without_084"]["plain"]["matched"]["v"] < 0 and res[k]["val_without_084"]["plain"]["matched"]["ci"][1] < 0)
    top_auc = sorted(cont, key=lambda k: -tr(k, "auc"))[:3]
    top_m = sorted(cont, key=lambda k: tr(k, "matched"))[:3]
    front = [k for k in cont if not any(tr(k2, "auc") >= tr(k, "auc") and tr(k2, "matched") <= tr(k, "matched")
                                        and (tr(k2, "auc") > tr(k, "auc") or tr(k2, "matched") < tr(k, "matched")) for k2 in cont if k2 != k)]
    pure_best = max([k for k in cont if parse(k)["mat"] == "none"], key=lambda k: tr(k, "auc"))
    # material term
    mat = {}
    for sc in ("train", "val_without_084"):
        for arm in ("frozen", "cand"):
            for form in ("hard2", "hard4", "soft2", "soft3"):
                da, dm = [], []
                for k in cont:
                    c = parse(k)
                    if c["mat"] != "none":
                        continue
                    k2 = f"k{c['k']}_s{c['s']}_{c['g']}_{arm}_{form}"
                    da.append(res[k2][sc]["plain"]["auc"]["v"] - res[k][sc]["plain"]["auc"]["v"])
                    dm.append(res[k2][sc]["plain"]["matched"]["v"] - res[k][sc]["plain"]["matched"]["v"])
                mat[f"{sc}|{arm}_{form}"] = dict(median_d_auc=float(np.median(da)), median_d_matched=float(np.median(dm)),
                                                 share_auc_up=float(np.mean(np.array(da) > 0)), share_matched_down=float(np.mean(np.array(dm) < 0)))
    best_arm = {arm: max([k for k in cont if parse(k)["mat"] == arm], key=lambda k: tr(k, "auc")) for arm in ("none", "frozen", "cand")}
    best_arm_m = {arm: min([k for k in cont if parse(k)["mat"] == arm], key=lambda k: tr(k, "matched")) for arm in ("none", "frozen", "cand")}
    R = dict(results=res, top_auc=[dict(id=k, holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in top_auc],
             top_matched=[dict(id=k, holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in top_m], frontier=sorted(front, key=lambda k: -tr(k, "auc")),
             pure_best=pure_best, material=mat, best_by_arm_auc=best_arm, best_by_arm_matched=best_arm_m)
    # spot checks
    meta = _D["meta"]
    show = list(dict.fromkeys(top_auc + top_m + [pure_best, "discrete_frozen", "discrete_cand"]))
    cols = [ALL.index(k) for k in show]
    V = _D["V"]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            ix = [i for i, m in enumerate(meta) if m["image"] == "taiwei_cui_084" and m["type"] == ty and SBR.group_of(m["mx"], m["my"]) == grp]
            g[f"{grp} / {ty}"] = dict(n=len(ix), **{k: float(V[ix, c].mean()) for k, c in zip(show, cols)})
    sp = []
    for s, li in list(SG.SPOT.items()) + list(TV.OUTSIDE.items()):
        for pid in li:
            i = next(i for i, m in enumerate(meta) if m["image"] == s and m["id"] == pid)
            sp.append(dict(image=s, id=pid, type=meta[i]["type"], **{k: float(V[i, c]) for k, c in zip(show, cols)}))
    R["spot"] = dict(shown=show, g084=g, pairs=sp)
    (OUT / "results.json").write_text(json.dumps(R, default=float))
    print("top AUC:", R["top_auc"], "\ntop matched:", R["top_matched"], "\npure best:", pure_best)


# ---------------------------------------------------------------- panels and tables
def panels():
    R = json.loads((OUT / "results.json").read_text())
    top = R["top_auc"][0]["id"]
    c = parse(top)
    model = SG.colour_model()
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for stem in SPOT_IMGS:
        isdu, caches, dist, D = load_img(stem)
        H, W = isdu.shape[:2]
        ch = caches[c["k"]]
        rel = relax(ch["vmag"].reshape(-1), ch["v"].reshape(-1, 3), isdu.reshape(-1, 3), {k: v.reshape(-1) for k, v in dist.items()}, c, model).reshape(H, W)
        wc = (1 - rel).astype(np.float32)
        wd = D["w_cand"]
        to8 = lambda w: cv2.applyColorMap((np.clip(w, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        pad = np.full((H, 12, 3), 255, np.uint8)
        im = np.concatenate([to8(wc), pad, to8(wd)], 1)
        bar = np.full((40, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"continuous {top} weight", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(bar, "discrete candidate weight (dark = relaxed)", (W + 20, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / "panels" / f"{stem}.png"), np.concatenate([bar, im], 0))
    print(f"panels for {top} in {OUT / 'panels'}")


def tables():
    R = json.loads((OUT / "results.json").read_text())
    res = R["results"]
    f = lambda e: f"{e['v']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
    p = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    L = ["Pair-level max relaxation (before geometry). Decision scope: val without 084. AUC = i vs m.", ""]
    keys = ["discrete_frozen", "discrete_cand"] + cfg_ids()
    L += ["## AUC (all configurations)", "", "| configuration | " + " | ".join(SCOPES) + " | Δ vs candidate (val − 084) |", "|---|" + "---|" * (len(SCOPES) + 1)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(f(res[k][sc]["plain"]["auc"]) for sc in SCOPES) + f" | {f(res[k]['val_without_084']['plain']['auc_minus_cand'])} |")
    L += ["", "## Matched comparison (m false relaxation at the candidate's i recall at ρ 0.5, minus the candidate's; pp; negative = continuous dominates)", "",
          "| configuration | " + " | ".join(SCOPES) + " | geometry combined, val − 084 (information) |", "|---|" + "---|" * (len(SCOPES) + 1)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(p(res[k][sc]["plain"]["matched"]) for sc in SCOPES) + f" | {p(res[k]['val_without_084']['geo']['matched'])} |")
    for r in RHOS:
        L += ["", f"## ρ = {r}: i recall / m false relaxation (%), net against frozen configuration 3 (pp), thin-shadow i relaxed (%)", "",
              "| configuration | " + " | ".join(f"{sc} rec / FR / net / thin" for sc in SCOPES) + " |", "|---|" + "---|" * len(SCOPES)]
        for k in keys:
            cells = []
            for sc in SCOPES:
                e = res[k][sc]["rho"][str(r)]
                cells.append(f"{100 * e['recall']:.1f} / {100 * e['false_relax']:.1f} / {p(e['net'])} / {100 * (e['thin']['v'] or 0):.1f}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Frontier (train AUC ↑, train matched ↓), val without 084 beside", "", "| configuration | train AUC | train matched | val − 084 AUC | val − 084 matched | val AUC | val matched |", "|---|---|---|---|---|---|---|"]
    for k in R["frontier"]:
        L.append(f"| {k} | {f(res[k]['train']['plain']['auc'])} | {p(res[k]['train']['plain']['matched'])} | {f(res[k]['val_without_084']['plain']['auc'])} | "
                 f"{p(res[k]['val_without_084']['plain']['matched'])} | {f(res[k]['val']['plain']['auc'])} | {p(res[k]['val']['plain']['matched'])} |")
    for name, key in (("Top three by train AUC", "top_auc"), ("Top three by train matched comparison", "top_matched")):
        L += ["", f"## {name}", "", "| configuration | train AUC | val − 084 AUC − cand | holds (AUC) | train matched | val − 084 matched | holds (matched) | val AUC | val matched |", "|---|---|---|---|---|---|---|---|---|"]
        for t in R[key]:
            k = t["id"]
            L.append(f"| {k} | {f(res[k]['train']['plain']['auc'])} | {f(res[k]['val_without_084']['plain']['auc_minus_cand'])} | {t['holds_auc']} | "
                     f"{p(res[k]['train']['plain']['matched'])} | {p(res[k]['val_without_084']['plain']['matched'])} | {t['holds_matched']} | "
                     f"{f(res[k]['val']['plain']['auc'])} | {p(res[k]['val']['plain']['matched'])} |")
    L += ["", f"Pure form (no material) best by train AUC: {R['pure_best']}", "", "## Material term (median over the 24 base maps of arm − none)", "",
          "| scope | arm | median Δ AUC | share AUC up | median Δ matched (pp) | share matched down |", "|---|---|---|---|---|---|"]
    for k, e in R["material"].items():
        sc, arm = k.split("|")
        L.append(f"| {sc} | {arm} | {e['median_d_auc']:+.4f} | {e['share_auc_up']:.2f} | {100 * e['median_d_matched']:+.2f} | {e['share_matched_down']:.2f} |")
    L += ["", "Best by arm (train AUC): " + ", ".join(f"{a} {k} ({res[k]['train']['plain']['auc']['v']:.3f}; val − 084 {res[k]['val_without_084']['plain']['auc']['v']:.3f})" for a, k in R["best_by_arm_auc"].items()),
          "Best by arm (train matched): " + ", ".join(f"{a} {k} ({100 * res[k]['train']['plain']['matched']['v']:+.1f}; val − 084 {100 * res[k]['val_without_084']['plain']['matched']['v']:+.1f})" for a, k in R["best_by_arm_matched"].items())]
    sp = R["spot"]
    L += ["", "## Spot checks: 084 groups (mean max relaxation)", "", "| group | n | " + " | ".join(sp["shown"]) + " |", "|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {gname} | {e['n']} | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for gname, e in sp["g084"].items()]
    L += ["", "## Spot checks: pairs (max relaxation)", "", "| image | id | type | " + " | ".join(sp["shown"]) + " |", "|---|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {r['image']} | {r['id']} | {r['type']} | " + " | ".join(f"{r[k]:.2f}" for k in sp["shown"]) + " |" for r in sp["pairs"]]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pairs", "eval", "panels", "tables"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stems", nargs="*")
    a = ap.parse_args()
    if a.cmd == "pairs":
        pairs(a.workers, a.stems)
    elif a.cmd == "eval":
        evaluate(a.workers)
    elif a.cmd == "panels":
        panels()
    else:
        tables()


if __name__ == "__main__":
    main()
