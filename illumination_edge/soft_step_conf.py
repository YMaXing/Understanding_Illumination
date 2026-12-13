#!/usr/bin/env python3
"""Soft step detector + confidence-weighted material suppression (METRICS.md, same title). Branch confidence-sub.
log_chromaticity env (OpenCV + numpy); the soft step maps come from soft_step_maps.py (edges env).

    illumination_edge/run.sh soft_step_conf.py pairs [--workers 8]
    illumination_edge/run.sh soft_step_conf.py eval [--workers 8]
    illumination_edge/run.sh soft_step_conf.py panels | tables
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
import confidence_sub as CF
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import shadow_guards as SG
import sobel_base_run as SBR
import thin_veto as TV

OUT = C.OUT / "soft_step_conf"
READ, WS, NORMS, D0S, SDS = ("a", "b", "c"), (0.025, 0.05, 0.1), ("frozen", "capveto"), (2, 3, 4), (2, 3)
RNAME = {"a": "dense dilation", "b": "NMS ridges (my addition)", "c": "direct"}
DCONF = "disc_capveto_D4_s1.0_coarse_sd3"


def ids():
    return [f"{r}_w{w}_{n}_D{d}_sd{sd}" for r in READ for w in WS for n in NORMS for d in D0S for sd in SDS]


MAIN = ids()
SREFS = [f"{r}_{k}" for r in READ for k in ("alone", "bin2frozen", "bin4cand")]
ALL = MAIN + SREFS + [DCONF, "discrete_frozen", "discrete_cand"]


def pc(cid):
    p = cid.split("_")
    return dict(r=p[0], w=float(p[1][1:]), norm=p[2], D0=float(p[3][1:]), sd=int(p[4][2:]))


BAND = [(dy, dx, float(np.exp(-max(np.hypot(dy, dx) - 2.0, 0) ** 2 / 2.0))) for dy in range(-5, 6) for dx in range(-5, 6) if np.hypot(dy, dx) <= 5.0]


def band_dilate(s):
    H, W = s.shape
    pad = np.pad(s, 5)
    out = np.zeros_like(s)
    for dy, dx, k in BAND:
        np.maximum(out, np.float32(k) * pad[5 + dy:5 + dy + H, 5 + dx:5 + dx + W], out=out)
    return out


def ridges(s):
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    bl = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
    jxx, jyy, jxy = bl(gx * gx), bl(gy * gy), bl(gx * gy)
    phi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    H, W = s.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = np.cos(phi).astype(np.float32), np.sin(phi).astype(np.float32)
    sp = cv2.remap(s, xx + nx, yy + ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sm = cv2.remap(s, xx - nx, yy - ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (s > 0) & (s >= sp) & (s >= sm)


def reading(s, r):
    s = s.astype(np.float32)
    if r == "a":
        return band_dilate(s)
    if r == "b":
        return band_dilate(np.where(ridges(s), s, np.float32(0)))
    return s


def conf_cfg(norm, D0, sd):
    return dict(norm=norm, D0=float(D0), s=1.0, coarse=True, sd=sd)


def pairs_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    D = SG.image_data(stem)
    Rr, gates, raw = CF.ridge_inputs(stem, D)
    H, W = raw.shape
    Z = np.load(OUT / "maps" / f"{stem}.npz")
    ones = np.ones((H, W), bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    seg = np.concatenate([np.full(len(b), j) for j, b in enumerate(bands)]) if bands else np.zeros(0, int)
    P = np.concatenate(bands) if bands else np.zeros((0, 2), int)
    rr, cc = P[:, 0], P[:, 1]
    vals = np.zeros((len(pairs), len(ALL)), np.float32)

    def pmax(x):
        out = np.full(len(pairs), -1.0)
        np.maximum.at(out, seg, x)
        return out
    rel = {(r, w): 0.95 * reading(Z[f"s_w{w}"], r)[rr, cc].astype(np.float64) for r in READ for w in WS}
    cs = {}
    for n in NORMS:
        for d0 in D0S:
            cm = CF.cmap_of(Rr, conf_cfg(n, d0, 2))
            for sd in SDS:
                cs[(n, d0, sd)] = CF.spread_at(cm, rr, cc, sd)
    for cid in MAIN:
        c = pc(cid)
        vals[:, ALL.index(cid)] = pmax(rel[(c["r"], c["w"])] * (1 - cs[(c["norm"], int(c["D0"]), c["sd"])]))
    s05 = Z["s_w0.05"]
    mf = np.load(CF.CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool)
    mcand = np.load(CSN.CAND_M1 / f"{stem}.npz")["m1"].astype(bool)
    keep2, keep4 = C.dist_to(mf) > 2.0, C.dist_to(mcand) > 4.0
    for r in READ:
        vals[:, ALL.index(f"{r}_alone")] = pmax(rel[(r, 0.05)])
        vals[:, ALL.index(f"{r}_bin2frozen")] = pmax(0.95 * reading(np.where(keep2, s05, 0), r)[rr, cc])
        vals[:, ALL.index(f"{r}_bin4cand")] = pmax(0.95 * reading(np.where(keep4, s05, 0), r)[rr, cc])
    rd = 0.95 * CF.disc_kernel(C.dist_to(raw)[rr, cc]).astype(np.float64)
    vals[:, ALL.index(DCONF)] = pmax(rd * (1 - CF.spread_at(CF.cmap_of(Rr, conf_cfg("capveto", 4, 3)), rr, cc, 3)))
    Dd = np.load(CSN.DISC / f"{stem}.npz")
    vals[:, ALL.index("discrete_frozen")] = pmax(1 - Dd["w_frozen"][rr, cc].astype(np.float64))
    vals[:, ALL.index("discrete_cand")] = pmax(1 - Dd["w_cand"][rr, cc].astype(np.float64))
    meta = [dict(id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2) for p in pairs]
    ridge_share = {f"w{w}": float(ridges(Z[f"s_w{w}"].astype(np.float32)).mean()) for w in WS}
    return stem, vals, meta, dict(gates, ridge_share=ridge_share), time.time() - t0


def pairs(workers):
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(pairs_one, J))
    bad = [r[0] for r in res if not (r[3]["frozen_m1"] and r[3]["cap_m1"])]
    if bad:
        raise SystemExit(f"GATE FAILED on {bad}")
    thin = {}
    for line in open(SG.V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin[(r["image"], r["id"])] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    V = np.concatenate([r[1] for r in res])
    meta = [dict(image=s, thin=thin.get((s, m["id"]), False), **m) for s, _, M, _, _ in res for m in M]
    np.savez_compressed(OUT / "pair_values.npz", V=V, G=np.zeros(len(V), np.float32), ids=np.array(ALL))
    (OUT / "pair_meta.json").write_text(json.dumps(meta))
    (OUT / "gates.json").write_text(json.dumps({r[0]: r[3] for r in res}, indent=1))
    Zc = np.load(CF.OUT / "pair_values.npz")
    old = list(Zc["ids"])
    par = {k: float(np.abs(V[:, ALL.index(k)] - Zc["V"][:, old.index(k)]).max()) for k in (DCONF, "discrete_frozen", "discrete_cand")}
    (OUT / "ref_parity.json").write_text(json.dumps(par, indent=1))
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=time.time() - t0), indent=1))
    print(f"{len(meta)} pairs x {len(ALL)}; gates ok; reference max |diff| vs confidence_sub {par}; wall {(time.time() - t0) / 60:.1f} min")


def _winit():
    CSN.OUT = OUT
    CSN.ALL = ALL
    CF.ALL = ALL
    CSN._init()


def evaluate(workers):
    _winit()
    w = min(workers, 8)
    with ProcessPoolExecutor(w, mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        res = dict(ex.map(CSN.eval_cfg, range(len(ALL))))
    tr = lambda k: res[k]["train"]["plain"]["auc"]["v"]
    top = sorted(MAIN, key=lambda k: -tr(k))[:3]
    hold_auc = lambda k: bool(res[k]["val_without_084"]["plain"]["auc_minus_cand"]["v"] > 0 and res[k]["val_without_084"]["plain"]["auc_minus_cand"]["ci"][0] > 0)
    hold_m = lambda k: bool(res[k]["val_without_084"]["plain"]["matched"]["v"] < 0 and res[k]["val_without_084"]["plain"]["matched"]["ci"][1] < 0)
    best_r = {r: max([k for k in MAIN if pc(k)["r"] == r], key=tr) for r in READ}
    best_r05 = {r: max([k for k in MAIN if pc(k)["r"] == r and pc(k)["w"] == 0.05], key=tr) for r in READ}
    jobs = [(k, ref) for k in top for ref in (DCONF, "discrete_cand")]
    jobs += [(best_r[r], DCONF) for r in READ if best_r[r] not in top]
    jobs += [(k, f"{r}_alone") for r in READ for k in (f"{r}_bin2frozen", f"{r}_bin4cand", best_r05[r])]
    with ProcessPoolExecutor(min(6, w), mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        comp = list(ex.map(CF.paired, [ALL.index(k) for k, _ in jobs], [ALL.index(r) for _, r in jobs]))
    meta, V = CSN._D["meta"], CSN._D["V"]
    show = top + [DCONF, "discrete_cand", "b_alone"]
    show = list(dict.fromkeys(show))
    cols = [ALL.index(k) for k in show]
    gg = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            ix = [i for i, m in enumerate(meta) if m["image"] == "taiwei_cui_084" and m["type"] == ty and SBR.group_of(m["mx"], m["my"]) == grp]
            gg[f"{grp} / {ty}"] = dict(n=len(ix), **{k: float(V[ix, c].mean()) for k, c in zip(show, cols)})
    sp = []
    for s, li in list(SG.SPOT.items()) + list(TV.OUTSIDE.items()):
        for pid in li:
            i = next(i for i, m in enumerate(meta) if m["image"] == s and m["id"] == pid)
            sp.append(dict(image=s, id=pid, type=meta[i]["type"], **{k: float(V[i, c]) for k, c in zip(show, cols)}))
    R = dict(results=res, top3=[dict(id=k, reading=RNAME[pc(k)["r"]], holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in top],
             best_by_reading=best_r, best_by_reading_w005=best_r05, paired=[dict(id=k, ref=r, **c) for (k, r), c in zip(jobs, comp)],
             spot=dict(shown=show, g084=gg, pairs=sp))
    (OUT / "results.json").write_text(json.dumps(R, default=float))
    print("top3:", R["top3"])


def panels():
    R = json.loads((OUT / "results.json").read_text())
    top = R["top3"][0]["id"]
    c = pc(top)
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for stem in CSN.SPOT_IMGS:
        D = SG.image_data(stem)
        Rr, _, raw = CF.ridge_inputs(stem, D)
        H, W = raw.shape
        s = np.load(OUT / "maps" / f"{stem}.npz")[f"s_w{c['w']}"]
        rel = 0.95 * reading(s, c["r"]) * (1 - CF.spread_full(CF.cmap_of(Rr, conf_cfg(c["norm"], int(c["D0"]), c["sd"])), c["sd"]))
        reld = 0.95 * CF.disc_kernel(C.dist_to(raw)).astype(np.float64) * (1 - CF.spread_full(CF.cmap_of(Rr, conf_cfg("capveto", 4, 3)), 3))
        to8 = lambda w: cv2.applyColorMap((np.clip(w, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        im = np.concatenate([to8(1 - rel), np.full((H, 12, 3), 255, np.uint8), to8(1 - reld)], 1)
        bar = np.full((36, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"soft step {top} weight", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(bar, "discrete + confidence (capveto D4 sd3) weight (dark = relaxed)", (W + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / "panels" / f"{stem}.png"), np.concatenate([bar, im], 0))
    print(f"panels for {top} in {OUT / 'panels'}")


def tables():
    R = json.loads((OUT / "results.json").read_text())
    res = R["results"]
    f = lambda e: f"{e['v']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
    p = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    SC = CSN.SCOPES
    refs = [DCONF, "discrete_frozen", "discrete_cand"]
    L = ["Pair-level max relaxation; decision scope val without 084. Readings: a dense dilation, b NMS ridges (my addition), c direct. "
         "Registered logistic width w = 0.05.", ""]
    for r in READ:
        keys = refs + [f"{r}_alone", f"{r}_bin2frozen", f"{r}_bin4cand"] + [k for k in MAIN if pc(k)["r"] == r]
        L += [f"# Reading {r}: {RNAME[r]}", "", "## AUC", "", "| configuration | " + " | ".join(SC) + " | Δ vs discrete candidate (val − 084) |", "|---|" + "---|" * (len(SC) + 1)]
        L += [f"| {k} | " + " | ".join(f(res[k][sc]["plain"]["auc"]) for sc in SC) + f" | {f(res[k]['val_without_084']['plain']['auc_minus_cand'])} |" for k in keys]
        L += ["", "## Matched (pp; negative = dominates the discrete candidate)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
        L += [f"| {k} | " + " | ".join(p(res[k][sc]["plain"]["matched"]) for sc in SC) + " |" for k in keys]
        for rho in CSN.RHOS:
            L += ["", f"## ρ = {rho}: i recall / m false relax (%) / net vs configuration 3 (pp) / thin-shadow i relaxed (%)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
            L += [f"| {k} | " + " | ".join(f"{100 * res[k][sc]['rho'][str(rho)]['recall']:.1f} / {100 * res[k][sc]['rho'][str(rho)]['false_relax']:.1f} / {p(res[k][sc]['rho'][str(rho)]['net'])} / "
                                           f"{100 * (res[k][sc]['rho'][str(rho)]['thin']['v'] or 0):.1f}" for sc in SC) + " |" for k in keys]
        L.append("")
    L += ["# Top three by train AUC", "", "| configuration | reading | train AUC | val − 084 AUC | val AUC | holds (AUC vs cand) | val − 084 matched | holds (matched) |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {t['id']} | {t['reading']} | {f(res[t['id']]['train']['plain']['auc'])} | {f(res[t['id']]['val_without_084']['plain']['auc'])} | {f(res[t['id']]['val']['plain']['auc'])} | "
          f"{t['holds_auc']} | {p(res[t['id']]['val_without_084']['plain']['matched'])} | {t['holds_matched']} |" for t in R["top3"]]
    L += ["", "Best per reading (train AUC): " + ", ".join(f"{r} {k} ({res[k]['train']['plain']['auc']['v']:.3f} / val − 084 {res[k]['val_without_084']['plain']['auc']['v']:.3f} / val {res[k]['val']['plain']['auc']['v']:.3f})" for r, k in R["best_by_reading"].items()),
          "", "# Paired comparisons (configuration − reference)", "", "| configuration | reference | train ΔAUC | val − 084 ΔAUC | val ΔAUC | train Δmatched | val − 084 Δmatched | val Δmatched |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['id']} | {c['ref']} | {f(c['train']['d_auc'])} | {f(c['val_without_084']['d_auc'])} | {f(c['val']['d_auc'])} | {p(c['train']['d_matched'])} | "
          f"{p(c['val_without_084']['d_matched'])} | {p(c['val']['d_matched'])} |" for c in R["paired"]]
    sp = R["spot"]
    L += ["", "# Spot checks: 084 groups (mean max relaxation)", "", "| group | n | " + " | ".join(sp["shown"]) + " |", "|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {gname} | {e['n']} | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |" for gname, e in sp["g084"].items()]
    L += ["", "# Spot checks: pairs (max relaxation)", "", "| image | id | type | " + " | ".join(sp["shown"]) + " |", "|---|---|---|" + "---|" * len(sp["shown"])]
    L += [f"| {r['image']} | {r['id']} | {r['type']} | " + " | ".join(f"{r[k]:.2f}" for k in sp["shown"]) + " |" for r in sp["pairs"]]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pairs", "eval", "panels", "tables"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dict(pairs=lambda: pairs(a.workers), eval=lambda: evaluate(a.workers), panels=panels, tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
