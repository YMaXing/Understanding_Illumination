#!/usr/bin/env python3
"""Softened alignment on the continuous Sobel base with confidence-weighted material suppression (METRICS.md, same title).
Branch confidence-sub. log_chromaticity env:

    illumination_edge/run.sh soft_align.py pairs [--workers 16]
    illumination_edge/run.sh soft_align.py eval [--workers 8]
    illumination_edge/run.sh soft_align.py panels | tables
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

SB = SG.SB
OUT = C.OUT / "soft_align"
SIGS, GS, NORMS, D0S, SDS = (0.05, 0.10), (1, 10, 30, 100), ("frozen", "capveto"), (2, 3, 4), (2, 3)
REFS = ["cont_ref_cand_soft3", "disc_capveto_D4_s1.0_coarse_sd3", "discrete_frozen", "discrete_cand"]


def ids(gs=GS):
    return [f"s{s}_g{g}_{n}_D{d}_sd{sd}" for s in SIGS for g in gs for n in NORMS for d in D0S for sd in SDS]


MAIN = ids()
INFO = ids((460,))
ALL = MAIN + INFO + REFS


def pc(cid):
    p = cid.split("_")
    return dict(s=float(p[0][1:]), g=int(p[1][1:]), norm=p[2], D0=float(p[3][1:]), sd=int(p[4][2:]))


def base_mg(vmag, v, n, s, g):
    v = v.astype(np.float64)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    m = vmag.astype(np.float64) ** 2 / (vmag.astype(np.float64) ** 2 + s * s)
    return np.nan_to_num(m * (np.cos(th) ** g if g != 1 else 1.0))


def conf_cfg(norm, D0, sd):
    return dict(norm=norm, D0=float(D0), s=1.0, coarse=True, sd=sd)


def pairs_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    model = SG.colour_model()
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    D = SG.image_data(stem)
    R, gates, raw = CF.ridge_inputs(stem, D)
    H, W = raw.shape
    ones = np.ones((H, W), bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    seg = np.concatenate([np.full(len(b), j) for j, b in enumerate(bands)]) if bands else np.zeros(0, int)
    P = np.concatenate(bands) if bands else np.zeros((0, 2), int)
    rr, cc = P[:, 0], P[:, 1]
    c9 = SB.read_cache(SBR.CACHE, stem, 9)[0]
    n = D["isdu"][rr, cc]
    vm, vv = c9["vmag"][rr, cc], c9["v"][rr, cc]
    bases = {(s, g): base_mg(vm, vv, n, s, g) for s in SIGS for g in GS + (460,)}
    vals = np.zeros((len(pairs), len(ALL)), np.float32)

    def pmax(x):
        out = np.full(len(pairs), -1.0)
        np.maximum.at(out, seg, x)
        return out
    for norm in NORMS:
        for D0 in D0S:
            cm = CF.cmap_of(R, conf_cfg(norm, D0, 2))
            for sd in SDS:
                cs = CF.spread_at(cm, rr, cc, sd)
                for s in SIGS:
                    for g in GS + (460,):
                        vals[:, ALL.index(f"s{s}_g{g}_{norm}_D{D0}_sd{sd}")] = pmax(np.minimum(bases[(s, g)] * (1 - cs), 0.95))
    # references
    rd = 0.95 * CF.disc_kernel(C.dist_to(raw)[rr, cc]).astype(np.float64)
    cs = CF.spread_at(CF.cmap_of(R, conf_cfg("capveto", 4, 3)), rr, cc, 3)
    vals[:, ALL.index("disc_capveto_D4_s1.0_coarse_sd3")] = pmax(rd * (1 - cs))
    mcand = np.load(CSN.CAND_M1 / f"{stem}.npz")["m1"].astype(bool)
    vals[:, ALL.index("cont_ref_cand_soft3")] = pmax(CSN.relax(vm, vv, n, {"cand": C.dist_to(mcand)[rr, cc]}, CF.CREF, model))
    Dd = np.load(CSN.DISC / f"{stem}.npz")
    vals[:, ALL.index("discrete_frozen")] = pmax(1 - Dd["w_frozen"][rr, cc].astype(np.float64))
    vals[:, ALL.index("discrete_cand")] = pmax(1 - Dd["w_cand"][rr, cc].astype(np.float64))
    meta = [dict(id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2) for p in pairs]
    return stem, vals, meta, gates, time.time() - t0


def pairs(workers):
    J = [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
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
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pair_values.npz", V=V, G=np.zeros(len(V), np.float32), ids=np.array(ALL))
    (OUT / "pair_meta.json").write_text(json.dumps(meta))
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=time.time() - t0), indent=1))
    # parity of the reference columns with the confidence_sub run (same definitions)
    Z = np.load(CF.OUT / "pair_values.npz")
    old = list(Z["ids"])
    par = {k: bool(np.array_equal(V[:, ALL.index(k)], Z["V"][:, old.index(k)])) for k in REFS}
    (OUT / "ref_parity.json").write_text(json.dumps(par, indent=1))
    print(f"{len(meta)} pairs x {len(ALL)}; gates ok; reference parity with confidence_sub: {par}; wall {(time.time() - t0) / 60:.1f} min")


def _winit():
    CSN.OUT = OUT
    CSN.ALL = ALL
    CF.ALL = ALL
    CSN._init()


def evaluate(workers):
    _winit()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        res = dict(ex.map(CSN.eval_cfg, range(len(ALL))))
    tr = lambda k: res[k]["train"]["plain"]["auc"]["v"]
    top = sorted(MAIN, key=lambda k: -tr(k))[:3]
    hold_auc = lambda k: bool(res[k]["val_without_084"]["plain"]["auc_minus_cand"]["v"] > 0 and res[k]["val_without_084"]["plain"]["auc_minus_cand"]["ci"][0] > 0)
    hold_m = lambda k: bool(res[k]["val_without_084"]["plain"]["matched"]["v"] < 0 and res[k]["val_without_084"]["plain"]["matched"]["ci"][1] < 0)
    jobs = [(k, r) for k in top for r in ("disc_capveto_D4_s1.0_coarse_sd3", "cont_ref_cand_soft3")]
    with ProcessPoolExecutor(min(6, workers), mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        comp = list(ex.map(CF.paired, [ALL.index(k) for k, _ in jobs], [ALL.index(r) for _, r in jobs]))
    # alignment trend
    settings = {(s, n, d, sd) for s in SIGS for n in NORMS for d in D0S for sd in SDS}
    best = max(settings, key=lambda t: np.mean([tr(f"s{t[0]}_g{g}_{t[1]}_D{t[2]}_sd{t[3]}") for g in GS]))
    meta, V = CSN._D["meta"], CSN._D["V"]
    rail = {ty: [i for i, m in enumerate(meta) if m["image"] == "taiwei_cui_084" and m["type"] == ty and SBR.group_of(m["mx"], m["my"]) == "upper rail line"] for ty in ("i", "m")}
    trend = []
    for g in GS + (460,):
        k = f"s{best[0]}_g{g}_{best[1]}_D{best[2]}_sd{best[3]}"
        trend.append(dict(g=g, id=k, auc={sc: res[k][sc]["plain"]["auc"]["v"] for sc in ("train", "val_without_084", "val")},
                          rail_i=float(V[rail["i"], ALL.index(k)].mean()), rail_m=float(V[rail["m"], ALL.index(k)].mean())))
    for k in ("cont_ref_cand_soft3", "disc_capveto_D4_s1.0_coarse_sd3"):
        trend.append(dict(g=k, id=k, auc={sc: res[k][sc]["plain"]["auc"]["v"] for sc in ("train", "val_without_084", "val")},
                          rail_i=float(V[rail["i"], ALL.index(k)].mean()), rail_m=float(V[rail["m"], ALL.index(k)].mean())))
    show = top + ["disc_capveto_D4_s1.0_coarse_sd3", "cont_ref_cand_soft3", "discrete_cand"]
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
    best_by_g = {g: max([k for k in MAIN if pc(k)["g"] == g], key=tr) for g in GS}
    R = dict(results=res, top3=[dict(id=k, holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in top],
             paired=[dict(id=k, ref=r, **c) for (k, r), c in zip(jobs, comp)], best_setting=list(best), trend=trend, best_by_g=best_by_g,
             spot=dict(shown=show, g084=gg, pairs=sp))
    (OUT / "results.json").write_text(json.dumps(R, default=float))
    print("top3:", R["top3"], "\nbest setting:", best)


def panels():
    R = json.loads((OUT / "results.json").read_text())
    top = R["top3"][0]["id"]
    c = pc(top)
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for stem in CSN.SPOT_IMGS:
        D = SG.image_data(stem)
        Rr, _, raw = CF.ridge_inputs(stem, D)
        H, W = raw.shape
        c9 = SB.read_cache(SBR.CACHE, stem, 9)[0]
        mg = base_mg(c9["vmag"].reshape(-1), c9["v"].reshape(-1, 3), D["isdu"].reshape(-1, 3), c["s"], c["g"]).reshape(H, W)
        cs = CF.spread_full(CF.cmap_of(Rr, conf_cfg(c["norm"], c["D0"], c["sd"])), c["sd"])
        rel = np.minimum(mg * (1 - cs), 0.95)
        rd = 0.95 * CF.disc_kernel(C.dist_to(raw)).astype(np.float64)
        csd = CF.spread_full(CF.cmap_of(Rr, conf_cfg("capveto", 4, 3)), 3)
        reld = rd * (1 - csd)
        to8 = lambda w: cv2.applyColorMap((np.clip(w, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        im = np.concatenate([to8(1 - rel), np.full((H, 12, 3), 255, np.uint8), to8(1 - reld)], 1)
        bar = np.full((36, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"continuous {top} weight", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(bar, "discrete + confidence (capveto D4 sd3) weight (dark = relaxed)", (W + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / "panels" / f"{stem}.png"), np.concatenate([bar, im], 0))
    print(f"panels for {top} in {OUT / 'panels'}")


def tables():
    R = json.loads((OUT / "results.json").read_text())
    res = R["results"]
    f = lambda e: f"{e['v']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
    p = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    SC = CSN.SCOPES
    keys = REFS + MAIN + INFO
    L = ["Pair-level max relaxation; decision scope val without 084. Columns marked g460 are information only.", "", "## AUC", "",
         "| configuration | " + " | ".join(SC) + " | Δ vs discrete candidate (val − 084) |", "|---|" + "---|" * (len(SC) + 1)]
    L += [f"| {k} | " + " | ".join(f(res[k][sc]["plain"]["auc"]) for sc in SC) + f" | {f(res[k]['val_without_084']['plain']['auc_minus_cand'])} |" for k in keys]
    L += ["", "## Matched (pp; negative = dominates the discrete candidate)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
    L += [f"| {k} | " + " | ".join(p(res[k][sc]["plain"]["matched"]) for sc in SC) + " |" for k in keys]
    for r in CSN.RHOS:
        L += ["", f"## ρ = {r}: i recall / m false relax (%) / net vs configuration 3 (pp) / thin-shadow i relaxed (%)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
        L += [f"| {k} | " + " | ".join(f"{100 * res[k][sc]['rho'][str(r)]['recall']:.1f} / {100 * res[k][sc]['rho'][str(r)]['false_relax']:.1f} / {p(res[k][sc]['rho'][str(r)]['net'])} / "
                                       f"{100 * (res[k][sc]['rho'][str(r)]['thin']['v'] or 0):.1f}" for sc in SC) + " |" for k in keys]
    L += ["", "## Top three by train AUC", "", "| configuration | train AUC | val − 084 AUC | val AUC | holds (AUC vs cand) | val − 084 matched | holds (matched) |", "|---|---|---|---|---|---|---|"]
    L += [f"| {t['id']} | {f(res[t['id']]['train']['plain']['auc'])} | {f(res[t['id']]['val_without_084']['plain']['auc'])} | {f(res[t['id']]['val']['plain']['auc'])} | "
          f"{t['holds_auc']} | {p(res[t['id']]['val_without_084']['plain']['matched'])} | {t['holds_matched']} |" for t in R["top3"]]
    L += ["", "## Paired comparisons (top three − reference)", "", "| configuration | reference | train ΔAUC | val − 084 ΔAUC | val ΔAUC | train Δmatched | val − 084 Δmatched | val Δmatched |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['id']} | {c['ref']} | {f(c['train']['d_auc'])} | {f(c['val_without_084']['d_auc'])} | {f(c['val']['d_auc'])} | {p(c['train']['d_matched'])} | "
          f"{p(c['val_without_084']['d_matched'])} | {p(c['val']['d_matched'])} |" for c in R["paired"]]
    b = R["best_setting"]
    L += ["", f"## Alignment-exponent trend at the best material setting (σ {b[0]}, {b[1]}, D0 {b[2]}, σd {b[3]})", "",
          "| g | train AUC | val − 084 AUC | val AUC | 084 upper rail i (mean max relax) | 084 upper rail m |", "|---|---|---|---|---|---|"]
    L += [f"| {t['g']} | {t['auc']['train']:.3f} | {t['auc']['val_without_084']:.3f} | {t['auc']['val']:.3f} | {t['rail_i']:.2f} | {t['rail_m']:.2f} |" for t in R["trend"]]
    L += ["", "Best by exponent (train AUC): " + ", ".join(f"g{g} {k} ({res[k]['train']['plain']['auc']['v']:.3f} / val − 084 {res[k]['val_without_084']['plain']['auc']['v']:.3f})" for g, k in R["best_by_g"].items())]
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
    a = ap.parse_args()
    dict(pairs=lambda: pairs(a.workers), eval=lambda: evaluate(a.workers), panels=panels, tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
