#!/usr/bin/env python3
"""Confidence-weighted material suppression on the discrete and continuous bases (METRICS.md, same title). Branch
confidence-sub. log_chromaticity env:

    illumination_edge/run.sh confidence_sub.py pairs [--stems S ...] [--workers 16]   # per-pair max relaxation (labelled geometry only)
    illumination_edge/run.sh confidence_sub.py eval [--workers 8]
    illumination_edge/run.sh confidence_sub.py panels | tables

Read-out code is the continuous screen's (continuous_screen.eval_cfg), with this run's column list and folder.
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
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import shadow_guards as SG
import sobel_base_run as SBR
import thin_veto as TV

SB, EP = SG.SB, SG.EP
OUT = C.OUT / "confidence_sub"
NORMS, D0S, SS, COARSE, SDS = ("frozen", "capveto"), (2, 3, 4), (0.25, 0.5, 1.0), ("nocoarse", "coarse"), (2, 3)
CONT = CSN.parse("k9_s0.1_cos460_none")
CREF = CSN.parse("k9_s0.1_cos460_cand_soft3")


def conf_ids():
    return [f"{n}_D{d}_s{s}_{c}_sd{sd}" for n in NORMS for d in D0S for s in SS for c in COARSE for sd in SDS]


def cfg_ids():
    return [f"{b}_{c}" for b in ("disc", "cont") for c in conf_ids()]


ALL = cfg_ids() + ["cont_ref_cand_soft3", "discrete_frozen", "discrete_cand"]


def pc(cid):
    p = cid.split("_")
    return dict(base=p[0], norm=p[1], D0=float(p[2][1:]), s=float(p[3][1:]), coarse=p[4] == "coarse", sd=int(p[5][2:]))


def offsets(sd):
    R = int(np.ceil(3 * sd))
    o = [(dy, dx, float(np.exp(-(dy * dy + dx * dx) / (2.0 * sd * sd)))) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if dy * dy + dx * dx <= (3 * sd) ** 2]
    return np.array([a for a, _, _ in o]), np.array([b for _, b, _ in o]), np.array([w for _, _, w in o])


def spread_at(cmap, rr, cc, sd):
    """c_spread at pixels (rr, cc): max over offsets of c(y) * exp(-d^2 / 2 sd^2), y = x + offset in bounds."""
    dy, dx, w = offsets(sd)
    H, W = cmap.shape
    Y, X = rr[:, None] + dy[None, :], cc[:, None] + dx[None, :]
    ok = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
    v = np.where(ok, cmap[np.clip(Y, 0, H - 1), np.clip(X, 0, W - 1)], 0.0) * w[None, :]
    return v.max(1) if len(rr) else np.zeros(0)


def spread_full(cmap, sd):
    dy, dx, w = offsets(sd)
    H, W = cmap.shape
    R = int(np.ceil(3 * sd))
    pad = np.pad(cmap, R)
    out = np.zeros_like(cmap)
    for a, b, k in zip(dy, dx, w):
        np.maximum(out, k * pad[R + a:R + a + H, R + b:R + b + W], out=out)
    return out


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def ridge_inputs(stem, D):
    """(per normaliser: D_fine, D_coarse, ridge (vetoed removed for capveto)), gates."""
    img, isd, raw, gw = CS.inputs(stem)
    Pf, Pc, _ = TV.run_pair(img, isd, raw, gw)
    cap_ref = TV.MV / "tol4_cap" / f"{stem}.npz"       # replica gates (recorded, not enforced); None where no reference
    gates = dict(frozen_m1=bool(np.array_equal(Pf["m1"], np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool))),
                 cap_m1=(bool(np.array_equal(Pc["m1"], np.load(cap_ref)["m1"].astype(bool))) if cap_ref.exists() else None))
    Af, Ac = TV.passes(Pf), TV.passes(Pc)
    rf = (Pf["nms"] > 0) & Pf["fine"]["valid"]
    rc = (Pc["nms"] > 0) & Pc["fine"]["valid"]
    cand = rc & Ac["fcand"] & ~Af["fcand"]
    rr, cc = np.nonzero(cand)
    veto = np.zeros(rc.shape, bool)
    if len(rr):
        De = EP.descriptors(EP.project(EP.sample_profiles(D["logI"], rr, cc, D["e7"][rr, cc]), D["isdu"][rr, cc]))
        W_ = np.where(np.isfinite(De["W"]), De["W"], np.inf)
        v = (De["pol"] == -1) & (De["beta"] >= 0.5) & (W_ <= 8)
        veto[rr[v], cc[v]] = True
    out = {"frozen": (Pf["fine"]["strength"].astype(np.float64), Pf["Sc"].astype(np.float64), rf),
           "capveto": (Pc["fine"]["strength"].astype(np.float64), Pc["Sc"].astype(np.float64), rc & ~veto)}
    gates["n_vetoed"] = int(veto.sum())
    gates["n_stageA_ridge"] = int(len(rr))
    return out, gates, raw


def cmap_of(R, cfg):
    Df, Dc, ridge = R[cfg["norm"]]
    c = np.zeros(Df.shape)
    c[ridge] = sig((Df[ridge] - cfg["D0"]) / cfg["s"])
    if cfg["coarse"]:
        c[ridge] *= sig((Dc[ridge] - 2.0) / cfg["s"])
    return c


def cont_raw(vmag, v, n):
    v = v.astype(np.float64)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    m = vmag.astype(np.float64) ** 2 / (vmag.astype(np.float64) ** 2 + CONT["s"] ** 2)
    return np.nan_to_num(m * np.cos(th) ** 460)


def disc_kernel(d):
    d = np.asarray(d, np.float32)
    return np.where(d <= 5.0, np.exp(-np.maximum(d - 2.0, 0) ** 2 / 2.0), 0).astype(np.float32)


def pairs_one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    model = SG.colour_model()
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    D = SG.image_data(stem)
    R, gates, raw = ridge_inputs(stem, D)
    H, W = raw.shape
    ones = np.ones((H, W), bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    seg = np.concatenate([np.full(len(b), j) for j, b in enumerate(bands)]) if bands else np.zeros(0, int)
    P = np.concatenate(bands) if bands else np.zeros((0, 2), int)
    rr, cc = P[:, 0], P[:, 1]
    rd = 0.95 * disc_kernel(C.dist_to(raw)[rr, cc]).astype(np.float64)
    c9 = SB.read_cache(SBR.CACHE, stem, 9)[0]
    n = D["isdu"][rr, cc]
    rc_ = cont_raw(c9["vmag"][rr, cc], c9["v"][rr, cc], n)
    Dd = np.load(CSN.DISC / f"{stem}.npz")
    mcand = np.load(CSN.CAND_M1 / f"{stem}.npz")["m1"].astype(bool)
    vals = np.zeros((len(pairs), len(ALL)), np.float32)

    def pmax(x):
        out = np.full(len(pairs), -1.0)
        np.maximum.at(out, seg, x)
        return out
    cache = {}
    for cid in conf_ids():
        cfg = pc("disc_" + cid)
        key = (cfg["norm"], cfg["D0"], cfg["s"], cfg["coarse"])
        if key not in cache:
            cache = {key: cmap_of(R, cfg)}
        cs = spread_at(cache[key], rr, cc, cfg["sd"])
        vals[:, ALL.index("disc_" + cid)] = pmax(rd * (1 - cs))
        vals[:, ALL.index("cont_" + cid)] = pmax(np.minimum(rc_ * (1 - cs), 0.95))
    vals[:, ALL.index("cont_ref_cand_soft3")] = pmax(CSN.relax(c9["vmag"][rr, cc], c9["v"][rr, cc], n, {"cand": C.dist_to(mcand)[rr, cc]}, CREF, model))
    vals[:, ALL.index("discrete_frozen")] = pmax(1 - Dd["w_frozen"][rr, cc].astype(np.float64))
    vals[:, ALL.index("discrete_cand")] = pmax(1 - Dd["w_cand"][rr, cc].astype(np.float64))
    meta = [dict(id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2) for p in pairs]
    return stem, vals, meta, gates, time.time() - t0


def pairs(workers, stems=None):
    J = [s for _, s in SBR.jobs() if stems is None or s in stems]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(pairs_one, J))
    wall = time.time() - t0
    bad = [r[0] for r in res if not (r[3]["frozen_m1"] and r[3]["cap_m1"])]
    if bad:
        raise SystemExit(f"GATE FAILED (replica m1) on {bad}")
    if stems:
        print(f"{len(J)} images, per image {[round(r[4], 1) for r in res]} s; estimate 80 / {workers} workers: {np.mean([r[4] for r in res]) * 80 / workers / 60:.1f} min")
        return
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
    (OUT / "gates.json").write_text(json.dumps({r[0]: r[3] for r in res}, indent=1))
    (OUT / "timing.json").write_text(json.dumps(dict(wall_s=wall, per_image_s={r[0]: r[4] for r in res}), indent=1))
    print(f"{len(meta)} pairs x {len(ALL)}; gates ok on {len(res)}; wall {wall / 60:.1f} min")


# ---------------------------------------------------------------- readouts
def _winit():
    CSN.OUT = OUT
    CSN.ALL = ALL
    CSN._init()


def paired(j, ref):
    """Paired bootstrap of AUC(j) - AUC(ref) and matched(j) - matched(ref), train and val without 084."""
    if not CSN._D:
        _winit()
    V, T = CSN._D["V"], CSN._D["type"]
    cand = len(ALL) - 1
    out = {}
    for sc in ("train", "val_without_084", "val"):
        stems = CSN._D["scopes"][sc]
        sel, pi, cnt = CSN.scope_setup(stems)
        t = T[sel]
        im = (t == "i") | (t == "m")
        W1 = cnt[:, pi][:, im]
        X = V[sel][im]
        pos = t[im] == "i"
        x, xr, xc = X[:, j].astype(np.float64), X[:, ref].astype(np.float64), X[:, cand].astype(np.float64)
        da = CSN.weighted_auc(x, pos, W1) - CSN.weighted_auc(xr, pos, W1)
        a0 = CSN.weighted_auc(x, pos, np.ones((1, len(x))))[0] - CSN.weighted_auc(xr, pos, np.ones((1, len(x))))[0]

        def mdiff(w):
            r0 = (w[pos] * (xc[pos] >= 0.5)).sum() / w[pos].sum()
            return CSN.matched_fr(x[pos], w[pos], x[~pos], w[~pos], r0) - CSN.matched_fr(xr[pos], w[pos], xr[~pos], w[~pos], r0)
        m0 = mdiff(np.ones(len(x)))
        mb = np.array([mdiff(W1[b]) for b in range(W1.shape[0])])
        ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
        out[sc] = dict(d_auc=dict(v=float(a0), ci=ci(da)), d_matched=dict(v=float(m0), ci=ci(mb)))
    return out


def evaluate(workers):
    _winit()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        res = dict(ex.map(CSN.eval_cfg, range(len(ALL))))
    tr = lambda k, key: res[k]["train"]["plain"][key]["v"]
    hold_auc = lambda k: bool(res[k]["val_without_084"]["plain"]["auc_minus_cand"]["v"] > 0 and res[k]["val_without_084"]["plain"]["auc_minus_cand"]["ci"][0] > 0)
    hold_m = lambda k: bool(res[k]["val_without_084"]["plain"]["matched"]["v"] < 0 and res[k]["val_without_084"]["plain"]["matched"]["ci"][1] < 0)
    R = dict(results=res, per_base={})
    refs = {"disc": "discrete_cand", "cont": "cont_ref_cand_soft3"}
    jobs = []
    for b in ("disc", "cont"):
        ids = [k for k in cfg_ids() if k.startswith(b)]
        ta = sorted(ids, key=lambda k: -tr(k, "auc"))[:3]
        tm = sorted(ids, key=lambda k: tr(k, "matched"))[:3]
        front = [k for k in ids if not any(tr(k2, "auc") >= tr(k, "auc") and tr(k2, "matched") <= tr(k, "matched")
                                           and (tr(k2, "auc") > tr(k, "auc") or tr(k2, "matched") < tr(k, "matched")) for k2 in ids if k2 != k)]
        R["per_base"][b] = dict(top_auc=[dict(id=k, holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in ta],
                                top_matched=[dict(id=k, holds_auc=hold_auc(k), holds_matched=hold_m(k)) for k in tm],
                                frontier=sorted(front, key=lambda k: -tr(k, "auc")), ref=refs[b])
        for k in dict.fromkeys([ta[0], tm[0]]):
            jobs.append((b, k))
    with ProcessPoolExecutor(min(4, workers), mp_context=multiprocessing.get_context("spawn"), initializer=_winit) as ex:
        comp = list(ex.map(paired, [ALL.index(k) for _, k in jobs], [ALL.index(refs[b]) for b, _ in jobs]))
    R["conf_vs_binary"] = [dict(base=b, id=k, ref=refs[b], **c) for (b, k), c in zip(jobs, comp)]
    # spot checks
    meta, V = CSN._D["meta"], CSN._D["V"]
    show = list(dict.fromkeys([t["id"] for b in ("disc", "cont") for t in R["per_base"][b]["top_auc"]] + ["cont_ref_cand_soft3", "discrete_frozen", "discrete_cand"]))
    cols = [ALL.index(k) for k in show]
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
    for b in ("disc", "cont"):
        print(b, "top AUC:", R["per_base"][b]["top_auc"], "\n   top matched:", R["per_base"][b]["top_matched"])


# ---------------------------------------------------------------- panels and tables
def panels():
    R = json.loads((OUT / "results.json").read_text())
    model = SG.colour_model()
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for stem in CSN.SPOT_IMGS:
        D = SG.image_data(stem)
        Rr, _, raw = ridge_inputs(stem, D)
        H, W = raw.shape
        c9 = SB.read_cache(SBR.CACHE, stem, 9)[0]
        Dd = np.load(CSN.DISC / f"{stem}.npz")
        rd = 0.95 * disc_kernel(C.dist_to(raw)).astype(np.float64)
        rc_ = cont_raw(c9["vmag"].reshape(-1), c9["v"].reshape(-1, 3), D["isdu"].reshape(-1, 3)).reshape(H, W)
        mcand = np.load(CSN.CAND_M1 / f"{stem}.npz")["m1"].astype(bool)
        ref_c = CSN.relax(c9["vmag"].reshape(-1), c9["v"].reshape(-1, 3), D["isdu"].reshape(-1, 3), {"cand": C.dist_to(mcand).reshape(-1)}, CREF, model).reshape(H, W)
        to8 = lambda w: cv2.applyColorMap((np.clip(w, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        rows = []
        for b, ref_w, ref_name in (("disc", Dd["w_cand"], "discrete candidate"), ("cont", 1 - ref_c, "cont + candidate soft 3")):
            top = R["per_base"][b]["top_auc"][0]["id"]
            cfg = pc(top)
            cs = spread_full(cmap_of(Rr, cfg), cfg["sd"])
            rel = rd * (1 - cs) if b == "disc" else np.minimum(rc_ * (1 - cs), 0.95)
            im = np.concatenate([to8(1 - rel), np.full((H, 12, 3), 255, np.uint8), to8(ref_w)], 1)
            bar = np.full((36, im.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f"{top} weight", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
            cv2.putText(bar, f"{ref_name} weight (dark = relaxed)", (W + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
            rows += [bar, im]
        cv2.imwrite(str(OUT / "panels" / f"{stem}.png"), np.concatenate(rows, 0))
    print(f"panels in {OUT / 'panels'}")


def tables():
    R = json.loads((OUT / "results.json").read_text())
    res = R["results"]
    f = lambda e: f"{e['v']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
    p = lambda e: f"{100 * e['v']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    SC = CSN.SCOPES
    keys = ["discrete_frozen", "discrete_cand", "cont_ref_cand_soft3"] + cfg_ids()
    L = ["Pair-level max relaxation. Decision scope: val without 084. Matched = m false relaxation at the discrete candidate's i recall (ρ 0.5) − the candidate's.", ""]
    L += ["## AUC", "", "| configuration | " + " | ".join(SC) + " | Δ vs discrete candidate (val − 084) |", "|---|" + "---|" * (len(SC) + 1)]
    L += [f"| {k} | " + " | ".join(f(res[k][sc]["plain"]["auc"]) for sc in SC) + f" | {f(res[k]['val_without_084']['plain']['auc_minus_cand'])} |" for k in keys]
    L += ["", "## Matched comparison (pp; negative = dominates the discrete candidate)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
    L += [f"| {k} | " + " | ".join(p(res[k][sc]["plain"]["matched"]) for sc in SC) + " |" for k in keys]
    for r in CSN.RHOS:
        L += ["", f"## ρ = {r}: i recall / m false relax (%) / net vs configuration 3 (pp) / thin-shadow i relaxed (%)", "", "| configuration | " + " | ".join(SC) + " |", "|---|" + "---|" * len(SC)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(
                f"{100 * res[k][sc]['rho'][str(r)]['recall']:.1f} / {100 * res[k][sc]['rho'][str(r)]['false_relax']:.1f} / {p(res[k][sc]['rho'][str(r)]['net'])} / "
                f"{100 * (res[k][sc]['rho'][str(r)]['thin']['v'] or 0):.1f}" for sc in SC) + " |")
    for b, nm in (("disc", "Discrete base"), ("cont", "Continuous base")):
        B = R["per_base"][b]
        L += ["", f"## {nm}: frontier (train AUC ↑, matched ↓), val without 084 beside", "", "| configuration | train AUC | train matched | val − 084 AUC | val − 084 matched | val AUC | val matched |", "|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {f(res[k]['train']['plain']['auc'])} | {p(res[k]['train']['plain']['matched'])} | {f(res[k]['val_without_084']['plain']['auc'])} | "
              f"{p(res[k]['val_without_084']['plain']['matched'])} | {f(res[k]['val']['plain']['auc'])} | {p(res[k]['val']['plain']['matched'])} |" for k in B["frontier"]]
        for nm2, key in (("top three by train AUC", "top_auc"), ("top three by train matched", "top_matched")):
            L += ["", f"### {nm}: {nm2}", "", "| configuration | train AUC | val − 084 AUC − cand | holds (AUC) | train matched | val − 084 matched | holds (matched) |", "|---|---|---|---|---|---|---|"]
            L += [f"| {t['id']} | {f(res[t['id']]['train']['plain']['auc'])} | {f(res[t['id']]['val_without_084']['plain']['auc_minus_cand'])} | {t['holds_auc']} | "
                  f"{p(res[t['id']]['train']['plain']['matched'])} | {p(res[t['id']]['val_without_084']['plain']['matched'])} | {t['holds_matched']} |" for t in B[key]]
    L += ["", "## Confidence against binary (paired; configuration − its base's binary reference)", "",
          "| base | configuration | reference | train ΔAUC | val − 084 ΔAUC | val ΔAUC | train Δmatched (pp) | val − 084 Δmatched | val Δmatched |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['base']} | {c['id']} | {c['ref']} | {f(c['train']['d_auc'])} | {f(c['val_without_084']['d_auc'])} | {f(c['val']['d_auc'])} | {p(c['train']['d_matched'])} | "
          f"{p(c['val_without_084']['d_matched'])} | {p(c['val']['d_matched'])} |" for c in R["conf_vs_binary"]]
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
