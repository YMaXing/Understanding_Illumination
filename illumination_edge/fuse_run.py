#!/usr/bin/env python3
"""Contour on d, round 9: cue fusion in a small classifier (c_fuse) (owner; METRICS.md "Contour on d, round 9"; feature
set in-sample from rounds 4-8). Train labels only (60); acharya_mrudula_039 (val) as development; never the test split.

    illumination_edge/run.sh fuse_run.py feats [--workers 4]   # label-free features at c-relaxed points and pair points
    illumination_edge/run.sh fuse_run.py run   [--workers 4]   # 5-fold image CV (numpy LR, GBT), thresholds, maps, readouts
"""

import argparse
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import ceiling2_run as C2
import contour_on_d as X
import floor_run as F
import m_confusion as MC
import material_trace as MT
import samp_run as SP
import sam_run as SR
import tex_run as TX
from edge_pipeline import cues as CU
from edge_pipeline import shadow_score as SS
from edges import ceiling as CE

PB, WE, SBR = X.PB, X.WE, X.SBR
OUT9 = X.OUT / "round9"
NAMES = ("relax_c", "cone_deg", "soft", "conf", "step", "alpha", "sam_bp_diff", "sam_bp_pur", "sam_sm_diff", "sam_sm_pur",
         "tex_D", "tex_abstain", "ceil_call")
QS = (0.02, 0.05, 0.10)
SETTINGS = [f"q{int(round(q * 100)):02d}" for q in QS]
DEV = TX.DEV
CMASK = X.CMASK


def features(D, Rc, rc, kraw, soft, labs, Cd, gx, gy, sigma, alpha, rows, cols, ang):
    r, c, a = np.asarray(rows, np.int64), np.asarray(cols, np.int64), np.asarray(ang, np.float64)
    v = D["v7"][r, c].astype(np.float64)
    n = D["isdu"][r, c].astype(np.float64)
    vn = (v * n).sum(1)
    cone = np.degrees(np.arctan2(np.linalg.norm(v - vn[:, None] * n, axis=1), np.abs(vn)))
    k = kraw[r, c]
    conf = np.where(k > 0, Rc[r, c].astype(np.float64) / np.where(k > 0, k, 1.0), np.nan)
    step = F.flank_step(CE.point_levels(D["logI"], D["chi"], D["satf"], r, c, a))
    sam = {}
    for kk, L in labs.items():
        mp, pp = SP.side_mode(L, r.astype(float), c.astype(float), a, 5, 5, +1)
        mm, pm = SP.side_mode(L, r.astype(float), c.astype(float), a, 5, 5, -1)
        sam[kk] = ((mp != mm).astype(float), np.minimum(pp, pm))
    tD, tA = TX.dissim(gx, gy, sigma, r, c, a)["w7_o3"]
    return np.stack([rc[r, c], cone, soft[r, c].astype(np.float64), conf, step, np.full(len(r), alpha),
                     sam["bplus"][0], sam["bplus"][1], sam["small"][0], sam["small"][1], tD, tA.astype(float),
                     Cd[r, c].astype(float)], 1)


def feats_one(job):
    stem, at7, man, cman, alpha = job
    cv2.setNumThreads(1)
    Rc, rc = TX.c_relax(stem, cman)
    D = C2.image_data(stem)
    raw = np.load(F.RAW / f"{stem}.npz")["illum"].astype(bool)
    kraw = F.kern(F.exact_d(raw, 5.0))
    soft = np.load(X.C.OUT / "soft_step_conf" / "maps" / f"{stem}.npz")["s_w0.1"]
    labs = {k: np.load(d / f"{stem}.npz")["label"] for k, d in SR.SAM.items()}
    Cm = np.load(CMASK / f"{stem}.npz")["C"].astype(bool)
    disc = np.zeros((5, 5), np.uint8)
    yy, xx = np.mgrid[-2:3, -2:3]
    disc[(yy * yy + xx * xx) <= 4] = 1
    Cd = cv2.dilate(Cm.astype(np.uint8), disc).astype(bool)
    gx, gy, sigma = TX.image_arrays(stem)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    Xn = features(D, Rc, rc, kraw, soft, labs, Cd, gx, gy, sigma, alpha, rows[sel], cols[sel], ang[sel])
    ids = sorted(at7)
    P7 = np.array([at7[i] for i in ids], np.int64).reshape(-1, 2)
    Xp = features(D, Rc, rc, kraw, soft, labs, Cd, gx, gy, sigma, alpha, P7[:, 0], P7[:, 1],
                  D["e7"][P7[:, 0], P7[:, 1]].astype(np.float64))
    (OUT9 / "feats").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT9 / "feats" / f"{stem}.npz", r=rows[sel], c=cols[sel], Xn=Xn, ids=np.array([i[1] for i in ids]), Xp=Xp)
    return stem, dict(nodes=int(sel.sum()), pairs=len(ids))


def feats_cmd(workers):
    man, cman = X.manifests(), TX.cmanifest()
    train = TX.stems_all()
    al = X.alpha_map()
    at7 = X.at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(feats_one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man, cman, al[s]) for s in train + [DEV]]))
    files = sorted((OUT9 / "feats").glob("*.npz"))
    (OUT9 / "feats_sha256.txt").write_text("".join(f"{X.sha(f)}  ./feats/{f.name}\n" for f in files))
    print(json.dumps(dict(res), indent=1))


def fit(kind, V, y):
    """shadow_score's two models, unchanged fitting code (cues.fit_logistic, shadow_score.fit_gbt), with lr_design's
    standardisation and gbt_design's median imputation but no missing-value indicator columns (those are tied to the
    6b feature groups)."""
    if kind == "lr":
        mu, sd = np.nanmean(V, 0), np.nanstd(V, 0)
        mu, sd = np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 0, np.nan_to_num(sd), 1.0)
        w, b = CU.fit_logistic(np.nan_to_num((V - mu) / sd, nan=0.0), y, 1.0)
        return dict(kind="lr", mu=mu.tolist(), sd=sd.tolist(), w=np.asarray(w).tolist(), b=float(b), names=list(NAMES))
    med = np.nan_to_num(np.nanmedian(V, 0))
    return dict(kind="gbt", med=med.tolist(), model=SS.fit_gbt(np.where(np.isnan(V), med, V), y), names=list(NAMES))


def logit(m, V):
    if m["kind"] == "lr":
        return np.nan_to_num((V - np.array(m["mu"])) / np.array(m["sd"]), nan=0.0) @ np.array(m["w"]) + m["b"]
    return SS.predict_gbt(m["model"], np.where(np.isnan(V), np.array(m["med"]), V))


def importances(m):
    if m["kind"] == "lr":
        return dict(zip(NAMES, np.abs(m["w"]).tolist()))
    g = np.array(m["model"]["gains"])
    return dict(zip(NAMES, (g / max(g.sum(), 1e-12)).tolist()))


def prob(m, V):
    return 1.0 / (1.0 + np.exp(-logit(m, V)))


def map_one(job):
    stem, cman, P, thr = job
    cv2.setNumThreads(1)
    Rc, rc = TX.c_relax(stem, cman)
    Z = np.load(OUT9 / "feats" / f"{stem}.npz")
    r, c = Z["r"], Z["c"]
    relax = {k: 1.0 - WE.shape(F.unrelax_exact(Rc, r, c, P >= thr[k]))[0].astype(np.float64) for k in SETTINGS}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rc.shape, bool)
    out = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in X.TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        out.append(dict(image=stem, id=p["id"], type=p["type"], d=float(rc[b[:, 0], b[:, 1]].max()),
                        v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()}))
    return stem, out, {k: int((P >= thr[k]).sum()) for k in SETTINGS}


def run(workers):
    cman = TX.cmanifest()
    train = TX.stems_all()
    # ---- training units: c-relaxed i / m pairs (band relaxation >= 0.5), features at at7
    r5 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round5" / "rows.json").read_text())}
    feat = {s: np.load(OUT9 / "feats" / f"{s}.npz") for s in train + [DEV]}
    U = []
    for s in train:
        ids = list(feat[s]["ids"])
        for j, i in enumerate(ids):
            q = r5.get((s, i))
            if q and q["type"] in ("i", "m") and q["d"] >= 0.5:
                U.append((s, i, q["type"] == "m", feat[s]["Xp"][j]))
    img = np.array([u[0] for u in U])
    y = np.array([u[2] for u in U], float)
    V = np.stack([u[3] for u in U])
    perm = np.random.default_rng(0).permutation(sorted(train))
    fold = {s: k for k in range(5) for s in perm[k * 12:(k + 1) * 12]}
    oof = {m: np.full(len(U), np.nan) for m in ("lr", "gbt")}
    models = {}
    for k in range(5):
        tr = np.array([fold[s] != k for s in img])
        for m in ("lr", "gbt"):
            mod = fit(m, V[tr], y[tr])
            models[(m, k)] = mod
            oof[m][~tr] = prob(mod, V[~tr])
    aucs = {}
    for m in ("lr", "gbt"):
        rows_ = [dict(image=img[j], type="m" if y[j] else "i", d=1.0, sc=oof[m][j]) for j in range(len(U))]
        aucs[m] = SR.auc_of(rows_, train, lambda q: q["sc"])
    arm_m = "gbt" if aucs["gbt"]["v"] > aucs["lr"]["v"] else "lr"
    pi = oof[arm_m][y == 0]
    thr = {f"q{int(round(q * 100)):02d}": float(np.quantile(pi, 1 - q)) for q in QS}
    full = fit(arm_m, V, y)
    imp = {m: importances(fit(m, V, y)) for m in ("lr", "gbt")}
    # node probabilities: out-of-fold for train images, the all-60 refit for 039
    NP = {s: prob(models[(arm_m, fold[s])], feat[s]["Xn"]) for s in train}
    NP[DEV] = prob(full, feat[DEV]["Xn"])
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(map_one, [(s, cman, NP[s], thr) for s in train + [DEV]]))
    rows = [q for _, R_, _ in res for q in R_]
    zinfo = {s: z for s, _, z in res}
    trows = [q for q in rows if q["image"] in train]
    chk = max(abs(q["d"] - r5[(q["image"], q["id"])]["d"]) for q in trows)
    if chk > 1e-6:
        raise SystemExit(f"c pair values differ from round 5: {chk}")
    sc = X.scopes_of(train)
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    drows = [q for q in rows if q["image"] == DEV]
    out = dict(check_c_vs_round5=chk, n_units=dict(i=int((y == 0).sum()), m=int((y == 1).sum())), aucs=aucs, arm_model=arm_m,
               thresholds=thr, importances=imp, folds={s: int(k) for s, k in fold.items()}, arms={})
    for key in SETTINGS:
        va = [q["v"][key] for q in trows]
        k_ = sum(1 for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5)
        blk = {s_: X.compare(trows, st_, va) for s_, st_ in sc.items()}
        if k_ > 0:
            P = X.choose_p(np.array([q["d"] for q in trows if q["type"] == "i" and q["d"] >= 0.5]), k_)
            vc = [1.0 - (1.0 - q["d"]) ** P["p"] for q in trows]
            blk["control"] = dict(p=P, all60=X.compare(trows, train, vc), paired=X.paired(trows, train, va, vc))
        else:
            blk["control"] = None
        blk["guard"] = SP.guard(trows, train, key)
        b = X.bar(blk["train"])
        b["auc"] = aucs[arm_m]["v"]
        b["passed_all"] = bool(b["passed"] and b["auc"] > 0.75)
        blk["bar"] = b
        blk["dev"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                          failing_unrelaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_unrelaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_c_relaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5))
        out["arms"][key] = blk
    best = max(SETTINGS, key=lambda k: out["arms"][k]["train"]["net"]["v"])
    bb = out["arms"][best]["bar"]
    out["bar"] = dict(best=best, net=bb["net"], ci=bb["ci"], auc=bb["auc"], passed=bb["passed_all"])
    OUT9.mkdir(parents=True, exist_ok=True)
    (OUT9 / "rows.json").write_text(json.dumps(rows))
    (OUT9 / "zinfo.json").write_text(json.dumps(zinfo))
    (OUT9 / "model_all60.json").write_text(json.dumps(full))
    (OUT9 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables(out)
    (OUT9 / "tables.md").write_text(md)
    print(md)


MODEL_DIR = X.C.CODEBASE / "edge_pipeline" / "configs" / "pipeline_study" / "weights" / "c_fuse"


def training_units(train):
    r5 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round5" / "rows.json").read_text())}
    U = []
    for s in train:
        Z = np.load(OUT9 / "feats" / f"{s}.npz")
        for j, i in enumerate(list(Z["ids"])):
            q = r5.get((s, i))
            if q and q["type"] in ("i", "m") and q["d"] >= 0.5:
                U.append((s, q["type"] == "m", Z["Xp"][j]))
    return np.array([u[0] for u in U]), np.array([u[1] for u in U], float), np.stack([u[2] for u in U])


def models_cmd():
    """Refit (deterministic) the arm model's 5 fold models and the all-60 refit; write them for the export."""
    res = json.loads((OUT9 / "results.json").read_text())
    train = TX.stems_all()
    img, y, V = training_units(train)
    fold = res["folds"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in range(5):
        tr = np.array([fold[s] != k for s in img])
        (MODEL_DIR / f"fold{k}.json").write_text(json.dumps(fit(res["arm_model"], V[tr], y[tr])))
        out[f"fold{k}"] = X.sha(MODEL_DIR / f"fold{k}.json")
    full = fit(res["arm_model"], V, y)
    (MODEL_DIR / "all60.json").write_text(json.dumps(full))
    out["all60"] = X.sha(MODEL_DIR / "all60.json")
    same = json.loads((OUT9 / "model_all60.json").read_text()) == json.loads((MODEL_DIR / "all60.json").read_text())
    (MODEL_DIR / "folds.json").write_text(json.dumps(dict(folds=fold, thresholds=res["thresholds"], arm_model=res["arm_model"],
                                                          features=list(NAMES)), indent=1))
    out["folds"] = X.sha(MODEL_DIR / "folds.json")
    print(json.dumps(dict(model_files=out, all60_equals_run=same), indent=1))


def node_map(stem, Rc, man, cman_unused=None, q="q10"):
    """Export path: c_fuse map for one image. Train images use their fold's model (out-of-fold, as the screen); every
    other image uses the all-60 refit. Features are recomputed from label-free inputs."""
    meta = json.loads((MODEL_DIR / "folds.json").read_text())
    k = meta["folds"].get(stem)
    mod = json.loads((MODEL_DIR / (f"fold{k}.json" if k is not None else "all60.json")).read_text())
    rc = 1.0 - WE.shape(Rc)[0].astype(np.float64)
    D = C2.image_data(stem)
    raw = np.load(F.RAW / f"{stem}.npz")["illum"].astype(bool)
    kraw = F.kern(F.exact_d(raw, 5.0))
    soft = np.load(X.C.OUT / "soft_step_conf" / "maps" / f"{stem}.npz")["s_w0.1"]
    labs = {kk: np.load(d / f"{stem}.npz")["label"] for kk, d in SR.SAM.items()}
    Cm = np.load(CMASK / f"{stem}.npz")["C"].astype(bool)
    disc = np.zeros((5, 5), np.uint8)
    yy, xx = np.mgrid[-2:3, -2:3]
    disc[(yy * yy + xx * xx) <= 4] = 1
    Cd = cv2.dilate(Cm.astype(np.uint8), disc).astype(bool)
    gx, gy, sigma = TX.image_arrays(stem)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    alpha = X.alpha_map()[stem]
    Xn = features(D, Rc, rc, kraw, soft, labs, Cd, gx, gy, sigma, alpha, rows[sel], cols[sel], ang[sel])
    P = prob(mod, Xn)
    z = P >= meta["thresholds"][q]
    return F.unrelax_exact(Rc, rows[sel], cols[sel], z), dict(model=f"fold{k}" if k is not None else "all60", nodes=int(sel.sum()),
                                                            z=int(z.sum()))


def tables(out):
    L = ["# Round 9: cue fusion (c_fuse), train labels only, 5-fold image CV; 039 count", "",
         f"Units: {out['n_units']}; c vs round 5 max |diff| {out['check_c_vs_round5']:.1e}.", "",
         "| model | out-of-fold AUC (m vs i, c-relaxed) [CI] |", "|---|---|"]
    for m, a in out["aucs"].items():
        L.append(f"| {m} | {a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] |")
    L += ["", f"Arm model: {out['arm_model']}; thresholds {json.dumps({k: round(v, 4) for k, v in out['thresholds'].items()})}.", "",
          "Importances (all-60 fit): " + "; ".join(f"{m}: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:6])
                                                  for m, d in out["importances"].items()), "",
          "| setting | caught m | lost i | net, points [CI] | ΔAUC | arm − control caught m | Δ ER_i τ* (pts) [CI] | Δ shadow mean E (pts) [CI] | 039 failing m | bar |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        t, g, pc = b["train"], b["guard"], b["control"]["paired"] if b["control"] else None
        L.append(f"| {k} | {t['counts']['caught_m']} | {t['counts']['lost_i']} | {X.fmt(t['net'], 2)} | {t['d_auc']['v']:+.4f} | " +
                 (f"{pc['caught_m_count']:+d} ({X.fmt(pc['caught_m'], 2)})" if pc else "–") +
                 f" | {g['d_ER_i']['v']:+.2f} [{g['d_ER_i']['ci'][0]:+.2f}, {g['d_ER_i']['ci'][1]:+.2f}] | {g['d_meanE']['v']:+.2f} [{g['d_meanE']['ci'][0]:+.2f}, {g['d_meanE']['ci'][1]:+.2f}] | "
                 f"{b['dev']['failing_unrelaxed']} / {b['dev']['failing']} (i lost {b['dev']['i_unrelaxed']} / {b['dev']['i_c_relaxed']}) | {'pass' if b['bar']['passed_all'] else 'fail'} |")
    L += ["", "## Full readouts (all 60) with level controls", ""] + X.HDR2
    for k, b in out["arms"].items():
        L.append(X.row2(f"c_fuse_{k}", b["train"]))
        if b["control"]:
            L.append(X.row2(f"  control w_c^{b['control']['p']['p']:.4f}", b["control"]["all60"]))
    L += ["", "| setting | the42 | the38 | α low | α mid | α high |", "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        L.append(f"| {k} | " + " | ".join(X.fmt(b[s]["net"], 2) for s in ("the42", "the38", "alpha_low", "alpha_mid", "alpha_high")) + " |")
    b = out["bar"]
    L += ["", f"**Bar:** best = {b['best']}: net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}], OOF AUC {b['auc']:.3f} → "
          f"{'PASSES' if b['passed'] else 'FAILS'}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("feats", "run", "models"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"feats": lambda: feats_cmd(a.workers), "run": lambda: run(a.workers), "models": models_cmd}[a.cmd]()


if __name__ == "__main__":
    main()
