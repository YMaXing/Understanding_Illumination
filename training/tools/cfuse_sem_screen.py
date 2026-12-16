#!/usr/bin/env python3
"""Report-only pair-level screen (owner, 2026-12-14; not registered; not part of the 18:00 rule; no solves): c_fuse
refitted with semantic inputs from the stored Mask2Former and OneFormer ADE20K maps (semseg_maps.py).

    <repo>/illumination_edge/run.sh <abs path>/training/tools/cfuse_sem_screen.py feats [--workers 4]
    <repo>/illumination_edge/run.sh <abs path>/training/tools/cfuse_sem_screen.py run   [--workers 4]

Everything but the new inputs is contour-on-d round 9 (fuse_run.py, imported read only from ../codebase-contour-d):
the 13 label-free cues (round 9's stored feats), the units (c-relaxed i / m pairs at their at7 points), the GBT and its
hyperparameters (shadow_score.fit_gbt through fuse_run.fit's median imputation), the 5-fold split by image (seed 0),
the thresholds losing 2 / 5 / 10% of c-relaxed shadow units (out of fold), the node maps (fuse_run.map_one) and the
readouts (contour_on_d.compare / paired, the level control as round 9).
New inputs, per model, at each c-relaxed edge node and pair point, sampled on both sides along the edge normal at the
side-based cues' offset (samp_run.side_mode: offset 5, patch 5 x 5):
  diff                   the side majority classes differ;
  top1_lo / top1_hi      the patch-mean top-1 probability of the two sides, as min / max (side order is arbitrary);
  margin_lo / margin_hi  the same for the top-two margin;
  fam_*                  class-pair family one-hot: same, ground-ground, wall-object, object-object, other (the
                         families the owner named; "other" holds ground-wall, ground-object and wall-wall pairs).
Train 60 only for fitting and readouts; acharya_mrudula_039 (val) diagnostic with the all-60 refit; never a test image.
Writes <Project>/pipeline_study/semseg/cfuse_sem/: feats/<stem>.npz, rows.json, results.json, tables.md.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
CD = PP.REPO / "illumination_edge"
sys.path.insert(0, str(CD))
import fuse_run as FR  # noqa: E402

X, TX, F, SP, SR, C2, SS = FR.X, FR.TX, FR.F, FR.SP, FR.SR, FR.C2, FR.SS
SEM = PP.root("pipeline_study") / "semseg"
MODELS = {"m2f": "m2f_swinL_ade", "oneformer": "oneformer_swinL_ade"}
OUT = SEM / "cfuse_sem"
SIZING = PP.legacy("codebase") / "edge_pipeline" / "outputs" / "sizing" / "records.json"
SCREEN_PAIRS = SEM / "screen" / "pairs.json"
GROUND = {"floor", "road", "grass", "sidewalk", "earth", "field", "sand", "rug", "path", "dirt track", "runway", "land",
          "carpet", "water", "sea", "river", "snow", "stairs", "stairway", "step", "mountain", "hill", "rock"}
WALL = {"wall", "building", "ceiling", "fence", "column", "house", "skyscraper", "railing", "bannister", "door", "windowpane",
        "window", "tower", "bridge", "hovel", "awning", "screen door", "double door", "pier", "booth", "stage"}
FAMS = ("same", "ground_ground", "wall_object", "object_object", "other")
SEM_NAMES = tuple(f"{m}_{k}" for m in MODELS for k in ("diff", "top1_lo", "top1_hi", "margin_lo", "margin_hi") + tuple(f"fam_{f}" for f in FAMS))
NAMES = tuple(FR.NAMES) + SEM_NAMES


def group_of():
    names = {int(k): v for k, v in json.loads((SEM / MODELS["m2f"] / "model.json").read_text())["id2label"].items()}
    g = np.full(256, 2, np.int64)                         # 0 ground, 1 wall / structure, 2 object
    for k, v in names.items():
        first = v.split(",")[0].strip()
        g[k] = 0 if first in GROUND else 1 if first in WALL else 2
    return g


def side_mean(arr, rows, cols, ang, o, P, s):
    H, W = arr.shape
    cr = np.rint(rows + s * (o + P / 2) * np.sin(ang)).astype(np.int64)
    cc = np.rint(cols + s * (o + P / 2) * np.cos(ang)).astype(np.int64)
    h = P // 2
    dy, dx = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1), indexing="ij")
    R_ = cr[:, None] + dy.ravel()[None]
    C_ = cc[:, None] + dx.ravel()[None]
    ok = (R_ >= 0) & (R_ < H) & (C_ >= 0) & (C_ < W)
    v = np.where(ok, arr[np.clip(R_, 0, H - 1), np.clip(C_, 0, W - 1)].astype(np.float64), 0.0)
    return np.where(ok.sum(1) > 0, v.sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def sem_features(maps, grp, rows, cols, ang):
    r, c, a = np.asarray(rows, np.float64), np.asarray(cols, np.float64), np.asarray(ang, np.float64)
    out = []
    for m in MODELS:
        Z = maps[m]
        lab = Z["cls"].astype(np.int64)                      # side_mode fills with -1 (numpy 2 refuses it on uint8)
        mp, _ = SP.side_mode(lab, r, c, a, 5, 5, +1)
        mm, _ = SP.side_mode(lab, r, c, a, 5, 5, -1)
        mp, mm = np.where(mp < 0, 255, mp), np.where(mm < 0, 255, mm)
        t1 = np.stack([side_mean(Z["top1"], r, c, a, 5, 5, s) for s in (+1, -1)], 1)
        mg = np.stack([side_mean(Z["margin"], r, c, a, 5, 5, s) for s in (+1, -1)], 1)
        gp, gm = grp[mp], grp[mm]
        same = mp == mm
        lo, hi = np.minimum(gp, gm), np.maximum(gp, gm)
        fam = np.select([same, (lo == 0) & (hi == 0), (lo == 1) & (hi == 2), (lo == 2) & (hi == 2)], [0, 1, 2, 3], 4)
        out += [(~same).astype(float), np.nanmin(t1, 1), np.nanmax(t1, 1), np.nanmin(mg, 1), np.nanmax(mg, 1)]
        out += [(fam == k).astype(float) for k in range(len(FAMS))]
    return np.stack(out, 1)


def feats_one(job):
    stem, at7, man, cman = job
    import cv2
    cv2.setNumThreads(1)
    grp = group_of()
    maps = {m: dict(np.load(SEM / d / f"{stem}.npz")) for m, d in MODELS.items()}
    Rc, rc = TX.c_relax(stem, cman)
    D = C2.image_data(stem)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    Z9 = np.load(FR.OUT9 / "feats" / f"{stem}.npz")
    if not (np.array_equal(Z9["r"], rows[sel]) and np.array_equal(Z9["c"], cols[sel])):
        raise SystemExit(f"{stem}: nodes differ from round 9's feats")
    Sn = sem_features(maps, grp, rows[sel], cols[sel], ang[sel])
    ids = sorted(at7)
    if [i[1] for i in ids] != list(Z9["ids"]):
        raise SystemExit(f"{stem}: pair ids differ from round 9's feats")
    P7 = np.array([at7[i] for i in ids], np.int64).reshape(-1, 2)
    Sp = sem_features(maps, grp, P7[:, 0], P7[:, 1], D["e7"][P7[:, 0], P7[:, 1]].astype(np.float64))
    (OUT / "feats").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "feats" / f"{stem}.npz", Sn=Sn, Sp=Sp, ids=Z9["ids"])
    return stem, dict(nodes=int(sel.sum()), pairs=len(ids))


def feats_cmd(workers):
    man, cman = X.manifests(), TX.cmanifest()
    stems = TX.stems_all() + [FR.DEV]
    at7 = X.at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(feats_one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man, cman) for s in stems]))
    print(json.dumps(dict(res)))


def fit_gbt(V, y):
    med = np.nan_to_num(np.nanmedian(V, 0))
    return dict(kind="gbt", med=med.tolist(), model=SS.fit_gbt(np.where(np.isnan(V), med, V), y))


def prob(m, V):
    return 1.0 / (1.0 + np.exp(-SS.predict_gbt(m["model"], np.where(np.isnan(V), np.array(m["med"]), V))))


def run(workers):
    cman = TX.cmanifest()
    train = TX.stems_all()
    r5 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round5" / "rows.json").read_text())}
    f9 = {s: np.load(FR.OUT9 / "feats" / f"{s}.npz") for s in train + [FR.DEV]}
    fs = {s: np.load(OUT / "feats" / f"{s}.npz") for s in train + [FR.DEV]}
    U = []
    for s in train:
        for j, i in enumerate(list(f9[s]["ids"])):
            q = r5.get((s, i))
            if q and q["type"] in ("i", "m") and q["d"] >= 0.5:
                U.append((s, i, q["type"] == "m", f9[s]["Xp"][j], fs[s]["Sp"][j]))
    img = np.array([u[0] for u in U])
    y = np.array([u[2] for u in U], float)
    V0 = np.stack([u[3] for u in U])
    V1 = np.concatenate([V0, np.stack([u[4] for u in U])], 1)
    perm = np.random.default_rng(0).permutation(sorted(train))
    fold = {s: k for k in range(5) for s in perm[k * 12:(k + 1) * 12]}
    r9res = json.loads((FR.OUT9 / "results.json").read_text())
    if {s: int(k) for s, k in fold.items()} != {s: int(k) for s, k in r9res["folds"].items()}:
        raise SystemExit("folds differ from round 9")
    oof = {k: np.full(len(U), np.nan) for k in ("cur", "sem")}
    mods = {}
    for k in range(5):
        tr = np.array([fold[s] != k for s in img])
        for nm, V in (("cur", V0), ("sem", V1)):
            mods[(nm, k)] = fit_gbt(V[tr], y[tr])
            oof[nm][~tr] = prob(mods[(nm, k)], V[~tr])
    Wb = X.boot(sorted(set(img)), img)
    pos = y == 1
    auc = {nm: (float(X.CSN.weighted_auc(oof[nm], pos, np.ones((1, len(U))))[0]), X.CSN.weighted_auc(oof[nm], pos, Wb)) for nm in oof}
    if abs(auc["cur"][0] - r9res["aucs"]["gbt"]["v"]) > 1e-9:
        raise SystemExit(f"current c_fuse OOF AUC {auc['cur'][0]} != round 9's {r9res['aucs']['gbt']['v']}")
    auc_out = dict(current=dict(v=auc["cur"][0], ci=X.ci(auc["cur"][1])), semantic=dict(v=auc["sem"][0], ci=X.ci(auc["sem"][1])),
                   diff=dict(v=auc["sem"][0] - auc["cur"][0], ci=X.ci(auc["sem"][1] - auc["cur"][1])))
    pi = oof["sem"][y == 0]
    thr = {k: float(np.quantile(pi, 1 - q)) for k, q in zip(FR.SETTINGS, FR.QS)}
    full = fit_gbt(V1, y)
    g = np.array(full["model"]["gains"])
    imp = dict(sorted(zip(NAMES, (g / max(g.sum(), 1e-12)).tolist()), key=lambda kv: -kv[1]))
    NP = {s: prob(mods[("sem", fold[s])], np.concatenate([f9[s]["Xn"], fs[s]["Sn"]], 1)) for s in train}
    NP[FR.DEV] = prob(full, np.concatenate([f9[FR.DEV]["Xn"], fs[FR.DEV]["Sn"]], 1))
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(FR.map_one, [(s, cman, NP[s], thr) for s in train + [FR.DEV]]))
    rows = [q for _, R_, _ in res for q in R_]
    r9 = {(q["image"], q["id"]): q for q in json.loads((FR.OUT9 / "rows.json").read_text())}
    trows = [q for q in rows if q["image"] in train]
    if max(abs(q["d"] - r9[(q["image"], q["id"])]["d"]) for q in rows) > 1e-9:
        raise SystemExit("c pair values differ from round 9")
    light = {(s["stem"], "t=" + q["t"]) for s in json.loads(SIZING.read_text()) for q in s["recs"] if q["type"] in ("m", "b") and q["cls"] == "lightness"}
    sp = {(q["image"], q["id"]): q for q in json.loads(SCREEN_PAIRS.read_text())}
    names = {int(k): v for k, v in json.loads((SEM / MODELS["m2f"] / "model.json").read_text())["id2label"].items()}
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][FR.DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    out = dict(n_units=dict(i=int((y == 0).sum()), m=int((y == 1).sum())), auc=auc_out, thresholds_semantic=thr,
               thresholds_current=r9res["thresholds"], importances=imp, new_input_share=float(sum(v for k, v in imp.items() if k in SEM_NAMES)), arms={})
    for key in FR.SETTINGS:
        va = [q["v"][key] for q in trows]
        vo = [r9[(q["image"], q["id"])]["v"][key] for q in trows]
        k_ = sum(1 for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5)
        P = X.choose_p(np.array([q["d"] for q in trows if q["type"] == "i" and q["d"] >= 0.5]), k_) if k_ > 0 else None
        vc = [1.0 - (1.0 - q["d"]) ** P["p"] for q in trows] if P else None
        blk = dict(semantic=X.compare(trows, train, va), current=r9res["arms"][key]["train"],
                   vs_current=X.paired(trows, train, va, vo), control_p=P, vs_control=X.paired(trows, train, va, vc) if vc else None)
        new = [q for q, a, o in zip(trows, va, vo) if q["type"] == "m" and q["d"] >= 0.5 and a < 0.5 and o >= 0.5]
        gone = [q for q, a, o in zip(trows, va, vo) if q["type"] == "m" and q["d"] >= 0.5 and a >= 0.5 and o < 0.5]
        cp = {}
        for m in MODELS:
            labs = [sp[(q["image"], q["id"])][f"{m}_lab0"] for q in new]
            from collections import Counter
            cnt = Counter(tuple(sorted((names[a], names[b]))) for a, b in labs if a != b)
            cp[m] = dict(same_class=sum(1 for a, b in labs if a == b), top=[dict(pair=f"{a} / {b}", n=n) for (a, b), n in cnt.most_common(8)])
        blk["new_catches"] = dict(n=len(new), lightness=sum(1 for q in new if (q["image"], q["id"]) in light), lost_catches=len(gone),
                                  class_pairs_at_pair_ends=cp)
        drows = [q for q in rows if q["image"] == FR.DEV]
        blk["dev_039"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                              failing_caught=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                              failing_caught_current=r9res["arms"][key]["dev"]["failing_unrelaxed"],
                              i_lost=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                              i_lost_current=r9res["arms"][key]["dev"]["i_unrelaxed"])
        out["arms"][key] = blk
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["feats", "run"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    feats_cmd(a.workers) if a.cmd == "feats" else run(a.workers)


if __name__ == "__main__":
    main()
