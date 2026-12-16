#!/usr/bin/env python3
"""Report-only pair-level screen (owner, 2026-12-14 evening; not registered; no solves): the combined c_fuse refit - the
current 13 label-free cues plus the ADE20K inputs (Mask2Former and OneFormer, exactly as cfuse_sem_screen.py), the
Mapillary Vistas inputs (Mask2Former Swin-L v1.2, screen A's maps) and the DINOv3 feature distance (ViT-H+/16 at 2x,
screen C's features; DINOv3 passed screen C, so by the pre-stated rule it is used and DINOv2 is not).

    <Project>/codebase-contour-d/illumination_edge/run.sh <abs path>/training/tools/cfuse_comb_screen.py feats [--workers 4]
    <Project>/codebase-contour-d/illumination_edge/run.sh <abs path>/training/tools/cfuse_comb_screen.py run   [--workers 4]

Everything but the inputs is the ADE20K-only refit (cfuse_sem_screen.py, 3b97413), which is contour-on-d round 9: the
units (c-relaxed i / m pairs at their at7 points), the GBT and its hyperparameters (fuse_run / shadow_score.fit_gbt with
median imputation), the 5-fold split by image (seed 0, checked against round 9), the thresholds losing 2 / 5 / 10% of
c-relaxed shadow units (out of fold), the node maps (fuse_run.map_one), the readouts and the level control.
Inputs at each c-relaxed edge node and pair point, both sides sampled along the edge normal at the side-based cues'
offset (offset 5, patch 5 x 5):
  ADE20K, per model (m2f, oneformer): diff, top1_lo / hi, margin_lo / hi, fam_* (same, ground-ground, wall-object,
    object-object, other) - cfuse_sem_screen's 10 inputs, its ADE20K grouping;
  Vistas (vistas): the same 10 inputs, with the Vistas grouping VGROUND / VWALL below (everything else is object, as
    for ADE20K), fixed before any fit;
  DINOv3 (dino_dist): 1 - cos between the two side features; each side feature is the mean over the side's 5 x 5 patch
    (clipped to the image) of the feature grid sampled bilinearly at each pixel centre - dino_screen.end_mean with the
    side patch as the end (checked equal to end_mean on sampled points).
Train 60 only for fitting and readouts; acharya_mrudula_039 (val) diagnostic with the all-60 refit; no other val image,
no test image. Writes <Project>/pipeline_study/semseg/cfuse_comb/: feats/<stem>.npz, rows.json, results.json.
"""

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cfuse_sem_screen as CS  # noqa: E402  (helpers; also imports contour-on-d's fuse_run read only)

FR, X, TX, F, SP, C2 = CS.FR, CS.X, CS.TX, CS.F, CS.SP, CS.C2
SEM = CS.SEM
OUT = SEM / "cfuse_comb"
SEG = {"m2f": "m2f_swinL_ade", "oneformer": "oneformer_swinL_ade", "vistas": "m2f_swinL_vistas"}
DINO = "dinov3_vith16plus_s2"
VGROUND = {"Curb", "Bike Lane", "Crosswalk - Plain", "Curb Cut", "Parking", "Pedestrian Area", "Rail Track", "Road",
           "Service Lane", "Sidewalk", "Lane Marking - Crosswalk", "Lane Marking - General", "Mountain", "Sand", "Snow",
           "Terrain", "Water", "Catch Basin", "Manhole", "Pothole"}
VWALL = {"Fence", "Guard Rail", "Barrier", "Wall", "Bridge", "Building", "Tunnel"}
FAMS = CS.FAMS
KINDS = ("diff", "top1_lo", "top1_hi", "margin_lo", "margin_hi") + tuple(f"fam_{f}" for f in FAMS)
NEW_NAMES = tuple(f"{m}_{k}" for m in SEG for k in KINDS) + ("dino_dist",)
NAMES = tuple(FR.NAMES) + NEW_NAMES
OFF, PATCH = 5, 5


def groups():
    g = {"m2f": CS.group_of(), "oneformer": CS.group_of()}
    names = {int(k): v for k, v in json.loads((SEM / SEG["vistas"] / "model.json").read_text())["id2label"].items()}
    assert VGROUND | VWALL <= set(names.values()), "Vistas grouping names a class the model does not have"
    v = np.full(256, 2, np.int64)
    for k, n in names.items():
        v[k] = 0 if n in VGROUND else 1 if n in VWALL else 2
    g["vistas"] = v
    return g


def seg_features(Z, grp, r, c, a):
    lab = Z["cls"].astype(np.int64)
    mp, _ = SP.side_mode(lab, r, c, a, OFF, PATCH, +1)
    mm, _ = SP.side_mode(lab, r, c, a, OFF, PATCH, -1)
    mp, mm = np.where(mp < 0, 255, mp), np.where(mm < 0, 255, mm)
    t1 = np.stack([CS.side_mean(Z["top1"], r, c, a, OFF, PATCH, s) for s in (+1, -1)], 1)
    mg = np.stack([CS.side_mean(Z["margin"], r, c, a, OFF, PATCH, s) for s in (+1, -1)], 1)
    gp, gm = grp[mp], grp[mm]
    same = mp == mm
    lo, hi = np.minimum(gp, gm), np.maximum(gp, gm)
    fam = np.select([same, (lo == 0) & (hi == 0), (lo == 1) & (hi == 2), (lo == 2) & (hi == 2)], [0, 1, 2, 3], 4)
    out = [(~same).astype(float), np.nanmin(t1, 1), np.nanmax(t1, 1), np.nanmin(mg, 1), np.nanmax(mg, 1)]
    return out + [(fam == k).astype(float) for k in range(len(FAMS))]


def dino_side(Fg, meta, cr, cc, h=PATCH // 2, chunk=256):
    """Side feature = dino_screen.end_mean(F, x=cc, y=cr, r=h, ...) for every centre, vectorised (bilinear, clipped)."""
    H, W = meta["H"], meta["W"]
    Hp, Wp = meta["input_size"]
    gh, gw = Fg.shape[:2]
    patch = meta["patch"]
    d = np.arange(-h, h + 1)
    out = np.empty((len(cr), Fg.shape[2]), np.float32)
    F32 = Fg.astype(np.float32)
    for s0 in range(0, len(cr), chunk):
        y = cr[s0:s0 + chunk, None] + d[None]                     # (n, P)
        x = cc[s0:s0 + chunk, None] + d[None]
        oky, okx = (y >= 0) & (y < H), (x >= 0) & (x < W)
        v = np.clip((y + 0.5) * (Hp / H) / patch - 0.5, 0, gh - 1)
        u = np.clip((x + 0.5) * (Wp / W) / patch - 0.5, 0, gw - 1)
        v0 = np.minimum(np.floor(v).astype(int), gh - 2 if gh > 1 else 0)
        u0 = np.minimum(np.floor(u).astype(int), gw - 2 if gw > 1 else 0)
        fv, fu = v - v0, u - u0
        wy = oky / np.maximum(oky.sum(1, keepdims=True), 1)        # mean over the clipped rows / columns
        wx = okx / np.maximum(okx.sum(1, keepdims=True), 1)
        acc = np.zeros((y.shape[0], Fg.shape[2]), np.float32)
        for dv, wv in ((0, 1 - fv), (1, fv)):
            for du, wu in ((0, 1 - fu), (1, fu)):
                Wt = (wy * wv)[:, :, None] * (wx * wu)[:, None, :]  # (n, P, P)
                g = F32[np.minimum(v0 + dv, gh - 1)[:, :, None], np.minimum(u0 + du, gw - 1)[:, None, :]]  # (n, P, P, D)
                acc += np.einsum("nij,nijd->nd", Wt, g)
        out[s0:s0 + chunk] = acc
    return out


def dino_dist(Fg, meta, r, c, a):
    ends = []
    for s in (+1, -1):
        cr = np.rint(r + s * (OFF + PATCH / 2) * np.sin(a)).astype(np.int64)
        cc = np.rint(c + s * (OFF + PATCH / 2) * np.cos(a)).astype(np.int64)
        ends.append(dino_side(Fg, meta, cr, cc))
    A, B = ends
    return 1.0 - (A * B).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)


def new_features(maps, grp, Fg, meta, rows, cols, ang):
    r, c, a = np.asarray(rows, np.float64), np.asarray(cols, np.float64), np.asarray(ang, np.float64)
    out = []
    for m in SEG:
        out += seg_features(maps[m], grp[m], r, c, a)
    out.append(dino_dist(Fg, meta, r, c, a))
    return np.stack(out, 1)


def dino_load(stem):
    js = json.loads((SEM / DINO / f"{stem}.json").read_text())
    Fg = np.load(SEM / DINO / f"{stem}.npz")["feat"]
    patch = json.loads((SEM / DINO / "model.json").read_text())["patch_size"]
    return Fg, dict(H=js["H"], W=js["W"], input_size=js["input_size"], patch=patch)


def selfcheck():
    """dino_side equals dino_screen.end_mean on 200 random centres of acharya_mrudula_048 (edges and corners included)."""
    import dino_screen as DS
    Fg, meta = dino_load("acharya_mrudula_048")
    rng = np.random.default_rng(0)
    cr = np.concatenate([rng.integers(-3, meta["H"] + 3, 196), [0, meta["H"] - 1, 0, meta["H"] - 1]])
    cc = np.concatenate([rng.integers(-3, meta["W"] + 3, 196), [0, 0, meta["W"] - 1, meta["W"] - 1]])
    ok = (cr >= 0) & (cr < meta["H"]) & (cc >= 0) & (cc < meta["W"])
    cr, cc = cr[ok], cc[ok]
    mine = dino_side(Fg, meta, cr, cc)
    ref = np.stack([DS.end_mean(Fg.astype(np.float32), int(x), int(y), PATCH // 2, meta["H"], meta["W"], meta["input_size"][0],
                                meta["input_size"][1], meta["patch"]) for y, x in zip(cr, cc)])
    err = float(np.abs(mine - ref).max())
    print(json.dumps(dict(selfcheck_points=int(len(cr)), max_abs_diff=err)))
    if err > 1e-4:
        raise SystemExit("dino_side differs from dino_screen.end_mean")
    return err


def feats_one(job):
    stem, at7, man, cman = job
    import cv2
    cv2.setNumThreads(1)
    grp = groups()
    maps = {m: dict(np.load(SEM / d / f"{stem}.npz")) for m, d in SEG.items()}
    Fg, meta = dino_load(stem)
    Rc, rc = TX.c_relax(stem, cman)
    D = C2.image_data(stem)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    Z9 = np.load(FR.OUT9 / "feats" / f"{stem}.npz")
    if not (np.array_equal(Z9["r"], rows[sel]) and np.array_equal(Z9["c"], cols[sel])):
        raise SystemExit(f"{stem}: nodes differ from round 9's feats")
    Sn = new_features(maps, grp, Fg, meta, rows[sel], cols[sel], ang[sel])
    ids = sorted(at7)
    if [i[1] for i in ids] != list(Z9["ids"]):
        raise SystemExit(f"{stem}: pair ids differ from round 9's feats")
    P7 = np.array([at7[i] for i in ids], np.int64).reshape(-1, 2)
    Sp = new_features(maps, grp, Fg, meta, P7[:, 0], P7[:, 1], D["e7"][P7[:, 0], P7[:, 1]].astype(np.float64))
    # the ADE20K block must reproduce the ADE20K-only refit's stored inputs exactly
    old = np.load(CS.OUT / "feats" / f"{stem}.npz")
    nade = 2 * len(KINDS)
    for a_, b_ in ((Sn[:, :nade], old["Sn"]), (Sp[:, :nade], old["Sp"])):
        if not np.array_equal(np.isnan(a_), np.isnan(b_)) or np.nanmax(np.abs(np.nan_to_num(a_) - np.nan_to_num(b_)), initial=0) > 1e-12:
            raise SystemExit(f"{stem}: ADE20K inputs differ from cfuse_sem's")
    (OUT / "feats").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "feats" / f"{stem}.npz", Sn=Sn, Sp=Sp, ids=Z9["ids"])
    return stem, dict(nodes=int(sel.sum()), pairs=len(ids))


def feats_cmd(workers):
    selfcheck()
    man, cman = X.manifests(), TX.cmanifest()
    stems = TX.stems_all() + [FR.DEV]
    at7 = X.at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(feats_one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man, cman) for s in stems]))
    print(json.dumps(dict(res)))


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
    Vn = np.stack([u[4] for u in U])
    nade = 2 * len(KINDS)
    V1 = np.concatenate([V0, Vn], 1)                       # combined
    Va = np.concatenate([V0, Vn[:, :nade]], 1)             # ADE20K-only (reproduces cfuse_sem)
    perm = np.random.default_rng(0).permutation(sorted(train))
    fold = {s: k for k in range(5) for s in perm[k * 12:(k + 1) * 12]}
    r9res = json.loads((FR.OUT9 / "results.json").read_text())
    if {s: int(k) for s, k in fold.items()} != {s: int(k) for s, k in r9res["folds"].items()}:
        raise SystemExit("folds differ from round 9")
    oof = {k: np.full(len(U), np.nan) for k in ("cur", "ade", "comb")}
    mods = {}
    for k in range(5):
        tr = np.array([fold[s] != k for s in img])
        for nm, V in (("cur", V0), ("ade", Va), ("comb", V1)):
            mods[(nm, k)] = CS.fit_gbt(V[tr], y[tr])
            oof[nm][~tr] = CS.prob(mods[(nm, k)], V[~tr])
    Wb = X.boot(sorted(set(img)), img)
    pos = y == 1
    auc = {nm: (float(X.CSN.weighted_auc(oof[nm], pos, np.ones((1, len(U))))[0]), X.CSN.weighted_auc(oof[nm], pos, Wb)) for nm in oof}
    if abs(auc["cur"][0] - r9res["aucs"]["gbt"]["v"]) > 1e-9:
        raise SystemExit(f"current c_fuse OOF AUC {auc['cur'][0]} != round 9's {r9res['aucs']['gbt']['v']}")
    sem_res = json.loads((CS.OUT / "results.json").read_text())
    if abs(auc["ade"][0] - sem_res["auc"]["semantic"]["v"]) > 1e-9:
        raise SystemExit(f"ADE20K-only OOF AUC {auc['ade'][0]} != cfuse_sem's {sem_res['auc']['semantic']['v']}")
    auc_out = dict(current=dict(v=auc["cur"][0], ci=X.ci(auc["cur"][1])), ade_only=dict(v=auc["ade"][0], ci=X.ci(auc["ade"][1])),
                   combined=dict(v=auc["comb"][0], ci=X.ci(auc["comb"][1])),
                   diff_vs_current=dict(v=auc["comb"][0] - auc["cur"][0], ci=X.ci(auc["comb"][1] - auc["cur"][1])),
                   diff_vs_ade_only=dict(v=auc["comb"][0] - auc["ade"][0], ci=X.ci(auc["comb"][1] - auc["ade"][1])))
    pi = oof["comb"][y == 0]
    thr = {k: float(np.quantile(pi, 1 - q)) for k, q in zip(FR.SETTINGS, FR.QS)}
    full = CS.fit_gbt(V1, y)
    g = np.array(full["model"]["gains"])
    imp = dict(sorted(zip(NAMES, (g / max(g.sum(), 1e-12)).tolist()), key=lambda kv: -kv[1]))
    share = {grp_: float(sum(v for k, v in imp.items() if k.startswith(grp_))) for grp_ in ("m2f_", "oneformer_", "vistas_", "dino_")}
    NP = {s: CS.prob(mods[("comb", fold[s])], np.concatenate([f9[s]["Xn"], fs[s]["Sn"]], 1)) for s in train}
    NP[FR.DEV] = CS.prob(full, np.concatenate([f9[FR.DEV]["Xn"], fs[FR.DEV]["Sn"]], 1))
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(FR.map_one, [(s, cman, NP[s], thr) for s in train + [FR.DEV]]))
    rows = [q for _, R_, _ in res for q in R_]
    r9 = {(q["image"], q["id"]): q for q in json.loads((FR.OUT9 / "rows.json").read_text())}
    rsem = {(q["image"], q["id"]): q for q in json.loads((CS.OUT / "rows.json").read_text())}
    trows = [q for q in rows if q["image"] in train]
    if max(abs(q["d"] - r9[(q["image"], q["id"])]["d"]) for q in rows) > 1e-9:
        raise SystemExit("c pair values differ from round 9")
    light = {(s["stem"], "t=" + q["t"]) for s in json.loads(CS.SIZING.read_text()) for q in s["recs"] if q["type"] in ("m", "b") and q["cls"] == "lightness"}
    sp = {(q["image"], q["id"]): q for q in json.loads((SEM / "screen_vistas" / "pairs.json").read_text())}
    names = {m: {int(k): v for k, v in json.loads((SEM / d / "model.json").read_text())["id2label"].items()} for m, d in SEG.items()}
    pfam = {}
    for s in train + [FR.DEV]:
        Sp = fs[s]["Sp"]
        for j, i in enumerate(list(fs[s]["ids"])):
            pfam[(s, i)] = {m: FAMS[int(np.argmax(Sp[j, b * len(KINDS) + 5: b * len(KINDS) + 5 + len(FAMS)]))] for b, m in enumerate(SEG)}
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][FR.DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    out = dict(n_units=dict(i=int((y == 0).sum()), m=int((y == 1).sum())), n_inputs=dict(current=len(FR.NAMES), new=len(NEW_NAMES)),
               auc=auc_out, thresholds_combined=thr, thresholds_current=r9res["thresholds"], importances=imp,
               new_input_share=float(sum(v for k, v in imp.items() if k in NEW_NAMES)), share_by_source=share, arms={})
    for key in FR.SETTINGS:
        va = [q["v"][key] for q in trows]
        vo = [r9[(q["image"], q["id"])]["v"][key] for q in trows]
        vs = [rsem[(q["image"], q["id"])]["v"][key] for q in trows]
        k_ = sum(1 for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5)
        P = X.choose_p(np.array([q["d"] for q in trows if q["type"] == "i" and q["d"] >= 0.5]), k_) if k_ > 0 else None
        vc = [1.0 - (1.0 - q["d"]) ** P["p"] for q in trows] if P else None
        blk = dict(combined=X.compare(trows, train, va), current=r9res["arms"][key]["train"],
                   vs_current=X.paired(trows, train, va, vo), vs_ade_only=X.paired(trows, train, va, vs),
                   control_p=P, vs_control=X.paired(trows, train, va, vc) if vc else None)
        new = [q for q, a, o in zip(trows, va, vo) if q["type"] == "m" and q["d"] >= 0.5 and a < 0.5 and o >= 0.5]
        gone = [q for q, a, o in zip(trows, va, vo) if q["type"] == "m" and q["d"] >= 0.5 and a >= 0.5 and o < 0.5]
        cp = {}
        for m in SEG:
            labs = [sp[(q["image"], q["id"])][f"{m}_lab0"] for q in new]
            cnt = Counter(tuple(sorted((names[m][a], names[m][b]))) for a, b in labs if a != b)
            cp[m] = dict(same_class=sum(1 for a, b in labs if a == b), top=[dict(pair=f"{a} / {b}", n=n) for (a, b), n in cnt.most_common(8)])
        fam = {m: dict(Counter(pfam[(q["image"], q["id"])][m] for q in new)) for m in SEG}
        fam_light = {m: dict(Counter(pfam[(q["image"], q["id"])][m] for q in new if (q["image"], q["id"]) in light)) for m in SEG}
        blk["new_catches"] = dict(n=len(new), lightness=sum(1 for q in new if (q["image"], q["id"]) in light), lost_catches=len(gone),
                                  family_at_pair_point=fam, family_at_pair_point_lightness=fam_light, class_pairs_at_pair_ends=cp)
        drows = [q for q in rows if q["image"] == FR.DEV]
        blk["dev_039"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                              failing_caught=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                              failing_caught_current=r9res["arms"][key]["dev"]["failing_unrelaxed"],
                              failing_caught_ade_only=sem_res["arms"][key]["dev_039"]["failing_caught"],
                              i_lost=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                              i_lost_current=r9res["arms"][key]["dev"]["i_unrelaxed"],
                              i_lost_ade_only=sem_res["arms"][key]["dev_039"]["i_lost"])
        out["arms"][key] = blk
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["feats", "run", "selfcheck"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"feats": lambda: feats_cmd(a.workers), "run": lambda: run(a.workers), "selfcheck": selfcheck}[a.cmd]()


if __name__ == "__main__":
    main()
