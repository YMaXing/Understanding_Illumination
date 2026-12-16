#!/usr/bin/env python3
"""Pipeline study hand-off (GPU session, owner 2026-12-14 evening): the combined c_fuse refit as two arms, c_fcomb_q02 and
c_fcomb_q05 - the 13 label-free cues of contour-on-d round 9 plus 31 new inputs from Mask2Former / OneFormer ADE20K,
Mapillary Vistas and DINOv3 ViT-H+/16 (2x) maps. Screen: training/tools/cfuse_comb_screen.py, report
illumination_edge/docs/cfuse_combined_screen_2026-12-14.md (branch training, bf6cca1); outputs
<Project>/pipeline_study/semseg/cfuse_comb/.

    illumination_edge/run.sh fuse_comb.py models     # refit the 5 fold models + the all-60 model, write the model files;
                                                     # stops unless the out-of-fold thresholds equal the screen's exactly
    (export / register / verify: pipeline_weight_fcomb.py)

Train / val / test scheme (as c_fuse): the 60 train images use their own fold's model, so their maps are out of fold,
exactly as in the screen; every other image (val 20, and later the 20 test images) uses the all-60 refit. The two
thresholds are the screen's out-of-fold thresholds on train that lose 2% and 5% of c-relaxed shadow pairs:
q02 0.7983123929354636, q05 0.6506881702334761.
Inputs per image (label-free):
  - the 13 cues exactly as fuse_run.node_map computes them (its module globals, so any test redirect applied to
    fuse_run / sam_run / floor_run applies here too);
  - ADE20K (m2f, oneformer) and Vistas (vistas): cls / top1 / margin maps from semseg_maps.py; DINOv3: the fp16 feature
    grid from dino_feats.py (--scale 2). Train + val read <Project>/pipeline_study/semseg/<tag>/, the 20 test images
    <Project>/pipeline_study/test20_semseg/<tag>/ (made under the split-guard override, image-only).
  - the new inputs' definitions are the screen's (cfuse_comb_screen.py; ADE20K block = cfuse_sem_screen.py), copied
    here; pipeline_weight_fcomb.py verify checks every node's 44 inputs against the screen's stored inputs.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
from pathlib import Path

import numpy as np

import ceiling2_run as C2
import contour_on_d as X
import floor_run as F
import fuse_run as FR
import samp_run as SP
import tex_run as TX
from edge_pipeline import shadow_score as SS

PROJECT = PP.root("project")  # project folder (project_paths.py)
SEM = {"trainval": PP.root("pipeline_study") / "semseg", "test": PP.root("pipeline_study") / "test20_semseg"}
SCREEN = SEM["trainval"] / "cfuse_comb"
MODEL_DIR = X.C.CODEBASE / "edge_pipeline" / "configs" / "pipeline_study" / "weights" / "c_fcomb"
SETTINGS = ("q02", "q05")
QS = {"q02": 0.02, "q05": 0.05}
SEG = {"m2f": "m2f_swinL_ade", "oneformer": "oneformer_swinL_ade", "vistas": "m2f_swinL_vistas"}
DINO = "dinov3_vith16plus_s2"
GROUND = {"floor", "road", "grass", "sidewalk", "earth", "field", "sand", "rug", "path", "dirt track", "runway", "land",
          "carpet", "water", "sea", "river", "snow", "stairs", "stairway", "step", "mountain", "hill", "rock"}
WALL = {"wall", "building", "ceiling", "fence", "column", "house", "skyscraper", "railing", "bannister", "door", "windowpane",
        "window", "tower", "bridge", "hovel", "awning", "screen door", "double door", "pier", "booth", "stage"}
VGROUND = {"Curb", "Bike Lane", "Crosswalk - Plain", "Curb Cut", "Parking", "Pedestrian Area", "Rail Track", "Road",
           "Service Lane", "Sidewalk", "Lane Marking - Crosswalk", "Lane Marking - General", "Mountain", "Sand", "Snow",
           "Terrain", "Water", "Catch Basin", "Manhole", "Pothole"}
VWALL = {"Fence", "Guard Rail", "Barrier", "Wall", "Bridge", "Building", "Tunnel"}
FAMS = ("same", "ground_ground", "wall_object", "object_object", "other")
KINDS = ("diff", "top1_lo", "top1_hi", "margin_lo", "margin_hi") + tuple(f"fam_{f}" for f in FAMS)
NEW_NAMES = tuple(f"{m}_{k}" for m in SEG for k in KINDS) + ("dino_dist",)
NAMES = tuple(FR.NAMES) + NEW_NAMES
OFF, PATCH = 5, 5


def split_of():
    d = json.loads((X.C.CODEBASE / "metrics" / "splits" / "split100.json").read_text())["images"]
    return {r["stem"]: r["split"] for r in d} if isinstance(d, list) else {k: v["split"] for k, v in d.items()}


def sem_root(stem):
    return SEM["test"] if split_of().get(stem) == "test" else SEM["trainval"]


def groups(root):
    out = {}
    for m in ("m2f", "oneformer"):
        names = {int(k): v for k, v in json.loads((root / SEG["m2f"] / "model.json").read_text())["id2label"].items()}
        g = np.full(256, 2, np.int64)                     # 0 ground, 1 wall / structure, 2 object (cfuse_sem_screen.group_of)
        for k, v in names.items():
            first = v.split(",")[0].strip()
            g[k] = 0 if first in GROUND else 1 if first in WALL else 2
        out[m] = g
    names = {int(k): v for k, v in json.loads((root / SEG["vistas"] / "model.json").read_text())["id2label"].items()}
    assert VGROUND | VWALL <= set(names.values())
    v = np.full(256, 2, np.int64)
    for k, n in names.items():
        v[k] = 0 if n in VGROUND else 1 if n in VWALL else 2
    out["vistas"] = v
    return out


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


def seg_features(Z, grp, r, c, a):
    lab = Z["cls"].astype(np.int64)
    mp, _ = SP.side_mode(lab, r, c, a, OFF, PATCH, +1)
    mm, _ = SP.side_mode(lab, r, c, a, OFF, PATCH, -1)
    mp, mm = np.where(mp < 0, 255, mp), np.where(mm < 0, 255, mm)
    t1 = np.stack([side_mean(Z["top1"], r, c, a, OFF, PATCH, s) for s in (+1, -1)], 1)
    mg = np.stack([side_mean(Z["margin"], r, c, a, OFF, PATCH, s) for s in (+1, -1)], 1)
    gp, gm = grp[mp], grp[mm]
    same = mp == mm
    lo, hi = np.minimum(gp, gm), np.maximum(gp, gm)
    fam = np.select([same, (lo == 0) & (hi == 0), (lo == 1) & (hi == 2), (lo == 2) & (hi == 2)], [0, 1, 2, 3], 4)
    out = [(~same).astype(float), np.nanmin(t1, 1), np.nanmax(t1, 1), np.nanmin(mg, 1), np.nanmax(mg, 1)]
    return out + [(fam == k).astype(float) for k in range(len(FAMS))]


def dino_side(Fg, meta, cr, cc, h=PATCH // 2, chunk=256):
    """dino_screen.end_mean(F, x=cc, y=cr, r=h, ...) for every centre: bilinear grid samples averaged over the clipped patch."""
    H, W = meta["H"], meta["W"]
    Hp, Wp = meta["input_size"]
    gh, gw = Fg.shape[:2]
    patch = meta["patch"]
    d = np.arange(-h, h + 1)
    out = np.empty((len(cr), Fg.shape[2]), np.float32)
    F32 = Fg.astype(np.float32)
    for s0 in range(0, len(cr), chunk):
        y = cr[s0:s0 + chunk, None] + d[None]
        x = cc[s0:s0 + chunk, None] + d[None]
        oky, okx = (y >= 0) & (y < H), (x >= 0) & (x < W)
        v = np.clip((y + 0.5) * (Hp / H) / patch - 0.5, 0, gh - 1)
        u = np.clip((x + 0.5) * (Wp / W) / patch - 0.5, 0, gw - 1)
        v0 = np.minimum(np.floor(v).astype(int), gh - 2 if gh > 1 else 0)
        u0 = np.minimum(np.floor(u).astype(int), gw - 2 if gw > 1 else 0)
        fv, fu = v - v0, u - u0
        wy = oky / np.maximum(oky.sum(1, keepdims=True), 1)
        wx = okx / np.maximum(okx.sum(1, keepdims=True), 1)
        acc = np.zeros((y.shape[0], Fg.shape[2]), np.float32)
        for dv, wv in ((0, 1 - fv), (1, fv)):
            for du, wu in ((0, 1 - fu), (1, fu)):
                Wt = (wy * wv)[:, :, None] * (wx * wu)[:, None, :]
                g = F32[np.minimum(v0 + dv, gh - 1)[:, :, None], np.minimum(u0 + du, gw - 1)[:, None, :]]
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


def load_maps(stem):
    root = sem_root(stem)
    maps = {m: dict(np.load(root / d / f"{stem}.npz")) for m, d in SEG.items()}
    js = json.loads((root / DINO / f"{stem}.json").read_text())
    Fg = np.load(root / DINO / f"{stem}.npz")["feat"]
    meta = dict(H=js["H"], W=js["W"], input_size=js["input_size"], patch=json.loads((root / DINO / "model.json").read_text())["patch_size"])
    return root, maps, Fg, meta


def new_features(stem, rows, cols, ang):
    root, maps, Fg, meta = load_maps(stem)
    grp = groups(root)
    r, c, a = np.asarray(rows, np.float64), np.asarray(cols, np.float64), np.asarray(ang, np.float64)
    out = []
    for m in SEG:
        out += seg_features(maps[m], grp[m], r, c, a)
    out.append(dino_dist(Fg, meta, r, c, a))
    return np.stack(out, 1)


def cue_inputs(stem, Rc, man):
    """fuse_run.node_map's nodes and 13 cues (its code, unchanged, up to the model)."""
    import cv2
    rc = 1.0 - FR.WE.shape(Rc)[0].astype(np.float64)
    D = C2.image_data(stem)
    raw = np.load(F.RAW / f"{stem}.npz")["illum"].astype(bool)
    kraw = F.kern(F.exact_d(raw, 5.0))
    soft = np.load(X.C.OUT / "soft_step_conf" / "maps" / f"{stem}.npz")["s_w0.1"]
    labs = {kk: np.load(d / f"{stem}.npz")["label"] for kk, d in FR.SR.SAM.items()}
    Cm = np.load(FR.CMASK / f"{stem}.npz")["C"].astype(bool)
    disc = np.zeros((5, 5), np.uint8)
    yy, xx = np.mgrid[-2:3, -2:3]
    disc[(yy * yy + xx * xx) <= 4] = 1
    Cd = cv2.dilate(Cm.astype(np.uint8), disc).astype(bool)
    gx, gy, sigma = TX.image_arrays(stem)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    alpha = X.alpha_map()[stem]
    Xn = FR.features(D, Rc, rc, kraw, soft, labs, Cd, gx, gy, sigma, alpha, rows[sel], cols[sel], ang[sel])
    return rows[sel], cols[sel], ang[sel], Xn


def node_inputs(stem, Rc, man):
    r, c, a, Xn = cue_inputs(stem, Rc, man)
    return r, c, np.concatenate([Xn, new_features(stem, r, c, a)], 1)


def node_map(stem, Rc, man, q):
    """Export path: c_fcomb map for one image (fold model for train images, all-60 refit for every other image)."""
    meta = json.loads((MODEL_DIR / "folds.json").read_text())
    k = meta["folds"].get(stem)
    mod = json.loads((MODEL_DIR / (f"fold{k}.json" if k is not None else "all60.json")).read_text())
    r, c, V = node_inputs(stem, Rc, man)
    P = FR.prob(mod, V)
    z = P >= meta["thresholds"][q]
    return F.unrelax_exact(Rc, r, c, z), dict(model=f"fold{k}" if k is not None else "all60", nodes=int(len(r)), z=int(z.sum()),
                                              threshold=meta["thresholds"][q], sem_root=str(sem_root(stem)))


def fit(V, y):
    med = np.nan_to_num(np.nanmedian(V, 0))
    return dict(kind="gbt", med=med.tolist(), model=SS.fit_gbt(np.where(np.isnan(V), med, V), y), names=list(NAMES))


def models_cmd():
    """The screen's units, folds and models (cfuse_comb_screen.run), written as model files."""
    res = json.loads((SCREEN / "results.json").read_text())
    r9 = json.loads((FR.OUT9 / "results.json").read_text())
    train = TX.stems_all()
    r5 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round5" / "rows.json").read_text())}
    U = []
    for s in train:
        f9, fs = np.load(FR.OUT9 / "feats" / f"{s}.npz"), np.load(SCREEN / "feats" / f"{s}.npz")
        for j, i in enumerate(list(f9["ids"])):
            q = r5.get((s, i))
            if q and q["type"] in ("i", "m") and q["d"] >= 0.5:
                U.append((s, q["type"] == "m", np.concatenate([f9["Xp"][j], fs["Sp"][j]])))
    img = np.array([u[0] for u in U])
    y = np.array([u[1] for u in U], float)
    V = np.stack([u[2] for u in U])
    fold = {s: int(k) for s, k in r9["folds"].items()}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    oof = np.full(len(U), np.nan)
    out = {}
    for k in range(5):
        tr = np.array([fold[s] != k for s in img])
        m = fit(V[tr], y[tr])
        oof[~tr] = FR.prob(m, V[~tr])
        (MODEL_DIR / f"fold{k}.json").write_text(json.dumps(m))
        out[f"fold{k}"] = X.sha(MODEL_DIR / f"fold{k}.json")
    thr = {q: float(np.quantile(oof[y == 0], 1 - QS[q])) for q in SETTINGS}
    if any(thr[q] != res["thresholds_combined"][q] for q in SETTINGS):
        raise SystemExit(f"out-of-fold thresholds {thr} differ from the screen's {res['thresholds_combined']}")
    full = fit(V, y)
    g = np.array(full["model"]["gains"])
    imp = dict(zip(NAMES, (g / max(g.sum(), 1e-12)).tolist()))
    if any(abs(imp[k] - v) > 1e-12 for k, v in res["importances"].items()):
        raise SystemExit("all-60 model importances differ from the screen's")
    (MODEL_DIR / "all60.json").write_text(json.dumps(full))
    out["all60"] = X.sha(MODEL_DIR / "all60.json")
    (MODEL_DIR / "folds.json").write_text(json.dumps(dict(
        folds=fold, thresholds=thr, features=list(NAMES), arm_model="gbt", n_units=dict(i=int((y == 0).sum()), m=int((y == 1).sum())),
        model_use="train images: their fold's model (out of fold, as the screen); every other image (val, test): all60, refit on the 60 train images",
        screen=dict(results_sha256=X.sha(SCREEN / "results.json"), commit="bf6cca1 (branch training)")), indent=1))
    out["folds"] = X.sha(MODEL_DIR / "folds.json")
    print(json.dumps(dict(model_files=out, thresholds=thr, units=len(U), thresholds_equal_screen=True, importances_equal_screen=True), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["models"])
    ap.parse_args()
    models_cmd()


if __name__ == "__main__":
    main()
