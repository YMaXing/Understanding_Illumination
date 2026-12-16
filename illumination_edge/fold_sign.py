#!/usr/bin/env python3
"""Folds as material-region boundaries, Stage 1 (METRICS.md "Folds (convex / concave) as material-region boundaries on
top of the region candidate"). log_chromaticity env:

    illumination_edge/run.sh fold_sign.py signs [--workers 16]      # 1a, label-free: sign maps per (k, eps), shares, panels
    illumination_edge/run.sh fold_sign.py stage1 [--workers 16]     # 1b, 1c, 1d (labelled)
    illumination_edge/run.sh fold_sign.py tables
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import cone_sweep as CS
import material_trace as MT
import m_confusion as MC
import pairs_score as PS
import shadow_guards as SG
import sobel_base_run as SBR

SB = SG.SB
OUT = C.OUT / "fold_sign"
GEOM = CS.S6 / "inputs" / "geom"
CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
KS, EPS = (3, 6), (0.002, 0.005)
GRID = [(k, e) for k in KS for e in EPS]
CLS = {1: "concave", 2: "convex", 3: "undecided"}


def gkey(k, e):
    return f"k{k}_e{e}"


def kind(p):
    t = p["type"]
    if t in ("i", "m", "b"):
        return t
    if t == "s":
        return {"lit": "s_lit", "shadow": "s_shadow"}.get(p.get("lighting"))
    if t == "d":
        return "d_same" if p.get("material") == "same" else None
    return None


def sign_maps(z, W_full):
    """{(k, eps): uint8 grid map 0 none / 1 concave / 2 convex / 3 undecided}, depth mask, Laplacian-only mask."""
    fw = z["fold_w_net"].astype(np.float32)
    dw = z["depth_w_net"].astype(np.float32)
    lw = z["laplacian_w_net"].astype(np.float32)
    depth = dw < 0.5
    fold = (fw < 0.5) & ~depth
    lap = (lw < 0.5) & ~depth & ~fold
    fs = z["fold_strength"].astype(np.float32)
    gx = cv2.Sobel(fs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fs, cv2.CV_32F, 0, 1, ksize=3)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 2.0)
    jxx, jyy, jxy = blur(gx * gx), blur(gy * gy), blur(gx * gy)
    phi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    D = z["D"].astype(np.float32)
    H, Wg = D.shape
    rr, cc = np.nonzero(fold)
    out = {}
    for k, e in GRID:
        kg = k * Wg / W_full
        nx, ny = np.cos(phi[rr, cc]), np.sin(phi[rr, cc])
        X = np.stack([cc + kg * nx, cc - kg * nx]).astype(np.float32)
        Y = np.stack([rr + kg * ny, rr - kg * ny]).astype(np.float32)
        s = cv2.remap(D, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if len(rr) else np.zeros((2, 0), np.float32)
        d0 = D[rr, cc].astype(np.float64)
        mid = (s[0].astype(np.float64) + s[1]) / 2
        fin = np.isfinite(d0) & np.isfinite(mid)
        cls = np.full(len(rr), 3, np.uint8)
        cls[fin & (d0 - mid > e * d0)] = 1
        cls[fin & (mid - d0 > e * d0)] = 2
        m = np.zeros(D.shape, np.uint8)
        m[rr, cc] = cls
        out[(k, e)] = m
    return out, depth, lap, fold


def up(m, shape):
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def signs_one(stem):
    cv2.setNumThreads(1)
    z = np.load(GEOM / f"{stem}.npz")
    img = C.load_rgb(CS.S6 / "inputs" / "img" / f"{stem}.tif")
    maps, depth, lap, fold = sign_maps(z, img.shape[1])
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maps" / f"{stem}.npz", depth=depth, lap=lap, fold=fold, **{gkey(k, e): m for (k, e), m in maps.items()})
    n = int(fold.sum())
    return stem, dict(n_fold=n, shares={gkey(k, e): {CLS[c]: float((m[fold] == c).mean()) if n else None for c in CLS} for (k, e), m in maps.items()})


def panel(stem, key, path):
    img = C.load_rgb(CS.S6 / "inputs" / "img" / f"{stem}.tif").astype(np.float64)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    vis = (np.clip((img - lo) / (hi - lo), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
    m = up(np.load(OUT / "maps" / f"{stem}.npz")[key], vis.shape[:2])
    for c, col in ((1, (40, 40, 230)), (2, (230, 120, 30)), (3, (0, 220, 255))):
        vis[m == c] = (0.35 * vis[m == c] + 0.65 * np.array(col)).astype(np.uint8)
    cv2.putText(vis, f"{stem} {key}: concave red, convex blue, undecided yellow", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), vis)


def signs(workers):
    J = [s for _, s in SBR.jobs()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(signs_one, J))
    split = SBR.split_map()
    third = max([s for s in J if split[s] == "train" and s not in ("taiwei_cui_075", "taiwei_cui_070")], key=lambda s: res[s]["n_fold"])
    (OUT / "signs.json").write_text(json.dumps(dict(per_image=res, panel_images=["taiwei_cui_075", "taiwei_cui_070", third]), indent=1))
    print("panel images:", ["taiwei_cui_075", "taiwei_cui_070", third])


# ---------------------------------------------------------------- labelled
def stage1_one(job):
    cv2.setNumThreads(1)
    stem = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if kind(p)]
    Z = np.load(OUT / "maps" / f"{stem}.npz")
    img = SB.load_rgb(SBR.img_path(stem))
    H, W = img.shape[:2]
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    v7 = SB.read_cache(SBR.CACHE, stem, 7)[0]["v"]
    Dmu = np.load(CANON / stem / "export" / f"{stem}.npz")["mat.fine_Dmu"].astype(np.float32)
    full = {"depth": up(Z["depth"], (H, W)).astype(bool), "lap": up(Z["lap"], (H, W)).astype(bool), "fold": up(Z["fold"], (H, W)).astype(bool)}
    sg = {gkey(k, e): up(Z[gkey(k, e)], (H, W)) for k, e in GRID}
    near = {}
    rows = []
    ones = np.ones((H, W), bool)
    for p in pairs:
        q = MT.qd(p)
        band = MC.seg_hits(q, ones)
        r = dict(image=stem, id=p["id"], kind=kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                 depth=bool(PS.near_segment(q, full["depth"])), lap=bool(PS.near_segment(q, full["lap"])),
                 fold=bool(PS.near_segment(q, full["fold"])), cls={}, chroma={})
        for g, m in sg.items():
            r["cls"][g] = {CLS[c]: bool(PS.near_segment(q, m == c)) for c in CLS}
            for c in (1, 2):
                if r["cls"][g][CLS[c]]:
                    key = (g, c)
                    if key not in near:
                        near[key] = C.dist_to(m == c) <= 2.0
                    px = band[near[key][band[:, 0], band[:, 1]]]
                    if len(px):
                        v = v7[px[:, 0], px[:, 1]].astype(np.float64)
                        n = isdu[px[:, 0], px[:, 1]]
                        vn = (v * n).sum(1)
                        dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
                        r["chroma"][f"{g}|{CLS[c]}"] = dict(dmu=float(Dmu[px[:, 0], px[:, 1]].max()), dperp=float(dp.max()))
        rows.append(r)
    return stem, rows


def auc_ci(pos, neg, img_pos, img_neg, stems):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    a = lambda P, N: float(((P[:, None] > N[None, :]).sum() + 0.5 * (P[:, None] == N[None, :]).sum()) / (len(P) * len(N)))
    ix = {s: i for i, s in enumerate(stems)}
    ip, inn = np.array([ix[s] for s in img_pos]), np.array([ix[s] for s in img_neg])
    rng = np.random.default_rng(0)
    b = []
    for _ in range(2000):
        c = np.bincount(rng.integers(0, len(stems), len(stems)), minlength=len(stems))
        P, N = np.repeat(pos, c[ip]), np.repeat(neg, c[inn])
        if len(P) and len(N):
            b.append(a(P, N))
    return dict(v=a(pos, neg), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_pos=len(pos), n_neg=len(neg))


def stage1(workers):
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = dict(ex.map(stage1_one, [s for _, s in J]))
    split = SBR.split_map()
    allst = [s for _, s in J]
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"]}
    res = dict(composition={}, chroma={}, scopes=scopes)
    kinds = ("m", "b", "i", "s_lit", "s_shadow", "d_same")
    for sc, st in scopes.items():
        R = [r for s in st for r in recs[s]]
        for g in [gkey(k, e) for k, e in GRID]:
            comp = {}
            for cname, f in (("depth", lambda r: r["depth"]), ("concave", lambda r: r["cls"][g]["concave"]), ("convex", lambda r: r["cls"][g]["convex"]),
                             ("undecided", lambda r: r["cls"][g]["undecided"]), ("laplacian only", lambda r: r["lap"]), ("any fold", lambda r: r["fold"])):
                X = [r for r in R if f(r)]
                cnt = {kd: sum(r["kind"] == kd for r in X) for kd in kinds}
                mb, i = cnt["m"] + cnt["b"], cnt["i"]
                comp[cname] = dict(counts=cnt, mb_share=mb / (mb + i) if mb + i else None)
            res["composition"][f"{sc}|{g}"] = comp
            for cname in ("concave", "convex"):
                key = f"{g}|{cname}"
                P = [r for r in R if r["kind"] in ("m", "b") and key in r["chroma"]]
                N = [r for r in R if r["kind"] == "i" and key in r["chroma"]]
                res["chroma"][f"{sc}|{key}"] = {f: auc_ci([r["chroma"][key][f] for r in P], [r["chroma"][key][f] for r in N],
                                                          [r["image"] for r in P], [r["image"] for r in N], st) for f in ("dmu", "dperp")}
    diff = {}
    for k, e in GRID:
        c = res["composition"][f"train|{gkey(k, e)}"]
        a, b = c["concave"]["mb_share"], c["convex"]["mb_share"]
        diff[gkey(k, e)] = (a - b) if a is not None and b is not None else -np.inf
    chosen = max(GRID, key=lambda ke: (diff[gkey(*ke)], -ke[0], -ke[1]))
    res["choice"] = dict(diff_train=diff, chosen=gkey(*chosen), k=chosen[0], eps=chosen[1])
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]:
                f.write(json.dumps(r) + "\n")
    (OUT / "stage1.json").write_text(json.dumps(res, indent=1, default=float))
    S = json.loads((OUT / "signs.json").read_text())
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for s in S["panel_images"]:
        panel(s, gkey(*chosen), OUT / "panels" / f"{s}.png")
    print("chosen:", res["choice"])


def tables():
    S = json.loads((OUT / "signs.json").read_text())
    R = json.loads((OUT / "stage1.json").read_text())
    split = SBR.split_map()
    L = ["# Stage 1a: fold-sign shares (fold pixels: fold_w_net < 0.5, not depth)", ""]
    pi = S["per_image"]
    L += ["| (k, ε) | median concave | median convex | median undecided | pooled concave / convex / undecided |", "|---|---|---|---|---|"]
    for k, e in GRID:
        g = gkey(k, e)
        sh = [pi[s]["shares"][g] for s in pi if pi[s]["n_fold"]]
        w = np.array([pi[s]["n_fold"] for s in pi if pi[s]["n_fold"]], float)
        pooled = [float((np.array([x[c] for x in sh]) * w).sum() / w.sum()) for c in ("concave", "convex", "undecided")]
        L.append(f"| {g} | {np.median([x['concave'] for x in sh]):.2f} | {np.median([x['convex'] for x in sh]):.2f} | {np.median([x['undecided'] for x in sh]):.2f} | "
                 + " / ".join(f"{v:.2f}" for v in pooled) + " |")
    ch = R["choice"]["chosen"]
    L += ["", f"Per image at the chosen {ch} (n fold pixels; concave / convex / undecided):", "", "| image | split | n fold px | concave | convex | undecided |", "|---|---|---|---|---|---|"]
    for s, v in sorted(pi.items()):
        sh = v["shares"][ch]
        L.append(f"| {s} | {split[s]} | {v['n_fold']} | " + " | ".join(f"{sh[c]:.2f}" if sh[c] is not None else "–" for c in ("concave", "convex", "undecided")) + " |")
    L += ["", f"Panels: {', '.join(S['panel_images'])} (illumination_edge/outputs/fold_sign/panels/)", "", "# Stage 1b: composition (pairs crossing each class)", ""]
    for key, comp in R["composition"].items():
        L += [f"## {key}", "", "| class | m | b | i | s_lit | s_shadow | d_same | m + b share of m + b + i |", "|---|---|---|---|---|---|---|---|"]
        for c, e in comp.items():
            cn = e["counts"]
            L.append(f"| {c} | {cn['m']} | {cn['b']} | {cn['i']} | {cn['s_lit']} | {cn['s_shadow']} | {cn['d_same']} | {e['mb_share']:.2f} |" if e["mb_share"] is not None else
                     f"| {c} | {cn['m']} | {cn['b']} | {cn['i']} | {cn['s_lit']} | {cn['s_shadow']} | {cn['d_same']} | – |")
        L.append("")
    L += ["# Stage 1c: chroma across folds (AUC of m + b against i)", "", "| scope | (k, ε) | class | colour score (fine Dmu) | d_perp (k7) | n m + b / i |", "|---|---|---|---|---|---|"]
    for key, e in R["chroma"].items():
        sc, g, c = key.split("|")
        cell = lambda x: f"{x['v']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]" if x else "–"
        n = f"{e['dmu']['n_pos']} / {e['dmu']['n_neg']}" if e["dmu"] else "–"
        L.append(f"| {sc} | {g} | {c} | {cell(e['dmu'])} | {cell(e['dperp'])} | {n} |")
    L += ["", "# Stage 1d: choice (train; concave m + b share − convex)", "", ", ".join(f"{g} {v:+.3f}" for g, v in R["choice"]["diff_train"].items()) + f" → **{ch}**"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("signs", "stage1", "tables"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    dict(signs=lambda: signs(a.workers), stage1=lambda: stage1(a.workers), tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
