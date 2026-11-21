#!/usr/bin/env python3
"""d-perp study, Phase 0: working-default parity, ISD scatter, d-perp definitions check, noise report.

    illumination_edge/run.sh dperp/p0.py default [--workers 8]   # frozen runner (h29_h35sb) on the 46 -> outputs/dperp/default/
    illumination_edge/run.sh dperp/p0.py isdcal  [--workers 8]   # eps_img for the 46 (Study 1d calibration) -> outputs/dperp/isd_cal.json
    illumination_edge/run.sh dperp/p0.py delta   [--workers 8]   # Delta, d_par, d_perp, theta, S_A/B/C per pair -> pairs.csv
    illumination_edge/run.sh dperp/p0.py report                  # aggregates -> outputs/dperp/p0_summary.json (printed)

default  glossy_h35sb.run_image (check_frozen first), the frozen working default's own code, on each image's frozen inputs
         (set_config: image, ISD map, raw step, geom_v1_1). Arm h29_h35sb saved (illum, material, w_illum) plus the H29
         base material. Checks: the sm base equals the frozen step - material detections; h29_h35sb masks equal the stored
         ones where stored (dev + the 15: outputs/dev25_h35sb/masks; glossy confirmation 9: outputs/glossy_confirm_run/arms);
         per-pair cells (armb2.cells_of + m_confusion.seg_hits, as dev25_h35sb) equal the stored cells (dev + the 15:
         dev25_h35sb data.json; glossy dev 12: glossy_h35var data.json "H29 + H35-SB surface bound").
isdcal   Study 1d's calibration (study1d.calibrate, unchanged) on contour features from study1c.contour_features (unchanged)
         for every step - material contour >= 16 px, with study1c._one's per-image context built the same way (copied
         lines, marked below). Parity: on dev + the 15 it must reproduce outputs/study1d/best.json "cal" for every image
         whose value is image-based. The 46-image run pools over the 46 (affects only images with < 3 contours).
delta    dperp/defs.pair_vector for every pair; checks mean(Delta) = s(4) and |s(4)| = the descriptor's w4.
Per-pair values are written only to outputs/dperp/pairs.csv; printed output is aggregate only (blinding).
"""

import argparse
import csv
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dpcommon as P

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

DEF = P.OUT / "default"
PAIRS = P.OUT / "pairs.csv"
ISDCAL = P.OUT / "isd_cal.json"
KEY = ("set", "image", "t")


# ---------------------------------------------------------------- pairs.csv (one row per pair, columns merged by command)
def read_pairs_csv():
    if not PAIRS.exists():
        return {}
    with open(PAIRS, newline="") as f:
        return {(r["set"], r["image"], r["t"]): r for r in csv.DictReader(f)}


def merge_pairs_csv(rows):
    cur = read_pairs_csv()
    for r in rows:
        k = (r["set"], r["image"], str(r["t"]))
        cur.setdefault(k, {}).update({kk: ("" if v is None else v) for kk, v in r.items()})
    cols = list(KEY)
    for r in cur.values():
        cols += [c for c in r if c not in cols]
    P.OUT.mkdir(parents=True, exist_ok=True)
    with open(PAIRS, "w", newline="") as f:
        w = csv.DictWriter(f, cols, restval="")
        w.writeheader()
        for k in sorted(cur):
            w.writerow(cur[k])


def base_rows(setname, stem):
    cfg = P.set_config(setname)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    out = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        a = float(q["isd_angle_folded"]) if str(q.get("isd_angle_folded", "")) not in ("", "nan") else float("nan")
        strat = "" if q["type"] != "m" else ("nan" if not np.isfinite(a) else "lightness" if a <= 15 else "chromatic")
        out.append(dict(set=setname, image=stem, t=t, type=q["type"], glossy=int(setname in P.GLOSSY_SETS), w4=D[t]["w4"],
                        angle_folded=a, m_stratum=strat))
    return out


# ---------------------------------------------------------------- default
def _default_one(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import glossy_h35sb as GH
    import m_confusion as MC
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    res = GH.run_image(img, isd, raw, gw)
    il, mat, wi = res["h29_h35sb"]
    DEF.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEF / f"{stem}.npz", illum=il, material=mat, w_illum=wi, material_h29=res["h29"][1])
    chk = dict(sm_base_equal=[bool(np.array_equal(res["sm"][0], det["illum"].astype(bool))),
                              bool(np.array_equal(res["sm"][1], det["material"].astype(bool)))])
    stored = None
    if setname in ("dev", "heldout"):
        stored = np.load(C.OUT / "dev25_h35sb" / "masks" / f"{stem}.npz")
    elif setname == "glossy_confirm":
        stored = np.load(C.OUT / "glossy_confirm_run" / "arms" / f"{stem}.npz")
    if stored is not None:
        chk["stored_masks_equal"] = [bool(np.array_equal(stored["il_h29_h35sb"], il)), bool(np.array_equal(stored["mat_h29_h35sb"], mat))]
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in D}
    cells = AB.cells_of(il, D, pairs, gw)[0]
    for t in cells:
        cells[t]["hit"] = bool(len(MC.seg_hits(pairs[t], il)))
    return setname, stem, chk, cells


def cmd_default(a):
    P.check_frozen()
    jobs = P.all_jobs()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_default_one, jobs))
    ref = {}
    d25 = json.loads((C.OUT / "dev25_h35sb" / "data.json").read_text())["images"]
    for im in d25:
        ref[(im["set"], im["stem"])] = im["cells"]["h29_h35sb"]
    gv = json.loads((C.OUT / "glossy_h35var" / "data.json").read_text())["cells"]["H29 + H35-SB surface bound"]
    rows, checks = [], dict(images=0, sm_base_equal=0, stored_masks_compared=0, stored_masks_equal=0, cells_compared=0,
                            cell_mismatches=0, hit_compared=0, hit_mismatches=0, images_without_stored_cells=[])
    for setname, stem, chk, cells in res:
        checks["images"] += 1
        checks["sm_base_equal"] += all(chk["sm_base_equal"])
        if "stored_masks_equal" in chk:
            checks["stored_masks_compared"] += 1
            checks["stored_masks_equal"] += all(chk["stored_masks_equal"])
        r_ = ref.get((setname, stem))
        if r_ is None and setname == "glossy":
            r_ = {t: gv[t] for t in cells if t in gv}
        if not r_:
            checks["images_without_stored_cells"].append(setname)
        for t, c in cells.items():
            if r_ and t in r_:
                checks["cells_compared"] += 1
                checks["cell_mismatches"] += any(c[k] != r_[t][k] for k in ("wrel", "wrel_long", "harm") ) or \
                    any(abs(c[k] - r_[t][k]) > 1e-6 for k in ("relax", "relax_long"))
                if "hit" in r_[t]:
                    checks["hit_compared"] += 1
                    checks["hit_mismatches"] += c["hit"] != r_[t]["hit"]
        br = {r["t"]: r for r in base_rows(setname, stem)}
        for t, c in cells.items():
            rows.append(dict(br[t], def_wrel=int(c["wrel"]), def_wrel_long=int(c["wrel_long"]), def_harm=int(c["harm"]),
                             def_relax=c["relax"], def_relax_long=c["relax_long"], def_hit=int(c["hit"])))
    checks["images_without_stored_cells"] = dict(sorted({s: checks["images_without_stored_cells"].count(s) for s in set(checks["images_without_stored_cells"])}.items()))
    merge_pairs_csv(rows)
    (P.OUT / "p0_default_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))


# ---------------------------------------------------------------- isdcal
def _cal_one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import study1c as S1C
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(cfg["det"] / f"{stem}.npz")
    mat = det["material"].astype(bool)
    sm = det["illum"].astype(bool)
    # ---- copied from study1c._one (context construction, unchanged), lines "L2 = ..." to "ctx = ..."
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    theta = np.arctan2(gy, gx)
    gmag = np.hypot(gy, gx) + 1e-12
    ny, nx = gy / gmag, gx / gmag
    rr, cc = np.nonzero(raw)
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny[rr, cc], cc + sgn * d * nx[rr, cc]], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    sidev = np.full((H, Wd, 3), np.nan)
    sidev[rr, cc] = side[1] - side[-1]
    step = np.full((H, Wd), np.nan)
    step[rr, cc] = np.abs(((side[1] - side[-1]) * isd[rr, cc]).sum(1))
    con = np.abs(ndi.map_coordinates(L2, [rr + 3 * ny[rr, cc], cc + 3 * nx[rr, cc]], order=1, mode="nearest") -
                 ndi.map_coordinates(L2, [rr - 3 * ny[rr, cc], cc - 3 * nx[rr, cc]], order=1, mode="nearest"))
    strong = np.zeros((H, Wd), bool)
    strong[rr[con >= np.log(1.25)], cc[con >= np.log(1.25)]] = True
    junc = np.zeros((H, Wd), bool)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            sh_s = np.zeros((H, Wd), bool)
            sh_t = np.zeros((H, Wd))
            ys, yd = slice(max(dr, 0), H + min(dr, 0)), slice(max(-dr, 0), H + min(-dr, 0))
            xs, xd = slice(max(dc, 0), Wd + min(dc, 0)), slice(max(-dc, 0), Wd + min(-dc, 0))
            sh_s[yd, xd] = strong[ys, xs]
            sh_t[yd, xd] = theta[ys, xs]
            junc |= raw & sh_s & (S1C.angdiff(sh_t, theta) >= np.radians(30))
    ctx = dict(raw=raw, mat=mat, matd=C.dist_to(mat), step=step, theta=theta, strong=strong, sidev=sidev, isd=isd,
               lab_cache={}, junc=junc, cont_cache={})
    # ---- end of copied lines
    lab, _ = ndi.label(sm, structure=np.ones((3, 3)))
    ctx["lab_cache"][id(sm)] = lab
    szs = np.bincount(lab.ravel())
    ids = [int(k) for k in np.flatnonzero(szs >= 16) if k > 0]
    feats, _ = S1C.contour_features(sm, ids, ctx)
    return f"{setname}|{stem}", dict(arms=dict(SM=dict(feats={str(k): v for k, v in feats.items()})))


def cmd_isdcal(a):
    import study1d as S1D
    jobs = P.all_jobs()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        Z = dict(ex.map(_cal_one, jobs))
    best = json.loads((C.OUT / "study1d" / "best.json").read_text())["cal"]
    Z25 = {k: v for k, v in Z.items() if k.split("|")[0] in ("dev", "heldout")}
    cal25, pooled25 = S1D.calibrate(Z25)
    par = dict(compared=0, equal=0, max_abs_diff_rad=0.0, n_equal=0, src_equal=0)
    for k, c in cal25.items():
        b = best[k]
        par["compared"] += 1
        par["n_equal"] += c["n"] == b["n"]
        par["src_equal"] += c["src"] == b["src"]
        d = max(abs(c[x] - b[x]) for x in ("b1", "b2", "q68", "sigma"))
        par["max_abs_diff_rad"] = max(par["max_abs_diff_rad"], d)
        par["equal"] += d < 1e-9 and c["n"] == b["n"]
    cal, pooled = S1D.calibrate(Z)
    out = dict(parity_25_vs_study1d=par, pooled_46=pooled, pooled_25=pooled25,
               images={k: {x: c[x] for x in ("n", "b1", "b2", "q68", "sigma", "src")} for k, c in cal.items()})
    ISDCAL.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(parity=par, pooled_46_deg=np.degrees(pooled["sigma"]), pooled_25_deg=np.degrees(pooled25["sigma"])), indent=1))


# ---------------------------------------------------------------- delta
def _delta_one(job):
    cv2.setNumThreads(1)
    import defs as DF
    import importance as IM
    setname, stem, eps = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64)
    Ls = IM.smooth(IM.lum(img), P.SIGMA)
    Lc = DF.channel_logs(img, P.SIGMA)
    img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), P.SIGMA)
    noise = C.estimate_noise_robust(img)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    rows = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        v = DF.pair_vector(q, Ls, Lc, isd, img_s, noise, eps, P.SIGMA)
        v["w4_minus_abs_s4"] = D[t]["w4"] - abs(v["s4"])
        rows.append(dict(set=setname, image=stem, t=t, eps_img=eps, **v))
    return setname, stem, noise, rows


def cmd_delta(a):
    cal = json.loads(ISDCAL.read_text())["images"]
    jobs = [(s, st, cal[f"{s}|{st}"]["sigma"]) for s, st in P.all_jobs()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_delta_one, jobs))
    rows = [r for _, _, _, rr in res for r in rr]
    merge_pairs_csv(rows)
    noise = {f"{s}|{st}": n for s, st, n, _ in res}
    (P.OUT / "noise_params.json").write_text(json.dumps(noise, indent=1))
    md = max(abs(r["mean_delta_minus_s4"]) for r in rows)
    mw = max(abs(r["w4_minus_abs_s4"]) for r in rows)
    print(json.dumps(dict(pairs=len(rows), max_abs_mean_delta_minus_s4=md, max_abs_w4_minus_abs_s4=mw), indent=1))


# ---------------------------------------------------------------- report (aggregates only)
def wrate(R, flag, wkey="w4"):
    w = np.array([float(r[wkey]) for r in R])
    x = np.array([float(r[flag]) for r in R])
    return float((w * x).sum() / w.sum()) if len(R) else float("nan"), float(x.mean()) if len(R) else float("nan")


def cmd_report(a):
    R = list(read_pairs_csv().values())
    scopes = {"dev": lambda r: r["set"] == "dev", "the 15": lambda r: r["set"] == "heldout",
              "glossy dev 12": lambda r: r["set"] == "glossy", "glossy confirm 9": lambda r: r["set"] == "glossy_confirm",
              "non-glossy 25": lambda r: r["glossy"] == "0", "glossy 21": lambda r: r["glossy"] == "1", "all 46": lambda r: True}
    out = {}
    for nm, f in scopes.items():
        S = [r for r in R if f(r)]
        ib = [r for r in S if r["type"] in ("i", "b")]
        m = [r for r in S if r["type"] == "m"]
        out[nm] = dict(images=len({r["image"] for r in S}), n_i=sum(r["type"] == "i" for r in S), n_b=sum(r["type"] == "b" for r in S),
                       n_m=len(m), n_m_lightness=sum(r["m_stratum"] == "lightness" for r in m),
                       n_m_chromatic=sum(r["m_stratum"] == "chromatic" for r in m), n_m_nan=sum(r["m_stratum"] == "nan" for r in m),
                       recall_weight_form=wrate(ib, "def_wrel"), conf_long_weight_form=wrate(m, "def_wrel_long"),
                       recall_centre=wrate(ib, "def_hit"), conf_centre=wrate(m, "def_hit"),
                       relax_ib_continuous=wrate(ib, "def_relax"), relax_m_long_continuous=wrate(m, "def_relax_long"))
    (P.OUT / "p0_summary.json").write_text(json.dumps(out, indent=1))
    print("rates as (|s(4)|-weighted, unweighted)")
    print(json.dumps(out, indent=1))
    # noise and eps per image (all pairs of the image together; no label split)
    cal = json.loads(ISDCAL.read_text())["images"]
    by = defaultdict(list)
    for r in R:
        by[(r["set"], r["image"])].append(r)
    noise = {}
    for (s, im), rs in by.items():
        sl = np.array([float(r["sigma_log"]) for r in rs])
        dp = np.array([float(r["dperp"]) for r in rs])
        c = cal[f"{s}|{im}"]
        noise[f"{s}|{im}"] = dict(n_pairs=len(rs), sigma_log_p5_p50_p95=np.percentile(sl, [5, 50, 95]).tolist(),
                                 dperp_median=float(np.median(dp)), median_dperp_over_sigma=float(np.median(dp / sl)),
                                 eps_deg=float(np.degrees(c["sigma"])), eps_src=c["src"], n_cal_contours=c["n"])
    sl = np.array([float(r["sigma_log"]) for r in R])
    dp = np.array([float(r["dperp"]) for r in R])
    pooled = dict(sigma_log_p5_p50_p95_p99=np.percentile(sl, [5, 50, 95, 99]).tolist(), dperp_p5_p50_p95=np.percentile(dp, [5, 50, 95]).tolist(),
                  share_dperp_below_3_sigma=float(np.mean(dp < 3 * sl)))
    (P.OUT / "p0_noise.json").write_text(json.dumps(dict(pooled=pooled, images=noise), indent=1))
    print(json.dumps(pooled, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("default", "isdcal", "delta"):
        s = sub.add_parser(c)
        s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(default=cmd_default, isdcal=cmd_isdcal, delta=cmd_delta, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
