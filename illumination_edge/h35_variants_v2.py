#!/usr/bin/env python3
"""H35-SB variants v2 (walkthrough/study2/NEXT_PLAN.md sections 2-3; descriptive; no variant is adopted or frozen).

    illumination_edge/run.sh h35_variants_v2.py real   [--workers 6]   # 21 annotated glossy + 084 + 5 B images -> outputs/h35_variants_v2/real/
    illumination_edge/run.sh h35_variants_v2.py synth  [--workers 6]   # synthetic glossy v2 + v1 sets -> outputs/h35_variants_v2/synth/
    illumination_edge/run.sh h35_variants_v2.py report                 # -> walkthrough/study2/h35_variants_v2.md (+ crop pages)

Arms (each one change on frozen H35-SB; constants as NEXT_PLAN.md, fixed before any S was inspected):
  base     H29 (real: also SM as a secondary base)
  sb       frozen H35-SB (replica asserted equal to glossy_h35sb.release_sb)
  cap      dielectric plausibility cap: S_max = min(SB bound, F_MAX * L_env), F_MAX = 0.2; L_env = the image's 99.5th
           percentile of mean-channel brightness over non-clipped (all channels in (0, 65000)), non-sky pixels
  ratio    descriptive only: S_max = min(SB bound, K_RATIO * median lit-side mean-channel brightness of the surface's
           candidates), K_RATIO = 1
  clean    clean-surface bound: candidates whose darker side's in-plane log chroma is nearest to another surface's lit
           chroma cluster of the same geom region (or > 0.05 from all) are excluded from the 5th-percentile bound; with
           < 10 remaining the frozen SB bound is kept (fallback surfaces counted)
  illum    illuminant-line S: S = s c(beta), c(beta) = norm((1 - beta) d + beta a), d / a = exp(+-k u_s / 2) (mean 1),
           beta in {0, .25, .5, .75, 1}, u_s = the surface's median ISD, k = the image's calibrated shadow step (Study 2
           calibrate_image's k); s on 40 steps up to min_c(bound_c / c_c) with the per-channel SB bound
All arms keep H35-SB's release tests (S > 0, D(S) < 2, direction cosine >= 0.5) and its min-length rule.
"""

import argparse
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "h35_variants_v2"
DOC = HERE / "walkthrough" / "study2"
F_MAX, K_RATIO, CLEAN_R, CLEAN_MIN, BETAS = 0.2, 1.0, 0.05, 10, (0.0, 0.25, 0.5, 0.75, 1.0)
ARMS = ("sb", "cap", "ratio", "clean", "illum")
NEAR_PX = 6


# ---------------------------------------------------------------- the variants
def L_env(img, sky):
    I = img.astype(np.float64)
    ok = np.all((I > 0) & (I < 65000), -1)
    if sky is not None:
        ok &= ~sky.astype(bool)
    return float(np.percentile(I[ok].mean(-1), 99.5))


def calib_k(img, isd, raw, mat_sm):
    """Study 2 calibrate_image's k (median along-ISD step of the continuation contours; fallbacks as there)."""
    import study1c as S1C
    import study1d as S1D
    import study1e as S1E
    sm = raw & ~(C.dist_to(mat_sm) <= 2)
    ctx = S1E.build_ctx(img, isd, raw, mat_sm)
    lab = ndi.label(sm, structure=np.ones((3, 3)))[0]
    ctx["lab_cache"] = {id(sm): lab}
    ids = [int(k) for k in np.flatnonzero(np.bincount(lab.ravel()) >= 16) if k > 0]
    feats, _ = S1C.contour_features(sm, ids, ctx)
    allk = []
    for k, f in feats.items():
        if f and f["n"] >= 16 and (f["cM"] or f["cR"]):
            an = S1D.angles(f)
            if an and f["dpar"] is not None:
                allk.append(f["dpar"])
    if allk:
        return float(np.median(allk)), "contours"
    st = ctx["step"][sm]
    return (float(np.nanmedian(st)), "step") if np.isfinite(st).any() else (2.5, "default")


def prep(img, isd, raw, mat, regions):
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = mat & (C.dist_to(raw) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, reg = WH.surfaces(P, regions, rr, cc)
    la, lb = np.log(P["A"]).mean(1), np.log(P["B"]).mean(1)
    P["lit"] = np.where((la >= lb)[:, None], P["A"], P["B"])
    P["drk"] = np.where((la >= lb)[:, None], P["B"], P["A"])
    return rr, cc, P, surf, reg


def release(P, surf, reg, arm, Le, k_img):
    import walkthrough_h35 as WH
    n = len(surf)
    rel = np.zeros(n, bool)
    Spx = np.zeros((n, 3))
    smaxs = np.zeros(n)
    info = dict(fallback=0, surfaces=0)
    if not n:
        return rel, Spx, smaxs, info
    if arm == "clean":
        lch_lit = P["perp"](np.log(P["lit"]))
        lch_drk = P["perp"](np.log(P["drk"]))
        cent = {int(s): lch_lit[surf == s].mean(0) for s in np.unique(surf)}
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        info["surfaces"] += 1
        pm = P["pmax"][idx]
        sb = float(np.percentile(pm.min(1), 5.0))
        if arm == "illum":
            u = np.median(P["u"][idx], 0)
            u /= max(np.linalg.norm(u), 1e-12)
            d, a = np.exp(k_img * u / 2), np.exp(-k_img * u / 2)
            d, a = d / d.mean(), a / a.mean()
            Cs = [((1 - b) * d + b * a) / ((1 - b) * d + b * a).mean() for b in BETAS]
            bc = np.percentile(pm, 5.0, axis=0)
            cand = np.concatenate([np.outer(max(float(np.min(bc / c)), 0) * np.arange(WH.NS) / WH.NS, c) for c in Cs])
            smax = float(max(np.min(bc / Cs[0]), 0))
        else:
            if arm == "sb":
                smax = sb
            elif arm == "cap":
                smax = min(sb, F_MAX * Le)
            elif arm == "ratio":
                smax = min(sb, K_RATIO * float(np.median(P["lit"][idx].mean(1))))
            elif arm == "clean":
                g = reg[idx[0]]
                same = [int(t) for t in np.unique(surf[reg == g])]
                M = np.array([cent[t] for t in same])
                dd = np.linalg.norm(lch_drk[idx][:, None, :] - M[None], axis=2)
                j = dd.argmin(1)
                boundary = (np.array(same)[j] != int(s_)) | (dd.min(1) > CLEAN_R)
                keep = ~boundary
                if keep.sum() >= CLEAN_MIN:
                    smax = float(np.percentile(pm[keep].min(1), 5.0))
                else:
                    smax = sb
                    info["fallback"] += 1
            cand = np.repeat((max(smax, 0) * np.arange(WH.NS) / WH.NS)[:, None], 3, 1)
        Sv = np.broadcast_to(cand[None], (len(idx), len(cand), 3))
        D = WH.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        Svec, Dk = cand[k], D[:, k]
        ok = (Svec.max() > 0) & (Dk < WH.TAU)
        if Svec.max() > 0:
            ok &= WH._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= WH.COS
        rel[idx] = ok
        Spx[idx] = Svec
        smaxs[idx] = smax
    return rel, Spx, smaxs, info


def run_arms(img, isd, raw, mat, regions, Le, k_img):
    """{arm: (illum, material, Spx image, info)} plus the base."""
    import glossy_h35sb as GH
    import walkthrough_h35 as WH
    rr, cc, P, surf, reg = prep(img, isd, raw, mat, regions)
    H, W = raw.shape
    out = {"base": (raw & ~(C.dist_to(mat) <= 2), mat, None, {})}
    for arm in ARMS:
        rel, Spx, smaxs, info = release(P, surf, reg, arm, Le, k_img)
        if arm == "sb":
            assert np.array_equal(rel, GH.release_sb(P, surf)), "sb replica differs from the frozen release"
        m = WH.released_material(mat, rr, cc, rel)
        Simg = np.zeros((H, W), np.float32)
        Simg[rr[rel], cc[rel]] = Spx[rel].mean(1)
        info["released_px"] = int((mat & ~m).sum())
        out[arm] = (raw & ~(C.dist_to(m) <= 2), m, Simg, info)
    return out, (rr, cc, P, surf, reg)


# ---------------------------------------------------------------- real images
def real_sets():
    import glossy_confirm_score as GCS
    import walkthrough as W
    jobs = []
    for setname, stems in (("glossy", None), ("glossy_confirm", None), ("dev", ["taiwei_cui_084"])):
        cfg = W.set_config(setname)
        for s in (stems or cfg["stems"]):
            jobs.append(dict(set=setname, stem=s, img=str(cfg["img"][s]), isd=str(cfg["isd"][s]), raw=str(Path(cfg["raw"]) / f"{s}.npz"),
                             det=str(Path(cfg["det"]) / f"{s}.npz"), geom=str(cfg["geom"])))
    for s in GCS.B_STEMS:
        jobs.append(dict(set="B", stem=s, img=str(GCS.GLOSSY / f"{s}.tif"), isd=str(GCS.ISD / f"{s}_isd.tiff"), raw=str(GCS.DET / "step_raw" / f"{s}.npz"),
                         det=str(GCS.DET / "step_minus_material" / f"{s}.npz"), geom=str(GCS.GEOM)))
    return jobs


def _real_one(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import candidates as CA
    import candidates_v2 as CV
    import make_benchmark as MB
    import m_confusion as MC
    import walkthrough as W
    s = job["stem"]
    img = C.load_rgb(job["img"])
    isd = cv2.imread(job["isd"], cv2.IMREAD_UNCHANGED)
    raw = np.load(job["raw"])["illum"].astype(bool)
    det = np.load(job["det"])
    H, Wd = raw.shape
    gw = np.load(Path(job["geom"]) / f"{s}.npz")["w"].astype(np.float32)
    sky = CA.load_geom(job["geom"], s, (H, Wd))[1]
    regions = MB.geom_regions(gw)
    mat29, mat0 = CV.material_h29(img, isd)
    base_ok = bool(np.array_equal(mat0, det["material"].astype(bool)))
    Le = L_env(img, sky)
    k_img, k_src = calib_k(img, isd, raw, det["material"].astype(bool))
    res = {}
    for bname, mat in (("h29", mat29), ("sm", mat0)):
        arms, _ = run_arms(img, isd, raw, mat, regions, Le, k_img)
        res[bname] = arms
    out = dict(set=job["set"], stem=s, base_ok=base_ok, L_env=Le, k=k_img, k_src=k_src,
               info={b: {a: v[3] for a, v in arms.items() if a != "base"} for b, arms in res.items()})
    (OUT / "real" / "masks").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "real" / "masks" / f"{s}.npz", **{f"mat_{b}_{a}": v[1] for b, arms in res.items() for a, v in arms.items()},
                        **{f"S_{b}_{a}": v[2] for b, arms in res.items() for a, v in arms.items() if v[2] is not None})
    if job["set"] != "B":
        desc = {str(r["t"]): r for r in json.loads((W.OUT / f"desc_{job['set']}.json").read_text())["recs"] if r["image"] == s}
        cfg = W.set_config(job["set"])
        pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
        sky_drop = []
        for t, q in pairs.items():
            if sky is None:
                break
            for e in ("a", "b"):
                h = int(float(q[f"half_{e}"]))
                r_, c_ = int(float(q[f"{e}_row"])), int(float(q[f"{e}_col"]))
                if sky[max(r_ - h, 0):r_ + h + 1, max(c_ - h, 0):c_ + h + 1].any():
                    sky_drop.append(t)
                    break
        cells, near = {}, {}
        for b, arms in res.items():
            for a, (il, m, Simg, _) in arms.items():
                cells[f"{b}_{a}"] = AB.cells_of(il, desc, pairs, gw)[0]
                if a != "base":
                    relm = arms["base"][1] & ~m
                    nr = {}
                    for t, q in pairs.items():
                        pts = MC.seg_hits(q, relm, tol=NEAR_PX)
                        if len(pts):
                            Sv = Simg[pts[:, 0], pts[:, 1]] if Simg is not None else np.zeros(len(pts))
                            nr[t] = [int(len(pts)), float(np.median(Sv)) if len(Sv) else 0.0]
                    near[f"{b}_{a}"] = nr
        out.update(cells=cells, near=near, sky_drop=sky_drop)
    return out


def cmd_real(a):
    (OUT / "real").mkdir(parents=True, exist_ok=True)
    jobs = real_sets()
    out = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for r in ex.map(_real_one, jobs):
            print(r["set"], r["stem"], "SM base = frozen detector:", r["base_ok"], "L_env", round(r["L_env"]), "k", round(r["k"], 3), r["k_src"],
                  {a_: v["released_px"] for a_, v in r["info"]["h29"].items()}, "clean fallback", r["info"]["h29"]["clean"]["fallback"], flush=True)
            out.append(r)
    (OUT / "real" / "data.json").write_text(json.dumps(out, default=float))


# ---------------------------------------------------------------- synthetic
def synth_items():
    import major_edges as MJ
    import synth_glossy_v2 as SG
    SG.spec()
    items = []
    for case in ("G1", "G2", "G3", "G4", "G5", "G6", "G7"):
        with open(SG.OUT / case / "manifest.csv") as f:
            for r in csv.DictReader(f):
                if r["regions"] == "[]":
                    continue                # no glossy region (the image equals its base); excluded, as the v1 glossy set
                items.append(dict(case=case, name=r["id"], img=str(SG.OUT / case / "images" / f"{r['id']}.tif"), isd=r["isd"],
                                  step=str(SG.OUT / case / "step" / f"{r['id']}.npz"), mat=str(SG.OUT / case / "material" / f"{r['id']}.npz"),
                                  stem=r["stem"], gt=r["gt"], w=r["w"], base=r["base"], aux=str(SG.OUT / case / "aux")))
    for n, p, isd, st, mt, ex in MJ.set_items("glossy"):
        if not ex["is_orig"]:
            items.append(dict(case="v1_glossy", name=n, img=str(p), isd=str(isd), step=str(st), mat=str(mt), stem=ex["stem"], gt=ex["gt"], w=ex["w"], base=ex["base"], aux=""))
    GL2 = C.OUT / "major" / "glossy_lightonly"
    with open(GL2 / "manifest.csv") as f:
        for r in csv.DictReader(f):
            items.append(dict(case="v1_glossy_lightonly", name=r["id"], img=str(GL2 / "images" / f"{r['id']}.tif"), isd=r["isd"],
                              step=str(GL2 / "step" / f"{r['id']}.npz"), mat=str(GL2 / "material" / f"{r['id']}.npz"), stem=r["stem"], gt="", w="",
                              base=r["src_id"], aux=""))
    return items


def _synth_one(it):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import major_edges as MJ
    import make_benchmark as MB
    img = C.load_rgb(it["img"])
    isd = cv2.imread(it["isd"], cv2.IMREAD_UNCHANGED)
    raw, _ = MJ.step_load(it["step"])
    matsm = np.load(it["mat"])["edges"].astype(bool)
    H, W = raw.shape
    w, sky = C.load_geom(it["stem"], (H, W))
    regions = MB.geom_regions(w)
    Le = L_env(img, sky)
    k_img, _ = calib_k(img, isd, raw, matsm)
    mat29, _ = CV.material_h29(img, isd)
    arms, (rr, cc, P, surf, reg) = run_arms(img, isd, raw, mat29, regions, Le, k_img)
    # GT weights
    case = it["case"]
    if case in ("G7", "v1_glossy_lightonly"):
        items = {n: (p, ex) for n, p, _, _, _, ex in MJ.set_items("lightness")}
        p, ex = items[it["base"]]
        d = MJ.gt_weights("lightness", it["base"], C.load_rgb(p), isd, dict(gt=ex["gt"], src=ex["src"]))
        tol = d["gt_tp"].astype(np.float64)
    else:
        d = MJ.gt_weights("v2", it["name"], img, isd, dict(gt=it["gt"] if Path(it["gt"]).is_absolute() else str(C.OUT / "benchmark_v2" / it["gt"]), w=float(it["w"])))
        tol = float(d["gt_t"])
    r_, c_ = d["gt_r"].astype(int), d["gt_c"].astype(int)
    wt = np.abs(d["gt_s4"].astype(np.float64))
    res = {}
    for a, (il, m, _, info) in arms.items():
        hit = C.dist_to(il)[r_, c_] <= tol
        res[a] = dict(whit=float((wt * hit).sum()), wsum=float(wt.sum()), released_px=int(info.get("released_px", 0)), fallback=int(info.get("fallback", 0)))
    if it["aux"]:
        gm = np.load(Path(it["aux"]) / f"{it['name']}_regions.npz")["glossy"].astype(bool)
        for a, (il, m, _, _) in arms.items():
            res[a].update(region_mat=int((m & gm).sum()), region_released=int((arms["base"][1] & ~m & gm).sum()),
                          region_illum=int((il & gm).sum()))
        res["base"]["region_mat_base"] = int((arms["base"][1] & gm).sum())
        if case == "G4":
            band = np.load(Path(it["aux"]) / f"{it['name']}_band.npz")["band"].astype(bool)
            near_band = C.dist_to(band) <= 1
            on = near_band[rr, cc]
            ing = gm[rr, cc]
            pmin = P["pmax"].min(1)
            for a in ("sb", "clean"):
                tot = onb = 0
                rel_a, _, smaxs, _ = release(P, surf, reg, a, Le, k_img)
                for s_ in np.unique(surf[ing]) if ing.any() else []:
                    idx = np.flatnonzero(surf == s_)
                    bs = idx[pmin[idx] <= np.percentile(pmin[idx], 5.0)] if a == "sb" else idx[pmin[idx] <= smaxs[idx[0]] + 1e-9]
                    tot += len(bs)
                    onb += int(on[bs].sum())
                res[a].update(bound_px=tot, bound_on_band=onb)
    return dict(case=case, name=it["name"], L_env=Le, k=k_img, res=res)


def cmd_synth(a):
    (OUT / "synth").mkdir(parents=True, exist_ok=True)
    items = synth_items()
    out = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, r in enumerate(ex.map(_synth_one, items, chunksize=2)):
            out.append(r)
            if k % 25 == 0:
                print(k, r["case"], r["name"], flush=True)
    (OUT / "synth" / "data.json").write_text(json.dumps(out, default=float))
    print("synthetic images:", len(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("real", "synth"):
        sub.add_parser(n).add_argument("--workers", type=int, default=6)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "report":
        import h35_variants_v2_report as R
        R.report()
    else:
        {"real": cmd_real, "synth": cmd_synth}[a.cmd](a)


if __name__ == "__main__":
    main()
