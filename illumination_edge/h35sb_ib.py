#!/usr/bin/env python3
"""H35-SB-IB, the interior surface bound: one descriptive run (definition and decision rule committed before any run,
a77c734; NEXT_PLAN.md "H35-SB-IB"). Nothing is adopted or frozen.

    illumination_edge/run.sh h35sb_ib.py real   [--workers 4]   # 21 annotated glossy + 084 + 5 B images -> outputs/h35sb_ib/real/
    illumination_edge/run.sh h35sb_ib.py synth  [--workers 6]   # synthetic glossy v2 (context; G1 bound sanity) -> outputs/h35sb_ib/synth/
    illumination_edge/run.sh h35sb_ib.py report                 # -> walkthrough/study2/h35sb_ib.md + outputs/h35sb_ib/{cards,metal_new}/index.html

H35-SB-IB = frozen H35-SB on H29 with one change, the bound (constants fixed in NEXT_PLAN.md):
  c(x) = P_u(l - mean_ch l), l = log(max(B5, 1)), B5 = 5 x 5 box means, valid = fully valid 5 x 5 window; u = unit ISD
  seed = walkthrough_h35.surfaces' seed candidate (replicated, asserted); lit point = seed + 3 px (then 2, 1) along the
  unit gradient of log mean-channel B5 toward brighter, inside the same geom region and valid
  region = 8-connected component at the lit point of {same geom region, valid, |c - c(lit)| <= 0.05}
  eroded = region pixels farther than 5.5 px from the region's complement (image border counts as complement)
  bound = 5th percentile over the eroded region of 0.95 x min_ch B5; < 100 eroded pixels -> frozen H35-SB bound (fallback)
"""

import argparse
import base64
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import h35_variants_v2 as V

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "h35sb_ib"
DOC = HERE / "walkthrough" / "study2"
R_INV, ERODE, MIN_PX, STEPS, PCT, MARGIN = 0.05, 5.5, 100, (3, 2, 1), 5.0, 0.95


def surfaces_with_seeds(P, regions, rr, cc):
    """walkthrough_h35.surfaces, replicated to also return each surface's seed candidate index."""
    import walkthrough_h35 as WH
    reg = regions[rr, cc]
    la, lb = np.log(P["A"]).mean(1), np.log(P["B"]).mean(1)
    lit = np.log(np.where((la >= lb)[:, None], P["A"], P["B"]))
    lch = P["perp"](lit)
    surf = np.full(len(rr), -1, np.int64)
    seeds = {}
    sid = 0
    for g in np.unique(reg):
        rem = np.flatnonzero(reg == g)
        while len(rem):
            c0 = np.median(lch[rem], 0)
            seed = rem[np.argmin(np.linalg.norm(lch[rem] - c0, axis=1))]
            ctr = lch[seed]
            for _ in range(2):
                mem = rem[np.linalg.norm(lch[rem] - ctr, axis=1) <= WH.CHROMA_R]
                ctr = lch[mem].mean(0)
            mem = rem[np.linalg.norm(lch[rem] - ctr, axis=1) <= WH.CHROMA_R]
            if not len(mem):
                mem = np.array([seed])
            surf[mem] = sid
            seeds[sid] = int(seed)
            sid += 1
            rem = np.setdiff1d(rem, mem)
    return surf, reg, seeds


def ib_bounds(img, isd, regions, rr, cc, reg, seeds):
    """Per surface id: (bound or None = fallback, info)."""
    I = img.astype(np.float32)
    valid = np.all((I > 0) & (I < 65000), -1).astype(np.float32)
    v5 = cv2.blur(valid, (5, 5)) >= 0.999
    B5 = np.stack([cv2.blur(I[..., c], (5, 5)) for c in range(3)], -1).astype(np.float64)
    l = np.log(np.maximum(B5, 1.0))
    lm = l - l.mean(-1, keepdims=True)
    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    cimg = lm - (lm * u).sum(-1, keepdims=True) * u
    L5 = np.log(np.maximum(B5.mean(-1), 1.0))
    gy, gx = np.gradient(L5)
    low = MARGIN * B5.min(-1)
    H, W = regions.shape
    boxes = {}
    for g in np.unique(reg):
        ys, xs = np.nonzero(regions == g)
        boxes[int(g)] = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    out = {}
    for sid, i in seeds.items():
        g = int(reg[i])
        r0, c0 = int(rr[i]), int(cc[i])
        n = np.hypot(gy[r0, c0], gx[r0, c0])
        pt = None
        if n > 0:
            for st in STEPS:
                pr, pc = int(round(r0 + st * gy[r0, c0] / n)), int(round(c0 + st * gx[r0, c0] / n))
                if 0 <= pr < H and 0 <= pc < W and v5[pr, pc] and regions[pr, pc] == g:
                    pt = (pr, pc)
                    break
        if pt is None:
            out[sid] = (None, "no lit point")
            continue
        y0, y1, x0, x1 = boxes[g]
        sub = (regions[y0:y1, x0:x1] == g) & v5[y0:y1, x0:x1] & (np.linalg.norm(cimg[y0:y1, x0:x1] - cimg[pt], axis=-1) <= R_INV)
        lab, _ = ndi.label(sub, structure=np.ones((3, 3)))
        k = lab[pt[0] - y0, pt[1] - x0]
        comp = lab == k
        d = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1]
        er = comp & (d > ERODE)
        if er.sum() < MIN_PX:
            out[sid] = (None, "eroded < 100 px")
            continue
        out[sid] = (float(np.percentile(low[y0:y1, x0:x1][er], PCT)), "ib")
    return out


def release_with(P, surf, bound_of):
    import walkthrough_h35 as WH
    rel = np.zeros(len(surf), bool)
    Spx = np.zeros(len(surf))
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        smax = bound_of[int(s_)]
        Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
        D = WH.D_of(P, idx, np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3)))
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        S, Dk = Sk[k], D[:, k]
        ok = (S > 0) & (Dk < WH.TAU)
        if S > 0:
            ok &= WH._cos_rows(P, idx, np.broadcast_to(np.full(3, S), (len(idx), 3))) >= WH.COS
        rel[idx] = ok
        Spx[idx] = S
    return rel, Spx


def run_image(img, isd, raw, mat, regions):
    import glossy_h35sb as GH
    import walkthrough_h35 as WH
    rr, cc, P, surf0, _ = V.prep(img, isd, raw, mat, regions)
    surf, reg, seeds = surfaces_with_seeds(P, regions, rr, cc)
    assert np.array_equal(surf, surf0), "surface replica differs"
    pmin = P["pmax"].min(1)
    sb = {int(s): float(np.percentile(pmin[surf == s], PCT)) for s in np.unique(surf)}
    ibb = ib_bounds(img, isd, regions, rr, cc, reg, seeds)
    ib = {s: (ibb[s][0] if ibb[s][0] is not None else sb[s]) for s in sb}
    rel_sb, S_sb = release_with(P, surf, sb)
    assert np.array_equal(rel_sb, GH.release_sb(P, surf)), "frozen H35-SB replica differs"
    rel_ib, S_ib = release_with(P, surf, ib)
    H, W = raw.shape
    res = {"base": (raw & ~(C.dist_to(mat) <= 2), mat, None)}
    for nm, rel, Spx in (("sb", rel_sb, S_sb), ("ib", rel_ib, S_ib)):
        m = WH.released_material(mat, rr, cc, rel)
        Simg = np.zeros((H, W), np.float32)
        Simg[rr[rel], cc[rel]] = Spx[rel]
        res[nm] = (raw & ~(C.dist_to(m) <= 2), m, Simg)
    reasons = {}
    for s, (b, why) in ibb.items():
        reasons[why] = reasons.get(why, 0) + 1
    ratio = [ib[s] / sb[s] for s in sb if ibb[s][0] is not None and sb[s] > 0]
    info = dict(surfaces=len(sb), fallback=sum(v for k, v in reasons.items() if k != "ib"), reasons=reasons,
                ib_over_sb_median=float(np.median(ratio)) if ratio else None, ib_higher=int(sum(x > 1 for x in ratio)), ib_lower=int(sum(x < 1 for x in ratio)))
    return res, info, (rr, cc, surf, sb, ib, ibb)


# ---------------------------------------------------------------- real images
def _real_one(job):
    cv2.setNumThreads(1)
    import armb2 as AB
    import candidates as CA
    import candidates_v2 as CV
    import glossy_confirm_score as GCS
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
    res, info, _ = run_image(img, isd, raw, mat29, regions)
    # bit-for-bit reproduction of frozen H35-SB
    chk = {}
    Zv = np.load(V.OUT / "real" / "masks" / f"{s}.npz")
    chk["variants_v2_masks"] = bool(np.array_equal(res["sb"][1], Zv["mat_h29_sb"].astype(bool)) and np.array_equal(res["base"][1], Zv["mat_h29_base"].astype(bool)))
    fa = GCS.RUN / "arms" / f"{s}.npz"
    if fa.exists():
        Zf = np.load(fa)
        chk["frozen_runner_arms"] = bool(np.array_equal(res["sb"][1], Zf["mat_h29_h35sb"].astype(bool)) and np.array_equal(res["sb"][0], Zf["il_h29_h35sb"].astype(bool)))
    chk["sm_base_equals_frozen_detector"] = bool(np.array_equal(mat0, det["material"].astype(bool)))
    (OUT / "real" / "masks").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "real" / "masks" / f"{s}.npz", **{f"mat_{a}": v[1] for a, v in res.items()}, **{f"il_{a}": v[0] for a, v in res.items()},
                        S_sb=res["sb"][2], S_ib=res["ib"][2])
    out = dict(set=job["set"], stem=s, check=chk, info=info, released={a: int((res["base"][1] & ~res[a][1]).sum()) for a in ("sb", "ib")})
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
        cells = {a: AB.cells_of(v[0], desc, pairs, gw)[0] for a, v in res.items()}
        near = {}
        for a in ("sb", "ib"):
            relm = res["base"][1] & ~res[a][1]
            nr = {}
            for t, q in pairs.items():
                pts = MC.seg_hits(q, relm, tol=V.NEAR_PX)
                if len(pts):
                    nr[t] = int(len(pts))
            near[a] = nr
        out.update(cells=cells, near=near, sky_drop=sky_drop)
    return out


def cmd_real(a):
    (OUT / "real").mkdir(parents=True, exist_ok=True)
    out = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for r in ex.map(_real_one, V.real_sets()):
            print(r["set"], r["stem"], r["check"], "released sb / ib:", r["released"]["sb"], r["released"]["ib"], "fallback", r["info"]["fallback"], "of", r["info"]["surfaces"], flush=True)
            out.append(r)
    (OUT / "real" / "data.json").write_text(json.dumps(out, default=float))


# ---------------------------------------------------------------- synthetic (context)
def _synth_one(it):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import major_edges as MJ
    import make_benchmark as MB
    img = C.load_rgb(it["img"])
    isd = cv2.imread(it["isd"], cv2.IMREAD_UNCHANGED)
    raw, _ = MJ.step_load(it["step"])
    H, W = raw.shape
    w, _ = C.load_geom(it["stem"], (H, W))
    regions = MB.geom_regions(w)
    mat29, _ = CV.material_h29(img, isd)
    res, info, (rr, cc, surf, sb, ib, ibb) = run_image(img, isd, raw, mat29, regions)
    case = it["case"]
    if case == "G7":
        items = {n: (p, ex) for n, p, _, _, _, ex in MJ.set_items("lightness")}
        p, ex = items[it["base"]]
        d = MJ.gt_weights("lightness", it["base"], C.load_rgb(p), isd, dict(gt=ex["gt"], src=ex["src"]))
        tol = d["gt_tp"].astype(np.float64)
    else:
        d = MJ.gt_weights("v2", it["name"], img, isd, dict(gt=it["gt"], w=float(it["w"])))
        tol = float(d["gt_t"])
    r_, c_ = d["gt_r"].astype(int), d["gt_c"].astype(int)
    wt = np.abs(d["gt_s4"].astype(np.float64))
    gm = np.load(Path(it["aux"]) / f"{it['name']}_regions.npz")["glossy"].astype(bool)
    out = {}
    for a, (il, m, _) in res.items():
        hit = C.dist_to(il)[r_, c_] <= tol
        out[a] = dict(whit=float((wt * hit).sum()), wsum=float(wt.sum()), region_released=int((res["base"][1] & ~m & gm).sum()), region_illum=int((il & gm).sum()))
    out["base"]["region_mat_base"] = int((res["base"][1] & gm).sum())
    g1 = []
    if case == "G1":
        man = {r["id"]: r for r in csv.DictReader(open(Path(it["aux"]).parent / "manifest.csv"))}[it["name"]]
        draws, Le = json.loads(man["draws"]), float(man["L_env_base"])
        reg = regions[rr, cc]
        for k, dd in draws.items():
            S = dd["F"] * Le
            for s_ in np.unique(surf[reg == int(k)]):
                if (surf == s_).sum() < 5:
                    continue
                g1.append((sb[int(s_)] / S, (ib[int(s_)] / S) if ibb[int(s_)][0] is not None else None))
    return dict(case=case, name=it["name"], res=out, info=info, g1=g1)


def cmd_synth(a):
    (OUT / "synth").mkdir(parents=True, exist_ok=True)
    items = [x for x in V.synth_items() if x["case"].startswith("G")]
    out = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, r in enumerate(ex.map(_synth_one, items, chunksize=2)):
            out.append(r)
            if k % 50 == 0:
                print(k, r["case"], r["name"], flush=True)
    (OUT / "synth" / "data.json").write_text(json.dumps(out, default=float))
    print("synthetic images:", len(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("real").add_argument("--workers", type=int, default=4)
    sub.add_parser("synth").add_argument("--workers", type=int, default=6)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "report":
        import h35sb_ib_report as R
        R.report()
    else:
        {"real": cmd_real, "synth": cmd_synth}[a.cmd](a)


if __name__ == "__main__":
    main()
