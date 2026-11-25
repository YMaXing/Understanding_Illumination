#!/usr/bin/env python3
"""Part E: orientation cue (DISCOVERY, NOT ADOPTION-ELIGIBLE; read-only, no detector change).

    illumination_edge/run.sh study1/disc_orient.py pairs [--workers 8]   # per pair -> outputs/study1/discovery/orient.csv
    illumination_edge/run.sh study1/disc_orient.py report                # -> partE.md, partE.json

All 46 images, frozen labels; populations, weights and bootstrap in study1/disc_eval.py. Definitions (mine unless
pre-listed by the owner; flagged in the report):

crossing X     a + te u (te = the s(4) edge location, pairs.csv); edge tangent = perpendicular to the gradient of
               L4 = importance.smooth(importance.lum(img), 4) at X (bilinear)
phi            smallest folded angle (0-90 deg) between the tangent and any structural direction at X
M1 (owner)     vanishing directions. LSD (OpenCV, refine standard) on log luma scaled to 8 bit (1st-99th percentile);
               segments >= 20 px. Greedy RANSAC (3000 hypotheses per round, pairs sampled by length, seed 0): a segment
               is consistent with a VP v (homogeneous, image normalised by max(H, W) about the centre) when the angle
               between its direction and the direction from its midpoint to v is <= 2 deg. The best hypothesis is refined
               by length-weighted SVD on its inlier lines and kept if it has >= 10 inliers and >= 5% of the total segment
               length; inliers are removed; up to 3 VPs. Structural directions at X = the direction from X toward each
               VP (finite or at infinity). Coverage = the image has >= 1 VP.
M2 (owner)     local orientation-histogram peaks within 64 px of X of
               - geom_v1_1 depth / normal edges: depth_edge_mask | fold_strength > 0 (network resolution, stored frame,
                 mapped to full resolution; each network pixel weighs the scale factor ~2 px), and
               - high-confidence material edges: the working default's material mask AND fine D >= 8 (fine pass of
                 material_edges.boundary_strength, radius 4, alpha 0.06, guard 1.5, as the detector).
               Pixel orientation from the structure tensor of the edge mask (sigma 1 / 2 px). Self-exclusion: within the
               64-px crop, any 8-connected edge component that comes within 4 px of X is dropped (the candidate's own
               structure). Histogram: 36 bins of 5 deg, circular [1 2 1]/4 smoothing; peaks = circular local maxima with
               smoothed mass >= 12 px and >= 0.2 x the maximum; direction = doubled-angle mean within +-7.5 deg of the
               peak bin. Coverage = >= 1 peak.
"""

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import s1common as S

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))
import common as C  # noqa: E402
import dpcommon as P  # noqa: E402

OUT = S.OUT / "discovery"
RAD, SELF_PX = 64.0, 4.0


def fold(a, b):
    return np.abs(((np.asarray(a) - b + 90.0) % 180.0) - 90.0)


def tensor_tangent(mask, s1=1.0, s2=2.0):
    m = ndi.gaussian_filter(mask.astype(np.float64), s1)
    gy, gx = np.gradient(m)
    jxx, jyy, jxy = (ndi.gaussian_filter(v, s2) for v in (gx * gx, gy * gy, gx * gy))
    nrm = 0.5 * np.arctan2(2 * jxy, jxx - jyy)        # dominant gradient direction (x, y)
    return nrm + np.pi / 2                             # tangent angle, radians, in (x = col, y = row)


def vanishing_points(segs, H, W, rng):
    if len(segs) < 10:
        return [], dict(n_seg=len(segs))
    sc, cx, cy = float(max(H, W)), W / 2.0, H / 2.0
    p1 = np.c_[(segs[:, 0] - cx) / sc, (segs[:, 1] - cy) / sc, np.ones(len(segs))]
    p2 = np.c_[(segs[:, 2] - cx) / sc, (segs[:, 3] - cy) / sc, np.ones(len(segs))]
    L = np.cross(p1, p2)
    L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True)
    mid = 0.5 * (p1[:, :2] + p2[:, :2])
    d = p2[:, :2] - p1[:, :2]
    ln = np.linalg.norm(d, axis=1)
    d /= ln[:, None]
    tot = ln.sum()
    cos_t = np.cos(np.radians(2.0))

    def consistent(V, idx):                            # V (k, 3) -> (k, len(idx)) bool
        dv = V[:, None, :2] - mid[None, idx] * V[:, None, 2:3]
        n = np.linalg.norm(dv, axis=2)
        c = np.abs((dv * d[None, idx]).sum(2)) / np.maximum(n, 1e-15)
        return (c >= cos_t) & (n > 1e-12)

    rem = np.arange(len(segs))
    vps, info = [], []
    for _ in range(3):
        if len(rem) < 10:
            break
        pr = ln[rem] / ln[rem].sum()
        i = rng.choice(rem, 3000, p=pr)
        j = rng.choice(rem, 3000, p=pr)
        ok = i != j
        V = np.cross(L[i[ok]], L[j[ok]])
        nv = np.linalg.norm(V, axis=1)
        V = V[nv > 1e-12] / nv[nv > 1e-12, None]
        best, bs = None, -1.0
        for k0 in range(0, len(V), 500):
            cm = consistent(V[k0:k0 + 500], rem)
            s = (cm * ln[rem][None]).sum(1)
            kk = int(np.argmax(s))
            if s[kk] > bs:
                bs, best = float(s[kk]), V[k0 + kk]
        inl = rem[consistent(best[None], rem)[0]]
        if len(inl) >= 2:
            A = L[inl] * np.sqrt(ln[inl])[:, None]
            v = np.linalg.svd(A)[2][-1]
            inl2 = rem[consistent(v[None], rem)[0]]
            if len(inl2) >= len(inl) * 0.9:
                best, inl = v, inl2
        if len(inl) < 10 or ln[inl].sum() < 0.05 * tot:
            break
        vps.append(best)
        info.append(dict(n_inliers=int(len(inl)), length_share=float(ln[inl].sum() / tot),
                         at_infinity=bool(abs(best[2]) < 1e-3 * np.linalg.norm(best[:2]))))
        rem = np.setdiff1d(rem, inl)
    return [(v, sc, cx, cy) for v in vps], dict(n_seg=len(segs), vps=info)


def vp_dirs(vps, X):
    out = []
    for v, sc, cx, cy in vps:
        xn = np.array([(X[1] - cx) / sc, (X[0] - cy) / sc])
        dv = v[:2] - xn * v[2]
        if np.linalg.norm(dv) > 1e-12:
            out.append(np.degrees(np.arctan2(dv[1], dv[0])) % 180.0)
    return out


def hist_peaks(ang_deg, w):
    if not len(ang_deg):
        return []
    b = (np.floor(ang_deg % 180.0 / 5.0).astype(int)) % 36
    h = np.bincount(b, weights=w, minlength=36)
    hs = 0.25 * np.roll(h, 1) + 0.5 * h + 0.25 * np.roll(h, -1)
    mx = hs.max()
    pk = []
    for k in range(36):
        if hs[k] >= 12 and hs[k] >= 0.2 * mx and hs[k] >= hs[(k - 1) % 36] and hs[k] > hs[(k + 1) % 36]:
            c = k * 5 + 2.5
            sel = fold(ang_deg, c) <= 7.5
            z = (w[sel] * np.exp(2j * np.radians(ang_deg[sel]))).sum()
            pk.append(float(np.degrees(np.angle(z)) / 2 % 180.0))
    return pk


def crop_keep(rr, cc, X, rad, self_px, scale=1.0):
    """Edge pixels (full-res coordinates rr, cc; native grid = (rr, cc) / scale) within rad of X, minus 8-connected components
    (on the native grid, within the crop) that come within self_px of X. Returns a boolean index."""
    dd = np.hypot(rr - X[0], cc - X[1])
    sel = np.flatnonzero(dd <= rad)
    keep = np.zeros(len(rr), bool)
    if not len(sel):
        return keep
    gr = np.round((rr[sel] + 0.5) / scale - 0.5).astype(int)
    gc = np.round((cc[sel] + 0.5) / scale - 0.5).astype(int)
    r0, c0 = gr.min(), gc.min()
    G = np.zeros((gr.max() - r0 + 1, gc.max() - c0 + 1), bool)
    G[gr - r0, gc - c0] = True
    lab, n = ndi.label(G, structure=np.ones((3, 3)))
    lb = lab[gr - r0, gc - c0]
    bad = np.unique(lb[dd[sel] <= self_px])
    keep[sel[~np.isin(lb, bad)]] = True
    return keep


def _one(job):
    cv2.setNumThreads(1)
    import importance as IM
    setname, stem, prs = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, W = img.shape[:2]
    Lum = IM.lum(img)
    L4 = IM.smooth(Lum, 4.0).astype(np.float64)
    gy4, gx4 = np.gradient(L4)
    # M1
    lo, hi = np.percentile(Lum, [1, 99])
    g8 = np.clip((Lum - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    ls = lsd.detect(g8)[0]
    segs = np.zeros((0, 4)) if ls is None else np.asarray(ls, np.float64).reshape(-1, 4)
    segs = segs[np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) >= 20]
    vps, vinfo = vanishing_points(segs, H, W, np.random.default_rng(0))
    # M2 sources
    g = np.load(cfg["geom"] / f"{stem}.npz")
    Eg = g["depth_edge_mask"].astype(bool) | (g["fold_strength"].astype(np.float32) > 0)
    Hn, Wn = Eg.shape
    sy, sx = H / Hn, W / Wn
    tg = tensor_tangent(Eg)
    gr, gc = np.nonzero(Eg)
    ta = tg[gr, gc]
    g_ang = np.degrees(np.arctan2(np.sin(ta) * sy, np.cos(ta) * sx)) % 180.0
    g_rr, g_cc = (gr + 0.5) * sy - 0.5, (gc + 0.5) * sx - 0.5
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    fine = C.ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=C.ME.estimate_noise(img))["strength"]
    mat = np.load(P.OUT / "default" / f"{stem}.npz")["material"].astype(bool)
    Em = mat & (fine >= 8)
    tm = tensor_tangent(Em)
    mr, mc = np.nonzero(Em)
    m_ang = np.degrees(tm[mr, mc]) % 180.0
    rows = []
    for q in prs:
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        u = np.array([br - ar, bc - ac]) / max(np.hypot(br - ar, bc - ac), 1e-9)
        X = np.array([ar, ac]) + float(q["te"]) * u
        gyx = [float(ndi.map_coordinates(F, [[X[0]], [X[1]]], order=1, mode="nearest")[0]) for F in (gy4, gx4)]
        tan = (np.degrees(np.arctan2(gyx[0], gyx[1])) + 90.0) % 180.0
        e = dict(set=setname, image=stem, t=q["t"], tangent_deg=tan, n_vp=len(vps))
        dv = vp_dirs(vps, X)
        e["phi_m1"] = float(fold(np.array(dv), tan).min()) if dv else float("nan")
        kg = crop_keep(g_rr, g_cc, X, RAD, SELF_PX, scale=(sy + sx) / 2)
        km = crop_keep(mr.astype(float), mc.astype(float), X, RAD, SELF_PX)
        ang = np.concatenate([g_ang[kg], m_ang[km]])
        wt = np.concatenate([np.full(int(kg.sum()), (sy + sx) / 2), np.ones(int(km.sum()))])
        pk = hist_peaks(ang, wt)
        e.update(m2_geom_px=float(kg.sum() * (sy + sx) / 2), m2_mat_px=int(km.sum()), m2_npeaks=len(pk),
                 phi_m2=float(fold(np.array(pk), tan).min()) if pk else float("nan"))
        rows.append(e)
    return rows, dict(set=setname, image=stem, **vinfo, geom_px=int(Eg.sum()), mat_hc_px=int(Em.sum()))


def cmd_pairs(a):
    import disc_eval as E
    R = E.rows_46()
    bys = {}
    for x in R:
        bys.setdefault((x["set"], x["image"]), []).append(x)
    jobs = []
    for s, st in P.all_jobs():
        cfg = P.set_config(s)
        qq = {str(q["t"]): q for q in cfg["pairs"] if q["image"] == st}
        jobs.append((s, st, [dict(qq[x["t"]], t=x["t"], te=x["te"]) for x in bys.get((s, st), [])]))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    rows = [r for rr, _ in res for r in rr]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "orient.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "orient_images.json").write_text(json.dumps([i for _, i in res], indent=1))
    print(dict(pairs=len(rows), images=len(res), images_with_vp=sum(1 for _, i in res if i.get("vps"))))


def cmd_report(a):
    import disc_eval as E
    O = {(r["set"], r["t"]): r for r in csv.DictReader(open(OUT / "orient.csv", newline=""))}
    R = E.rows_46()
    for x in R:
        o = O[(x["set"], x["t"])]
        for k in ("phi_m1", "phi_m2"):
            x[k] = float(o[k])
    G = E.groups(R)
    res = dict(label="discovery, not adoption-eligible", n_pairs=len(R), sha256={}, coverage={}, phi_quantiles={}, auc={}, spearman={},
               theta_within_phi={}, reviewer={})
    for f in ("orient.csv", "orient_images.json"):
        res["sha256"][f] = P.sha(OUT / f)
    imgs = json.loads((OUT / "orient_images.json").read_text())
    res["images"] = dict(n=len(imgs), with_vp=sum(1 for i in imgs if i.get("vps")), vps_per_image=[len(i.get("vps", [])) for i in imgs])
    meth = {"M1": "phi_m1", "M2": "phi_m2"}
    for excl in (False, True):
        tag = "without adke_neel_037" if excl else "all 46"
        GG = {g: [x for x in v if not (excl and x["image"] == E.EXCL)] for g, v in G.items()}
        for mname, k in meth.items():
            res["coverage"][f"{mname} | {tag}"] = {g: E.share(v, lambda x, k=k: np.isfinite(x[k])) for g, v in GG.items() if g != "b"}
            qq = {}
            for g, v in GG.items():
                c = [x for x in v if np.isfinite(x[k])]
                if c and g != "b":
                    import disc_bands as DB
                    qq[g] = DB.wq(np.array([x[k] for x in c]), np.array([x["w4"] for x in c]), (25, 50, 75))
            res["phi_quantiles"][f"{mname} | {tag}"] = qq
            for pos in ("lightness-like m", "lightness-like failures", "chromatic m"):
                res["auc"][f"{mname} | {pos} vs i | {tag}"] = E.auc(GG[pos], GG["i"], k, sign=-1.0)
            for g in ("lightness-like m", "i"):
                res["spearman"][f"{mname} | {g} | {tag}"] = E.spearman(GG[g], k, "theta_deg")
            for lab, f in (("phi <= 10", lambda z: z <= 10), ("phi > 10", lambda z: z > 10)):
                res["theta_within_phi"][f"{mname} | {lab} | {tag}"] = E.auc([x for x in GG["lightness-like m"] if np.isfinite(x[k]) and f(x[k])],
                                                                            [x for x in GG["i"] if np.isfinite(x[k]) and f(x[k])], "theta_deg")
            res["theta_within_phi"][f"{mname} | covered, any phi | {tag}"] = E.auc([x for x in GG["lightness-like m"] if np.isfinite(x[k])],
                                                                                [x for x in GG["i"] if np.isfinite(x[k])], "theta_deg")
    # reviewer agreement, 84 blind items
    B = E.blind_items({t: dict(phi_m1=float(o["phi_m1"]), phi_m2=float(o["phi_m2"])) for (st, t), o in O.items() if st == "dev"})
    AL, CU, OB = ("aligned (along a structural direction)", "curved / irregular", "oblique (along none)")
    by = {k: [x for x in B if x["v"]["orient"] == k] for k in (AL, CU, OB)}
    for mname, k in meth.items():
        e = dict(n={kk[:7]: len(v) for kk, v in by.items()},
                 covered={kk[:7]: sum(np.isfinite(x[k]) for x in v) for kk, v in by.items()},
                 auc_oblique_vs_aligned=E.auc(by[OB], by[AL], k, wkey="wt"),
                 auc_curved_vs_aligned=E.auc(by[CU], by[AL], k, wkey="wt"),
                 auc_oblique_vs_curved=E.auc(by[OB], by[CU], k, wkey="wt"),
                 median_phi={kk[:7]: (float(np.median([x[k] for x in v if np.isfinite(x[k])])) if any(np.isfinite(x[k]) for x in v) else None)
                             for kk, v in by.items()},
                 auc_lightness_m_vs_i=E.auc([x for x in B if x["type"] == "m" and x["stratum"] == "lightness"],
                                            [x for x in B if x["type"] == "i" and x["st_primary"] != "indifferent"], k, sign=-1.0, wkey="wt"))
        res["reviewer"][mname] = e
    (OUT / "partE.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    write_md(res)


def write_md(res):
    import disc_eval as E
    L = ["# Part E: orientation cue (discovery, not adoption-eligible)", "",
         "Read-only; the 46 images on frozen labels; no detector change. Definitions: `study1/disc_orient.py` docstring; "
         "populations, weights and bootstrap: `study1/disc_eval.py`. Weighted = |s(4)| (blind sub-deck: |s(4)| / π); 95% image "
         "bootstrap (2000, seed 0). i = i pairs excluding labels_v2 indifferent i pairs.", "",
         "**Data outputs (not committed; SHA-256):**"] + [f"- `outputs/study1/discovery/{f}`: `{h}`" for f, h in res["sha256"].items()] + [""]
    im = res["images"]
    L += [f"**M1 vanishing points:** {im['with_vp']} of {im['n']} images have at least one VP "
          f"(VPs per image: {dict(sorted({k: im['vps_per_image'].count(k) for k in set(im['vps_per_image'])}.items()))}).", ""]
    for tag in ("all 46", "without adke_neel_037"):
        L += [f"## {tag}", "", "### Coverage and φ (weighted quartiles, deg)", "",
              "| method | class | covered (k/n · weighted share [CI]) | φ p25 / p50 / p75 |", "|---|---|---|---|"]
        for m in ("M1", "M2"):
            for g, e in res["coverage"][f"{m} | {tag}"].items():
                q = res["phi_quantiles"][f"{m} | {tag}"].get(g)
                L.append(f"| {m} | {g} | {E.fsh(e)} | " + (" / ".join(f"{v:.1f}" for v in q) if q else "—") + " |")
        L += ["", "### AUC of −φ (positive class has the smaller φ), covered pairs", "",
              "| method | contrast | n pos / n neg | weighted | unweighted |", "|---|---|---|---|---|"]
        for m in ("M1", "M2"):
            for pos in ("lightness-like m", "lightness-like failures", "chromatic m"):
                a = res["auc"][f"{m} | {pos} vs i | {tag}"]
                L.append(f"| {m} | {pos} vs i | {a['n_pos']} / {a['n_neg']} | {E.fmt(a)} | {E.fmt(a, 'unweighted')} |")
        L += ["", "### φ vs θ", "", "| method | Spearman φ vs θ, lightness-like m | Spearman φ vs θ, i | AUC θ (lightness-like m vs i), φ ≤ 10° | φ > 10° | all covered |",
              "|---|---|---|---|---|---|"]
        for m in ("M1", "M2"):
            t1, t2, t3 = (res["theta_within_phi"][f"{m} | {x} | {tag}"] for x in ("phi <= 10", "phi > 10", "covered, any phi"))
            L.append(f"| {m} | {E.frho(res['spearman'][f'{m} | lightness-like m | {tag}'])} | {E.frho(res['spearman'][f'{m} | i | {tag}'])} | "
                     f"{E.fmt(t1)} ({t1['n_pos']}/{t1['n_neg']}) | {E.fmt(t2)} ({t2['n_pos']}/{t2['n_neg']}) | {E.fmt(t3)} ({t3['n_pos']}/{t3['n_neg']}) |")
        L.append("")
    L += ["## Reviewer agreement (84 blind sub-deck items; |s(4)| / π weights)", "",
          "| method | n (aligned / curved / oblique) | covered | median φ | AUC φ oblique > aligned | curved > aligned | oblique > curved | AUC −φ lightness-like m vs i |",
          "|---|---|---|---|---|---|---|---|"]
    for m, e in res["reviewer"].items():
        n = " / ".join(str(v) for v in e["n"].values())
        cv = " / ".join(str(v) for v in e["covered"].values())
        md = " / ".join("—" if v is None else f"{v:.1f}" for v in e["median_phi"].values())
        L.append(f"| {m} | {n} | {cv} | {md} | {E.fmt(e['auc_oblique_vs_aligned'])} | {E.fmt(e['auc_curved_vs_aligned'])} | "
                 f"{E.fmt(e['auc_oblique_vs_curved'])} | {E.fmt(e['auc_lightness_m_vs_i'])} |")
    L.append("")
    (OUT / "partE.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pairs")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(pairs=cmd_pairs, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
