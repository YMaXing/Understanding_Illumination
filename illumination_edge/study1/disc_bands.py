#!/usr/bin/env python3
"""Part C: seam / band discovery (DISCOVERY, NOT ADOPTION-ELIGIBLE; read-only; no rule adopted).

    illumination_edge/run.sh study1/disc_bands.py bands [--workers 8]   # per pair -> outputs/study1/discovery/bands.csv
    illumination_edge/run.sh study1/disc_bands.py report                # -> outputs/study1/discovery/partC.md, partC.json

Per pair, all 46 images (definitions are mine; flagged in the report):
  detected step edge  the raw step pixel (outputs of the frozen step detector, set_config raw) nearest the located edge
                      X = A + edge_pos u, within 3 px; none -> no band analysis
  normal n            the sigma-2 log-luma gradient direction at that pixel, oriented along the pair direction
  profile             sigma-1 log luma at s in [-14, 14] (step 0.5) along n, averaged over three parallel lines (-1, 0, +1 px)
  main wall           the |gradient| maximum within |s| <= 1.5
  partner (band)      the nearest opposite-sign gradient extremum with 1 <= |s - s0| <= 10 and |g| >= 0.5 |g(s0)| that is
                      itself a raw step pixel (within 1.5 px) whose edge normal is within 20 deg of the main wall's
                      (parallel); w = |s_partner - s0|
  polarity            interior (between the walls, 0.5 px margins) darker / brighter than both flanks (log luma)
  flanks              disks of radius 4 centred 1.5 + 4 px beyond each wall along n; the material detector's noise
                      weights, means, covariances and noise-corrected in-plane texture T; u_hat = the ISD at the band centre
  flank-to-flank      Delta_ff = far flank (+n) - far flank (-n); d_par, d_perp, theta, |Delta_ff|; the incumbent's D measured
                      this way: hypot(max(0, d_perp - 0.06 |d_par|) / sqrt(0.03^2 + (T+ + T-)/4), 0.5 |ln((T+/2 + 0.03^2) /
                      (T-/2 + 0.03^2))|), vs D06_x (fine D(0.06) at the original crossing pixel)
  interior-vs-flank   Delta_int = interior mean - mean of the two flank means; its angle to the ISD (folded, deg)
  matched flanks      |Delta_ff| < 0.086 (owner: the flat-surface 90th percentile; [flag] that value is the p90 of the
                      flat-surface d_perp; the flat |Delta| p90 is reported alongside)
"""

import argparse
import csv
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import s1common as S

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

sys.path.insert(0, str(S.IE / "dperp"))
import dpcommon as P  # noqa: E402

OUT = S.OUT / "discovery"
MATCH = 0.086
FL = 0.03


def _bil(F, pts):
    return ndi.map_coordinates(F, [pts[:, 0], pts[:, 1]], order=1, mode="nearest")


def _one(job):
    cv2.setNumThreads(1)
    import importance as IM
    import walkthrough as W
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    I = img.astype(np.float64)
    p = np.log(np.maximum(I, 1.0))
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    L1 = IM.smooth(IM.lum(img), 1.0).astype(np.float64)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    noise = C.ME.estimate_noise(img)
    valid = np.all((I > 0) & (I < 65000), -1)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    kk = inv[valid].mean()
    wgt = inv / kk
    rp = np.argwhere(raw)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    yy, xx = np.mgrid[-4:5, -4:5]
    disk = (yy ** 2 + xx ** 2 <= 16)
    dy, dx = yy[disk], xx[disk]

    def disk_stats(cen, u):
        r0, c0 = int(round(cen[0])), int(round(cen[1]))
        rr, cc = r0 + dy, c0 + dx
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < Wd)
        rr, cc = rr[ok], cc[ok]
        w_ = wgt[rr, cc]
        sw = w_.sum()
        if sw <= 0:
            return None
        pp = p[rr, cc]
        m = (w_[:, None] * pp).sum(0) / sw
        Sm = (w_[:, None, None] * pp[:, :, None] * pp[:, None, :]).sum(0) / sw - np.outer(m, m)
        n = float(valid[rr, cc].sum())
        T = max(np.trace(Sm) - u @ Sm @ u - 2 * n / (kk * sw), 0.0)
        return m, T

    def normal_at(q):
        g = np.array([gy[q], gx[q]])
        return g / max(np.linalg.norm(g), 1e-12)

    rows = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        a_, b_, Lseg, uu = W.geo(q)
        X = a_ + float(D[t]["edge_pos"]) * uu
        e = dict(set=setname, image=stem, t=t, has_edge=0, band=0)
        if len(rp):
            dd = np.hypot(rp[:, 0] - X[0], rp[:, 1] - X[1])
            j = int(np.argmin(dd))
            if dd[j] <= 3:
                c0 = rp[j].astype(np.float64)
                e["has_edge"] = 1
                n = normal_at(tuple(rp[j]))
                if n @ uu < 0:
                    n = -n
                tg = np.array([-n[1], n[0]])
                ss = np.arange(-14, 14.0001, 0.5)
                prof = np.mean([_bil(L1, c0[None] + ss[:, None] * n[None] + o * tg[None]) for o in (-1, 0, 1)], 0)
                g = np.gradient(prof, 0.5)
                cen = np.abs(ss) <= 1.5
                i0 = int(np.flatnonzero(cen)[np.argmax(np.abs(g[cen]))])
                s0, g0 = ss[i0], g[i0]
                best = None
                for i in range(1, len(ss) - 1):
                    if np.sign(g[i]) == np.sign(g0) or abs(g[i]) < 0.5 * abs(g0):
                        continue
                    if not (abs(g[i]) >= abs(g[i - 1]) and abs(g[i]) >= abs(g[i + 1])):
                        continue
                    dsep = abs(ss[i] - s0)
                    if dsep < 1 or dsep > 10:
                        continue
                    pt = c0 + ss[i] * n
                    near = rp[np.hypot(rp[:, 0] - pt[0], rp[:, 1] - pt[1]) <= 1.5]
                    if not len(near):
                        continue
                    angs = [np.degrees(np.arccos(min(1.0, abs(normal_at(tuple(x)) @ n)))) for x in near]
                    if min(angs) > 20:
                        continue
                    if best is None or dsep < best[1]:
                        best = (i, dsep)
                if best is not None:
                    ip = best[0]
                    slo, shi = min(s0, ss[ip]), max(s0, ss[ip])
                    mid = c0 + 0.5 * (slo + shi) * n
                    uh = isd[int(np.clip(round(mid[0]), 0, H - 1)), int(np.clip(round(mid[1]), 0, Wd - 1))]
                    fm, fp = disk_stats(c0 + (slo - 5.5) * n, uh), disk_stats(c0 + (shi + 5.5) * n, uh)
                    inside = (ss > slo + 0.5) & (ss < shi - 0.5)
                    if fm is not None and fp is not None and inside.any():
                        pts = np.concatenate([c0[None] + ss[inside][:, None] * n[None] + o * tg[None] for o in (-1, 0, 1)])
                        im_ = np.stack([_bil(p[..., c], pts) for c in range(3)], 1).mean(0)
                        dff = fp[0] - fm[0]
                        dpar = float(dff @ uh)
                        dperp = float(np.sqrt(max(dff @ dff - dpar ** 2, 0)))
                        TL, TR = fp[1], fm[1]
                        Dmu = max(dperp - 0.06 * abs(dpar), 0) / np.sqrt(FL ** 2 + (TL + TR) / 4)
                        Dtex = 0.5 * abs(np.log((TL / 2 + FL ** 2) / (TR / 2 + FL ** 2)))
                        dint = im_ - 0.5 * (fp[0] + fm[0])
                        lum_i, lum_m, lum_p = im_.mean(), fm[0].mean(), fp[0].mean()
                        pol = "dark band" if lum_i < min(lum_m, lum_p) else "bright band" if lum_i > max(lum_m, lum_p) else "mixed"
                        nd = np.linalg.norm(dint)
                        e.update(band=1, w=float(best[1]), polarity=pol, ff_abs=float(np.linalg.norm(dff)), ff_dpar=dpar, ff_dperp=dperp,
                                 ff_theta_deg=float(np.degrees(np.arctan2(dperp, abs(dpar)))), ff_D=float(np.hypot(Dmu, Dtex)),
                                 matched=int(np.linalg.norm(dff) < MATCH), matched_dperp=int(dperp < MATCH),
                                 int_abs=float(nd), int_angle_isd_deg=float(np.degrees(np.arccos(min(1.0, abs(dint @ uh) / max(nd, 1e-12))))))
        rows.append(e)
    return rows


def cmd_bands(a):
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = [r for rr in ex.map(_one, P.all_jobs()) for r in rr]
    OUT.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("set", "image", "t"), k))
    with open(OUT / "bands.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    print(dict(pairs=len(rows), has_edge=sum(r["has_edge"] for r in rows), band=sum(r["band"] for r in rows),
               matched=sum(r.get("matched", 0) for r in rows)))


# ---------------------------------------------------------------- report (aggregates; per item for the 25 groove items)
def wq(x, w, q):
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return [float(np.interp(qq / 100, cw, xs)) for qq in q]


def cmd_report(a):
    import importlib
    sys.path.insert(0, str(S.HERE))
    B = {(r["set"], r["t"]): r for r in csv.DictReader(open(OUT / "bands.csv", newline=""))}
    Pp = {(r["set"], r["t"]): r for r in csv.DictReader(open(C.OUT / "dperp" / "pairs.csv", newline=""))}
    v2 = {r["t"]: r for r in csv.DictReader(open(S.OUT / "phaseb" / "labels_v2" / "frozen_v2_pairs_labels_v2.csv", newline=""))}
    desc = {}
    for s in P.SETS:
        for r in P.desc(s):
            desc[(s, str(r["t"]))] = r
    import walkthrough as W
    rows = []
    for k, pr in Pp.items():
        b = B[k]
        a_ = float(pr["angle_folded"]) if pr["angle_folded"] not in ("", "nan") else float("nan")
        cls = pr["type"] if pr["type"] in ("i", "b") else ("m lightness" if a_ <= 15 else "m chromatic" if a_ == a_ else "m (no angle)")
        d = desc[k]
        x = dict(set=k[0], t=k[1], image=pr["image"], cls=cls, type=pr["type"], w4=float(pr["w4"]), def_wrel=int(pr["def_wrel"]),
                 def_wrel_long=int(pr["def_wrel_long"]), D06_x=float(pr["D06_x"]), band=int(b["band"]), has_edge=int(b["has_edge"]),
                 matched=int(b["matched"]) if b.get("matched") else 0, thin_shadow=bool(W.thin_of(d) and d.get("polarity") == "dark band"),
                 v2=(v2[k[1]]["v2_status"] if k[0] == "dev" and k[1] in v2 and v2[k[1]]["v2_status"] else "not reviewed"))
        for f in ("w", "polarity", "ff_abs", "ff_dpar", "ff_dperp", "ff_theta_deg", "ff_D", "int_abs", "int_angle_isd_deg", "matched_dperp"):
            x[f] = b.get(f, "")
        rows.append(x)
    fl = json.loads((C.OUT / "dperp" / "p1_floor.json").read_text())
    flat_abs = np.array([np.hypot(v[0], v[1]) for f in fl.values() for v in f["vals"]])
    res = dict(label="discovery, not adoption-eligible", flat_abs_delta_p90=float(np.percentile(flat_abs, 90)), match_threshold=MATCH)
    classes = ["i", "b", "m lightness", "m chromatic"]
    # 6. band presence and w by class
    e6 = {}
    for c in classes:
        R = [x for x in rows if x["cls"] == c]
        w = np.array([x["w4"] for x in R])
        bd = [x for x in R if x["band"]]
        wb = np.array([x["w4"] for x in bd])
        e6[c] = dict(n=len(R), has_edge=sum(x["has_edge"] for x in R), band=len(bd), w_share_band=float((w * np.array([x["band"] for x in R])).sum() / w.sum()),
                     polarity=dict(Counter(x["polarity"] for x in bd)),
                     w_p10_50_90=wq(np.array([float(x["w"]) for x in bd]), wb, (10, 50, 90)) if bd else None,
                     matched=sum(x["matched"] for x in bd), w_share_matched=float((w * np.array([x["matched"] for x in R])).sum() / w.sum()))
    e6["i, thin shadow"] = dict(n=sum(1 for x in rows if x["cls"] == "i" and x["thin_shadow"]),
                                band=sum(1 for x in rows if x["cls"] == "i" and x["thin_shadow"] and x["band"]),
                                matched=sum(1 for x in rows if x["cls"] == "i" and x["thin_shadow"] and x["matched"]))
    res["bands_by_class"] = e6
    # 7. flank-to-flank vs the incumbent's D at the crossing (pairs with a band)
    e7 = {}
    for c in classes:
        bd = [x for x in rows if x["cls"] == c and x["band"]]
        if not bd:
            continue
        wb = np.array([x["w4"] for x in bd])
        med = lambda f: wq(np.array([float(x[f]) for x in bd]), wb, (50,))[0]
        e7[c] = dict(n=len(bd), ff_dpar_abs_med=wq(np.abs(np.array([float(x["ff_dpar"]) for x in bd])), wb, (50,))[0], ff_dperp_med=med("ff_dperp"),
                     ff_theta_med=med("ff_theta_deg"), ff_D_med=med("ff_D"), D06x_med=med("D06_x"),
                     share_ff_D_gt2=float((wb * (np.array([float(x["ff_D"]) for x in bd]) > 2)).sum() / wb.sum()),
                     share_D06x_gt2=float((wb * (np.array([x["D06_x"] for x in bd]) > 2)).sum() / wb.sum()))
    res["flank_to_flank"] = e7
    # 9. share whose relaxing edge is a matched band wall, by class and labels_v2 status
    e9 = {}
    for c in classes + ["i, thin shadow", "i, not thin shadow"]:
        R = ([x for x in rows if x["cls"] == "i" and x["thin_shadow"]] if c == "i, thin shadow" else
             [x for x in rows if x["cls"] == "i" and not x["thin_shadow"]] if c == "i, not thin shadow" else [x for x in rows if x["cls"] == c])
        for st in sorted({x["v2"] for x in R}) + ["all"]:
            S_ = [x for x in R if st == "all" or x["v2"] == st]
            if not S_:
                continue
            w = np.array([x["w4"] for x in S_])
            hit = np.array([x["def_wrel"] == 1 and x["band"] == 1 and x["matched"] == 1 for x in S_], float)
            rel = np.array([x["def_wrel"] for x in S_], float)
            e9[f"{c} | {st}"] = dict(n=len(S_), n_hit=int(hit.sum()), w_share_all=float((w * hit).sum() / w.sum()),
                                     w_share_of_relaxed=float((w * hit).sum() / max((w * rel).sum(), 1e-300)))
    res["relaxing_edge_is_matched_band"] = e9
    # 10. pair-level rule "band with matched flanks -> no relaxation"
    imgs = sorted({x["image"] for x in rows})
    ix = {s: i for i, s in enumerate(imgs)}
    Mb = np.vstack([np.ones(len(imgs)), np.random.default_rng(0).multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=2000)])
    def rate(R, cell, after):
        W_ = Mb[:, [ix[x["image"]] for x in R]] * np.array([x["w4"] for x in R])[None]
        v = np.array([0 if (after and x["band"] and x["matched"]) else x[cell] for x in R], float)
        return (W_ * v).sum(1) / W_.sum(1)
    ci = lambda z: [float(z[0]), float(np.percentile(z[1:], 2.5)), float(np.percentile(z[1:], 97.5))]
    ib = [x for x in rows if x["type"] in ("i", "b")]
    ib_noind = [x for x in ib if not (x["set"] == "dev" and x["v2"] == "indifferent")]
    m = [x for x in rows if x["type"] == "m"]
    ml = [x for x in m if x["cls"] == "m lightness"]
    e10 = {}
    for nm, R, cell in (("recall (i/b, wrel)", ib, "def_wrel"), ("recall without labels_v2 indifferent i", ib_noind, "def_wrel"),
                        ("confusion (m, wrel_long)", m, "def_wrel_long"), ("lightness-like confusion", ml, "def_wrel_long")):
        r0, r1 = rate(R, cell, False), rate(R, cell, True)
        e10[nm] = dict(n=len(R), before=ci(r0), after=ci(r1), delta=ci(r1 - r0))
    res["rule_matched_band_no_relax"] = e10
    # 8. the 25 groove items (non-anchor sub-deck items with groove = yes), per item
    import subdeck_verdicts as SV
    import phaseb as PB
    items, *_ = PB.load()
    gi = [x for x in items if not x["anchor"] and x["v"]["groove"] == "yes"]
    R8 = []
    import precision_char as PC
    Rr, _, _ = PC.load_all()
    for x in sorted(gi, key=lambda z: int(z["rid"].split("-")[-1])):
        b = B[("dev", x["t"])]
        R8.append(dict(rid=x["rid"], image=x["image"], t=x["t"], type=x["type"], blind=not x["unblinded"], band=int(b["band"]),
                       w=b.get("w", ""), polarity=b.get("polarity", ""), ff_abs=b.get("ff_abs", ""), ff_theta_deg=b.get("ff_theta_deg", ""),
                       matched=b.get("matched", ""), int_abs=b.get("int_abs", ""), int_angle_isd_deg=b.get("int_angle_isd_deg", ""),
                       panel_band_w_fit=Rr[x["t"]].get("band_w_fit")))
    res["groove_items"] = R8
    ag = [(float(r["w"]), float(r["panel_band_w_fit"])) for r in R8 if r["band"] and r["panel_band_w_fit"] is not None]
    if len(ag) >= 3:
        from scipy.stats import spearmanr
        res["groove_w_vs_panel_fit"] = dict(n=len(ag), spearman=float(spearmanr(*zip(*ag))[0]),
                                            median_abs_diff=float(np.median([abs(a_ - b_) for a_, b_ in ag])),
                                            within_2px=sum(abs(a_ - b_) <= 2 for a_, b_ in ag))
    (OUT / "partC.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "groove_items"}, indent=1, default=float)[:6000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("bands")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(bands=cmd_bands, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
