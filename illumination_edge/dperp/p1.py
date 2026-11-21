#!/usr/bin/env python3
"""d-perp study, Phase 1: pair-level discriminability (offline; no detector change).

    illumination_edge/run.sh dperp/p1.py z      [--workers 8]   # Study 1b z (unchanged code) on the 46; parity on the 25
    illumination_edge/run.sh dperp/p1.py stats  [--workers 8]   # D(alpha), D_mu(0), raw d_perp, S_A/S_C/theta (both ISDs), floor
    illumination_edge/run.sh dperp/p1.py report                 # bootstrap tables -> outputs/dperp/p1_results.json + markdown

Statistics (DECISIONS.md 2026-11-20, Phase 0 review): per pair, the maximum over the edge zone (segment band +-1 px within
2 px of edge_pos, walkthrough.py:567) unless stated.
  D06     stored fine_D (current statistic)           D06_x   fine D(0.06) at the crossing pixel (edge_pos)
  D03     fine D with alpha 0.03                       D0      fine D with alpha 0
  Dmu0    fine D_mu with alpha 0, without D_tex        dmu     max over orientations of the half-disk d_perp
  S_A     d_perp of the scale-4 step Delta (single value at te)        S_C   diagnostic (single value)
  theta   atan2(d_perp, |d_par|) of Delta              z       Study 1b (a) z
  *_zu    S_A, S_C, theta with u_hat = the median ISD over the edge zone (sensitivity)
D(alpha), Dmu0 and dmu come from material_u1.boundary_strength at the detector's fine-pass settings, one full pass per alpha;
the recomputed D(0.06) map must equal the frozen fine pass, and the stored fine_D (walkthrough cache, float16) must equal
its float16 rounding. Per-pair values go to outputs/dperp/pairs.csv only.
"""

import argparse
import json
import multiprocessing
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dpcommon as P

sys.path.insert(0, str(P.IE / "study1"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import p0  # noqa: E402

FLOOR_N, FLOOR_RAW_PX = 100, 6.0
ALPHAS = {"D06r": 0.06, "D03": 0.03, "D0": 0.0}
FL = 0.03


# ---------------------------------------------------------------- z (Study 1b, unchanged)
def _z_one(job):
    import study1b_cues as S1
    setname, stem, cfg, recs = job
    _, _, out, _, _ = S1._one((setname, stem, cfg, recs))
    return [dict(set=setname, image=stem, t=e["t"], z=e["z"]) for e in out]


def cmd_z(a):
    import study1b_cues as S1
    jobs = []
    for s in P.SETS:
        cfg = P.set_config(s)
        D = json.loads(S1.DESC[s].read_text())["recs"] if s in S1.DESC else P.desc(s)
        jobs += [(s, st, cfg, [r for r in D if r["image"] == st]) for st in cfg["stems"]]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = [r for rr in ex.map(_z_one, jobs) for r in rr]
    ref = {(e["set"], e["t"]): e["z"] for e in json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]}
    par = dict(compared=0, equal=0, both_none=0, max_abs_diff=0.0)
    for r in rows:
        k = (r["set"], r["t"])
        if k in ref:
            par["compared"] += 1
            x, y = r["z"], ref[k]
            if x is None or y is None:
                par["both_none"] += x is None and y is None
                par["equal"] += x is None and y is None
            else:
                par["max_abs_diff"] = max(par["max_abs_diff"], abs(x - y))
                par["equal"] += abs(x - y) < 1e-9
    known = set(p0.read_pairs_csv())
    p0.merge_pairs_csv([dict(r, z="" if r["z"] is None else r["z"]) for r in rows if (r["set"], r["image"], r["t"]) in known])
    out = dict(parity_25_vs_cues_json=par, pairs=len(rows), z_undefined=sum(r["z"] is None for r in rows))
    (P.OUT / "p1_z_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- per-pair statistics
def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _alt(r, uh, eps):
    d = np.array([r["dR"], r["dG"], r["dB"]])
    dpar = float(d @ uh)
    dperp = float(np.sqrt(max(d @ d - dpar ** 2, 0.0)))
    sig = r["sigma_log"]
    return dict(S_A_zu=dperp, theta_zu=float(np.arctan2(dperp, abs(dpar))),
                S_C_zu=dperp / float(np.sqrt(sig ** 2 + (abs(dpar) * np.sin(eps)) ** 2)))


def _stats_one(job):
    cv2.setNumThreads(1)
    import defs as DF
    import importance as IM
    import material_u1 as MU
    import walkthrough as W
    setname, stem, eps = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    isd_file = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)     # as the detector receives it
    isd_raw = isd_file.astype(np.float64)
    isd_u = C.unit(isd_raw)
    # fine pass, per orientation (detector settings: radius 4, 8 orientations, floor 0.03, guard 1.5, ME noise)
    # one full fine pass per alpha (recombining stored float32 per-orientation arrays is not exact: the texture term is
    # float64 inside the detector); D_mu(0) and the raw dmu from the alpha-0 pass's per-orientation arrays
    noise_me = C.ME.estimate_noise(img)
    maps = {}
    for k, al in ALPHAS.items():
        fine = MU.boundary_strength(img, isd_file, 4.0, 8, al, FL, guard=1.5, noise=noise_me, keep_all=(al == 0.0))
        maps[k] = fine["strength"]
        if al == 0.0:
            valid = fine["valid"]
            maps["Dmu0"] = np.max(fine["all"]["Dmu"], 0).astype(np.float32)
            maps["dmu"] = np.max(fine["all"]["dmu"], 0).astype(np.float32)
            maps["Dmu0"][~valid] = 0
            maps["dmu"][~valid] = 0
        del fine
    same06 = bool(np.array_equal(maps["D06r"], C.ME.boundary_strength(img, isd_file, 4.0, 8, 0.06, FL, guard=1.5, noise=noise_me)["strength"]))
    Ls = IM.smooth(IM.lum(img), P.SIGMA)
    Lc = DF.channel_logs(img, P.SIGMA)
    img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), P.SIGMA)
    noise = C.estimate_noise_robust(img)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    rows, nz = [], 0
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        r = D[t]
        ep = float(r["edge_pos"])
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - ep) <= 2
        zr, zc = zr[sel], zc[sel]
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        L = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
        xr = int(np.clip(round(ar + ep * u[0]), 0, H - 1))
        xc = int(np.clip(round(ac + ep * u[1]), 0, Wd - 1))
        v = DF.pair_vector(q, Ls, Lc, isd_raw, img_s, noise, eps, P.SIGMA)
        row = dict(set=setname, image=stem, t=t, zone_px=len(zr), te_minus_edgepos=v["te"] - ep,
                   D06=float(r["fine_D"]), D06_x=float(maps["D06r"][xr, xc]))
        if len(zr):
            nz += 1
            for k in ("D06r", "D03", "D0", "Dmu0", "dmu"):
                row[k] = float(maps[k][zr, zc].max())
            uh = _unit(np.median(isd_u[zr, zc], 0))
            row.update(_alt(v, uh, eps))
        rows.append(row)
    # flat-segment floor
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    dr = C.dist_to(raw)
    ok = np.all((img > 0) & (img < 65000), -1)
    Lmed = float(np.median([np.hypot(float(q["b_row"]) - float(q["a_row"]), float(q["b_col"]) - float(q["a_col"]))
                            for q in cfg["pairs"] if q["image"] == stem]))
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    floor, tries = [], 0
    m = Lmed / 2 + 2 * P.SIGMA + 4
    while len(floor) < FLOOR_N and tries < 20000:
        tries += 1
        cr, cc_ = rng.uniform(m, H - 1 - m), rng.uniform(m, Wd - 1 - m)
        ang = rng.uniform(0, np.pi)
        d = np.array([np.sin(ang), np.cos(ang)])
        tt = np.arange(-Lmed / 2 - 2 * P.SIGMA - 2, Lmed / 2 + 2 * P.SIGMA + 2.01, 1.0)
        pr = np.clip(np.round(cr + tt * d[0]).astype(int), 0, H - 1)
        pc = np.clip(np.round(cc_ + tt * d[1]).astype(int), 0, Wd - 1)
        if (dr[pr, pc] <= FLOOR_RAW_PX).any() or not ok[pr, pc].all():
            continue
        q = dict(a_row=cr - Lmed / 2 * d[0], a_col=cc_ - Lmed / 2 * d[1], b_row=cr + Lmed / 2 * d[0], b_col=cc_ + Lmed / 2 * d[1])
        fv = DF.pair_vector(q, Ls, Lc, isd_raw, img_s, noise, eps, P.SIGMA)
        floor.append([fv["dperp"], abs(fv["dpar"]), fv["S_C"], fv["theta"]])
    # median ISD direction of the image (valid pixels)
    med_isd = _unit(np.median(isd_u[ok], 0)).tolist()
    return setname, stem, rows, dict(n=len(floor), tries=tries, L=Lmed, vals=floor, same06=same06, zones=nz, med_isd=med_isd)


def cmd_stats(a):
    cal = json.loads(p0.ISDCAL.read_text())["images"]
    jobs = [(s, st, cal[f"{s}|{st}"]["sigma"]) for s, st in P.all_jobs()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_stats_one, jobs))
    rows = [r for _, _, rr, _ in res for r in rr]
    p0.merge_pairs_csv(rows)
    per = {f"{s}|{st}": f for s, st, _, f in res}
    (P.OUT / "p1_floor.json").write_text(json.dumps(per))
    chk = dict(pairs=len(rows), empty_zone=sum(r["zone_px"] == 0 for r in rows),
               recomputed_D06_map_equals_frozen_fine=sum(f["same06"] for f in per.values()),
               max_abs_D06r_minus_stored=max(abs(r["D06r"] - r["D06"]) for r in rows if "D06r" in r),
               stored_fine_D_equals_float16_of_recomputed=sum(float(np.float16(r["D06r"])) == r["D06"] for r in rows if "D06r" in r),
               pairs_with_zone=sum("D06r" in r for r in rows),
               floor_segments=sum(f["n"] for f in per.values()), floor_images_short=[k for k, f in per.items() if f["n"] < FLOOR_N])
    (P.OUT / "p1_stats_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))


# ---------------------------------------------------------------- metrics (aggregate only)
STATS = ["D06", "D06_x", "D03", "D0", "Dmu0", "dmu", "S_A", "S_C", "theta", "z"]
ZU = ["S_A_zu", "S_C_zu", "theta_zu"]
NAMES = {"D06": "D(0.06) = stored fine_D (current)", "D06_x": "D(0.06) at the crossing pixel", "D03": "D(0.03)", "D0": "D(0)",
         "Dmu0": "D_mu(0), no D_tex", "dmu": "raw d⊥ (half-disk dmu)", "S_A": "S_A = d⊥ (scale-4 step)",
         "S_C": "S_C (diagnostic)", "theta": "θ", "z": "z (Study 1b)", "S_A_zu": "S_A, zone-median ISD",
         "S_C_zu": "S_C, zone-median ISD", "theta_zu": "θ, zone-median ISD"}
FPR_MAX, NB, SEED = 0.2, 2000, 0


class Ranked:
    """One statistic on one scope: tie groups in ascending order; metrics for a matrix of pair weights (rows = replicates)."""

    def __init__(self, s, pos, neg):
        self.u, self.g = np.unique(s, return_inverse=True)
        self.pos, self.neg = pos.astype(np.float64), neg.astype(np.float64)
        from scipy import sparse
        self.G = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), self.g)), shape=(len(s), len(self.u)))

    def _groups(self, Wt):
        return np.asarray((Wt * self.pos) @ self.G), np.asarray((Wt * self.neg) @ self.G)

    def metrics(self, Wt, f0=None):
        """AUC, pAUC(FPR <= 0.2), and (if f0 given) the positive share above t*, t*, achieved negative share."""
        Wp, Wn = self._groups(Wt)
        P_, N_ = Wp.sum(1, keepdims=True), Wn.sum(1, keepdims=True)
        below = np.cumsum(Wn, 1) - Wn
        auc = ((Wp * (below + 0.5 * Wn)).sum(1, keepdims=True) / (P_ * N_))[:, 0]
        # ROC from the top (descending thresholds)
        fpr = np.concatenate([np.zeros((len(Wt), 1)), np.cumsum(Wn[:, ::-1], 1) / N_], 1)
        tpr = np.concatenate([np.zeros((len(Wt), 1)), np.cumsum(Wp[:, ::-1], 1) / P_], 1)
        pa = np.empty(len(Wt))
        for i in range(len(Wt)):
            x, y = fpr[i], tpr[i]
            k = np.searchsorted(x, FPR_MAX, side="right")
            xs, ys = x[:k], y[:k]
            if k < len(x) and xs[-1] < FPR_MAX:
                yb = y[k - 1] + (y[k] - y[k - 1]) * (FPR_MAX - x[k - 1]) / max(x[k] - x[k - 1], 1e-300)
                xs, ys = np.append(xs, FPR_MAX), np.append(ys, yb)
            pa[i] = np.trapezoid(ys, xs) / FPR_MAX
        out = dict(auc=auc, pauc=pa)
        if f0 is not None:
            neg_above = (N_ - np.cumsum(Wn, 1)) / N_                 # share of negatives strictly above group value
            pos_above = (P_ - np.cumsum(Wp, 1)) / P_
            ok = neg_above <= f0[:, None] + 1e-12
            j = np.argmax(ok, 1)                                     # smallest group value meeting the share
            r = np.arange(len(Wt))
            out.update(catch=pos_above[r, j], tstar=self.u[j], fpr_at=neg_above[r, j])
        return out


def boot_weights(img_idx, n_img, w, rng):
    M = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=NB).astype(np.float64)
    return np.vstack([w[None], M[:, img_idx] * w[None]])            # row 0 = point estimate


def scope_eval(R, stats, posf, negf, weighted, rng_seed=SEED, ref=("D06", "z")):
    """R: list of pair dicts (common set). Returns per statistic point + CI of AUC, pAUC, catch at t*; paired diffs vs refs."""
    keep = [r for r in R if posf(r) or negf(r)]
    imgs = sorted({r["image"] for r in keep})
    ix = {s: i for i, s in enumerate(imgs)}
    img_idx = np.array([ix[r["image"]] for r in keep])
    w = np.array([r["w4"] if weighted else 1.0 for r in keep])
    Wt = boot_weights(img_idx, len(imgs), w, np.random.default_rng(rng_seed))
    pos = np.array([posf(r) for r in keep])
    neg = np.array([negf(r) for r in keep])
    # f0: share of negatives with D06 > 2, per replicate
    flag0 = np.array([r["D06"] > 2 for r in keep], float)
    f0 = (Wt * neg * flag0).sum(1) / (Wt * neg).sum(1)
    res = {}
    for k in stats:
        s = np.array([r[k] for r in keep], np.float64)
        res[k] = Ranked(s, pos, neg).metrics(Wt, f0)
    c0 = (Wt * pos * flag0).sum(1) / (Wt * pos).sum(1)              # D06 > 2 catch (its own operating point)
    out = dict(n_pairs=len(keep), n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_images=len(imgs),
               f0=float(f0[0]), catch_D06_at_2=_ci(c0), stats={})
    for k in stats:
        m = res[k]
        e = {x: _ci(m[x]) for x in ("auc", "pauc", "catch")}
        e["tstar"] = float(m["tstar"][0])
        e["fpr_at_tstar"] = float(m["fpr_at"][0])
        e["catch_minus_D06_at_2"] = _ci(m["catch"] - c0)
        for rf in ref:
            if rf in res and rf != k:
                e[f"d_auc_vs_{rf}"] = _ci(m["auc"] - res[rf]["auc"])
                e[f"d_pauc_vs_{rf}"] = _ci(m["pauc"] - res[rf]["pauc"])
        out["stats"][k] = e
    return out


def _ci(x):
    return [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]


def load_common():
    R = list(p0.read_pairs_csv().values())
    need = STATS + ZU + ["w4"]
    out, drop = [], defaultdict(int)
    for r in R:
        bad = [k for k in need if r.get(k, "") in ("", "nan", "None")]
        if bad:
            for k in bad:
                drop[k] += 1
            continue
        d = dict(r)
        for k in need + ["dpar", "angle_folded"]:
            d[k] = float(r[k])
        out.append(d)
    return R, out, dict(drop)


def cmd_report(a):
    Rall, R, drop = load_common()
    IB = lambda r: r["type"] in ("i", "b")
    M = lambda r: r["type"] == "m"
    no037 = [r for r in R if r["image"] != "adke_neel_037"]
    allst = STATS + ZU
    res = dict(common_set=dict(pairs_total=len(Rall), pairs_used=len(R), dropped_by_statistic=drop))
    print("pooled ...", flush=True)
    res["pooled_w"] = scope_eval(R, allst, M, IB, True)
    res["pooled_u"] = scope_eval(R, allst, M, IB, False)
    res["pooled_w_no037"] = scope_eval(no037, allst, M, IB, True)
    res["pooled_u_no037"] = scope_eval(no037, allst, M, IB, False)
    strata = {"m lightness-like vs i+b": (lambda r: M(r) and r["m_stratum"] == "lightness", IB, R),
              "m chromatic vs i+b": (lambda r: M(r) and r["m_stratum"] == "chromatic", IB, R),
              "glossy images": (M, IB, [r for r in R if r["glossy"] == "1"]),
              "non-glossy images": (M, IB, [r for r in R if r["glossy"] == "0"]),
              "i-only positives (m vs i)": (M, lambda r: r["type"] == "i", R)}
    res["strata"] = {}
    for nm, (pf, nf, RR) in strata.items():
        print(nm, "...", flush=True)
        res["strata"][nm] = dict(w=scope_eval(RR, STATS, pf, nf, True), u=scope_eval(RR, STATS, pf, nf, False))
    # recall risk: i/b by |d_par| tertile (pooled cuts, unweighted)
    t_SA = res["pooled_w"]["stats"]["S_A"]["tstar"]
    ib = [r for r in R if IB(r)]
    cuts = np.percentile([abs(r["dpar"]) for r in ib], [100 / 3, 200 / 3])
    tert = []
    for j, (lo, hi) in enumerate(zip([-np.inf, *cuts], [*cuts, np.inf])):
        S = [r for r in ib if lo <= abs(r["dpar"]) < hi]
        w = np.array([r["w4"] for r in S])
        sh = lambda f: float((w * np.array([f(r) for r in S], float)).sum() / w.sum())
        sa = np.array([r["S_A"] for r in S])
        tert.append(dict(tertile=j + 1, dpar_range=[float(max(lo, 0)), float(hi) if np.isfinite(hi) else None], n=len(S),
                         S_A_p50_p90=np.percentile(sa, [50, 90]).tolist(),
                         share_w_D06_gt2=sh(lambda r: r["D06"] > 2), share_w_D03_gt2=sh(lambda r: r["D03"] > 2),
                         share_w_D0_gt2=sh(lambda r: r["D0"] > 2), share_w_SA_gt_tstar=sh(lambda r: r["S_A"] > t_SA)))
    res["recall_risk_tertiles"] = dict(tstar_S_A=t_SA, cuts=cuts.tolist(), rows=tert)
    # floor
    fl = json.loads((P.OUT / "p1_floor.json").read_text())
    allv = np.array([v for f in fl.values() for v in f["vals"]])
    res["floor"] = dict(segments=len(allv), images=len(fl), dperp_p50_p90_p99=np.percentile(allv[:, 0], [50, 90, 99]).tolist(),
                        abs_dpar_p50_p90=np.percentile(allv[:, 1], [50, 90]).tolist(),
                        share_above_tstar_S_A=float(np.mean(allv[:, 0] > t_SA)),
                        per_image_median_dperp_min_max=[float(min(np.median(np.array(f["vals"])[:, 0]) for f in fl.values())),
                                                        float(max(np.median(np.array(f["vals"])[:, 0]) for f in fl.values()))],
                        no037_dperp_p50_p90_p99=np.percentile(np.array([v for k, f in fl.items() if "adke_neel_037" not in k for v in f["vals"]])[:, 0], [50, 90, 99]).tolist())
    # te vs edge_pos (m pairs), adke_neel_037
    mm = [r for r in R if M(r)]
    res["m_te_vs_edgepos_gt2px"] = float(np.mean([abs(float(r["te_minus_edgepos"])) > 2 for r in mm]))
    med = {k.split("|")[1]: np.array(f["med_isd"]) for k, f in fl.items()}
    others = _unit_np(np.median(np.array([v for k, v in med.items() if k != "adke_neel_037"]), 0))
    ang = lambda x, y: float(np.degrees(np.arccos(np.clip(x @ y, -1, 1))))
    neutral = np.ones(3) / np.sqrt(3)
    ang_o = sorted(ang(v, others) for k, v in med.items() if k != "adke_neel_037")
    a37 = [r for r in Rall if r["image"] == "adke_neel_037"]
    ib37 = [r for r in a37 if r["type"] in ("i", "b")]
    w37 = np.array([float(r["w4"]) for r in ib37])
    res["adke_neel_037"] = dict(
        isd_median=med["adke_neel_037"].tolist(), pooled_isd_median_other45=others.tolist(),
        angle_to_pooled_deg=ang(med["adke_neel_037"], others), other_images_angle_to_pooled_deg_median_max=[float(np.median(ang_o)), ang_o[-1]],
        angle_to_neutral_deg=ang(med["adke_neel_037"], neutral),
        other_images_angle_to_neutral_deg_range=[min(ang(v, neutral) for k, v in med.items() if k != "adke_neel_037"),
                                                 max(ang(v, neutral) for k, v in med.items() if k != "adke_neel_037")],
        n_i=sum(r["type"] == "i" for r in a37), n_b=sum(r["type"] == "b" for r in a37), n_m=sum(r["type"] == "m" for r in a37),
        default_recall_weight_form_w=float((w37 * np.array([float(r["def_wrel"]) for r in ib37])).sum() / w37.sum()),
        default_recall_centre_w=float((w37 * np.array([float(r["def_hit"]) for r in ib37])).sum() / w37.sum()),
        default_relax_ib_continuous_w=float((w37 * np.array([float(r["def_relax"]) for r in ib37])).sum() / w37.sum()))
    (P.OUT / "p1_results.json").write_text(json.dumps(res, indent=1))
    print("written", P.OUT / "p1_results.json")


def _unit_np(v):
    return v / np.linalg.norm(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("z", "stats"):
        s = sub.add_parser(c)
        s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(z=cmd_z, stats=cmd_stats, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
