#!/usr/bin/env python3
"""d-perp study, Phase 2 (owner's Phase 2 review): Maxwell's cue S_A as a detector channel, theta (exploratory, post hoc),
and the re-tuned current statistic (fair baseline). Flag-gated: nothing here changes the working default.

    illumination_edge/run.sh dperp/p2x.py check [--workers 8]   # parity (re-tuned t = 2 == working default) + unit check
    illumination_edge/run.sh dperp/p2x.py run   [--workers 8]   # all grid arms on the 46 -> pairs.csv columns, masks
    illumination_edge/run.sh dperp/p2x.py eval                  # per-arm evaluation, LOIO + nested bootstrap -> p2x_results.json

Per-pixel statistics (channel_maps), the pair statistic's per-pixel analogue, at 8 orientations o (normal e_o = (sin, cos)
of o pi / 8, the material detector's convention):
  Delta_o(x) = the sigma-smoothed log channels at x - 2 sigma e_o minus x + 2 sigma e_o (map_coordinates, order 1, nearest,
               as the pair Delta); u_hat(x) = the per-pixel ISD map at x (normalised)
  d_perp_o, d_par_o as defs.py; S_A(x) = max_o d_perp_o (orientation = the argmax); theta(x) = atan2(d_perp, |d_par|) at
  o* = argmax_o |Delta_o| (the step's own orientation), whose ridge is |Delta_o*|. Invalid pixels (any channel <= 0 or
  >= 65000) get 0, as in the detector.
  fine pass: full resolution, sigma 4 (the s(4) scale). coarse pass: the current detector's coarse scale = half resolution
  (image and ISD by cv2.INTER_AREA, as material_edges.detect), sigma 6 (detector fine radius 4 : coarse radius 6), maps
  upsampled to full resolution as the detector does (bilinear; orientation through the doubled angle).
Channel (REPLACE, primary for S_A): material = fine ridge pixels (non-maximum suppression along the orientation, as
  material_edges.thin_edges) with statistic > t, inside the 7x7 dilation (snap 3) of the coarse edges = coarse ridge pixels
  with statistic > t in 8-connected pieces >= 10 px; then fine pieces < 10 px dropped. This is the current detector's own
  cleanup / minimum-size rule (material_edges.detect: coarse thin_edges with min_len 10, support dilation 7x7; H29:
  NMS candidates & support, 8-connected pieces >= min_len 10). For S_A the ridge is S_A itself (as the detector's D); for
  theta the ridge is the step magnitude |Delta_o*| (theta has no ridge of its own). No D, D_tex, texture scaling,
  allowance or D >= 8 skip.
OR: base material = H29 material (working default's) union the channel's material.
Re-tuned current: candidates_v2.material_h29 with only its fine-pass threshold (fine D after NMS > lo) set to t; coarse
  gate (lo 2 / hi 4) and the D >= 8 skip unchanged. t = 2 must reproduce the working default exactly.
Every arm then runs the working default's frozen H35-SB, subtraction (2 px) and soft map (p2.finish).
Grids: outputs/dperp/p2_grids.json (1, 2, 5, 10, 15, 20, 30, 43 % of |s(4)|-weighted i/b pairs; re-tuned 43 % = t 2).
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

sys.path.insert(0, str(P.IE / "study1"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

import common as C  # noqa: E402
import p0  # noqa: E402
import p2  # noqa: E402

N_ORIENT, SIG_F, SIG_C, SNAP, MIN_LEN = 8, 4.0, 6.0, 3, 10
FAMILIES = {"sa_rep": ("S_A", "REPLACE"), "sa_or": ("S_A", "OR"), "th_rep": ("theta", "REPLACE"), "th_or": ("theta", "OR"),
            "dre": ("D06", "RETUNE")}
XOUT = P.OUT / "arms_x"
ST8 = np.ones((3, 3))


def grids():
    G = json.loads((P.OUT / "p2_grids.json").read_text())
    return {k: [g["t"] for g in G[k]["grid"]] for k in ("S_A", "theta", "D06")}


def arm_names():
    G = grids()
    return [(f"{fam}_{j}", fam, G[stat][j]) for fam, (stat, _) in FAMILIES.items() for j in range(len(G[stat]))]


# ---------------------------------------------------------------- per-pixel maps
def channel_maps(img, isd, sigma):
    import importance as IM
    I = img.astype(np.float64)
    H, W = I.shape[:2]
    valid = np.all((I > 0) & (I < 65000), -1)
    Lc = [IM.smooth(np.log(np.maximum(I[..., c], 1.0)).astype(np.float32), sigma) for c in range(3)]
    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    best_sa = np.zeros((H, W), np.float32)
    best_sa_o = np.zeros((H, W), np.float32)
    best_mag = np.zeros((H, W), np.float32)
    best_mag_o = np.zeros((H, W), np.float32)
    th_at = np.zeros((H, W), np.float32)
    for o in range(N_ORIENT):
        ang = o * np.pi / N_ORIENT
        dy, dx = np.sin(ang) * 2 * sigma, np.cos(ang) * 2 * sigma
        d = [ndi.map_coordinates(Lc[c], [rr - dy, cc - dx], order=1, mode="nearest").astype(np.float64) -
             ndi.map_coordinates(Lc[c], [rr + dy, cc + dx], order=1, mode="nearest") for c in range(3)]
        dpar = sum(u[..., c] * d[c] for c in range(3))
        mag2 = sum(x * x for x in d)
        dperp = np.sqrt(np.maximum(mag2 - dpar ** 2, 0))
        mag = np.sqrt(mag2)
        up = dperp > best_sa
        best_sa[up], best_sa_o[up] = dperp[up], ang
        um = mag > best_mag
        best_mag[um], best_mag_o[um] = mag[um], ang
        th_at[um] = np.arctan2(dperp, np.abs(dpar))[um]
    for a in (best_sa, best_mag, th_at):
        a[~valid] = 0
    return dict(S_A=best_sa, S_A_o=best_sa_o, MAG=best_mag, MAG_o=best_mag_o, theta=th_at)


def coarse_maps(img, isd, sigma=SIG_C):
    H, W = img.shape[:2]
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    m = channel_maps(small, small_isd, sigma)
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    upo = lambda t: ((np.arctan2(up(np.sin(2 * t)), up(np.cos(2 * t))) / 2) % np.pi).astype(np.float32)
    return dict(S_A=up(m["S_A"]), S_A_o=upo(m["S_A_o"]), MAG=up(m["MAG"]), MAG_o=upo(m["MAG_o"]), theta=up(m["theta"]))


def nms(ridge, orient):
    """Local maxima of ridge along the orientation's normal (material_edges.thin_edges' suppression)."""
    H, W = ridge.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(orient), np.cos(orient)
    a = ndi.map_coordinates(ridge, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(ridge, [rr - dy, cc - dx], order=1, mode="nearest")
    return (ridge >= a) & (ridge >= b) & (ridge > 0)


def min_len(mask, n=MIN_LEN):
    lab, k = ndi.label(mask, structure=ST8)
    if not k:
        return mask
    ln = np.bincount(lab.ravel(), minlength=k + 1)
    ln[0] = 0
    return mask & (ln >= n)[lab]


class Channel:
    """Thresholdable channel for one statistic on one image (maps computed once)."""

    def __init__(self, fine, coarse, stat):
        rk, ok = ("S_A", "S_A_o") if stat == "S_A" else ("MAG", "MAG_o")
        self.f_val, self.c_val = fine[stat], coarse[stat]
        self.f_ridge = nms(fine[rk], fine[ok])
        self.c_ridge = nms(coarse[rk], coarse[ok])

    def material(self, t):
        ce = min_len(self.c_ridge & (self.c_val > t))
        support = cv2.dilate(ce.astype(np.uint8), np.ones((2 * SNAP + 1,) * 2, np.uint8)) > 0
        return min_len(self.f_ridge & (self.f_val > t) & support)


class Retune:
    """candidates_v2.material_h29 with the fine-pass threshold lo = t (detect_parts computed once)."""

    def __init__(self, img, isd):
        import material_u1 as MU
        r = MU.detect_parts(img, isd, alpha=0.06)
        fine = r["fine"]
        self.support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        S, T = fine["strength"], fine["theta"]
        H, W = S.shape
        rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
        a = ndi.map_coordinates(S, [rr + np.sin(T), cc + np.cos(T)], order=1, mode="nearest")
        b = ndi.map_coordinates(S, [rr - np.sin(T), cc - np.cos(T)], order=1, mode="nearest")
        self.nmsv = S * ((S >= a) & (S >= b))
        self.f16 = r["fine_strength"].astype(np.float16).astype(np.float32)

    def material(self, t):
        import material_u1 as MU
        pre = (self.nmsv > t) & (self.support | (self.f16 >= MU.H29_SKIP))
        return min_len(pre, MU.MIN_LEN)


# ---------------------------------------------------------------- jobs
def _check_one(job):
    cv2.setNumThreads(1)
    import walkthrough as W
    setname, stem = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    d = np.load(P.OUT / "default" / f"{stem}.npz")
    rt = Retune(img, isd)
    m2 = rt.material(2.0)
    eq = bool(np.array_equal(m2, d["material_h29"]))
    il, m1, _ = p2.finish(img, isd, raw, gw, m2)
    eq_il = bool(np.array_equal(il, d["illum"]))
    # unit check: per-pixel fine S_A, max over the pair's edge zone, vs the pair S_A (scale-4 step at te)
    fine = channel_maps(img, isd, SIG_F)
    cfg = P.set_config(setname)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    R = p0.read_pairs_csv()
    out = []
    H, Wd = img.shape[:2]
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - float(D[t]["edge_pos"])) <= 2
        if sel.any():
            out.append((float(fine["S_A"][zr[sel], zc[sel]].max()), float(R[(setname, stem, t)]["S_A"]),
                        float(fine["theta"][zr[sel], zc[sel]].max()), float(R[(setname, stem, t)]["theta"])))
    return stem, eq, eq_il, out


def cmd_check(a):
    P.check_frozen()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_check_one, P.all_jobs()))
    from scipy.stats import spearmanr
    v = np.array([x for r in res for x in r[3]])
    chk = dict(retune_t2_material_equals_default=sum(r[1] for r in res), retune_t2_illum_equals_default=sum(r[2] for r in res),
               images=len(res), pairs=len(v),
               unit_S_A_pixel_zone_max_vs_pair=dict(spearman=float(spearmanr(v[:, 0], v[:, 1])[0]),
                                                    median_ratio=float(np.median(v[:, 0] / np.maximum(v[:, 1], 1e-9)))),
               unit_theta_pixel_zone_max_vs_pair=dict(spearman=float(spearmanr(v[:, 2], v[:, 3])[0]),
                                                      median_ratio=float(np.median(v[:, 2] / np.maximum(v[:, 3], 1e-9)))))
    (P.OUT / "p2x_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))


def _run_one(job):
    cv2.setNumThreads(1)
    setname, stem, arms = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    d = np.load(P.OUT / "default" / f"{stem}.npz")
    h29 = d["material_h29"].astype(bool)
    fine, coarse = channel_maps(img, isd, SIG_F), coarse_maps(img, isd)
    ch = {"S_A": Channel(fine, coarse, "S_A"), "theta": Channel(fine, coarse, "theta")}
    del fine, coarse
    rt = Retune(img, isd)
    rows = {}
    store, stats = {}, {}
    for name, fam, t in arms:
        stat, mode = FAMILIES[fam]
        if mode == "RETUNE":
            base = rt.material(t)
            chm = None
        else:
            chm = ch[stat].material(t)
            base = chm if mode == "REPLACE" else (h29 | chm)
        il, m1, _ = p2.finish(img, isd, raw, gw, base)
        store[f"{name}__illum"] = np.packbits(il)
        store[f"{name}__base"] = np.packbits(base)
        stats[name] = dict(base_px=int(base.sum()), channel_px=int(chm.sum()) if chm is not None else None, illum_px=int(il.sum()))
        for t_, x in p2.cells(setname, stem, il, gw).items():
            r = rows.setdefault(t_, dict(set=setname, image=stem, t=t_))
            for k in ("wrel", "wrel_long", "relax", "relax_long", "hit"):
                r[f"{name}_{k}"] = int(x[k]) if isinstance(x[k], bool) else x[k]
    XOUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(XOUT / f"{stem}.npz", shape=np.array(raw.shape), **store)
    return stem, list(rows.values()), stats


def cmd_run(a):
    P.check_frozen()
    arms = arm_names()
    jobs = [(s, st, arms) for s, st in P.all_jobs()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_run_one, jobs))
    p0.merge_pairs_csv([r for _, rr, _ in res for r in rr])
    tot = {}
    for _, _, st in res:
        for n, s in st.items():
            e = tot.setdefault(n, dict(base_px=0, channel_px=0, illum_px=0))
            for k in e:
                e[k] += s[k] or 0
    (P.OUT / "p2x_run.json").write_text(json.dumps(dict(arms=[dict(name=n, family=f, t=t) for n, f, t in arms], totals=tot), indent=1))
    print("arms", len(arms), "images", len(res))


# ---------------------------------------------------------------- evaluation
LAM, NB, SEED = 0.25, 2000, 0


def per_image_sums(arms_of_family):
    """For each image: B (sum w over i/b), E (sum w over m), and per arm and form the numerators (and the default's)."""
    R = list(p0.read_pairs_csv().values())
    imgs = sorted({r["image"] for r in R})
    ix = {s: i for i, s in enumerate(imgs)}
    n, K = len(imgs), len(arms_of_family)
    B, E = np.zeros(n), np.zeros(n)
    A0, C0 = {f: np.zeros(n) for f in p2.FORMS}, {f: np.zeros(n) for f in p2.FORMS}
    A, Cm = {f: np.zeros((n, K)) for f in p2.FORMS}, {f: np.zeros((n, K)) for f in p2.FORMS}
    for r in R:
        i, w = ix[r["image"]], float(r["w4"])
        ib, m = r["type"] in ("i", "b"), r["type"] == "m"
        B[i] += w * ib
        E[i] += w * m
        for f, (fr, fc) in p2.FORMS.items():
            if ib:
                A0[f][i] += w * float(r[f"def_{fr}"])
                for k, a in enumerate(arms_of_family):
                    A[f][i, k] += w * float(r[f"{a}_{fr}"])
            if m:
                C0[f][i] += w * float(r[f"def_{fc}"])
                for k, a in enumerate(arms_of_family):
                    Cm[f][i, k] += w * float(r[f"{a}_{fc}"])
    return imgs, B, E, A0, C0, A, Cm


def loio(mult, B, E, A0, C0, A, Cm, lam=LAM):
    """Out-of-sample pooled deltas under leave-one-image-out selection by pass/fail D(lam); mult = image multiplicities.
    Returns per form (drec, dcon) of the out-of-sample assembly, and the selected arm index per image (-1 = absent)."""
    pf = "pass/fail"
    dA, dC = A[pf] - A0[pf][:, None], Cm[pf] - C0[pf][:, None]
    TB, TE = (mult * B).sum(), (mult * E).sum()
    TA, TC = (mult[:, None] * dA).sum(0), (mult[:, None] * dC).sum(0)
    sel = np.full(len(B), -1)
    for j in np.flatnonzero(mult > 0):
        b_, e_ = TB - mult[j] * B[j], TE - mult[j] * E[j]
        Dk = (TA - mult[j] * dA[j]) / b_ - lam * (TC - mult[j] * dC[j]) / e_
        sel[j] = int(np.argmax(Dk))
    out = {}
    jj = np.flatnonzero(mult > 0)
    for f in p2.FORMS:
        da = (A[f][jj, sel[jj]] - A0[f][jj]) * mult[jj]
        dc = (Cm[f][jj, sel[jj]] - C0[f][jj]) * mult[jj]
        out[f] = (da.sum() / TB, dc.sum() / TE)
    return out, sel


def full_select(B, E, A0, C0, A, Cm, lam=LAM):
    pf = "pass/fail"
    D = (A[pf] - A0[pf][:, None]).sum(0) / B.sum() - lam * (Cm[pf] - C0[pf][:, None]).sum(0) / E.sum()
    return int(np.argmax(D)), D


def cmd_eval(a):
    arms = arm_names()
    G = grids()
    fams = {}
    for name, fam, t in arms:
        fams.setdefault(fam, []).append((name, t))
    res = dict(per_arm={}, loio={}, grids=G)
    for name, fam, t in arms:
        print("eval", name, flush=True)
        e = p2.evaluate(name)
        e["family"], e["t"] = fam, t
        res["per_arm"][name] = e
    rng = np.random.default_rng(SEED)
    data = {}
    for fam, lst in fams.items():
        imgs, B, E, A0, C0, A, Cm = per_image_sums([n for n, _ in lst])
        data[fam] = (B, E, A0, C0, A, Cm)
    n = len(imgs)
    M = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=NB).astype(np.float64)])
    oos = {fam: {f: {"drec": [], "dcon": []} for f in p2.FORMS} for fam in fams}
    sels = {}
    for b in range(len(M)):
        for fam in fams:
            o, sel = loio(M[b], *data[fam])
            for f in p2.FORMS:
                oos[fam][f]["drec"].append(o[f][0])
                oos[fam][f]["dcon"].append(o[f][1])
            if b == 0:
                sels[fam] = sel
    for fam, lst in fams.items():
        e = dict(thresholds=[t for _, t in lst], arms=[nm for nm, _ in lst])
        k_full, Dfull = full_select(*data[fam])
        e["selected_on_dev_full46"] = dict(index=k_full, arm=lst[k_full][0], t=lst[k_full][1], label="selected on dev",
                                           D025_in_sample_by_arm=[float(x) for x in Dfull])
        e["loio_selected_counts"] = {lst[k][0]: int((sels[fam] == k).sum()) for k in range(len(lst))}
        for f in p2.FORMS:
            dr, dc = np.array(oos[fam][f]["drec"]), np.array(oos[fam][f]["dcon"])
            e[f] = dict(d_recall=p2.ci(dr), d_conf=p2.ci(dc), **{f"D({lam})": p2.ci(dr - lam * dc) for lam in p2.LAMS})
            if fam != "dre":
                r2, c2 = np.array(oos["dre"][f]["drec"]), np.array(oos["dre"][f]["dcon"])
                e[f]["D(0.25)_minus_retuned"] = p2.ci((dr - 0.25 * dc) - (r2 - 0.25 * c2))
                e[f]["D(0.5)_minus_retuned"] = p2.ci((dr - 0.5 * dc) - (r2 - 0.5 * c2))
        pfD = e["pass/fail"]
        lo25, lo5 = pfD["D(0.25)"][1], pfD["D(0.5)"][1]
        e["outcome_vs_working_default"] = ("adopted (robust)" if lo25 > 0 and lo5 > 0 else "adopted (recall-first only)" if lo25 > 0
                                           else "not adopted")
        res["loio"][fam] = e
    (P.OUT / "p2x_results.json").write_text(json.dumps(res, indent=1))
    for fam, e in res["loio"].items():
        print(fam, FAMILIES[fam], "oos pass/fail D(0.25)", e["pass/fail"]["D(0.25)"], e["outcome_vs_working_default"],
              "full-46 selection", e["selected_on_dev_full46"]["t"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "run"):
        s = sub.add_parser(c)
        s.add_argument("--workers", type=int, default=8)
    sub.add_parser("eval")
    a = ap.parse_args()
    dict(check=cmd_check, run=cmd_run, eval=cmd_eval)[a.cmd](a)


if __name__ == "__main__":
    main()
