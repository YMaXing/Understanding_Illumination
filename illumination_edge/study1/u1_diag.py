#!/usr/bin/env python3
"""Phase 1.1: U1 diagnostic (ISD-uncertainty allowance). Descriptive; no detector change.

    illumination_edge/run.sh study1/u1_diag.py compute [--workers 5]
    illumination_edge/run.sh study1/u1_diag.py report
    illumination_edge/run.sh study1/u1_diag.py blockers        # which stage keeps each target out of the material mask
    illumination_edge/run.sh study1/u1_diag.py blockers --groups i_hit --out blockers_i.json   # the same for the 397 hit i pairs
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 geometry/dedicated/.venv/bin/python illumination_edge/study1/plots.py u1
        (figures; matplotlib is not in the detector environment, so the figures are drawn from the JSON in another one)

Targets (outputs/study1/targets.json, plus cb26): i_hit (397 hit i pairs, the shadow reference), lightness56 (the 56
lightness-like m confusions of the default), cb26 (the 26 dev P-COLOURBLIND m confusions of frozen step - material,
walkthrough/desc_dev_frozen.json; 23 are in the 56), b_all (28 b pairs, context). Boundary point: targets.crossing on the
default's illumination mask (hit pairs) or raw step (else).

Per image (fine pass of the material detector: radius 4, guard 1.5, 8 orientations, material_edges' own noise model,
alpha = 0 so the raw gaps are kept; study1/material_u1.boundary_strength(keep_all)):
  theta(p)     arccos(|n . (1,1,1)/sqrt3|), n the unit ISD, in degrees; per-image histogram over valid pixels
  sigma_n(p)   angular spread of n within radius 8 px: sqrt(2 (1 - |mean n|)) (small-angle form of the RMS angle to the
               mean direction), n sign-fixed to a positive component sum (common.unit), degrees
Per pair, at its boundary pixel:
  o*           orientation maximising D_mu (at alpha = 0: dperp_o / sqrt(floor^2 + T_o / 4))
  eps          dperp / |dpar| at o*  (prompt 1.1: the sideways leak of a shadow; for an m pair the same ratio)
  eps_par      dperp / |dpar| at the orientation maximising |dpar| (across-edge orientation; robustness)
  alpha_star   max over orientations of (dperp_o - lo * den_o) / |dpar_o|, lo = 2: the largest alpha at which the
               fine D_mu still reaches lo at this pixel (D_tex, hysteresis, coarse gating and H29 ignored). The pixel is a
               fine material candidate at alpha iff alpha < alpha_star. alpha_star_2px: its max within 2 px (the removal
               radius).
  Dtex_max     max over orientations of D_tex (unchanged by alpha); theta, sigma_n at the pixel
Summaries: Q90 / Q95 / Q99 of eps over i_hit; fraction of the 56 (and cb26) above each; AUC (eps, m vs i) and the
overlap coefficient of the two eps distributions (OVL on 40 log-spaced bins); P0 (Study 1e per-image alpha, k = 1 and 1.5,
'both' and 'tighten'): fraction of the 56 with eps > alpha_img and of i_hit with eps > alpha_img; the alpha sweep on
alpha_star; Spearman rho(eps, sigma_n) over i_hit (pooled and mean within-image), with image-bootstrap CIs (2000, seed 0).
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import s1common as S

import cv2
import numpy as np

import common as C

OUT = S.OUT / "u1_diag"
LO, FLOOR = 2.0, 0.03
GROUPS = ("i_hit", "lightness56", "cb26", "b_all")


def cb26_targets():
    import targets as TG
    recs = json.loads((C.ROOT / "walkthrough" / "desc_dev_frozen.json").read_text())["recs"]
    ts = {str(r["t"]) for r in recs if r["type"] == "m" and r.get("failure") == "precision" and r.get("class") == "P-COLOURBLIND"}
    R = {r["t"]: r for r in S.records()}
    out, cache = [], {}
    for t in sorted(ts):
        r = R[t]
        s = r["image"]
        if s not in cache:
            cache[s] = (np.load(S.DEFAULT_DET / "h29_h35sb" / f"{s}.npz")["illum"].astype(bool), np.load(S.RAW_DIR / f"{s}.npz")["illum"].astype(bool))
        e, src = TG.relevant_edge(r, *cache[s])
        x = TG.crossing(r, e)
        out.append(dict({k: r.get(k) for k in TG.KEEP}, boundary=dict(x, src=src if x["src"] != "midpoint" else "midpoint")))
    return out


def sigma_n_map(isd, radius=8):
    n = C.unit(isd.astype(np.float64))                       # float64 throughout: 1 - |mean n| is ~1e-7 here
    r = radius
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= r * r).astype(np.float64)
    k /= k.sum()
    m = np.stack([cv2.filter2D(np.ascontiguousarray(n[..., c]), cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT) for c in range(3)], -1)
    R = np.clip(np.linalg.norm(m, axis=-1), 0, 1)
    return np.degrees(np.sqrt(2 * (1 - R)))


def _image(job):
    cv2.setNumThreads(1)
    import material_u1 as MU
    stem, pairs = job
    img, isd, _, _ = S.load_inputs(stem)
    bs = MU.boundary_strength(img, isd, 4.0, 8, 0.0, FLOOR, guard=1.5, noise=C.ME.estimate_noise(img), keep_all=True)
    A = bs["all"]
    dmu, dpar, T, Dmu, Dtex = (np.stack(A[k]) for k in ("dmu", "dpar", "T", "Dmu", "Dtex"))     # (8, H, W)
    den = np.sqrt(FLOOR ** 2 + T / 4)
    apar = np.maximum(np.abs(dpar), 1e-6)
    astar = np.max((dmu - LO * den) / apar, 0)                                                    # (H, W)
    astar2 = cv2.dilate(astar, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    u = C.unit(isd.astype(np.float64))
    theta = np.degrees(np.arccos(np.clip(np.abs(u.sum(-1)) / np.sqrt(3), 0, 1)))
    sn = sigma_n_map(isd)
    valid = bs["valid"]
    hist = np.histogram(theta[valid], bins=np.arange(0, 30.5, 0.5))[0].tolist()
    rows = []
    for g, q in pairs:
        r, c = q["boundary"]["r"], q["boundary"]["c"]
        o = int(np.argmax(Dmu[:, r, c]))
        op = int(np.argmax(np.abs(dpar[:, r, c])))
        rows.append(dict(group=g, t=q["t"], image=stem, type=q["type"], src=q["boundary"]["src"], r=r, c=c,
                         eps=float(dmu[o, r, c] / apar[o, r, c]), eps_par=float(dmu[op, r, c] / apar[op, r, c]),
                         dpar_abs=float(np.abs(dpar[op, r, c])), dperp=float(dmu[o, r, c]),
                         alpha_star=float(astar[r, c]), alpha_star_2px=float(astar2[r, c]), Dtex_max=float(Dtex[:, r, c].max()),
                         theta=float(theta[r, c]), sigma_n=float(sn[r, c]), valid=bool(valid[r, c])))
    th = dict(median=float(np.median(theta[valid])), q10=float(np.percentile(theta[valid], 10)), q90=float(np.percentile(theta[valid], 90)),
              sigma_n_median=float(np.median(sn[valid])), sigma_n_q90=float(np.percentile(sn[valid], 90)))
    return stem, rows, hist, th


def cmd_compute(a):
    T = json.loads((S.OUT / "targets.json").read_text())
    T["cb26"] = cb26_targets()
    per = {s: [] for s in S.DEV_STEMS}
    for g in GROUPS:
        for q in T[g]:
            per[q["image"]].append((g, q))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, hists, ths = [], {}, {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, rr, h, th in ex.map(_image, [(s, per[s]) for s in S.DEV_STEMS]):
            rows += rr
            hists[stem], ths[stem] = h, th
            print(stem, len(rr), th, flush=True)
    (OUT / "pairs.json").write_text(json.dumps(dict(rows=rows, theta_hist=hists, theta_bins=np.arange(0, 30.5, 0.5).tolist(), theta_img=ths,
                                                    cb26=[q["t"] for q in T["cb26"]]), indent=0))


# ---------------------------------------------------------------- blockers
BLOCK = ("fine D < lo", "not an NMS candidate", "coarse gating (no support, fine < 8)", "piece < 10 px", "released by H35-SB",
         "in final material (should not happen)")


def _blockers(job):
    """First stage, at the frozen alpha 0.06, at which no material pixel survives within 2 px of the boundary pixel."""
    cv2.setNumThreads(1)
    import material_u1 as MU
    from scipy import ndimage as ndi
    stem, pairs = job
    img, isd, _, _ = S.load_inputs(stem)
    mat29, _, P = MU.material_h29(img, isd, alpha=0.06, return_parts=True)
    fine = P["fine"]
    Sx, T = fine["strength"], fine["theta"]
    H, W = Sx.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    a = ndi.map_coordinates(Sx, [rr + np.sin(T), cc + np.cos(T)], order=1, mode="nearest")
    b = ndi.map_coordinates(Sx, [rr - np.sin(T), cc - np.cos(T)], order=1, mode="nearest")
    fcand = (Sx * ((Sx >= a) & (Sx >= b))) > MU.LO
    support = cv2.dilate(P["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    gated = fcand & (support | (P["fine_strength"].astype(np.float16).astype(np.float32) >= MU.H29_SKIP))
    final = np.load(S.DEFAULT_DET / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool)
    assert np.array_equal(mat29 & final, final)
    yy, xx = np.mgrid[-2:3, -2:3]
    disk = (yy ** 2 + xx ** 2) <= 4
    out = []
    for g, q in pairs:
        r, c = q["boundary"]["r"], q["boundary"]["c"]
        win = lambda m: bool((m[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] & disk[max(2 - r, 0):5 - max(r + 3 - H, 0), max(2 - c, 0):5 - max(c + 3 - W, 0)]).any())
        stages = [win(Sx >= MU.LO), win(fcand), win(gated), win(mat29), win(final)]
        k = stages.index(False) if False in stages else 5
        out.append(dict(group=g, t=q["t"], image=stem, blocker=BLOCK[k], fine_D_max=float(Sx[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].max()),
                        coarse_support=win(support)))
    return out


def cmd_blockers(a):
    T = json.loads((S.OUT / "targets.json").read_text())
    T["cb26"] = cb26_targets()
    groups = tuple(a.groups.split(","))
    per = {s: [] for s in S.DEV_STEMS}
    for g in groups:
        for q in T[g]:
            per[q["image"]].append((g, q))
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for rr in ex.map(_blockers, [(s, per[s]) for s in S.DEV_STEMS if per[s]]):
            rows += rr
    summ = {g: {bk: sum(r["blocker"] == bk for r in rows if r["group"] == g) for bk in BLOCK} for g in groups}
    for g in groups:
        G = [r for r in rows if r["group"] == g]
        summ[g]["n"] = len(G)
        summ[g]["fine D >= lo within 2 px"] = sum(r["blocker"] != BLOCK[0] for r in G)
        summ[g]["per_image_fine_D_ge_lo"] = {s: f"{sum(r['blocker'] != BLOCK[0] for r in G if r['image'] == s)} / {sum(r['image'] == s for r in G)}"
                                             for s in S.DEV_STEMS}
    (OUT / a.out).write_text(json.dumps(dict(groups=groups, summary=summ, rows=rows), indent=1))
    print(json.dumps(summ, indent=1))


# ---------------------------------------------------------------- report
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    from scipy.stats import rankdata
    rk = rankdata(np.concatenate([pos, neg]))                  # average ranks for ties
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ovl(x, y, nb=40):
    lo, hi = np.log(max(min(np.min(x), np.min(y)), 1e-4)), np.log(max(np.max(x), np.max(y)))
    b = np.linspace(lo, hi, nb + 1)
    hx = np.histogram(np.log(np.maximum(x, 1e-4)), b)[0] / len(x)
    hy = np.histogram(np.log(np.maximum(y, 1e-4)), b)[0] / len(y)
    return float(np.minimum(hx, hy).sum())


def boot_img(rows_by_img, stat, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    ims = list(rows_by_img)
    v = []
    for _ in range(reps):
        pick = rng.choice(ims, len(ims))
        R = [x for s in pick for x in rows_by_img[s]]
        try:
            v.append(stat(R))
        except Exception:
            pass
    v = np.array([x for x in v if np.isfinite(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def cmd_report(a):
    from scipy.stats import spearmanr
    D = json.loads((OUT / "pairs.json").read_text())
    rows = D["rows"]
    G = {g: [r for r in rows if r["group"] == g] for g in GROUPS}
    ev = lambda g, k="eps": np.array([r[k] for r in G[g]])
    by_img = {s: [r for r in rows if r["image"] == s] for s in S.DEV_STEMS}
    out, L = {}, []
    ei = ev("i_hit")
    Q = {q: float(np.percentile(ei, q)) for q in (90, 95, 99)}
    out["eps_i_quantiles"] = Q
    out["eps_quantiles"] = {g: {q: float(np.percentile(ev(g), q)) for q in (5, 25, 50, 75, 95)} for g in GROUPS}
    for g in ("lightness56", "cb26", "b_all"):
        x = ev(g)
        out[g] = dict(n=len(x), above_Q={q: int((x > v).sum()) for q, v in Q.items()},
                      auc_vs_i=auc(x, ei), ovl_vs_i=ovl(x, ei),
                      auc_ci=boot_img({s: [r for r in rr if r["group"] in (g, "i_hit")] for s, rr in by_img.items()},
                                      lambda R: auc([r["eps"] for r in R if r["group"] == g], [r["eps"] for r in R if r["group"] == "i_hit"])),
                      auc_par=auc(ev(g, "eps_par"), ev("i_hit", "eps_par")),
                      above_Q95_per_image={s: int(sum(r["eps"] > Q[95] for r in G[g] if r["image"] == s)) for s in S.DEV_STEMS})
    # P0: Study 1e per-image alpha
    E = json.loads((C.OUT / "study1e" / "data.json").read_text())["alphas"]
    P0 = {}
    for k in ("1.0", "1.5"):
        for arm in ("both", "tighten"):
            al = {s: (min(E[f"dev|{s}"][k], 0.06) if arm == "tighten" else E[f"dev|{s}"][k]) for s in S.DEV_STEMS}
            P0[f"k{k}_{arm}"] = dict(alpha=al, **{g: int(sum(r["eps"] > al[r["image"]] for r in G[g])) for g in GROUPS},
                                     **{f"{g}_astar": int(sum(r["alpha_star"] > al[r["image"]] for r in G[g])) for g in GROUPS})
    out["P0"] = P0
    # alpha sweep on alpha_star (fine D_mu >= lo at the boundary pixel / within 2 px)
    alphas = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    out["sweep"] = {f"{al:.2f}": {f"{g}{suf}": int(sum(r[k] > al for r in G[g])) for g in GROUPS
                                  for suf, k in (("", "alpha_star"), ("_2px", "alpha_star_2px"))} for al in alphas}
    # correlation eps vs sigma_n on i_hit
    rho = lambda R: spearmanr([r["eps"] for r in R], [r["sigma_n"] for r in R])[0]
    ib = {s: [r for r in rr if r["group"] == "i_hit"] for s, rr in by_img.items()}
    within = [rho(R) for R in ib.values() if len(R) >= 8]
    out["rho_eps_sigma_n"] = dict(pooled=float(rho(G["i_hit"])), ci=boot_img(ib, rho),
                                  within_mean=float(np.nanmean(within)), within=[float(x) for x in within],
                                  pooled_56=float(rho(G["lightness56"])))
    out["rho_eps_theta_i"] = float(spearmanr(ev("i_hit"), ev("i_hit", "theta"))[0])
    out["rho_eps_dpar_i"] = float(spearmanr(ev("i_hit"), ev("i_hit", "dpar_abs"))[0])
    out["theta_at_boundary"] = {g: {q: float(np.percentile(ev(g, "theta"), q)) for q in (10, 50, 90)} for g in GROUPS}
    out["tan_theta_56_median"] = float(np.median(np.tan(np.radians(ev("lightness56", "theta")))))
    out["sigma_n_at_boundary"] = {g: {q: float(np.percentile(ev(g, "sigma_n"), q)) for q in (10, 50, 90)} for g in GROUPS}
    out["theta_img"] = D["theta_img"]
    out["n_invalid_boundary_px"] = {g: int(sum(not r["valid"] for r in G[g])) for g in GROUPS}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))

    print(json.dumps({k: v for k, v in out.items() if k not in ("theta_img",)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--workers", type=int, default=5)
    sub.add_parser("report")
    bl = sub.add_parser("blockers")
    bl.add_argument("--workers", type=int, default=5)
    bl.add_argument("--groups", default="lightness56,cb26", help="comma-separated: lightness56, cb26, i_hit, b_all")
    bl.add_argument("--out", default="blockers.json")
    a = ap.parse_args()
    {"compute": cmd_compute, "report": cmd_report, "blockers": cmd_blockers}[a.cmd](a)


if __name__ == "__main__":
    main()
