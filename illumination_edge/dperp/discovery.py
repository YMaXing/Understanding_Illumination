#!/usr/bin/env python3
"""Discovery: cues beyond d-perp (owner; read-only, pair level, aggregates only). DISCOVERY, NOT ADOPTION-ELIGIBLE.

    illumination_edge/run.sh dperp/discovery.py cues [--workers 8]   # per-pair cues -> pairs.csv columns disc_*
    illumination_edge/run.sh dperp/discovery.py report               # -> outputs/dperp/discovery.json, markdown on stdout

Geometry per pair: crossing X = A + edge_pos u (u = unit A->B; the boundary normal is taken as u, the direction the pair
crosses the boundary); u_hat = the per-pixel ISD at X (bilinear, normalised). Profiles sample the unsmoothed log-RGB at
t in [-12, 12] (step 0.5) along u, averaged over the three parallel lines at -1 / 0 / +1 px along the boundary.
  disc_r      sharpness r = |s(2)| / |s(8)| from the stored descriptors (w2 / w8)
  disc_width  10-90 % transition width (px) of the along-ISD profile a(t) = p(t).u_hat: far levels = medians over
              |t| in [8, 12]; f = (a - L-) / (L+ - L-); t50 = argmin |f - 0.5| within |t| <= 4; t10 = the last t <= t50 with
              f < 0.1 and t90 = the first t >= t50 with f > 0.9 (linear interpolation); undefined if |L+ - L-| < 0.05
  disc_corr   profile shape: Pearson correlation over t of a(t) and the ISD-perpendicular profile projected on its own net
              change direction (perp(+far) - perp(-far)), times sign(L+ - L-): > 0 when the two transitions co-locate
  disc_R      along-edge consistency: mean resultant length of the 2-D direction of the in-plane step over the raw step
              contour pixels within 10 px (8-connected geodesic) of the raw pixel nearest X (<= 3 px from X, else undefined;
              >= 5 pixels required). Per contour pixel q: the scale-4 step of the S_A construction (sigma-4 log channels at
              q +- 8 n_q, n_q = the sigma-2 log-luma gradient direction, so the step runs dark -> bright), its component
              perpendicular to u_hat(q), expressed in a basis of the plane perpendicular to u_hat(X)
  disc_off    offset ratio d_perp(gap 8) / d_perp(gap 1.5) at fixed half-disk radius 12 at the crossing pixel, normal u:
              the detector's noise-weighted side means (material_edges weights) over the disk pixels with s > g and s < -g
              [flag: "diagnostic 2c" is not defined in the prompts, DECISIONS.md or walkthrough/; this definition is mine]
  theta       reference (pairs.csv)
"""

import argparse
import json
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import p0

NB, SEED = 2000, 0


def _bil(F, pts):
    return ndi.map_coordinates(F, [pts[:, 0], pts[:, 1]], order=1, mode="nearest")


def _cues_one(job):
    cv2.setNumThreads(1)
    import defs as DF
    import importance as IM
    setname, stem = job
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    H, W = img.shape[:2]
    I = img.astype(np.float64)
    p = np.log(np.maximum(I, 1.0))
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64)
    isd_u = C.unit(isd)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    Lc = DF.channel_logs(img, 4.0)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    noise = C.ME.estimate_noise(img)
    valid = np.all((I > 0) & (I < 65000), -1)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    wgt = inv / inv[valid].mean()
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    rp = np.argwhere(raw)
    rows = []
    for q in cfg["pairs"]:
        t = str(q["t"])
        if q["image"] != stem or t not in D:
            continue
        r = D[t]
        a = np.array([float(q["a_row"]), float(q["a_col"])])
        b = np.array([float(q["b_row"]), float(q["b_col"])])
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        v = np.array([u[1], -u[0]])
        X = a + float(r["edge_pos"]) * u
        uh = C.unit(np.array([float(_bil(isd[..., c], X[None])[0]) for c in range(3)]))
        e = dict(set=setname, image=stem, t=t, disc_r=float(r["w2"]) / max(float(r["w8"]), 1e-9))
        # profiles (3 parallel lines)
        ts = np.arange(-12, 12.0001, 0.5)
        prof = np.mean([np.stack([_bil(p[..., c], X[None] + ts[:, None] * u[None] + o * v[None]) for c in range(3)], 1) for o in (-1, 0, 1)], 0)
        al = prof @ uh
        perp = prof - al[:, None] * uh[None]
        lo, hi = np.abs(ts) >= 8, np.abs(ts) <= 12
        Lm, Lp = np.median(al[(ts <= -8)]), np.median(al[(ts >= 8)])
        step = Lp - Lm
        e["disc_width"] = None
        if abs(step) >= 0.05:
            f = (al - Lm) / step
            cen = np.abs(ts) <= 4
            i50 = int(np.flatnonzero(cen)[np.argmin(np.abs(f[cen] - 0.5))])
            k10 = next((k for k in range(i50, -1, -1) if f[k] < 0.1), None)        # first sample below 10 % going back
            k90 = next((k for k in range(i50, len(ts)) if f[k] > 0.9), None)       # first sample above 90 % going forward
            if k10 is not None and k90 is not None and k10 < i50 <= k90 and k90 > 0:
                t10 = ts[k10] + (0.1 - f[k10]) / max(f[k10 + 1] - f[k10], 1e-9) * 0.5
                t90 = ts[k90 - 1] + (0.9 - f[k90 - 1]) / max(f[k90] - f[k90 - 1], 1e-9) * 0.5
                e["disc_width"] = float(abs(t90 - t10))
        dperp_vec = np.median(perp[ts >= 8], 0) - np.median(perp[ts <= -8], 0)
        nrm = np.linalg.norm(dperp_vec)
        e["disc_corr"] = None
        if nrm > 1e-9 and np.std(al) > 1e-9:
            ps = perp @ (dperp_vec / nrm)
            if np.std(ps) > 1e-12:
                e["disc_corr"] = float(np.corrcoef(al, ps)[0, 1] * np.sign(step if step != 0 else 1))
        # along-edge consistency on the raw contour
        e["disc_R"] = None
        e["disc_R_npx"] = 0
        if len(rp):
            dd = np.hypot(rp[:, 0] - X[0], rp[:, 1] - X[1])
            j = int(np.argmin(dd))
            if dd[j] <= 3:
                seed = tuple(rp[j])
                dist = {seed: 0}
                dq = deque([seed])
                while dq:
                    rr, cc = dq.popleft()
                    if dist[(rr, cc)] >= 10:
                        continue
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nb = (rr + dr, cc + dc)
                            if nb not in dist and 0 <= nb[0] < H and 0 <= nb[1] < W and raw[nb]:
                                dist[nb] = dist[(rr, cc)] + 1
                                dq.append(nb)
                px = np.array(list(dist.keys()), np.float64)
                if len(px) >= 5:
                    g = np.stack([gy[px[:, 0].astype(int), px[:, 1].astype(int)], gx[px[:, 0].astype(int), px[:, 1].astype(int)]], 1)
                    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
                    dl = np.stack([_bil(Lc[c], px + 8 * g) - _bil(Lc[c], px - 8 * g) for c in range(3)], 1)
                    uq = isd_u[px[:, 0].astype(int), px[:, 1].astype(int)]
                    dperp_q = dl - (dl * uq).sum(1, keepdims=True) * uq
                    nn = np.ones(3) / np.sqrt(3)
                    e1 = C.unit(nn - (nn @ uh) * uh)
                    e2 = np.cross(uh, e1)
                    ang = np.arctan2(dperp_q @ e2, dperp_q @ e1)
                    e["disc_R"] = float(np.abs(np.mean(np.exp(1j * ang))))
                    e["disc_R_npx"] = int(len(px))
        # offset ratio, radius 12, gaps 1.5 / 8, normal u, at the crossing pixel
        xr, xc = int(np.clip(round(X[0]), 0, H - 1)), int(np.clip(round(X[1]), 0, W - 1))
        R_ = 12
        yy, xx = np.mgrid[-R_:R_ + 1, -R_:R_ + 1]
        disk = (yy ** 2 + xx ** 2 <= R_ ** 2)
        s = yy * u[0] + xx * u[1]
        rr_, cc_ = yy + xr, xx + xc
        inb = (rr_ >= 0) & (rr_ < H) & (cc_ >= 0) & (cc_ < W)
        uq0 = isd_u[xr, xc]

        def dp_gap(gp):
            m = []
            for side in (s > gp, s < -gp):
                k = disk & side & inb
                w_ = wgt[rr_[k], cc_[k]]
                if w_.sum() <= 0:
                    return None
                m.append((w_[:, None] * p[rr_[k], cc_[k]]).sum(0) / w_.sum())
            dm = m[0] - m[1]
            dpar = dm @ uq0
            return float(np.sqrt(max(dm @ dm - dpar ** 2, 0)))
        d15, d8 = dp_gap(1.5), dp_gap(8.0)
        e["disc_off"] = float(d8 / d15) if (d15 is not None and d8 is not None and d15 > 1e-6) else None
        rows.append(e)
    return rows


def cmd_cues(a):
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = [r for rr in ex.map(_cues_one, P.all_jobs()) for r in rr]
    p0.merge_pairs_csv([{k: ("" if v is None else v) for k, v in r.items()} for r in rows])
    und = {k: sum(r[k] is None for r in rows) for k in ("disc_width", "disc_corr", "disc_R", "disc_off")}
    print(dict(pairs=len(rows), undefined=und))


# ---------------------------------------------------------------- report
CUES = {"disc_r": "sharpness r = |s(2)| / |s(8)|", "disc_width": "10–90% along-ISD width (px)",
        "disc_corr": "profile-shape correlation (perp vs along)", "disc_R": "along-edge Δ⊥ direction consistency R",
        "disc_off": "offset ratio d⊥(gap 8) / d⊥(gap 1.5)", "theta": "θ (reference)"}


def comparisons(r):
    m, st, fail = r["type"] == "m", r["m_stratum"], r["def_wrel_long"] == "1"
    return {"lightness-like m vs i": m and st == "lightness", "chromatic m vs i": m and st == "chromatic",
            "failure lightness-like m vs i": m and st == "lightness" and fail}


def auc_boot(R, cue, pos_name, weighted):
    import p1
    keep = [r for r in R if r[cue] not in ("", "nan", "None") and (r["type"] == "i" or comparisons(r)[pos_name])]
    if not keep:
        return None
    imgs = sorted({r["image"] for r in keep})
    ix = {s: i for i, s in enumerate(imgs)}
    w = np.array([float(r["w4"]) if weighted else 1.0 for r in keep])
    Wt = p1.boot_weights(np.array([ix[r["image"]] for r in keep]), len(imgs), w, np.random.default_rng(SEED))
    pos = np.array([r["type"] == "m" for r in keep])
    m = p1.Ranked(np.array([float(r[cue]) for r in keep]), pos, ~pos).metrics(Wt)
    return dict(auc=p1._ci(m["auc"]), n_pos=int(pos.sum()), n_neg=int((~pos).sum()))


def spearman_theta(R, cue, cls):
    from scipy.stats import spearmanr
    S = [r for r in R if r[cue] not in ("", "nan", "None") and (cls(r))]
    x = np.array([float(r[cue]) for r in S])
    th = np.array([float(r["theta"]) for r in S])
    return dict(n=len(S), rho=float(spearmanr(x, th)[0]) if len(S) > 2 else None)


def cmd_report(a):
    R = list(p0.read_pairs_csv().values())
    no = [r for r in R if r["image"] != "adke_neel_037"]
    comps = ["lightness-like m vs i", "chromatic m vs i", "failure lightness-like m vs i"]
    res = dict(auc={}, auc_no037={}, spearman={}, tertiles={}, defined={})
    for cue in CUES:
        res["defined"][cue] = {t: sum(r[cue] not in ("", "nan", "None") for r in R if r["type"] == t) for t in ("i", "b", "m")}
        res["auc"][cue] = {c: dict(w=auc_boot(R, cue, c, True), u=auc_boot(R, cue, c, False)) for c in comps}
        res["auc_no037"][cue] = {c: dict(w=auc_boot(no, cue, c, True), u=auc_boot(no, cue, c, False)) for c in comps}
        if cue != "theta":
            res["spearman"][cue] = dict(lightness_m=spearman_theta(R, cue, lambda r: r["type"] == "m" and r["m_stratum"] == "lightness"),
                                        i=spearman_theta(R, cue, lambda r: r["type"] == "i"))
    # cue 1 (r and width) by |s(4)| tertile; cuts over i U lightness-like m
    w4 = np.array([float(r["w4"]) for r in R if r["type"] == "i" or (r["type"] == "m" and r["m_stratum"] == "lightness")])
    cuts = np.percentile(w4, [100 / 3, 200 / 3])
    res["tertile_cuts_w4"] = cuts.tolist()
    for cue in ("disc_r", "disc_width"):
        res["tertiles"][cue] = {}
        for j, (lo, hi) in enumerate(zip([-np.inf, *cuts], [*cuts, np.inf])):
            S = [r for r in R if lo <= float(r["w4"]) < hi]
            res["tertiles"][cue][f"T{j + 1}"] = {c: dict(w=auc_boot(S, cue, c, True), u=auc_boot(S, cue, c, False)) for c in comps}
    (P.OUT / "discovery.json").write_text(json.dumps(res, indent=1))
    f3 = lambda x: "—" if x is None else f"{x['auc'][0]:.3f} [{x['auc'][1]:.3f}, {x['auc'][2]:.3f}]"
    L = ["**AUC = P(cue on the m pair > cue on the i pair)**, |s(4)|-weighted / unweighted, 95% image-bootstrap CI. "
         "Below 0.5 = the m pairs sit lower.", ""]
    for nm, key in (("all 46 images", "auc"), ("without adke_neel_037", "auc_no037")):
        L += [f"*{nm}:*", "", "| cue | " + " | ".join(f"{c} (w) | {c} (u)" for c in comps) + " |", "|---|" + "---|" * 6]
        for cue, lab in CUES.items():
            cells = []
            for c in comps:
                e = res[key][cue][c]
                cells += [f3(e["w"]), f3(e["u"])]
            n = res[key][cue][comps[0]]["w"]
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["*Defined pairs per type (i / b / m):* " + "; ".join(f"{CUES[c]}: {d['i']} / {d['b']} / {d['m']}" for c, d in res["defined"].items()), "",
          "*Spearman correlation with θ (unweighted):*", "", "| cue | within lightness-like m (n) | within i (n) |", "|---|---|---|"]
    for cue, s in res["spearman"].items():
        L.append(f"| {CUES[cue]} | {s['lightness_m']['rho']:+.3f} ({s['lightness_m']['n']}) | {s['i']['rho']:+.3f} ({s['i']['n']}) |")
    L += ["", f"*Cue 1 by |s(4)| tertile* (cuts {cuts[0]:.3f}, {cuts[1]:.3f} over i ∪ lightness-like m; weighted AUC):", "",
          "| cue | tertile | " + " | ".join(comps) + " |", "|---|---|---|---|---|"]
    for cue in ("disc_r", "disc_width"):
        for tk, e in res["tertiles"][cue].items():
            L.append(f"| {CUES[cue]} | {tk} | " + " | ".join(f3(e[c]["w"]) for c in comps) + " |")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cues")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    a = ap.parse_args()
    dict(cues=cmd_cues, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
