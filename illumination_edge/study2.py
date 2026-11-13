#!/usr/bin/env python3
"""Study 2 (parts that need no annotation): gloss prevalence, synthetic H35 variants, H35 x V2 interaction.
Frozen variants are unchanged; nothing here needs labels on the glossy dev images.

    illumination_edge/run.sh study2.py gloss  [--workers 6]   # item 5 -> walkthrough/study2/gloss_prevalence.md
    illumination_edge/run.sh study2.py build  [--workers 6]   # coloured-S synthetic sets
    illumination_edge/run.sh study2.py run    [--workers 6]   # items 6, 7 -> outputs/study2/run.json
    illumination_edge/run.sh study2.py report                 # -> walkthrough/study2/synthetic.md

Gloss score G (GLOSSY_PROTOCOL.md §2; image only): on the 16-bit linear image, valid = 0 < I_c < 65000; 5x5 box blur;
Y = mean_c I, chroma c = (max_c - min_c) / max_c; highlight pixels: valid, Y >= the image's 99th percentile of valid
Y, c <= 0.08; 8-connected components >= 4 px count when the median chroma of their 3-9 px outer ring (valid pixels)
>= 0.25; G = counted pixels / valid pixels x 10^4. Pool = image_data/val_set (503 images, incl. the 10 dev and the 40
glossy dev images). Flagged = G >= T, T = the pool's 80th percentile (protocol definition).

Synthetic sets (glossy shadow recall; lightness-only illumination rate, |s(4)|-weighted as Study 3 / H35):
  glossy            benchmark v2 shadows + neutral S on 1-2 geom regions (major_edges glossy)
  glossy_col        NEW: as glossy, S tinted per region toward sky (0.80, 0.95, 1.25) or sunlight (1.20, 1.00, 0.80)
                    (normalised to mean 1; seeded choice), S level U[100, 600], shot noise sqrt(g S_c)
  lightness         single-material lightness-only edges (risk, no S)
  glossy_lightonly  lightness-only + neutral S (walkthrough_h35 build)
  glossy_lightonly_col  NEW: lightness-only + tinted S (as glossy_col)
Arms (release on the frozen material edges; step - material base unless stated):
  SM            no release
  H35           frozen H35 (walkthrough_h35, all constraints)
  H35+tol       H35 + acceptance tolerance: |theta1(S) - bias1| <= 2 q68_img (theta1 of the S-corrected step, oriented
                along +ISD, in the pixel's ISD frame; bias1, q68 from the image's own calibration, pooled fallback)
  (a)+tol       percentile bound: the region bound is the 5th percentile per channel of 5x5-mean values over region
                pixels whose in-plane chroma lies within 0.05 of the surface's lit OR dark chroma (approximation of
                "same S-corrected chroma"; flagged)
  (b)+tol       S on the illuminant line: S = s c(beta), c(beta) = norm((1 - beta) d + beta a), beta in {0, .25, .5, .75, 1},
                d / a = exp(+-k u / 2) (normalised to mean 1), k = the image's calibrated shadow step s_cal; surface-shared
                (s, beta) by the H35 fit; bound per channel by the region's darkest pixel
  (c)+tol       scene-calibrated S per pixel: S_c = B_c - (A_c - B_c) / (exp(k u_c) - 1), k from calibration contours of the
                same normal-orientation bin (dominant axis of the geom normal; >= 3 contours, else the image k); kept if
                S >= 0, within 30% of the surface median (per channel; 10 DN absolute floor) and within 10 deg of the
                illuminant line; the surface median S is then tested as H35 (D(S) < 2, direction) + tol
  bias-gated    H35+tol with S scaled by g = 1 / (1 + exp(-(bias1 - 3.07 deg) / 0.44 deg)) (descriptive only)
  loosen-only   step - material at alpha = max(clip(tan(sigma_ISD,img), 0.04, 0.09), 0.06) (Study 1e, k = 1)
H35 x V2 (item 7), on the H29 base with the frozen V2 gate (bundle_h29_v2 params): bundle; bundle + H35; bundle + H35
with V2's z computed on the S-corrected step for contour pixels within 3 px of a released material pixel
(v' = log(bright_lin - S) - log(dark_lin - S), side means 2-5 px). Synthetic and dev 084 (descriptive).
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "study2"
OUT = C.OUT / "study2"
VALSET = C.CODEBASE / "image_data" / "val_set"
GLOSSY = C.CODEBASE / "image_data" / "glossy"
DEV = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_076", "taiwei_cui_079", "taiwei_cui_080", "taiwei_cui_082",
       "taiwei_cui_083", "taiwei_cui_084", "taiwei_cui_088", "taiwei_cui_090"]


# ---------------------------------------------------------------- item 5: gloss score
def gloss_score(img):
    I = img.astype(np.float32)
    valid = np.all((I > 0) & (I < 65000), -1)
    B = np.stack([cv2.blur(I[..., c], (5, 5)) for c in range(3)], -1)
    Y = B.mean(-1)
    mx, mn = B.max(-1), B.min(-1)
    ch = (mx - mn) / np.maximum(mx, 1e-6)
    if valid.sum() < 100:
        return 0.0
    hl = valid & (Y >= np.percentile(Y[valid], 99)) & (ch <= 0.08)
    lab, n = ndi.label(hl, structure=np.ones((3, 3)))
    if not n:
        return 0.0
    sizes = np.bincount(lab.ravel())
    counted = 0
    objs = ndi.find_objects(lab)
    for k in range(1, n + 1):
        if sizes[k] < 4:
            continue
        sl = objs[k - 1]
        r0, r1 = max(sl[0].start - 10, 0), min(sl[0].stop + 10, I.shape[0])
        c0, c1 = max(sl[1].start - 10, 0), min(sl[1].stop + 10, I.shape[1])
        comp = lab[r0:r1, c0:c1] == k
        ring = ndi.binary_dilation(comp, np.ones((19, 19), bool)) & ~ndi.binary_dilation(comp, np.ones((7, 7), bool)) & valid[r0:r1, c0:c1]
        if ring.sum() and np.median(ch[r0:r1, c0:c1][ring]) >= 0.25:
            counted += int(sizes[k])
    return float(counted / valid.sum() * 1e4)


def _gloss_one(p):
    cv2.setNumThreads(1)
    return Path(p).stem, gloss_score(C.load_rgb(p))


def cmd_gloss(a):
    DOC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(VALSET.glob("*.tif"))
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        G = dict(ex.map(_gloss_one, [str(p) for p in paths]))
    (OUT / "gloss.json").write_text(json.dumps(G, indent=1))
    cat = {r["stem"]: r["category"] for r in csv.DictReader(open(GLOSSY / "glossy_40_audit.csv"))}
    v = np.array(list(G.values()))
    T = float(np.percentile(v, 80))
    pct = lambda x: float(np.mean(v < x) + 0.5 * np.mean(v == x))
    rank = lambda s: int(1 + np.sum(v > G[s]))
    L = ["# Gloss prevalence on the val_set pool (image only; GLOSSY_PROTOCOL.md §2 score)", "",
         "Definition: `study2.py` docstring. Pool: image_data/val_set, %d images (incl. the 10 dev and the 40 glossy dev images)." % len(v), "",
         f"- G: median {np.median(v):.2f}, 75th pct {np.percentile(v, 75):.2f}, 90th {np.percentile(v, 90):.2f}, max {v.max():.2f}; G = 0 for {np.mean(v == 0):.0%} of images.",
         f"- **Flagged (G ≥ T = 80th percentile = {T:.2f}): {np.mean(v >= T):.0%}** ({int(np.sum(v >= T))} images; 20% by the protocol's definition of T, more with ties at T).",
         f"- Share with any counted highlight (G > 0): {np.mean(v > 0):.0%}.", "",
         "## Dev images (rank 1 = glossiest; percentile within the pool)", "", "| image | G | rank | percentile | flagged |", "|---|---|---|---|---|"]
    for s in DEV:
        L.append(f"| {s} | {G[s]:.2f} | {rank(s)} | {pct(G[s]):.2f} | {'yes' if G[s] >= T else 'no'} |")
    L += ["", "## The 40 glossy dev images", "", "| category | images | median percentile | flagged | per image (stem: percentile) |", "|---|---|---|---|---|"]
    for c in ("A", "B", "C", "D"):
        S = sorted([s for s in cat if cat[s] == c], key=lambda s: -G[s])
        L.append(f"| {c} | {len(S)} | {np.median([pct(G[s]) for s in S]):.2f} | {sum(G[s] >= T for s in S)} | " + ", ".join(f"{s} {pct(G[s]):.2f}" for s in S) + " |")
    gl = [s for s in cat]
    L += ["", f"All 40: median percentile {np.median([pct(G[s]) for s in gl]):.2f}; flagged {sum(G[s] >= T for s in gl)} / 40. "
          f"Rest of the pool (excluding dev and glossy): median G {np.median([G[s] for s in G if s not in cat and s not in DEV]):.2f}."]
    rd = DOC / "gloss_prevalence.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "gloss_prevalence.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- item 6: coloured-S synthetic sets
TINTS = {"sky": np.array([0.80, 0.95, 1.25]), "sun": np.array([1.20, 1.00, 0.80])}
TINTS = {k: v / v.mean() for k, v in TINTS.items()}
COL = {"glossy_col": OUT / "glossy_col", "glossy_lightonly_col": OUT / "glossy_lightonly_col"}


def _col_one(job):
    cv2.setNumThreads(1)
    import make_benchmark as MB
    setname, i, row, src_img = job
    rng = np.random.default_rng([0, i, 41])
    img = C.load_rgb(src_img)
    I = img.astype(np.float64)
    w, _ = C.load_geom(row["stem"], img.shape)
    regions = MB.geom_regions(w)
    noise = C.ME.estimate_noise(img)
    Svals = {int(k): float(v) for k, v in json.loads(row["S"]).items()}
    tints = {}
    for k, S in Svals.items():
        t = "sky" if rng.random() < 0.5 else "sun"
        tints[k] = t
        m = regions == k
        for c in range(3):
            Sc = S * TINTS[t][c]
            I[..., c][m] += Sc + rng.normal(0, np.sqrt(max(noise[c][0], 0) * Sc), int(m.sum()))
    nm = row["id"] + "_col"
    C.save_rgb(COL[setname] / "images" / f"{nm}.tif", np.clip(np.rint(I), 0, 65535).astype(np.uint16))
    return dict(row, id=nm, src=str(src_img), tints=json.dumps({str(k): v for k, v in tints.items()}))


def _mat_one(job):
    cv2.setNumThreads(1)
    p, isd_p, out = job
    img = C.load_rgb(p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    np.savez_compressed(out, edges=C.ME.detect(img, isd)["edges"].astype(bool))


def cmd_build(a):
    import baseline_ref as BR
    jobs = []
    with open(C.OUT / "major" / "glossy" / "manifest.csv") as f:
        for i, r in enumerate(csv.DictReader(f)):
            jobs.append(("glossy_col", i, r, C.OUT / "benchmark_v2" / "images" / f"{r['base']}.tif"))
    with open(C.OUT / "major" / "glossy_lightonly" / "manifest.csv") as f:
        for i, r in enumerate(csv.DictReader(f)):
            jobs.append(("glossy_lightonly_col", i, r, C.OUT / "stress_lightness" / "images" / f"{r['src_id']}.tif"))
    for d in COL.values():
        for sub in ("images", "step", "material"):
            (d / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = list(ex.map(_col_one, jobs))
    for setname, d in COL.items():
        R = [r for r, j in zip(rows, jobs) if j[0] == setname]
        with open(d / "manifest.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(R[0]))
            wr.writeheader()
            wr.writerows(R)
        BR.step_batch(d / "images", d / "step", a.workers)
        mj = [(str(d / "images" / f"{r['id']}.tif"), r["isd"], str(d / "material" / f"{r['id']}.npz")) for r in R]
        with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            list(ex.map(_mat_one, mj))
    print("built", {k: sum(1 for j in jobs if j[0] == k) for k in COL})


# ---------------------------------------------------------------- items 6 / 7: variants
def syn_items():
    import major_edges as MJ
    out = []
    for n, p, isd, st, mt, ex in MJ.set_items("glossy"):
        if not ex["is_orig"]:
            out.append(("glossy", n, str(p), str(isd), str(st), str(mt), ex["stem"], ("glossy", n)))
    for n, p, isd, st, mt, ex in MJ.set_items("lightness"):
        out.append(("lightness", n, str(p), str(isd), str(st), str(mt), ex["stem"], ("lightness", n)))
    with open(C.OUT / "major" / "glossy_lightonly" / "manifest.csv") as f:
        for r in csv.DictReader(f):
            g = C.OUT / "major" / "glossy_lightonly"
            out.append(("glossy_lightonly", r["id"], str(g / "images" / f"{r['id']}.tif"), r["isd"], str(g / "step" / f"{r['id']}.npz"),
                        str(g / "material" / f"{r['id']}.npz"), r["stem"], ("lightness", r["src_id"])))
    for setname, d in COL.items():
        with open(d / "manifest.csv") as f:
            for r in csv.DictReader(f):
                gt = ("v2", r["base"]) if setname == "glossy_col" else ("lightness", r["src_id"])
                out.append((setname, r["id"], str(d / "images" / f"{r['id']}.tif"), r["isd"], str(d / "step" / f"{r['id']}.npz"),
                            str(d / "material" / f"{r['id']}.npz"), r["stem"], gt))
    return out


def calibrate_image(img, isd_raw, raw, sm, mat, stem, ctx, P0):
    """Study-1d calibration on the image's step - material contours; k (s_cal) overall and per normal-orientation bin."""
    import study1c as S1C
    import study1d as S1D
    lab = ndi.label(sm, structure=np.ones((3, 3)))[0]
    ctx["lab_cache"] = {id(sm): lab}
    ids = [int(k) for k in np.flatnonzero(np.bincount(lab.ravel()) >= 16) if k > 0]
    feats, _ = S1C.contour_features(sm, ids, ctx)
    H, W = sm.shape
    z = np.load(C.GEOM_DIR / f"{stem}.npz")
    nh = np.stack([cv2.resize(z["n_hat"][..., c].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for c in range(3)], -1)
    binmap = np.argmax(np.abs(nh), -1) * 2 + (np.take_along_axis(nh, np.argmax(np.abs(nh), -1)[..., None], -1)[..., 0] > 0)
    A, kb = [], {}
    for k, f in feats.items():
        if f and f["n"] >= 16 and (f["cM"] or f["cR"]):
            an = S1D.angles(f)
            if an:
                A.append(an)
                b = int(np.bincount(binmap[lab == k]).argmax())
                if f["dpar"] is not None:
                    kb.setdefault(b, []).append(f["dpar"])
    allk = [x for v in kb.values() for x in v]
    if len(A) >= 3:
        b1 = float(np.median([x["t1"] for x in A]))
        q = float(np.percentile([abs(x["t1"] - b1) for x in A], 68))
        sig = max(np.sqrt(max(q ** 2 - np.median([x["s1"] ** 2 for x in A]), 0)), P0["sigma_floor_rad"])
        cal = dict(b1=b1, b2=float(np.median([x["t2"] for x in A])), q68=q, sigma=float(sig), src="image", n=len(A))
    else:
        cal = dict(b1=P0["pooled_bias_rad"][0], b2=P0["pooled_bias_rad"][1], q68=float(np.radians(3.01)), sigma=P0["pooled_sigma_isd_rad"], src="pooled", n=len(A))
    if allk:
        k_img = float(np.median(allk))
    else:
        st = ctx["step"][sm]
        k_img = float(np.nanmedian(st)) if np.isfinite(st).any() else 2.5
    cal["k"] = k_img
    cal["k_bins"] = {int(b): float(np.median(v)) for b, v in kb.items() if len(v) >= 3}
    return cal, binmap


def frame_e1(u):
    n = np.ones(3) / np.sqrt(3)
    n = n if u @ n > 0 else -n
    e = n - (n @ u) * u
    return e / max(np.linalg.norm(e), 1e-12)


def tol_ok(P, idx, Sv, cal):
    """|theta1(S-corrected step) - bias1| <= 2 q68."""
    A, B = P["A"][idx], P["B"][idx]
    corr = np.log(np.maximum(A - Sv, 1e-6)) - np.log(np.maximum(B - Sv, 1e-6)) - (np.log(A) - np.log(B))
    dm = P["dm"][idx] + corr
    out = np.zeros(len(idx), bool)
    for j in range(len(idx)):
        u = P["u"][idx[j]]
        v = dm[j] if dm[j] @ u >= 0 else -dm[j]
        e1 = frame_e1(u)
        th = np.arctan2(v @ e1, v @ u)
        out[j] = abs(th - cal["b1"]) <= 2 * cal["q68"]
    return out


def illum_line(u, k, betas):
    d, a = np.exp(k * u / 2), np.exp(-k * u / 2)
    d, a = d / d.mean(), a / a.mean()
    return np.array([((1 - b) * d + b * a) / ((1 - b) * d + b * a).mean() for b in betas])


def release_variants(P, surf, reg, dark, cal, mode, extra):
    """Per candidate pixel: released flag and S vector. mode: H35 | tol | a | b | c | bias (all but H35 with tolerance)."""
    import walkthrough_h35 as H
    n = len(surf)
    rel, Spx = np.zeros(n, bool), np.zeros((n, 3))
    for sid in np.unique(surf):
        idx = np.flatnonzero(surf == sid)
        g = reg[idx[0]]
        u_s = np.median(P["u"][idx], 0)
        u_s /= np.linalg.norm(u_s)
        cand = None
        if mode in ("H35", "tol", "bias"):
            cand = np.repeat((max(dark[g].min(), 0) * np.arange(H.NS) / H.NS)[:, None], 3, 1)
        elif mode == "a":
            bnd = extra["bound_a"].get(int(sid), dark[g])
            cand = np.repeat((max(np.min(bnd), 0) * np.arange(H.NS) / H.NS)[:, None], 3, 1)
        elif mode == "b":
            Cs = illum_line(u_s, cal["k"], [0, 0.25, 0.5, 0.75, 1.0])
            cand = np.concatenate([np.outer(max(np.min(dark[g] / c), 0) * np.arange(H.NS) / H.NS, c) for c in Cs])
        elif mode == "c":
            Sc = extra["S_c"].get(int(sid))
            if Sc is None:
                continue
            cand = np.array([np.zeros(3), Sc])
        Sv = np.broadcast_to(cand[None], (len(idx), len(cand), 3))
        D = H.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, H.CLIP).mean(0))) if mode != "c" else 1
        Svec = cand[k].copy()
        if mode == "bias":
            Svec = Svec * extra["g"]
            D = H.D_of(P, idx, np.broadcast_to(Svec[None, None], (len(idx), 1, 3)))
            k = 0
        Dk = D[:, k]
        ok = (Svec.max() > 0) & (Dk < H.TAU)
        if Svec.max() > 0:
            ok &= H._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= H.COS
        if mode == "c":
            ok &= extra["consistent"][idx]
        if mode != "H35" and ok.any():
            ok &= tol_ok(P, idx, Svec, cal)
        rel[idx] = ok
        Spx[idx] = Svec
    return rel, Spx


def variant_extras(img, P, surf, reg, regions, cal, binmap, rr, cc):
    """(a) per-surface percentile bounds; (c) per-surface scene-calibrated S and per-pixel consistency."""
    I = img.astype(np.float32)
    valid = np.all((I > 0) & (I < 65000), -1).astype(np.float32)
    v5 = cv2.blur(valid, (5, 5)) >= 0.999
    B5 = np.stack([cv2.blur(I[..., c], (5, 5)) for c in range(3)], -1)
    L5 = np.log(np.maximum(B5, 1.0))
    la, lb = np.log(P["A"]).mean(1), np.log(P["B"]).mean(1)
    lit = np.where((la >= lb)[:, None], P["A"], P["B"])
    drk = np.where((la >= lb)[:, None], P["B"], P["A"])
    bound_a, S_c = {}, {}
    consistent = np.zeros(len(surf), bool)
    for sid in np.unique(surf):
        idx = np.flatnonzero(surf == sid)
        g = reg[idx[0]]
        u = np.median(P["u"][idx], 0)
        u /= np.linalg.norm(u)
        perp = lambda X: X - (X @ u)[..., None] * u
        cl, cd = np.median(perp(np.log(lit[idx])), 0), np.median(perp(np.log(drk[idx])), 0)
        m = (regions == g) & v5
        ch = perp(L5[m])
        sel = (np.linalg.norm(ch - cl, axis=1) <= 0.05) | (np.linalg.norm(ch - cd, axis=1) <= 0.05)
        if sel.sum() >= 20:
            bound_a[int(sid)] = np.percentile(B5[m][sel], 5, axis=0)
        # (c)
        sbin = int(np.bincount(binmap[rr[idx], cc[idx]]).argmax())
        k = cal["k_bins"].get(sbin, cal["k"])
        uu = u if (np.log(lit[idx]) - np.log(drk[idx])).mean(0) @ u >= 0 else -u
        den = np.exp(k * uu) - 1
        if np.any(den <= 0.05):
            continue
        Spix = drk[idx] - (lit[idx] - drk[idx]) / den[None]
        Cs = illum_line(uu, cal["k"], np.linspace(0, 1, 21))
        nrm = np.linalg.norm(Spix, axis=1, keepdims=True)
        cosm = (Spix / np.maximum(nrm, 1e-9)) @ (Cs / np.linalg.norm(Cs, axis=1, keepdims=True)).T
        plaus = (Spix >= 0).all(1) & (np.degrees(np.arccos(np.clip(cosm.max(1), -1, 1))) <= 10)
        if plaus.sum() < 3:
            continue
        Smed = np.median(Spix[plaus], 0)
        cons = plaus & (np.abs(Spix - Smed) <= np.maximum(0.3 * Smed, 10)).all(1)
        if cons.sum() >= 3:
            S_c[int(sid)] = Smed
            consistent[idx] = cons
    return dict(bound_a=bound_a, S_c=S_c, consistent=consistent)


def side_linear(img, raw, L2):
    """Linear RGB side means (bright, dark) 2-5 px along the L_2 gradient normal at raw pixels."""
    I = img.astype(np.float64)
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(raw)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    out = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(I[..., k], [rr + sgn * d * ny, cc + sgn * d * nx], order=1, mode="nearest") for k in range(3)], 1)
        out[sgn] = acc / 4
    return rr, cc, out[1], out[-1]


def bundle_arms(img, isd_raw, raw, ctx, cal, P0, stem):
    """Item 7: H29 base; bundle; bundle + H35; bundle + H35 with V2 z on the S-corrected step. Returns {arm: w_illum}."""
    import candidates_v2 as CV
    import importance as IM
    import make_benchmark as MB
    import major_edges as MJ
    import walkthrough_h35 as H
    import bundle_v2 as BV
    from scipy.ndimage import distance_transform_edt
    mat2, _ = CV.material_h29(img, isd_raw)
    h29 = raw & ~(C.dist_to(mat2) <= 2)
    w, _ = C.load_geom(stem, img.shape)
    regions = MB.geom_regions(w)
    cand = mat2 & (C.dist_to(raw) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
    P = H.prep(rec)
    surf, reg = H.surfaces(P, regions, rr, cc)
    dark = H.region_dark(img, regions)
    rel, Spx = release_variants(P, surf, reg, dark, cal, "H35", {})
    mat35 = H.released_material(mat2, rr, cc, rel)
    h35 = raw & ~(C.dist_to(mat35) <= 2)
    out = {}

    def gated(mask, ctx_):
        wi = CV.w_illum(mask, 2.0, 1.0)
        if not mask.any():
            return wi
        lab, m_of = BV.gate_mask(mask, ctx_, cal, P0)
        _, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
        mm = m_of[lab[ir, ic]]
        return np.where(mm >= 1.0, wi, 1.0 - (1.0 - wi.astype(np.float64)) * mm).astype(np.float32)

    out["H29 base"] = CV.w_illum(h29, 2.0, 1.0)
    out["bundle"] = gated(h29, ctx)
    out["bundle + H35"] = gated(h35, ctx)
    # S-corrected side vectors for raw pixels within 3 px of a released material pixel
    relm = np.zeros(raw.shape, bool)
    relm[rr[rel], cc[rel]] = True
    Smap = np.zeros(raw.shape + (3,))
    Smap[rr[rel], cc[rel]] = Spx[rel]
    ctx2 = dict(ctx)
    ctx2["sidev"] = ctx["sidev"].copy()
    ctx2["cont_cache"] = ctx["cont_cache"]
    n_corr = 0
    if relm.any():
        d, (ir, ic) = distance_transform_edt(~relm, return_indices=True)
        L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
        pr, pc, br, dk = side_linear(img, raw, L2)
        near = d[pr, pc] <= 3
        S = Smap[ir[pr, pc], ic[pr, pc]][near]
        v = np.log(np.maximum(br[near] - S, 1e-3)) - np.log(np.maximum(dk[near] - S, 1e-3))
        ctx2["sidev"][pr[near], pc[near]] = v
        n_corr = int(near.sum())
    out["bundle + H35, z on S-corrected step"] = gated(h35, ctx2)
    return out, dict(released=int(rel.sum()), corrected_px=n_corr)


def _run_one(job):
    cv2.setNumThreads(1)
    import bundle_v2 as BV
    import major_edges as MJ
    import make_benchmark as MB
    import study1e as S1E
    import walkthrough_h35 as H
    setname, name, p, isd_p, st_p, mt_p, stem, gtkey = job
    P0 = BV.params()
    img = C.load_rgb(p)
    isd_raw = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw, _ = MJ.step_load(st_p)
    mat = np.load(mt_p)["edges"].astype(bool)
    sm = raw & ~(C.dist_to(mat) <= 2)
    ctx = S1E.build_ctx(img, isd_raw, raw, mat)
    cal, binmap = calibrate_image(img, isd_raw, raw, sm, mat, stem, ctx, P0)
    w, _ = C.load_geom(stem, img.shape)
    regions = MB.geom_regions(w)
    cand = mat & (C.dist_to(raw) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
    P = H.prep(rec)
    surf, reg = H.surfaces(P, regions, rr, cc)
    dark = H.region_dark(img, regions)
    ex = variant_extras(img, P, surf, reg, regions, cal, binmap, rr, cc)
    ex["g"] = float(1 / (1 + np.exp(-(np.degrees(cal["b1"]) - 3.07) / 0.44))) if cal["src"] == "image" else 0.0
    masks = {"SM": sm}
    nrel = {}
    rel_ref = H.release(P, surf, reg, dark, H.CONFIGS["H35 (all constraints)"])[0] if len(surf) else np.zeros(0, bool)
    for arm, mode in (("H35", "H35"), ("H35+tol", "tol"), ("(a)+tol", "a"), ("(b)+tol", "b"), ("(c)+tol", "c"), ("bias-gated", "bias")):
        rel, _ = release_variants(P, surf, reg, dark, cal, mode, ex) if len(surf) else (np.zeros(0, bool), None)
        if mode == "H35":
            assert np.array_equal(rel, rel_ref), "H35 re-implementation differs from walkthrough_h35.release"
        masks[arm] = raw & ~(C.dist_to(H.released_material(mat, rr, cc, rel)) <= 2)
        nrel[arm] = int(rel.sum())
    alpha = max(float(np.clip(np.tan(cal["sigma"]), 0.04, 0.09)), 0.06)
    if alpha > 0.06 + 1e-9:
        mat_a = C.ME.detect(img, isd_raw, alpha=alpha)["edges"].astype(bool)
        masks["loosen-only"] = raw & ~(C.dist_to(mat_a) <= 2)
    else:
        masks["loosen-only"] = sm
    wmaps, info7 = bundle_arms(img, isd_raw, raw, ctx, cal, P0, stem)
    d = MJ.load_cache(*gtkey)
    r_, c_ = d["gt_r"].astype(int), d["gt_c"].astype(int)
    wt = np.abs(d["gt_s4"].astype(np.float64))
    tol = float(d["gt_t"]) if gtkey[0] in ("glossy", "v2") else d["gt_tp"].astype(np.float64)
    res = {}
    for arm, m in masks.items():
        hit = C.dist_to(m)[r_, c_] <= tol
        res[arm] = ((wt * hit).sum(), wt.sum(), int(hit.sum()), len(hit))
    res7 = {}
    for arm, wi in wmaps.items():
        hit = wi[r_, c_] < 0.5
        res7[arm] = ((wt * hit).sum(), wt.sum(), int(hit.sum()), len(hit))
    return dict(set=setname, name=name, res=res, res7=res7, nrel=nrel, alpha=alpha, cal={k: v for k, v in cal.items() if k != "k_bins"},
                n_kbins=len(cal["k_bins"]), info7=info7, g=ex["g"], n_bound_a=len(ex["bound_a"]), n_S_c=len(ex["S_c"]))


def _dev084():
    """Item 7 on dev 084 (descriptive): pair cells (weight form) for bundle vs bundle + H35 (+- correction)."""
    import bundle_v2 as BV
    import major_edges as MJ
    import study1e as S1E
    import validation as V
    import walkthrough as W
    from scipy.ndimage import distance_transform_edt
    cfg = W.set_config("dev")
    stem = "taiwei_cui_084"
    P0 = BV.params()
    img = C.load_rgb(cfg["img"][stem])
    isd_raw = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    mat = np.load(cfg["det"] / f"{stem}.npz")["material"].astype(bool)
    sm = raw & ~(C.dist_to(mat) <= 2)
    ctx = S1E.build_ctx(img, isd_raw, raw, mat)
    cal, _ = calibrate_image(img, isd_raw, raw, sm, mat, stem, ctx, P0)
    wmaps, info7 = bundle_arms(img, isd_raw, raw, ctx, cal, P0, stem)
    recs = [r for r in json.loads((HERE / "walkthrough" / "desc_dev_frozen.json").read_text())["recs"] if r["image"] == stem]
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    gw = np.load(cfg["geom"] / f"{stem}.npz")["w"].astype(np.float32)
    cells = {}
    for arm, wi in wmaps.items():
        c = {}
        for r in recs:
            zr, zc, _, _ = V.band(pairs[r["t"]], wi.shape, r["edge_pos"])
            rel = wi[zr, zc] < 0.5
            c[r["t"]] = dict(wrel=bool(rel.any()), harm=bool((rel & (gw[zr, zc] >= 0.5)).any()))
        cells[arm] = c
    return dict(cells=cells, recs=[dict(t=r["t"], type=r["type"], w4=r["w4"], cls=r.get("class"), failure=r.get("failure")) for r in recs],
                info7=info7, cal={k: v for k, v in cal.items() if k != "k_bins"})


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items = syn_items()
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        fut = ex.submit(_dev084)
        res = list(ex.map(_run_one, items))
        d84 = fut.result()
    (OUT / "run.json").write_text(json.dumps(dict(syn=res, dev084=d84), default=float))
    print("images", len(res))


def cmd_report(a):
    Z = json.loads((OUT / "run.json").read_text())
    res = Z["syn"]
    sets = [("glossy", "glossy (neutral S): shadow recall ↑"), ("glossy_col", "glossy (coloured S): shadow recall ↑"),
            ("lightness", "lightness-only (no S): illum rate ↓"), ("glossy_lightonly", "glossy lightness-only (neutral S): illum rate ↓"),
            ("glossy_lightonly_col", "glossy lightness-only (coloured S): illum rate ↓")]
    arms = ["SM", "H35", "H35+tol", "(a)+tol", "(b)+tol", "(c)+tol", "bias-gated", "loosen-only"]
    agg = lambda S, key, arm: np.sum([r[key][arm] for r in res if r["set"] == S], 0)
    L = ["# Study 2 synthetic: H35 variants and the H35 x V2 interaction (no annotation needed)", "",
         "Definitions: `study2.py` docstring. |s(4)|-weighted (unweighted in brackets). Release on the frozen material edges; base step − material.", "",
         "## Item 6: variants", "", "| arm | " + " | ".join(f"{t} (n {sum(1 for r in res if r['set'] == S)})" for S, t in sets) + " |", "|---|" + "---|" * len(sets)]
    for arm in arms:
        cells = []
        for S, _ in sets:
            x = agg(S, "res", arm)
            cells.append(f"{x[0] / max(x[1], 1e-12):.3f} ({x[2] / max(x[3], 1):.3f})")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "Released candidate pixels (sum over images): " + "; ".join(f"{S}: " + ", ".join(f"{arm} {sum(r['nrel'][arm] for r in res if r['set'] == S)}" for arm in arms[1:7]) for S, _ in sets) + ".",
          f"Calibration: images with own calibration {sum(r['cal']['src'] == 'image' for r in res)} / {len(res)}; loosen-only alpha > 0.06 on "
          f"{sum(r['alpha'] > 0.06 for r in res)}; bias gate g ≥ 0.5 on {sum(r['g'] >= 0.5 for r in res)}; surfaces with a scene-calibrated S (c) "
          f"{sum(r['n_S_c'] for r in res)}; surfaces with a percentile bound (a) {sum(r['n_bound_a'] for r in res)}.", "",
          "## Item 7: H35 × V2 (H29 base, frozen V2 gate; weight form: w_illum < 0.5 at the GT pixel)", "",
          "| arm | " + " | ".join(t for _, t in sets) + " |", "|---|" + "---|" * len(sets)]
    for arm in ["H29 base", "bundle", "bundle + H35", "bundle + H35, z on S-corrected step"]:
        cells = []
        for S, _ in sets:
            x = agg(S, "res7", arm)
            cells.append(f"{x[0] / max(x[1], 1e-12):.3f} ({x[2] / max(x[3], 1):.3f})")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    d = Z["dev084"]
    R = d["recs"]
    ib = [r for r in R if r["type"] != "m"]
    m = [r for r in R if r["type"] == "m"]
    wib, wm = sum(r["w4"] for r in ib), sum(r["w4"] for r in m)
    L += ["", "### Dev 084 (descriptive; pairs, weight form)", "",
          f"Released material pixels (H35 on the H29 edges): {d['info7']['released']}; raw pixels with an S-corrected side vector: {d['info7']['corrected_px']}; "
          f"calibration: {d['cal']['src']}, bias θ1 {np.degrees(d['cal']['b1']):+.2f}°, σ_ISD {np.degrees(d['cal']['sigma']):.2f}°.", "",
          "| arm | i+b weight-relaxed recall | R-ADD misses relaxed (of 47) | m relaxed (weight) | m weight-harmful |", "|---|---|---|---|---|"]
    for arm, c in d["cells"].items():
        rec = sum(r["w4"] for r in ib if c[r["t"]]["wrel"]) / wib
        radd = sum(1 for r in ib if r["failure"] == "recall" and r["cls"] == "R-ADD" and c[r["t"]]["wrel"])
        mr = sum(r["w4"] for r in m if c[r["t"]]["wrel"]) / wm
        mh = sum(r["w4"] for r in m if c[r["t"]]["harm"]) / wm
        L.append(f"| {arm} | {rec:.3f} | {radd} | {mr:.3f} | {mh:.3f} |")
    rd = DOC / "synthetic.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "synthetic.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- bundle x ISD error (owner, 2026-11-12)
def _isd_one(job):
    """Benchmark v2 image: weight-form shadow recall of frozen step - material and of the frozen bundle (GT centreline
    pixels with w_illum < 0.5; |s(4)| weights as major_edges.gt_weights)."""
    cv2.setNumThreads(1)
    import bundle_v2 as BV
    import major_edges as MJ
    import make_benchmark as MB
    row = job
    img = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{row['id']}.tif")
    isd_raw = cv2.imread(row["isd"], cv2.IMREAD_UNCHANGED)
    raw, _ = MJ.step_load(C.OUT / "baseline" / "step" / "bench_v2" / f"{row['id']}.npz")
    res, cal = BV.run_image(img, isd_raw, raw)
    gtw = MJ.gt_weights("v2", row["id"], img, isd_raw, dict(gt=str(C.OUT / "benchmark_v2" / row["gt"]), w=float(row["w"]), is_orig=False))
    r_, c_ = gtw["gt_r"].astype(int), gtw["gt_c"].astype(int)
    wt = np.abs(gtw["gt_s4"].astype(np.float64))
    out = {}
    for arm in ("baseline", "bundle"):
        hit = res[arm]["w_illum"][r_, c_] < 0.5
        out[arm] = ((wt * hit).sum(), wt.sum(), int(hit.sum()), len(hit))
    gt = np.load(C.OUT / "benchmark_v2" / row["gt"])
    isd = C.unit(isd_raw.astype(np.float64))
    valid = np.all((img > 0) & (img < 65000), -1)
    nm = C.unit(isd[valid].mean(0))
    n = np.ones(3) / np.sqrt(3)
    toward = None
    if float(row["delta"]) > 0:
        n_inj = MB.rotation(gt["axis"], float(row["delta"])) @ nm
        ang = lambda v: np.degrees(np.arccos(np.clip(abs(C.unit(v) @ n), -1, 1)))
        toward = bool(ang(n_inj) < ang(nm))
    return dict(id=row["id"], set=row["set"], delta=float(row["delta"]), toward=toward, res=out, cal_src=cal["src"])


def cmd_isd_error(a):
    if a.report_only and (OUT / "isd_error.json").exists():
        res = json.loads((OUT / "isd_error.json").read_text())
    else:
        rows = [r for r in csv.DictReader(open(C.OUT / "benchmark_v2" / "manifest.csv")) if r["set"] in ("base", "d0")]
        with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            res = list(ex.map(_isd_one, rows))
        (OUT / "isd_error.json").write_text(json.dumps(res, default=float))
    rate = lambda R, arm: (lambda x: (x[0] / max(x[1], 1e-12), x[2] / max(x[3], 1)))(np.sum([r["res"][arm] for r in R], 0))
    L = ["# Bundle × ISD error on benchmark v2 (synthetic; weight form)", "",
         "Shadow recall = GT centreline pixels with w_illum < 0.5 (|s(4)|-weighted; unweighted in brackets). The bundle is the frozen "
         "bundle_h29_v2; step − material the frozen baseline (soft 2 / 1). δ = the injected ISD error; the detector gets the "
         "unrotated map. Toward neutral = the rotation moves the image-mean ISD closer to (1,1,1). `study2.py isd-error`.", "",
         "| group | images | step − material | bundle | Δ (bundle − SM) |", "|---|---|---|---|---|"]
    groups = [("δ = 0 twins (d0)", [r for r in res if r["set"] == "d0"]), ("benchmark v2 base, all", [r for r in res if r["set"] == "base"])]
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99)):
        groups.append((f"base, δ {lo}–{hi}°" if hi < 99 else f"base, δ > {lo}°", [r for r in res if r["set"] == "base" and lo <= r["delta"] < hi]))
    groups += [("base, rotated toward neutral", [r for r in res if r["set"] == "base" and r["toward"] is True]),
               ("base, rotated away from neutral", [r for r in res if r["set"] == "base" and r["toward"] is False])]
    for nm_, R in groups:
        if not R:
            L.append(f"| {nm_} | 0 | – | – | – |")
            continue
        a_, b_ = rate(R, "baseline"), rate(R, "bundle")
        L.append(f"| {nm_} | {len(R)} | {a_[0]:.3f} ({a_[1]:.3f}) | {b_[0]:.3f} ({b_[1]:.3f}) | {b_[0] - a_[0]:+.3f} |")
    for lo, hi in ((0, 2), (2, 99)):
        for tw in (True, False):
            R = [r for r in res if r["set"] == "base" and lo <= r["delta"] < hi and r["toward"] is tw]
            if R:
                a_, b_ = rate(R, "baseline"), rate(R, "bundle")
                L.append(f"| base, δ {lo}–{hi if hi < 99 else 'max'}°, {'toward' if tw else 'away'} | {len(R)} | {a_[0]:.3f} | {b_[0]:.3f} | {b_[0] - a_[0]:+.3f} |")
    rd = DOC / "isd_error.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "isd_error.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- delta = 0 cost: mechanism (owner, 2026-11-12)
def _d0_one(row):
    """d0 twin: weight-form GT recall for the four frozen bundle_v2 arms; for GT pixels lost by V2 alone (relaxed by
    step - material, not by SM + gate), the step - material contour that relaxes them (nearest detection) and whether
    it mixes injected and real (pre-existing) contour pixels."""
    cv2.setNumThreads(1)
    import bundle_v2 as BV
    import major_edges as MJ
    import study1c as S1C
    import study1d as S1D
    import study1e as S1E
    from scipy.ndimage import distance_transform_edt
    P = BV.params()
    img = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{row['id']}.tif")
    isd_raw = cv2.imread(row["isd"], cv2.IMREAD_UNCHANGED)
    raw, _ = MJ.step_load(C.OUT / "baseline" / "step" / "bench_v2" / f"{row['id']}.npz")
    arms, cal = BV.arm_gates(img, isd_raw, raw, P)
    W_ = {a: BV.apply_width(m, mm, 2.0, 1.0, 0.05)["w_illum"] for a, (m, mm) in arms.items()}
    gtw = MJ.gt_weights("v2", row["id"], img, isd_raw, dict(gt=str(C.OUT / "benchmark_v2" / row["gt"]), w=float(row["w"]), is_orig=False))
    r_, c_ = gtw["gt_r"].astype(int), gtw["gt_c"].astype(int)
    wt = np.abs(gtw["gt_s4"].astype(np.float64))
    rel = {a: W_[a][r_, c_] < 0.5 for a in W_}
    res = {a: (float((wt * rel[a]).sum()), float(wt.sum()), int(rel[a].sum()), len(r_)) for a in W_}
    # contours behind V2-only losses
    sm = arms["baseline"][0]
    lost = rel["baseline"] & ~rel["v2"]
    info = dict(lost_w=float(wt[lost].sum()), types={}, z=[])
    dsm = C.dist_to(sm)
    mm = arms["v2"][1] if arms["v2"][1] is not None else np.ones(sm.shape)
    # distance of GT pixels to the nearest step - material detection and the gate m there: lost vs all relaxed-by-SM
    info["lost_d"] = np.round(dsm[r_[lost], c_[lost]], 2).tolist()
    info["lost_m"] = np.round(mm[r_[lost], c_[lost]], 3).tolist()
    info["lost_wt"] = wt[lost].tolist()
    keep = rel["baseline"] & rel["v2"]
    info["kept_d"] = np.round(dsm[r_[keep], c_[keep]], 2).tolist()
    info["kept_wt"] = wt[keep].tolist()
    if lost.any():
        lab, n = ndi.label(sm, structure=np.ones((3, 3)))
        _, (ir, ic) = distance_transform_edt(~sm, return_indices=True)
        cid = lab[ir[r_[lost], c_[lost]], ic[r_[lost], c_[lost]]]
        orig = np.load(C.OUT / "det" / "diag_mat" / f"{row['stem']}.npz")["illum"].astype(bool)
        near_orig = C.dist_to(orig) <= 1
        gt = np.load(C.OUT / "benchmark_v2" / row["gt"])
        near_inj = C.dist_to(gt["centerline"].astype(bool)) <= max(2.0, float(row["w"]) / 2) + 2
        ctx = S1E.build_ctx(img, isd_raw, raw, np.load(C.OUT / "baseline" / "material_v2" / f"{row['id']}.npz")["edges"].astype(bool)
                            if (C.OUT / "baseline" / "material_v2" / f"{row['id']}.npz").exists() else C.ME.detect(img, isd_raw)["edges"].astype(bool))
        ctx["lab_cache"] = {id(sm): lab}
        ids = sorted(set(int(k) for k in cid))
        feats, _ = S1C.contour_features(sm, ids, ctx)
        for k in ids:
            m = lab == k
            fr = float((m & near_orig & ~near_inj).sum() / max(m.sum(), 1))
            fi = float((m & near_inj).sum() / max(m.sum(), 1))
            typ = "mixed (real + injected)" if fr >= 0.2 and fi >= 0.2 else ("injected only" if fi >= 0.2 else "other")
            wk = float(wt[lost][cid == k].sum())
            info["types"][typ] = info["types"].get(typ, 0.0) + wk
            f = feats.get(k)
            if f:
                info["z"].append(dict(type=typ, w=wk, z=S1D.z_variant(f, cal, "V2"), p=f["p"], n=f["n"], real_frac=fr, inj_frac=fi,
                                      cont=bool(f["cM"] or f["cR"])))
    return dict(id=row["id"], w=float(row["w"]), s=float(row["s"]), res=res, info=info, cal=cal["src"], sigma=cal["sigma"])


def pair_widths(setname):
    """10-90 % transition width at the located edge, unsmoothed log luma along the segment (walkthrough_cues H30)."""
    import walkthrough as W
    cfg = W.set_config(setname)
    desc = {"dev": HERE / "walkthrough" / "desc_dev_frozen.json", "heldout": HERE / "heldout_frozen" / "desc_heldout.json"}
    D = json.loads(desc[setname].read_text())["recs"]
    pairs = {q["t"]: q for q in cfg["pairs"]}
    out = {}
    for stem in cfg["stems"]:
        img = C.load_rgb(cfg["img"][stem])
        Lraw = W.load_probe(stem, img.shape[:2])["L"].astype(np.float64)
        for r in D:
            if r["image"] != stem or r["type"] != "i":
                continue
            q = pairs[r["t"]]
            tt, r1, c1 = W.line_samples(q, 16.0, step=0.25)
            p = W.samp(Lraw, r1, c1)
            gp = np.gradient(p, 0.25)
            near = np.abs(tt - r["edge_pos"]) <= 3
            if not near.any():
                continue
            j = int(np.flatnonzero(near)[np.argmax(np.abs(gp[near]))])
            sgn = np.sign(gp[j])
            lo_side = p[max(j - 24, 0):max(j - 12, 1)] if sgn > 0 else p[j + 12:j + 24]
            hi_side = p[j + 12:j + 24] if sgn > 0 else p[max(j - 24, 0):max(j - 12, 1)]
            if not (len(lo_side) and len(hi_side)):
                continue
            lo, hi = float(np.median(lo_side)), float(np.median(hi_side))
            if hi - lo < 0.05:
                continue
            x10, x90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
            k0 = k1 = j
            while k0 > 0 and (p[k0] > x10 if sgn > 0 else p[k0] < x90):
                k0 -= 1
            while k1 < len(p) - 1 and (p[k1] < x90 if sgn > 0 else p[k1] > x10):
                k1 += 1
            out[str(r["t"])] = float(tt[k1] - tt[k0])
    return out


def cmd_d0_mechanism(a):
    import bundle_v2 as BV
    if a.report_only and (OUT / "d0_mechanism.json").exists():
        Z = json.loads((OUT / "d0_mechanism.json").read_text())
        syn, widths = Z["syn"], Z["widths"]
    else:
        rows = [r for r in csv.DictReader(open(C.OUT / "benchmark_v2" / "manifest.csv")) if r["set"] == "d0"]
        with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            syn = list(ex.map(_d0_one, rows))
            widths = {}
            for w_ in ex.map(pair_widths, ["dev", "heldout"]):
                widths.update(w_)
        (OUT / "d0_mechanism.json").write_text(json.dumps(dict(syn=syn, widths=widths), default=float))
    arms = ["baseline", "h29", "v2", "bundle"]
    names = dict(baseline="step − material", h29="H29 alone", v2="V2 alone (SM + gate)", bundle="bundle (H29 + gate)")
    rate = lambda R, arm: (lambda x: x[0] / max(x[1], 1e-12))(np.sum([r["res"][arm] for r in R], 0))
    L = ["# Bundle recall cost at δ = 0 (synthetic): mechanism", "",
         "Benchmark v2 δ = 0 twins (60 images); weight form (GT centreline pixels with w_illum < 0.5, |s(4)|-weighted). Frozen "
         "bundle_h29_v2 arms (soft 2 / 1). `study2.py d0-mechanism`.", "",
         "## (a) Injection model (make_benchmark.py)", "",
         "Linear-light mixing: I'_c = I_c k_c with k_c = exp(−v_c) (1 + γ (exp(v_c) − 1)) = (L_A + γ L_D) / (L_A + L_D), v = s n_inj, "
         "γ = 1 − blur(occluder, σ = w / 2.563) (10–90 % width w). The full lit-to-umbra step is exactly −v along n_inj (a "
         "straight log step); partial steps inside the penumbra follow the curved path log(1 + γ r). It is not a log-linear ramp.", "",
         "## (b) Cost by arm (vs step − material)", "", "| arm | recall | Δ vs step − material |", "|---|---|---|"]
    base = rate(syn, "baseline")
    for arm in arms:
        L.append(f"| {names[arm]} | {rate(syn, arm):.3f} | {rate(syn, arm) - base:+.3f} |")
    L += ["", "## (c) Cost by penumbra width", "", "Synthetic (injected w, δ = 0 twins):", "",
          "| w (px) | images | step − material | H29 alone Δ | V2 alone Δ | bundle Δ |", "|---|---|---|---|---|---|"]
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 16)):
        R = [r for r in syn if lo <= r["w"] < hi]
        if R:
            b0 = rate(R, "baseline")
            L.append(f"| {lo}–{hi} | {len(R)} | {b0:.3f} | " + " | ".join(f"{rate(R, x) - b0:+.3f}" for x in ("h29", "v2", "bundle")) + " |")
    # real: dev + the 15 i pairs, by measured transition width
    import study1d as S1D
    Zd, desc, keys, by_img = BV.dev_load()
    cal, _ = S1D.calibrate(Zd)
    P = BV.params()
    cells = {a_: {} for a_ in arms}
    for k in keys:
        zs = {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Zd[k]["arms"]["SM"]["feats"].items()}
        zh = {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Zd[k]["arms"]["H29"]["feats"].items()}
        cells["baseline"].update(BV.cells_form(Zd[k], "SM", {}, None))
        cells["h29"].update(BV.cells_form(Zd[k], "H29", {}, None))
        cells["v2"].update(BV.cells_form(Zd[k], "SM", zs, P))
        cells["bundle"].update(BV.cells_form(Zd[k], "H29", zh, P))
    IP = [r for k in keys for r in by_img[k] if r["type"] == "i" and r["t"] in widths]
    L += ["", f"Real: dev v2 + the 15, i pairs with a measured 10–90 % transition width ({len(IP)} of "
          f"{sum(1 for k in keys for r in by_img[k] if r['type'] == 'i')}); Δ = |s|-weighted share of the bin's i pairs relaxed (weight form), arm minus step − material.", "",
          "| width (px) | i pairs | step − material relaxed | H29 alone Δ | V2 alone Δ | bundle Δ |", "|---|---|---|---|---|---|"]
    for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 99)):
        Y = [r for r in IP if lo <= widths[r["t"]] < hi]
        if not Y:
            continue
        wy = sum(r["w4"] for r in Y)
        f = lambda a_: sum(r["w4"] for r in Y if cells[a_][r["t"]]["wrel"]) / wy
        L.append(f"| {lo}–{hi if hi < 99 else '∞'} | {len(Y)} | {f('baseline'):.3f} | " + " | ".join(f"{f(x) - f('baseline'):+.3f}" for x in ("h29", "v2", "bundle")) + " |")
    # (d) V2-attributed losses: contour types
    tot = sum(r["info"]["lost_w"] for r in syn)
    agg = {}
    for r in syn:
        for t_, w_ in r["info"]["types"].items():
            agg[t_] = agg.get(t_, 0.0) + w_
    Zs = [z for r in syn for z in r["info"]["z"]]
    L += ["", "## (d) GT weight lost by V2 alone, by the relaxing contour's composition", "",
          "Contour = the step − material component nearest to the lost GT pixel (the gate acts through the nearest detection). "
          "Real pixels: within 1 px of the original image's step − material detections and away from the injected centreline; injected: "
          "within max(2, w / 2) + 2 px of the injected centreline. Mixed = ≥ 20 % of each.", "",
          "| contour type | share of the V2-lost GT weight | contours | median z (V2) | median p | median size (px) |", "|---|---|---|---|---|---|"]
    for t_ in ("injected only", "mixed (real + injected)", "other"):
        zz = [z for z in Zs if z["type"] == t_]
        if not zz and t_ not in agg:
            continue
        med = lambda k: float(np.median([z[k] for z in zz if z[k] is not None])) if zz else float("nan")
        L.append(f"| {t_} | {agg.get(t_, 0) / max(tot, 1e-12):.2f} | {len(zz)} | {med('z'):+.2f} | {med('p'):+.2f} | {med('n'):.0f} |")
    # (e) where the lost pixels sit: distance to the nearest step - material detection, and the gate m
    ld = np.concatenate([np.array(r["info"].get("lost_d", [])) for r in syn]) if syn else np.zeros(0)
    lm = np.concatenate([np.array(r["info"].get("lost_m", [])) for r in syn]) if syn else np.zeros(0)
    lw = np.concatenate([np.array(r["info"].get("lost_wt", [])) for r in syn]) if syn else np.zeros(0)
    kd = np.concatenate([np.array(r["info"].get("kept_d", [])) for r in syn]) if syn else np.zeros(0)
    kw = np.concatenate([np.array(r["info"].get("kept_wt", [])) for r in syn]) if syn else np.zeros(0)
    if len(ld):
        bins = [(0, 1.01), (1.01, 2.01), (2.01, 2.5), (2.5, 3.2), (3.2, 99)]
        L += ["", "## (e) Where the V2-lost GT pixels sit (distance to the nearest step − material detection; gate m there)", "",
              "With the frozen soft map (plateau 2, σ 1) a pixel is relaxed when 0.95 · soft · m > 0.5: at m = 1 out to d ≈ 3.13 px; "
              "at m = 0.55 only out to d ≈ 2.3 px.", "",
              "| d (px) | share of lost GT weight | share of kept GT weight (relaxed by both) | median m of lost pixels |", "|---|---|---|---|"]
        for lo, hi in bins:
            sl, sk = (ld >= lo) & (ld < hi), (kd >= lo) & (kd < hi)
            L.append(f"| {lo:g}–{hi if hi < 99 else '∞'} | {lw[sl].sum() / max(lw.sum(), 1e-12):.2f} | {kw[sk].sum() / max(kw.sum(), 1e-12):.2f} | "
                     f"{np.median(lm[sl]) if sl.any() else float('nan'):.2f} |")
        L += ["", f"Gate m of the lost pixels: median {np.median(lm):.2f}, 10th–90th pct {np.percentile(lm, 10):.2f}–{np.percentile(lm, 90):.2f}. "
              f"For reference, the frozen sigmoid (t 1, w 6) gives m = 0.54 at z = 0, 0.58 at z = −1, 0.66 at z = −3, 0.76 at z = −6."]
    rd = DOC / "d0_mechanism.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "d0_mechanism.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gloss", "build", "run", "report", "isd-error", "d0-mechanism"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report-only", action="store_true", help="isd-error: re-report from the saved results")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"gloss": cmd_gloss, "build": cmd_build, "run": cmd_run, "report": cmd_report, "isd-error": cmd_isd_error, "d0-mechanism": cmd_d0_mechanism}[a.cmd](a)


if __name__ == "__main__":
    main()
