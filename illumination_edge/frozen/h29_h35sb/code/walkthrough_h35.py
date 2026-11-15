#!/usr/bin/env python3
"""H35: constrained additive-term model for glossy surfaces, on top of candidate 1 (descriptive what-if; dev v2 +
synthetic only, held-out protected).

    illumination_edge/run.sh walkthrough_h35.py build [--workers 6]   # glossy lightness-only stress set (once)
    illumination_edge/run.sh walkthrough_h35.py run   [--workers 6]   # -> walkthrough/step3/H35.md

Candidate 1 = step - material with H29 material edges (coarse check skipped where fine D >= 8) + soft map 1 / 1.
H35 releases material-edge pixels that a constrained neutral additive term S makes shadow-consistent; the released
pixels leave the material edges (then pieces < 10 px are dropped, the detector's min length) and the step pixels are
subtracted as before. Only candidate pixels are tested: material pixels within 2 px of a raw step pixel.

Per candidate pixel: material_edges' fine half-disk statistics at its strongest orientation (major_edges.me_stats:
radius 4, guard 1.5): log-mean step dm (= log A - log B), linear side means A, B, in-plane texture T_L, T_R, D_tex.
With an additive offset S (per channel), the corrected step is dm + log((A - S) / (B - S)) - log(A / B);
D(S) = hypot(D_mu(S), D_tex) as material_edges computes D_mu (alpha 0.06, floor 0.03); valid only if
S < 0.95 min(A, B) per channel.
Constraints (all on = H35):
  surface-shared  one S per surface. Surface = geom region (make_benchmark.geom_regions of geom_v1_1 w) split by the
                  lit side's in-plane log chroma (greedy clusters of radius 0.05). S* = argmin over a 40-value grid of
                  mean(min(D_i(S), 8)) over the surface's candidate pixels. Off: per-pixel argmin of D_i(S).
  bound           S <= the surface's (geom region's) darkest valid pixel per channel (5x5 mean). Off: only the
                  per-pixel validity S < 0.95 min(A, B).
  neutrality      S equal in all channels. Off: S a 3-vector (8 values per channel, surface-shared).
  direction       the observed in-plane residual P_perp(dm) points the way the additive term pushes it,
                  P_perp(S (1/A - 1/B)) (the dark side desaturating toward neutral): cosine >= 0.5. Off: no test.
  A pixel is released when S > 0, D(S) < 2 (the detector's lo) and the direction test passes.
  "unconstrained" = per-pixel neutral S, no bound, no direction (as major_edges (a) without the contour smoothing).
"Grows with darkness" is reported, not gated: per surface with >= 10 released pixels, the Spearman correlation of the
observed in-plane residual |P_perp(dm)| with the predicted |P_perp(S (1/A - 1/B))|.

Dev: D(lambda) for C1 + H35 vs C1, weight form (primary) and centre form (secondary), as walkthrough_gate.py
(HELDOUT_PROTOCOL 5a statistic, image bootstrap 2000, seed 0, lambda 0.25 / 0.5); (a) R-ADD misses no longer
removed; (b) m pairs newly confused, split by angle class (lightness-like = colour-blind / chromatic / dark-noisy);
(c) each constraint dropped in turn.
Synthetic (frozen material edges; H29 needs the walkthrough caches, which exist for dev only):
  glossy             benchmark v2 shadows + neutral S on 1-2 geom regions (major_edges glossy): |s(4)|-weighted shadow
                     recall (GT centreline within t = max(2, w/2) px of an illumination detection);
  lightness-only     single-material lightness-only edges (stress_lightonly): illumination rate on the boundary
                     (within 2 px), |s(4)|-weighted;
  glossy lightness-only (new, `build`): the lightness-only images with a neutral S ~ U[100, 600] (+ shot noise, as
                     the glossy set) on each geom region that holds a mask: the stress case for H35.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

import common as C
import walkthrough as W
import walkthrough_step3 as S3
import walkthrough_gate as G

OUT = W.DOC / "step3"
GL2 = C.OUT / "major" / "glossy_lightonly"
TAU, COS, CHROMA_R, NS, NNN, CLIP = 2.0, 0.5, 0.05, 40, 8, 8.0
CONFIGS = {"H35 (all constraints)": dict(shared=1, bound=1, neutral=1, direction=1),
           "H35 − surface-shared S": dict(shared=0, bound=1, neutral=1, direction=1),
           "H35 − bound": dict(shared=1, bound=0, neutral=1, direction=1),
           "H35 − neutrality": dict(shared=1, bound=1, neutral=0, direction=1),
           "H35 − direction": dict(shared=1, bound=1, neutral=1, direction=0),
           "unconstrained": dict(shared=0, bound=0, neutral=1, direction=0)}
C1, FZ = "candidate 1", "frozen (2/1)"


# ---------------------------------------------------------------- the release model
def prep(rec):
    P = {k: rec[k].astype(np.float64) for k in ("A", "B", "dm", "u", "Dtex")}
    P["u"] /= np.maximum(np.linalg.norm(P["u"], axis=1, keepdims=True), 1e-12)
    P["A"], P["B"] = np.maximum(P["A"], 1e-3), np.maximum(P["B"], 1e-3)
    P["den"] = np.sqrt(0.03 ** 2 + (rec["TL"] + rec["TR"]).astype(np.float64) / 4)
    P["pmax"] = 0.95 * np.minimum(P["A"], P["B"])                     # per channel
    perp = lambda v: v - (v * P["u"]).sum(1, keepdims=True) * P["u"]
    P["obs"] = perp(P["dm"])
    P["g"] = perp(1 / P["A"] - 1 / P["B"])                            # direction of a neutral S's push (per unit S)
    P["perp"] = perp
    return P


def D_of(P, idx, Sv):
    """D(S) for pixels idx and offsets Sv (len(idx), K, 3); inf where invalid."""
    A, B = P["A"][idx][:, None], P["B"][idx][:, None]
    valid = (Sv < P["pmax"][idx][:, None]).all(-1)
    corr = np.log(np.maximum(A - Sv, 1e-6)) - np.log(np.maximum(B - Sv, 1e-6)) - (np.log(A) - np.log(B))
    dmS = P["dm"][idx][:, None] + corr
    u = P["u"][idx][:, None]
    dpar = (u * dmS).sum(-1)
    dmu = np.sqrt(np.maximum((dmS ** 2).sum(-1) - dpar ** 2, 0))
    Dmu = np.maximum(dmu - 0.06 * np.abs(dpar), 0) / P["den"][idx][:, None]
    return np.where(valid, np.hypot(Dmu, P["Dtex"][idx][:, None]), np.inf)


def _perp_sub(P, idx, Sv):
    v = Sv * (1 / P["A"][idx] - 1 / P["B"][idx])
    u = P["u"][idx]
    return v - (v * u).sum(1, keepdims=True) * u


def surfaces(P, regions, rr, cc):
    reg = regions[rr, cc]
    la, lb = np.log(P["A"]).mean(1), np.log(P["B"]).mean(1)
    lit = np.log(np.where((la >= lb)[:, None], P["A"], P["B"]))
    lch = P["perp"](lit)
    surf = np.full(len(rr), -1, np.int64)
    sid = 0
    for g in np.unique(reg):
        rem = np.flatnonzero(reg == g)
        while len(rem):
            c0 = np.median(lch[rem], 0)
            seed = rem[np.argmin(np.linalg.norm(lch[rem] - c0, axis=1))]
            ctr = lch[seed]
            for _ in range(2):
                mem = rem[np.linalg.norm(lch[rem] - ctr, axis=1) <= CHROMA_R]
                ctr = lch[mem].mean(0)
            mem = rem[np.linalg.norm(lch[rem] - ctr, axis=1) <= CHROMA_R]
            if not len(mem):
                mem = np.array([seed])
            surf[mem] = sid
            sid += 1
            rem = np.setdiff1d(rem, mem)
    return surf, reg


def region_dark(img, regions):
    I = img.astype(np.float32)
    valid = np.all((I > 0) & (I < 65000), -1).astype(np.float32)
    v5 = cv2.blur(valid, (5, 5)) >= 0.999
    ids = np.arange(int(regions.max()) + 1)
    out = np.zeros((len(ids), 3))
    for c in range(3):
        b = np.where(v5, cv2.blur(I[..., c], (5, 5)), np.inf)
        out[:, c] = ndi.minimum(b, labels=regions, index=ids)
    out[~np.isfinite(out)] = 0
    return out


def release(P, surf, reg, dark, cfg):
    """Released bool per candidate pixel, and per-surface info."""
    n = len(surf)
    rel = np.zeros(n, bool)
    info = []
    if not n:
        return rel, info
    if not cfg["shared"]:
        if cfg["bound"]:
            smax = np.minimum(dark[reg].min(1), P["pmax"].min(1))
        else:
            smax = P["pmax"].min(1)
        fr = np.arange(NS) / NS
        Sg = np.maximum(smax, 0)[:, None] * fr[None]
        D = np.concatenate([D_of(P, np.arange(i, min(i + 4096, n)), np.repeat(Sg[i:i + 4096, :, None], 3, -1)) for i in range(0, n, 4096)])
        k = np.argmin(D, 1)
        S = Sg[np.arange(n), k]
        ok = (S > 0) & (D[np.arange(n), k] < TAU)
        if cfg["direction"]:
            ok &= _cos_rows(P, np.arange(n), np.repeat(S[:, None], 3, 1)) >= COS
        return ok, [dict(S=float(np.median(S[ok])) if ok.any() else 0.0, n=n, n_rel=int(ok.sum()))]
    for s in np.unique(surf):
        idx = np.flatnonzero(surf == s)
        g = reg[idx[0]]
        if cfg["neutral"]:
            smax = dark[g].min() if cfg["bound"] else P["pmax"][idx].min(1).max()
            Sk = np.maximum(smax, 0) * np.arange(NS) / NS
            Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), NS, 3))
            D = D_of(P, idx, Sv)
            cost = np.minimum(D, CLIP).mean(0)
            k = int(np.argmin(cost))
            Svec, Dk = np.full(3, Sk[k]), D[:, k]
        else:
            smax = dark[g] if cfg["bound"] else P["pmax"][idx].max(0)
            grid = [np.maximum(smax[c], 0) * np.arange(NNN) / NNN for c in range(3)]
            combos = np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 3)
            best, bk, bD = np.inf, 0, None
            for j in range(0, len(combos), 64):
                Sv = np.broadcast_to(combos[j:j + 64][None], (len(idx), len(combos[j:j + 64]), 3))
                D = D_of(P, idx, Sv)
                cost = np.minimum(D, CLIP).mean(0)
                kk = int(np.argmin(cost))
                if cost[kk] < best:
                    best, bk, bD = cost[kk], j + kk, D[:, kk]
            Svec, Dk = combos[bk], bD
        ok = (Svec.max() > 0) & (Dk < TAU)
        if cfg["direction"] and Svec.max() > 0:
            ok &= _cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= COS
        rel[idx] = ok
        rho = None
        if ok.sum() >= 10:
            pm = np.linalg.norm(_perp_sub(P, idx[ok], np.broadcast_to(Svec, (ok.sum(), 3))), axis=1)
            rho = float(spearmanr(np.linalg.norm(P["obs"][idx[ok]], axis=1), pm)[0])
        info.append(dict(S=[float(x) for x in Svec], n=len(idx), n_rel=int(ok.sum()), rho=rho))
    return rel, info


def _cos_rows(P, idx, Sv):
    pred = _perp_sub(P, idx, Sv)
    o = P["obs"][idx]
    return (o * pred).sum(1) / np.maximum(np.linalg.norm(o, axis=1) * np.linalg.norm(pred, axis=1), 1e-12)


def released_material(mat, rr, cc, rel):
    m = mat.copy()
    m[rr[rel], cc[rel]] = False
    lab, nl = ndi.label(m, structure=np.ones((3, 3)))
    if nl:
        ln = np.bincount(lab.ravel(), minlength=nl + 1)
        ln[0] = 0
        m &= (ln >= 10)[lab]
    return m


def run_configs(img, isd, mat, step, regions):
    """Material masks per config (plus diagnostics) for one image."""
    import major_edges as MJ
    cand = mat & (C.dist_to(step) <= 2)
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = prep(rec)
    surf, reg = surfaces(P, regions, rr, cc)
    dark = region_dark(img, regions)
    out, diag = {}, {}
    for name, cfg in CONFIGS.items():
        rel, info = release(P, surf, reg, dark, cfg)
        out[name] = released_material(mat, rr, cc, rel)
        diag[name] = dict(n_cand=int(len(rr)), n_rel=int(rel.sum()), surfaces=info)
    return out, diag


# ---------------------------------------------------------------- dev
def _dev_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import make_benchmark as MB
    import m_confusion as MC
    stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    il = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    pre = sp["fcand"].astype(bool) & (sp["support"].astype(bool) | (me["fine"].astype(np.float32) >= 2 * W.HI))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    mat2 = pre & (ln >= 10)[lab]
    il1 = raw & ~(C.dist_to(mat2) <= 2)
    assert np.array_equal(il1, S3.h29_mask(stem, raw)[0])
    zg = np.load(cfg["geom"] / f"{stem}.npz")
    gw = zg["w"].astype(np.float32)
    up = lambda a: cv2.resize(a.astype(np.float32), (Wd, H), interpolation=cv2.INTER_LINEAR)
    w_nl = np.minimum(up(zg["depth_w_net"]), up(zg["fold_w_net"]))
    regions = MB.geom_regions(gw)
    mats, diag = run_configs(img, isd, mat2, raw, regions)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    geo = {}
    for r in recs:
        q = pairs[r["t"]]
        a, b, Lseg, u = W.geo(q)
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        sel = np.abs(zt - r["edge_pos"]) <= 2
        geo[r["t"]] = (q, a, u, zr[sel], zc[sel])
    V = {FZ: (il, 2), C1: (il1, 1)}
    for k, m in mats.items():
        V[k] = (raw & ~(C.dist_to(m) <= 2), 1)
    out = {}
    for k, (mask, r0) in V.items():
        wi, nl = G.soft_map(mask, r0, 1)
        cell = S3.evaluate(mask, wi, recs, geo, gw, w_nl)
        ml = MJ.long_only(mask, G.LONG)
        for r, e in zip(recs, cell):
            zr, zc = geo[r["t"]][3], geo[r["t"]][4]
            if r["type"] == "m":
                relx = (wi[zr, zc] < 0.5) if len(zr) else np.zeros(0, bool)
                e["wconf"] = bool(relx.any())
                e["wconf_long"] = bool((relx & nl[zr, zc]).any())
                e["hit_long"] = len(MC.seg_hits(geo[r["t"]][0], ml)) > 0
        out[k] = cell
    return stem, out, diag


# ---------------------------------------------------------------- synthetic
def syn_items():
    import major_edges as MJ
    items = [("glossy", n, p, isd, st, mt, ex) for n, p, isd, st, mt, ex in MJ.set_items("glossy") if not ex["is_orig"]]
    items += [("lightness", n, p, isd, st, mt, ex) for n, p, isd, st, mt, ex in MJ.set_items("lightness")]
    if (GL2 / "manifest.csv").exists():
        with open(GL2 / "manifest.csv") as f:
            for r in csv.DictReader(f):
                items.append(("glossy_lightonly", r["id"], GL2 / "images" / f"{r['id']}.tif", r["isd"], GL2 / "step" / f"{r['id']}.npz",
                              GL2 / "material" / f"{r['id']}.npz", dict(stem=r["stem"], src_id=r["src_id"])))
    return items


def _syn_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import make_benchmark as MB
    setname, name, p, isd_p, st_p, mt_p, ex = job
    img = C.load_rgb(p)
    H, Wd = img.shape[:2]
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    step, _ = MJ.step_load(st_p)
    mat = np.load(mt_p)["edges"].astype(bool)
    d = MJ.load_cache("lightness" if setname == "glossy_lightonly" else setname, ex["src_id"] if setname == "glossy_lightonly" else name)
    w, _ = C.load_geom(ex["stem"], (H, Wd))
    mats, diag = run_configs(img, isd, mat, step, MB.geom_regions(w))
    r, c = d["gt_r"].astype(int), d["gt_c"].astype(int)
    wt = np.abs(d["gt_s4"].astype(np.float64))
    tol = float(d["gt_t"]) if setname == "glossy" else d["gt_tp"].astype(np.float64)
    res = {}
    for k, m in [("frozen material", mat)] + list(mats.items()):
        ill = step & ~(C.dist_to(m) <= 2)
        hit = C.dist_to(ill)[r, c] <= tol
        res[k] = ((wt * hit).sum(), wt.sum(), int(hit.sum()), len(hit))
    return setname, name, res, {k: (v["n_cand"], v["n_rel"]) for k, v in diag.items()}


def _gl2_one(job):
    cv2.setNumThreads(1)
    import make_benchmark as MB
    i, name, p, isd_p, ex = job
    rng = np.random.default_rng([0, i, 35])
    img = C.load_rgb(p)
    I = img.astype(np.float64)
    gt = np.load(ex["gt"])
    lab = gt["label"]
    w, _ = C.load_geom(ex["stem"], img.shape)
    regions = MB.geom_regions(w)
    chosen = sorted({int(np.bincount(regions[lab == k].ravel()).argmax()) for k in np.unique(lab[lab > 0])})
    noise = C.ME.estimate_noise(img)
    S_vals = {k: float(rng.uniform(100, 600)) for k in chosen}
    for k, S in S_vals.items():
        m = regions == k
        for c in range(3):
            I[..., c][m] += S + rng.normal(0, np.sqrt(max(noise[c][0], 0) * S), int(m.sum()))
    nm = name + "_gl"
    C.save_rgb(GL2 / "images" / f"{nm}.tif", np.clip(np.rint(I), 0, 65535).astype(np.uint16))
    return dict(id=nm, src_id=name, stem=ex["stem"], isd=str(isd_p), regions=json.dumps(chosen),
                S=json.dumps({str(k): round(v, 1) for k, v in S_vals.items()}))


def _mat_one(job):
    cv2.setNumThreads(1)
    p, isd_p, out = job
    img = C.load_rgb(p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    np.savez_compressed(out, edges=C.ME.detect(img, isd)["edges"].astype(bool))


def cmd_build(args):
    import baseline_ref as BR
    import major_edges as MJ
    for sub in ("images", "step", "material"):
        (GL2 / sub).mkdir(parents=True, exist_ok=True)
    items = [(i, n, p, isd, ex) for i, (n, p, isd, st, mt, ex) in enumerate(MJ.set_items("lightness"))]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = list(ex.map(_gl2_one, items))
    with open(GL2 / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    BR.step_batch(GL2 / "images", GL2 / "step", args.workers)
    jobs = [(str(GL2 / "images" / f"{r['id']}.tif"), r["isd"], str(GL2 / "material" / f"{r['id']}.npz")) for r in rows]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(_mat_one, jobs))
    print(f"glossy lightness-only: {len(rows)} images; S per region U[100, 600]")


# ---------------------------------------------------------------- report
def dlambda_rows(X, cb, keys, ref_of):
    stems = sorted({r["image"] for r in X})
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    IB = [r for r in X if r["type"] != "m"]
    M_ = [r for r in X if r["type"] == "m"]
    st = {k: {f: G.pooled(IB if f in ("wrelax", "hit") else M_, cb[k], f, stems) for f in ("wrelax", "hit", "wconf_long", "hit_long")} for k in keys}
    ratio = lambda a: (a[:, 0].sum() / max(a[:, 1].sum(), 1e-12), a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12))

    def dstat(k, ref, rf, cf):
        (rv, rb), (rv0, rb0) = ratio(st[k][rf]), ratio(st[ref][rf])
        (cv, cb_), (cv0, cb0) = ratio(st[k][cf]), ratio(st[ref][cf])
        o = dict(dr=rv - rv0, dc=cv - cv0)
        for lam in G.LAMS:
            lo, hi = np.percentile((rb - rb0) - lam * (cb_ - cb0), [2.5, 97.5])
            o[lam] = (o["dr"] - lam * o["dc"], lo, hi)
        return o

    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    L = ["| variant | weight: Δrecall / Δconf_long | weight D(0.25) | weight D(0.5) | centre: Δrecall / Δconf_long | centre D(0.25) | centre D(0.5) |",
         "|---|---|---|---|---|---|---|"]
    for k in keys:
        ref = ref_of(k)
        if ref is None:
            continue
        w_, c_ = dstat(k, ref, "wrelax", "wconf_long"), dstat(k, ref, "hit", "hit_long")
        L.append(f"| {k} vs {'frozen' if ref == FZ else 'C1'} | {w_['dr']:+.3f} / {w_['dc']:+.3f} | {fm(w_[0.25])} | {fm(w_[0.5])} | "
                 f"{c_['dr']:+.3f} / {c_['dc']:+.3f} | {fm(c_[0.25])} | {fm(c_[0.5])} |")
    return L, st, ratio


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = W.set_config("dev")
    D = json.loads((W.OUT / "desc_dev.json").read_text())["recs"]
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        dev = list(ex.map(_dev_one, [(s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]))
        syn = list(ex.map(_syn_one, syn_items()))
    cells, diag = {}, {}
    for stem, out, dg in dev:
        diag[stem] = dg
        for k, v in out.items():
            cells.setdefault(k, []).extend(v)
    json.dump(dict(cells=cells, diag=diag, syn=syn), open(W.OUT / "h35_dev.json", "w"), default=float)
    by_d = {r["t"]: r for r in D}
    bad = [e["t"] for e in cells[FZ] if bool(e["hit"]) != bool(by_d[e["t"]]["hit"])]
    keys = list(cells)
    cb = {k: {e["t"]: e for e in cells[k]} for k in keys}
    L = ["# H35: constrained additive term on top of candidate 1 (dev v2 + synthetic; descriptive)", "",
         "Held-out protected (the queued held-out rows are deferred). Definitions: `walkthrough_h35.py` docstring. "
         "|s(4)|-weighted; weight-based figures primary. Frozen check: " + ("ok" if not bad else f"{len(bad)} mismatches") + ".", "",
         "## Released candidate pixels (dev)", "",
         "| config | " + " | ".join(s[-3:] for s in diag) + " | all |", "|---|" + "---|" * (len(diag) + 1)]
    for k in CONFIGS:
        a = [(d[k]["n_rel"], d[k]["n_cand"]) for d in diag.values()]
        L.append(f"| {k} | " + " | ".join(f"{x} / {y}" for x, y in a) + f" | {sum(x for x, _ in a)} / {sum(y for _, y in a)} |")
    rho = [s_["rho"] for d in diag.values() for s_ in d["H35 (all constraints)"]["surfaces"] if s_.get("rho") is not None]
    S84 = [s_ for s_ in diag["taiwei_cui_084"]["H35 (all constraints)"]["surfaces"] if s_["n_rel"]]
    L += ["", f"Grows with darkness (H35, surfaces with >= 10 released pixels): n {len(rho)}, Spearman median "
          f"{np.median(rho) if rho else float('nan'):.2f} (range {min(rho) if rho else float('nan'):.2f} to {max(rho) if rho else float('nan'):.2f}). "
          f"084 surfaces with releases: " + "; ".join(f"S {s_['S'][0]:.0f}, {s_['n_rel']} / {s_['n']} px" for s_ in sorted(S84, key=lambda s_: -s_["n_rel"])[:6]) + ".", ""]
    ref_of = lambda k: None if k == FZ else (FZ if k == C1 else C1)
    for lab_, X in (("dev (10)", D), ("dev without 084", [r for r in D if r["image"] != "taiwei_cui_084"])):
        ts = {r["t"] for r in X}
        Ms = {k: S3.metrics(X, [e for e in cells[k] if e["t"] in ts]) for k in keys}
        rows, st, ratio = dlambda_rows(X, cb, keys, ref_of)
        L += [f"## {lab_}", "", "### Decision statistics (C1 + H35 configs vs C1; C1 vs frozen)", "",
              "D(λ) with 95% image-bootstrap CI; ✓ = lower bound > 0.", ""] + rows
        L += ["", "### Totals", "",
              "| variant | i+b recall: weight / centre | non-thin: weight / centre | thin: weight / centre | conf_long: weight / centre | harm now: weight / zone / strict | Laplacian restricted: weight / zone / strict |",
              "|---|---|---|---|---|---|---|"]
        for k in keys:
            M = Ms[k]
            L.append(f"| {k} | {M['wrec']:.3f} / {M['rec']:.3f} | {M['wrec_non']:.3f} / {M['rec_non']:.3f} | {M['wrec_thin']:.3f} / {M['rec_thin']:.3f} | "
                     f"{ratio(st[k]['wconf_long'])[0]:.3f} / {ratio(st[k]['hit_long'])[0]:.3f} | {M['weight']:.3f} / {M['zone']:.3f} / {M['strict']:.3f} | "
                     f"{M['weight_nl']:.3f} / {M['zone_nl']:.3f} / {M['strict_nl']:.3f} |")
        # (a) recall recoveries
        RA = [r for r in X if r["failure"] == "recall" and r["class"] == "R-ADD"]
        RP = [r for r in X if r["type"] != "m" and "R-ADD-PARTIAL" in (r.get("flags") or [])]
        MISS = [r for r in X if r["failure"] == "recall"]
        L += ["", "### (a) Recall: misses the S-corrected material test stops removing (count; centre hit / weight-relaxed)", "",
              f"| variant | R-ADD ({len(RA)}) | R-ADD-PARTIAL flag ({len(RP)}) | all recall misses ({len(MISS)}) | i/b pairs newly lost vs C1 (centre / weight) |", "|---|---|---|---|---|"]
        for k in keys:
            f = lambda Y: f"{sum(cb[k][r['t']]['hit'] for r in Y)} / {sum(cb[k][r['t']]['wrelax'] for r in Y)}"
            IBX = [r for r in X if r["type"] != "m"]
            lost = f"{sum(cb[C1][r['t']]['hit'] and not cb[k][r['t']]['hit'] for r in IBX)} / {sum(cb[C1][r['t']]['wrelax'] and not cb[k][r['t']]['wrelax'] for r in IBX)}"
            L.append(f"| {k} | {f(RA)} | {f(RP)} | {f(MISS)} | {lost} |")
        # (b) risk: m pairs newly confused vs C1
        groups = [("lightness-like (colour-blind)", "lightness-like"), ("chromatic", "chromatic"), ("dark/noisy", "dark/noisy")]
        M_ = [r for r in X if r["type"] == "m"]
        L += ["", "### (b) Risk: m pairs newly confused vs candidate 1 (centre at the boundary / weight-relaxed at the boundary / new weight harm)", "",
              "| variant | " + " | ".join(f"{g} ({sum(r['angle_class'] == a for r in M_)})" for g, a in groups) + " |", "|---|" + "---|" * len(groups)]
        for k in keys:
            if k in (FZ, C1):
                continue
            cells_ = []
            for _, a in groups:
                Y = [r for r in M_ if r["angle_class"] == a]
                n1 = sum(cb[k][r["t"]]["at_b"] and not cb[C1][r["t"]]["at_b"] for r in Y)
                n2 = sum(cb[k][r["t"]]["wconf"] and not cb[C1][r["t"]]["wconf"] for r in Y)
                n3 = sum(cb[k][r["t"]]["weight"] and not cb[C1][r["t"]]["weight"] for r in Y)
                cells_.append(f"{n1} / {n2} / {n3}")
            L.append(f"| {k} | " + " | ".join(cells_) + " |")
        I = [r for r in X if r["type"] == "i" and np.isfinite(r["dpar"])]
        bl = [(lo_, hi_, [r for r in I if lo_ <= abs(r["dpar"]) < hi_]) for lo_, hi_ in G.BINS]
        bl = [b for b in bl if b[2]]
        L += ["", "### Weight-relaxed recall by i-pair |dpar|", "",
              "| variant | " + " | ".join(f"{lo_}–{hi_ if hi_ < 99 else '∞'} (n {len(Y)})" for lo_, hi_, Y in bl) + " |", "|---|" + "---|" * len(bl)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{sum(r['w4'] for r in Y if cb[k][r['t']]['wrelax']) / sum(r['w4'] for r in Y):.3f}" for _, _, Y in bl) + " |")
        L.append("")
    # synthetic
    sets = [("glossy", "glossy: shadow recall (want ↑)"), ("lightness", "lightness-only: illumination rate (want ~0)"),
            ("glossy_lightonly", "glossy lightness-only: illumination rate (want ~0)")]
    vk = ["frozen material"] + list(CONFIGS)
    L += ["## Synthetic (frozen material edges + H35 release; |s(4)|-weighted, unweighted in brackets)", "",
          "| variant | " + " | ".join(f"{t} (n {sum(1 for s in syn if s[0] == k)})" for k, t in sets) + " |", "|---|" + "---|" * len(sets)]
    for v in vk:
        cl = []
        for k, _ in sets:
            R = [s[2][v] for s in syn if s[0] == k]
            if not R:
                cl.append("-")
                continue
            a = np.sum(R, 0)
            cl.append(f"{a[0] / max(a[1], 1e-12):.3f} ({a[2] / max(a[3], 1):.3f})")
        L.append(f"| {v} | " + " | ".join(cl) + " |")
    L += ["", "Released / candidate pixels on synthetic: " + "; ".join(
        f"{k}: " + ", ".join(f"{v.split(' ')[-1] if v != 'unconstrained' else 'unconstr.'} {sum(s[3][v][1] for s in syn if s[0] == k)} / {sum(s[3][v][0] for s in syn if s[0] == k)}"
                             for v in ("H35 (all constraints)", "unconstrained")) for k, _ in sets) + ".", ""]
    rd = OUT / "H35.reading.md"
    if rd.exists():
        L += [rd.read_text().rstrip()]
    (OUT / "H35.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    {"build": cmd_build, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
