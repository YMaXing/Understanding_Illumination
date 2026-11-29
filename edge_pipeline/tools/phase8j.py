#!/usr/bin/env python3
"""Phase 8j (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8j (parallel)". Outputs under
outputs/phase8j/.

    edge_pipeline/run_cpu.sh tools/phase8j.py band   [--workers 24]   # Part 3: per-node adaptive radius cache (label-free)
    edge_pipeline/run_cpu.sh tools/phase8j.py check7g                 # Part 3: w vs 7g's adaptive-band bundles (when they exist)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8j"
BAND = OUT / "band"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8j"
SIGMAS = (2, 4, 8, 16)
CREATED = "2026-11-29T00:00:00"


# ---------------------------------------------------------------- Part 3: the pinned adaptive band (label-free cache)
def _band_pre(job):
    """s(σ), σ ∈ {2, 4, 8, 16}, at the step nodes with export_fields' own call, IM.pixel_s(IM.smooth(L, σ), rows, cols, σ)
    with L = IM.lum(img), in float32 (owner amendment: s(16) the same way, recomputed from the image); s(2), s(4), s(8)
    checked equal to the export. Available where both ±2σ sample points lie inside the image."""
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    SRC.ie_path()
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    setname, stem = job
    ev, g, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    st = g.src["step"]
    rr, cc = g.rr[st].astype(int), g.cc[st].astype(int)
    H, W = img.shape[:2]
    L = IM.lum(img)
    S, A, ok = {}, {}, True
    for sg in (2, 4, 8, 16):
        Ls = IM.smooth(L, float(sg))
        v = IM.pixel_s(Ls, rr, cc, float(sg))
        if sg != 16:
            ok &= bool(np.array_equal(v, ev.get(f"step.abs_s{sg}")[rr, cc]))
        gy, gx = np.gradient(Ls)
        nx, ny = gx[rr, cc], gy[rr, cc]
        nn = np.maximum(np.hypot(nx, ny), 1e-12)
        nx, ny = nx / nn, ny / nn
        d = 2 * sg
        r1, c1, r2, c2 = rr + d * ny, cc + d * nx, rr - d * ny, cc - d * nx
        inside = lambda r_, c_: (r_ >= 0) & (r_ <= H - 1) & (c_ >= 0) & (c_ <= W - 1)
        S[sg], A[sg] = v.astype(np.float32), inside(r1, c1) & inside(r2, c2)
    tmp = BAND / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez(tmp / f"{stem}_s.npz", **{f"s{k}": S[k] for k in S}, **{f"a{k}": A[k] for k in A})
    return dict(stem=stem, image=str(AD.image_inputs(setname, stem)["image"]), export_equal=ok, n_step=int(st.sum()))


def _band_post(job):
    from edge_pipeline import adapters as AD
    setname, stem = job
    _, g, _ = AD.load(setname, stem)
    tmp = BAND / "tmp"
    with np.load(tmp / f"{stem}_s.npz") as z:
        S = {k: z[f"s{k}"].astype(np.float32) for k in SIGMAS}
        A = {k: z[f"a{k}"] for k in SIGMAS}
    sig = np.array(SIGMAS, np.float32)
    M = np.stack([np.where(A[k], np.abs(S[k]), np.nan) for k in SIGMAS], 1)          # (n_step, 4)
    mx = np.nanmax(np.where(np.isfinite(M), M, -np.inf), 1)
    hit = np.isfinite(M) & (M >= np.float32(0.9) * mx[:, None])
    any_ = hit.any(1)
    first = np.argmax(hit, 1)
    sstar = np.where(any_, sig[first], np.nan).astype(np.float32)
    node_sigma = np.full(g.n, np.nan, np.float32)
    node_sigma[g.src["step"]] = sstar
    np.savez_compressed(BAND / f"{stem}.npz", node_sigma=node_sigma)
    return dict(stem=stem, sha=file_sha256(BAND / f"{stem}.npz"), n_unavailable=int((~any_).sum()),
                counts={f"{v:g}": int((sstar == v).sum()) for v in SIGMAS}, avail16=float(A[16].mean()))


def cmd_band(a):
    jobs = SRC.jobs_42() + SRC.jobs_38()
    pre = pool(_band_pre, jobs, a.workers)
    post = pool(_band_post, jobs, a.workers)
    man = dict(definition="pinned scale-adaptive band (METRICS.md Phase 8j Part 3): node_sigma = σ*_node, the smallest σ in {2,4,8,16} with "
                          "|s(σ)| ≥ 0.9 × the maximum over the available scales; NaN off the step source or with no available scale",
               npz_sha256={r["stem"]: r["sha"] for r in sorted(post, key=lambda r: r["stem"])})
    (BAND / "manifest.json").write_text(json.dumps(man, indent=1))
    S = dict(n=len(post), export_equal_s248=int(sum(r["export_equal"] for r in pre)), manifest_sha256=file_sha256(BAND / "manifest.json"),
             node_sigma_counts={f"{v:g}": int(sum(r["counts"][f"{v:g}"] for r in post)) for v in SIGMAS},
             n_unavailable=int(sum(r["n_unavailable"] for r in post)), avail16_mean=float(np.mean([r["avail16"] for r in post])))
    (OUT / "band.json").write_text(json.dumps(dict(summary=S, per_image=post), indent=1))
    print(json.dumps(S, indent=1))
    if S["export_equal_s248"] != len(jobs):
        raise SystemExit("the recomputed s(2), s(4), s(8) differ from the export")


def _gate6_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    from edge_pipeline import policy as PO
    setname, stem = job
    b = BU.read(V1B / BASE, stem)
    ref = BU.read(SRC.OUT / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4", stem).w
    cfg = HA.policy_config(b)
    g = b.graph
    a, _ = PO.illum_a(g, cfg)
    wc = cfg.weight
    fin = lambda R: np.clip(PO.transfer(R, wc.gammas()[0], wc.w_min), float(wc.w_min), 1).astype(np.float32)
    w_pin = fin(PO.illum_relaxation_adaptive(g, a, np.full(g.n, 2.0, np.float32)))
    w_lit = fin(PO.illum_relaxation_adaptive(g, a, np.full(g.n, 2.0, np.float32), 1.0))
    w_8i_dil = fin(PO.illum_relaxation_dilation(g.raster(a), 2.0, 2.0 / 3.0))
    w_8i_edt = fin(PO.illum_relaxation_edt(g.raster(a), 2.0, 2.0 / 3.0))
    out = {}
    for nm, w in (("pinned", w_pin), ("pinned_literal_ksigma1", w_lit), ("8i_kernel_dilation", w_8i_dil), ("8i_kernel_edt", w_8i_edt)):
        d = np.abs(w.astype(np.float64) - ref)
        out[nm] = dict(equal=bool(np.array_equal(w, ref)), n_diff=int((d > 0).sum()), max_abs=float(d.max()),
                       pass_fail_diff=int(((w < 0.5) != (ref < 0.5)).sum()))
    return dict(stem=stem, **out)


def cmd_gate6(a):
    res = pool(_gate6_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    S = {nm: dict(equal=int(sum(r[nm]["equal"] for r in res)), n_diff_pixels=int(sum(r[nm]["n_diff"] for r in res)),
                  max_abs=float(max(r[nm]["max_abs"] for r in res)), pass_fail_diff_pixels=int(sum(r[nm]["pass_fail_diff"] for r in res)))
         for nm in ("pinned", "pinned_literal_ksigma1", "8i_kernel_dilation", "8i_kernel_edt")}
    (OUT / "gate6.json").write_text(json.dumps(dict(summary=S, per_image=res), indent=1))
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- configs
def make_config(name, header, band=True, resolvers=(), policy_lines=(), replace=None):
    """illum_only_regions_v1 + the adaptive band (+ resolvers before the reserved slots, + policy lines after r_sub)."""
    from edge_pipeline import config as CF
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    out = [f"# {name}: {header} Not adopted."]
    for ln in src[k:]:
        st = ln.strip()
        if st.startswith("name:") and not ln.startswith(" "):
            ln = f"name: {name}"
        for old, new in (replace or {}).items():
            if st.startswith(old) and ln.startswith("  " + old):
                ln = "  " + new
        if ln.startswith("# reserved slots"):
            out += list(resolvers)
        out.append(ln)
        if st.startswith("r_sub:") and ln.startswith("  r_sub"):
            if band:
                out += ["  band: adaptive                          # Phase 8j: adaptive relaxation band",
                        f"  band_cache_sha256: \"{file_sha256(BAND / 'manifest.json')}\""]
            out += ["  " + x for x in policy_lines]
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    (CFG_DIR / f"{name}.yaml").write_text("\n".join(out) + "\n")
    cfg = CF.load(CFG_DIR / f"{name}.yaml")
    return CF.config_hash(cfg)


ADAPT = "illum_only_regions_v1_adaptive"


# ---------------------------------------------------------------- Part 5: region clipping under the adaptive band
R8H = SRC.OUT / "phase8h" / "records"


def adaptive_state(setname, stem):
    """(base bundle, adaptive policy, aux, PolicyOutput, a, per-node contour σ*) on the illum_only_regions_v1 graph."""
    from edge_pipeline import bundle as BU
    from edge_pipeline import config as CF
    from edge_pipeline import policy as PO
    from edge_pipeline.aux_inputs import policy_aux
    b = BU.read(V1B / BASE, stem)
    cfg = CF.load(CFG_DIR / f"{ADAPT}.yaml").policy
    aux = policy_aux(cfg, setname, stem, b.graph)
    out = PO.evaluate(b.graph, b.w_geom_term, cfg, aux=aux)
    a, _ = PO.illum_a(b.graph, cfg, aux)
    return b, cfg, aux, out, a, PO.contour_sigma(b.graph, a, aux["node_sigma"])


def _p5_one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline.policy import dist_to
    setname, stem = job
    b, cfg, aux, out, a, csig = adaptive_state(setname, stem)
    g = b.graph
    H, W = g.shape
    w = out.w
    s2 = b.region["arrays"]["s2"]
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    valid = C.valid_mask(img)
    sky = ev.get("geom.sky_mask").astype(bool)
    h, wn = sky.shape
    sky = sky[(np.arange(H) * h // H)][:, (np.arange(W) * wn // W)]
    mat = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    matd = dist_to(mat) if mat.any() else np.full((H, W), np.inf)
    stop = (matd <= 2.0) | (w < 1) | sky | ~valid
    rel = out.relaxed
    rmap = g.raster(csig, 0.0, np.float32)
    lab, n = ndi.label(rel, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel())
    ids = np.flatnonzero(size >= 16)
    ids = ids[ids > 0]
    pr, pc, pk = CU.sample_points(lab, ids, 4.0)
    cover = np.zeros((H, W), bool)
    pts, depths, reach32, crosses, marked = [], [], 0, 0, 0
    t = np.arange(32, dtype=float)
    lat = np.arange(8, dtype=float) - 3.5
    for r0, c0, k in zip(pr, pc, pk):
        R0, R1, C0, C1 = max(r0 - 5, 0), min(r0 + 6, H), max(c0 - 5, 0), min(c0 + 6, W)
        yy, xx = np.nonzero(lab[R0:R1, C0:C1] == k)
        yy, xx = yy + R0, xx + C0
        sel = (yy - r0) ** 2 + (xx - c0) ** 2 <= 25
        X = np.c_[yy[sel], xx[sel]].astype(float)
        if len(X) < 3:
            continue
        X -= X.mean(0)
        _, V_ = np.linalg.eigh(X.T @ X)
        nrm, tan = V_[:, 0], V_[:, 1]
        r = float(rmap[r0, c0]) or 2.0
        d0 = r + 3.0
        starts, fb = [], False
        for sgn in (1.0, -1.0):
            cy = r0 + sgn * (d0 + t)[:, None] * nrm[0] + lat[None, :] * tan[0]
            cx = c0 + sgn * (d0 + t)[:, None] * nrm[1] + lat[None, :] * tan[1]
            iy, ix = np.round(cy).astype(int), np.round(cx).astype(int)
            inside = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            row0 = s2[iy[0][inside[0]], ix[0][inside[0]]]
            row0 = row0[row0 > 0]
            if not len(row0):
                fb = True
                starts.append(None)
            else:
                u_, c_ = np.unique(row0, return_counts=True)
                starts.append(int(u_[np.argmax(c_)]))
            bad = ~inside
            bad[inside] = stop[iy[inside], ix[inside]]
            rowbad = bad.any(1)
            dep = int(np.argmax(rowbad)) if rowbad.any() else 32
            depths.append(dep)
            reach32 += dep == 32
            if dep:
                cover[iy[:dep][inside[:dep]], ix[:dep][inside[:dep]]] = True
                ly, lx = np.round(r0 + sgn * (d0 + t[:dep]) * nrm[0]).astype(int), np.round(c0 + sgn * (d0 + t[:dep]) * nrm[1]).astype(int)
                labs = s2[ly, lx]
                ch = np.flatnonzero(labs != labs[0])
                if len(ch):
                    crosses += 1
                    marked += bool(matd[ly[ch[0]], lx[ch[0]]] <= 4.0)
        if starts[0] is not None and starts[1] is not None and starts[0] != starts[1]:
            fb = True
        pts.append((r0, c0, fb))
    P = np.array([(p[0], p[1]) for p in pts], float) if pts else np.zeros((0, 2))
    fbv = np.array([p[2] for p in pts], bool)
    from scipy.spatial import cKDTree
    tree = cKDTree(P) if len(P) else None
    coverd = ndi.binary_dilation(cover, structure=np.ones((3, 3), bool))
    R8 = json.loads((R8H / f"{stem}.json").read_text())
    prs = []
    for x in R8["pairs"]:
        e = (int(np.clip(round(x["e"][0]), 0, H - 1)), int(np.clip(round(x["e"][1]), 0, W - 1)))
        rec = dict(t=x["t"], type=x["type"], cls=x["cls"], w4=x["w4"], mat_near3=x["mat_near3"], crossed=bool(coverd[e]))
        if tree is not None:
            dd, j = tree.query([e[0], e[1]])
            rec["near"] = bool(dd <= 8.0)
            rec["fallback"] = bool(fbv[j]) if dd <= 8.0 else None
        else:
            rec["near"], rec["fallback"] = False, None
        prs.append(rec)
    return dict(set=setname, stem=stem, n_points=int(len(pts)), n_fallback=int(fbv.sum()), n_strips=len(depths), depth_sum=float(sum(depths)),
                reach32=int(reach32), crosses=int(crosses), marked=int(marked), pairs=prs, relaxed_share=float((w < 0.5).mean()))


def cmd_part5(a):
    res = pool(_p5_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    S, L = dict(per_set={}), ["# Phase 8j Part 5: what region clipping costs the new loss (adaptive band)", "",
                              "Sample points every 4 px on relaxed contours ≥ 16 px; two strips per point, 8 px wide, 32 px deep, starting at σ* + 3 px."]
    for k, R in sets_of(res).items():
        P = [p for r in R for p in r["pairs"]]
        n_pt, n_fb = sum(r["n_points"] for r in R), sum(r["n_fallback"] for r in R)
        n_st = sum(r["n_strips"] for r in R)
        Ish = [p for p in P if p["type"] == "i"]
        Inear = [p for p in Ish if p["near"]]
        Ifb = [p for p in Inear if p["fallback"]]
        LM = [p for p in P if p["type"] == "m" and p["cls"] == "lightness" and not p["mat_near3"]]
        LMc = [p for p in LM if p["crossed"]]
        M = [p for p in P if p["type"] == "m"]
        W_ = lambda X: float(sum(p["w4"] for p in X))
        E = dict(points=n_pt, fallback_share=n_fb / max(n_pt, 1), shadow=dict(n=len(Ish), w=W_(Ish), near=len(Inear), near_w=W_(Inear), fallback=len(Ifb), fallback_w=W_(Ifb)),
                 strips=n_st, mean_depth=sum(r["depth_sum"] for r in R) / max(n_st, 1), reach32_share=sum(r["reach32"] for r in R) / max(n_st, 1),
                 cross_share=sum(r["crosses"] for r in R) / max(n_st, 1), marked_share_of_crossings=sum(r["marked"] for r in R) / max(sum(r["crosses"] for r in R), 1),
                 risk=dict(n=len(LM), w=W_(LM), crossed=len(LMc), crossed_w=W_(LMc), all_m_n=len(M), all_m_w=W_(M)),
                 relaxed_share_median=float(np.median([r["relaxed_share"] for r in R])))
        S["per_set"][k] = E
        s_ = E["shadow"]
        rk = E["risk"]
        L += ["", f"## The {k}", "",
              f"- Relaxed share of pixels (w < 0.5, adaptive band), median per image: {E['relaxed_share_median']:.3f}.",
              f"- Sample points: {n_pt}; whose two strips start in different v1 regions (or outside / in no region): {E['fallback_share']:.3f}.",
              f"- Shadow pairs: {s_['n']} (weight {s_['w']:.1f}); with a sample point within 8 px: {s_['near']} ({s_['near_w']:.1f}); "
              f"of these, falling back to local patches: {s_['fallback']} ({s_['fallback_w']:.1f}) = {s_['fallback'] / max(s_['near'], 1):.3f} by count, "
              f"{s_['fallback_w'] / max(s_['near_w'], 1e-12):.3f} by weight.",
              f"- Truncation only ({n_st} strips): mean reachable depth {E['mean_depth']:.1f} px; reaching 32 px {E['reach32_share']:.3f}; crossing a v1 region boundary "
              f"{E['cross_share']:.3f}, of which material within 4 px of the boundary (weakly marked; none within 2 px by construction) {E['marked_share_of_crossings']:.3f}.",
              f"- Risk: lightness-like m pairs with no material evidence within 3 px: {rk['n']} (weight {rk['w']:.1f}); a truncation-only strip runs across "
              f"{rk['crossed']} ({rk['crossed_w']:.1f}) = {rk['crossed'] / max(rk['n'], 1):.3f} by count, {rk['crossed_w'] / max(rk['w'], 1e-12):.3f} by weight; "
              f"as a share of all m pairs: {rk['crossed'] / max(rk['all_m_n'], 1):.3f} ({rk['crossed_w'] / max(rk['all_m_w'], 1e-12):.3f} by weight)."]
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part5.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part5.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 2: segmentation variants (label-free mask runs)
SAM_LOG = OUT / "sam_log"
SAM_BP = OUT / "sam_bplus"


def _png_log_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    setname, stem = job
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"]).astype(np.float64)
    valid = C.valid_mask(img)
    lg = np.log(np.maximum(img, 1.0))
    lo, hi = np.percentile(lg[valid], [0.5, 99.5]) if valid.any() else (lg.min(), lg.max())
    v = np.clip((lg - lo) / max(hi - lo, 1e-9), 0, 1)
    (SAM_LOG / "png").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAM_LOG / "png" / f"{stem}.png"), (v[..., ::-1] * 255 + 0.5).astype(np.uint8))
    return stem


def cmd_samprep(a):
    res = pool(_png_log_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    for d in (SAM_LOG, SAM_BP):
        (d / "masks").mkdir(parents=True, exist_ok=True)
    jl = [dict(stem=st, png=str(SAM_LOG / "png" / f"{st}.png"), out=str(SAM_LOG / "masks" / f"{st}.npz")) for st in res]
    (SAM_LOG / "jobs.json").write_text(json.dumps(jl, indent=1))
    p8i = SRC.OUT / "phase8i" / "sam" / "png"
    jb = [dict(stem=st, png=str(p8i / f"{st}.png"), out=str(SAM_BP / "masks" / f"{st}.npz")) for st in res]
    (SAM_BP / "jobs.json").write_text(json.dumps(jb, indent=1))
    (SAM_BP / "jobs_timing.json").write_text(json.dumps(jb[:3], indent=1))
    print(len(res))


# ---------------------------------------------------------------- Parts 1 and 2: the deployable segmentation score
MASKS = dict(current=SRC.OUT / "phase8i" / "sam" / "masks", log=OUT / "sam_log" / "masks", bplus=OUT / "sam_bplus" / "masks")
F8F = SRC.OUT / "phase8f" / "score" / "features"
R8G = SRC.OUT / "phase8g" / "records"
SEG = ("seg_bshare", "seg_sides")


def _seg_one(job):
    """Contour-level segmentation features of every step.raw contour (≥ 16 px; cues numbering) and of each pair's
    crossing contour: seg_bshare (share of the contour's pixels within 2 px of a mask boundary), seg_sides (share of its
    Q2 points whose dark and mirrored bright centres carry different non-zero labels)."""
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.policy import dist_to
    setname, stem, variant = job
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw").astype(bool)
    H, W = raw.shape
    with np.load(MASKS[variant] / f"{stem}.npz") as z:
        lab = z["label"]
    if lab.shape != (H, W):
        raise ValueError(f"{stem}: mask label map {lab.shape} differs from {(H, W)}")
    bnd = np.zeros((H, W), bool)
    dh, dv = lab[:, 1:] != lab[:, :-1], lab[1:] != lab[:-1]
    bnd[:, 1:] |= dh
    bnd[:, :-1] |= dh
    bnd[1:] |= dv
    bnd[:-1] |= dv
    near = dist_to(bnd) <= 2.0 if bnd.any() else np.zeros((H, W), bool)
    clab, ids = CU.contours(raw)
    flat = clab.ravel()
    cnt = np.bincount(flat, minlength=flat.max() + 1)
    nb = np.bincount(flat, weights=near.ravel().astype(float), minlength=flat.max() + 1)
    bshare = {int(k): float(nb[k] / max(cnt[k], 1)) for k in ids}
    P = R4.load_rho(stem)["pts"]
    qd = {}
    for r0, c0, cid, dr, dc in zip(P["pr"], P["pc"], P["contour"], P["dark_r"], P["dark_c"]):
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        la, lb = lab[int(dr), int(dc)], lab[br, bc]
        if la and lb:
            qd.setdefault(int(cid), []).append(la != lb)
    sides = {k: float(np.mean(v)) for k, v in qd.items()}
    cont = {int(k): dict(seg_bshare=bshare[int(k)], seg_sides=sides.get(int(k), float("nan"))) for k in ids}
    g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{stem}.json").read_text())["pairs"]}
    pairs = {t: (cont[c] if c and c in cont else dict(seg_bshare=float("nan"), seg_sides=float("nan"))) for t, c in g8.items()}
    return dict(stem=stem, pairs=pairs, contours=cont)


def seg_features(variant, workers):
    jobs = SRC.jobs_42() + SRC.jobs_38()
    D = {r["stem"]: r for r in pool(_seg_one, [(s, t, variant) for s, t in jobs], workers)}
    d = OUT / "seg" / variant
    d.mkdir(parents=True, exist_ok=True)
    for st, r in D.items():
        (d / f"{st}.json").write_text(json.dumps(dict(pairs=r["pairs"], contours={str(k): v for k, v in r["contours"].items()}), default=float))
    return D


def refit(variant, workers):
    import phase8f as P8F
    from edge_pipeline import shadow_score as SS
    D = seg_features(variant, workers)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    for st, x in F.items():
        for r in x["pairs"]:
            if r.get("valid"):
                r["f"] = {k: v for k, v in r["f"].items() if k in SS.FEATURES} | D[st]["pairs"][r["t"]]
    tr, _ = P8F.folds_of(F)
    va = sorted(s for s, x in F.items() if x["split"] == "val")
    out, models = {}, {}
    for kind in ("gbt", "lr"):
        for ver, names in (("8e", SS.FEATURES), ("8e+seg", SS.FEATURES + SEG)):
            m, sc = P8F.cv(F, kind, names)
            models[(ver, kind)] = m
            e = dict(train_oof=P8F.report(F, sc, tr, m["thresholds"]), val=P8F.report(F, sc, va, m["thresholds"]), importances=SS.importances(m["full"]),
                     thresholds=m["thresholds"])
            out[f"{ver}_{kind}"] = e
    g = out["8e+seg_gbt"]["val"]
    adopt = bool(g["recall_at_train_thresholds"]["0.05"] >= 0.42)
    d = OUT / "score" / variant
    d.mkdir(parents=True, exist_ok=True)
    for (ver, kind), m in models.items():
        (d / f"model_{ver}_{kind}.json").write_text(json.dumps(m))
    return dict(variant=variant, adopt=adopt, val_recall5=g["recall_at_train_thresholds"]["0.05"], models=out,
                model_file=str((d / "model_8e+seg_gbt.json").relative_to(SRC.OUT)), model_sha256=file_sha256(d / "model_8e+seg_gbt.json"))


def render_refit(R, title):
    L = [f"# {title}", "", "Lightness-like m pairs vs shadow pairs. Thresholds chosen out of fold on train at shadow FPR 1% / 5%; val scored by the full model.",
         f"**Adoption rule (trees with the segmentation features): val recall at the out-of-fold 5% threshold ≥ 0.42 → {R['val_recall5']:.3f}: "
         f"{'MEETS' if R['adopt'] else 'does not meet'}.**", "",
         "| model | train out-of-fold AUC [CI] | val AUC [CI] | val recall @ OOF 1% / 5% | val shadow FPR @ OOF 1% / 5% |", "|---|---|---|---|---|"]
    for key, e in R["models"].items():
        v = e["val"]
        L.append(f"| {key} | {e['train_oof']['auc']['value']:.3f} [{e['train_oof']['auc']['ci95'][0]:.3f}, {e['train_oof']['auc']['ci95'][1]:.3f}] | "
                 f"{v['auc']['value']:.3f} [{v['auc']['ci95'][0]:.3f}, {v['auc']['ci95'][1]:.3f}] | "
                 f"{v['recall_at_train_thresholds']['0.01']:.3f} / {v['recall_at_train_thresholds']['0.05']:.3f} | "
                 f"{v['fpr_at_train_thresholds']['0.01']:.3f} / {v['fpr_at_train_thresholds']['0.05']:.3f} |")
    L += ["", "Importances (trees, with the segmentation features): " + ", ".join(f"{n} {v:.3f}" for n, v in sorted(R["models"]["8e+seg_gbt"]["importances"].items(), key=lambda kv: -kv[1]))]
    return L


def cmd_part1(a):
    R = refit("current", a.workers)
    txt = json.dumps(R, indent=1, default=float)
    (OUT / "part1.json").write_text(txt)
    L = render_refit(R, "Phase 8j Part 1: deployable segmentation score (Phase 8i masks; contour-level features only)")
    L.insert(1, "")
    L.insert(2, f"part1.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("band", "gate6", "part5", "samprep", "part1"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(band=cmd_band, gate6=cmd_gate6, part5=cmd_part5, samprep=cmd_samprep, part1=cmd_part1)[a.cmd](a)


if __name__ == "__main__":
    main()
