#!/usr/bin/env python3
"""Phase 8j (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8j (parallel)". Outputs under
outputs/phase8j/.

    edge_pipeline/run_cpu.sh tools/phase8j.py band   [--workers 24]   # Part 3: per-node adaptive radius cache (label-free)
    edge_pipeline/run_cpu.sh tools/phase8j.py check7g                 # Part 3: w vs 7g's adaptive-band bundles (when they exist)
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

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
def make_config(name, header, band=True, resolvers=(), policy_lines=(), replace=None, src_path=None):
    """illum_only_regions_v1 (or src_path) + the adaptive band (+ resolvers before the reserved slots, + policy lines after r_sub)."""
    from edge_pipeline import config as CF
    src = (src_path or (SRC.ROOT / "configs" / f"{BASE}.yaml")).read_text().splitlines()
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


def cmd_part2(a):
    """Refits on the variant masks that exist; base-plus timing from its 3-image run; the registered choice for Part 4."""
    S = dict(variants={})
    P1 = json.loads((OUT / "part1.json").read_text())
    S["variants"]["current"] = {k: P1[k] for k in ("adopt", "val_recall5", "model_file", "model_sha256")}
    L = ["# Phase 8j Part 2: segmentation variants", ""]
    for v, title in (("log", "log tone map, SAM 2.1 small"), ("bplus", "SAM 2.1 base-plus")):
        n = len(list(MASKS[v].glob("*.npz")))
        if n < 80:
            S["variants"][v] = dict(ran=False, n_masks=n)
            continue
        R = refit(v, a.workers)
        S["variants"][v] = dict(ran=True, **{k: R[k] for k in ("adopt", "val_recall5", "model_file", "model_sha256")}, models=R["models"])
        L += render_refit(R, f"Variant: {title}") + [""]
    t = OUT / "sam_bplus" / "timing.json"
    if t.exists():
        S["bplus_timing"] = json.loads(t.read_text())
    meets = {v: e["val_recall5"] for v, e in S["variants"].items() if e.get("adopt")}
    S["choice"] = max(meets, key=meets.get) if meets else "8e"
    S["rule"] = "among the variants meeting the adoption rule, the highest val recall at the out-of-fold 5% threshold; none → the 8e score"
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part2.json").write_text(txt)
    L = L[:1] + ["", f"part2.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", ""] + L[1:]
    if "bplus_timing" in S:
        bt = S["bplus_timing"]
        L += [f"Base-plus timing (3 images, CPU): {bt['per_image_s']} s per image; projected 80 × mean = {bt['projected_min']:.1f} min "
              f"(limit 60): {'run' if bt['projected_min'] <= 60 else 'skipped'}."]
    L += ["", "| variant | val recall @ OOF 5% (trees + segmentation) | meets 0.42 |", "|---|---|---|"]
    for v, e in S["variants"].items():
        L.append(f"| {v} | " + (f"{e['val_recall5']:.3f} | {e['adopt']} |" if "val_recall5" in e else f"not run ({e.get('n_masks', 0)} masks) | — |"))
    L += ["", f"**Registered choice for Part 4: {S['choice']}.**"]
    (OUT / "part2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_bptime(a):
    """Projection from the 3-image base-plus run's per-image times (run separately with tools/phase8i_sam.py)."""
    sec = [json.loads((MASKS["bplus"] / f"{j['stem']}.npz.json").read_text())["seconds"] for j in json.loads((OUT / "sam_bplus" / "jobs_timing.json").read_text())]
    T = dict(per_image_s=[round(x, 1) for x in sec], mean_s=float(np.mean(sec)), projected_min=float(80 * np.mean(sec) / 60))
    (OUT / "sam_bplus" / "timing.json").write_text(json.dumps(T, indent=1))
    print(json.dumps(T))


# ---------------------------------------------------------------- Part 4: bundle variants on the adaptive band
B_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6")


def b_config(name, choice):
    """(config name, config hash) of variant name on the adaptive base."""
    from edge_pipeline.resolvers.h35sb_glossy import cache_dir
    cname = f"illum_only_regions_v1_adaptive_{name}"
    head = f"illum_only_regions_v1 with the adaptive band plus variant {name} (Phase 8j Part 4, parallel)."
    if name in ("B1", "B2"):
        f = 0.01 if name == "B1" else 0.05
        if choice != "8e":
            raise SystemExit("a segmentation score was chosen: its contour-score cache and resolver are needed first")
        sha = file_sha256(SRC.OUT / "phase8f" / "cscores" / "thresholds.json")
        res = ["  - name: score_lightness       # Phase 8j B1/B2: the 8e score in the relax rule (out-of-fold threshold)", "    enabled: true",
               "    params:", f"      fpr: {f}", f"      cache_sha256: \"{sha}\"", ""]
        return cname, make_config(cname, head + f" Score: 8e trees at the out-of-fold {f:g} shadow-FPR threshold.", resolvers=res)
    if name == "B3":
        return cname, make_config(cname, head + " Occlusion as material evidence.", policy_lines=["extra_material: occlusion             # Phase 8j B3"])
    if name == "B4":
        return cname, make_config(cname, head + " No relaxation for step contours < 16 px.", policy_lines=["min_relax_len: 16                    # Phase 8j B4"])
    if name == "B5":
        return cname, make_config(cname, head + " Switch-off radius 4 px.", replace={"r_sub:": "r_sub: 4.0                              # Phase 8j B5"})
    sha = file_sha256(cache_dir(8.0, 2.5) / "manifest.json")
    res = ["  - name: h35sb_glossy          # Phase 8j B6: glossy-only loosened release (radius 8, tau 2.5)", "    enabled: true", "    params:",
           "      radius: 8.0", "      tau: 2.5", f"      cache_sha256: \"{sha}\"", ""]
    return cname, make_config(cname, head + " Loosened glossy release (8i radius 8, τ 2.5).", resolvers=res)


def _b_eval_one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase6_ab as P6
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline.hashing import array_sha256
    setname, stem, pairs, cnames = job[:4]
    base_name, base_path = job[4] if len(job) > 4 else (ADAPT, CFG_DIR / f"{ADAPT}.yaml")
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    c8 = {r["t"]: r["p4"]["cls"] for r in json.loads((R8H / f"{stem}.json").read_text())["pairs"] if "p4" in r}
    glossy = bool(SRC.split_table()[stem].get("glossy_pool"))
    runs = {nm: PL.run(CF.load(CFG_DIR / f"{nm}.yaml"), setname, stem) for nm in cnames}
    runs[base_name] = PL.run(CF.load(base_path), setname, stem)
    a0 = runs[base_name].out.relaxed
    reg0 = runs[base_name].regions.content_hash()
    out = dict(set=setname, stem=stem, glossy=glossy, arms={})
    for nm, run in runs.items():
        w = run.out.w
        cm = HA.combined_cells(w, pairs)
        out["arms"][nm] = dict(merged=P6.decorate(cm, cls), contour=P6.decorate(HA.combined_cells(w, pairs, long_rule=HA.contour_long_on(w < 0.5, a0)), cls),
                               w_sha256=array_sha256(w), regions_equal=run.regions.content_hash() == reg0, relaxed_share=float((w < 0.5).mean()),
                               relaxed_share_lt1=float((w < 1).mean()),
                               by_class={c: float(sum(p["w4"] for p in pairs if p["type"] == "m" and c8.get(p["t"], "none") == c and cm[p["t"]]["wrel_long"])) for c in ("A", "B", "C", "D", "E", "none")},
                               glossy_missed=float(sum(p["w4"] for p in pairs if p["type"] == "i" and not cm[p["t"]]["wrel"])) if glossy else 0.0)
    return out


def cmd_part4(a):
    import phase6_ab as P6
    T = labels()
    choice = json.loads((OUT / "part2.json").read_text())["choice"]
    hs = dict(b_config(n, choice) for n in B_NAMES)
    cnames = sorted(hs)
    res = pool(_b_eval_one, [(s, t, T[(s, t)], cnames) for s, t in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = P6.forms()
    S = dict(choice=choice, config_hash=hs, per_set={}, w_sha256={r["stem"]: {nm: x["w_sha256"] for nm, x in r["arms"].items()} for r in res},
             regions_equal={nm: int(sum(r["arms"][nm]["regions_equal"] for r in res)) for nm in cnames})
    rows = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
            ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    L = ["# Phase 8j Part 4: bundle variants on the adaptive band (illum_only, regions v1)", "",
         f"Score for B1/B2: {choice}. Δ = variant − adaptive base, weighted [paired 95% CI] (unweighted). Merged-band rule; the contour rule's confusion Δ last.", ""]
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        Pb = {rule: HA.per_image([r["arms"][ADAPT][rule] for r in R], forms) for rule in ("merged", "contour")}
        E = dict(base=dict(rates=HA.rate_table(Pb["merged"], idx), by_class={c: float(sum(r["arms"][ADAPT]["by_class"][c] for r in R)) for c in ("A", "B", "C", "D", "E", "none")},
                           glossy_missed=float(sum(r["arms"][ADAPT]["glossy_missed"] for r in R)), relaxed_share=float(np.median([r["arms"][ADAPT]["relaxed_share"] for r in R]))))
        for nm in cnames:
            Pn = {rule: HA.per_image([r["arms"][nm][rule] for r in R], forms) for rule in ("merged", "contour")}
            E[nm] = dict(delta={rule: HA.delta_table(Pn[rule], Pb[rule], idx) for rule in ("merged", "contour")},
                         by_class={c: float(sum(r["arms"][nm]["by_class"][c] for r in R)) for c in ("A", "B", "C", "D", "E", "none")},
                         glossy_missed=float(sum(r["arms"][nm]["glossy_missed"] for r in R)), relaxed_share=float(np.median([r["arms"][nm]["relaxed_share"] for r in R])))
        S["per_set"][k] = E
        b = E["base"]["rates"]
        L += [f"## The {k}", "", f"Adaptive base: recall {b['recall_pf']['w']['value']:.3f}, confusion {b['conf_long_pf']['w']['value']:.3f}; median relaxed share "
              f"{E['base']['relaxed_share']:.3f}.", "", "| variant | " + " | ".join(lab for _, lab in rows) + " | confusion, contour rule |", "|" + "---|" * (len(rows) + 2)]
        for nm in cnames:
            d = E[nm]["delta"]["merged"]
            dc = E[nm]["delta"]["contour"]["conf_long_pf"]["w"]
            L.append(f"| {nm.split('_')[-1]} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows)
                     + f" | {dc['value']:+.4f} [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}] |")
        L += ["", "Relaxed m weight by Phase 8h class (own edge A, release B, collateral C, offset D, other E, none = no 8h class), and glossy missed-shadow weight:", "",
              "| arm | A | B | C | D | E | none | glossy missed |", "|---|---|---|---|---|---|---|---|"]
        for nm in ["base"] + cnames:
            e = E[nm]
            L.append(f"| {'adaptive base' if nm == 'base' else nm.split('_')[-1]} | " + " | ".join(f"{e['by_class'][c]:.1f}" for c in ("A", "B", "C", "D", "E", "none")) + f" | {e['glossy_missed']:.1f} |")
        L.append("")
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part4.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part4.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part4.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _b_bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(V1B / BASE / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    keys = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term"]
    same = all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in keys)
    return dict(config=cname, stem=stem, content_hash=b.content_hash(), w_sha256=array_sha256(b.w), reader_ok=r["content_hash"] == b.content_hash(),
                env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, base_arrays_identical=bool(same))


def cmd_bundles4(a):
    E = json.loads((OUT / "part4.json").read_text())
    cnames = [ADAPT] + sorted(E["config_hash"])
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_b_bundle_one, [(c, s, t, str(OUT / "bundles" / c)) for c in cnames for s, t in jobs], a.workers)
    keys = ("reader_ok", "env_hash_is_lock", "base_arrays_identical", "w_equals_eval")
    for r in r1:
        r["w_equals_eval"] = E["w_sha256"][r["stem"]][r["config"]] == r["w_sha256"]
    S = {c: dict(n=sum(1 for r in r1 if r["config"] == c), **{k: sum(r[k] for r in r1 if r["config"] == c) for k in keys},
                 sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1 if r["config"] == c)).encode()).hexdigest())
         for c in cnames}
    S["pass"] = all(S[c][k] == len(jobs) for c in cnames for k in keys)
    (OUT / "bundles4.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- Part 3 check against 7g (read-only)
G7 = PP.legacy("codebase") / "edge_pipeline" / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_adaptive"


def _check7g_one(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    _, _, _, out, _, _ = adaptive_state(setname, stem)
    with np.load(G7 / f"{stem}.npz") as z:
        w7 = z["w"]
    w = out.w
    d = np.abs(w.astype(np.float64) - w7.astype(np.float64))
    return dict(stem=stem, equal=bool(w.dtype == w7.dtype and np.array_equal(w, w7)), n_diff=int((d > 0).sum()), max_abs=float(d.max()),
                pass_fail_diff=int(((w < 0.5) != (w7 < 0.5)).sum()), relaxed_mine=float((w < 0.5).mean()), relaxed_7g=float((w7 < 0.5).mean()),
                mine_lower=int((w < w7).sum()), mine_higher=int((w > w7).sum()))


def cmd_check7g(a):
    res = pool(_check7g_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    meta = json.loads((G7 / f"{res[0]['stem']}.json").read_text())
    S = dict(n=len(res), equal=int(sum(r["equal"] for r in res)), n_diff_pixels=int(sum(r["n_diff"] for r in res)),
             pass_fail_diff_pixels=int(sum(r["pass_fail_diff"] for r in res)), max_abs=float(max(r["max_abs"] for r in res)),
             mine_lower=int(sum(r["mine_lower"] for r in res)), mine_higher=int(sum(r["mine_higher"] for r in res)),
             relaxed_median_mine=float(np.median([r["relaxed_mine"] for r in res])), relaxed_median_7g=float(np.median([r["relaxed_7g"] for r in res])),
             g7_dir=str(G7), g7_provenance_band={k: v for k, v in meta.get("provenance", {}).items() if "band" in k.lower() or "adaptive" in k.lower()})
    (OUT / "check7g.json").write_text(json.dumps(dict(summary=S, per_image=res), indent=1, default=str))
    print(json.dumps(S, indent=1, default=str))


# ---------------------------------------------------------------- Part 6: contour scores with the adopted score
CS8J = OUT / "cscores"
ADOPTED = OUT / "score" / "bplus" / "model_8e+seg_gbt.json"


def _cs_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    setname, stem = job
    M = json.loads(ADOPTED.read_text())
    m = M["fold_models"][M["folds"][stem]] if stem in M["folds"] else M["full"]
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BU.read(V1B / BASE, stem).isd.astype(np.float64)
    rho = R4.load_rho(stem)
    ctx = SS.Context(ev, rho)
    P_ = rho["pts"]
    bad = np.zeros(valid.shape, bool)
    H, W = valid.shape
    pl = {}
    for r0, c0, s, cid, dr, dc in zip(P_["pr"], P_["pc"], P_["depth"], P_["contour"], P_["dark_r"], P_["dark_c"]):
        if not s < 0:
            continue
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        md, nd = AP.patch_stats(p, valid, bad, int(dr), int(dc), CU.Q_HALF)[0], AP.patch_stats(isd, valid, bad, int(dr), int(dc), CU.Q_HALF)[0]
        nbr_ = AP.patch_stats(isd, valid, bad, br, bc, CU.Q_HALF)[0]
        if not all(np.all(np.isfinite(x)) for x in (md, nd, nbr_)):
            continue
        nb = nd / np.linalg.norm(nd) + nbr_ / np.linalg.norm(nbr_)
        pl.setdefault(int(cid), []).append((md, nb / np.linalg.norm(nb), float(s)))
    feats = SS.contour_features(ctx, None, pl)
    seg = json.loads((OUT / "seg" / "bplus" / f"{stem}.json").read_text())["contours"]
    for cid, f in feats.items():
        f.update(seg.get(str(cid), dict(seg_bshare=float("nan"), seg_sides=float("nan"))))
    ids = np.array(sorted(feats), int)
    names = tuple(M["names"])
    logit = SS.score(m, SS.raw_matrix([feats[i] for i in ids], names)) if len(ids) else np.zeros(0)
    CS8J.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CS8J / f"{stem}.npz", ids=ids, logit=logit.astype(np.float64))
    return dict(stem=stem, sha=file_sha256(CS8J / f"{stem}.npz"), n=int(len(ids)), fold=M["folds"].get(stem, "full"))


def cmd_part6(a):
    T = labels()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    res = pool(_cs_one, jobs, a.workers)
    M = json.loads(ADOPTED.read_text())
    th = {k: M["thresholds"][k] for k in ("0.01", "0.05", "0.1")}
    (CS8J / "thresholds.json").write_text(json.dumps(dict(model_file=str(ADOPTED.relative_to(SRC.OUT)), model_sha256=file_sha256(ADOPTED), thresholds=th,
                                                       npz_sha256={r["stem"]: r["sha"] for r in sorted(res, key=lambda r: r["stem"])}), indent=1))
    P2 = json.loads((OUT / "part2.json").read_text())["variants"]["bplus"]["models"]["8e+seg_gbt"]["val"]
    S = dict(thresholds=th, thresholds_sha256=file_sha256(CS8J / "thresholds.json"), n_contours=int(sum(r["n"] for r in res)),
             val_pair_level_fpr={k: P2["fpr_at_train_thresholds"][k] for k in ("0.01", "0.05")},
             val_pair_level_recall={k: P2["recall_at_train_thresholds"][k] for k in ("0.01", "0.05")}, per_set={})
    lg = {}
    for _, st in jobs:
        with np.load(CS8J / f"{st}.npz") as z:
            lg[st] = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    for k in ("42", "38"):
        js = [(s, st) for s, st in jobs if (s == SRC.FRESH_SET) == (k == "38")]
        allv = np.array([v for _, st in js for v in lg[st].values()])
        S["per_set"][k] = dict(n=int(len(allv)), flagged={f: float((allv >= t).mean()) for f, t in th.items() if f in ("0.01", "0.05")})
    vi = []
    for s, st in jobs:
        if SRC.split_of(st) != "val":
            continue
        g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{st}.json").read_text())["pairs"]}
        for p in T[(s, st)]:
            if p["type"] == "i":
                c = g8.get(p["t"])
                vi.append(lg[st].get(c) if c else None)
    v = np.array([x for x in vi if x is not None])
    S["val_contour_level"] = dict(n_shadow_pairs=len(vi), n_with_contour=int(len(v)),
                                  fpr={f: float((v >= t).mean()) for f, t in th.items() if f in ("0.01", "0.05")})
    txt = json.dumps(S, indent=1)
    (OUT / "part6.json").write_text(txt)
    L = ["# Phase 8j Part 6: contour scores with the adopted score (base-plus deployable)", "", f"part6.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         f"Thresholds (log-odds; out of fold on train, pair level): 1% {th['0.01']:.3f}, 5% {th['0.05']:.3f}. Cache thresholds.json SHA-256 `{S['thresholds_sha256'][:16]}…`.",
         f"Realised val shadow false-positive rate at 1% / 5%: pair level {S['val_pair_level_fpr']['0.01']:.3f} / {S['val_pair_level_fpr']['0.05']:.3f}; "
         f"contour level (the val shadow pairs' crossing contours, {S['val_contour_level']['n_with_contour']} of {S['val_contour_level']['n_shadow_pairs']}) "
         f"{S['val_contour_level']['fpr']['0.01']:.3f} / {S['val_contour_level']['fpr']['0.05']:.3f}.", "",
         "| set | contours | flagged at 1% | flagged at 5% |", "|---|---|---|---|"]
    for k, e in S["per_set"].items():
        L.append(f"| {k} | {e['n']} | {e['flagged']['0.01']:.3f} | {e['flagged']['0.05']:.3f} |")
    (OUT / "part6.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 7: the new strip stopping rule (pinned band preview)
def _p7_one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline import policy as PO
    from edge_pipeline.policy import dist_to
    setname, stem = job
    b, cfg, aux, out, a, csig = adaptive_state(setname, stem)
    g = b.graph
    H, W = g.shape
    s2 = b.region["arrays"]["s2"]
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    valid = C.valid_mask(img)
    sky = ev.get("geom.sky_mask").astype(bool)
    h, wn = sky.shape
    sky = sky[(np.arange(H) * h // H)][:, (np.arange(W) * wn // W)]
    mat = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    matd = dist_to(mat) if mat.any() else np.full((H, W), np.inf)
    a_long = np.where(g.node_len("step") >= 16, a, np.float32(0)).astype(np.float32)
    band_long = PO.illum_relaxation_adaptive(g, a_long, aux["node_sigma"]) > 0
    stop = (matd <= 2.0) | sky | ~valid | band_long
    rel = out.relaxed
    rmap = g.raster(csig, 0.0, np.float32)
    lab, n = ndi.label(rel, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel())
    ids = np.flatnonzero(size >= 16)
    ids = ids[ids > 0]
    pr, pc, pk = CU.sample_points(lab, ids, 4.0)
    t = np.arange(32, dtype=float)
    lat = np.arange(8, dtype=float) - 3.5
    cov = dict(clip=np.zeros((H, W), bool), trunc=np.zeros((H, W), bool))
    reach = dict(clip=[], trunc=[])
    pts = []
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
        sides = []
        for sgn in (1.0, -1.0):
            cy = r0 + sgn * (d0 + t)[:, None] * nrm[0] + lat[None, :] * tan[0]
            cx = c0 + sgn * (d0 + t)[:, None] * nrm[1] + lat[None, :] * tan[1]
            iy, ix = np.round(cy).astype(int), np.round(cx).astype(int)
            inside = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            bad = ~inside
            bad[inside] = stop[iy[inside], ix[inside]]
            rb = bad.any(1)
            dep = int(np.argmax(rb)) if rb.any() else 32
            row0 = s2[iy[0][inside[0]], ix[0][inside[0]]]
            row0 = row0[row0 > 0]
            start = int(np.bincount(row0).argmax()) if len(row0) else 0
            lab_c = np.where(inside[:, 4], s2[np.clip(iy[:, 4], 0, H - 1), np.clip(ix[:, 4], 0, W - 1)], -1)
            leave = np.flatnonzero(lab_c[:dep] != start) if start else np.array([0])
            dep_c = int(leave[0]) if len(leave) else dep
            in_reg = np.zeros_like(inside)
            in_reg[inside] = s2[iy[inside], ix[inside]] == start
            keep_c = in_reg[:dep_c] & inside[:dep_c]
            sides.append(dict(start=start, dep=dep, dep_c=dep_c, n_trunc=int(inside[:dep].sum()), n_clip=int(keep_c.sum()), iy=iy, ix=ix, inside=inside, keep_c=keep_c))
        fb = (sides[0]["start"] == 0 or sides[1]["start"] == 0 or sides[0]["start"] != sides[1]["start"]
              or min(s["n_clip"] for s in sides) < 8)
        dropped = min(s["n_trunc"] for s in sides) < 8
        for s in sides:
            reach["clip"].append(s["dep_c"])
            reach["trunc"].append(s["dep"])
            if not fb:
                cov["clip"][s["iy"][:s["dep_c"]][s["keep_c"]], s["ix"][:s["dep_c"]][s["keep_c"]]] = True
            if not dropped:
                m_ = s["inside"][:s["dep"]]
                cov["trunc"][s["iy"][:s["dep"]][m_], s["ix"][:s["dep"]][m_]] = True
        pts.append((r0, c0, fb, dropped))
    P = np.array([(p[0], p[1]) for p in pts], float) if pts else np.zeros((0, 2))
    tree = cKDTree(P) if len(P) else None
    covd = {k: ndi.binary_dilation(v, structure=np.ones((3, 3), bool)) for k, v in cov.items()}
    R8 = json.loads((R8H / f"{stem}.json").read_text())
    prs = []
    for x in R8["pairs"]:
        e = (int(np.clip(round(x["e"][0]), 0, H - 1)), int(np.clip(round(x["e"][1]), 0, W - 1)))
        rec = dict(t=x["t"], type=x["type"], cls=x["cls"], w4=x["w4"], mat_near3=x["mat_near3"], crossed_clip=bool(covd["clip"][e]), crossed_trunc=bool(covd["trunc"][e]))
        if tree is not None:
            dd, j = tree.query([e[0], e[1]])
            rec["near"] = bool(dd <= 8.0)
            rec["fb_clip"] = bool(pts[j][2]) if dd <= 8.0 else None
            rec["drop_trunc"] = bool(pts[j][3]) if dd <= 8.0 else None
        else:
            rec.update(near=False, fb_clip=None, drop_trunc=None)
        prs.append(rec)
    return dict(set=setname, stem=stem, n_points=len(pts), n_strips=len(reach["trunc"]),
                reach_clip_sum=float(sum(reach["clip"])), reach_trunc_sum=float(sum(reach["trunc"])),
                full_clip=int(sum(1 for x in reach["clip"] if x == 32)), full_trunc=int(sum(1 for x in reach["trunc"] if x == 32)),
                n_fb=int(sum(p[2] for p in pts)), n_drop=int(sum(p[3] for p in pts)), pairs=prs)


def cmd_part7(a):
    res = pool(_p7_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    S, L = dict(per_set={}), ["# Phase 8j Part 7: preview of the new strip stopping rule (pinned band; to be rerun under the final band)", "",
                              "Strips stop only at material evidence (within 2 px), sky, invalid / saturated pixels and the bands of step contours ≥ 16 px."]
    for k, R in sets_of(res).items():
        P = [p for r in R for p in r["pairs"]]
        W_ = lambda X: float(sum(p["w4"] for p in X))
        ns = sum(r["n_strips"] for r in R)
        Ish = [p for p in P if p["type"] == "i" and p["near"]]
        LM = [p for p in P if p["type"] == "m" and p["cls"] == "lightness" and not p["mat_near3"]]
        M = [p for p in P if p["type"] == "m"]
        E = dict(points=sum(r["n_points"] for r in R), strips=ns)
        for mode, rs, fl, key, cov in (("region-clipped", "reach_clip_sum", "full_clip", "fb_clip", "crossed_clip"), ("truncation-only", "reach_trunc_sum", "full_trunc", "drop_trunc", "crossed_trunc")):
            fbp = [p for p in Ish if p[key]]
            cr = [p for p in LM if p[cov]]
            E[mode] = dict(mean_reach=sum(r[rs] for r in R) / max(ns, 1), reach32=sum(r[fl] for r in R) / max(ns, 1),
                           shadow_fallback=dict(n=len(fbp), w=W_(fbp), share_n=len(fbp) / max(len(Ish), 1), share_w=W_(fbp) / max(W_(Ish), 1e-12)),
                           risk=dict(n=len(cr), w=W_(cr), share_w_unmarked=W_(cr) / max(W_(LM), 1e-12), share_w_all_m=W_(cr) / max(W_(M), 1e-12)))
        S["per_set"][k] = E
        L += ["", f"## The {k}", "", f"Sample points {E['points']}, strips {ns}; shadow pairs with a sample point within 8 px: {len(Ish)} (weight {W_(Ish):.1f}).", "",
              "| strips | mean reach (px) | reaching 32 px | shadow pairs falling back / dropped (count; weight share) | risk: unmarked lightness-like m crossed (count; share of their weight; of all m weight) |",
              "|---|---|---|---|---|"]
        for mode in ("region-clipped", "truncation-only"):
            e = E[mode]
            L.append(f"| {mode} | {e['mean_reach']:.1f} | {e['reach32']:.3f} | {e['shadow_fallback']['n']}; {e['shadow_fallback']['share_w']:.3f} | "
                     f"{e['risk']['n']}; {e['risk']['share_w_unmarked']:.3f}; {e['risk']['share_w_all_m']:.3f} |")
    L += ["", "This preview uses the pinned (scale-ladder) band; strip start positions and band stops will change under 7g's final band, and it will be rerun then."]
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part7.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part7.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part7.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 8: pre-stage Part 4 (no w)
PRE = OUT / "prestage"


def pre_configs():
    """Band-agnostic variant configs (the relaxing node set does not depend on the band)."""
    from edge_pipeline.resolvers.h35sb_glossy import cache_dir
    hs = {}
    for name, f in (("B1", 0.01), ("B2", 0.05)):
        sha = file_sha256(CS8J / "thresholds.json")
        res = ["  - name: score_lightness_seg   # Phase 8j B1/B2: the adopted base-plus deployable score in the relax rule", "    enabled: true",
               "    params:", f"      fpr: {f}", f"      cache_sha256: \"{sha}\"", ""]
        hs[name] = make_config(f"illum_only_regions_v1_{name}", f"illum_only_regions_v1 plus variant {name} (Phase 8j Part 8 pre-stage; band-agnostic).",
                               band=False, resolvers=res)
    hs["B3"] = make_config("illum_only_regions_v1_B3", "illum_only_regions_v1 plus occlusion as material evidence (Phase 8j Part 8 pre-stage).",
                           band=False, policy_lines=["extra_material: occlusion             # Phase 8j B3"])
    hs["B4"] = make_config("illum_only_regions_v1_B4", "illum_only_regions_v1, no relaxation for step contours < 16 px (Phase 8j Part 8 pre-stage).",
                           band=False, policy_lines=["min_relax_len: 16                    # Phase 8j B4"])
    hs["B5"] = make_config("illum_only_regions_v1_B5", "illum_only_regions_v1, switch-off radius 4 px (Phase 8j Part 8 pre-stage).",
                           band=False, replace={"r_sub:": "r_sub: 4.0                              # Phase 8j B5"})
    sha = file_sha256(cache_dir(8.0, 2.5) / "manifest.json")
    res = ["  - name: h35sb_glossy          # Phase 8j B6: glossy-only loosened release (radius 8, tau 2.5)", "    enabled: true", "    params:",
           "      radius: 8.0", "      tau: 2.5", f"      cache_sha256: \"{sha}\"", ""]
    hs["B6"] = make_config("illum_only_regions_v1_B6", "illum_only_regions_v1 plus the loosened glossy release (Phase 8j Part 8 pre-stage).",
                           band=False, resolvers=res)
    return hs


def pass1(cfg, setname, stem):
    from edge_pipeline import adapters as AD
    from edge_pipeline import registry as RG
    from edge_pipeline.resolver import RunContext
    ev, g, prov = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
    plan = RG.build_plan(cfg)
    ctx = RunContext(stem, prov["inputs"]["image"], g.shape)
    deltas = []
    for r in plan.pass1:
        g, res = r.apply(g, ev, ctx)
        deltas += list(res.deltas)
    return ev, g, deltas


def _pre_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import config as CF
    from edge_pipeline import policy as PO
    from edge_pipeline.aux_inputs import policy_aux
    setname, stem = job
    base_cfg = CF.load(SRC.ROOT / "configs" / f"{BASE}.yaml")
    ev, g0, _ = pass1(base_cfg, setname, stem)
    a0, sup0 = PO.illum_a(g0, base_cfg.policy)
    out = dict(stem=stem, set=setname, n_relax_base=int((a0 == 1).sum()))
    for v in B_NAMES:
        cfg = CF.load(CFG_DIR / f"illum_only_regions_v1_{v}.yaml")
        _, g, deltas = pass1(cfg, setname, stem)
        aux = policy_aux(cfg.policy, setname, stem, g, ev)
        a, sup = PO.illum_a(g, cfg.policy, aux)
        own = [d for d in deltas if d.module in ("score_lightness_seg", "h35sb_glossy")]
        changed = np.unique(np.concatenate([d.idx for d in own])) if own else np.zeros(0, np.int64)
        d = PRE / v
        d.mkdir(parents=True, exist_ok=True)
        extra = {} if aux is None or "extra_material" not in aux else dict(extra_material=np.packbits(aux["extra_material"]))
        np.savez_compressed(d / f"{stem}.npz", relaxing=(a == 1), p_mat=g.labels["p_mat"], changed_nodes=changed.astype(np.int64), **extra)
        out[v] = dict(sha=file_sha256(d / f"{stem}.npz"), n_changed=int(len(changed)), relax_off=int(((a0 == 1) & (a != 1)).sum()),
                      relax_on=int(((a == 1) & (a0 != 1)).sum()), suppressed_new=int((sup & ~sup0).sum()))
    return out


def cmd_part8(a):
    hs = pre_configs()
    res = pool(_pre_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    S = dict(config_hash=hs, per_set={}, manifests={})
    for v in B_NAMES:
        man = dict(variant=v, config_hash=hs[v], npz_sha256={r["stem"]: r[v]["sha"] for r in sorted(res, key=lambda r: r["stem"])})
        (PRE / v / "manifest.json").write_text(json.dumps(man, indent=1))
        S["manifests"][v] = file_sha256(PRE / v / "manifest.json")
    for k, R in sets_of(res).items():
        S["per_set"][k] = dict(n_relax_base=int(sum(r["n_relax_base"] for r in R)),
                               **{v: {q: int(sum(r[v][q] for r in R)) for q in ("n_changed", "relax_off", "relax_on", "suppressed_new")} for v in B_NAMES})
    (OUT / "part8.json").write_text(json.dumps(S, indent=1))
    L = ["# Phase 8j Part 8: Part 4 pre-staged (node level; no w)", "", "Relaxing node pixels switched off / on against illum_only_regions_v1, nodes changed by the variant's resolver, newly suppressed nodes.", ""]
    for k, E in S["per_set"].items():
        L += [f"## The {k}", "", f"Relaxing node pixels in the base: {E['n_relax_base']}.", "", "| variant | relaxing off | relaxing on | changed by its resolver | newly suppressed |", "|---|---|---|---|---|"]
        for v in B_NAMES:
            e = E[v]
            L.append(f"| {v} | {e['relax_off']} ({e['relax_off'] / max(E['n_relax_base'], 1):.3f}) | {e['relax_on']} | {e['n_changed']} | {e['suppressed_new']} |")
        L.append("")
    (OUT / "part8.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 9: annotation queue (generated only)
AQ = OUT / "annotation_queue"


def _aq_cands(job):
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    lab, ids = CU.contours(ev.get("step.raw").astype(bool))
    relax = HA.illum_node_set(BU.read(V1B / BASE, stem))
    rel_ids = set(np.unique(lab[relax & (lab > 0)]).tolist())
    with np.load(CS8J / f"{stem}.npz") as z:
        lg = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    seg = json.loads((OUT / "seg" / "bplus" / f"{stem}.json").read_text())["contours"]
    from scipy import ndimage as ndi
    sl = ndi.find_objects(lab)
    out = []
    for c in ids:
        c = int(c)
        if c not in lg:
            continue
        s_ = sl[c - 1]
        x = lg[c]
        p = 1 / (1 + np.exp(-x))
        bs = seg.get(str(c), {}).get("seg_bshare", float("nan"))
        out.append(dict(stem=stem, contour_id=c, relaxes=c in rel_ids, logit=float(x), p_material=float(p), seg_bshare=float(bs),
                        disagreement=float(abs(bs - p)) if np.isfinite(bs) else 0.0, length_px=int((lab[s_] == c).sum()),
                        bbox=[int(s_[0].start), int(s_[1].start), int(s_[0].stop), int(s_[1].stop)]))
    return out


def _aq_render(job):
    import cv2
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    setname, stem, items = job
    img = cv2.imread(str(SRC.OUT / "phase8i" / "sam" / "png" / f"{stem}.png"))
    ev, _, _ = AD.load(setname, stem)
    lab, _ = CU.contours(ev.get("step.raw").astype(bool))
    H, W = lab.shape
    crops = []
    for it in items:
        r0, c0, r1, c1 = it["bbox"]
        r0, c0, r1, c1 = r0 - 24, c0 - 24, r1 + 24, c1 + 24
        if r1 - r0 < 96:
            m = (96 - (r1 - r0) + 1) // 2
            r0, r1 = r0 - m, r1 + m
        if c1 - c0 < 96:
            m = (96 - (c1 - c0) + 1) // 2
            c0, c1 = c0 - m, c1 + m
        r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, H), min(c1, W)
        plain = img[r0:r1, c0:c1].copy()
        over = plain.copy()
        m_ = lab[r0:r1, c0:c1] == it["contour_id"]
        over[m_] = (0, 0, 255)
        pair = np.hstack([plain, np.full((plain.shape[0], 4, 3), 255, np.uint8), over])
        s = 200.0 / max(pair.shape[0], 1)
        pair = cv2.resize(pair, (max(int(pair.shape[1] * s), 1), 200), interpolation=cv2.INTER_NEAREST)
        top = np.zeros((18, pair.shape[1], 3), np.uint8)
        cv2.putText(top, f"#{it['rank']} c{it['contour_id']} p={it['p_material']:.2f}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        crop = np.vstack([top, pair])
        fn = AQ / "crops" / f"{it['rank']:03d}_{stem}_c{it['contour_id']}.png"
        cv2.imwrite(str(fn), crop)
        it["crop_file"] = str(fn.relative_to(AQ))
        it["crop_box"] = [r0, c0, r1, c1]
        crops.append(crop)
    wmax = max(c.shape[1] for c in crops)
    rows, row, rw = [], [], 0
    for c in crops:
        if row and rw + c.shape[1] > max(wmax, 1200):
            rows.append(row)
            row, rw = [], 0
        row.append(c)
        rw += c.shape[1] + 6
    rows.append(row)
    lines = []
    for row in rows:
        width = sum(c.shape[1] + 6 for c in row)
        line = np.full((218, width, 3), 32, np.uint8)
        x = 0
        for c in row:
            line[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1] + 6
        lines.append(line)
    wl = max(l.shape[1] for l in lines)
    sheet = np.vstack([np.pad(l, ((0, 6), (0, wl - l.shape[1]), (0, 0)), constant_values=32) for l in lines])
    title = np.zeros((26, wl, 3), np.uint8)
    cv2.putText(title, f"{stem}: {len(items)} contours (left: image; right: contour in red)", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    fn = AQ / "sheets" / f"{stem}.png"
    cv2.imwrite(str(fn), np.vstack([title, sheet]))
    for it in items:
        it["sheet_file"] = str(fn.relative_to(AQ))
    return items


def cmd_part9(a):
    import csv
    jobs = [(s, t) for s, t in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(t) == "train"]
    C = [c for r in pool(_aq_cands, jobs, a.workers) for c in r]
    for c in C:
        c["tier"] = 1 if (c["relaxes"] and c["logit"] < 0) else 2
    C.sort(key=lambda c: (c["tier"], abs(c["logit"]), -c["disagreement"], c["stem"], c["contour_id"]))
    top = C[:200]
    for i, c in enumerate(top, 1):
        c["rank"] = i
    (AQ / "crops").mkdir(parents=True, exist_ok=True)
    (AQ / "sheets").mkdir(parents=True, exist_ok=True)
    by = {}
    for c in top:
        by.setdefault(c["stem"], []).append(c)
    setof = dict((t, s) for s, t in jobs)
    done = [it for r in pool(_aq_render, [(setof[st], st, items) for st, items in sorted(by.items())], a.workers) for it in r]
    done.sort(key=lambda c: c["rank"])
    cols = ["rank", "stem", "contour_id", "tier", "relaxes", "logit", "p_material", "seg_bshare", "disagreement", "length_px", "bbox", "crop_box", "crop_file", "sheet_file", "label", "notes"]
    with open(AQ / "queue.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in done:
            w.writerow({k: (json.dumps(c[k]) if k in ("bbox", "crop_box") else c.get(k, "")) for k in cols})
    (AQ / "README.md").write_text("# Annotation queue (Phase 8j Part 9)\\n\\n200 step contours on train images, ranked: hard-material candidates first "
                                  "(the contour relaxes under illum_only_regions_v1 and the adopted score calls it shadow-like), then score uncertainty, "
                                  "then disagreement between the segmentation cue and the score.\\n\\nFill the `label` column of queue.csv with one of: "
                                  "material, shadow, both, unsure. Crops show the tone-mapped image (left) and the same view with the contour in red "
                                  "(right); sheets/ groups them by image. Nothing here has been labelled.\\n")
    S = dict(n_candidates=len(C), n_tier1=sum(1 for c in C if c["tier"] == 1), n_selected=len(done), n_images=len(by),
             tier_counts={t: sum(1 for c in done if c["tier"] == t) for t in (1, 2)}, csv_sha256=file_sha256(AQ / "queue.csv"),
             per_image={k: len(v) for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))})
    (OUT / "part9.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: v for k, v in S.items() if k != "per_image"}, indent=1), list(S["per_image"].items())[:8])


# ---------------------------------------------------------------- Part 11: 7g's fitted-band bundles (read-only)
G7R = PP.legacy("codebase") / "edge_pipeline" / "outputs" / "phase7g"
P8F_10 = SRC.OUT / "phase8f" / "bundles" / "B" / "illum_only_regions_v1_scorerelax_fpr0.1"
P8I_BAND = SRC.OUT / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4"


def g7_sets(cap):
    suf = "" if cap == 30 else f"_cap{cap}"
    return {f"7g_cap{cap}": f"illum_only_regions_v1_adaptive{suf}", f"7g_cap{cap}_score10": f"illum_only_regions_v1_scorerelax_fpr0.1_adaptive{suf}"}


def _p11_one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase6_ab as P6
    from edge_pipeline import bundle as BU
    from edge_pipeline import labels as LB
    from edge_pipeline.policy import dist_to
    setname, stem, pairs, sets = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    c8 = {r["t"]: r["p4"]["cls"] for r in json.loads((R8H / f"{stem}.json").read_text())["pairs"] if "p4" in r}
    R8 = {r["t"]: r for r in json.loads((R8H / f"{stem}.json").read_text())["pairs"]}
    b0 = BU.read(V1B / BASE, stem)
    a0 = HA.illum_node_set(b0)
    a10 = HA.illum_node_set(BU.read(P8F_10, stem))
    arms = {"illum_only": b0.w, "band2-4": BU.read(P8I_BAND, stem).w}
    for nm, d in sets.items():
        arms[nm] = BU.read(G7R / "bundles" / d, stem).w
    g = b0.graph
    cid = g.contour_id["step"]
    out = dict(set=setname, stem=stem, arms={}, band={})
    for nm, w in arms.items():
        cm = HA.combined_cells(w, pairs)
        out["arms"][nm] = dict(merged=P6.decorate(cm, cls), contour=P6.decorate(HA.combined_cells(w, pairs, long_rule=HA.contour_long_on(w < 0.5, a0)), cls),
                               lt05=float((w < 0.5).mean()), lt1=float((w < 1).mean()),
                               by_class={c: float(sum(p["w4"] for p in pairs if p["type"] == "m" and c8.get(p["t"], "none") == c and cm[p["t"]]["wrel_long"])) for c in ("A", "B", "C", "D", "E", "none")})
    for nm, d in sets.items():
        sc = json.loads((G7R / "sigma" / d / f"{stem}.json").read_text())
        rc = {int(k): float(v) for k, v in sc["r"].items()}
        relax = a10 if "score10" in nm else a0
        on = relax[g.rr, g.cc] & g.src["step"]
        r_node = np.array([rc.get(int(c), np.nan) if c >= 0 else np.nan for c in cid], float)
        inside = np.zeros(g.shape, bool)
        for r in sorted({x for x in r_node[on] if np.isfinite(x) and x >= 16}):
            m = g.raster(on & (r_node == r), False, bool)
            inside |= dist_to(m) <= r + 2
        mp = [p for p in pairs if p["type"] == "m"]
        ins = [p for p in mp if inside[int(np.clip(round(R8[p["t"]]["e"][0]), 0, g.shape[0] - 1)), int(np.clip(round(R8[p["t"]]["e"][1]), 0, g.shape[1] - 1))]]
        contours = {int(c): float(rc.get(int(c), np.nan)) for c in np.unique(cid[on])}
        out["band"][nm] = dict(m_inside=dict(n=len(ins), w=float(sum(p["w4"] for p in ins)), n_all=len(mp), w_all=float(sum(p["w4"] for p in mp)),
                                             by_class={c: float(sum(p["w4"] for p in ins if c8.get(p["t"], "none") == c)) for c in ("A", "B", "C", "D", "E", "none")},
                                             lightness_w=float(sum(p["w4"] for p in ins if cls.get(p["t"]) == "lightness"))),
                               r_contours=[v for v in contours.values() if np.isfinite(v)],
                               r_pixels={f"{r:g}": int((on & (r_node == r)).sum()) for r in np.unique(r_node[on]) if np.isfinite(r)})
    return out


def cmd_part11(a):
    import phase6_ab as P6
    T = labels()
    sets = {}
    for cap in (30, 16):
        for nm, d in g7_sets(cap).items():
            if len(list((G7R / "bundles" / d).glob("*.npz"))) == 80 and len(list((G7R / "sigma" / d).glob("*.json"))) == 80:
                sets[nm] = d
    res = pool(_p11_one, [(s, t, T[(s, t)], sets) for s, t in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = P6.forms()
    arms = ["illum_only", "band2-4"] + list(sets)
    rows = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
            ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    S = dict(sets=sets, per_set={})
    L = ["# Phase 8j Part 11: 7g's fitted-band bundles at weight level (read-only)", "", f"Sets evaluated: {sets}.", ""]
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        P = {nm: {rule: HA.per_image([r["arms"][nm][rule] for r in R], forms) for rule in ("merged", "contour")} for nm in arms}
        E = {nm: dict(rates={rule: HA.rate_table(P[nm][rule], idx) for rule in ("merged", "contour")},
                      lt05=float(np.mean([r["arms"][nm]["lt05"] for r in R])), lt1=float(np.mean([r["arms"][nm]["lt1"] for r in R])),
                      by_class={c: float(sum(r["arms"][nm]["by_class"][c] for r in R)) for c in ("A", "B", "C", "D", "E", "none")}) for nm in arms}
        for nm in sets:
            E[nm]["delta"] = {bl: {rule: HA.delta_table(P[nm][rule], P[bl][rule], idx) for rule in ("merged", "contour")} for bl in ("illum_only", "band2-4")}
            mi = [r["band"][nm]["m_inside"] for r in R]
            E[nm]["m_inside"] = dict(n=sum(x["n"] for x in mi), w=float(sum(x["w"] for x in mi)), n_all=sum(x["n_all"] for x in mi), w_all=float(sum(x["w_all"] for x in mi)),
                                     lightness_w=float(sum(x["lightness_w"] for x in mi)), by_class={c: float(sum(x["by_class"][c] for x in mi)) for c in ("A", "B", "C", "D", "E", "none")})
            rv = np.array([v for r in R for v in r["band"][nm]["r_contours"]])
            px = {}
            for r in R:
                for kk, v in r["band"][nm]["r_pixels"].items():
                    px[kk] = px.get(kk, 0) + v
            bins = [(2, 2), (3, 8), (9, 15), (16, 29), (30, 30)]
            E[nm]["band_width"] = dict(contours={f"{lo}-{hi}": int(((rv >= lo) & (rv <= hi)).sum()) for lo, hi in bins},
                                       pixels={f"{lo}-{hi}": int(sum(v for kk, v in px.items() if lo <= float(kk) <= hi)) for lo, hi in bins},
                                       median_r_contours=float(np.median(rv)) if len(rv) else float("nan"))
        S["per_set"][k] = E
        L += [f"## The {k}", "", "| arm | recall | confusion | conf. lightness m | conf. chromatic m | pixels w < 0.5 | pixels w < 1 |", "|---|---|---|---|---|---|---|"]
        for nm in arms:
            m_ = E[nm]["rates"]["merged"]
            L.append(f"| {nm} | {m_['recall_pf']['w']['value']:.3f} | {m_['conf_long_pf']['w']['value']:.3f} | {m_['conf_long_pf_within_lightness']['w']['value']:.3f} | "
                     f"{m_['conf_long_pf_within_chromatic']['w']['value']:.3f} | {E[nm]['lt05']:.3f} | {E[nm]['lt1']:.3f} |")
        for bl in ("illum_only", "band2-4"):
            L += ["", f"Δ against {bl}, weighted [paired 95% CI] (unweighted); merged band, then the contour rule's confusion:", "",
                  "| arm | " + " | ".join(lab for _, lab in rows) + " | confusion, contour rule |", "|" + "---|" * (len(rows) + 2)]
            for nm in sets:
                d = E[nm]["delta"][bl]["merged"]
                dc = E[nm]["delta"][bl]["contour"]["conf_long_pf"]["w"]
                L.append(f"| {nm} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows)
                         + f" | {dc['value']:+.4f} [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}] |")
        L += ["", "Relaxed m weight by Phase 8h class (own edge A, release B, collateral C, offset D, other E, none = not relaxed in the current bundles):", "",
              "| arm | A | B | C | D | E | none |", "|---|---|---|---|---|---|---|"]
        for nm in arms:
            L.append(f"| {nm} | " + " | ".join(f"{E[nm]['by_class'][c]:.1f}" for c in ("A", "B", "C", "D", "E", "none")) + " |")
        L += ["", "| arm | m pairs inside a band ≥ 16 px (count / weight, of all m) | of which lightness-like (weight) | by class A / C / D / B / none (weight) | band width r, contours: 2 / 3–8 / 9–15 / 16–29 / 30 | relaxing pixels by r (same bins) |",
              "|---|---|---|---|---|---|"]
        for nm in sets:
            e = E[nm]["m_inside"]
            bw = E[nm]["band_width"]
            L.append(f"| {nm} | {e['n']} / {e['w']:.1f} (of {e['n_all']} / {e['w_all']:.1f}) | {e['lightness_w']:.1f} | "
                     + " / ".join(f"{e['by_class'][c]:.1f}" for c in ("A", "C", "D", "B", "none")) + " | "
                     + " / ".join(str(v) for v in bw["contours"].values()) + " | " + " / ".join(str(v) for v in bw["pixels"].values()) + " |")
        L.append("")
    txt = json.dumps(S, indent=1, default=float)
    tag = "_".join(sorted({nm.split("_")[1] for nm in sets}))
    (OUT / f"part11_{tag}.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part11_{tag}.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / f"part11_{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 10: external models (one at a time)
EXT = OUT / "ext"


def _ext_pidinet(stem, lab, ids, ctx):
    with np.load(EXT / "pidinet" / f"{stem}.npz") as z:
        pb = z["prob"].astype(np.float32)
    flat = lab.ravel()
    s = np.bincount(flat, weights=pb.ravel(), minlength=flat.max() + 1)
    n = np.bincount(flat, minlength=flat.max() + 1)
    return {int(c): dict(ext_pidinet_mean=float(s[c] / max(n[c], 1))) for c in ids}


def label_features(prefix, lab_map, stem, lab, ids, marking=None):
    """Label-map features per contour: ext_<p>_bshare (share of its pixels within 2 px of a class boundary), ext_<p>_sides
    (share of its Q2 points whose dark and mirrored bright centres carry different classes), and with marking (a set of
    class ids) ext_<p>_marking (share of its Q2 points with either side in a marking class)."""
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.policy import dist_to
    H, W = lab.shape
    L_ = lab_map
    bnd = np.zeros((H, W), bool)
    dh, dv = L_[:, 1:] != L_[:, :-1], L_[1:] != L_[:-1]
    bnd[:, 1:] |= dh
    bnd[:, :-1] |= dh
    bnd[1:] |= dv
    bnd[:-1] |= dv
    near = dist_to(bnd) <= 2.0 if bnd.any() else np.zeros((H, W), bool)
    flat = lab.ravel()
    cnt = np.bincount(flat, minlength=flat.max() + 1)
    nb = np.bincount(flat, weights=near.ravel().astype(float), minlength=flat.max() + 1)
    P = R4.load_rho(stem)["pts"]
    sd, mk = {}, {}
    for r0, c0, cid, dr, dc in zip(P["pr"], P["pc"], P["contour"], P["dark_r"], P["dark_c"]):
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        la, lb = L_[int(dr), int(dc)], L_[br, bc]
        sd.setdefault(int(cid), []).append(la != lb)
        if marking is not None:
            mk.setdefault(int(cid), []).append(int(la) in marking or int(lb) in marking)
    out = {}
    for c in ids:
        c = int(c)
        f = {f"ext_{prefix}_bshare": float(nb[c] / max(cnt[c], 1)), f"ext_{prefix}_sides": float(np.mean(sd[c])) if c in sd else float("nan")}
        if marking is not None:
            f[f"ext_{prefix}_marking"] = float(np.mean(mk[c])) if c in mk else float("nan")
        out[c] = f
    return out


def _ext_segformer(stem, lab, ids, ctx):
    with np.load(EXT / "segformer" / f"{stem}.npz") as z:
        L_ = z["label"]
    return label_features("segformer", L_, stem, lab, ids)


def _ext_vistas(stem, lab, ids, ctx):
    with np.load(EXT / "maskformer_vistas" / f"{stem}.npz") as z:
        L_ = z["label"]
    return label_features("vistas", L_, stem, lab, ids, marking={23, 24})


def _ext_dms(stem, lab, ids, ctx):
    with np.load(EXT / "dms46" / f"{stem}.npz") as z:
        L_ = z["label"]
    return label_features("dms", L_, stem, lab, ids)


def _ext_synshadow(stem, lab, ids, ctx):
    """ext_shadow_diff: per Q2 point, the mean shadow probability over the strip 4–8 px from the contour point towards its
    dark centre (5 × 5 samples: depth 4..8, lateral −2..2) minus the same on the mirrored side; the contour's median.
    ext_shadow_bshare: the share of the contour's pixels within 2 px of the predicted shadow boundary (prob ≥ 0.5 edge)."""
    from scipy import ndimage as ndi
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline.policy import dist_to
    with np.load(EXT / "synshadow" / f"{stem}.npz") as z:
        pb = z["prob"].astype(np.float32)
    H, W = pb.shape
    m = pb >= 0.5
    bnd = m ^ ndi.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=1)
    near = dist_to(bnd) <= 2.0 if bnd.any() else np.zeros((H, W), bool)
    flat = lab.ravel()
    cnt = np.bincount(flat, minlength=flat.max() + 1)
    nb = np.bincount(flat, weights=near.ravel().astype(float), minlength=flat.max() + 1)
    P = R4.load_rho(stem)["pts"]
    dd, ll = np.meshgrid(np.arange(4, 9, dtype=float), np.arange(-2, 3, dtype=float), indexing="ij")
    diffs = {}
    for r0, c0, cid, dr, dc in zip(P["pr"], P["pc"], P["contour"], P["dark_r"], P["dark_c"]):
        v = np.array([dr - r0, dc - c0], float)
        n_ = np.linalg.norm(v)
        if n_ < 1e-6:
            continue
        v /= n_
        t = np.array([-v[1], v[0]])
        vals = []
        for sgn in (1.0, -1.0):
            yy = np.clip(np.round(r0 + sgn * dd * v[0] + ll * t[0]).astype(int), 0, H - 1)
            xx = np.clip(np.round(c0 + sgn * dd * v[1] + ll * t[1]).astype(int), 0, W - 1)
            vals.append(float(pb[yy, xx].mean()))
        diffs.setdefault(int(cid), []).append(vals[0] - vals[1])
    return {int(c): dict(ext_shadow_diff=float(np.median(diffs[int(c)])) if int(c) in diffs else float("nan"),
                         ext_shadow_bshare=float(nb[c] / max(cnt[c], 1))) for c in ids}


EXT_MODELS = {"pidinet": (("ext_pidinet_mean",), _ext_pidinet),
              "synshadow": (("ext_shadow_diff", "ext_shadow_bshare"), _ext_synshadow),
              "dms46": (("ext_dms_bshare", "ext_dms_sides"), _ext_dms),
              "maskformer_vistas": (("ext_vistas_bshare", "ext_vistas_sides", "ext_vistas_marking"), _ext_vistas),
              "segformer": (("ext_segformer_bshare", "ext_segformer_sides"), _ext_segformer)}


def _ext_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    setname, stem, model = job
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw").astype(bool)
    lab, ids = CU.contours(raw)
    names, fn = EXT_MODELS[model]
    cont = fn(stem, lab, ids, dict(setname=setname, ev=ev))
    g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{stem}.json").read_text())["pairs"]}
    nanf = {k: float("nan") for k in names}
    return dict(stem=stem, pairs={t: (cont.get(c, nanf) if c else nanf) for t, c in g8.items()}, contours={str(k): v for k, v in cont.items()})


def ext_eval(model, workers, extra_models=None):
    """Single-feature evaluation and the refit gain for one model (or, with extra_models, the combined refit)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    import phase8f as P8F
    from edge_pipeline import cues as CU
    from edge_pipeline import shadow_score as SS
    T = labels()
    jobs = SRC.jobs_42() + SRC.jobs_38()
    models = extra_models or [model]
    D = {}
    for mdl in models:
        D[mdl] = {r["stem"]: r for r in pool(_ext_one, [(s, t, mdl) for s, t in jobs], workers)}
        (EXT / mdl / "features.json").write_text(json.dumps({st: dict(pairs=r["pairs"]) for st, r in D[mdl].items()}, default=float))
    names = tuple(n for mdl in models for n in EXT_MODELS[mdl][0])
    seg = {st: json.loads((OUT / "seg" / "bplus" / f"{st}.json").read_text())["pairs"] for _, st in jobs}
    h8 = {}
    for _, st in jobs:
        for r in json.loads((R8H / f"{st}.json").read_text())["pairs"]:
            h8[(st, r["t"])] = r.get("p4", {}).get("cls") == "A"
    rows = []
    for s, st in jobs:
        sp = SRC.split_of(st)
        for p in T[(s, st)]:
            f = {}
            for mdl in models:
                f.update(D[mdl][st]["pairs"][p["t"]])
            rows.append(dict(stem=st, set="38" if s == SRC.FRESH_SET else "42", split=sp, t=p["t"], type=p["type"], w4=float(p["w4"]), hard=h8[(st, p["t"])], f=f))
    ang = {}
    for s, st in jobs:
        from edge_pipeline import labels as LB
        a_ = LB.angle_classes(s, st, T[(s, st)])
        for t, v in a_.items():
            ang[(st, t)] = v[1]
    for r in rows:
        r["cls"] = ang[(r["stem"], r["t"])]
    fin_ = lambda v: v is not None and np.isfinite(v)
    S = dict(models=models, features=list(names), single={}, refit={})
    if not extra_models:
        tr = [r for r in rows if r["split"] == "train"]
        for nm in names:
            pos = [r["f"][nm] for r in tr if r["type"] == "m" and r["cls"] == "lightness" and fin_(r["f"][nm])]
            neg = [r["f"][nm] for r in tr if r["type"] == "i" and fin_(r["f"][nm])]
            d = 1 if CU.auc(pos, neg) >= 0.5 else -1
            t = float(np.quantile([d * x for x in neg], 0.95))
            caught = lambda r: fin_(r["f"][nm]) and d * r["f"][nm] > t
            val_i = [r for r in rows if r["split"] == "val" and r["type"] == "i"]
            E = dict(direction=d, threshold=t, val_fpr=sum(caught(r) for r in val_i) / max(len(val_i), 1), per_set={})
            for k in ("42", "38"):
                R = [r for r in rows if r["set"] == k]
                stems = sorted({r["stem"] for r in R})
                si = {x: i for i, x in enumerate(stems)}
                e = {}
                for grp, sel in (("hard", lambda r: r["hard"]), ("lightness_m", lambda r: r["type"] == "m" and r["cls"] == "lightness")):
                    P_ = [r for r in R if sel(r)]
                    e[grp] = dict(auc=P8E._auc_ci([(si[r["stem"]], d * r["f"][nm]) for r in P_ if fin_(r["f"][nm])],
                                                  [(si[r["stem"]], d * r["f"][nm]) for r in R if r["type"] == "i" and fin_(r["f"][nm])], len(stems)),
                                  recall_w=float(sum(r["w4"] for r in P_ if caught(r)) / max(sum(r["w4"] for r in P_), 1e-12)),
                                  recall_n=sum(1 for r in P_ if caught(r)), n=len(P_), coverage=sum(1 for r in P_ if fin_(r["f"][nm])) / max(len(P_), 1))
                for grp, sel in (("chromatic_m", lambda r: r["type"] == "m" and r["cls"] == "chromatic"), ("b", lambda r: r["type"] == "b"),
                                 ("shadow", lambda r: r["type"] == "i")):
                    P_ = [r for r in R if sel(r)]
                    e[grp] = dict(above_w=float(sum(r["w4"] for r in P_ if caught(r)) / max(sum(r["w4"] for r in P_), 1e-12)), n=len(P_))
                E["per_set"][k] = e
            S["single"][nm] = E
    # refit gain
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    by = {(r["stem"], r["t"]): r["f"] for r in rows}
    for st, x in F.items():
        for r in x["pairs"]:
            if r.get("valid"):
                r["f"] = {k: v for k, v in r["f"].items() if k in SS.FEATURES} | seg[st][r["t"]] | by[(st, r["t"])]
    tr_, _ = P8F.folds_of(F)
    va = sorted(s for s, x in F.items() if x["split"] == "val")
    for ver, nm_ in (("adopted", SS.FEATURES + SEG), ("adopted+ext", SS.FEATURES + SEG + names)):
        m, sc = P8F.cv(F, "gbt", nm_)
        S["refit"][ver] = dict(train_oof=P8F.report(F, sc, tr_, m["thresholds"]), val=P8F.report(F, sc, va, m["thresholds"]), importances=SS.importances(m["full"]))
        if ver == "adopted+ext":
            (EXT / ("combined" if extra_models else model)).mkdir(parents=True, exist_ok=True)
            (EXT / ("combined" if extra_models else model) / "model_adopted+ext_gbt.json").write_text(json.dumps(m))
    a0, a1 = S["refit"]["adopted"]["val"], S["refit"]["adopted+ext"]["val"]
    S["gain"] = dict(d_val_auc=a1["auc"]["value"] - a0["auc"]["value"],
                     d_val_recall5=a1["recall_at_train_thresholds"]["0.05"] - a0["recall_at_train_thresholds"]["0.05"],
                     val_recall5=a1["recall_at_train_thresholds"]["0.05"], val_fpr5=a1["fpr_at_train_thresholds"]["0.05"],
                     base_val_recall5=a0["recall_at_train_thresholds"]["0.05"], base_val_fpr5=a0["fpr_at_train_thresholds"]["0.05"])
    return S


def render_ext(S, title):
    L = [f"# {title}", ""]
    for nm, E in S["single"].items():
        L += [f"## Feature {nm}", "", f"Direction {E['direction']:+d}; threshold (train shadows, 95th percentile) {E['threshold']:.4f}; realised val shadow FPR {E['val_fpr']:.3f}.", "",
              "| set | hard edges vs shadows: AUC [CI] | recall (weighted) | lightness-like m vs shadows: AUC [CI] | recall (weighted) | chromatic m above | b above | shadows above |",
              "|---|---|---|---|---|---|---|---|"]
        for k, e in E["per_set"].items():
            h, lm = e["hard"], e["lightness_m"]
            L.append(f"| {k} | {h['auc']['value']:.3f} [{h['auc']['ci95'][0]:.3f}, {h['auc']['ci95'][1]:.3f}] | {h['recall_w']:.3f} ({h['recall_n']}/{h['n']}) | "
                     f"{lm['auc']['value']:.3f} [{lm['auc']['ci95'][0]:.3f}, {lm['auc']['ci95'][1]:.3f}] | {lm['recall_w']:.3f} | {e['chromatic_m']['above_w']:.3f} | "
                     f"{e['b']['above_w']:.3f} | {e['shadow']['above_w']:.3f} |")
        L.append("")
    g = S["gain"]
    a0, a1 = S["refit"]["adopted"], S["refit"]["adopted+ext"]
    L += ["## Gain over the adopted score (trees refit, same protocol)", "",
          "| model | train OOF AUC | val AUC [CI] | val recall @ OOF 5% | val FPR @ OOF 5% |", "|---|---|---|---|---|"]
    for nm, e in (("adopted", a0), ("adopted + this model", a1)):
        L.append(f"| {nm} | {e['train_oof']['auc']['value']:.3f} | {e['val']['auc']['value']:.3f} [{e['val']['auc']['ci95'][0]:.3f}, {e['val']['auc']['ci95'][1]:.3f}] | "
                 f"{e['val']['recall_at_train_thresholds']['0.05']:.3f} | {e['val']['fpr_at_train_thresholds']['0.05']:.3f} |")
    L += ["", f"Change: val AUC {g['d_val_auc']:+.3f}; val recall at 5% {g['d_val_recall5']:+.3f}.", "",
          "Importances (refit): " + ", ".join(f"{n} {v:.3f}" for n, v in sorted(a1["importances"].items(), key=lambda kv: -kv[1]))]
    return L


def cmd_extcombined(a):
    """The registered combined refit: the adopted score plus every model whose single refit gained ≥ +0.02 val recall at 5%."""
    gains = {}
    for mdl in EXT_MODELS:
        f = EXT / mdl / "report.json"
        if f.exists():
            gains[mdl] = json.loads(f.read_text())["gain"]["d_val_recall5"]
    inc = sorted(m for m, g in gains.items() if g >= 0.02)
    S = dict(single_gains=gains, included=inc)
    if inc:
        S |= ext_eval(None, a.workers, extra_models=inc)
    txt = json.dumps(S, indent=1, default=float)
    (EXT / "combined").mkdir(parents=True, exist_ok=True)
    (EXT / "combined" / "report.json").write_text(txt)
    L = ["# Phase 8j Part 10: combined refit", "", f"report.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         "Single-model gains in val recall at the out-of-fold 5% threshold: " + ", ".join(f"{m} {g:+.3f}" for m, g in gains.items()) + ".",
         f"Included (gain ≥ +0.02): {inc or 'none'}.", ""]
    if inc:
        S["single"] = {}
        L += render_ext(S, "Combined: adopted score + " + ", ".join(inc))[2:]
    (EXT / "combined" / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_ext(a):
    S = ext_eval(a.model, a.workers)
    S["model_record"] = json.loads((Path.home() / ".cache" / "phase8j_models" / a.model / "model_record.json").read_text()) if (Path.home() / ".cache" / "phase8j_models" / a.model / "model_record.json").exists() else None
    txt = json.dumps(S, indent=1, default=float)
    (EXT / a.model / "report.json").write_text(txt)
    L = render_ext(S, f"Phase 8j Part 10: {a.model}")
    L.insert(1, "")
    L.insert(2, f"report.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (EXT / a.model / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 12: Part 4 on the narrow-band base
NARROW_CFG = SRC.ROOT / "configs" / "phase8i" / "illum_only_regions_v1_band2-4.yaml"
NARROW_B = SRC.OUT / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4"
NB = "narrow_base"


def n_config(name):
    from edge_pipeline.resolvers.h35sb_glossy import cache_dir
    cname = f"illum_only_regions_v1_band2-4_{name}"
    head = f"Phase 8i's narrow band (illum_only_regions_v1_band2-4) plus variant {name} (Phase 8j Part 12, parallel)."
    kw = dict(band=False, src_path=NARROW_CFG)
    if name in ("B1", "B2"):
        f = 0.01 if name == "B1" else 0.05
        sha = file_sha256(CS8J / "thresholds.json")
        res = ["  - name: score_lightness_seg   # Phase 8j B1/B2: the adopted score in the relax rule (out-of-fold threshold)", "    enabled: true",
               "    params:", f"      fpr: {f}", f"      cache_sha256: \"{sha}\"", ""]
        return cname, make_config(cname, head + f" Adopted score at the out-of-fold {f:g} shadow-FPR threshold.", resolvers=res, **kw)
    if name == "B3":
        return cname, make_config(cname, head + " Occlusion as material evidence (policy level).", policy_lines=["extra_material: occlusion             # Phase 8j B3"], **kw)
    if name == "B4":
        return cname, make_config(cname, head + " No relaxation for step contours < 16 px.", policy_lines=["min_relax_len: 16                    # Phase 8j B4"], **kw)
    if name == "B5":
        return cname, make_config(cname, head + " Switch-off radius 4 px.", replace={"r_sub:": "r_sub: 4.0                              # Phase 8j B5"}, **kw)
    sha = file_sha256(cache_dir(8.0, 2.5) / "manifest.json")
    res = ["  - name: h35sb_glossy          # Phase 8j B6: glossy-only loosened release (radius 8, tau 2.5)", "    enabled: true", "    params:",
           "      radius: 8.0", "      tau: 2.5", f"      cache_sha256: \"{sha}\"", ""]
    return cname, make_config(cname, head + " Loosened glossy release (8i radius 8, τ 2.5).", resolvers=res, **kw)


def cmd_part12(a):
    import phase6_ab as P6
    from edge_pipeline import bundle as BU
    T = labels()
    hs = dict(n_config(n) for n in B_NAMES)
    cnames = sorted(hs)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    res = pool(_b_eval_one, [(s, t, T[(s, t)], cnames, (NB, NARROW_CFG)) for s, t in jobs], a.workers)
    from edge_pipeline.hashing import array_sha256
    base_equal = sum(int(r["arms"][NB]["w_sha256"] == array_sha256(BU.read(NARROW_B, r["stem"]).w)) for r in res)
    forms = P6.forms()
    S = dict(config_hash=hs, base_equals_8i_bundles=base_equal, per_set={}, w_sha256={r["stem"]: {nm: x["w_sha256"] for nm, x in r["arms"].items()} for r in res},
             regions_equal={nm: int(sum(r["arms"][nm]["regions_equal"] for r in res)) for nm in cnames})
    rows = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
            ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    L = ["# Phase 8j Part 12: bundle variants on the narrow-band base (illum_only, regions v1)", "",
         f"The recomputed narrow-band base equals Phase 8i's bundles' w on {base_equal} / 80. Δ = variant − base, weighted [paired 95% CI] (unweighted). "
         "Merged-band rule; the contour rule's confusion Δ last.", ""]
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        Pb = {rule: HA.per_image([r["arms"][NB][rule] for r in R], forms) for rule in ("merged", "contour")}
        agg = lambda nm: dict(by_class={c: float(sum(r["arms"][nm]["by_class"][c] for r in R)) for c in ("A", "B", "C", "D", "E", "none")},
                              glossy_missed=float(sum(r["arms"][nm]["glossy_missed"] for r in R)),
                              relaxed_share=float(np.mean([r["arms"][nm]["relaxed_share"] for r in R])),
                              relaxed_share_lt1=float(np.mean([r["arms"][nm]["relaxed_share_lt1"] for r in R])))
        E = dict(base=dict(rates=HA.rate_table(Pb["merged"], idx), **agg(NB)))
        for nm in cnames:
            Pn = {rule: HA.per_image([r["arms"][nm][rule] for r in R], forms) for rule in ("merged", "contour")}
            E[nm] = dict(delta={rule: HA.delta_table(Pn[rule], Pb[rule], idx) for rule in ("merged", "contour")}, **agg(nm))
        S["per_set"][k] = E
        b = E["base"]["rates"]
        L += [f"## The {k}", "", f"Narrow-band base: recall {b['recall_pf']['w']['value']:.3f}, confusion {b['conf_long_pf']['w']['value']:.3f}.", "",
              "| variant | " + " | ".join(lab for _, lab in rows) + " | confusion, contour rule |", "|" + "---|" * (len(rows) + 2)]
        for nm in cnames:
            d = E[nm]["delta"]["merged"]
            dc = E[nm]["delta"]["contour"]["conf_long_pf"]["w"]
            L.append(f"| {nm.split('_')[-1]} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows)
                     + f" | {dc['value']:+.4f} [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}] |")
        L += ["", "Relaxed m weight by Phase 8h class (own edge A, release B, collateral C, offset D, other E, none = newly relaxed), relaxed area, glossy missed-shadow weight:", "",
              "| arm | A | B | C | D | E | none | w < 0.5 | w < 1 | glossy missed |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm in ["base"] + cnames:
            e = E[nm]
            L.append(f"| {'narrow base' if nm == 'base' else nm.split('_')[-1]} | " + " | ".join(f"{e['by_class'][c]:.1f}" for c in ("A", "B", "C", "D", "E", "none"))
                     + f" | {e['relaxed_share']:.3f} | {e['relaxed_share_lt1']:.3f} | {e['glossy_missed']:.1f} |")
        L.append("")
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part12.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part12.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part12.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _b12_bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(NARROW_B / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda k: k in na and k in oa and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
    fixed = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term"]
    allowed = {"w", "w_illum_term", "mask/unresolved"}
    differ = sorted(k for k in set(na) | set(oa) if not same(k))
    unexpected = [k for k in differ if k not in allowed and not k.startswith("graph/") and not k.startswith("delta/")]
    return dict(config=cname, stem=stem, content_hash=b.content_hash(), w_sha256=array_sha256(b.w), reader_ok=r["content_hash"] == b.content_hash(),
                env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, fixed_identical=bool(all(same(k) for k in fixed)),
                only_expected_differ=not unexpected, differ=differ[:12], unexpected=unexpected[:12])


def cmd_bundles12(a):
    E = json.loads((OUT / "part12.json").read_text())
    cnames = sorted(E["config_hash"])
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_b12_bundle_one, [(c, s, t, str(OUT / "bundles12" / c)) for c in cnames for s, t in jobs], a.workers)
    keys = ("reader_ok", "env_hash_is_lock", "fixed_identical", "only_expected_differ", "w_equals_eval")
    for r in r1:
        r["w_equals_eval"] = E["w_sha256"][r["stem"]][r["config"]] == r["w_sha256"]
    S = {c: dict(n=sum(1 for r in r1 if r["config"] == c), **{k: sum(r[k] for r in r1 if r["config"] == c) for k in keys},
                 arrays_differing=sorted({k for r in r1 if r["config"] == c for k in r["differ"]}),
                 sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1 if r["config"] == c)).encode()).hexdigest())
         for c in cnames}
    S["pass"] = all(S[c][k] == len(jobs) for c in cnames for k in keys)
    (OUT / "bundles12.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- Part 13: pooled confirmation of the external cues (80 images)
def cmd_pooled(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    from edge_pipeline import cues as CU
    from edge_pipeline import shadow_score as SS
    jobs = SRC.jobs_42() + SRC.jobs_38()
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    seg = {st: json.loads((OUT / "seg" / "bplus" / f"{st}.json").read_text())["pairs"] for _, st in jobs}
    ext = {m: json.loads((EXT / m / "features.json").read_text()) for m in ("pidinet", "synshadow")}
    rows = []
    for st, x in F.items():
        for r in x["pairs"]:
            if not r.get("valid") or not (r["type"] == "i" or (r["type"] == "m" and r["cls"] == "lightness")):
                continue
            f = {k: v for k, v in r["f"].items() if k in SS.FEATURES} | seg[st][r["t"]]
            for m in ext:
                f |= ext[m][st]["pairs"][r["t"]]
            rows.append(dict(stem=st, y=1.0 if r["type"] == "m" else 0.0, w4=float(r["w4"]), f=f))
    stems = sorted(F)
    perm = np.random.default_rng(0).permutation(len(stems))
    fold = {stems[i]: int(np.flatnonzero(perm == i)[0]) % 5 for i in range(len(stems))}
    sets = dict(adopted=SS.FEATURES + SEG, pidinet=SS.FEATURES + SEG + EXT_MODELS["pidinet"][0],
                synshadow=SS.FEATURES + SEG + EXT_MODELS["synshadow"][0], both=SS.FEATURES + SEG + EXT_MODELS["pidinet"][0] + EXT_MODELS["synshadow"][0])
    X = {nm: SS.raw_matrix([r["f"] for r in rows], names) for nm, names in sets.items()}
    y = np.array([r["y"] for r in rows])
    st_arr = np.array([r["stem"] for r in rows])
    fo = np.array([fold[s] for s in st_arr])
    out = {}
    for nm, names in sets.items():
        sc = np.zeros(len(rows))
        caught = np.zeros(len(rows), bool)
        thr = []
        for k in range(5):
            tr = fo != k
            m = SS.fit("gbt", X[nm][tr], y[tr], names)
            sc[~tr] = SS.score(m, X[nm][~tr])
            tst = sorted(set(st_arr[tr]))
            ip = np.random.default_rng(1 + k).permutation(len(tst))
            ifo = {tst[i]: int(np.flatnonzero(ip == i)[0]) % 4 for i in range(len(tst))}
            inner = np.full(len(rows), np.nan)
            idx_tr = np.flatnonzero(tr)
            ifa = np.array([ifo[s] for s in st_arr[idx_tr]])
            for j in range(4):
                a_, b_ = idx_tr[ifa != j], idx_tr[ifa == j]
                mi = SS.fit("gbt", X[nm][a_], y[a_], names)
                inner[b_] = SS.score(mi, X[nm][b_])
            neg = inner[idx_tr][y[idx_tr] == 0]
            t = float(np.quantile(neg, 0.95))
            thr.append(t)
            caught[~tr] = sc[~tr] > t
        out[nm] = dict(scores=sc, caught=caught, thresholds=thr)
    si = {s: i for i, s in enumerate(stems)}
    img = np.array([si[s] for s in st_arr])
    idx = HA.boot_index(len(stems))
    S = dict(n_pairs=len(rows), n_pos=int(y.sum()), n_neg=int((1 - y).sum()), folds=fold, sets={k: list(v) for k, v in sets.items()}, results={}, gains={})

    def rates(c, sel_img=None):
        P_, N_ = (y == 1), (y == 0)
        return float(c[P_].mean()), float(c[N_].mean())

    for nm, e in out.items():
        rec, fpr = rates(e["caught"])
        Pn = [(img[i], e["scores"][i]) for i in np.flatnonzero(y == 1)]
        Nn = [(img[i], e["scores"][i]) for i in np.flatnonzero(y == 0)]
        S["results"][nm] = dict(auc=P8E._auc_ci(Pn, Nn, len(stems)), recall5=rec, fpr5=fpr, thresholds=e["thresholds"],
                                recall5_w=float((np.array([r["w4"] for r in rows]) * e["caught"] * y).sum() / (np.array([r["w4"] for r in rows]) * y).sum()))
    cnt_pos = np.bincount(img[y == 1], minlength=len(stems)).astype(float)
    for nm in ("pidinet", "synshadow", "both"):
        d_img = np.bincount(img[y == 1], weights=(out[nm]["caught"][y == 1].astype(float) - out["adopted"]["caught"][y == 1].astype(float)), minlength=len(stems))
        boots = []
        for row in idx:
            den = cnt_pos[row].sum()
            if den:
                boots.append(d_img[row].sum() / den)
        g = S["results"][nm]["recall5"] - S["results"]["adopted"]["recall5"]
        ci = HA.ci(boots)
        S["gains"][nm] = dict(recall5_gain=g, ci95=ci, auc_gain=S["results"][nm]["auc"]["value"] - S["results"]["adopted"]["auc"]["value"],
                              adopt=bool(g >= 0.03 and (ci[0] > 0 or ci[1] < 0)))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part13_pooled.json").write_text(txt)
    L = ["# Phase 8j Part 13: pooled confirmation of the external cues (all 80 images, 5-fold by image)", "",
         f"part13_pooled.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         f"Lightness-like m ({S['n_pos']}) vs shadow pairs ({S['n_neg']}); trees (8e hyperparameters); the 5% threshold per fold from an inner 4-fold "
         "cross-validation of the training part's shadow scores; pooled out-of-fold scores.", "",
         "| feature set | AUC [CI] | recall at 5% (pairs) | recall at 5% (weighted) | realised shadow FPR |", "|---|---|---|---|---|"]
    for nm, e in S["results"].items():
        L.append(f"| {nm} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | {e['recall5']:.3f} | {e['recall5_w']:.3f} | {e['fpr5']:.3f} |")
    L += ["", "| added to the adopted score | recall gain [95% image-bootstrap CI] | AUC gain | adoption rule (≥ +0.03, CI excludes 0) |", "|---|---|---|---|"]
    for nm, g in S["gains"].items():
        L.append(f"| {nm} | {g['recall5_gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {g['auc_gain']:+.3f} | {'ADOPT' if g['adopt'] else 'not adopted'} |")
    (OUT / "part13_pooled.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 14: offset continuity patches (sizing)
SIG7 = G7R / "sigma" / "illum_only_regions_v1_adaptive"


def _p14_one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline.policy import dist_to
    setname, stem = job
    b0 = BU.read(V1B / BASE, stem)
    g = b0.graph
    H, W = g.shape
    a_set = HA.illum_node_set(b0)                                        # the narrow band has the same relaxing nodes
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    valid = C.valid_mask(img)
    sky = ev.get("geom.sky_mask").astype(bool)
    h, wn = sky.shape
    sky = sky[(np.arange(H) * h // H)][:, (np.arange(W) * wn // W)]
    mat = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    matev = (dist_to(mat) <= 2.0) if mat.any() else np.zeros((H, W), bool)
    sb = {int(k): float(v) for k, v in json.loads((SIG7 / f"{stem}.json").read_text())["sigma_b"].items()}
    cid_r = g.raster(g.contour_id["step"].astype(np.float32), -1.0, np.float32).astype(int)
    longn = a_set & (g.raster(g.node_len("step") >= 16, False, bool))
    pieces, _ = ndi.label(a_set, structure=np.ones((3, 3), bool))
    if longn.any():
        dl, (ir, ic) = ndi.distance_transform_edt(~longn, return_indices=True)
        near_piece = pieces[ir, ic]
    else:
        dl, near_piece = np.full((H, W), np.inf), np.zeros((H, W), int)
    size = np.bincount(pieces.ravel())
    ids = np.flatnonzero(size >= 16)
    ids = ids[ids > 0]
    pr, pc, pk = CU.sample_points(pieces, ids, 4.0)
    off = np.arange(-2, 3)
    res = []
    for r0, c0, k in zip(pr, pc, pk):
        R0, R1, C0, C1 = max(r0 - 5, 0), min(r0 + 6, H), max(c0 - 5, 0), min(c0 + 6, W)
        yy, xx = np.nonzero(pieces[R0:R1, C0:C1] == k)
        yy, xx = yy + R0, xx + C0
        sel = (yy - r0) ** 2 + (xx - c0) ** 2 <= 25
        X = np.c_[yy[sel], xx[sel]].astype(float)
        if len(X) < 3:
            continue
        X -= X.mean(0)
        _, V_ = np.linalg.eigh(X.T @ X)
        nrm = V_[:, 0]
        s_b = sb.get(int(cid_r[r0, c0]), 1.0)
        out = dict(r=int(r0), c=int(c0))
        for tag, d in (("fit", min(3.0 * s_b, 24.0)), ("fixed4", 4.0)):
            why_all, ok_all, ownov = [], True, False
            for sgn in (1.0, -1.0):
                cy, cx = r0 + sgn * d * nrm[0], c0 + sgn * d * nrm[1]
                py = np.round(cy + off[:, None] + 0 * off[None, :]).astype(int)
                px = np.round(cx + 0 * off[:, None] + off[None, :]).astype(int)
                inside = (py >= 0) & (py < H) & (px >= 0) & (px < W)
                why = set()
                if not inside.all():
                    why.add("outside")
                py, px = py[inside], px[inside]
                if len(py):
                    if matev[py, px].any():
                        why.add("material")
                    if sky[py, px].any():
                        why.add("sky")
                    if (~valid[py, px]).any():
                        why.add("saturated")
                    inband = dl[py, px] <= 4.0
                    if (inband & (near_piece[py, px] != k)).any():
                        why.add("other_band")
                    ownov |= bool((inband & (near_piece[py, px] == k)).any())
                ok_all &= not why
                why_all.append(sorted(why))
            out[tag] = dict(ok=ok_all, why=why_all, own_overlap=ownov, d=d)
        res.append(out)
    P = np.array([(x["r"], x["c"]) for x in res], float) if res else np.zeros((0, 2))
    tree = cKDTree(P) if len(P) else None
    R8 = json.loads((R8H / f"{stem}.json").read_text())
    prs = []
    for x in R8["pairs"]:
        if x["type"] != "i":
            continue
        e = (int(np.clip(round(x["e"][0]), 0, H - 1)), int(np.clip(round(x["e"][1]), 0, W - 1)))
        rec = dict(w4=x["w4"], near=False)
        if tree is not None:
            dd, j = tree.query([e[0], e[1]])
            if dd <= 8.0:
                rec.update(near=True, fit=res[j]["fit"]["ok"], fixed4=res[j]["fixed4"]["ok"])
        prs.append(rec)
    sbv = [x["fit"]["d"] for x in res]
    return dict(set=setname, stem=stem, points=res, shadow=prs, d_hist={f"{v:g}": int(sum(1 for z in sbv if z == v)) for v in sorted(set(sbv))})


def cmd_part14(a):
    res = pool(_p14_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    S, L = dict(per_set={}), ["# Phase 8j Part 14: can offset continuity patches be placed? (narrow-band base; 7g's σ_b, read-only)", "",
                              "5 × 5 patches at offset min(3σ_b, 24) px on each side of sample points every 4 px on relaxed pieces ≥ 16 px; fixed offset 4 px for comparison."]
    for k, R in sets_of(res).items():
        E = {}
        pts = [p for r in R for p in r["points"]]
        sh = [p for r in R for p in r["shadow"]]
        near = [p for p in sh if p["near"]]
        for tag in ("fit", "fixed4"):
            bad = [p for p in pts if not p[tag]["ok"]]
            reasons = {}
            for p in bad:
                for w_ in set(w for side in p[tag]["why"] for w in side):
                    reasons[w_] = reasons.get(w_, 0) + 1
            ok_n = [p for p in near if p[tag]]
            E[tag] = dict(points=len(pts), unusable_share=len(bad) / max(len(pts), 1), reasons={r_: v / max(len(pts), 1) for r_, v in sorted(reasons.items())},
                          own_overlap_share=sum(p[tag]["own_overlap"] for p in pts) / max(len(pts), 1),
                          shadow=dict(n=len(sh), w=float(sum(p["w4"] for p in sh)), near=len(near), near_w=float(sum(p["w4"] for p in near)),
                                      both_ok=len(ok_n), both_ok_w=float(sum(p["w4"] for p in ok_n))))
        dh = {}
        for r in R:
            for kk, v in r["d_hist"].items():
                dh[kk] = dh.get(kk, 0) + v
        E["offset_hist"] = dict(sorted(dh.items(), key=lambda kv: float(kv[0])))
        S["per_set"][k] = E
        L += ["", f"## The {k}", "", f"Offsets used (points per d = min(3σ_b, 24)): {E['offset_hist']}.", "",
              "| offset | sample points | unusable (share) | by reason (share of points; a point can have several) | patch overlaps its own band | shadow pairs with both patches usable (count; weight share of pairs with a point within 8 px) |",
              "|---|---|---|---|---|---|"]
        for tag, lab in (("fit", "min(3σ_b, 24)"), ("fixed4", "4 px")):
            e = E[tag]
            s_ = e["shadow"]
            L.append(f"| {lab} | {e['points']} | {e['unusable_share']:.3f} | " + ", ".join(f"{r_} {v:.3f}" for r_, v in e["reasons"].items())
                     + f" | {e['own_overlap_share']:.3f} | {s_['both_ok']} of {s_['near']}; {s_['both_ok_w'] / max(s_['near_w'], 1e-12):.3f} |")
        L.append(f"\nShadow pairs: {E['fit']['shadow']['n']}, of which {E['fit']['shadow']['near']} have a sample point within 8 px.")
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part14.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part14.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part14.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 15: score v4, normal-change re-test, contour marks
MK = OUT / "marks_v4"


def pooled_rows():
    from edge_pipeline import shadow_score as SS
    jobs = SRC.jobs_42() + SRC.jobs_38()
    F = {st: json.loads((F8F / f"{st}.json").read_text()) for _, st in jobs}
    seg = {st: json.loads((OUT / "seg" / "bplus" / f"{st}.json").read_text())["pairs"] for _, st in jobs}
    pid = json.loads((EXT / "pidinet" / "features.json").read_text())
    rows = []
    for st, x in F.items():
        for r in x["pairs"]:
            if not r.get("valid") or not (r["type"] == "i" or (r["type"] == "m" and r["cls"] == "lightness")):
                continue
            f = {k: v for k, v in r["f"].items() if k in SS.FEATURES or k == "normal_change"} | seg[st][r["t"]] | pid[st]["pairs"][r["t"]]
            rows.append(dict(stem=st, y=1.0 if r["type"] == "m" else 0.0, w4=float(r["w4"]), f=f))
    stems = sorted(F)
    perm = np.random.default_rng(0).permutation(len(stems))
    fold = {stems[i]: int(np.flatnonzero(perm == i)[0]) % 5 for i in range(len(stems))}
    return rows, stems, fold


def pooled_cv(rows, fold, names, fprs=(0.01, 0.05)):
    """Out-of-fold scores, per-fold models and inner-CV thresholds (as Part 13)."""
    from edge_pipeline import shadow_score as SS
    X = SS.raw_matrix([r["f"] for r in rows], names)
    y = np.array([r["y"] for r in rows])
    st_arr = np.array([r["stem"] for r in rows])
    fo = np.array([fold[s] for s in st_arr])
    sc = np.zeros(len(rows))
    thr, models = [], []
    for k in range(5):
        tr = fo != k
        m = SS.fit("gbt", X[tr], y[tr], names)
        models.append(m)
        sc[~tr] = SS.score(m, X[~tr])
        tst = sorted(set(st_arr[tr]))
        ip = np.random.default_rng(1 + k).permutation(len(tst))
        ifo = {tst[i]: int(np.flatnonzero(ip == i)[0]) % 4 for i in range(len(tst))}
        idx_tr = np.flatnonzero(tr)
        ifa = np.array([ifo[s] for s in st_arr[idx_tr]])
        inner = np.full(len(rows), np.nan)
        for j in range(4):
            a_, b_ = idx_tr[ifa != j], idx_tr[ifa == j]
            inner[b_] = SS.score(SS.fit("gbt", X[a_], y[a_], names), X[b_])
        neg = inner[idx_tr][y[idx_tr] == 0]
        thr.append({f"{f:g}": float(np.quantile(neg, 1 - f)) for f in fprs})
    caught = {f"{f:g}": np.array([sc[i] >= thr[fo[i]][f"{f:g}"] for i in range(len(rows))]) for f in fprs}
    return dict(scores=sc, thresholds=thr, models=models, caught=caught, y=y, stems=st_arr, folds=fo)


def _cfeat_v4(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BU.read(V1B / BASE, stem).isd.astype(np.float64)
    rho = R4.load_rho(stem)
    ctx = SS.Context(ev, rho)
    v2 = SS.ContourV2(ev, rho, ctx)
    P_ = rho["pts"]
    bad = np.zeros(valid.shape, bool)
    H, W = valid.shape
    pl = {}
    for r0, c0, s, cid, dr, dc in zip(P_["pr"], P_["pc"], P_["depth"], P_["contour"], P_["dark_r"], P_["dark_c"]):
        if not s < 0:
            continue
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        md, nd = AP.patch_stats(p, valid, bad, int(dr), int(dc), CU.Q_HALF)[0], AP.patch_stats(isd, valid, bad, int(dr), int(dc), CU.Q_HALF)[0]
        nbr_ = AP.patch_stats(isd, valid, bad, br, bc, CU.Q_HALF)[0]
        if not all(np.all(np.isfinite(x)) for x in (md, nd, nbr_)):
            continue
        nb = nd / np.linalg.norm(nd) + nbr_ / np.linalg.norm(nbr_)
        pl.setdefault(int(cid), []).append((md, nb / np.linalg.norm(nb), float(s)))
    feats = SS.contour_features(ctx, None, pl)
    seg = json.loads((OUT / "seg" / "bplus" / f"{stem}.json").read_text())["contours"]
    lab, ids = CU.contours(ev.get("step.raw").astype(bool))
    pidc = _ext_pidinet(stem, lab, ids, None)
    for cid, f in feats.items():
        f.update(seg.get(str(cid), dict(seg_bshare=float("nan"), seg_sides=float("nan"))))
        f.update(pidc.get(cid, dict(ext_pidinet_mean=float("nan"))))
        f["normal_change"] = v2.f.get(cid, {}).get("normal_change", float("nan"))
    return stem, {int(k): v for k, v in feats.items()}


def cmd_part15(a):
    from edge_pipeline import shadow_score as SS
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    rows, stems, fold = pooled_rows()
    V4 = SS.FEATURES + SEG + ("ext_pidinet_mean",)
    runs = {"adopted": pooled_cv(rows, fold, SS.FEATURES + SEG), "v4": pooled_cv(rows, fold, V4), "v4+normal_change": pooled_cv(rows, fold, V4 + ("normal_change",))}
    si = {s: i for i, s in enumerate(stems)}
    img = np.array([si[s] for s in runs["v4"]["stems"]])
    y = runs["v4"]["y"]
    idx = HA.boot_index(len(stems))
    S = dict(results={}, gains={})
    for nm, e in runs.items():
        Pn = [(img[i], e["scores"][i]) for i in np.flatnonzero(y == 1)]
        Nn = [(img[i], e["scores"][i]) for i in np.flatnonzero(y == 0)]
        S["results"][nm] = dict(auc=P8E._auc_ci(Pn, Nn, len(stems)), **{f"recall_{f}": float(e["caught"][f][y == 1].mean()) for f in ("0.01", "0.05")},
                                **{f"fpr_{f}": float(e["caught"][f][y == 0].mean()) for f in ("0.01", "0.05")})
    cnt = np.bincount(img[y == 1], minlength=len(stems)).astype(float)
    for nm, base in (("v4", "adopted"), ("v4+normal_change", "v4")):
        d_img = np.bincount(img[y == 1], weights=(runs[nm]["caught"]["0.05"][y == 1].astype(float) - runs[base]["caught"]["0.05"][y == 1].astype(float)), minlength=len(stems))
        boots = [d_img[row].sum() / cnt[row].sum() for row in idx if cnt[row].sum()]
        g = S["results"][nm]["recall_0.05"] - S["results"][base]["recall_0.05"]
        S["gains"][f"{nm} vs {base}"] = dict(gain=g, ci95=HA.ci(boots), auc_gain=S["results"][nm]["auc"]["value"] - S["results"][base]["auc"]["value"],
                                              joins=bool(g >= 0.03 and (HA.ci(boots)[0] > 0 or HA.ci(boots)[1] < 0)))
    nc_joins = S["gains"]["v4+normal_change vs v4"]["joins"]
    final = "v4+normal_change" if nc_joins else "v4"
    names = V4 + (("normal_change",) if nc_joins else ())
    S["final"] = final
    R = runs[final]
    # contour marks, out of fold
    jobs = SRC.jobs_42() + SRC.jobs_38()
    CF = dict(pool(_cfeat_v4, jobs, a.workers))
    # bound thresholds per fold: 99th percentile of the training part's shadow pairs' pair-level margin
    marg = np.array([r["f"].get("margin", np.nan) for r in rows], float)
    fo = R["folds"]
    bthr = []
    for k in range(5):
        v = marg[(fo != k) & (y == 0)]
        bthr.append(float(np.quantile(v[np.isfinite(v)], 0.99)))
    MK.mkdir(parents=True, exist_ok=True)
    shas, flagged = {}, {"42": {"0.01": [0, 0], "0.05": [0, 0], "bound": [0, 0]}, "38": {"0.01": [0, 0], "0.05": [0, 0], "bound": [0, 0]}}
    for s, st in jobs:
        k = fold[st]
        feats = CF[st]
        ids = np.array(sorted(feats), int)
        lg = SS.score(R["models"][k], SS.raw_matrix([feats[i] for i in ids], names)) if len(ids) else np.zeros(0)
        mg = np.array([feats[i].get("margin", np.nan) for i in ids], float)
        arr = dict(ids=ids, logit=lg, **{f"marks_{f}": lg >= R["thresholds"][k][f] for f in ("0.01", "0.05")}, marks_bound=np.nan_to_num(mg, nan=-np.inf) >= bthr[k])
        np.savez_compressed(MK / f"{st}.npz", **arr)
        shas[st] = file_sha256(MK / f"{st}.npz")
        ss = "38" if s == SRC.FRESH_SET else "42"
        for f, key in (("0.01", "marks_0.01"), ("0.05", "marks_0.05"), ("bound", "marks_bound")):
            flagged[ss][f][0] += int(arr[key].sum())
            flagged[ss][f][1] += int(len(ids))
    man = dict(score=final, features=list(names), folds=fold, thresholds=R["thresholds"], bound_thresholds=bthr, npz_sha256=dict(sorted(shas.items())))
    (MK / "manifest.json").write_text(json.dumps(man, indent=1))
    S["manifest_sha256"] = file_sha256(MK / "manifest.json")
    S["flagged"] = {ss: {f: v[0] / max(v[1], 1) for f, v in d.items()} for ss, d in flagged.items()}
    S["thresholds"] = R["thresholds"]
    S["bound_thresholds"] = bthr
    # contour-level realised rates: shadow pairs whose crossing contour is marked
    T = labels()
    cl = {f: [0, 0] for f in ("0.01", "0.05", "bound")}
    for s, st in jobs:
        g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{st}.json").read_text())["pairs"]}
        with np.load(MK / f"{st}.npz") as z:
            mk = {f: dict(zip(z["ids"].tolist(), z[f"marks_{f}"].tolist())) for f in ("0.01", "0.05", "bound")}
        for p in T[(s, st)]:
            if p["type"] == "i" and g8.get(p["t"]):
                for f in cl:
                    cl[f][0] += bool(mk[f].get(g8[p["t"]], False))
                    cl[f][1] += 1
    S["contour_level_shadow_rate"] = {f: v[0] / max(v[1], 1) for f, v in cl.items()}
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part15.json").write_text(txt)
    L = ["# Phase 8j Part 15: score v4 (adopted + PiDiNet), normal-change re-test, contour marks", "", f"part15.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         "Pooled 80-image cross-validation (5 folds by image; thresholds from an inner 4-fold CV of each training part). Lightness-like m vs shadows.", "",
         "| score | AUC [CI] | recall 1% / 5% | realised shadow FPR 1% / 5% |", "|---|---|---|---|"]
    for nm, e in S["results"].items():
        L.append(f"| {nm} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | {e['recall_0.01']:.3f} / {e['recall_0.05']:.3f} | {e['fpr_0.01']:.3f} / {e['fpr_0.05']:.3f} |")
    L += ["", "| comparison | recall gain at 5% [95% CI] | AUC gain | joins (≥ +0.03, CI excludes 0) |", "|---|---|---|---|"]
    for nm, g in S["gains"].items():
        L.append(f"| {nm} | {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {g['auc_gain']:+.3f} | {g['joins']} |")
    L += ["", f"**Final score for the marks: {final}.** Marks cache manifest SHA-256 `{S['manifest_sha256'][:16]}…`.",
          f"Contour-level shadow rate (shadow pairs whose crossing contour is marked): 1% {S['contour_level_shadow_rate']['0.01']:.3f}, 5% {S['contour_level_shadow_rate']['0.05']:.3f}, bound {S['contour_level_shadow_rate']['bound']:.3f}.", "",
          "| set | contours marked at 1% | at 5% | by the bound (1%) |", "|---|---|---|---|"]
    for ss, d in S["flagged"].items():
        L.append(f"| {ss} | {d['0.01']:.3f} | {d['0.05']:.3f} | {d['bound']:.3f} |")
    (OUT / "part15.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 16: the brightness bound as a separate rule
def sm_res(rule):
    sha = file_sha256(MK / "manifest.json")
    return ["  - name: score_marks           # Phase 8j: score v4 marks (out of fold)" + (" OR the brightness bound" if "bound" in rule else ""), "    enabled: true",
            "    params:", f"      rule: {rule}", f"      cache_sha256: \"{sha}\"", ""]


def rows_eval(R, a_name, b_name, forms):
    idx = HA.boot_index(len(R))
    out = {}
    for rule in ("merged", "contour"):
        Pa = HA.per_image([r["arms"][a_name][rule] for r in R], forms)
        Pb = HA.per_image([r["arms"][b_name][rule] for r in R], forms)
        out[rule] = HA.delta_table(Pa, Pb, idx)
    return out


def cmd_part16(a):
    import phase6_ab as P6
    T = labels()
    kw = dict(band=False, src_path=NARROW_CFG)
    hs = {}
    for nm, rule in (("S5", "score5"), ("S5B", "score5_or_bound")):
        cname = f"illum_only_regions_v1_band2-4_{nm}"
        hs[cname] = make_config(cname, f"Phase 8i's narrow band plus score v4 marks, rule {rule} (Phase 8j Part 16, parallel).", resolvers=sm_res(rule), **kw)
    cn = sorted(hs)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    res = pool(_b_eval_one, [(s, t, T[(s, t)], cn, (NB, NARROW_CFG)) for s, t in jobs], a.workers)
    forms = P6.forms()
    s5, s5b = "illum_only_regions_v1_band2-4_S5", "illum_only_regions_v1_band2-4_S5B"
    S = dict(config_hash=hs, per_set={})
    # overlap of the rules (contours; hard edges)
    ov = {}
    for s, st in jobs:
        z = np.load(MK / f"{st}.npz")
        m5, mb = z["marks_0.05"].astype(bool), z["marks_bound"].astype(bool)
        g8 = {r["t"]: r["cid"] for r in json.loads((R8G / f"{st}.json").read_text())["pairs"]}
        idm = {int(i): j for j, i in enumerate(z["ids"])}
        hard = [r for r in json.loads((R8H / f"{st}.json").read_text())["pairs"] if r.get("p4", {}).get("cls") == "A"]
        k = "38" if s == SRC.FRESH_SET else "42"
        e = ov.setdefault(k, dict(contours=dict(score=0, bound=0, both=0, either=0, n=0), hard=dict(score=0, bound=0, both=0, either=0, n=0, w_score=0.0, w_bound=0.0, w_either=0.0, w=0.0)))
        e["contours"]["n"] += len(m5)
        for nm_, v in (("score", m5 & ~mb), ("bound", mb & ~m5), ("both", m5 & mb), ("either", m5 | mb)):
            e["contours"][nm_] += int(v.sum())
        for r in hard:
            c = g8.get(r["t"])
            j = idm.get(c) if c else None
            a_, b_ = (bool(m5[j]), bool(mb[j])) if j is not None else (False, False)
            e["hard"]["n"] += 1
            e["hard"]["w"] += r["w4"]
            for nm_, v in (("score", a_ and not b_), ("bound", b_ and not a_), ("both", a_ and b_), ("either", a_ or b_)):
                e["hard"][nm_] += int(v)
            e["hard"]["w_score"] += r["w4"] * a_
            e["hard"]["w_bound"] += r["w4"] * b_
            e["hard"]["w_either"] += r["w4"] * (a_ or b_)
    S["overlap"] = ov
    L = ["# Phase 8j Part 16: the corrected brightness bound as a separate rule (narrow-band base)", "",
         "Arms: score v4 marks at 5% alone (S5), and S5 OR the bound at its 1% threshold (S5B). Δ = S5B − S5, weighted [paired 95% CI] (unweighted).", ""]
    rows_ = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
             ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    ok = True
    for k, R in sets_of(res).items():
        D = rows_eval(R, s5b, s5, forms)
        D0 = rows_eval(R, s5, NB, forms)
        hardw = {nm: float(sum(r["arms"][nm]["by_class"]["A"] for r in R)) for nm in (NB, s5, s5b)}
        dc, dr = D["merged"]["conf_long_pf"]["w"]["value"], D["merged"]["recall_pf"]["w"]["value"]
        ok &= (dc <= -0.01) and (dr >= -0.01)
        S["per_set"][k] = dict(delta_union_vs_score=D, delta_score_vs_base=D0, hard_relaxed_w=hardw)
        L += [f"## The {k}", "", "| comparison | " + " | ".join(lab for _, lab in rows_) + " | confusion, contour rule |", "|" + "---|" * (len(rows_) + 2)]
        for lab_, DD in (("S5 vs narrow base", D0), ("S5B vs S5", D)):
            d = DD["merged"]
            dcr = DD["contour"]["conf_long_pf"]["w"]
            L.append(f"| {lab_} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows_)
                     + f" | {dcr['value']:+.4f} [{dcr['ci95'][0]:+.4f}, {dcr['ci95'][1]:+.4f}] |")
        o = ov[k]
        L += ["", f"Relaxed hard-material-edge (class A) weight: narrow base {hardw[NB]:.1f}, S5 {hardw[s5]:.1f}, S5B {hardw[s5b]:.1f} "
              f"(removed by the bound beyond the score: {hardw[s5] - hardw[s5b]:.1f}).",
              f"Overlap, contours ({o['contours']['n']}): score only {o['contours']['score']}, bound only {o['contours']['bound']}, both {o['contours']['both']}, either {o['contours']['either']}.",
              f"Overlap, hard material edges ({o['hard']['n']}, weight {o['hard']['w']:.1f}; crossing contour marked): score only {o['hard']['score']}, bound only {o['hard']['bound']}, "
              f"both {o['hard']['both']}, either {o['hard']['either']} (weight: score {o['hard']['w_score']:.1f}, bound {o['hard']['w_bound']:.1f}, either {o['hard']['w_either']:.1f}).", ""]
    S["bound_joins"] = bool(ok)
    S["w_sha256"] = {r["stem"]: {nm: x["w_sha256"] for nm, x in r["arms"].items()} for r in res}
    L += [f"**Registered rule (confusion −0.01 or better, recall falling ≤ 0.01, on each set): the bound {'JOINS' if ok else 'does not join'} the combined bundle.**"]
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part16.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part16.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part16.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 17: the combined bundle
COMPONENTS = ("marks", "rsub4", "minlen16", "occlusion", "glossy")


def combo_config(drop=None):
    from edge_pipeline.resolvers.h35sb_glossy import cache_dir
    P16 = json.loads((OUT / "part16.json").read_text())
    rule = "score5_or_bound" if P16["bound_joins"] else "score5"
    use = [c for c in COMPONENTS if c != drop]
    cname = "illum_only_regions_v1_band2-4_combined" + (f"_minus_{drop}" if drop else "")
    res, pol, rep = [], [], {}
    if "glossy" in use:
        res += ["  - name: h35sb_glossy          # Phase 8j Part 17: glossy-only loosened release (radius 8, tau 2.5)", "    enabled: true", "    params:",
                "      radius: 8.0", "      tau: 2.5", f"      cache_sha256: \"{file_sha256(cache_dir(8.0, 2.5) / 'manifest.json')}\"", ""]
    if "marks" in use:
        res += sm_res(rule)
    if "minlen16" in use:
        pol.append("min_relax_len: 16                    # Phase 8j Part 17")
    if "occlusion" in use:
        pol.append("extra_material: occlusion             # Phase 8j Part 17")
    if "rsub4" in use:
        rep["r_sub:"] = "r_sub: 4.0                              # Phase 8j Part 17"
    head = (f"Phase 8i's narrow band plus the Phase 8j combination ({', '.join(use)}; marks rule {rule})" + (f", leave-one-out without {drop}" if drop else "") +
            " (Phase 8j Part 17, parallel).")
    return cname, make_config(cname, head, band=False, src_path=NARROW_CFG, resolvers=res, policy_lines=pol, replace=rep)


def cmd_part17(a):
    import phase6_ab as P6
    T = labels()
    hs = dict([combo_config()] + [combo_config(c) for c in COMPONENTS])
    combo = "illum_only_regions_v1_band2-4_combined"
    cn = sorted(hs)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    res = pool(_b_eval_one, [(s, t, T[(s, t)], cn, (NB, NARROW_CFG)) for s, t in jobs], a.workers)
    forms = P6.forms()
    rows_ = (("recall_pf", "recall"), ("conf_long_pf", "confusion"), ("recall_cont", "recall (cont.)"), ("conf_long_cont", "confusion (cont.)"),
             ("conf_long_pf_within_lightness", "conf. lightness m"), ("conf_long_pf_within_chromatic", "conf. chromatic m"))
    S = dict(config_hash=hs, per_set={}, w_sha256={r["stem"]: {nm: x["w_sha256"] for nm, x in r["arms"].items()} for r in res},
             regions_equal={nm: int(sum(r["arms"][nm]["regions_equal"] for r in res)) for nm in cn})
    L = ["# Phase 8j Part 17: the combined bundle (narrow band + score v4 marks at 5% + switch-off 4 px + short contours off + occlusion evidence + glossy release)", "",
         "Δ weighted [paired 95% CI] (unweighted). Merged-band rule; the contour rule's confusion Δ last.", ""]
    for k, R in sets_of(res).items():
        agg = lambda nm: dict(by_class={c: float(sum(r["arms"][nm]["by_class"][c] for r in R)) for c in ("A", "B", "C", "D", "E", "none")},
                              glossy_missed=float(sum(r["arms"][nm]["glossy_missed"] for r in R)),
                              relaxed_share=float(np.mean([r["arms"][nm]["relaxed_share"] for r in R])), relaxed_share_lt1=float(np.mean([r["arms"][nm]["relaxed_share_lt1"] for r in R])))
        E = dict(combo_vs_base=rows_eval(R, combo, NB, forms), loo={c: rows_eval(R, f"{combo}_minus_{c}", combo, forms) for c in COMPONENTS},
                 arms={nm: agg(nm) for nm in [NB] + cn})
        idx = HA.boot_index(len(R))
        E["base_rates"] = HA.rate_table(HA.per_image([r["arms"][NB]["merged"] for r in R], forms), idx)
        E["combo_rates"] = HA.rate_table(HA.per_image([r["arms"][combo]["merged"] for r in R], forms), idx)
        S["per_set"][k] = E
        b, c_ = E["base_rates"], E["combo_rates"]
        L += [f"## The {k}", "", f"Narrow base: recall {b['recall_pf']['w']['value']:.3f}, confusion {b['conf_long_pf']['w']['value']:.3f}. "
              f"Combined: recall {c_['recall_pf']['w']['value']:.3f}, confusion {c_['conf_long_pf']['w']['value']:.3f}.", "",
              "| comparison | " + " | ".join(lab for _, lab in rows_) + " | confusion, contour rule |", "|" + "---|" * (len(rows_) + 2)]
        for lab_, DD in [("combined vs narrow base", E["combo_vs_base"])] + [(f"without {c} − combined", E["loo"][c]) for c in COMPONENTS]:
            d = DD["merged"]
            dcr = DD["contour"]["conf_long_pf"]["w"]
            L.append(f"| {lab_} | " + " | ".join(f"{d[key]['w']['value']:+.4f} [{d[key]['w']['ci95'][0]:+.4f}, {d[key]['w']['ci95'][1]:+.4f}] ({d[key]['u']['value']:+.4f})" for key, _ in rows_)
                     + f" | {dcr['value']:+.4f} [{dcr['ci95'][0]:+.4f}, {dcr['ci95'][1]:+.4f}] |")
        L += ["", "Relaxed m weight by Phase 8h class (A own edge, B release, C collateral, D offset, E other, none = newly relaxed), relaxed area, glossy missed-shadow weight:", "",
              "| arm | A | B | C | D | E | none | w < 0.5 | w < 1 | glossy missed |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm in [NB, combo] + [f"{combo}_minus_{c}" for c in COMPONENTS]:
            e = E["arms"][nm]
            lab_ = "narrow base" if nm == NB else ("combined" if nm == combo else "without " + nm.split("_minus_")[1])
            L.append(f"| {lab_} | " + " | ".join(f"{e['by_class'][c]:.1f}" for c in ("A", "B", "C", "D", "E", "none"))
                     + f" | {e['relaxed_share']:.3f} | {e['relaxed_share_lt1']:.3f} | {e['glossy_missed']:.1f} |")
        L.append("")
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part17.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"part17.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / "part17.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_bundles17(a):
    E = json.loads((OUT / "part17.json").read_text())
    c = "illum_only_regions_v1_band2-4_combined"
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_b12_bundle_one, [(c, s, t, str(OUT / "bundles17" / c)) for s, t in jobs], a.workers)
    keys = ("reader_ok", "env_hash_is_lock", "fixed_identical", "only_expected_differ", "w_equals_eval")
    for r in r1:
        r["w_equals_eval"] = E["w_sha256"][r["stem"]][c] == r["w_sha256"]
    S = {c: dict(n=len(r1), config_hash=E["config_hash"][c], **{k: sum(r[k] for r in r1) for k in keys}, arrays_differing=sorted({k for r in r1 for k in r["differ"]}),
                 sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1)).encode()).hexdigest())}
    S["pass"] = all(S[c][k] == len(jobs) for k in keys)
    (OUT / "bundles17.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(S, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("band", "gate6", "part5", "samprep", "part1", "part2", "bptime", "part4", "bundles4", "check7g", "part6", "part7", "part8", "part9", "part11"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    sub.add_parser("pooled")
    for n in ("part12", "bundles12", "part14", "part15", "part16", "part17", "bundles17"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    p = sub.add_parser("extcombined")
    p.add_argument("--workers", type=int, default=24)
    p = sub.add_parser("ext")
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(band=cmd_band, gate6=cmd_gate6, part5=cmd_part5, samprep=cmd_samprep, part1=cmd_part1, part2=cmd_part2, bptime=cmd_bptime,
         part4=cmd_part4, bundles4=cmd_bundles4, check7g=cmd_check7g, part6=cmd_part6, part7=cmd_part7, part8=cmd_part8, part9=cmd_part9, part11=cmd_part11, ext=cmd_ext, extcombined=cmd_extcombined, part12=cmd_part12, bundles12=cmd_bundles12, pooled=cmd_pooled, part14=cmd_part14, part15=cmd_part15, part16=cmd_part16, part17=cmd_part17, bundles17=cmd_bundles17)[a.cmd](a)


if __name__ == "__main__":
    main()
