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
    """s(2), s(4), s(8) at the step nodes with importance.pixel_s (checked equal to the export) and their availability
    (both ±2σ sample points inside the image); the node coordinates for the σ-16 helper."""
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
    for sg in (2, 4, 8):
        Ls = IM.smooth(L, float(sg))
        v = IM.pixel_s(Ls, rr, cc, float(sg))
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
    np.savez(tmp / f"{stem}_pts.npz", rr=rr, cc=cc)
    np.savez(tmp / f"{stem}_s248.npz", **{f"s{k}": S[k] for k in S}, **{f"a{k}": A[k] for k in A})
    return dict(stem=stem, image=str(AD.image_inputs(setname, stem)["image"]), export_equal=ok, n_step=int(st.sum()))


def _band_post(job):
    from edge_pipeline import adapters as AD
    setname, stem = job
    _, g, _ = AD.load(setname, stem)
    tmp = BAND / "tmp"
    with np.load(tmp / f"{stem}_s248.npz") as z:
        S = {k: z[f"s{k}"].astype(np.float32) for k in (2, 4, 8)}
        A = {k: z[f"a{k}"] for k in (2, 4, 8)}
    with np.load(tmp / f"{stem}_s16.npz") as z:
        S[16], A[16] = z["s16"].astype(np.float32), z["avail"]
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
    import os
    import subprocess
    jobs = SRC.jobs_42() + SRC.jobs_38()
    pre = pool(_band_pre, jobs, a.workers)
    hj = [dict(stem=r["stem"], image=r["image"], pts=str(BAND / "tmp" / f"{r['stem']}_pts.npz"), out=str(BAND / "tmp" / f"{r['stem']}_s16.npz")) for r in pre]
    (BAND / "tmp" / "s16_jobs.json").write_text(json.dumps(hj))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")} | dict(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([str(SRC.CODEBASE / "edges" / ".venv" / "bin" / "python"), str(Path(__file__).resolve().parent / "phase8j_s16.py"),
                    str(BAND / "tmp" / "s16_jobs.json"), str(min(a.workers, 20))], check=True, env=env)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("band", "gate6"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(band=cmd_band, gate6=cmd_gate6)[a.cmd](a)


if __name__ == "__main__":
    main()
