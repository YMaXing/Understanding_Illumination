#!/usr/bin/env python3
"""S1 units (region builder spec v1; DECISIONS.md 2026-11-27): runs in the ../edges uv project, which holds the frozen
step detector and scikit-image. Started by tools/phase4c_s1.py; reads a jobs JSON, writes caches. Imports nothing from
edge_pipeline (that env has no scikit-image; this one has no OpenCV).

    uv run --offline --frozen --project edges python edge_pipeline/tools/s1_worker.py JOBS.json

Per image:
  r4   the sigma = 4 step response the detector thresholds, at every pixel, float32 (frozen step functions,
       edges.step_edges._accept's expression): L = preprocess(image, StepConfig()) log luma; S, g = smooth_and_gradient(L,
       valid, 4); n = g / |g|; d = d_mult * max(4, a_min) = 12; r4 = |S(p + d n) - S(p - d n)| (map_coordinates order 1,
       mode nearest). tau_step = ln(r_step) = ln 1.4. Check: float16(r4) equals the step probe's test_4.
  f    max(D_fine / lo, r4 / tau_step), float32 (threshold units: 1 = the detector's own threshold; lo = 2, the
       material detector's fine threshold). Ridges: every graph node (raw step U H29) and the occlusion edges
       (geom_v1_1 depth_edge_mask, nearest-upsampled, no creases) are set to max f.
  S1   for each h: markers = the regional-minimum plateaus (8-connected) of the h-minima transform
       HMIN_h(f) = reconstruction by erosion of f + h over f (the lakes of depth h), kept if >= min_marker_area px;
       units = skimage.segmentation.watershed(f, markers, connectivity=1) (4-connected flooding, no watershed line, so
       every pixel belongs to one unit; units are closed by construction). Unit ids 1..K in marker label order.
  tau_g (optional, Phase 8d V1; absent = v1 exactly): f = max(D_fine / lo, r4 / tau_step, g_L / tau_g), with g_L the
       gradient magnitude of the same preprocessed log luma at sigma = 1 (smooth_and_gradient), in log units per px; the
       key's params gain tau_g only when it is set.
Writes <out>/surface/<stem>.npz (r4, f) + .json and <out>/s1/h<h>_a<area>/<stem>.npz (units int32) + .json (the cache key).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve()
CODEBASE = HERE.parents[2]
sys.path.insert(0, str(CODEBASE))
from edges.canny_edges import load_tiff, preprocess, smooth_and_gradient  # noqa: E402
from edges.step_edges import StepConfig  # noqa: E402

VERSION = "1.0"
D_DIV = 2.0                      # the material detector's fine threshold lo (material_edges.detect: lo = 2.0)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def r4_map(image):
    cfg = StepConfig()
    planes, valid, _ = preprocess(image, cfg)
    L = planes[0]
    H, W = L.shape
    s = 4.0
    S, gr, gc, _, _ = smooth_and_gradient(L, valid, s)
    a = max(s, cfg.a_min)
    if a != s:
        raise SystemExit("unexpected: a != sigma at sigma 4")
    d = cfg.d_mult * a
    n = np.hypot(gr, gc) + 1e-12
    nr, nc = gr / n, gc / n
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    P = ndi.map_coordinates(S, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
    Q = ndi.map_coordinates(S, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
    r = np.abs(P - Q)
    return r, float(np.log(cfg.r_step))          # float64; cast to float32 by the caller


def upsample_nearest(m, shape):
    H, W = shape
    h, w = m.shape
    ri = (np.arange(H) * h // H).astype(np.int64)
    ci = (np.arange(W) * w // W).astype(np.int64)
    return m[ri][:, ci]


def gL_map(image):
    """|grad| of the step detector's preprocessed log luma at sigma = 1, in log units per px (the Sobel response of
    smooth_and_gradient divided by 8, its gain on a unit ramp), float64."""
    cfg = StepConfig()
    planes, valid, _ = preprocess(image, cfg)
    _, gr, gc, _, _ = smooth_and_gradient(planes[0], valid, 1.0)
    return np.hypot(gr, gc) / 8.0


def one(job, out, hs, area, tau_g=None):
    from skimage.morphology import local_minima, reconstruction
    from skimage.segmentation import watershed
    stem = job["stem"]
    t0 = time.time()
    image, _ = load_tiff(job["image"])
    r64, tau = r4_map(image)
    with np.load(job["probe"]) as z:
        t4 = z["test_4"]
        probe_eq = bool(np.array_equal(r64.astype(np.float16), t4))        # the probe casts float64 -> float16 directly
        probe_maxdiff = float(np.abs(r64 - t4.astype(np.float64)).max())
    r4 = r64.astype(np.float32)
    with np.load(job["export"]) as z:
        fineD = z["mat.fine_D"].astype(np.float32)
        h29 = z["mat.edges_h29"].astype(bool)
    with np.load(job["raw"]) as z:
        raw = z["illum"].astype(bool)
    with np.load(job["geom"]) as z:
        dem = upsample_nearest(z["depth_edge_mask"].astype(bool), raw.shape)
    f = np.maximum(fineD / np.float32(D_DIV), r4 / np.float32(tau)).astype(np.float32)
    if tau_g is not None:
        f = np.maximum(f, (gL_map(image) / tau_g).astype(np.float32)).astype(np.float32)
    fmax = np.float32(f.max())
    ridge = raw | h29 | dem
    f[ridge] = fmax
    inputs = {k: sha(job[k]) for k in ("image", "raw", "export", "geom", "probe")}
    sd = out / "surface"
    sd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sd / f"{stem}.npz", r4=r4, f=f)
    surf_info = dict(stem=stem, version=VERSION, tau_step=tau, d_div=D_DIV, fmax=float(fmax), probe_test4_equal_f16=probe_eq,
                     probe_test4_max_abs_diff=probe_maxdiff, n_ridge=int(ridge.sum()), n_occlusion=int(dem.sum()), inputs=inputs)
    if tau_g is not None:
        surf_info["tau_g"] = tau_g
    (sd / f"{stem}.json").write_text(json.dumps(surf_info, indent=1))
    res = dict(stem=stem, probe_eq=probe_eq, units={})
    for h in hs:
        # h-minima transform HMIN_h(f) = reconstruction by erosion of f + h over f (as inside skimage's h_minima,
        # with its float resolution shift); markers = its regional-minimum plateaus (8-connected), i.e. each basin's
        # lake up to depth h. (skimage's h_minima returns only the minimum pixels themselves on a continuous float
        # surface, which no marker-area rule can act on.)
        res_ = 2 * np.finfo(np.float32).resolution * np.abs(f)
        rec = reconstruction((f + np.float32(h) + res_).astype(np.float32), f, method="erosion").astype(np.float32)
        mk = local_minima(rec, connectivity=2, allow_borders=True)
        lab, n = ndi.label(mk, structure=np.ones((3, 3), bool))
        size = np.bincount(lab.ravel(), minlength=n + 1)
        keep = size >= area
        keep[0] = False
        remap = np.zeros(n + 1, np.int32)
        remap[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
        markers = remap[lab]
        units = watershed(f, markers, connectivity=1).astype(np.int32)
        d = out / "s1" / f"h{h:g}_a{area}"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}.npz", units=units)
        key = dict(stem=stem, image_sha256=inputs["image"], component="s1_units", version=VERSION,
                   params=dict(h=h, min_marker_area=area, tau_step=tau, d_div=D_DIV, connectivity_watershed=1, marker_connectivity=8,
                               **({"tau_g": tau_g} if tau_g is not None else {})),
                   inputs=inputs, surface_npz_sha256=sha(sd / f"{stem}.npz"), code_sha256=sha(HERE),
                   env_lock_sha256=sha(CODEBASE / "edges" / "uv.lock"), n_units=int(units.max()), n_markers_raw=int(n),
                   n_markers_dropped=int(n - keep.sum()), units_npz_sha256=sha(d / f"{stem}.npz"))
        (d / f"{stem}.json").write_text(json.dumps(key, indent=1))
        res["units"][f"{h:g}"] = int(units.max())
    res["seconds"] = round(time.time() - t0, 2)
    return res


def main():
    J = json.loads(Path(sys.argv[1]).read_text())
    out = Path(J["out"])
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(J["workers"]) as ex:
        res = list(ex.map(one, J["jobs"], [out] * len(J["jobs"]), [J["h_grid"]] * len(J["jobs"]),
                          [J["min_marker_area"]] * len(J["jobs"]), [J.get("tau_g")] * len(J["jobs"])))
    Path(J["result"]).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(n=len(res), probe_eq=sum(r["probe_eq"] for r in res)), indent=1))


if __name__ == "__main__":
    main()
