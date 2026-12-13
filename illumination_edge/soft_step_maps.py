#!/usr/bin/env python3
"""Soft step + confidence run: the Phase 1b soft step maps (edges/soft_step.py, unchanged) at three logistic widths.
Runs in Phase 1b's edges env (skimage / scipy / tifffile: the owner's inherited exception, 2026-12-12), with every
skimage / scipy call on image data guarded (dtype and value range). No cv2 here.

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 ../codebase-cbase/edges/.venv/bin/python illumination_edge/soft_step_maps.py [--workers 8]
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
S6 = HERE / "outputs" / "cbase_p1" / "step6"
OUT = HERE / "outputs" / "soft_step_conf"
WIDTHS = (0.025, 0.05, 0.10)
COUNTS = {}


def _range_ok(x, y, cval=None):
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if cval is not None:
        lo, hi = min(lo, cval), max(hi, cval)
    tol = 1e-9 * max(1.0, abs(lo), abs(hi))
    return float(np.nanmin(y)) >= lo - tol and float(np.nanmax(y)) <= hi + tol


def install_guards():
    if COUNTS.get("_installed"):
        return
    COUNTS["_installed"] = 1
    import scipy.ndimage as ndi
    from edges import canny_edges as CE
    g0, mc0, sb0, be0, mf0 = CE.gaussian, ndi.map_coordinates, ndi.sobel, ndi.binary_erosion, ndi.maximum_filter1d

    def bump(k):
        COUNTS[k] = COUNTS.get(k, 0) + 1

    def gaussian(x, *a, **k):
        assert np.issubdtype(np.asarray(x).dtype, np.floating), "gaussian: non-float input"
        y = g0(x, *a, **k)
        assert np.issubdtype(y.dtype, np.floating) and _range_ok(x, y, k.get("cval", 0.0) if k.get("mode") == "constant" else None), "gaussian: dtype / range"
        bump("skimage.gaussian")
        return y

    def map_coordinates(x, coords, *a, **k):
        assert np.issubdtype(np.asarray(x).dtype, np.floating), "map_coordinates: non-float input"
        y = mc0(x, coords, *a, **k)
        assert k.get("order", 3) == 1 and np.issubdtype(y.dtype, np.floating) and _range_ok(x, y), "map_coordinates: order / dtype / range"
        bump("ndi.map_coordinates")
        return y

    def sobel(x, *a, **k):
        assert np.issubdtype(np.asarray(x).dtype, np.floating), "sobel: non-float input"
        y = sb0(x, *a, **k)
        assert np.issubdtype(y.dtype, np.floating) and ((not np.isfinite(x).all()) or np.isfinite(y).all()), "sobel: dtype / finiteness"
        bump("ndi.sobel")
        return y

    def binary_erosion(x, *a, **k):
        assert np.asarray(x).dtype == bool, "binary_erosion: non-bool input"
        y = be0(x, *a, **k)
        assert y.dtype == bool, "binary_erosion: dtype"
        bump("ndi.binary_erosion")
        return y

    def maximum_filter1d(x, *a, **k):
        assert np.issubdtype(np.asarray(x).dtype, np.floating), "maximum_filter1d: non-float input"
        y = mf0(x, *a, **k)
        assert np.issubdtype(y.dtype, np.floating) and _range_ok(x, y, k.get("cval", 0.0) if k.get("mode") == "constant" else None), "maximum_filter1d: dtype / range"
        bump("ndi.maximum_filter1d")
        return y
    CE.gaussian = gaussian
    ndi.map_coordinates, ndi.sobel, ndi.binary_erosion, ndi.maximum_filter1d = map_coordinates, sobel, binary_erosion, maximum_filter1d


def one(stem):
    install_guards()
    for k in [k for k in COUNTS if k != "_installed"]:
        del COUNTS[k]
    from edges import canny_edges as CE
    from edges import continuous_base as CB
    from edges import soft_step as SS
    img, _ = CE.load_tiff(S6 / "inputs" / "img" / f"{stem}.tif")
    assert img.dtype in (np.uint16, np.float32, np.float64), f"image dtype {img.dtype}"
    L, valid = CB.luma_log(img)
    ev = SS.evidence(L, valid)
    maps = {}
    for w in WIDTHS:
        SS.WIDTH = w
        maps[f"s_w{w}"] = SS.soft_maps(ev, 0.0)["s"]
    SS.WIDTH = 0.05
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maps" / f"{stem}.npz", **maps)
    raw = np.load(S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    s = maps["s_w0.05"]
    res = dict(n_raw=int(raw.sum()), n_raw_gt_half=int((s[raw] > 0.5).sum()), counts={k: v for k, v in COUNTS.items() if k != "_installed"})
    if stem == "taiwei_cui_075":
        masked = np.zeros_like(L)
        masked[valid] = L[valid]
        np.savez_compressed(OUT / "gauss_check.npz", masked=masked, sk=CE.gaussian(masked, sigma=2.0, **CE._GAUSS_KW))
    return stem, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stems = [j["stem"] for j in json.loads((S6 / "frozen_gates.json").read_text())["jobs"]]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(one, stems))
    tot = {}
    for r in res.values():
        for k, v in r["counts"].items():
            tot[k] = tot.get(k, 0) + v
    share = sum(r["n_raw_gt_half"] for r in res.values()) / sum(r["n_raw"] for r in res.values())
    (OUT / "maps_info.json").write_text(json.dumps(dict(per_image=res, guarded_calls=tot, raw_share_s_gt_half_w005=share), indent=1))
    print(f"{len(res)} images; guards passed on {tot}; raw-step share s > 0.5 at w 0.05 = {share:.3f} (Phase 1b: 0.92)")


if __name__ == "__main__":
    main()
