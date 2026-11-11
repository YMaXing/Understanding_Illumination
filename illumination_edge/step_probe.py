#!/usr/bin/env python3
"""Step-detector probe (runs in the ../edges environment; descriptive, the detector is unchanged).

    env -u PYTHONPATH uv run --project edges python illumination_edge/step_probe.py --out DIR IMAGE.tif [...]

For every image, the ../edges step detector's own per-scale quantities at its defaults (StepConfig()):
  L        preprocessed log luma (canny_edges.preprocess), valid mask
  per sigma in (2, 4, 8, 16):
    canny  skimage Canny edges at the detector's absolute thresholds k ln(r_lo), k ln(r_hi)
    mag    Sobel magnitude of the mask-normalised Gaussian (the detector's smooth_and_gradient)
    ori    gradient orientation atan2(g_row, g_col)
    test   the two-sided step test |Sa(p + d n) - Sa(p - d n)| evaluated at EVERY pixel with its own gradient
           normal n (the detector evaluates it only on Canny pixels), a = max(sigma, 4), d = 3 a
  kept     the detector's output, rebuilt from the per-scale accepted pixels with its fine-to-coarse fill-in
Writes DIR/<stem>_step.npz (float16 maps, packed masks). `kept` must equal the saved raw step mask bit for bit
(checked by walkthrough.py).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edges.canny_edges import load_tiff, preprocess, smooth_and_gradient  # noqa: E402
from edges.step_edges import StepConfig, _accept, k_asymptotic  # noqa: E402


def probe(path, out):
    cfg = StepConfig()
    image, _ = load_tiff(path)
    planes, valid, _ = preprocess(image, cfg)
    L = planes[0]
    H, W = L.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    res = dict(L=L.astype(np.float32), valid=np.packbits(valid.ravel()), shape=np.array([H, W]),
               sigmas=np.array(cfg.sigmas), r_lo=cfg.r_lo, r_hi=cfg.r_hi, r_step=cfg.r_step)
    kept = np.zeros((H, W), bool)
    for s in cfg.sigmas:
        A = _accept(L, valid, s, cfg, cfg.r_step, signed=False)
        from skimage.feature import canny
        k = k_asymptotic(s)
        E = canny(L, sigma=s, low_threshold=k * np.log(cfg.r_lo), high_threshold=k * np.log(cfg.r_hi), mask=valid)
        S, gr, gc, mag, _ = smooth_and_gradient(L, valid, s)
        n = np.hypot(gr, gc) + 1e-12
        nr, nc = gr / n, gc / n
        a = max(s, cfg.a_min)
        d = cfg.d_mult * a
        Sa = S if a == s else smooth_and_gradient(L, valid, a)[0]
        P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
        Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
        acc = A.mask((H, W))
        sel = acc.copy()
        if kept.any():
            sel &= ndi.distance_transform_edt(~kept) > s
        kept |= sel
        tag = f"{s:g}"
        res[f"canny_{tag}"] = np.packbits(E.ravel())
        res[f"acc_{tag}"] = np.packbits(acc.ravel())
        res[f"mag_{tag}"] = mag.astype(np.float16)
        res[f"ori_{tag}"] = np.arctan2(gr, gc).astype(np.float16)
        res[f"test_{tag}"] = np.abs(P - Q).astype(np.float16)
        res[f"Sa_{tag}"] = Sa.astype(np.float16)
        res[f"k_{tag}"] = k
    res["kept"] = np.packbits(kept.ravel())
    np.savez_compressed(Path(out) / f"{Path(path).stem}_step.npz", **res)
    return Path(path).stem, int(kept.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as ex:
        for stem, n in ex.map(probe, args.images, [args.out] * len(args.images)):
            print(stem, n, flush=True)


if __name__ == "__main__":
    main()
