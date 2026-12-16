#!/usr/bin/env python3
"""Rescaled previews of pixel-wise ISD maps (visualization only).

ISD maps are unit vectors (stored x65535 as float32 TIFFs), so viewers clip them
to white, and even /65535 they are near-uniform (~0.6, 0.6, 0.5). The preview
stretches each channel to its own [min, max] within the image, so colors show
*relative* spatial variation in that image only: not the ISD's true hue, and not
comparable across images. The printed per-channel range and angular spread give
the actual scale.

Library:
    write_preview(isd_rgb, out_png) -> stats str
    isd_preview(isd_rgb) -> (uint8 BGR image, stats str)

CLI:
    python isd_viz.py PATH [PATH ...] [-o OUT_DIR]
    PATH: an ISD file -- *.tif/*.tiff (read with cv2, R,G,B array order),
          *.npy, or *.npz with key 'isd_map' (as written by lcp2d_shared.py) --
          or a folder, scanned for *_isd.tif[f], *_isd.npy, *_lcp.npz.
    Writes <base>_isd_preview.png next to each input, or into OUT_DIR.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

DIR_PATTERNS = ("*_isd.tif", "*_isd.tiff", "*_isd.npy", "*_lcp.npz")


def load_isd(path):
    """HxWx3 float64 ISD in R,G,B component order (any scale, NaN allowed)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        # cv2 write/read round-trips the array as R,G,B; tifffile would reverse it.
        isd = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if isd is None:
            raise IOError(f"Could not read {path}")
    elif suffix == ".npy":
        isd = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as z:
            if "isd_map" not in z.files:
                raise KeyError(f"{path} has no 'isd_map' array (keys: {z.files})")
            isd = z["isd_map"]
    else:
        raise ValueError(f"Unsupported ISD file type: {path}")
    isd = np.asarray(isd, dtype=np.float64)
    if isd.ndim != 3 or isd.shape[2] != 3:
        raise ValueError(f"{path}: expected HxWx3 ISD map, got {isd.shape}")
    return isd


def isd_preview(isd):
    """Per-channel min-max stretch of the unit ISD. Invalid (NaN/zero) pixels are black."""
    isd = np.asarray(isd, dtype=np.float64)
    norms = np.linalg.norm(isd, axis=2)
    valid = np.isfinite(norms) & (norms > 0)
    if not valid.any():
        raise ValueError("ISD map has no valid (finite, non-zero) pixels")

    v = isd[valid] / norms[valid, None]
    lo, hi = v.min(axis=0), v.max(axis=0)
    out = np.zeros(isd.shape, dtype=np.float64)
    out[valid] = (v - lo) / np.maximum(hi - lo, 1e-12)

    mean = v.mean(axis=0)
    mean /= np.linalg.norm(mean)
    dev = np.degrees(np.arccos(np.clip(v @ mean, -1.0, 1.0)))
    ranges = "  ".join(f"{c} [{a:.3f}, {b:.3f}]" for c, a, b in zip("RGB", lo, hi))
    stats = (f"unit ISD {ranges} | deviation from mean: "
             f"median {np.median(dev):.2f} deg, max {dev.max():.2f} deg")

    img = (out * 255.0 + 0.5).astype(np.uint8)[..., ::-1]  # R,G,B -> BGR for cv2
    return img, stats


def write_preview(isd, out_png):
    img, stats = isd_preview(isd)
    if not cv2.imwrite(str(out_png), img):
        raise IOError(f"Could not write {out_png}")
    return stats


def preview_name(path):
    stem = Path(path).stem
    for tail in ("_isd", "_lcp"):
        if stem.endswith(tail):
            stem = stem[: -len(tail)]
            break
    return f"{stem}_isd_preview.png"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("-o", "--output-dir", type=Path)
    args = ap.parse_args()

    files = []
    for p in args.paths:
        if p.is_dir():
            files += sorted(f for pat in DIR_PATTERNS for f in p.glob(pat))
        else:
            files.append(p)
    if not files:
        sys.exit("No ISD maps found")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        out = (args.output_dir or f.parent) / preview_name(f)
        print(f"{f.name} -> {out.name}: {write_preview(load_isd(f), out)}")


if __name__ == "__main__":
    main()
