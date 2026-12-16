#!/usr/bin/env python3
"""Generate ISD maps by spatially interpolating original annotations.

For each image listed in an images CSV (its 'filename' column), this script
gathers that image's original annotations from a source cluster-labels CSV
(e.g. cluster_label_ndiff_train_val.csv) -- each a pixel location
(click_row, click_col) with a normalized log RGB difference (ndiff_logR/G/B) --
and spatially interpolates them over the full image grid to produce a dense ISD
map, similar to the maps in the isd_maps folder.

The three ISD channels are interpolated independently, then every pixel is
L2-normalized to a unit direction and scaled (default 65535) to match the range
of the reference ISD maps.  Output is a 32-bit 3-channel float TIFF named
<image_basename>_isd.tiff.

Interpolation methods:
  linear  - Delaunay linear inside the convex hull, nearest-neighbor fill
            outside (default).
  nearest - Voronoi nearest neighbor everywhere.
  cubic   - Clough-Tocher C1 inside the hull, nearest-neighbor fill outside.
  rbf     - Thin-plate-spline RBF, globally defined (extrapolates, no fill).

Image dimensions are taken from a size-reference directory (default: seg maps,
suffix '_seg.png').

--preview also writes <image_basename>_isd_preview.png, a per-channel-stretched
visualization of the unit ISD map (see isd_viz.py; expects isd_viz.py next to
this script).  The pipeline never reads it.
"""

import argparse
import csv
import os
import sys
from collections import OrderedDict

import cv2
import numpy as np
from scipy.interpolate import (LinearNDInterpolator, NearestNDInterpolator,
                               CloughTocher2DInterpolator, RBFInterpolator)
from scipy.spatial import QhullError


NDIFF_COLS = ["ndiff_logR", "ndiff_logG", "ndiff_logB"]


def load_points_by_image(source_csv):
    """Map filename -> (points Nx2 [row,col], values Nx3 ndiff)."""
    rows_by_img = OrderedDict()
    with open(source_csv, newline="") as f:
        reader = csv.DictReader(f)
        needed = ["filename", "click_row", "click_col"] + NDIFF_COLS
        missing = [c for c in needed if c not in (reader.fieldnames or [])]
        if missing:
            print(f"ERROR: '{source_csv}' is missing columns: {missing}",
                  file=sys.stderr)
            sys.exit(1)
        for row in reader:
            rows_by_img.setdefault(row["filename"], []).append(row)

    out = {}
    for name, rows in rows_by_img.items():
        pts = np.array([[float(r["click_row"]), float(r["click_col"])]
                        for r in rows], dtype=np.float64)
        vals = np.array([[float(r[c]) for c in NDIFF_COLS] for r in rows],
                        dtype=np.float64)
        out[name] = (pts, vals)
    return out


def image_list(images_csv):
    """Ordered unique filenames from an images CSV's 'filename' column."""
    names = OrderedDict()
    with open(images_csv, newline="") as f:
        reader = csv.DictReader(f)
        if "filename" not in (reader.fieldnames or []):
            print(f"ERROR: '{images_csv}' has no 'filename' column",
                  file=sys.stderr)
            sys.exit(1)
        for row in reader:
            names[row["filename"]] = True
    return list(names)


def interpolate(points, values, grid_pts, method):
    """Interpolate values (Nx3) at grid_pts (Mx2); returns Mx3.

    Triangulation methods fall back to nearest-neighbor for query points
    outside the convex hull (and for degenerate point sets).
    """
    nearest = NearestNDInterpolator(points, values)

    if method == "nearest" or len(points) < 3:
        return nearest(grid_pts)

    if method == "rbf":
        # Global smooth interpolation; defined everywhere (extrapolates).
        return RBFInterpolator(points, values, kernel="thin_plate_spline")(grid_pts)

    try:
        if method == "cubic":
            interp = CloughTocher2DInterpolator(points, values)
        else:  # linear
            interp = LinearNDInterpolator(points, values)
    except QhullError:
        # Collinear / degenerate points -> nearest everywhere.
        return nearest(grid_pts)

    out = interp(grid_pts)
    nan_mask = np.isnan(out[:, 0])
    if nan_mask.any():
        out[nan_mask] = nearest(grid_pts[nan_mask])
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Generate ISD maps by interpolating original annotations.")
    parser.add_argument("source_csv",
                        help="Original annotations CSV (filename, click_row, "
                             "click_col, ndiff_logR/G/B)")
    parser.add_argument("images_csv",
                        help="CSV whose 'filename' column lists images to build")
    parser.add_argument("size_dir",
                        help="Directory of size-reference images")
    parser.add_argument("output_dir", help="Directory to write *_isd.tiff maps")
    parser.add_argument("--method", default="linear",
                        choices=["linear", "nearest", "cubic", "rbf"],
                        help="Interpolation method (default: linear)")
    parser.add_argument("--size-suffix", default="_seg.png",
                        help="Suffix of size-reference files (default: _seg.png)")
    parser.add_argument("--scale", type=float, default=65535.0,
                        help="Magnitude to scale unit ISDs to (default: 65535)")
    parser.add_argument("--preview", action="store_true",
                        help="Also write a rescaled <base>_isd_preview.png")
    args = parser.parse_args()

    if args.preview:
        from isd_viz import write_preview

    os.makedirs(args.output_dir, exist_ok=True)

    points_by_image = load_points_by_image(args.source_csv)
    images = image_list(args.images_csv)

    written = 0
    skipped_no_points = 0
    skipped_no_size = 0

    for name in images:
        base = os.path.splitext(os.path.basename(name))[0]

        if name not in points_by_image:
            print(f"WARNING: no original annotations for '{name}', skipping",
                  file=sys.stderr)
            skipped_no_points += 1
            continue
        points, values = points_by_image[name]

        size_path = os.path.join(args.size_dir, base + args.size_suffix)
        ref = cv2.imread(size_path, cv2.IMREAD_UNCHANGED)
        if ref is None:
            print(f"WARNING: could not read size reference '{size_path}', "
                  f"skipping", file=sys.stderr)
            skipped_no_size += 1
            continue
        h, w = ref.shape[:2]

        grid_r, grid_c = np.mgrid[0:h, 0:w]
        grid_pts = np.column_stack([grid_r.ravel(), grid_c.ravel()])

        interp = interpolate(points, values, grid_pts, args.method)
        interp = interp.reshape(h, w, 3)

        # Normalize each pixel to a unit ISD direction, then scale.
        norms = np.linalg.norm(interp, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        unit = interp / norms
        out_map = (unit * args.scale).astype(np.float32)

        out_path = os.path.join(args.output_dir, base + "_isd.tiff")
        # OpenCV defaults to lossy LogLuv compression for float TIFFs; force an
        # explicit (lossless) compression so the float values are preserved.
        cv2.imwrite(out_path, out_map,
                    [cv2.IMWRITE_TIFF_COMPRESSION, 1])  # 1 = COMPRESSION_NONE
        if args.preview:
            stats = write_preview(
                unit, os.path.join(args.output_dir, base + "_isd_preview.png"))
            print(f"{base}: {stats}")
        written += 1

    print(f"Wrote {written} ISD map(s) to '{args.output_dir}' "
          f"(method={args.method})")
    if skipped_no_points:
        print(f"  skipped {skipped_no_points} image(s) with no original "
              f"annotations")
    if skipped_no_size:
        print(f"  skipped {skipped_no_size} image(s) with no size reference")


if __name__ == "__main__":
    main()
