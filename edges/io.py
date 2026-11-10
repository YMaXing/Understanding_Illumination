"""Edge-map I/O. The subtraction step imports these.

On disk, per image `<stem>`:
    <stem>.npz        coords int32 (N, 2) (row, col) row-major; shape (H, W); magnitude, orientation
                      float32 (N,); valid = np.packbits(valid_mask.ravel()); meta = JSON string
    <stem>_edges.png  uint8 (H, W), 0 / 255

    from edges.io import load_edges
    coords, mask, extras = load_edges("out/sub/<stem>.npz")
    # mask[r, c] is True at an edge; extras["valid"][r, c] False means unknown (not "no edge")
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

NPZ_KEYS = ("coords", "shape", "magnitude", "orientation", "valid", "meta")


def mask_to_coords(mask: np.ndarray) -> np.ndarray:
    """(H, W) bool -> int32 (N, 2) (row, col), sorted row-major."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got {mask.shape}")
    return np.argwhere(mask.astype(bool, copy=False)).astype(np.int32)


def coords_to_mask(coords: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """int (N, 2) (row, col) -> (H, W) bool. Out-of-range coords raise."""
    coords = np.asarray(coords)
    H, W = (int(s) for s in shape)
    m = np.zeros((H, W), dtype=bool)
    if coords.size == 0:
        return m
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must be (N, 2), got {coords.shape}")
    r, c = coords[:, 0], coords[:, 1]
    if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W:
        raise ValueError(f"coords out of range for shape {(H, W)}")
    m[r, c] = True
    return m


def detectable_mask(valid: np.ndarray) -> np.ndarray:
    """Where Canny could have reported an edge: `valid` eroded by a 3x3 square, image border off.

    skimage's canny never fires on the outermost row/column or next to an invalid pixel, so the
    complement of this mask is "unknown" for subtraction purposes, like ~valid.
    """
    from scipy import ndimage as ndi

    return ndi.binary_erosion(np.asarray(valid, bool), np.ones((3, 3), bool), border_value=0)


def pack_mask(mask: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(mask, dtype=bool).ravel())


def unpack_mask(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    H, W = (int(s) for s in shape)
    return np.unpackbits(packed, count=H * W).astype(bool).reshape(H, W)


def _atomic_write(path: Path, write) -> None:
    """write(fileobj) into a temp file next to `path`, then rename over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_png(path: Path, img: np.ndarray) -> None:
    import imageio.v3 as iio

    _atomic_write(Path(path), lambda f: f.write(iio.imwrite("<bytes>", img, extension=".png")))


def output_paths(out_dir: str | Path, stem: str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    return {
        "npz": out_dir / f"{stem}.npz",
        "png": out_dir / f"{stem}_edges.png",
        "preview": out_dir / f"{stem}_preview.png",
    }


def save_edges(result, out_dir: str | Path, stem: str, meta: dict[str, Any] | None = None) -> dict[str, Path]:
    """Write <stem>.npz and <stem>_edges.png for an `EdgeResult` (atomic: no partial files)."""
    paths = output_paths(out_dir, stem)
    H, W = result.shape
    if result.valid.shape != (H, W):
        raise ValueError("valid mask shape does not match result.shape")
    n = int(np.asarray(result.coords).reshape(-1, 2).shape[0])
    extra = getattr(result, "extra", None) or {}
    for k, v in extra.items():
        if k in NPZ_KEYS:
            raise ValueError(f"extra array name {k!r} collides with a core npz key")
        if np.asarray(v).shape != (n,):
            raise ValueError(f"extra array {k!r} has shape {np.asarray(v).shape}, expected ({n},)")
    arrays = {
        "coords": np.asarray(result.coords, dtype=np.int32).reshape(-1, 2),
        "shape": np.array([H, W], dtype=np.int64),
        "magnitude": np.asarray(result.magnitude, dtype=np.float32),
        "orientation": np.asarray(result.orientation, dtype=np.float32),
        "valid": pack_mask(result.valid),
        "meta": np.array(json.dumps({**result.info, **(meta or {})}, sort_keys=True, default=str)),
        **{k: np.asarray(v) for k, v in extra.items()},
    }
    _atomic_write(paths["npz"], lambda f: np.savez_compressed(f, **arrays))
    mask_u8 = coords_to_mask(arrays["coords"], (H, W)).astype(np.uint8) * 255
    write_png(paths["png"], mask_u8)
    return paths


def load_edges(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load <stem>.npz -> (coords int32 (N, 2) (row, col), mask bool (H, W), extras).

    extras: shape (H, W) tuple, magnitude (N,), orientation (N,) (radians, atan2(g_row, g_col)),
    valid bool (H, W) (False = unknown), meta dict (config, eps, thresholds, source, ...), plus
    every npz array beyond NPZ_KEYS under its own name (step detector: `scale`, `step_contrast`,
    both (N,) aligned with coords). Files written before those arrays existed load unchanged.
    `path` may also be given without the .npz suffix.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    with np.load(path, allow_pickle=False) as z:
        coords = z["coords"].astype(np.int32, copy=False)
        shape = tuple(int(s) for s in z["shape"])
        extras = {
            "shape": shape,
            "magnitude": z["magnitude"],
            "orientation": z["orientation"],
            "valid": unpack_mask(z["valid"], shape),
            "meta": json.loads(str(z["meta"])) if "meta" in z.files else {},
        }
        for k in z.files:
            if k not in NPZ_KEYS:
                extras[k] = z[k]
    return coords, coords_to_mask(coords, shape), extras
