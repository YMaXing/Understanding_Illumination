"""Canny edge detection on linear raw TIFFs, in the stored pixel frame of the input.

Pipeline (see README.md for the rationale of every default):

    load_tiff(path)          -> (H, W) or (H, W, C) array exactly as stored, plus metadata
    preprocess(image, cfg)   -> float64 planes (P, H, W) and the validity mask (H, W)
    detect(image, cfg)       -> EdgeResult: coords (row, col), gradient magnitude and orientation

`detect` does no I/O. Nothing here resizes, crops, pads, rotates or transposes: every output
array is (H, W) of the input, and coords index it as image[row, col].
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.filters import gaussian

# Rec.709 / sRGB luma weights for *linear* RGB.
REC709 = np.array([0.2126, 0.7152, 0.0722])

CHANNELS = ("luma", "union")
DOMAINS = ("log", "linear")
THRESHOLD_MODES = ("quantile", "absolute")

# skimage.feature.canny's own smoothing settings; reproduced exactly in `smooth_and_gradient`.
_GAUSS_KW = dict(mode="constant", cval=0.0, preserve_range=False, truncate=4.0)


# --------------------------------------------------------------------------------------------
# Config and result
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CannyConfig:
    DETECTOR: ClassVar[str] = "canny"

    channels: str = "luma"            # luma | union
    domain: str = "log"               # log | linear
    eps_rel: float = 1e-3             # log domain: eps = eps_rel * p99(I)
    sat_frac: float = 0.98            # integer input: saturated if >= sat_frac * dtype max
    sat_value: float | None = None    # float input: saturated if >= sat_value (None: no check)
    sigma: float = 2.0
    threshold_mode: str = "quantile"  # quantile | absolute
    low: float = 0.8
    high: float = 0.9

    def __post_init__(self) -> None:
        if self.channels not in CHANNELS:
            raise ValueError(f"channels must be one of {CHANNELS}, got {self.channels!r}")
        if self.domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}, got {self.domain!r}")
        if self.threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}, got {self.threshold_mode!r}")
        if not self.eps_rel > 0:
            raise ValueError("eps_rel must be > 0")
        if not self.sat_frac > 0:
            raise ValueError("sat_frac must be > 0 (use a value > 1 to disable the integer check)")
        if not self.sigma > 0:
            raise ValueError("sigma must be > 0")
        if self.low > self.high:
            raise ValueError("low must be <= high")
        if self.threshold_mode == "quantile" and not (0.0 <= self.low <= 1.0 and 0.0 <= self.high <= 1.0):
            raise ValueError("quantile thresholds must lie in [0, 1]")
        if self.threshold_mode == "absolute" and self.low < 0:
            raise ValueError("absolute thresholds must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """All fields plus "detector", so configs of different detectors never compare equal."""
        return {"detector": self.DETECTOR, **asdict(self)}


@dataclass
class EdgeResult:
    """Edges of one image, in the input's stored pixel frame.

    coords:      int32 (N, 2), (row, col), sorted row-major; image[row, col] is an edge pixel.
    shape:       (H, W) of the input.
    magnitude:   float32 (N,), Sobel gradient magnitude of the smoothed preprocessed image
                 (units: see README, "Gradient scaling").
    orientation: float32 (N,), gradient direction atan2(g_row, g_col) in (-pi, pi]; 0 = intensity
                 increases toward +col (right), +pi/2 = increases toward +row (down).
    valid:       bool (H, W); False = unknown (saturated / non-finite), not "no edge".
    info:        per-image scalars (eps, thresholds actually used, counts).
    extra:       optional per-pixel arrays of length N, aligned with coords (e.g. the step
                 detector's `scale`, `step_contrast`); each is saved as its own npz array.
    """

    coords: np.ndarray
    shape: tuple[int, int]
    magnitude: np.ndarray
    orientation: np.ndarray
    valid: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def mask(self) -> np.ndarray:
        m = np.zeros(self.shape, dtype=bool)
        m[self.coords[:, 0], self.coords[:, 1]] = True
        return m

    @property
    def n_edges(self) -> int:
        return int(self.coords.shape[0])


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def load_tiff(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a TIFF with tifffile, in its stored frame. Returns (array (H, W) or (H, W, C), meta).

    The Orientation tag is never applied (it is reported in meta). Planar (C, H, W) storage is
    moved to (H, W, C), which is a reinterpretation of the storage layout, not a change of the
    pixel frame. Multi-page files and CFA (Bayer) data are refused.
    """
    path = Path(path)
    with tifffile.TiffFile(path) as tf:
        n_pages = len(tf.pages)
        if n_pages != 1:
            raise ValueError(f"multi-page TIFF ({n_pages} pages): not supported, see README")
        page = tf.pages[0]
        if int(page.photometric) == 32803:  # CFA
            raise ValueError("CFA (un-demosaiced Bayer) TIFF: not supported")
        arr = page.asarray()
        axes = page.axes
        orient_tag = page.tags.get(274)
        meta = {
            "n_pages": n_pages,
            "axes": axes,
            "photometric": page.photometric.name,
            "orientation_tag": int(orient_tag.value) if orient_tag is not None else None,
        }
    if arr.ndim == 3 and axes.startswith("S") and axes.endswith("YX"):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(f"unsupported array shape {arr.shape} (axes {axes!r}); expected (H, W) or (H, W, 3)")
    meta["dtype"] = str(arr.dtype)
    meta["channels"] = 1 if arr.ndim == 2 else int(arr.shape[2])
    return arr, meta


# --------------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------------


def validity_mask(image: np.ndarray, cfg: CannyConfig) -> np.ndarray:
    """(H, W) bool: False where any channel is non-finite or saturated."""
    img = image if image.ndim == 3 else image[..., None]
    if np.issubdtype(img.dtype, np.integer):
        sat = img >= cfg.sat_frac * float(np.iinfo(img.dtype).max)
        finite = np.ones(img.shape, dtype=bool)
    elif np.issubdtype(img.dtype, np.floating):
        finite = np.isfinite(img)
        if cfg.sat_value is None:
            sat = np.zeros(img.shape, dtype=bool)
        else:
            with np.errstate(invalid="ignore"):
                sat = img >= cfg.sat_value
    else:
        raise TypeError(f"unsupported dtype {img.dtype}")
    return (finite & ~sat).all(axis=-1)


def preprocess(image: np.ndarray, cfg: CannyConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Raw image -> (planes float64 (P, H, W), valid bool (H, W), info).

    P = 1 for luma (or single-channel input), C for union. In the log domain each plane is
    log(max(I, 0) + eps), eps = eps_rel * p99(I) with p99 taken over that plane's valid pixels.
    Invalid pixels keep whatever value they get (possibly NaN); they are masked out of Canny.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"expected (H, W) or (H, W, C), got {image.shape}")
    valid = validity_mask(image, cfg)
    x = image.astype(np.float64)
    if x.ndim == 2:
        planes = x[None]
    elif cfg.channels == "luma":
        if x.shape[2] != 3:
            raise ValueError("luma needs 3 channels")
        planes = np.tensordot(x, REC709, axes=([2], [0]))[None]
    else:
        planes = np.moveaxis(x, 2, 0)
    planes = np.ascontiguousarray(planes)

    eps_list: list[float | None] = []
    if cfg.domain == "log":
        out = np.empty_like(planes)
        for k, p in enumerate(planes):
            v = p[valid]
            v = v[np.isfinite(v)]
            p99 = float(np.percentile(v, 99)) if v.size else 0.0
            if not p99 > 0:
                # (near-)empty image: fall back to the full-scale value so log() stays finite.
                p99 = float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0
            eps = cfg.eps_rel * p99
            with np.errstate(invalid="ignore"):
                out[k] = np.log(np.maximum(p, 0.0) + eps)
            eps_list.append(eps)
        planes = out
    else:
        eps_list = [None] * planes.shape[0]
    return planes, valid, {"eps": eps_list, "n_planes": int(planes.shape[0])}


def smooth_and_gradient(plane: np.ndarray, valid: np.ndarray, sigma: float):
    """Exactly skimage.feature.canny's smoothing (mask-normalised Gaussian, mode='constant'),
    then Sobel. Returns (smoothed, g_row, g_col, magnitude, eroded_valid)."""
    mask_f = valid.astype(np.float64)
    masked = np.zeros_like(plane)
    masked[valid] = plane[valid]
    bleed = gaussian(mask_f, sigma=sigma, **_GAUSS_KW) + np.finfo(np.float64).eps
    smoothed = gaussian(masked, sigma=sigma, **_GAUSS_KW) / bleed
    eroded = ndi.binary_erosion(valid, ndi.generate_binary_structure(2, 2), border_value=0)
    g_col = ndi.sobel(smoothed, axis=1)
    g_row = ndi.sobel(smoothed, axis=0)
    mag = np.sqrt(g_row * g_row + g_col * g_col)
    return smoothed, g_row, g_col, mag, eroded


# --------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------


def _thresholds(mag: np.ndarray, eroded: np.ndarray, cfg: CannyConfig) -> tuple[float, float]:
    if cfg.threshold_mode == "absolute":
        return float(cfg.low), float(cfg.high)
    v = mag[eroded]
    if v.size == 0:
        return np.inf, np.inf
    lo, hi = np.percentile(v, [100.0 * cfg.low, 100.0 * cfg.high])
    return float(lo), float(hi)


def detect(image: np.ndarray, cfg: CannyConfig | None = None) -> EdgeResult:
    """Canny edges of a raw image (H, W) or (H, W, 3), any int/float dtype. No I/O."""
    cfg = cfg or CannyConfig()
    planes, valid, info = preprocess(image, cfg)
    H, W = valid.shape

    best_mag = np.full((H, W), -np.inf)
    best_ori = np.zeros((H, W))
    edge_any = np.zeros((H, W), dtype=bool)
    thr: list[list[float]] = []
    for p in planes:
        _, g_row, g_col, mag, eroded = smooth_and_gradient(p, valid, cfg.sigma)
        lo, hi = _thresholds(mag, eroded, cfg)
        thr.append([lo, hi])
        if not np.isfinite(hi):
            continue
        # p is float64, so skimage's dtype-max division of absolute thresholds is a no-op.
        e = canny(p, sigma=cfg.sigma, low_threshold=lo, high_threshold=hi, mask=valid)
        # union: keep the gradient of the strongest channel that detected the pixel
        take = e & (mag > best_mag)
        best_mag[take] = mag[take]
        best_ori[take] = np.arctan2(g_row[take], g_col[take])
        edge_any |= e

    coords = np.argwhere(edge_any).astype(np.int32)  # row-major order
    r, c = coords[:, 0], coords[:, 1]
    info.update(
        thresholds=thr,
        n_invalid=int((~valid).sum()),
        n_edges=int(coords.shape[0]),
        edge_fraction=float(coords.shape[0]) / float(H * W),
    )
    return EdgeResult(
        coords=coords,
        shape=(int(H), int(W)),
        magnitude=best_mag[r, c].astype(np.float32),
        orientation=best_ori[r, c].astype(np.float32),
        valid=valid,
        info=info,
    )


def config_json(cfg: CannyConfig) -> str:
    return json.dumps(cfg.to_dict(), sort_keys=True)
