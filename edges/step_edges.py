"""Multi-scale step-edge detector (`--detector step`), ported from prototype_ref/stepdet{,3}.py.

Preprocessing is canny_edges.preprocess, unchanged (luma, log domain, eps = eps_rel * p99,
validity mask). Then, for each sigma in `sigmas` (fine to coarse):

  1. skimage Canny on L with mask=valid and absolute thresholds k*ln(r_lo), k*ln(r_hi),
     k = 8 / (sigma sqrt(2 pi)): the asymptotic Sobel peak of a unit log step (README).
  2. Step test: n = edge normal from Sobel of the mask-normalised Gaussian at sigma; a = max(sigma,
     a_min), d = d_mult * a; Sa = mask-normalised Gaussian at a; keep p iff
     |Sa(p + d n) - Sa(p - d n)| >= ln(r_step) (bilinear, mode='nearest'). Rejects lines and
     zero-mean texture, whose two far sides are at the same level.
  3. Fine-to-coarse fill-in: at every scale after the first a pixel is kept only if it is > sigma
     from all pixels kept so far, so each edge is reported once, at its finest scale.

`persistence=True` is the prototype's v3: the step test is signed (Sa(p + d n) - Sa(p - d n), n
pointing dark -> bright), an edge at sigma also needs an accepted edge at the next coarser scale
within max(3, sigma / 2) px, and the coarsest scale uses r_step_top instead of r_step.

Everything is in the input's stored frame; `detect_step` does no I/O.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny

from .canny_edges import CHANNELS, DOMAINS, CannyConfig, EdgeResult, preprocess, smooth_and_gradient

DETECTORS = ("canny", "step")


@dataclass(frozen=True)
class StepConfig:
    DETECTOR: ClassVar[str] = "step"

    # preprocessing: the same fields (and meaning) as CannyConfig
    channels: str = "luma"
    domain: str = "log"
    eps_rel: float = 1e-3
    sat_frac: float = 0.98
    sat_value: float | None = None
    # step detector
    sigmas: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
    r_hi: float = 1.5          # Canny high threshold, as an illumination ratio
    r_lo: float = 1.25         # Canny low threshold, as an illumination ratio
    r_step: float = 1.4        # minimum two-sided step ratio
    persistence: bool = False  # prototype v3
    r_step_top: float = 1.6    # v3 only: r_step at the coarsest scale
    d_mult: float = 3.0        # step test: d = d_mult * a
    a_min: float = 4.0         # step test: a = max(sigma, a_min)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigmas", tuple(float(s) for s in self.sigmas))
        if self.channels not in CHANNELS:
            raise ValueError(f"channels must be one of {CHANNELS}, got {self.channels!r}")
        if self.channels != "luma":
            raise ValueError("the step detector supports --channels luma only (it was validated on luma)")
        if self.domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}, got {self.domain!r}")
        if self.domain != "log":
            raise ValueError("the step detector needs --domain log: its thresholds are log illumination ratios")
        if not self.eps_rel > 0:
            raise ValueError("eps_rel must be > 0")
        if not self.sat_frac > 0:
            raise ValueError("sat_frac must be > 0")
        s = self.sigmas
        if not s or any(x <= 0 for x in s) or list(s) != sorted(set(s)):
            raise ValueError(f"sigmas must be positive, unique and ascending, got {s}")
        if not (1.0 <= self.r_lo <= self.r_hi):
            raise ValueError("need 1 <= r_lo <= r_hi")
        if self.r_step < 1.0 or self.r_step_top < 1.0:
            raise ValueError("r_step and r_step_top must be >= 1")
        if self.d_mult <= 0 or self.a_min <= 0:
            raise ValueError("d_mult and a_min must be > 0")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sigmas"] = list(self.sigmas)
        return {"detector": self.DETECTOR, **d}


def config_from_dict(d: dict[str, Any]) -> CannyConfig | StepConfig:
    """Inverse of to_dict(). A dict without "detector" (run folders written before the step
    detector existed) is a Canny config."""
    d = dict(d)
    det = d.pop("detector", "canny")
    if det == "canny":
        return CannyConfig(**d)
    if det == "step":
        return StepConfig(**d)
    raise ValueError(f"unknown detector {det!r}; expected one of {DETECTORS}")


def normalise_config_dict(d: dict[str, Any] | None) -> dict[str, Any] | None:
    """Old configs have no "detector" key: they are Canny."""
    if d is None:
        return None
    return {"detector": "canny", **d} if "detector" not in d else dict(d)


def detect_any(image: np.ndarray, cfg: CannyConfig | StepConfig) -> EdgeResult:
    if isinstance(cfg, StepConfig):
        return detect_step(image, cfg)
    from .canny_edges import detect

    return detect(image, cfg)


# --------------------------------------------------------------------------------------------
# Per-scale acceptance
# --------------------------------------------------------------------------------------------


def k_asymptotic(sigma: float) -> float:
    """Sobel peak per unit log step for sigma >> 1 (the prototype's k, used as written)."""
    return 8.0 / (sigma * np.sqrt(2.0 * np.pi))


@dataclass
class _Scale:
    sigma: float
    rr: np.ndarray        # accepted pixels (after the step test)
    cc: np.ndarray
    contrast: np.ndarray  # step contrast at those pixels, log units
    mag: np.ndarray       # Sobel magnitude at sigma
    ori: np.ndarray       # atan2(g_row, g_col) at sigma
    n_canny: int
    thresholds: tuple[float, float]
    r_step: float

    def mask(self, shape) -> np.ndarray:
        m = np.zeros(shape, bool)
        m[self.rr, self.cc] = True
        return m


def _accept(L: np.ndarray, valid: np.ndarray, s: float, cfg: StepConfig, r_step: float, signed: bool) -> _Scale:
    k = k_asymptotic(s)
    lo, hi = k * np.log(cfg.r_lo), k * np.log(cfg.r_hi)
    E = canny(L, sigma=s, low_threshold=lo, high_threshold=hi, mask=valid)
    S, g_row, g_col, mag, _ = smooth_and_gradient(L, valid, s)
    rr, cc = np.nonzero(E)
    gr, gc = g_row[rr, cc], g_col[rr, cc]
    n = np.hypot(gr, gc) + 1e-12
    nr, nc = gr / n, gc / n
    a = max(s, cfg.a_min)
    d = cfg.d_mult * a
    Sa = S if a == s else smooth_and_gradient(L, valid, a)[0]
    P = ndi.map_coordinates(Sa, [rr + d * nr, cc + d * nc], order=1, mode="nearest")
    Q = ndi.map_coordinates(Sa, [rr - d * nr, cc - d * nc], order=1, mode="nearest")
    dc = P - Q if signed else np.abs(P - Q)
    ok = dc >= np.log(r_step)
    rr, cc = rr[ok], cc[ok]
    return _Scale(sigma=s, rr=rr, cc=cc, contrast=dc[ok], mag=mag[rr, cc],
                  ori=np.arctan2(g_row[rr, cc], g_col[rr, cc]), n_canny=int(E.sum()),
                  thresholds=(float(lo), float(hi)), r_step=float(r_step))


# --------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------


def detect_step(image: np.ndarray, cfg: StepConfig | None = None) -> EdgeResult:
    """Step edges of a raw image (H, W) or (H, W, 3). No I/O.

    Returns the usual EdgeResult (magnitude / orientation taken at each pixel's selected scale)
    with extra = {"scale": sigma that selected the pixel, "step_contrast": log units}.
    """
    cfg = cfg or StepConfig()
    planes, valid, info = preprocess(image, cfg)
    L = planes[0]
    H, W = L.shape
    sig = cfg.sigmas
    last = len(sig) - 1

    if cfg.persistence:
        acc = [_accept(L, valid, s, cfg, cfg.r_step_top if i == last else cfg.r_step, signed=True)
               for i, s in enumerate(sig)]
    else:
        acc = [_accept(L, valid, s, cfg, cfg.r_step, signed=False) for s in sig]

    kept = np.zeros((H, W), bool)
    scale = np.zeros((H, W), np.float32)
    contrast = np.zeros((H, W), np.float32)
    mag = np.zeros((H, W), np.float32)
    ori = np.zeros((H, W), np.float32)
    per_scale = []
    for i, (s, A) in enumerate(zip(sig, acc)):
        sel = np.ones(A.rr.shape, bool)
        n_after_persist = None
        if cfg.persistence and i < last:
            # (stepdet3: the distance transform is taken even when the coarser mask is empty)
            near = ndi.distance_transform_edt(~acc[i + 1].mask((H, W))) <= max(3.0, s / 2)
            sel &= near[A.rr, A.cc]
            n_after_persist = int(sel.sum())
        if kept.any():  # fine -> coarse fill-in
            far = ndi.distance_transform_edt(~kept) > s
            sel &= far[A.rr, A.cc]
        rr, cc = A.rr[sel], A.cc[sel]
        kept[rr, cc] = True
        scale[rr, cc] = s
        contrast[rr, cc] = A.contrast[sel]
        mag[rr, cc] = A.mag[sel]
        ori[rr, cc] = A.ori[sel]
        per_scale.append({"sigma": s, "low": A.thresholds[0], "high": A.thresholds[1], "r_step": A.r_step,
                          "n_canny": A.n_canny, "n_step_ok": int(A.rr.size),
                          "n_after_persistence": n_after_persist, "n_kept": int(rr.size),
                          "persistence_radius": max(3.0, s / 2) if cfg.persistence and i < last else None})

    coords = np.argwhere(kept).astype(np.int32)  # row-major
    r, c = coords[:, 0], coords[:, 1]
    info.update(
        thresholds=[[p["low"], p["high"]] for p in per_scale],
        per_scale=per_scale,
        n_invalid=int((~valid).sum()),
        n_edges=int(coords.shape[0]),
        edge_fraction=float(coords.shape[0]) / float(H * W),
    )
    return EdgeResult(
        coords=coords,
        shape=(int(H), int(W)),
        magnitude=mag[r, c],
        orientation=ori[r, c],
        valid=valid,
        info=info,
        extra={"scale": scale[r, c], "step_contrast": contrast[r, c]},
    )
