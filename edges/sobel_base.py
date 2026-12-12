"""Continuous Sobel base edge detector (Prof. Maxwell): 7x7 / 9x9 OpenCV Sobel on the per-channel log image, no
thresholds, no hysteresis, no non-max suppression, no step test. METRICS.md "Sobel base detector".

OpenCV and numpy only. Nothing here may use Pillow, scikit-image, imageio or tifffile on image data (Pillow converts
float / 16-bit to 8-bit; a silent format change would corrupt every number downstream).

Pipeline per image and kernel size k (k in {7, 9} are the candidates, k = 3 is a reference only):

  load      cv2.imread(IMREAD_UNCHANGED) -> uint16 BGR -> cv2.cvtColor(BGR2RGB): linear RGB, black level 0 (the stored
            TIFFs are already black-subtracted and white-balanced; illumination_edge/common.load_rgb gives the same array)
  log       log I = log(max(I, 1)) per channel (illumination_edge/common.log_rgb, the pipeline's log), cast to float32
  ISD       the stored <stem>_isd.tiff read with cv2 IMREAD_UNCHANGED (R, G, B order as stored: no channel swap), L2-
            normalised per pixel and oriented to a positive component sum (edge_pipeline.adapters.isd_field)
  gradient  Gx_c, Gy_c = cv2.sepFilter2D(log I_c, CV_32F, getDerivKernels(dx, dy, k, normalize=True, CV_32F),
            BORDER_REFLECT_101), per channel c. normalize=True gives gain 1 on a unit ramp for every k, so gradients are
            in log units per pixel and comparable across k.
  colour    J = [Gx Gy] (3 x 2 per pixel). M = J^T J = [[a, b], [b, c]]. lambda_max = (a + c) / 2 + hypot((a - c) / 2, b);
  change    lambda_min = det M / lambda_max with det M = |Gx x Gy|^2 (Lagrange identity: exact and >= 0).
            e = (cos t, sin t), t = atan2(2b, a - c) / 2 (top eigenvector; x = column, y = row, radians, (-pi/2, pi/2]).
            v = J e (3-vector, sign irrelevant); |v| = sqrt(lambda_max).
  ISD       d_par = |v . n|, d_perp = ||v - (v . n) n||, cos = d_par / ||v||, n = the unit ISD at the pixel (renormalised
  alignment in float64). Stored as computed: no threshold, no mask. cos is NaN only where ||v|| == 0 exactly (0 / 0).

Cache (per image, per k): <root>/k<k>/<stem>.npz with float32 vmag (H, W), v (H, W, 3), cos, dperp, dpar, e_angle,
lam_min, and a <stem>.json sidecar (version, k, OpenCV / numpy versions, input SHA-256s, npz SHA-256), the export_fields
convention edge_pipeline's adapters read.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

VERSION = "1.0"
KS = (3, 7, 9)                 # 7 and 9: candidates; 3: reference only
CANDIDATES = (7, 9)
BORDER = cv2.BORDER_REFLECT_101
FIELDS = ("vmag", "v", "cos", "dperp", "dpar", "e_angle", "lam_min")
UNITS = dict(vmag="log units / px", v="log units / px (3-vector, R, G, B)", cos="1 (d_par / |v|; NaN where |v| == 0)",
             dperp="log units / px", dpar="log units / px", e_angle="rad, atan2(e_row, e_col), (-pi/2, pi/2]",
             lam_min="(log units / px)^2")


# ---------------------------------------------------------------- I/O (OpenCV only)
def load_rgb(path) -> np.ndarray:
    """uint16 linear RGB (H, W, 3), explicit cv2 BGR -> RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint16:
        raise ValueError(f"{path}: need a 3-channel uint16 TIFF, got {img.dtype} {img.shape}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def log_image(img: np.ndarray) -> np.ndarray:
    """The pipeline's log I = log(max(I, 1)) (common.log_rgb, float64), cast to float32."""
    return np.log(np.maximum(np.asarray(img).astype(np.float64), 1.0)).astype(np.float32)


def isd_unit(isd_raw: np.ndarray) -> np.ndarray:
    """edge_pipeline.adapters.isd_field, verbatim: per-pixel L2 normalisation, positive component sum, float32."""
    u = np.asarray(isd_raw).astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    neg = u.sum(-1) < 0
    u32 = u.astype(np.float32)
    return np.where(neg[..., None], -u32, u32).astype(np.float32)


def load_isd(path, shape=None) -> np.ndarray:
    """Unit ISD map (H, W, 3) float32 in R, G, B order. The file stores R, G, B under cv2 I/O: no swap here."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"{path}: expected (H, W, 3), got {raw.shape}")
    if shape is not None and raw.shape[:2] != tuple(shape[:2]):
        raise ValueError(f"{path}: ISD {raw.shape[:2]} vs image {tuple(shape[:2])}")
    return isd_unit(raw)


# ---------------------------------------------------------------- detector
def deriv_kernels(k: int, dx: int, dy: int):
    """(kernelX, kernelY) float32, normalised (unit-ramp gain 1)."""
    kx, ky = cv2.getDerivKernels(dx, dy, int(k), normalize=True, ktype=cv2.CV_32F)
    return kx, ky


def gradients(logI: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Gx, Gy (H, W, C) float32 in log units per pixel: per-channel sepFilter2D, BORDER_REFLECT_101."""
    src = np.asarray(logI, np.float32)
    if src.ndim == 2:
        src = src[..., None]
    kxx, kxy = deriv_kernels(k, 1, 0)
    kyx, kyy = deriv_kernels(k, 0, 1)
    gx = np.empty(src.shape, np.float32)
    gy = np.empty(src.shape, np.float32)
    for c in range(src.shape[2]):
        ch = np.ascontiguousarray(src[..., c])
        gx[..., c] = cv2.sepFilter2D(ch, cv2.CV_32F, kxx, kxy, borderType=BORDER)
        gy[..., c] = cv2.sepFilter2D(ch, cv2.CV_32F, kyx, kyy, borderType=BORDER)
    return gx, gy


def colour_change(gx: np.ndarray, gy: np.ndarray, n: np.ndarray) -> dict:
    """Per-pixel top eigenpair of J^T J and the ISD alignment of v = J e. float64 inside, float32 out."""
    gx = gx.astype(np.float64)
    gy = gy.astype(np.float64)
    a = (gx * gx).sum(-1)
    c = (gy * gy).sum(-1)
    b = (gx * gy).sum(-1)
    lam_max = 0.5 * (a + c) + np.hypot(0.5 * (a - c), b)
    cr = np.cross(gx, gy)
    det = (cr * cr).sum(-1)                                   # = a c - b^2, exactly >= 0
    lam_min = np.divide(det, lam_max, out=np.zeros_like(det), where=lam_max > 0)
    t = 0.5 * np.arctan2(2.0 * b, a - c)
    ex, ey = np.cos(t), np.sin(t)
    v = gx * ex[..., None] + gy * ey[..., None]
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    vn = (v * n).sum(-1)
    perp = v - vn[..., None] * n
    vnorm = np.linalg.norm(v, axis=-1)
    cos = np.divide(np.abs(vn), vnorm, out=np.full_like(vn, np.nan), where=vnorm > 0)
    out = dict(vmag=np.sqrt(lam_max), v=v, cos=cos, dperp=np.linalg.norm(perp, axis=-1), dpar=np.abs(vn), e_angle=t,
               lam_min=lam_min)
    return {f: out[f].astype(np.float32) for f in FIELDS}


def detect(logI: np.ndarray, isd: np.ndarray, k: int) -> dict:
    """All fields for one kernel size. logI (H, W, 3) float32; isd (H, W, 3) unit (or (3,) for a constant ISD)."""
    gx, gy = gradients(logI, k)
    n = np.broadcast_to(np.asarray(isd, np.float64), gx.shape)
    return colour_change(gx, gy, n)


# ---------------------------------------------------------------- cache
def file_sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def cache_paths(root, stem: str, k: int) -> tuple[Path, Path]:
    d = Path(root) / f"k{int(k)}"
    return d / f"{stem}.npz", d / f"{stem}.json"


def write_cache(root, stem: str, k: int, maps: dict, info: dict) -> dict:
    npz, meta = cache_paths(root, stem, k)
    npz.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f: np.ascontiguousarray(maps[f], np.float32) for f in FIELDS}
    _atomic(npz, lambda f: np.savez_compressed(f, **arrays))
    side = dict(stem=stem, k=int(k), version=VERSION, detector="edges/sobel_base.py", opencv=cv2.__version__,
                numpy=np.__version__, border="BORDER_REFLECT_101", kernels="cv2.getDerivKernels(normalize=True, CV_32F)",
                log="log(max(I, 1)) float32", fields={f: dict(dtype="float32", shape=list(arrays[f].shape), units=UNITS[f])
                                                       for f in FIELDS},
                npz_sha256=file_sha256(npz), **info)
    _atomic(meta, lambda f: f.write(json.dumps(side, indent=1, sort_keys=True).encode()))
    return side


def read_cache(root, stem: str, k: int, verify: bool = True) -> tuple[dict, dict]:
    """(arrays, sidecar). verify: the npz SHA-256 must equal the sidecar's and the version must match."""
    npz, meta = cache_paths(root, stem, k)
    side = json.loads(meta.read_text())
    if verify:
        if side.get("version") != VERSION or side.get("k") != int(k):
            raise ValueError(f"{meta}: version / k {side.get('version')} / {side.get('k')} vs {VERSION} / {k}")
        if file_sha256(npz) != side["npz_sha256"]:
            raise ValueError(f"{npz}: differs from the file its sidecar was written for")
    with np.load(npz, allow_pickle=False) as z:
        arrays = {f: z[f] for f in z.files}
    return arrays, side


def run_image(img_path, isd_path, root, stem: str, ks=KS, extra_info: dict | None = None) -> dict:
    img = load_rgb(img_path)
    logI = log_image(img)
    isd = load_isd(isd_path, img.shape)
    info = dict(inputs=dict(image=file_sha256(img_path), isd=file_sha256(isd_path)),
                input_paths=dict(image=str(img_path), isd=str(isd_path)), shape=list(img.shape[:2]), **(extra_info or {}))
    out = {}
    for k in ks:
        out[int(k)] = write_cache(root, stem, k, detect(logI, isd, k), info)
    return out
