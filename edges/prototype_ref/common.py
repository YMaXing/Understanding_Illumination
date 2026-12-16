import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import numpy as np, cv2
from scipy import ndimage as ndi

RAW = str(PP.root("scratch") / "prototype_ref" / "raw"); VIZ = str(PP.root("scratch") / "prototype_ref" / "viz")

def load_raw(stem):
    a = cv2.imread(f"{RAW}/{stem}.tif", cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)  # BGR->RGB
    valid = np.isfinite(a).all(-1) & ~(a >= 0.98 * 65535).any(-1)
    Y = a @ [0.2126, 0.7152, 0.0722]
    eps = 1e-3 * np.percentile(Y[valid], 99)
    L = np.log(np.maximum(Y, 0) + eps)
    return a, Y, L, valid, eps

def nsmooth(f, valid, s):
    """mask-normalised Gaussian (same as skimage canny's internal smoothing)."""
    v = valid.astype(np.float64)
    num = ndi.gaussian_filter(f * v, s, mode="constant", truncate=4)
    den = ndi.gaussian_filter(v, s, mode="constant", truncate=4)
    return num / np.maximum(den, 1e-12)

def tonemap(a, valid):
    Y = a @ [0.2126, 0.7152, 0.0722]
    x = np.clip(a * (0.9 / np.percentile(Y[valid], 99)), 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return (x * 255).round().astype(np.uint8)
