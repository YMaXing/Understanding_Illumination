"""Shared loaders for the report-only iteration screens (owner, 2026-12-14; not registered; no solves).

First-round outputs of configuration 3 and arm c on the 60 train images and acharya_mrudula_039 (val, diagnostic):
  - cfg3 train: the stored 20k snapshot (pipeline_eval's a_cfg3.snapshot20k): x from phase7m/M/iters_cfg3/cap_20000,
    pinned by manifests/snapshot_60.json; log L = x0 n + x1 g, n the a_cfg3 bundle's isd; log R = lI - log L;
  - cfg3 val (039 and, for 2d, the other val images): codebase e2e_cfg3/<stem>/<stem>_optimum.npz (stage6's cfg3.batch20k);
  - c: pipeline_study/runs/c_disc_conf.g_none.r_frozen/<stem>/<stem>_optimum.npz.
lI = log(max(I, 1)) of the canonical image (metrics loader). Never a test stem.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import contour_on_d as X

PB = X.PB
PROJECT = X.PROJECT
SHARED = PB.SHARED
E2E = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
SNAP_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
SNAP_MAN = SHARED / "manifests" / "snapshot_60.json"
CFG3_BUNDLE = SHARED / "bundles" / "a_cfg3.g_none.r_frozen"
C_RUN = SHARED / "runs" / "c_disc_conf.g_none.r_frozen"
ARMS = ("cfg3", "c")
DEV = "acharya_mrudula_039"
G3 = np.ones(3) / np.sqrt(3)
SAT = 65000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_table():
    return PB.split_table()


def stems():
    st = split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60 or st[DEV]["split"] != "val":
        raise SystemExit("split check failed")
    return train


def guard(stem):
    if split_table()[stem]["split"] == "test":
        raise SystemExit(f"{stem}: test stem refused")


def image(stem):
    guard(stem)
    p = E2E / stem / "images" / f"{stem}.tif"
    I = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if I is None or I.dtype != np.uint16 or I.ndim != 3:
        raise SystemExit(f"{p}: need a 3-channel uint16 TIFF")
    return np.ascontiguousarray(I[..., ::-1])


def log_I(I):
    return np.log(np.maximum(I.astype(np.float64), 1.0))


def valid(I):
    return np.all((I > 0) & (I < SAT), axis=-1)


def isd(stem, bundle=CFG3_BUNDLE):
    with np.load(bundle / f"{stem}.npz") as z:
        return z["isd"].astype(np.float64)


def solved(arm, stem, lI=None):
    """(log_R, log_L, source file, sha256) of the first-round solve."""
    guard(stem)
    if lI is None:
        lI = log_I(image(stem))
    if arm == "cfg3" and split_table()[stem]["split"] == "train":
        f = SNAP_DIR / f"{stem}.npz"
        h = sha(f)
        if json.loads(SNAP_MAN.read_text())["files"].get(stem) != h:
            raise SystemExit(f"{f}: not the pinned snapshot")
        x = np.load(f)["x"].astype(np.float64)
        L = x[0][..., None] * isd(stem) + x[1][..., None] * G3
        return lI - L, L, str(f), h
    f = (E2E / stem / f"{stem}_optimum.npz") if arm == "cfg3" else (C_RUN / stem / f"{stem}_optimum.npz")
    with np.load(f) as z:
        lR, lL = z["log_R"].astype(np.float64), z["log_L"].astype(np.float64)
    return lR, lL, str(f), sha(f)


def tone(lR, ok):
    """The SAM 2.1 input tone map (phase8i._png_one) applied to R = exp(log R): scale by the 99.5th percentile of the
    channel max over valid pixels, clip to [0, 1], gamma 1/2.2; uint8 RGB."""
    R = np.exp(lR)
    s = np.percentile(R[ok].max(-1), 99.5) if ok.any() else R.max()
    v = np.clip(R / max(s, 1e-12), 0, 1) ** (1 / 2.2)
    return (v * 255 + 0.5).astype(np.uint8)
