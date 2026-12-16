#!/usr/bin/env python3
"""Pipeline study, c_fuse test readiness (DECISIONS 2026-12-14): the 8-bit tone-mapped PNGs that SAM 2.1 reads, made
exactly as prep-8a's tools/phase8i.py _png_one made them for the 80 cached images. The 99.5th percentile of the per-pixel
channel maximum over valid pixels maps to 1, then gamma 1/2.2, x255 + 0.5 to uint8, written BGR with cv2.imwrite.
Image-only. log_chromaticity env:

    illumination_edge/run.sh test20_sam_png.py --validate acharya_mrudula_039 --out DIR   # train / val: equals the cached PNG
    PIPELINE_TEST_FRONTEND=<token> illumination_edge/run.sh test20_sam_png.py --test --out DIR   # the 20 test images
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
CACHED = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "png"


def _to():
    spec = importlib.util.spec_from_file_location("_to", HERE.parent / "edge_pipeline" / "edge_pipeline" / "test_override.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def png_one(stem, out):
    cv2.setNumThreads(1)
    img = C.load_rgb(CANON / stem / "images" / f"{stem}.tif").astype(np.float64)
    valid = C.valid_mask(img)
    s = np.percentile(img[valid].max(-1), 99.5) if valid.any() else img.max()
    v = np.clip(img / max(s, 1e-9), 0, 1) ** (1 / 2.2)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{stem}.png"
    cv2.imwrite(str(f), (v[..., ::-1] * 255 + 0.5).astype(np.uint8))
    return f


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.validate:
        f = png_one(a.validate, out)
        ref = CACHED / f"{a.validate}.png"
        same_file = sha(f) == sha(ref)
        same_px = bool(np.array_equal(cv2.imread(str(f)), cv2.imread(str(ref))))
        print(json.dumps(dict(stem=a.validate, file_equal=same_file, pixels_equal=same_px)))
        return
    if a.test:
        TO = _to()
        stems = TO.test_stems()
        if not TO.active():
            raise SystemExit("PIPELINE_TEST_FRONTEND is not the exact-set token")
        for s in stems:
            assert TO.admits(s)
        rec = {s: sha(png_one(s, out / "png")) for s in stems}
        jobs = {m: [dict(stem=s, png=str(out / "png" / f"{s}.png"), out=str(out / m / "masks" / f"{s}.npz")) for s in stems]
                for m in ("small", "bplus")}
        for m, J in jobs.items():
            (out / m / "masks").mkdir(parents=True, exist_ok=True)
            (out / m / "jobs.json").write_text(json.dumps(J, indent=1))
        (out / "png_sha256.json").write_text(json.dumps(rec, indent=1))
        print(len(rec), "PNGs; jobs written for small and bplus")


if __name__ == "__main__":
    main()
