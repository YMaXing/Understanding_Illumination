#!/usr/bin/env python3
"""Sobel base detector, loader parity (b) (METRICS.md "Sobel base detector", item 2): the step detector's own loader
`edges.canny_edges.load_tiff` (tifffile) on the 80 train + val images, hashed as SHA-256(dtype | shape | C-order bytes).
The edges env has no OpenCV, so sobel_base_run.py build compares these hashes with sobel_base.load_rgb's.

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 uv run --project edges python illumination_edge/sobel_base_tiffhash.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from edges.canny_edges import load_tiff  # noqa: E402

S6 = HERE / "outputs" / "cbase_p1" / "step6"
OUT = HERE / "outputs" / "sobel_base" / "parity"


def arr_hash(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def main():
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    out = {}
    for j in jobs:
        s = j["stem"]
        a, meta = load_tiff(S6 / "inputs" / "img" / f"{s}.tif")
        out[s] = dict(sha=arr_hash(a), dtype=str(a.dtype), shape=list(a.shape), orientation_tag=meta["orientation_tag"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tifffile_hashes.json").write_text(json.dumps(out, indent=1))
    print(len(out), "hashed")


if __name__ == "__main__":
    main()
