"""Shared helpers for the annotation post-processing tools (optimize_patches.py, balance_pairs.py).

Pixel access uses only the image and the robust noise model; nothing here reads ISD maps or detector output.
The JSON format is annotate_pairs.html version 2: a pair is {image, type, a_row, a_col, b_row, b_col, half,
[half_a, half_b], t, [edits]}; when the two half-sizes differ, half = min and half_a / half_b hold them.
"""

import copy
import datetime as dt
import json
from pathlib import Path

import numpy as np

import common as C

FIELDS = ["type", "a_row", "a_col", "b_row", "b_col", "half", "half_a", "half_b"]


def hA(q):
    return int(q.get("half_a", q["half"]))


def hB(q):
    return int(q.get("half_b", q["half"]))


def set_halves(q, a, b):
    """Same convention as the tool: equal -> half only; different -> half = min, half_a, half_b."""
    a, b = int(a), int(b)
    if a == b:
        q["half"] = a
        q.pop("half_a", None)
        q.pop("half_b", None)
    else:
        q["half"], q["half_a"], q["half_b"] = min(a, b), a, b


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def log_edit(q, op, before, tool, version, **extra):
    """Append {op, at, tool, version, before, after} with only the changed FIELDS; returns False if none changed."""
    after = {f: q.get(f) for f in FIELDS}
    ch = [f for f in FIELDS if before.get(f) != after.get(f)]
    if not ch:
        return False
    q.setdefault("edits", []).append(dict(op=op, at=now_iso(), tool=tool, version=version,
                                          before={f: before.get(f) for f in ch}, after={f: after[f] for f in ch},
                                          **extra))
    return True


def snapshot(q):
    return {f: q.get(f) for f in FIELDS}


def load_json(path):
    return json.loads(Path(path).read_text())


def out_paths(out_dir, suffix, exts):
    """pairs_<UTC time>_<suffix>{ext} for each ext; never an existing file (a _k counter is added)."""
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = 0
    while True:
        stem = f"pairs_{t}_{suffix}" + (f"_{k}" if k else "")
        paths = {e: out_dir / f"{stem}{e}" for e in exts}
        if not any(p.exists() for p in paths.values()):
            return paths
        k += 1


def new_snapshot(src_obj, src_path, pairs, deleted, tool, version, note):
    """A new version-2 snapshot built from an input JSON (which is never modified)."""
    obj = copy.deepcopy(src_obj)
    obj["saved_at"] = now_iso()
    obj["loaded_from"] = list(src_obj.get("loaded_from") or []) + [Path(src_path).name]
    obj["pairs"], obj["deleted"] = pairs, deleted
    obj["n_pairs"], obj["n_deleted"] = len(pairs), len(deleted)
    obj["n_edited"] = sum(1 for q in pairs if q.get("edits"))
    obj.setdefault("postprocessing", []).append(dict(tool=tool, version=version, at=obj["saved_at"],
                                                     input=Path(src_path).name, note=note))
    return obj


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=1))


class Images:
    """Per-image pixel data: log RGB, validity (0 < I < 65000), near-black (any channel below the annotation tool's
    floor max(64, 5 sigma_read)), robust noise model. Arrays can be injected for tests."""

    def __init__(self, image_dir=C.IMAGE_DIR):
        self.dir = Path(image_dir)
        self.cache = {}

    def add(self, stem, img, noise):
        floor = np.array([max(64.0, 5 * np.sqrt(r2)) for _, r2 in noise])
        I = img.astype(np.float64)
        valid = np.all((I > 0) & (I < C.SAT), -1)
        dark = np.any(I < floor, -1)
        self.cache[stem] = dict(I=I, p=np.log(np.maximum(I, 1.0)), valid=valid, ok=valid & ~dark, noise=noise,
                                floor=floor, H=img.shape[0], W=img.shape[1])
        return self.cache[stem]

    def __getitem__(self, stem):
        if stem not in self.cache:
            img = C.load_rgb(self.dir / f"{stem}.tif")
            self.add(stem, img, C.estimate_noise_robust(img))
        return self.cache[stem]


def window(d, r, c, h):
    """Clipped square window and whether it lies fully inside the image."""
    r0, r1, c0, c1 = r - h, r + h + 1, c - h, c + h + 1
    inside = r0 >= 0 and c0 >= 0 and r1 <= d["H"] and c1 <= d["W"]
    return (slice(max(r0, 0), min(r1, d["H"])), slice(max(c0, 0), min(c1, d["W"]))), inside


def patch_median(d, r, c, h):
    """Median log RGB over valid pixels (the exporter's definition), or None."""
    sl, _ = window(d, r, c, h)
    v = d["valid"][sl]
    return np.median(d["p"][sl][v], axis=0) if v.any() else None
