"""Illumination-boundary labels and ground-truth construction (port of prototype_ref/make_gt.py).

Label file: edges/eval/labels/<split>/<stem>.json

    {
      "stem": "taiwei_cui_070",
      "image": "depth_and_surface_normal_edges/taiwei_cui_070.tif",   # optional, relative to --images
      "boundaries": [{"dark_seed": [x, y], "lit_seed": [x, y], "roi": [x0, y0, x1, y1]}, ...],
      "negatives": [[x0, y0, x1, y1], ...]
    }

Label coordinates are (x, y) = (col, row) in the stored frame -- the opposite order to the edge
`coords` (row, col). Boxes are half-open: rows y0..y1-1, cols x0..x1-1. A negative box is a region
with texture but no illumination change; detections there are false positives.

GT construction, per boundary (exactly make_gt.py):
  1. S = mask-normalised Gaussian of L, sigma 3 (canny_edges.smooth_and_gradient).
  2. 9x9 median of S at each seed; mid = their mean. Skipped ("BAD SEED") if dark >= lit.
  3. Connected component (4-connectivity) of S < mid that contains the dark seed, inside the ROI
     expanded to include both seeds, +/- 5 px.
  4. Its inner boundary (component minus its cross-erosion), restricted to the ROI shrunk by 3 px and to
     the valid mask cross-eroded 3 times.
  5. A boundary point is kept if, for any t in {6, 15, 30}, S(p + t n) - S(p - t n) >= (lit - dark) / 2,
     n the gradient direction of S (bilinear, mode='constant').
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from ..canny_edges import smooth_and_gradient

LABELS_ROOT = Path(__file__).resolve().parent / "labels"
SPLITS = ("dev", "heldout")
GT_SIGMA = 3.0
SEED_HALF = 4            # 9x9 median
ROI_PAD = 5
ROI_SHRINK = 3
VALID_ERODE = 3
OFFSETS = (6, 15, 30)


# --------------------------------------------------------------------------------------------
# Label files
# --------------------------------------------------------------------------------------------


def _check_box(b, what: str) -> list[int]:
    b = [int(v) for v in b]
    if len(b) != 4 or b[0] >= b[2] or b[1] >= b[3]:
        raise ValueError(f"{what}: expected [x0, y0, x1, y1] with x0 < x1, y0 < y1, got {b}")
    return b


def validate_labels(lab: dict[str, Any]) -> dict[str, Any]:
    """Normalise a label dict (ints, lists) and check its structure."""
    if "stem" not in lab:
        raise ValueError("label has no 'stem'")
    out: dict[str, Any] = {"stem": str(lab["stem"])}
    if lab.get("image"):
        out["image"] = str(lab["image"])
    bs = []
    for i, b in enumerate(lab.get("boundaries", [])):
        dk, lt = [int(v) for v in b["dark_seed"]], [int(v) for v in b["lit_seed"]]
        if len(dk) != 2 or len(lt) != 2:
            raise ValueError(f"boundary {i}: seeds must be [x, y]")
        bs.append({"dark_seed": dk, "lit_seed": lt, "roi": _check_box(b["roi"], f"boundary {i} roi")})
    out["boundaries"] = bs
    out["negatives"] = [_check_box(n, f"negative {i}") for i, n in enumerate(lab.get("negatives", []))]
    for k in ("source", "notes"):
        if k in lab:
            out[k] = lab[k]
    return out


def save_labels(lab: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lab = validate_labels(lab)
    d = json.dumps
    lines = ["{", f' "stem": {d(lab["stem"])},']
    if "image" in lab:
        lines.append(f' "image": {d(lab["image"])},')
    bs = [f"  {d(b)}" for b in lab["boundaries"]]  # one boundary per line, for hand editing
    lines += [' "boundaries": [', ",\n".join(bs), " ],"] if bs else [' "boundaries": [],']
    lines.append(f' "negatives": {d(lab["negatives"])}' + ("," if any(k in lab for k in ("source", "notes")) else ""))
    extra = [f" {d(k)}: {d(lab[k])}" for k in ("source", "notes") if k in lab]
    lines += [",\n".join(extra)] if extra else []
    lines.append("}")
    text = "\n".join(lines) + "\n"
    assert validate_labels(json.loads(text)) == lab
    path.write_text(text)


def load_labels(path: str | Path) -> dict[str, Any]:
    return validate_labels(json.loads(Path(path).read_text()))


def split_dir(split: str, root: Path = LABELS_ROOT) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return root / split


def load_split(split: str, root: Path = LABELS_ROOT) -> list[dict[str, Any]]:
    """All label files of a split, sorted by stem."""
    files = sorted(split_dir(split, root).glob("*.json"))
    labs = [load_labels(f) for f in files]
    for f, lab in zip(files, labs):
        if f.stem != lab["stem"]:
            raise ValueError(f"{f}: file name and 'stem' ({lab['stem']}) disagree")
    return labs


def labels_hash(labs: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(labs, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------------


def _med(S: np.ndarray, xy, r: int = SEED_HALF) -> float:
    x, y = xy
    return float(np.median(S[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1]))


def build_gt(L: np.ndarray, valid: np.ndarray, lab: dict[str, Any]) -> dict[str, Any]:
    """-> {"GT" bool (H, W), "GID" int16 (H, W) (boundary index + 1, 0 = none), "NEG" bool (H, W),
    "theta" float (H, W) gradient direction of S (for orientation-aware recall), "info" list}."""
    S, gr, gc, _, _ = smooth_and_gradient(L, valid, GT_SIGMA)
    H, W = L.shape
    GT = np.zeros((H, W), bool)
    GID = np.zeros((H, W), np.int16)
    valid_er = ndi.binary_erosion(valid, iterations=VALID_ERODE)
    info = []
    for bi, b in enumerate(lab["boundaries"]):
        dk, lt, (x0, y0, x1, y1) = b["dark_seed"], b["lit_seed"], b["roi"]
        ld, ll = _med(S, dk), _med(S, lt)
        mid = 0.5 * (ld + ll)
        ex0, ey0 = max(min(x0, dk[0], lt[0]) - ROI_PAD, 0), max(min(y0, dk[1], lt[1]) - ROI_PAD, 0)
        ex1, ey1 = min(max(x1, dk[0], lt[0]) + ROI_PAD, W), min(max(y1, dk[1], lt[1]) + ROI_PAD, H)
        R = np.zeros((H, W), bool)
        R[ey0:ey1, ex0:ex1] = True
        lab_img, _ = ndi.label((S < mid) & R & valid)
        lid = lab_img[dk[1], dk[0]]
        rec = {"boundary": bi + 1, "roi": [x0, y0, x1, y1], "dark_level": ld, "lit_level": ll,
               "ratio": float(np.exp(ll - ld))}
        if lid == 0 or ld >= ll:
            info.append({**rec, "status": "BAD SEED", "n_gt": 0, "n_candidates": 0})
            continue
        comp = lab_img == lid
        bnd = comp & ~ndi.binary_erosion(comp)
        inner = np.zeros((H, W), bool)
        inner[y0 + ROI_SHRINK : y1 - ROI_SHRINK, x0 + ROI_SHRINK : x1 - ROI_SHRINK] = True
        bnd &= inner & valid_er
        rr, cc = np.nonzero(bnd)
        n = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-12
        nr, nc = gr[rr, cc] / n, gc[rr, cc] / n
        ok = np.zeros(len(rr), bool)
        for t in OFFSETS:
            P = ndi.map_coordinates(S, [rr + t * nr, cc + t * nc], order=1)
            Q = ndi.map_coordinates(S, [rr - t * nr, cc - t * nc], order=1)
            ok |= (P - Q) >= 0.5 * (ll - ld)
        GT[rr[ok], cc[ok]] = True
        GID[rr[ok], cc[ok]] = bi + 1
        info.append({**rec, "status": "ok", "n_gt": int(ok.sum()), "n_candidates": int(len(ok))})
    NEG = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in lab["negatives"]:
        NEG[y0:y1, x0:x1] = True
    NEG &= valid
    return {"GT": GT, "GID": GID, "NEG": NEG, "theta": np.arctan2(gr, gc), "info": info}


def gt_overlay(rgb: np.ndarray, gt: dict[str, Any], lab: dict[str, Any]) -> np.ndarray:
    """For a person to check labels: GT magenta (dilated), ROIs yellow, negative boxes cyan,
    dark seeds blue, lit seeds orange, boundary numbers at each ROI corner."""
    from PIL import Image, ImageDraw

    o = rgb.copy()
    H, W = o.shape[:2]
    o[ndi.binary_dilation(gt["GT"])] = (255, 0, 255)
    im = Image.fromarray(o)
    dr = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in lab["negatives"]:
        dr.rectangle([x0, y0, min(x1, W) - 1, min(y1, H) - 1], outline=(0, 255, 255), width=2)
    for i, b in enumerate(lab["boundaries"]):
        x0, y0, x1, y1 = b["roi"]
        dr.rectangle([x0, y0, min(x1, W) - 1, min(y1, H) - 1], outline=(255, 255, 0), width=2)
        for (x, y), col in ((b["dark_seed"], (40, 90, 255)), (b["lit_seed"], (255, 150, 0))):
            dr.rectangle([x - 4, y - 4, x + 4, y + 4], outline=(0, 0, 0), fill=col)
        st = gt["info"][i]
        dr.text((x0 + 4, y0 + 3), f"#{i + 1} {st['ratio']:.2f}x n={st['n_gt']}"
                + ("" if st["status"] == "ok" else " BAD SEED"), fill=(255, 255, 0), stroke_width=2,
                stroke_fill=(0, 0, 0))
    dr.text((6, H - 16), "GT magenta | ROI yellow | negatives cyan | dark seed blue | lit seed orange",
            fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)
