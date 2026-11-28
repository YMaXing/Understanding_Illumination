"""Region builder gate (spec v1, pre-registered; DECISIONS.md 2026-11-27): pair ends -> regions, false merges, i splits,
coverage, region statistics.

Pair end -> region: the majority label over the descriptor's patch (the (2r + 1)^2 square around the end, r = its
half-size, clipped to the image), not the centre pixel; ties go to the smallest label (bincount argmax). Label 0 (only
the naive baseline has it: the dilated material mask) is ignored; an end whose patch is all 0 is unassigned. A pair with
an unassigned end counts as not merged and as split (conservative for the naive baseline on false merges).
  false merge  m and b pairs with both ends in one region (primary); also m lightness-like / chromatic / unclassified
               and b separately
  i split      i pairs whose ends fall in different regions (secondary)
  coverage     pairs with an end whose centre pixel is masked (band, small, sky; and their union)
Rates are |s(4)|-weighted (w4) and unweighted ratio-of-sums, aggregated with harness.per_image / rate_table.
"""

from __future__ import annotations

import numpy as np

FM_TYPES = ("m", "b")


def end_label(lab: np.ndarray, r: int, c: int, h: int) -> int:
    H, W = lab.shape
    patch = lab[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].ravel()
    v = patch[patch > 0]
    return int(np.bincount(v).argmax()) if len(v) else -1


def pair_cells(lab: np.ndarray, pairs: list[dict], masks: dict | None = None) -> dict:
    """{t: cell} with type, w4, m class, the two end labels and the gate indicators."""
    out = {}
    for p in pairs:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        la = end_label(lab, ar, ac, int(q["half_a"]))
        lb = end_label(lab, br, bc, int(q["half_b"]))
        same = la > 0 and la == lb
        c = dict(type=p["type"], w4=p["w4"], mcls=p.get("mcls", ""), la=la, lb=lb, fm=bool(same), isplit=bool(not same))
        if masks is not None:
            for k, m in masks.items():
                c[f"masked_{k}"] = bool(m[ar, ac] or m[br, bc])
        out[p["t"]] = c
    return out


def forms(mask_names=()) -> dict:
    f = {"false_merge": (FM_TYPES, "fm"), "false_merge_m": (("m",), "fm"), "false_merge_b": (("b",), "fm"),
         "false_merge_m_lightness": (("m:lightness",), "fm"), "false_merge_m_chromatic": (("m:chromatic",), "fm"),
         "false_merge_m_unclassified": (("m:nan",), "fm"), "i_split": (("i",), "isplit")}
    for k in mask_names:
        f[f"coverage_{k}"] = (("i", "b", "m"), f"masked_{k}")
    return f


def typed(cells: dict) -> dict:
    """Cells with m pairs also present under 'm:<class>' (a copy per class), for the per-class forms."""
    out = dict(cells)
    for t, c in cells.items():
        if c["type"] == "m":
            out[f"{t}#cls"] = dict(c, type=f"m:{c['mcls'] or 'nan'}")
    return out


def region_summary(lab: np.ndarray, frac_min: float) -> dict:
    H, W = lab.shape
    area = np.bincount(lab.ravel())[1:]
    area = area[area > 0]
    if not len(area):
        return dict(n_regions=0)
    q = np.percentile(area / (H * W), [10, 50, 90]).tolist()
    return dict(n_regions=int(len(area)), area_frac_q10=q[0], area_frac_median=q[1], area_frac_q90=q[2],
                area_frac_max=float(area.max() / (H * W)), n_small=int((area < frac_min * H * W).sum()),
                small_area_frac=float(area[area < frac_min * H * W].sum() / (H * W)))
