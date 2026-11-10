"""Metrics (port of prototype_ref/evaluate.py and evaluate2.py).

Per image, for a detected edge mask E:
  r3, r6   fraction of GT pixels within 3 / 6 px of a detection (Euclidean distance transform of E)
  r3o      orientation-aware recall at 3 px: gradient direction in 12 bins of 30 deg, polarity kept;
           a GT pixel counts if a detection in its bin or an adjacent one is within 3 px. Detections
           take their direction from the sigma = 2 smoothing of L, GT from sigma = 3 (as in the prototype,
           for every detector, whatever scale selected the pixel)
  per boundary: r3, r6, r3o over that boundary's GT pixels
  fp       1000 * fraction of the (valid) negative-box pixels that are detections
  edge_pct 100 * fraction of all pixels that are detections

Aggregation over images (as the prototype): recalls pooled over all GT pixels; fp and edge_pct
averaged per image; boundary counts over all boundaries.

One deliberate difference: a distance to an *empty* set is +inf here. scipy's distance transform of
an array with no background returns distances to the outside of the frame instead, so in the
prototype an empty orientation bin "matches" GT pixels near the image border. eval.run reports
whether this changes anything (it does not on dev).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

NB = 12  # orientation bins
ORIENT_SIGMA_DET = 2.0


def edt_to(mask: np.ndarray, prototype_compat: bool = False) -> np.ndarray:
    """Distance from every pixel to the nearest True of `mask` (+inf if none)."""
    if not mask.any() and not prototype_compat:
        return np.full(mask.shape, np.inf)
    return ndi.distance_transform_edt(~mask)


def orient_bin(theta: np.ndarray) -> np.ndarray:
    return ((theta % (2 * np.pi)) / (2 * np.pi) * NB).astype(int) % NB


def evaluate_image(E: np.ndarray, gt: dict[str, Any], theta_det: np.ndarray,
                   prototype_compat: bool = False) -> dict[str, Any]:
    GT, GID, NEG, theta_gt = gt["GT"], gt["GID"], gt["NEG"], gt["theta"]
    dist = edt_to(E, prototype_compat)
    dg = dist[GT]
    rr, cc = np.nonzero(GT)
    gid = GID[GT]

    b = orient_bin(theta_det)
    D = np.stack([edt_to(E & (b == k), prototype_compat) for k in range(NB)])
    gb = orient_bin(theta_gt[GT])
    do = np.min(np.stack([D[(gb + o) % NB, rr, cc] for o in (-1, 0, 1)]), 0)

    per_b = []
    for i in np.unique(gid):
        s = gid == i
        per_b.append({"boundary": int(i), "n_gt": int(s.sum()), "r3": float((dg[s] <= 3).mean()),
                      "r6": float((dg[s] <= 6).mean()), "r3o": float((do[s] <= 3).mean())})
    n = int(GT.sum())
    return {
        "n_gt": n,
        "hits3": int((dg <= 3).sum()), "hits6": int((dg <= 6).sum()), "hits3o": int((do <= 3).sum()),
        "r3": float((dg <= 3).mean()) if n else float("nan"),
        "r6": float((dg <= 6).mean()) if n else float("nan"),
        "r3o": float((do <= 3).mean()) if n else float("nan"),
        "n_neg": int(NEG.sum()),
        "fp": float(1000 * E[NEG].mean()) if NEG.any() else float("nan"),
        "edge_pct": float(100 * E.mean()),
        "n_edges": int(E.sum()),
        "per_boundary": per_b,
    }


def summarise(per_image: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool one detector's per-image results."""
    n = sum(r["n_gt"] for r in per_image)
    pb = [b for r in per_image for b in r["per_boundary"]]
    fps = [r["fp"] for r in per_image if np.isfinite(r["fp"])]
    return {
        "n_images": len(per_image),
        "n_gt": n,
        "r3": sum(r["hits3"] for r in per_image) / n if n else float("nan"),
        "r6": sum(r["hits6"] for r in per_image) / n if n else float("nan"),
        "r3o": sum(r["hits3o"] for r in per_image) / n if n else float("nan"),
        "n_boundaries": len(pb),
        "worst_boundary_r6": min((b["r6"] for b in pb), default=float("nan")),
        "worst_boundary_r3o": min((b["r3o"] for b in pb), default=float("nan")),
        "n_boundaries_r6_lt_0.5": sum(b["r6"] < 0.5 for b in pb),
        "n_boundaries_r3o_lt_0.8": sum(b["r3o"] < 0.8 for b in pb),
        "fp_per_1k_neg": float(np.mean(fps)) if fps else float("nan"),
        "edge_pct": float(np.mean([r["edge_pct"] for r in per_image])),
    }
