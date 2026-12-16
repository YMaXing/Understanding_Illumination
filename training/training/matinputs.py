"""Phase 7f inputs (METRICS.md "Phase 7f"): bundles per relax rule, and the layer-1 sample points.

Relax rules (all regions v1):
  illum_only  edge_pipeline/outputs/bundles/illum_only_regions_v1
  fpr0.05     <artifacts>/codebase-prep-8a/edge_pipeline/outputs/phase8f/bundles/B/illum_only_regions_v1_scorerelax_fpr0.05 (read-only)
  fpr0.1      <artifacts>/codebase-prep-8a/edge_pipeline/outputs/phase8f/bundles/B/illum_only_regions_v1_scorerelax_fpr0.1  (read-only)
  b_v1        <artifacts>/codebase-prep-8a/edge_pipeline/outputs/phase8g/bundles/illum_only_b_v1 (Part D, only if READY exists)
Samples: step-source graph nodes → illumination_edge/contours.branches (thinned, ordered) → every 4th point, kept where
w < 1; normal fitted to the traced contour (±4 points; owner revision), the cached orientation mat.fine_theta as the
fallback for < 3 points; ω = clip((1 − w)/0.95, 0, 1)·(1 − m), m = max
rasterised p_mat within Euclidean 2 px.
"""

from __future__ import annotations
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import sys

import numpy as np

from . import common as CM

PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
RULES = {
    "illum_only": CM.BUNDLES / "illum_only_regions_v1",
    "fpr0.05": PREP / "phase8f" / "bundles" / "B" / "illum_only_regions_v1_scorerelax_fpr0.05",
    "fpr0.1": PREP / "phase8f" / "bundles" / "B" / "illum_only_regions_v1_scorerelax_fpr0.1",
    "b_v1": PREP / "phase8g" / "bundles" / "illum_only_b_v1",
    "Va": CM.EDGE / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_adaptive",
    "Vb": CM.EDGE / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_scorerelax_fpr0.1_adaptive",
    "nb": PREP / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4",                                  # Phase 7j (read-only)
    "comb": PREP / "phase8j" / "bundles17" / "illum_only_regions_v1_band2-4_combined",                     # Phase 7j (read-only)
    "light": CM.EDGE / "outputs" / "phase7j" / "bundles" / "illum_only_regions_v1_band2-4_light",           # Phase 7j (built here)
    "Va16": CM.EDGE / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_adaptive_cap16",
    "Vb16": CM.EDGE / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16",
}
SPACING = 4
M_RADIUS = 2.0


def read(rule: str, stem: str) -> dict:
    CM.assert_allowed(stem)
    b = CM.bundle_reader().read_bundle(RULES[rule], stem, expect_env_hash=CM.sha256(CM.EDGE_ENV_LOCK))
    if b["isd"] is None or b["region"] is None:
        raise ValueError(f"{rule}/{stem}: a schema-0.4 region bundle is required")
    r = b["region"]
    band, sky, sat, small = (r[f"mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small"))
    return dict(w=b["w"], n=b["isd"], regions=b["group_ids"].astype(np.int64), eligible=~(band | sky | sat | small), graph=b["graph"],
                s2=r["s2"], sky=sky, sat=sat, content_hash=b["content_hash"], config_hash=b["meta"]["provenance"]["config_hash"])


def theta(stem: str, shape) -> np.ndarray:
    st = CM.split_table()[stem]["set"]
    d = (CM.EDGE / "outputs" / "fresh38" / "export_fields") if st == "draw54" else (CM.CODEBASE / "illumination_edge" / "outputs" / "export_fields")
    t = np.load(d / f"{stem}.npz")["mat.fine_theta"]
    if t.shape != tuple(shape):
        raise ValueError(f"{stem}: fine_theta {t.shape} != bundle {tuple(shape)}")
    return t


def _contours():
    p = str(CM.CODEBASE / "illumination_edge")
    if p not in sys.path:
        sys.path.insert(0, p)
    import contours as CT
    return CT


def samples(b: dict, th: np.ndarray) -> dict:
    """Sample points for layer 1, plus the diagnostic angle between the cached normal and the branch normal."""
    from scipy.ndimage import maximum_filter
    H, W = b["w"].shape
    g = b["graph"]
    step = np.zeros((H, W), bool)
    step[g["rr"][g["src_step"]], g["cc"][g["src_step"]]] = True
    pm = np.zeros((H, W), np.float32)
    np.maximum.at(pm, (g["rr"], g["cc"]), g["p_mat"].astype(np.float32))
    yy, xx = np.mgrid[-2:3, -2:3]
    disc = (yy ** 2 + xx ** 2) <= M_RADIUS ** 2
    m = maximum_filter(pm, footprint=disc, mode="constant", cval=0.0)
    CT = _contours()
    brs, _ = CT.branches(step)
    cy, cx, ny, nx, om, ang, nfb = [], [], [], [], [], [], []
    for br in brs:
        for i in range(0, len(br), SPACING):
            r, c = int(br[i, 0]), int(br[i, 1])
            w = float(b["w"][r, c])
            if w >= 1.0:
                continue
            rr_ = float(np.clip((1.0 - w) / 0.95, 0.0, 1.0))
            om_ = rr_ * (1.0 - float(m[r, c]))
            t = float(th[r, c])
            cvx, cvy = np.cos(t), np.sin(t)                        # cached normal (x = col, y = row)
            j0, j1 = max(i - 4, 0), min(i + 4, len(br) - 1)
            fallback = j1 - j0 < 2
            if fallback:
                vx, vy = cvx, cvy
            else:                                                 # fitted normal: ⟂ the principal direction of the branch points
                seg = br[j0:j1 + 1].astype(float)
                seg -= seg.mean(0)
                tg = np.linalg.svd(seg, full_matrices=False)[2][0]  # (d_row, d_col)
                vx, vy = -tg[0], tg[1]                             # (x, y) = (−d_row, d_col)
                nrm = np.hypot(vx, vy)
                vx, vy = vx / nrm, vy / nrm
                ang.append(np.degrees(np.arccos(min(1.0, abs(vx * cvx + vy * cvy)))))
            nfb.append(fallback)
            cy.append(r); cx.append(c); ny.append(vy); nx.append(vx); om.append(om_)
    om = np.array(om)
    return dict(cy=np.array(cy, float), cx=np.array(cx, float), ny=np.array(ny), nx=np.array(nx), omega=om,
                n_points=len(om), n_weighted=int((om > 0).sum()), n_fallback=int(sum(nfb)), angle_cached_vs_fitted_deg=np.array(ang))
