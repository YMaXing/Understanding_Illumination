"""Policy schema: maps the edge graph to the loss weight w, the region / group slot and masks. Evidence never decides
anything by itself; the policy is the only place where labels become weights.

SUBTRACTION (ruling 2, DECISIONS.md 2026-11-27; `suppressed`, implemented here)
  r_sub         2 px. A step node (p_illum >= 0.5) is suppressed iff some node with p_mat >= 0.5 lies within r_sub:
                Euclidean distance by cv2.distanceTransform(DIST_L2, DIST_MASK_PRECISE), the frozen common.dist_to.
                This reproduces illum = raw & ~(dist_to(material) <= 2) exactly.
WEIGHT (ruling 1, DECISIONS.md 2026-11-26; implemented and parity-tested in Phase 3)
  relax score   s(c) = p_illum(c) * [c not suppressed]  for relax_rule "step_and_not_material". With binary labels
                this is the current set difference: relax iff step evidence AND NOT material within r_sub.
  evidence_ramp a(c) = clip((s(c) - p_lo) / (p_hi - p_lo), 0, 1)              p_lo 0, p_hi 1
  kernel        k(d) = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma, else 0      r0 2, sigma 1
  R_i(x)        max_c a(c) k(|x - c|)      grey dilation of a with kernel k (support d <= r0 + 3 sigma = 5).
                Binary a: R_i = k(d(x)) with d the Euclidean distance to {a = 1}; the frozen EDT expression
                (candidates_v2.w_illum) is kept as the binary-a path and tested against the general path.
  R_g(x)        (1 - w_geom(x)) / (1 - w_min)                                 w_geom = stored geom_v1_1 w
  clip          R_i, R_g clipped to [0, 1]
  T(R)          1 - (1 - w_min) (1 - (1 - R)^gamma)  = w_min + (1 - w_min) u^gamma, u = (w - w_min)/(1 - w_min)
                gamma = 1 is special-cased so that T(R_i) is the frozen float32 w_illum and T(R_g) = w_geom bit for bit
  w             clip(min(T_illum(R_i), T_geom(R_g)), w_min, 1)                w_min 0.05
  gamma         one shared gamma (default 1); gamma_illum / gamma_geom override it per term when set
GEOMETRY
  geometry_relaxes_alone  true (working_default): R_g applies everywhere (current behaviour).
                          false: branch (B) - geometry relaxes only where illumination evidence agrees. Defined in the
                          schema only; implementation and thresholds are build step 6 (ruling 4). Planned evidence
                          source (owner lean, not ruled): raw step |s(4)| in the geometry band, before subtraction.
REGIONS (ruling 2)
  source null: the group slot is empty; region-dependent outputs report "n/a: no region source" (metrics B2).
  depth_edges_bound_regions (occlusion edges only) is off. Geometry surfaces are evidence for H35-SB, never regions.
MASKS (bundle outputs; they never change w)
  unresolved             (ruling 4) step nodes suppressed by the subtraction that no resolver has adjudicated
                         (graph.adjudicated == 0; "examined, no change" counts as adjudication). Node pixels only.
                         `unresolved_nodes`, implemented here.
  glossy_eval_exclusion  pixels excluded from evaluation on glossy surfaces (bare metal / glass). No automatic source
                         exists: source null -> "n/a: no source".
  thin_shadow_deferral   (ruling 5) step nodes with |s(8)|/|s(2)| < 0.4 on a dark band; off by default. Its consumer
                         (evaluation exclusion and/or keep-smoothing) is named when it is switched on.
                         Source of the existing thin-band rule: illumination_edge/walkthrough.py, thin_of (lines
                         750-752), file SHA-256 006a07691982d33d4745378353b620ea6602930371014534127dfffcbb9f6732 - a
                         pair-level rule (ratio82 < 0.4, or a fitted band width < 2 sigma*); only its ratio clause is
                         taken, at node level. "Dark band" = the descriptor polarity of the 2026-11-24 Phase A thin
                         shadow (H31).
"""

from __future__ import annotations

import cv2
import numpy as np

from dataclasses import dataclass, field
from typing import Optional

from . import SCHEMA_VERSIONS

RELAX_RULES = ("step_and_not_material",)
NO_REGION_SOURCE = "n/a: no region source"
NO_MASK_SOURCE = "n/a: no source"


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class EvidenceRamp:
    p_lo: float = 0.0
    p_hi: float = 1.0


@dataclass(frozen=True)
class WeightConfig:
    w_min: float = 0.05
    r0: float = 2.0
    sigma: float = 1.0
    gamma: float = 1.0
    gamma_illum: Optional[float] = None
    gamma_geom: Optional[float] = None
    evidence_ramp: EvidenceRamp = field(default_factory=EvidenceRamp)

    @property
    def support(self) -> float:
        return self.r0 + 3.0 * self.sigma

    def gammas(self) -> tuple[float, float]:
        return (self.gamma if self.gamma_illum is None else self.gamma_illum,
                self.gamma if self.gamma_geom is None else self.gamma_geom)


@dataclass(frozen=True)
class GeometryAgreement:
    """Branch (B) of geometry_relaxes_alone = false. Not implemented until build step 6."""
    source: str = "raw_step_abs_s4_in_geometry_band"     # owner lean, not ruled
    threshold: Optional[float] = None
    status: str = "not_implemented"


@dataclass(frozen=True)
class RegionConfig:
    source: Optional[str] = None
    depth_edges_bound_regions: bool = False


@dataclass(frozen=True)
class MaskSpec:
    enabled: bool = False
    source: Optional[str] = None
    tau: Optional[float] = None


@dataclass(frozen=True)
class MasksConfig:
    unresolved: MaskSpec = field(default_factory=lambda: MaskSpec(True, "graph.adjudicated", None))
    glossy_eval_exclusion: MaskSpec = field(default_factory=lambda: MaskSpec(False, None, None))
    thin_shadow_deferral: MaskSpec = field(default_factory=lambda: MaskSpec(False, "step.abs_s2,step.abs_s8", 0.4))


@dataclass(frozen=True)
class PolicyConfig:
    relax_rule: str = "step_and_not_material"
    r_sub: float = 2.0
    weight: WeightConfig = field(default_factory=WeightConfig)
    geometry_relaxes_alone: bool = True
    geometry_agreement: GeometryAgreement = field(default_factory=GeometryAgreement)
    regions: RegionConfig = field(default_factory=RegionConfig)
    masks: MasksConfig = field(default_factory=MasksConfig)
    version: str = SCHEMA_VERSIONS["policy"]

    def validate(self) -> None:
        w = self.weight
        if self.relax_rule not in RELAX_RULES:
            raise PolicyError(f"relax_rule must be one of {RELAX_RULES}")
        if self.r_sub < 0:
            raise PolicyError("r_sub must be >= 0")
        if not (0.0 <= w.w_min < 1.0):
            raise PolicyError("w_min must be in [0, 1)")
        if w.r0 < 0 or w.sigma <= 0:
            raise PolicyError("r0 >= 0 and sigma > 0 required")
        for g in (w.gamma, w.gamma_illum, w.gamma_geom):
            if g is not None and g <= 0:
                raise PolicyError("gamma must be > 0")
        if not (w.evidence_ramp.p_lo < w.evidence_ramp.p_hi):
            raise PolicyError("evidence_ramp needs p_lo < p_hi")
        if self.regions.source is not None:
            raise PolicyError("regions.source must be null: no region source exists (ruling 2; a loss-region builder "
                              "needs its own ruling)")
        if self.regions.depth_edges_bound_regions:
            raise PolicyError("depth_edges_bound_regions needs a region source; not available")
        if self.masks.glossy_eval_exclusion.enabled and self.masks.glossy_eval_exclusion.source is None:
            raise PolicyError("glossy_eval_exclusion enabled without a source")
        m = self.masks.thin_shadow_deferral
        if m.enabled and (m.tau is None or not (0 < m.tau)):
            raise PolicyError("mask thin_shadow_deferral: tau required")

    def check_runnable(self) -> None:
        """Schema-valid but not yet buildable options are refused at run time, not at load time."""
        self.validate()
        if not self.geometry_relaxes_alone:
            raise NotImplementedError("geometry_relaxes_alone = false (branch B) is build step 6 (ruling 4)")


def dist_to(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance to the nearest True pixel; inf where mask is empty. Same call as the frozen common.dist_to."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def geom_relaxation(w_geom: np.ndarray, w_min: float = 0.05) -> np.ndarray:
    """R_g = clip((1 - w_geom) / (1 - w_min), 0, 1), float32 (ruling 1)."""
    w = np.asarray(w_geom, np.float32)
    return np.clip((np.float32(1) - w) / np.float32(1 - w_min), 0, 1).astype(np.float32)


def suppressed(graph, r_sub: float) -> np.ndarray:
    """bool (N,): step nodes (p_illum >= 0.5) with a node of p_mat >= 0.5 within r_sub (the subtraction)."""
    mat = graph.raster(graph.labels["p_mat"] >= 0.5, False, bool)
    d = dist_to(mat)[graph.rr, graph.cc]
    return (graph.labels["p_illum"] >= 0.5) & (d <= r_sub)


def unresolved_nodes(graph, r_sub: float) -> np.ndarray:
    """bool (N,): suppressed step nodes that no resolver has adjudicated (ruling 4)."""
    return suppressed(graph, r_sub) & (graph.adjudicated == 0)
