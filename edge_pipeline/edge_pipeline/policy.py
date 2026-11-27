"""Policy schema: maps the edge graph to the loss weight w, the region / group slot and masks. Evidence never decides
anything by itself; the policy is the only place where labels become weights.

WEIGHT (ruling 1, DECISIONS.md 2026-11-26; implemented and parity-tested in Phase 3)
  relax score   s(c) = p_illum(c) * (1 - p_mat(c))  for relax_rule "step_and_not_material". With binary labels this is
                the current set difference: relax iff step evidence AND NOT material.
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
MASKS (bundle outputs; they never change w in this schema version)
  unresolved             nodes where illumination and material evidence conflict (p_illum >= tau and p_mat >= tau,
                         tau 0.5), rasterised to the kernel support (d <= r0 + 3 sigma). In working_default these are
                         the step pixels the set difference removed. [proposal, for schema review]
  glossy_eval_exclusion  pixels excluded from evaluation on glossy surfaces (bare metal / glass). No automatic source
                         exists: source null -> "n/a: no source".
  thin_shadow_deferral   nodes on thin dark bands (walkthrough.thin_of: |s(8)|/|s(2)| < 0.4 at the node, dark band),
                         rasterised as unresolved; deferred = emitted as a mask only. Off in working_default.
                         [proposal, for schema review]
"""

from __future__ import annotations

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
    unresolved: MaskSpec = field(default_factory=lambda: MaskSpec(True, "graph", 0.5))
    glossy_eval_exclusion: MaskSpec = field(default_factory=lambda: MaskSpec(False, None, None))
    thin_shadow_deferral: MaskSpec = field(default_factory=lambda: MaskSpec(False, "step.abs_s2,step.abs_s8", 0.4))


@dataclass(frozen=True)
class PolicyConfig:
    relax_rule: str = "step_and_not_material"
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
        for nm in ("unresolved", "thin_shadow_deferral"):
            m = getattr(self.masks, nm)
            if m.enabled and (m.tau is None or not (0 < m.tau)):
                raise PolicyError(f"mask {nm}: tau required")

    def check_runnable(self) -> None:
        """Schema-valid but not yet buildable options are refused at run time, not at load time."""
        self.validate()
        if not self.geometry_relaxes_alone:
            raise NotImplementedError("geometry_relaxes_alone = false (branch B) is build step 6 (ruling 4)")
