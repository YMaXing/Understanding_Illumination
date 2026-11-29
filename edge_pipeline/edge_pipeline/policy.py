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
  unresolved             (ruling 4) step nodes suppressed by the subtraction that no resolver has adjudicated for
                         p_illum (graph.adjudicated["p_illum"] == 0; "examined, no change" counts as adjudication).
                         A resolver adjudicates only the labels in its may_modify (Phase 2 review ruling 3), so in
                         working_default (H35-SB modifies p_mat only) it is every suppressed step node. Node pixels
                         only; emitted, never changes w. `unresolved_nodes`, implemented here.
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
UNRESOLVED_SOURCE = "graph.adjudicated.p_illum"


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


REGION_SOURCES = (None, "region_builder_v1", "region_builder_v2", "region_builder_v3", "region_builder_v4")
# coverage rule per source (Phase 8a Part A: v2 changes only the coverage rule); merge rule per source (Phase 8b Part G:
# v3 changes only the S2 merge, to greedy additive edge contraction)
COVERAGE_OF_SOURCE = {"region_builder_v1": "v1", "region_builder_v2": "junction_v2", "region_builder_v3": "v1", "region_builder_v4": "v1"}
MERGE_OF_SOURCE = {"region_builder_v1": ("constrained",), "region_builder_v2": ("constrained",), "region_builder_v3": ("gaec",),
                   "region_builder_v4": ("constrained", "tiered")}   # v4: V1 (S1 only, v1 S2) or V2 / V3 (tiered)
V2_FIELDS = ("coverage", "theta_tol_deg", "tangent_half_px")
V3_FIELDS = ("merge_rule", "beta")
V4_FIELDS = ("tier1_dpar", "tier2_step_cov", "step_px", "point_px", "p1_depth_tol", "p2_dist", "p2_angle", "repair", "v3_delta_rho")
# Phase 8e fields: hashed, and written into the region params, only when they differ from these defaults
V5_DEFAULTS = dict(extra_keep="none", depth_keep_delta=1.0, depth_keep_bound=False, score_model="", score_fpr=0.05,
                   order="tiers", repair_mode="cycle", link=False, link_delta=0.5, link_tau_c=2.0, link_method="average",
                   link_dpar_same=0.1, score_gamma=0.0, score_cache_sha256="")
GEOMETRY_SOURCES = ("geom_v1_1", "geom_v1_1_nolap")


@dataclass(frozen=True)
class RegionBuilderParams:
    """Region builder spec v1 (DECISIONS.md 2026-11-27). All parameters live in the policy. Hashed only when
    regions.source is set (config.hash_payload), so a config without regions hashes as before."""
    version: str = "1.0"
    # S1 units (cached; tools/s1_worker.py)
    h: float = 0.5                      # h-minima depth, threshold units of f = max(D_fine / 2, r4 / tau_step)
    min_marker_area: int = 16           # px; marker plateaus (lakes of depth h) smaller than this are dropped
    # boundary vote
    tau_mat: float = 0.5
    r_b: float = 2.0
    L_min: int = 16
    phi: float = 0.5
    gamma_construction: str = "lower_id_side_4nbr"
    # S2 merge
    appearance_veto: bool = True
    veto_threshold: float = 2.0         # material_edges.detect lo
    alpha: float = 0.06                 # material_edges D_mu
    floor: float = 0.03
    texture_term: str = "inplane_var"   # "inplane_var" (T in the D_mu denominator) | "none"; no D_tex term
    level_stat: str = "median_core"
    isd_stat: str = "median_core"
    core_band_px: float = 2.0           # statistics exclude pixels within this of an S1 unit crack
    min_core_px: int = 10
    # material-loss masks
    band_px: float = 2.0
    A_min_frac: float = 0.0005
    sat_threshold: float = 65000.0      # any channel >= this is saturated (common.SAT, material_edges' validity bound)
    # region builder v2 (Phase 8a Part A, junction-aware coverage; DECISIONS.md "Phase 8a (parallel)"). Hashed, and
    # written into the region params, only when coverage is not "v1", so every v1 hash is unchanged.
    coverage: str = "v1"                # "v1" | "junction_v2"
    theta_tol_deg: float = 30.0         # max angle between a covering node's contour (mat.fine_theta + 90°) and Γ's tangent
    tangent_half_px: int = 3            # Γ's local tangent: PCA of the Γ_uv pixels within ± this (Chebyshev) of p
    # region builder v3 (Phase 8b Part G, cost-based S2 merge; DECISIONS.md "Phase 8b (parallel)"). Hashed, and written
    # into the region params, only when merge_rule is not "constrained", so every v1 / v2 hash is unchanged.
    merge_rule: str = "constrained"     # "constrained" (spec v1) | "gaec" (greedy additive edge contraction)
    beta: float = 1.0                   # gaec: net cost c = A − beta·R
    # region builder v4 (Phase 8d, revised scope; regions_v4.py). s1_tau_g selects the V1 S1 caches (hashed only when set);
    # the tiered-merge fields are hashed only when merge_rule is "tiered".
    s1_tau_g: Optional[float] = None    # V1: f = max(D_fine/2, r4/tau_step, g_L/tau_g); None = the v1 S1 caches
    tier1_dpar: float = 0.1             # tier 1: |Δ_raw·n̄| bound (log units)
    tier2_step_cov: float = 0.5         # tier 2: step-covered share of the boundary
    step_px: float = 2.0                # step coverage: Γ pixel within this of a relaxed illumination node
    point_px: float = 4.0               # a Q2 contour point within this of a boundary's Γ belongs to that boundary
    p1_depth_tol: float = 0.3
    p2_dist: float = 5.0
    p2_angle: float = 20.0
    repair: bool = True
    v3_delta_rho: Optional[float] = None   # V3 (None = V2)
    # Phase 8e (regions_v5.py, regions_v4.py): extra keep-split rules, the restricted repair, ratio-gated linking.
    extra_keep: str = "none"            # "none" | "depth" (Part A) | "score" (Part C)
    depth_keep_delta: float = 1.0
    depth_keep_bound: bool = False
    score_model: str = ""               # "lr" | "gbt" (outputs/phase8e/score/model_<name>.json)
    score_fpr: float = 0.05
    order: str = "tiers"                # tiered merge: "tiers" (8d V2) | "v1" (v1's ascending D_mu; Part B)
    repair_mode: str = "cycle"          # "cycle" (8d V2) | "p2_only" (Part B)
    link: bool = False                  # Part D
    link_delta: float = 0.5
    link_tau_c: float = 2.0
    link_method: str = "average"
    link_dpar_same: float = 0.1
    # Phase 8f Part C: the score as a soft cost in the cost-based merger (merge_rule gaec): c = A − beta·R − score_gamma·T,
    # T_uv = step-evidenced length × the boundary's contour logit (outputs/phase8f/cscores)
    score_gamma: float = 0.0
    score_cache_sha256: str = ""        # SHA-256 of outputs/phase8f/cscores/thresholds.json (its manifest pins every per-image file)


@dataclass(frozen=True)
class RegionConfig:
    source: Optional[str] = None
    depth_edges_bound_regions: bool = False
    builder: RegionBuilderParams = field(default_factory=RegionBuilderParams)


@dataclass(frozen=True)
class MaskSpec:
    enabled: bool = False
    source: Optional[str] = None
    tau: Optional[float] = None


@dataclass(frozen=True)
class MasksConfig:
    unresolved: MaskSpec = field(default_factory=lambda: MaskSpec(True, UNRESOLVED_SOURCE, None))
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
    # false: w = clip(T(R_i), w_min, 1), geometry never relaxes (illum_only configs). Hashed only when false.
    geometry_term: bool = True
    # which stored geometry weight feeds T(R_g): geom_v1_1 (the stored w) or geom_v1_1_nolap (depth + fold only, the
    # export-only recomputation in outputs/geom_nolap; Phase 7 ruling 1). Hashed only when not the default.
    geometry_source: str = "geom_v1_1"
    # Phase 8g Part 0: the name of a resolver whose examined p_illum nodes are exempt from the subtraction (they relax
    # although material evidence lies within r_sub; their p_mat is unchanged). Hashed only when not empty.
    lift_subtraction: str = ""
    # Phase 8i A2: step nodes on a step contour (the graph's 8-connected step.raw component) shorter than this many
    # pixels get a = 0 (do not relax). 0 = off. Hashed only when set.
    min_relax_len: int = 0
    # Phase 8j: "adaptive" = the pinned scale-adaptive band (METRICS.md "Phase 8j" Part 3): per node σ*_node from the band
    # cache pinned by band_cache_sha256 (aux_inputs.policy_aux); per contour σ* = median over its relaxed nodes; full
    # relax to σ*, cut-off σ* + 2, dilation path. Hashed only when not "fixed".
    band: str = "fixed"
    band_cache_sha256: str = ""
    # Phase 8j B3: "occlusion" = the DA3 occlusion mask (nearest-upsampled) is added to the material evidence of the
    # subtraction (weight level; not graph nodes, regions unchanged). Hashed only when set.
    extra_material: str = ""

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
        if self.band not in ("fixed", "adaptive") or (self.band == "adaptive" and not self.band_cache_sha256):
            raise PolicyError("band must be 'fixed' or 'adaptive' (adaptive needs band_cache_sha256)")
        if self.extra_material not in ("", "occlusion"):
            raise PolicyError("extra_material must be '' or 'occlusion'")
        if self.geometry_source not in GEOMETRY_SOURCES:
            raise PolicyError(f"geometry_source must be one of {GEOMETRY_SOURCES}")
        if self.regions.source not in REGION_SOURCES:
            raise PolicyError(f"regions.source must be one of {REGION_SOURCES}")
        if self.regions.source is not None and COVERAGE_OF_SOURCE[self.regions.source] != self.regions.builder.coverage:
            raise PolicyError(f"{self.regions.source} needs builder.coverage {COVERAGE_OF_SOURCE[self.regions.source]}")
        if self.regions.source is not None and self.regions.builder.merge_rule not in MERGE_OF_SOURCE[self.regions.source]:
            raise PolicyError(f"{self.regions.source} needs builder.merge_rule in {MERGE_OF_SOURCE[self.regions.source]}")
        if self.regions.builder.s1_tau_g is not None and self.regions.source != "region_builder_v4":
            raise PolicyError("s1_tau_g needs region_builder_v4")
        if self.regions.builder.score_gamma and not (self.regions.builder.merge_rule == "gaec" and self.regions.builder.score_cache_sha256):
            raise PolicyError("score_gamma needs merge_rule gaec and score_cache_sha256")
        if self.regions.depth_edges_bound_regions and self.regions.source is None:
            raise PolicyError("depth_edges_bound_regions needs a region source")
        b = self.regions.builder
        if not (b.h > 0 and b.min_marker_area >= 1 and 0 < b.tau_mat <= 1 and b.r_b >= 0 and b.L_min >= 1
                and 0 < b.phi <= 1 and b.veto_threshold > 0 and b.A_min_frac >= 0 and b.band_px >= 1 and b.core_band_px >= 1):
            raise PolicyError("regions.builder: parameter out of range")
        if b.texture_term not in ("inplane_var", "none") or b.level_stat != "median_core" or b.isd_stat != "median_core" \
                or b.gamma_construction != "lower_id_side_4nbr":
            raise PolicyError("regions.builder: unknown statistic / construction")
        if self.masks.glossy_eval_exclusion.enabled and self.masks.glossy_eval_exclusion.source is None:
            raise PolicyError("glossy_eval_exclusion enabled without a source")
        m = self.masks.thin_shadow_deferral
        if m.enabled and (m.tau is None or not (0 < m.tau)):
            raise PolicyError("mask thin_shadow_deferral: tau required")
        if self.masks.unresolved.enabled and self.masks.unresolved.source != UNRESOLVED_SOURCE:
            raise PolicyError(f"mask unresolved: source must be {UNRESOLVED_SOURCE}")

    def check_runnable(self) -> None:
        """Schema-valid but not yet buildable options are refused at run time, not at load time."""
        self.validate()
        if not self.geometry_relaxes_alone:
            raise NotImplementedError("geometry_relaxes_alone = false (branch B) is build step 6 (ruling 4)")
        if self.masks.thin_shadow_deferral.enabled:
            raise NotImplementedError("thin_shadow_deferral: its consumer is named when it is switched on (ruling 5)")
        if self.masks.glossy_eval_exclusion.enabled:
            raise NotImplementedError("glossy_eval_exclusion: no source exists")


def dist_to(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance to the nearest True pixel; inf where mask is empty. Same call as the frozen common.dist_to."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def geom_relaxation(w_geom: np.ndarray, w_min: float = 0.05) -> np.ndarray:
    """R_g = clip((1 - w_geom) / (1 - w_min), 0, 1), float32 (ruling 1)."""
    w = np.asarray(w_geom, np.float32)
    return np.clip((np.float32(1) - w) / np.float32(1 - w_min), 0, 1).astype(np.float32)


def suppressed(graph, r_sub: float, extra: np.ndarray | None = None) -> np.ndarray:
    """bool (N,): step nodes (p_illum >= 0.5) with a node of p_mat >= 0.5 (or, with extra, a pixel of that raster) within
    r_sub (the subtraction)."""
    mat = graph.raster(graph.labels["p_mat"] >= 0.5, False, bool)
    if extra is not None:
        mat = mat | extra
    d = dist_to(mat)[graph.rr, graph.cc]
    return (graph.labels["p_illum"] >= 0.5) & (d <= r_sub)


def lifted(graph, module: str) -> np.ndarray:
    """bool (N,): nodes whose p_illum adjudication was last recorded by `module` (any version), as examined."""
    if not module:
        return np.zeros(graph.n, bool)
    tags = [i for i, t in enumerate(graph.prov_table) if t.startswith(f"{module}@") and t.endswith(":examined")]
    return np.isin(graph.adjudicated["p_illum"], tags) if tags else np.zeros(graph.n, bool)


def effective_suppressed(graph, cfg, aux: dict | None = None) -> np.ndarray:
    """The subtraction as the policy applies it: suppressed() (with cfg.extra_material's raster from aux), minus the nodes
    lifted by cfg.lift_subtraction."""
    extra = None
    if cfg.extra_material:
        if not aux or aux.get("extra_material") is None:
            raise PolicyError("extra_material needs aux['extra_material'] (aux_inputs.policy_aux)")
        extra = aux["extra_material"]
    return suppressed(graph, cfg.r_sub, extra) & ~lifted(graph, cfg.lift_subtraction)


def illum_a(graph, cfg, aux: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(a, sup): the evidence ramp per node after the subtraction (with any lift) and, with cfg.min_relax_len, zero on
    step nodes whose step contour is shorter than it. Shared by evaluate and the harness."""
    sup = effective_suppressed(graph, cfg, aux)
    a = evidence_ramp(np.where(sup, np.float32(0), graph.labels["p_illum"]).astype(np.float32), cfg.weight.evidence_ramp)
    if cfg.min_relax_len:
        short = graph.src["step"] & (graph.node_len("step") < int(cfg.min_relax_len))
        a = np.where(short, np.float32(0), a).astype(np.float32)
    return a, sup


def unresolved_nodes(graph, r_sub: float) -> np.ndarray:
    """bool (N,): suppressed step nodes that no resolver has adjudicated for p_illum (ruling 4; Phase 2 review ruling 3)."""
    return suppressed(graph, r_sub) & (graph.adjudicated["p_illum"] == 0)


# ---------------------------------------------------------------- weight (ruling 1, 2026-11-26)
def kernel(d, r0: float, sigma: float) -> np.ndarray:
    """k(d) = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma, else 0, float32. The operation order and dtypes
    are those of the frozen candidates_v2.w_illum, so the binary-a path is bit-exact with it."""
    d = np.asarray(d, np.float32)
    r0, sigma = float(r0), float(sigma)
    return np.where(d <= r0 + 3 * sigma, np.exp(-np.maximum(d - r0, 0) ** 2 / (2 * sigma ** 2)), 0).astype(np.float32)


def relax_score(graph, r_sub: float) -> np.ndarray:
    """s (N,) float32 = p_illum * [not suppressed] (relax_rule step_and_not_material)."""
    return np.where(suppressed(graph, r_sub), np.float32(0), graph.labels["p_illum"]).astype(np.float32)


def evidence_ramp(s: np.ndarray, ramp: EvidenceRamp) -> np.ndarray:
    lo, hi = float(ramp.p_lo), float(ramp.p_hi)
    return np.clip((np.asarray(s, np.float32) - lo) / (hi - lo), 0, 1).astype(np.float32)


def illum_relaxation_edt(a_map: np.ndarray, r0: float, sigma: float) -> np.ndarray:
    """Binary-a path: R_i = k(d), d = Euclidean distance to {a = 1} (cv2 DIST_MASK_PRECISE, as the frozen code)."""
    if not np.all((a_map == 0) | (a_map == 1)):
        raise PolicyError("the EDT path needs binary a")
    m = a_map == 1
    if not m.any():
        return np.zeros(a_map.shape, np.float32)
    return kernel(dist_to(m), r0, sigma)


ADAPTIVE_SIGMAS = (2.0, 4.0, 8.0, 16.0)


ADAPTIVE_KSIGMA = 2.0 / 3.0       # Phase 8j reading of the pinned band (see adaptive_kernel); 1.0 = the literal "/ 2"


def adaptive_kernel(d, r: float, ksigma: float = ADAPTIVE_KSIGMA) -> np.ndarray:
    """The pinned scale-adaptive band (METRICS.md "Phase 8j", Part 3): k = 1 for d ≤ r, exp(−(d − r)² / (2 ksigma²)) for
    r < d ≤ r + 2, 0 beyond; float32. The pinned text writes the exponent as −(d − r)²/2 (ksigma = 1), but its own gate
    (σ* = 2 everywhere equals the Phase 8i narrow-band bundles bit for bit) holds only with ksigma = 2/3, the 8i kernel
    (r0 = 2, cut-off 4 = r0 + 3σ); ksigma = 2/3 is used, the literal form is kept for the check against 7g."""
    d = np.asarray(d, np.float32)
    r, ksigma = float(r), float(ksigma)
    return np.where(d <= r + 2, np.exp(-np.maximum(d - r, 0) ** 2 / (2 * ksigma ** 2)), 0).astype(np.float32)


def contour_sigma(graph, a: np.ndarray, node_sigma: np.ndarray) -> np.ndarray:
    """Per node: its step contour's σ* = the median of σ*_node over the contour's relaxed nodes (a = 1), ties (even
    counts) to the smaller σ; a contour whose relaxed nodes carry no σ*_node gets 2. 0 where the node does not relax."""
    on = (a == 1) & graph.src["step"]
    cid = graph.contour_id["step"]
    out = np.zeros(graph.n, np.float32)
    idx = np.flatnonzero(on)
    if not len(idx):
        return out
    order = idx[np.argsort(cid[idx], kind="stable")]
    c_sorted = cid[order]
    starts = np.flatnonzero(np.r_[True, c_sorted[1:] != c_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s0, e0 in zip(starts, ends):
        nodes = order[s0:e0]
        v = np.sort(node_sigma[nodes][np.isfinite(node_sigma[nodes])])
        out[nodes] = v[(len(v) - 1) // 2] if len(v) else 2.0
    return out


def illum_relaxation_adaptive(graph, a: np.ndarray, node_sigma: np.ndarray, ksigma: float = ADAPTIVE_KSIGMA) -> np.ndarray:
    """General (dilation) path of the pinned band: R(x) = max over relaxed nodes c of k_c(|x − c|), k_c with r = c's
    contour σ*."""
    if node_sigma is None or node_sigma.shape != a.shape:
        raise PolicyError("the adaptive band needs one σ*_node per node")
    if not np.all((a == 0) | (a == 1)):
        raise PolicyError("the adaptive band needs binary a")
    rs = contour_sigma(graph, a, node_sigma)
    H, W = graph.shape
    out = np.zeros((H, W), np.float32)
    for r in np.unique(rs[a == 1]):
        a_map = graph.raster(((a == 1) & (rs == r)).astype(np.float32))
        Rr = int(np.floor(float(r) + 2))
        pad = np.pad(a_map, Rr)
        for dy in range(-Rr, Rr + 1):
            for dx in range(-Rr, Rr + 1):
                kv = adaptive_kernel(np.float32(np.hypot(dy, dx)), r, ksigma)
                if kv == 0:
                    continue
                np.maximum(out, kv * pad[Rr + dy:Rr + dy + H, Rr + dx:Rr + dx + W], out=out)
    return out


def illum_R(graph, a: np.ndarray, cfg, aux: dict | None = None, path: str = "edt") -> np.ndarray:
    """R_i for the policy's band: the frozen fixed band (EDT or dilation path) or the adaptive one."""
    wc = cfg.weight
    if cfg.band == "adaptive":
        return illum_relaxation_adaptive(graph, a, (aux or {}).get("node_sigma"))
    a_map = graph.raster(a)
    if path == "edt":
        return illum_relaxation_edt(a_map, wc.r0, wc.sigma)
    if path == "dilation":
        return illum_relaxation_dilation(a_map, wc.r0, wc.sigma)
    raise PolicyError(f"unknown path {path}")


def illum_relaxation_dilation(a_map: np.ndarray, r0: float, sigma: float) -> np.ndarray:
    """General path: R_i(x) = max_c a(c) k(|x - c|), a grey dilation of a over the disk |x - c| <= r0 + 3 sigma."""
    a_map = np.asarray(a_map, np.float32)
    H, W = a_map.shape
    sup = float(r0) + 3 * float(sigma)
    R = int(np.floor(sup))
    pad = np.pad(a_map, R)
    out = np.zeros((H, W), np.float32)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            kv = kernel(np.float32(np.hypot(dy, dx)), r0, sigma)
            if kv == 0:
                continue
            np.maximum(out, kv * pad[R + dy:R + dy + H, R + dx:R + dx + W], out=out)
    return out


def transfer(R: np.ndarray, gamma: float, w_min: float) -> np.ndarray:
    """T(R) = 1 - (1 - w_min)(1 - (1 - R)^gamma) on R clipped to [0, 1]; gamma = 1 is the frozen expression 1 - (1 - w_min) R."""
    R = np.clip(np.asarray(R, np.float32), 0, 1).astype(np.float32)
    w_min = float(w_min)
    if float(gamma) == 1.0:
        return (1 - (1 - w_min) * R).astype(np.float32)
    return (1 - (1 - w_min) * (1 - (1 - R) ** np.float32(gamma))).astype(np.float32)


def geom_term(w_geom: np.ndarray, gamma: float, w_min: float) -> np.ndarray:
    """T_geom(R_g). gamma = 1 is special-cased to clip(w_geom, w_min, 1), which T(R_g) equals in exact arithmetic, so
    that w at gamma = 1 is the frozen w_union bit for bit."""
    w_geom = np.asarray(w_geom, np.float32)
    if float(gamma) == 1.0:
        return np.clip(w_geom, float(w_min), 1).astype(np.float32)
    return transfer(geom_relaxation(w_geom, w_min), gamma, w_min)


@dataclass
class PolicyOutput:
    w: np.ndarray                 # float32 (H, W) in [w_min, 1]
    w_illum_term: np.ndarray      # T_illum(R_i)
    w_geom_term: np.ndarray       # T_geom(R_g)
    R_i: np.ndarray               # float32 (H, W)
    a: np.ndarray                 # float32 (N,) evidence ramp per node
    relaxed: np.ndarray           # bool (H, W): node pixels with a = 1 (the illumination node set)
    suppressed: np.ndarray        # bool (N,)
    masks: dict                   # name -> bool (H, W), emitted masks only
    mask_status: dict             # name -> "emitted" | "disabled" | "n/a: no source"
    path: str                     # "edt" or "dilation"
    group_ids: Optional[np.ndarray] = None
    group_source: Optional[str] = None


def _status(m: MaskSpec) -> str:
    return "emitted" if m.enabled else (NO_MASK_SOURCE if m.source is None else "disabled")


def evaluate(graph, w_geom: np.ndarray, cfg: PolicyConfig, path: str = "auto", aux: dict | None = None) -> PolicyOutput:
    """The graph and the stored geometry weight -> w, its two terms and the masks. path: "auto" (EDT when a is binary,
    else dilation), "edt" or "dilation". aux: per-image inputs for the adaptive band / extra material (aux_inputs)."""
    cfg.check_runnable()
    wc = cfg.weight
    if tuple(w_geom.shape) != tuple(graph.shape):
        raise PolicyError("w_geom shape differs from the graph")
    a, sup = illum_a(graph, cfg, aux)
    binary = bool(np.all((a == 0) | (a == 1)))
    use = ("edt" if binary else "dilation") if path == "auto" else path
    if use not in ("edt", "dilation"):
        raise PolicyError(f"unknown path {path}")
    R_i = illum_R(graph, a, cfg, aux, use)
    g_i, g_g = wc.gammas()
    t_i = transfer(R_i, g_i, wc.w_min)
    t_g = geom_term(w_geom, g_g, wc.w_min) if cfg.geometry_term else np.ones(t_i.shape, np.float32)
    w = np.clip(np.minimum(t_i, t_g), float(wc.w_min), 1).astype(np.float32)
    status = {"unresolved": _status(cfg.masks.unresolved), "glossy_eval_exclusion": _status(cfg.masks.glossy_eval_exclusion),
              "thin_shadow_deferral": _status(cfg.masks.thin_shadow_deferral)}
    masks = {}
    if cfg.masks.unresolved.enabled:
        masks["unresolved"] = graph.raster(sup & (graph.adjudicated["p_illum"] == 0), False, bool)
    return PolicyOutput(w, t_i, t_g, R_i, a, graph.raster(a == 1, False, bool), sup, masks, status, use)
