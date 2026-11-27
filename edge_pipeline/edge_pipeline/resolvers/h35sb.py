"""H35-SB as a pass-1 resolver (working_default's only resolver).

Frozen definition: frozen/h29_h35sb/ (glossy_h35sb.py docstring; params.json). H35-SB releases H29 material pixels
within 2 px of a raw step pixel when one neutral offset S per surface (geometry surface x lit-side chroma cluster,
radius 0.05), bounded by the 5th percentile of 0.95 min(A, B), makes the step a pure shadow along the ISD
(S > 0, D(S) < 2, cosine >= 0.5); material pieces < 10 px are then dropped.

On the graph: node p_mat = 1 iff the node is within remove_px (2) of material. H35-SB only lowers p_mat (released
material no longer covers the node). It never touches p_illum, p_geom or p_refl.

Params are the frozen values; the contract test checks them against frozen/h29_h35sb/params.json. run() is Phase 3
(it reads export_fields' h35.material_final, whose Phase 2 gate is bit-equality with glossy_h35sb.run_image).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..registry import register
from ..resolver import Resolver


@dataclass(frozen=True)
class H35SBParams:
    bound_pct: float = 5.0
    shared_s: bool = True
    neutral: bool = True
    tau: float = 2.0
    cos: float = 0.5
    chroma_r: float = 0.05
    n_grid: int = 40
    clip: float = 8.0
    candidates_px: float = 2.0
    min_len: int = 10
    remove_px: float = 2.0
    regions_min_area_frac: float = 0.005


@register
class H35SB(Resolver):
    name = "h35sb"
    version = "1.0.0-frozen-2026-11-15"
    pass_ = "pass1"
    requires = ("step.raw", "mat.edges_h29", "h35.cand", "h35.released", "h35.material_final", "geom.surfaces")
    may_modify = {"p_mat": "down"}
    Params = H35SBParams

    def run(self, graph, evidence, ctx):
        raise NotImplementedError("h35sb.run is built in Phase 3 (adapters and export_fields come first, Phase 2)")
