"""H35-SB as a pass-1 resolver (working_default's only resolver).

Frozen definition: frozen/h29_h35sb/ (glossy_h35sb.py docstring; params.json). H35-SB releases H29 material pixels
within 2 px of a raw step pixel when one neutral offset S per surface (geometry surface x lit-side chroma cluster,
radius 0.05), bounded by the 5th percentile of 0.95 min(A, B), makes the step a pure shadow along the ISD
(S > 0, D(S) < 2, cosine >= 0.5); material pieces < 10 px are then dropped.

On the graph (adapter): p_mat = 1 at the H29 material nodes. H35-SB only lowers p_mat; it never touches p_illum,
p_geom or p_refl. Two tagged deltas (Phase 2 review ruling 2, DECISIONS.md 2026-11-27), so attribution prices each:
  release     p_mat -> 0 at candidates with S(surface) > 0, D(S) < tau and cos >= cos (release_sb's rule)
  piece_drop  p_mat -> 0 at the material nodes left in 8-connected pieces < min_len after release
              (walkthrough_h35.released_material)
Both sets are re-derived from the exported per-candidate evidence (h35.surface, h35.S, h35.D_S, h35.cos) on the graph's
current material set {p_mat >= 0.5}. When that set is H29 (working_default), run refuses unless they equal the exported
h35.released / h35.dropped_short and H29 minus both equals h35.material_final (whose Phase 2 gate is bit-equality with
glossy_h35sb.run_image).
Examined (ruling 3): the candidate nodes plus the dropped-piece nodes, adjudicated for p_mat only (its may_modify).
Per-contour log: one entry per H29 (mat) contour with an examined node.

Params are the frozen values; the contract test checks them against frozen/h29_h35sb/params.json.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..graph import ContourLog, ContractError, Delta, contour_labels
from ..registry import register
from ..resolver import Resolver, ResolverResult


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


class H35SBConsistencyError(ContractError):
    """The re-derived release / piece-drop sets differ from the exported ones."""


@register
class H35SB(Resolver):
    name = "h35sb"
    version = "1.0.0-frozen-2026-11-15"
    pass_ = "pass1"
    requires = ("mat.edges_h29", "h35.cand", "h35.surface", "h35.S", "h35.D_S", "h35.cos", "h35.released",
                "h35.dropped_short", "h35.material_final")
    may_modify = {"p_mat": "down"}
    # change dependencies (Phase 4 review ruling 2): piece_drop removes only fragments the release creates, so it cannot
    # exist without release; the harness gives it no "alone" price and no interaction row
    change_requires = {"piece_drop": ("release",)}
    Params = H35SBParams

    def sets(self, graph, evidence):
        """(release, piece_drop, cand) as bool (H, W) rasters, re-derived from the evidence on the graph's material."""
        P = self.params
        cand = evidence.get("h35.cand")
        surf, S = evidence.get("h35.surface"), evidence.get("h35.S")
        D, cs = evidence.get("h35.D_S"), evidence.get("h35.cos")
        S_px = np.full(cand.shape, np.nan, np.float32)
        on = cand & (surf >= 0)
        if (cand & (surf < 0)).any() or (surf[~cand] >= 0).any():
            raise ContractError("h35sb: h35.surface must be >= 0 exactly at the candidates")
        S_px[on] = S[surf[on]]
        with np.errstate(invalid="ignore"):
            release = cand & (S_px > 0) & (D < P.tau) & (cs >= P.cos)
        material = graph.raster(graph.labels["p_mat"] >= 0.5, False, bool)
        rest = material & ~release
        lab, ln = contour_labels(rest)
        piece_drop = rest & (lab >= 0) & (ln[np.maximum(lab, 0)] < P.min_len)
        return release, piece_drop, cand

    def run(self, graph, evidence, ctx):
        release, piece_drop, cand = self.sets(graph, evidence)
        h29 = evidence.get("mat.edges_h29")
        material = graph.raster(graph.labels["p_mat"] >= 0.5, False, bool)
        if np.array_equal(material, h29):
            bad = [nm for nm, mine, ref in (("release", release, evidence.get("h35.released")),
                                            ("piece_drop", piece_drop, evidence.get("h35.dropped_short")),
                                            ("final", h29 & ~(release | piece_drop), evidence.get("h35.material_final")))
                   if not np.array_equal(mine, ref)]
            if bad:
                raise H35SBConsistencyError(f"h35sb {ctx.stem}: re-derived {bad} differ from the export")
        node = lambda m: np.flatnonzero(m[graph.rr, graph.cc]).astype(np.int64)
        pm = graph.labels["p_mat"]
        deltas = []
        for tag, m in (("release", release), ("piece_drop", piece_drop)):
            idx = node(m)
            deltas.append(Delta(self.name, self.version, "p_mat", idx, pm[idx].copy(), np.zeros(len(idx), np.float32), tag))
        examined = node(cand | piece_drop)
        if not np.all(graph.src["mat"][examined]):
            raise ContractError("h35sb: examined nodes must be material nodes")
        cid = graph.contour_id["mat"]
        n_rel = np.bincount(cid[deltas[0].idx], minlength=len(graph.contour_len["mat"]))
        n_drop = np.bincount(cid[deltas[1].idx], minlength=len(graph.contour_len["mat"]))
        n_cand = np.bincount(cid[node(cand)], minlength=len(graph.contour_len["mat"]))
        n_ex = np.bincount(cid[examined], minlength=len(graph.contour_len["mat"]))
        log = tuple(ContourLog(self.name, "mat", int(k), int(n_rel[k] + n_drop[k]),
                               dict(n_nodes=int(graph.contour_len["mat"][k]), n_cand=int(n_cand[k]), n_release=int(n_rel[k]),
                                    n_piece_drop=int(n_drop[k])))
                    for k in np.flatnonzero(n_ex))
        return ResolverResult(tuple(deltas), log, examined)
