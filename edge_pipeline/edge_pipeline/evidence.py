"""Evidence channels: what the adapters load from the detector caches, and what resolvers / policy may read.

Every channel has a spec: group, resolution, dtype, channel count, source and whether it is diagnostic only.
Resolutions:
  full      (H, W[, C]) in the image's stored frame
  net       (h, w[, C]) at the geometry network resolution (long side 504). Read-only context; never resampled into w.
  nodes     (N[, C]) aligned with the edge graph's nodes (none defined in schema 0.2; node values are read off full maps)
  surfaces  (S,) per H35-SB surface (indexed by h35.surface)
Sources (approved Phase 0 item 5; DECISIONS.md 2026-11-26):
  export_fields  illumination_edge/export_fields.py (new module, Phase 2): reruns the frozen chain through its
                 public functions and saves the intermediates; gate = final illum / material bit-equal to run_image
  step_raw       the frozen raw step mask (set_config "raw")
  geom_v1_1      the stored geom_v1_1 npz (full-res w is the combined value; network-res channels as stored)
  isd            the stored <stem>_isd.tiff (per-pixel map, read raw as the detectors read it)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import SCHEMA_VERSIONS
from .hashing import array_sha256


@dataclass(frozen=True)
class EvidenceSpec:
    name: str
    group: str            # step | material | h35sb | geometry | isd
    resolution: str       # full | net | nodes | surfaces
    dtype: str            # numpy dtype str
    channels: int         # 1 = (.., ..) / (N,);  3 = trailing axis of 3
    source: str
    description: str
    diagnostic_only: bool = False


def _s(name, group, res, dtype, source, desc, channels=1, diag=False):
    return EvidenceSpec(name, group, res, np.dtype(dtype).str, channels, source, desc, diag)


_SPECS = [
    # ---- step (log luma; edges/step_edges.py at its StepConfig defaults)
    _s("step.raw", "step", "full", bool, "step_raw", "raw step detection (graph nodes), before any subtraction"),
    _s("step.scale", "step", "full", np.uint8, "export_fields", "sigma of origin of each raw pixel (2/4/8/16; 0 = none)"),
    _s("step.abs_s2", "step", "full", np.float32, "export_fields", "|s(2)| at every pixel: log-luma difference 2 sigma either side along the L_sigma gradient (importance.pixel_s)"),
    _s("step.abs_s4", "step", "full", np.float32, "export_fields", "|s(4)| at every pixel (importance.pixel_s)"),
    _s("step.abs_s8", "step", "full", np.float32, "export_fields", "|s(8)| at every pixel (importance.pixel_s)"),
    _s("step.dlogrgb4", "step", "full", np.float32, "export_fields", "sigma-4 log-RGB step at every pixel, bright minus dark side, sampled as step.abs_s4", channels=3),
    # ---- material (log_chromaticity/material_edges.py; H29 per candidates_v2.material_h29)
    _s("mat.fine_D", "material", "full", np.float32, "export_fields", "fine-pass D = hypot(D_mu, D_tex), best of 8 orientations"),
    _s("mat.fine_Dmu", "material", "full", np.float32, "export_fields", "fine-pass chroma-gap term at the winning orientation"),
    _s("mat.fine_Dtex", "material", "full", np.float32, "export_fields", "fine-pass texture term at the winning orientation"),
    _s("mat.fine_theta", "material", "full", np.float32, "export_fields", "fine-pass winning orientation (rad)"),
    _s("mat.coarse_D", "material", "full", np.float32, "export_fields", "coarse-pass D, upsampled as the detector does"),
    _s("mat.coarse_Dmu", "material", "full", np.float32, "export_fields", "coarse-pass chroma-gap term, upsampled"),
    _s("mat.coarse_Dtex", "material", "full", np.float32, "export_fields", "coarse-pass texture term, upsampled"),
    _s("mat.fine_nms", "material", "full", bool, "export_fields", "fine NMS candidates (> lo 2)"),
    _s("mat.coarse_edges", "material", "full", bool, "export_fields", "coarse edges (hysteresis 2 / 4, min length 10)"),
    _s("mat.coarse_support", "material", "full", bool, "export_fields", "coarse support (7x7 dilation of coarse edges)"),
    _s("mat.h29_skip", "material", "full", bool, "export_fields", "H29 pixels outside the coarse support kept by fine strength (float16) >= 8"),
    _s("mat.edges_sm", "material", "full", bool, "export_fields", "material edges at the detector defaults (step - material base)"),
    _s("mat.edges_h29", "material", "full", bool, "export_fields", "H29 material edges (working-default base, before H35-SB)"),
    # ---- H35-SB (glossy_h35sb.sb_material; surfaces = geometry surfaces x lit-side chroma cluster)
    _s("h35.cand", "h35sb", "full", bool, "export_fields", "candidates: H29 material pixels within 2 px of a raw step pixel"),
    _s("h35.surface", "h35sb", "full", np.int32, "export_fields", "surface id of each candidate (-1 elsewhere)"),
    _s("h35.S", "h35sb", "surfaces", np.float32, "export_fields", "fitted neutral offset S per surface"),
    _s("h35.S_bound", "h35sb", "surfaces", np.float32, "export_fields", "surface bound on S (5th pct of 0.95 min(A, B), smallest channel)"),
    _s("h35.D_S", "h35sb", "full", np.float32, "export_fields", "D(S) at each candidate (NaN elsewhere)"),
    _s("h35.cos", "h35sb", "full", np.float32, "export_fields", "direction cosine at each candidate (NaN elsewhere)"),
    _s("h35.released", "h35sb", "full", bool, "export_fields", "candidates released by the S > 0, D(S) < 2, cos >= 0.5 rule"),
    _s("h35.dropped_short", "h35sb", "full", bool, "export_fields", "H29 pixels removed by the < 10 px piece drop after release (not released by the rule)"),
    _s("h35.material_final", "h35sb", "full", bool, "export_fields", "material after release and the < 10 px piece drop (= H29 & ~(released | dropped_short))"),
    _s("h35.illum_final", "h35sb", "full", bool, "export_fields", "frozen working-default illumination mask raw & ~(dist_to(material_final) <= 2) (parity reference only)"),
    # ---- geometry (geom_v1_1; combined value = the stored full-res w)
    _s("geom.w", "geometry", "full", np.float32, "geom_v1_1", "combined geometric weight w (stored float16, read as float32)"),
    _s("geom.surfaces", "geometry", "full", np.int16, "export_fields", "geometry surfaces: make_benchmark.geom_regions(geom.w, 0.005). For H35-SB only; never material regions (ruling 2)"),
    _s("geom.w_net", "geometry", "net", np.float32, "geom_v1_1", "combined weight at network resolution"),
    _s("geom.depth_w_net", "geometry", "net", np.float32, "geom_v1_1", "depth-channel weight"),
    _s("geom.fold_w_net", "geometry", "net", np.float32, "geom_v1_1", "fold-channel weight"),
    _s("geom.laplacian_w_net", "geometry", "net", np.float32, "geom_v1_1", "Laplacian-channel weight"),
    _s("geom.depth_strength", "geometry", "net", np.float32, "geom_v1_1", "depth-channel strength"),
    _s("geom.fold_strength", "geometry", "net", np.float32, "geom_v1_1", "fold-channel strength"),
    _s("geom.laplacian_strength", "geometry", "net", np.float32, "geom_v1_1", "Laplacian-channel strength"),
    _s("geom.depth_edge_mask", "geometry", "net", bool, "geom_v1_1", "accepted depth (occlusion) edges"),
    _s("geom.depth_dZ", "geometry", "net", np.float32, "geom_v1_1", "depth jump (m; inf at sky edges)"),
    _s("geom.n_hat", "geometry", "net", np.float32, "geom_v1_1", "dense unit normals", channels=3),
    _s("geom.sigma_theta", "geometry", "net", np.float32, "geom_v1_1", "normal angular uncertainty"),
    _s("geom.normal_valid", "geometry", "net", bool, "geom_v1_1", "normal validity"),
    _s("geom.sky_mask", "geometry", "net", bool, "geom_v1_1", "sky mask"),
    _s("geom.D", "geometry", "net", np.float32, "geom_v1_1", "metric depth"),
    _s("geom.attribution_net", "geometry", "net", np.uint8, "derived",
       "DIAGNOSTIC ONLY: which channel attains min(depth, fold, laplacian) at network resolution (0 none < 0.5, 1 depth, 2 fold, 3 laplacian)",
       diag=True),
    # ---- ISD
    _s("isd.map", "isd", "full", np.float32, "isd", "per-pixel ISD map as stored (unnormalised, cv2 channel order)", channels=3),
]

EVIDENCE: dict[str, EvidenceSpec] = {s.name: s for s in _SPECS}


class EvidenceError(KeyError):
    pass


class EvidenceStore:
    """Validated, read-only evidence for one image. Arrays are set read-only on insertion."""

    schema = SCHEMA_VERSIONS["evidence"]

    def __init__(self, shape: tuple[int, int], n_nodes: int, net_shape: tuple[int, int] | None = None):
        self.shape, self.n_nodes, self.net_shape = tuple(shape), int(n_nodes), (tuple(net_shape) if net_shape else None)
        self._a: dict[str, np.ndarray] = {}
        self._prov: dict[str, dict] = {}

    def _expected_lead(self, spec: EvidenceSpec) -> tuple | None:
        return {"full": self.shape, "net": self.net_shape, "nodes": (self.n_nodes,), "surfaces": None}[spec.resolution]

    def put(self, name: str, a: np.ndarray, provenance: Mapping) -> None:
        if name not in EVIDENCE:
            raise EvidenceError(f"unknown evidence channel {name}")
        spec = EVIDENCE[name]
        a = np.asarray(a)
        if a.dtype.str != spec.dtype:
            raise EvidenceError(f"{name}: dtype {a.dtype.str}, spec {spec.dtype}")
        lead = self._expected_lead(spec)
        want_nd = (len(lead) if lead is not None else 1) + (1 if spec.channels > 1 else 0)
        if a.ndim != want_nd or (lead is not None and tuple(a.shape[:len(lead)]) != lead) or \
                (spec.channels > 1 and a.shape[-1] != spec.channels):
            raise EvidenceError(f"{name}: shape {a.shape} does not match {spec.resolution} {lead} x {spec.channels}")
        a = a.copy()
        a.setflags(write=False)
        self._a[name] = a
        self._prov[name] = dict(provenance) | {"array_sha256": array_sha256(a)}

    def get(self, name: str) -> np.ndarray:
        if name not in self._a:
            raise EvidenceError(f"evidence {name} not loaded")
        return self._a[name]

    def has(self, name: str) -> bool:
        return name in self._a

    def names(self) -> list[str]:
        return sorted(self._a)

    def provenance(self) -> dict:
        return {k: self._prov[k] for k in sorted(self._prov)}

    def require(self, names) -> None:
        miss = [n for n in names if n not in self._a]
        if miss:
            raise EvidenceError(f"missing evidence {miss}")
