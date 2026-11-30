"""One image through the pipeline: adapters -> pass-1 resolvers (config order) -> policy. The bundle writer (Phase 4)
wraps this; Phase 3 uses it for the working_default parity gate.

`variant` recomputes the policy with a subset of the applied deltas (by module and tag), for attribution: the deltas
kept are re-applied in their original order to the adapter graph, so every kept delta's old values still hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import adapters as AD
from . import policy as PO
from . import registry as RG
from .config import PipelineConfig, config_hash
from .graph import EdgeGraph, apply_deltas, delta_hash
from .resolver import ResolverResult, RunContext


@dataclass
class Step:
    name: str
    version: str
    may_modify: dict
    result: ResolverResult


@dataclass
class PipelineRun:
    stem: str
    config_hash: str
    graph0: EdgeGraph            # adapter graph
    graph: EdgeGraph             # after pass 1
    steps: list[Step]
    out: PO.PolicyOutput
    provenance: dict
    w_geom: np.ndarray = field(repr=False, default=None)
    regions: object = field(repr=False, default=None)          # regions.RegionOutput when the policy has a region source
    isd: np.ndarray = field(repr=False, default=None)          # adapters.isd_field: the detector's ISD, unit, positive sum
    aux: dict = field(repr=False, default=None)                # aux_inputs.policy_aux (Phase 8j), None for earlier policies

    @property
    def deltas(self):
        return [d for s in self.steps for d in s.result.deltas]

    def hashes(self) -> dict:
        from .hashing import array_sha256
        return dict(graph=self.graph.content_hash(), deltas=delta_hash(self.deltas), w=array_sha256(self.out.w))

    def variant(self, keep, cfg: PipelineConfig, path: str = "auto") -> PO.PolicyOutput:
        """Policy output with only the deltas for which keep(module, tag) is true (adjudication as in the full run)."""
        g = self.graph0
        for s in self.steps:
            ds = [d for d in s.result.deltas if keep(d.module, d.tag)]
            g = apply_deltas(g, ds, s.may_modify, s.result.examined, s.name, s.version)
        return PO.evaluate(g, self.w_geom, cfg.policy, path, self.aux)


def run(cfg: PipelineConfig, setname: str, stem: str, path: str = "auto") -> PipelineRun:
    cfg.validate()
    ev, g0, prov = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
    plan = RG.build_plan(cfg)
    ctx = RunContext(stem, prov["inputs"]["image"], g0.shape)
    g, steps = g0, []
    g_reg, after_nonreg = g0, False             # the graph the region builder sees: before resolvers with affects_regions False
    for r in plan.pass1:
        g, res = r.apply(g, ev, ctx)
        steps.append(Step(r.name, r.version, dict(r.may_modify), res))
        if getattr(r, "affects_regions", True):
            if after_nonreg:
                raise ValueError(f"{r.name}: a resolver that does not affect regions must come last in pass 1")
            g_reg = g
        else:
            after_nonreg = True
    w_geom = ev.get("geom.w")
    if cfg.policy.geometry_source == "geom_v1_1_nolap":
        w_geom, prov = nolap_geometry(stem, prov)
    from .aux_inputs import policy_aux
    aux = policy_aux(cfg.policy, setname, stem, g, ev)
    out = PO.evaluate(g, w_geom, cfg.policy, path, aux)
    reg = None
    if cfg.policy.regions.source is not None:
        reg = build_regions(cfg, setname, stem, ev, g_reg, prov, out)
        out.group_ids, out.group_source = reg.group_ids, cfg.policy.regions.source
    return PipelineRun(stem, config_hash(cfg), g0, g, steps, out, prov, w_geom, reg, AD.isd_field(ev.get("isd.map")), aux)


def nolap_geometry(stem: str, prov: dict):
    """The Laplacian-free stored-frame geometry weight (tools/geom_nolap_worker.py), checked against this run's own geom
    input (same geom_v1_1 npz) and its own file SHA-256; float16 read as float32 (exact). Returns (w, provenance)."""
    import json
    from . import sources as SRC
    from .hashing import file_sha256
    d = SRC.OUT / "geom_nolap"
    key = json.loads((d / f"{stem}.json").read_text())
    if key["inputs"]["geom_npz"] != prov["inputs"]["geom"] or not key["gate_full_w_equal"]:
        raise ValueError(f"{stem}: geom_nolap was built from another geometry file, or its gate failed")
    if file_sha256(d / f"{stem}.npz") != key["npz_sha256"]:
        raise ValueError(f"{stem}: geom_nolap file differs from its key")
    with np.load(d / f"{stem}.npz") as z:
        w = z["w"].astype(np.float32)
    prov = dict(prov, inputs=dict(prov["inputs"]) | {"geom_w_nolap": key["npz_sha256"]})
    return w, prov


def region_inputs(setname: str, stem: str, ev, g, prm):
    """(image arrays for the statistics, final material mask, occlusion edges, sky), all at full resolution."""
    from . import regions as RE
    from . import sources as SRC
    SRC.ie_path()
    import common as C
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    im = RE.Image(img, C.unit(ev.get("isd.map").astype(np.float64)), C.ME.estimate_noise(img), prm.sat_threshold)
    mat = g.raster(g.labels["p_mat"] >= prm.tau_mat, False, bool)
    occ = RE.upsample_nearest(ev.get("geom.depth_edge_mask"), g.shape)
    sky = RE.upsample_nearest(ev.get("geom.sky_mask"), g.shape)
    return im, mat, occ, sky


def build_regions(cfg: PipelineConfig, setname: str, stem: str, ev, g, prov, out=None):
    """Region builder spec v1 on the pass-1 graph (S1 from the cache, checked against this run's input SHA-256s)."""
    from . import regions as RE
    rc = cfg.policy.regions
    if rc.source not in RE.SOURCES:
        raise ValueError(f"unknown region source {rc.source}")
    prm = rc.builder
    units, key = RE.load_s1(stem, prm, prov["inputs"])
    im, mat, occ, sky = region_inputs(setname, stem, ev, g, prm)
    theta = ev.get("mat.fine_theta") if prm.coverage != "v1" else None
    extra = None
    if prm.merge_rule == "tiered" or prm.extra_keep != "none" or prm.link or prm.score_gamma:   # Phase 8d-8f inputs
        from .regions_v4 import load_rho
        extra = dict(relaxed=out.relaxed, h29=ev.get("mat.edges_h29"), rho=load_rho(stem), ev=ev, stem=stem)
    return RE.build(units, mat, occ, sky, im, prm, rc.depth_edges_bound_regions, key, theta=theta, extra=extra)
