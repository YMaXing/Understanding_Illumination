"""Adapters: detector caches -> evidence store -> edge graph (ruling 2, DECISIONS.md 2026-11-27).

Inputs per image (all read-only):
  step_raw       the frozen raw step mask (set_config "raw" folder, key illum)
  export_fields  illumination_edge/outputs/export_fields/<stem>.npz (the 42; the 38: outputs/fresh38/export_fields; with
                 .json holding its gate); written by
                 illumination_edge/export_fields.py, whose gate is bit-equality with glossy_h35sb.run_image
  geom_v1_1      the stored <stem>.npz (set_config "geom" folder)
  isd            the stored <stem>_isd.tiff, read raw (cv2 IMREAD_UNCHANGED), as the detectors read it
Graph semantics:
  nodes   raw step pixels U H29 material pixels (export mat.edges_h29)
  p_illum 1 at raw step nodes, else 0
  p_mat   1 at H29 material nodes, else 0 (H35-SB lowers it in Phase 3)
  p_geom  R_g = clip((1 - w_geom) / (1 - w_min), 0, 1) at the node (policy.geom_relaxation)
  p_refl  0 (no source)
Geometry: the stored full-resolution w is the combined value, read as float32 (an exact cast of the stored float16).
geom.attribution_net is DIAGNOSTIC ONLY: which of the network-resolution channel weights attains the minimum where the
combined network weight is < 0.5. It never enters w.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import sources as SRC
from .evidence import EVIDENCE, EvidenceStore
from .graph import EdgeGraph
from .hashing import file_sha256
from .policy import geom_relaxation

EXPORT_DIR = SRC.IE_OUT / "export_fields"
GEOM_NET = {"geom.w_net": "w_net", "geom.depth_w_net": "depth_w_net", "geom.fold_w_net": "fold_w_net",
            "geom.laplacian_w_net": "laplacian_w_net", "geom.depth_strength": "depth_strength",
            "geom.fold_strength": "fold_strength", "geom.laplacian_strength": "laplacian_strength",
            "geom.depth_edge_mask": "depth_edge_mask", "geom.depth_dZ": "depth_dZ", "geom.n_hat": "n_hat",
            "geom.sigma_theta": "sigma_theta", "geom.normal_valid": "normal_valid", "geom.sky_mask": "sky_mask", "geom.D": "D"}
ADAPTER_VERSION = "1.0"


def image_inputs(setname: str, stem: str, export_dir: Path | None = None) -> dict[str, Path]:
    SRC.assert_allowed(stem)
    export_dir = SRC.export_dir(setname) if export_dir is None else export_dir
    cfg = SRC.set_config(setname)
    if stem not in cfg["stems"]:
        raise KeyError(f"{stem} not in set {setname}")
    return dict(image=Path(cfg["img"][stem]), isd=Path(cfg["isd"][stem]), raw=Path(cfg["raw"]) / f"{stem}.npz",
                geom=Path(cfg["geom"]) / f"{stem}.npz", export=Path(export_dir) / f"{stem}.npz",
                export_info=Path(export_dir) / f"{stem}.json")


def _cast(a: np.ndarray, spec_dtype: str) -> np.ndarray:
    want = np.dtype(spec_dtype)
    if a.dtype == want:
        return a
    if want == np.float32 and a.dtype == np.float16:
        return a.astype(np.float32)              # exact
    if want == bool and a.dtype == np.uint8:
        return a.astype(bool)
    raise TypeError(f"no exact cast {a.dtype} -> {want}")


def isd_field(isd_raw: np.ndarray) -> np.ndarray:
    """The bundle's ISD (Phase 6 Part A; Phase 5 review ruling 2): exactly the array material_edges.boundary_strength
    consumes (the stored resize-512 ViT map, read with cv2 IMREAD_UNCHANGED; its lines `u = isd.astype(np.float64)`,
    `u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)`, `u = u.astype(np.float32)`), then oriented to
    a positive component sum (common.unit's rule: negate where the float64 unit vector's sum < 0). float32 (H, W, 3)."""
    u = np.asarray(isd_raw).astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    neg = u.sum(-1) < 0
    u32 = u.astype(np.float32)
    return np.where(neg[..., None], -u32, u32).astype(np.float32)


def attribution_net(z) -> np.ndarray:
    """DIAGNOSTIC ONLY: 0 where w_net >= 0.5, else 1 depth / 2 fold / 3 laplacian (first channel attaining the min)."""
    ch = np.stack([z[k].astype(np.float32) for k in ("depth_w_net", "fold_w_net", "laplacian_w_net")], 0)
    arg = (np.argmin(ch, 0) + 1).astype(np.uint8)
    return np.where(z["w_net"].astype(np.float32) < 0.5, arg, 0).astype(np.uint8)


def load_evidence(paths: dict[str, Path]) -> tuple[EvidenceStore, dict]:
    info = json.loads(paths["export_info"].read_text())
    if not info.get("gate_pass"):
        raise ValueError(f"{paths['export']}: export_fields gate did not pass: {info.get('gate')}")
    raw = np.load(paths["raw"])["illum"].astype(bool)
    H, W = raw.shape
    g = np.load(paths["geom"])
    ev = EvidenceStore((H, W), 0, net_shape=tuple(g["w_net"].shape))
    sh = {k: file_sha256(p) for k, p in paths.items()}
    if sh["export"] != info["npz_sha256"]:
        raise ValueError(f"{paths['export']}: file differs from the one its gate was recorded for")
    ev.put("step.raw", raw, dict(file=str(paths["raw"]), sha256=sh["raw"], key="illum"))
    with np.load(paths["export"]) as z:
        for k in sorted(z.files):
            if k in EVIDENCE:
                ev.put(k, _cast(z[k], EVIDENCE[k].dtype), dict(file=str(paths["export"]), sha256=sh["export"], key=k,
                                                                producer=f"export_fields {info['version']}"))
    ev.put("geom.w", _cast(g["w"], EVIDENCE["geom.w"].dtype), dict(file=str(paths["geom"]), sha256=sh["geom"], key="w"))
    for name, key in GEOM_NET.items():
        ev.put(name, _cast(g[key], EVIDENCE[name].dtype), dict(file=str(paths["geom"]), sha256=sh["geom"], key=key))
    ev.put("geom.attribution_net", attribution_net(g), dict(file=str(paths["geom"]), sha256=sh["geom"],
                                                            derived="argmin of depth/fold/laplacian w_net where w_net < 0.5",
                                                            diagnostic_only=True))
    isd = cv2.imread(str(paths["isd"]), cv2.IMREAD_UNCHANGED)
    if isd is None or isd.shape != (H, W, 3):
        raise ValueError(f"{paths['isd']}: expected (H, W, 3), got {None if isd is None else isd.shape}")
    ev.put("isd.map", isd.astype(np.float32, copy=False), dict(file=str(paths["isd"]), sha256=sh["isd"]))
    prov = dict(adapter_version=ADAPTER_VERSION, inputs=sh, export_fields=dict(version=info["version"], gate=info["gate"]))
    return ev, prov


def build_graph(ev: EvidenceStore, w_min: float = 0.05) -> EdgeGraph:
    raw, mat = ev.get("step.raw"), ev.get("mat.edges_h29")
    src = {"step": ev.provenance()["step.raw"]["array_sha256"], "mat": ev.provenance()["mat.edges_h29"]["array_sha256"]}
    g = EdgeGraph.from_masks(raw, mat, node_source=src)
    rr, cc = g.rr, g.cc
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    g.labels["p_geom"] = geom_relaxation(ev.get("geom.w"), w_min)[rr, cc]
    g.validate()
    return g


def load(setname: str, stem: str, export_dir: Path | None = None, w_min: float = 0.05):
    """(evidence, graph, provenance) for one image."""
    paths = image_inputs(setname, stem, export_dir)
    ev, prov = load_evidence(paths)
    return ev, build_graph(ev, w_min), prov
