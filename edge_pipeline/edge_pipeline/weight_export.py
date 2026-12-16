"""Versioned export gate for the smoothness weight (pipeline study, Stage 0; METRICS.md "Pipeline study, Stage 0").

The same contract as illumination_edge/export_fields.py's versioned detector gate, applied to the loss's smoothness
weight w:

* Every weight export records smoothness_weight = {id, params, param_hash, shaping}.
* **No configuration (the default):** configuration 3. w is recomputed by policy.evaluate on the canonical
  configuration-3 bundle's own graph and recorded policy, with a unit geometry weight (geometry_term is false). The
  gate is bit-equality of w, w_illum_term and w_geom_term with that bundle. The code path is the one the runner uses.
* **A registered configuration** (json: id, arm, params, reference {manifest, manifest_sha256}): the arm's relaxation
  map R is computed from params (illumination_edge/pipeline_weights.py) and shaped exactly as configuration 3 shapes its
  own R. The gate compares R and the shaped w with the R registered for that configuration: the registered file's
  SHA-256 and array hashes must be the ones its manifest lists (the manifest is pinned by its own SHA-256), and the
  recomputed R and w must equal the registered ones within 1e-6 (exact equality is reported beside it: OpenCV 5.0.0's
  distanceTransform, DIST_MASK_PRECISE, is not bit-reproducible across thread states; differences seen are <= 6e-8 in R).
  The manifest also records the configuration's param_hash, so a configuration whose params differ from what was
  registered is refused. A configuration identical to the frozen one is refused (use the default).

Shaping (configuration 3's, unchanged; policy.py transfer / geom_term / evaluate):
  t_illum = policy.transfer(R, gamma 1, w_min 0.05) = 1 - 0.95 R on R clipped to [0, 1]   (= 0.05 + 0.95 (1 - R))
  t_geom  = policy.geom_term(w_geom, 1, 0.05) = clip(w_geom, 0.05, 1), or 1 everywhere without a geometry term
  w       = clip(min(t_illum, t_geom), 0.05, 1)
"""

from __future__ import annotations
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import hashlib
import json
from pathlib import Path

import numpy as np

from . import policy as PO
from .hashing import array_sha256

CODEBASE = Path(__file__).resolve().parents[2]
CANON = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
VERSION = "1.0"
W_MIN = 0.05
GAMMA = 1.0
SHAPING = dict(kind="cfg3_transfer", gamma=GAMMA, w_min=W_MIN, band_in_R=True,
               expr="w = clip(min(1 - 0.95 * clip(R, 0, 1), T_geom), 0.05, 1)")
FROZEN_PARAMS = dict(relax_rule="step_and_not_material", source="runner step_raw minus material (r_sub 2) via the bundle graph",
                     band=dict(kind="fixed", r0=2.0, sigma=1.0), evidence_ramp=dict(p_lo=0.0, p_hi=1.0))
FROZEN_CONFIG = dict(id="a_cfg3", arm="a", params=FROZEN_PARAMS, reference=dict(kind="canonical configuration-3 bundle"))


class WeightGateError(RuntimeError):
    pass


def param_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_weight_config(path=None, *, require_pinned=True) -> dict:
    """FROZEN_CONFIG if path is None. Otherwise the registered configuration, checked: not identical to the frozen one;
    its manifest's SHA-256 equals the registered manifest_sha256 (unless require_pinned is False, which only the
    registration step itself uses)."""
    if path is None:
        return dict(FROZEN_CONFIG, kind="default", param_hash=param_hash(FROZEN_PARAMS))
    cfg = json.loads(Path(path).read_text())
    for k in ("id", "arm", "params", "reference"):
        if k not in cfg:
            raise WeightGateError(f"{path}: missing {k!r}")
    if cfg["params"] == FROZEN_PARAMS:
        raise WeightGateError("a weight configuration identical to the frozen one must use the default (frozen) gate")
    ref = cfg["reference"]
    if require_pinned:
        if not ref.get("manifest_sha256"):
            raise WeightGateError(f"{cfg['id']}: no pinned manifest_sha256 (register first)")
        if sha(CODEBASE / ref["manifest"]) != ref["manifest_sha256"]:
            raise WeightGateError(f"{ref['manifest']}: SHA-256 differs from the registered manifest_sha256")
    return dict(cfg, kind="registered", param_hash=param_hash(cfg["params"]))


def record(cfg: dict) -> dict:
    """What every export stores (meta smoothness_weight)."""
    return dict(id=cfg["id"], arm=cfg["arm"], kind=cfg["kind"], params=cfg["params"], param_hash=cfg["param_hash"],
                shaping=SHAPING, version=VERSION)


def shape(R: np.ndarray, w_geom: np.ndarray | None = None):
    """Configuration 3's shaping of a relaxation map R (and an optional geometry weight). Returns (w, t_illum, t_geom),
    float32, with the operation order of policy.evaluate."""
    t_i = PO.transfer(R, GAMMA, W_MIN)
    t_g = np.ones(t_i.shape, np.float32) if w_geom is None else PO.geom_term(np.asarray(w_geom, np.float32), GAMMA, W_MIN)
    w = np.clip(np.minimum(t_i, t_g), float(W_MIN), 1).astype(np.float32)
    return w, t_i, t_g


# ---------------------------------------------------------------- default path (configuration 3)
def frozen_export(stem: str, canon_root: Path = CANON):
    """Configuration 3's w recomputed from its canonical bundle's graph and policy (unit geometry weight). Returns
    (R_i, w, w_illum_term, w_geom_term, gate). The gate is bit-equality of the three weights with the bundle."""
    from . import bundle as BU
    from . import harness as HA
    B = BU.read(Path(canon_root) / stem / "bundle", stem)
    cfg = HA.policy_config(B)
    wc = cfg.weight
    if not (cfg.band == "fixed" and not cfg.extra_material and not cfg.lift_subtraction and not cfg.min_relax_len
            and not cfg.geometry_term and wc.r0 == 2.0 and wc.sigma == 1.0 and wc.w_min == W_MIN and wc.gammas()[0] == GAMMA):
        raise WeightGateError(f"{stem}: the canonical bundle's policy is not configuration 3's")
    out = PO.evaluate(B.graph, np.ones(B.graph.shape, np.float32), cfg)
    w2, t_i2, t_g2 = shape(out.R_i)
    gate = dict(w_equals_canonical=bool(np.array_equal(out.w, B.w)),
                w_illum_term_equals_canonical=bool(np.array_equal(out.w_illum_term, B.w_illum_term)),
                w_geom_term_equals_canonical=bool(np.array_equal(out.w_geom_term, B.w_geom_term)),
                shape_of_R_equals_policy=bool(np.array_equal(w2, out.w) and np.array_equal(t_i2, out.w_illum_term)),
                path=out.path, canonical_content_hash=B.content_hash())
    gate["passed"] = all(v for k, v in gate.items() if isinstance(v, bool))
    return out.R_i.astype(np.float32), out.w, out.w_illum_term, out.w_geom_term, gate


# ---------------------------------------------------------------- registered configurations
def entry(R: np.ndarray) -> dict:
    """The manifest entry of one image: array hashes of R (float32) and of its shaped w without geometry."""
    R = np.asarray(R, np.float32)
    w, _, _ = shape(R)
    return dict(R=array_sha256(R), w=array_sha256(w))


def write_manifest(cfg: dict, entries: dict, path: Path) -> str:
    """Registration: the manifest of a configuration (param_hash + per-image entries). Returns its SHA-256."""
    m = dict(id=cfg["id"], arm=cfg["arm"], params=cfg["params"], param_hash=param_hash(cfg["params"]), shaping=SHAPING,
             version=VERSION, images=dict(sorted(entries.items())))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=1, sort_keys=True))
    return sha(path)


R_TOL = 1e-6   # OpenCV 5.0.0 distanceTransform (DIST_MASK_PRECISE) is not bit-reproducible across thread states


def registered_R(cfg: dict, stem: str) -> np.ndarray | None:
    """The registered R of stem (the file next to the manifest), if its SHA-256 is the one the pinned manifest lists."""
    mp = CODEBASE / cfg["reference"]["manifest"]
    e = json.loads(mp.read_text())["images"].get(stem)
    f = mp.parent / f"{stem}.npz"
    if e is None or not f.exists() or sha(f) != e.get("file_sha256"):
        return None
    with np.load(f) as z:
        return z["R"]


def registered_gate(cfg: dict, stem: str, R: np.ndarray) -> dict:
    """R (computed from cfg's params) against the entry registered for stem in cfg's pinned manifest. Passes if the
    params and id are the registered ones, the registered file is the listed one, its array hashes are the listed ones,
    and R and the shaped w equal the registered ones within R_TOL (exact equality is reported beside it)."""
    if cfg.get("kind") != "registered":
        raise WeightGateError("registered_gate needs a registered configuration")
    m = json.loads((CODEBASE / cfg["reference"]["manifest"]).read_text())
    e = m["images"].get(stem)
    got = entry(R)
    ref = registered_R(cfg, stem)
    ok_ref = ref is not None and e is not None and entry(ref) == {k: e[k] for k in ("R", "w")}
    dR = float(np.max(np.abs(np.asarray(R, np.float64) - ref))) if ok_ref and np.shape(R) == ref.shape else float("inf")
    dw = float(np.max(np.abs(shape(R)[0].astype(np.float64) - shape(ref)[0]))) if np.isfinite(dR) else float("inf")
    g = dict(param_hash_equals_registered=m["param_hash"] == cfg["param_hash"],
             id_equals_registered=m["id"] == cfg["id"],
             listed=e is not None,
             registered_file_ok=bool(ok_ref),
             R_within_tol=bool(dR <= R_TOL),
             w_within_tol=bool(dw <= R_TOL))
    g["passed"] = all(g.values())
    g.update(max_abs_dR=dR, max_abs_dw=dw, R_equals_registered_exactly=e is not None and e["R"] == got["R"],
             w_equals_registered_exactly=e is not None and e["w"] == got["w"])
    return g
