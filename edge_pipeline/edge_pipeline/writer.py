"""Bundle writer: one pipeline run -> a loss-input bundle (bundle.py), plus the attribution arms (Phase 4).

    run = pipeline.run(cfg, setname, stem)
    b = bundle_from_run(run, cfg)
    b.write(out_dir)                         # <out_dir>/<stem>.npz, <stem>.json

Provenance: config name, hash and the hashed payload; component versions (adapters, export_fields, each pass-1
resolver, schema versions); the SHA-256 of every input file; the environment record (env_hash = SHA-256 of
edge_pipeline/env.lock).

Attribution arms (METRICS.md, Phase 3 review rulings 1-2): `arms(run, cfg)` recomputes the policy with a subset of
the deltas (pipeline.PipelineRun.variant): every subset of the delta tags, so leave-one-out, alone and interaction can
be formed at tag and resolver level. Stored per image as w and T(R_i) maps, outside the bundle folder.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from . import SCHEMA_VERSIONS
from .bundle import Bundle
from .config import PipelineConfig, hash_payload
from .pipeline import PipelineRun
from .provenance import env_info, s1_env_info


def components(run: PipelineRun) -> dict:
    c = {"adapters": run.provenance["adapter_version"], "export_fields": str(run.provenance["export_fields"]["version"])}
    c |= {f"resolver.{s.name}": s.version for s in run.steps}
    c |= {f"schema.{k}": v for k, v in SCHEMA_VERSIONS.items()}
    return dict(sorted(c.items()))


def bundle_from_run(run: PipelineRun, cfg: PipelineConfig, created: str = "") -> Bundle:
    o = run.out
    prov = dict(config_name=cfg.name, config_hash=run.config_hash, config=hash_payload(cfg), components=components(run),
                inputs=dict(run.provenance["inputs"]), env=env_info())
    logs = [l for s in run.steps for l in s.result.log]
    region = None
    if run.regions is not None:
        reg = run.regions
        k = reg.s1_key
        prov["inputs"] = dict(prov["inputs"]) | {"s1_units": k["units_npz_sha256"], "s1_surface": k["surface_npz_sha256"]}
        prov["components"] = dict(prov["components"]) | {"regions.builder": reg.params["version"], "s1_worker": k["code_sha256"],
                                                        "s1_env_lock": k["env_lock_sha256"]}
        s1env = s1_env_info(k["env_lock_sha256"])
        prov["env_s1"] = s1env                     # both env hashes in every region bundle (Phase 4c review ruling 2)
        st = {kk: v for kk, v in reg.stats.items() if kk != "region_area"}
        region = dict(arrays={kk[7:]: v for kk, v in reg.arrays().items()},
                      meta=dict(source=cfg.policy.regions.source, params=reg.params, stats=st, content_hash=reg.content_hash(),
                                provenance=dict(env=s1env, s1_units_sha256=k["units_npz_sha256"], s1_surface_sha256=k["surface_npz_sha256"]),
                                s1_key={kk: k[kk] for kk in ("version", "params", "n_units", "units_npz_sha256", "code_sha256",
                                                             "env_lock_sha256")}))
    b = Bundle(run.stem, o.w, o.w_illum_term, o.w_geom_term, run.graph, prov, float(cfg.policy.weight.w_min),
               o.group_ids, o.group_source, dict(o.masks), dict(o.mask_status), list(run.deltas), logs, created, region, run.isd)
    b.validate()
    return b


def tag_key(module: str, tag: str) -> str:
    return f"{module}:{tag}"


def arms(run: PipelineRun, cfg: PipelineConfig, keys: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """{arm name: {"w", "w_illum_term"}} for every subset of the declared delta tag keys ("module:tag"; the same list
    for every image, so arms align across images; a tag an image lacks simply changes nothing). Arm names: "off",
    "all", or the "+"-joined sorted keys kept. Every applied delta must be in keys, and the "all" arm must equal the
    run's w (both checked)."""
    keys = sorted(keys)
    have = {tag_key(d.module, d.tag) for d in run.deltas}
    if not have <= set(keys):
        raise ValueError(f"{run.stem}: deltas {sorted(have - set(keys))} not in the declared tags")
    out = {}
    for k in range(len(keys) + 1):
        for keep in combinations(keys, k):
            ks = set(keep)
            v = run.variant(lambda m, t: tag_key(m, t) in ks, cfg)
            name = "off" if not keep else ("all" if len(keep) == len(keys) else "+".join(keep))
            out[name] = dict(w=v.w, w_illum_term=v.w_illum_term)
    out.setdefault("all", out["off"])
    if not np.array_equal(out["all"]["w"], run.out.w) or not np.array_equal(out["all"]["w_illum_term"], run.out.w_illum_term):
        raise AssertionError(f"{run.stem}: the all-deltas variant differs from the run's w")
    return out
