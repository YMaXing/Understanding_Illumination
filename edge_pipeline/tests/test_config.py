import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from edge_pipeline import config as CF
from edge_pipeline.hashing import to_plain
from edge_pipeline.policy import PolicyConfig, PolicyError
from edge_pipeline.sources import IE

WD = Path(__file__).resolve().parents[1] / "configs" / "working_default.yaml"
# Golden hash of configs/working_default.yaml. If this changes, the config (or the hashing / schema) changed:
# every cache entry and bundle keyed on it is invalidated. Update only together with a DECISIONS.md note.
WORKING_DEFAULT_HASH = "40050dcbe36bd2d3cce45a5ffc6ac597f659932ead4c355cb1139f8b3fb86524"   # 2026-11-27 Phase 3 (was b2b01d3d...)


def raw():
    return yaml.safe_load(WD.read_text())


def build(d):
    c = CF.from_dict(CF.PipelineConfig, d)
    c.validate()
    return c


def test_working_default_loads_and_hash_is_pinned():
    cfg = CF.load(WD)
    assert cfg.name == "working_default"
    assert [e.name for e in cfg.pass1] == ["h35sb"]
    assert cfg.policy.geometry_relaxes_alone is True
    assert cfg.policy.regions.source is None and cfg.policy.regions.depth_edges_bound_regions is False
    assert CF.config_hash(cfg) == WORKING_DEFAULT_HASH


def test_hash_stable_across_reloads_and_key_order():
    d = raw()
    d2 = json.loads(json.dumps(d))
    d2["policy"] = dict(reversed(list(d2["policy"].items())))
    assert CF.config_hash(build(d)) == CF.config_hash(build(d2)) == CF.config_hash(CF.load(WD))


def test_int_and_float_spellings_hash_the_same():
    d = raw()
    d["policy"]["weight"]["r0"] = 2          # int in YAML, float field
    d["pass1"][0]["params"]["tau"] = 2
    assert CF.config_hash(build(d)) == CF.config_hash(build(raw()))


def test_param_changes_change_the_hash():
    base = CF.config_hash(build(raw()))
    for path, v in ((("policy", "weight", "gamma"), 1.5), (("policy", "weight", "w_min"), 0.04), (("policy", "r_sub"), 2.5),
                    (("policy", "geometry_relaxes_alone"), False), (("policy", "masks", "unresolved", "enabled"), False)):
        d = raw()
        x = d
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = v
        assert CF.config_hash(build(d)) != base, path
    d = raw()
    d["pass1"][0]["params"]["tau"] = 2.5
    assert CF.config_hash(build(d)) != base


def test_disabled_entry_is_the_same_as_absent():
    d_off = raw()
    d_off["pass1"][0]["enabled"] = False
    d_off["pass1"][0]["params"]["tau"] = 99.0          # params of a disabled entry do not matter
    d_none = raw()
    d_none["pass1"] = []
    assert CF.config_hash(build(d_off)) == CF.config_hash(build(d_none)) != CF.config_hash(build(raw()))


def test_unknown_keys_and_bad_types_refused():
    d = raw()
    d["policy"]["weight"]["gama"] = 1.0
    with pytest.raises(CF.ConfigError):
        build(d)
    d = raw()
    d["policy"]["geometry_relaxes_alone"] = "yes"
    with pytest.raises(CF.ConfigError):
        build(d)
    d = raw()
    d["pass1"][0]["params"]["n_grid"] = 40.5
    with pytest.raises(CF.ConfigError):
        CF.config_hash(build(d))


def test_reserved_slots_refused():
    for k, v in (("linking", "greedy"), ("resegmentation", "once"), ("pass2", [{"name": "h35sb"}])):
        d = raw()
        d[k] = v
        with pytest.raises(CF.ConfigError):
            build(d)


def test_policy_validation():
    d = raw()
    d["policy"]["regions"]["source"] = "geom_regions"      # ruling 2: never geometry surfaces as regions
    with pytest.raises(PolicyError):
        build(d)
    d = raw()
    d["policy"]["weight"]["evidence_ramp"] = {"p_lo": 0.5, "p_hi": 0.5}
    with pytest.raises(PolicyError):
        build(d)
    d = raw()
    d["policy"]["geometry_relaxes_alone"] = False           # schema-valid, not runnable until build step 6
    cfg = build(d)
    with pytest.raises(NotImplementedError):
        cfg.policy.check_runnable()


def test_config_round_trip():
    cfg = CF.load(WD)
    again = CF.from_dict(CF.PipelineConfig, json.loads(json.dumps(to_plain(cfg))))
    assert again == cfg


def test_policy_defaults_are_ruling_1():
    w = PolicyConfig().weight
    assert (w.w_min, w.r0, w.sigma, w.gamma, w.evidence_ramp.p_lo, w.evidence_ramp.p_hi) == (0.05, 2.0, 1.0, 1.0, 0.0, 1.0)
    assert w.support == 5.0 and w.gammas() == (1.0, 1.0)
    assert dataclasses.replace(w, gamma_geom=2.0).gammas() == (1.0, 2.0)


def test_h35sb_params_match_frozen():
    fz = json.loads((IE / "frozen" / "h29_h35sb" / "params.json").read_text())
    p = CF.load(WD).pass1[0].params
    for k in ("bound_pct", "shared_s", "neutral", "tau", "cos", "chroma_r", "n_grid", "clip", "candidates_px", "min_len", "remove_px"):
        assert p[k] == fz[k], k
    assert fz["regions"] == f"make_benchmark.geom_regions(geom_v1_1 w, {p['regions_min_area_frac']})"
    assert fz["soft"] == {"r0": 2.0, "sigma": 1.0, "w_min": 0.05}
