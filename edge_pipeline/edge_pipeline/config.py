"""Pipeline configuration: YAML -> typed, validated dataclasses -> canonical hash.

Typed loading coerces numbers to the declared field type (2 and 2.0 hash the same for a float field) and rejects
unknown keys, so a typo cannot silently fall back to a default. The config hash is over the canonical JSON of:
  schema version, config name, the ENABLED pass-1 entries in order (name, resolver version, params), the reserved
  slots, and the policy.
Disabled entries do not enter the hash: toggling an entry off is the same config as leaving it out.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import SCHEMA_VERSIONS
from .hashing import obj_hash, to_plain
from .policy import PolicyConfig


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ResolverEntry:
    name: str
    enabled: bool = True
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    schema: str = SCHEMA_VERSIONS["config"]
    pass1: tuple[ResolverEntry, ...] = ()
    linking: Optional[str] = None
    pass2: tuple[ResolverEntry, ...] = ()
    resegmentation: Optional[str] = None
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    def validate(self) -> None:
        if self.schema != SCHEMA_VERSIONS["config"]:
            raise ConfigError(f"config schema {self.schema}, this code reads {SCHEMA_VERSIONS['config']}")
        if self.linking is not None or self.pass2 or self.resegmentation is not None:
            raise ConfigError("linking, pass2 and resegmentation are reserved slots; not built (only pass 1 exists)")
        self.policy.validate()


def _coerce(tp, v, where: str):
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if v is None:
            if type(None) in typing.get_args(tp):
                return None
            raise ConfigError(f"{where}: null not allowed")
        return _coerce(args[0], v, where)
    if dataclasses.is_dataclass(tp):
        return from_dict(tp, v, where)
    if origin is tuple:
        (inner, _ell) = typing.get_args(tp)
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f"{where}: list expected")
        return tuple(_coerce(inner, x, f"{where}[{i}]") for i, x in enumerate(v))
    if tp is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"{where}: number expected, got {v!r}")
        return float(v)
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{where}: integer expected, got {v!r}")
        return v
    if tp is bool:
        if not isinstance(v, bool):
            raise ConfigError(f"{where}: true/false expected, got {v!r}")
        return v
    if tp is str:
        if not isinstance(v, str):
            raise ConfigError(f"{where}: string expected, got {v!r}")
        return v
    if tp is dict or origin is dict:
        if not isinstance(v, dict):
            raise ConfigError(f"{where}: mapping expected")
        return dict(v)
    raise ConfigError(f"{where}: unsupported type {tp}")


def from_dict(cls, d: Any, where: str = ""):
    """Build dataclass cls from a plain mapping, recursively, rejecting unknown keys."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise ConfigError(f"{where or cls.__name__}: mapping expected")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(d) - names)
    if unknown:
        raise ConfigError(f"{where or cls.__name__}: unknown keys {unknown}")
    kw = {k: _coerce(hints[k], v, f"{where}.{k}" if where else k) for k, v in d.items()}
    return cls(**kw)


def params_from_dict(cls, d: dict):
    return from_dict(cls, d, cls.__qualname__)


def load(path: str | Path) -> PipelineConfig:
    import yaml
    d = yaml.safe_load(Path(path).read_text())
    cfg = from_dict(PipelineConfig, d)
    cfg.validate()
    return cfg


def hash_payload(cfg: PipelineConfig) -> dict:
    """What the config hash covers: enabled entries only, each with its resolver version and typed params."""
    from .registry import get
    p1 = []
    for e in cfg.pass1:
        if not e.enabled:
            continue
        cls = get(e.name)
        p1.append(dict(name=e.name, version=cls.version, params=to_plain(params_from_dict(cls.Params, e.params))))
    pol = to_plain(cfg.policy)
    # Fields added after config schema 0.3 (Phase 4c) are hashed only when they act, so configs that do not use them
    # hash exactly as before: the region builder's parameters only with a region source; geometry_term only when false.
    if cfg.policy.regions.source is None:
        pol["regions"].pop("builder")
    else:
        from .policy import V2_FIELDS, V3_FIELDS, V4_FIELDS
        if cfg.policy.regions.builder.coverage == "v1":                # Phase 8a: v2 fields only when they act
            for k in V2_FIELDS:
                pol["regions"]["builder"].pop(k)
        b, mr = pol["regions"]["builder"], cfg.policy.regions.builder.merge_rule
        if mr == "constrained":                                        # Phase 8b: v3 fields only when they act
            for k in V3_FIELDS:
                b.pop(k)
        elif mr == "tiered":                                           # Phase 8d: beta is v3's only
            b.pop("beta")
        if mr != "tiered":                                             # Phase 8d: tiered fields only when they act
            for k in V4_FIELDS:
                b.pop(k)
        if cfg.policy.regions.builder.s1_tau_g is None:
            b.pop("s1_tau_g")
        from .policy import V5_DEFAULTS
        for k, v in V5_DEFAULTS.items():                               # Phase 8e: only when not the default
            if b.get(k) == v:
                b.pop(k)
    if cfg.policy.geometry_term:
        pol.pop("geometry_term")
    if cfg.policy.geometry_source == "geom_v1_1":
        pol.pop("geometry_source")
    if not cfg.policy.lift_subtraction:                                 # Phase 8g: only when set
        pol.pop("lift_subtraction")
    if not cfg.policy.min_relax_len:                                    # Phase 8i: only when set
        pol.pop("min_relax_len")
    if cfg.policy.band == "fixed":                                      # Phase 8j: only when set
        pol.pop("band")
        pol.pop("band_cache_sha256")
    if not cfg.policy.extra_material:
        pol.pop("extra_material")
    return dict(schema=cfg.schema, name=cfg.name, pass1=p1, linking=None, pass2=[], resegmentation=None, policy=pol)


def config_hash(cfg: PipelineConfig) -> str:
    return obj_hash(hash_payload(cfg))
