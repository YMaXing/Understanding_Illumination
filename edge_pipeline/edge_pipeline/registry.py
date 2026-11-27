"""Resolver registry and the run plan.

DAG (owner architecture): adapters -> pass 1 (local resolvers) -> material regions -> linking -> pass 2 (non-local
resolvers) -> one re-segmentation -> policy. Only pass 1 is built. linking, pass 2 and re-segmentation are typed,
reserved slots: a config that fills them is refused until they exist.

Order is the config order; `enabled: false` drops an entry (its params then do not enter the hash). A resolver name may
appear once per pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import ContractError
from .resolver import Resolver

REGISTRY: dict[str, type[Resolver]] = {}


def register(cls: type[Resolver]) -> type[Resolver]:
    cls.check_declaration()
    if cls.name in REGISTRY and REGISTRY[cls.name] is not cls:
        raise ContractError(f"resolver {cls.name} registered twice")
    REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> type[Resolver]:
    _load_builtin()
    if name not in REGISTRY:
        raise ContractError(f"unknown resolver {name}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name]


def _load_builtin() -> None:
    from . import resolvers  # noqa: F401  (registers the built-in resolvers)


@dataclass(frozen=True)
class Plan:
    pass1: tuple[Resolver, ...]
    linking: None = None
    pass2: tuple[Resolver, ...] = ()
    resegmentation: None = None

    def contracts(self) -> dict:
        return dict(pass1=[r.contract() for r in self.pass1], linking=None, pass2=[], resegmentation=None)


def build_plan(cfg) -> Plan:
    """Instantiate the enabled pass-1 resolvers in config order (cfg: config.PipelineConfig)."""
    from .config import params_from_dict
    out, seen = [], set()
    for e in cfg.pass1:
        if not e.enabled:
            continue
        if e.name in seen:
            raise ContractError(f"resolver {e.name} listed twice in pass1")
        seen.add(e.name)
        cls = get(e.name)
        if cls.pass_ != "pass1":
            raise ContractError(f"{e.name} is a {cls.pass_} resolver; pass 2 is not built")
        out.append(cls(params_from_dict(cls.Params, e.params)))
    return Plan(tuple(out))
