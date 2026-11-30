"""h35sb_glossy (Phase 8i A4, parallel; not adopted): a glossy-only loosening of H35-SB's release, after h35sb.

On glossy images (the split's glossy_pool flag) only, the release is re-run with a wider half-disk statistics radius
(major_edges.me_stats `radius`, frozen 4 px) and a looser fit tolerance τ (release needs D(S) < τ, frozen 2); the
surface bound, the S grid and the cosine check are unchanged. Released = the frozen release ∪ the loosened one; the
< 10 px piece drop is re-applied to what remains. The per-image result (the loosened final material) is precomputed by
tools/phase8i.py h35g into outputs/phase8i/h35g/r<radius>_t<tau>/ and pinned by params.cache_sha256 (the SHA-256 of
that folder's manifest.json, which holds every per-image file's SHA-256).
This resolver lowers p_mat to 0 at the material nodes that the frozen H35-SB kept but the loosened one does not (tag
"loosened_release"); the loosened final material is a subset of the frozen one by construction (checked). Other images:
no change. affects_regions = False, so the region builder sees the graph before it (regions v1 unchanged).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .. import sources as SRC
from ..graph import ContourLog, ContractError, Delta
from ..hashing import file_sha256
from ..registry import register
from ..resolver import Resolver, ResolverResult

CACHE = SRC.OUT / "phase8i" / "h35g"


def cache_dir(radius: float, tau: float):
    return CACHE / f"r{radius:g}_t{tau:g}"


@dataclass(frozen=True)
class H35SBGlossyParams:
    radius: float = 6.0
    tau: float = 2.5
    cache_sha256: str = ""


@register
class H35SBGlossy(Resolver):
    name = "h35sb_glossy"
    version = "1.0.0-phase8i"
    requires = ()
    may_modify = {"p_mat": "down"}
    Params = H35SBGlossyParams
    affects_regions = False

    def run(self, graph, evidence, ctx):
        SRC.assert_allowed(ctx.stem)
        d = cache_dir(self.params.radius, self.params.tau)
        man = d / "manifest.json"
        if file_sha256(man) != self.params.cache_sha256:
            raise ValueError("h35sb_glossy: the loosened-release cache differs from the one the config pins")
        M = json.loads(man.read_text())
        if ctx.stem not in M["npz_sha256"]:
            if SRC.split_table()[ctx.stem].get("glossy_pool"):
                raise ValueError(f"{ctx.stem}: glossy image missing from the loosened-release cache")
            return ResolverResult((), (), np.zeros(0, np.int64))
        p = d / f"{ctx.stem}.npz"
        if file_sha256(p) != M["npz_sha256"][ctx.stem]:
            raise ValueError(f"{ctx.stem}: loosened-release file differs from the manifest")
        with np.load(p) as z:
            final = z["material_final"].astype(bool)
        cur = graph.raster(graph.labels["p_mat"] >= 0.5, False, bool)
        if (final & ~cur).any():
            raise ContractError(f"{ctx.stem}: the loosened final material is not a subset of the current material")
        drop = cur & ~final
        idx = np.flatnonzero(drop[graph.rr, graph.cc]).astype(np.int64)
        pm = graph.labels["p_mat"]
        deltas = (Delta(self.name, self.version, "p_mat", idx, pm[idx].copy(), np.zeros(len(idx), np.float32), "loosened_release"),) if len(idx) else ()
        log = (ContourLog(self.name, "mat", 0, int(len(idx)), dict(radius=self.params.radius, tau=self.params.tau, n_released=int(len(idx)))),) if len(idx) else ()
        return ResolverResult(deltas, log, idx)
