"""coinciding_b (Phase 8g Part 0, parallel; not adopted): shadow-like edges that coincide with material evidence.

Among the suppressed step nodes (p_illum ≥ 0.5 with a p_mat ≥ 0.5 node within r_sub), those on a step contour
(step.raw 8-components with ≥ 16 px, cues.contours numbering) whose score is below 0.5 (log-odds < 0: shadow-like) are
adjudicated as coinciding (b) edges: recorded as examined for p_illum, with no label changed. A policy with
lift_subtraction = "coinciding_b" exempts exactly these nodes from the subtraction, so they relax; their material
evidence (p_mat) is untouched, so they stay region boundaries.
The score is the Phase 8e trees model applied to contour-level features (the label-free contour-score cache
outputs/phase8f/cscores, written by tools/phase8f.py cscores from a model file identical to outputs/phase8e/score/
model_gbt.json; a train image's scores are out of fold). Params.cache_sha256 pins the cache's thresholds.json, whose
manifest holds every per-image file's SHA-256.
affects_regions = False: the region builder sees the graph without this resolver (regions v1 unchanged).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .. import cues as CU
from .. import sources as SRC
from ..graph import ContourLog
from ..hashing import file_sha256
from ..policy import suppressed
from ..registry import register
from ..resolver import Resolver, ResolverResult

CACHE = SRC.OUT / "phase8f" / "cscores"


@dataclass(frozen=True)
class CoincidingBParams:
    p_max: float = 0.5               # adjudicate b when the contour's score (probability of "material") is below this
    r_sub: float = 2.0               # the subtraction radius (the policy's r_sub)
    cache_sha256: str = ""


@register
class CoincidingB(Resolver):
    name = "coinciding_b"
    version = "1.0.0-phase8g"
    requires = ("step.raw",)
    may_modify = {"p_illum": "up"}
    Params = CoincidingBParams
    affects_regions = False

    def run(self, graph, evidence, ctx):
        SRC.assert_allowed(ctx.stem)
        th_path = CACHE / "thresholds.json"
        if file_sha256(th_path) != self.params.cache_sha256:
            raise ValueError("coinciding_b: the contour-score cache differs from the one the config pins")
        TH = json.loads(th_path.read_text())
        if file_sha256(CACHE / f"{ctx.stem}.npz") != TH["npz_sha256"][ctx.stem]:
            raise ValueError(f"{ctx.stem}: contour-score file differs from the cache manifest")
        with np.load(CACHE / f"{ctx.stem}.npz") as z:
            ids, logit = z["ids"], z["logit"]
        cut = float(np.log(self.params.p_max / (1 - self.params.p_max)))
        lab, _ = CU.contours(evidence.get("step.raw"))
        b_ids = sorted(int(i) for i, s in zip(ids, logit) if s < cut)
        node_c = lab[graph.rr, graph.cc]
        sup = suppressed(graph, self.params.r_sub)
        sel = np.flatnonzero(sup & np.isin(node_c, b_ids)).astype(np.int64) if b_ids else np.zeros(0, np.int64)
        score = dict(zip(ids.tolist(), logit.tolist()))
        log = tuple(ContourLog(self.name, "step", c, int((node_c[sel] == c).sum()), dict(logit=float(score[c])))
                    for c in b_ids if (node_c[sel] == c).any())
        return ResolverResult((), log, sel)
