"""score_lightness (Phase 8f Part B, parallel; not adopted): the shadow-vs-material score in the relax rule.

For each step contour (step.raw 8-components with ≥ 16 px, cues.contours numbering) whose score is at or above the
threshold t (the chosen score's out-of-fold train threshold at shadow false-positive rate `fpr`), the step nodes on it
(p_illum ≥ 0.5) get p_mat = 1 (tag "lightness_edge"). Through the subtraction rule (step and not material within r_sub)
they stop relaxing. They are recorded as examined, i.e. adjudicated for p_mat and p_illum, so they do not count as
unresolved. p_illum itself is never changed.
The scores come from the label-free contour-score cache (outputs/phase8f/cscores/<stem>.npz / .json, written by
tools/phase8f.py cscores; a train image's scores are out of fold). Params.cache_sha256 pins the cache's threshold file,
whose manifest holds every per-image file's SHA-256, so the config hash covers the scores used.
affects_regions = False: the region builder sees the graph without these changes (regions v1 unchanged).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .. import cues as CU
from .. import sources as SRC
from ..graph import ContourLog, Delta
from ..hashing import file_sha256
from ..registry import register
from ..resolver import Resolver, ResolverResult

CACHE = SRC.OUT / "phase8f" / "cscores"


@dataclass(frozen=True)
class ScoreLightnessParams:
    fpr: float = 0.05
    cache_sha256: str = ""


@register
class ScoreLightness(Resolver):
    name = "score_lightness"
    version = "1.0.0-phase8f"
    requires = ("step.raw",)
    may_modify = {"p_mat": "up", "p_illum": "down"}
    Params = ScoreLightnessParams
    affects_regions = False
    cache = None                      # None = the module's CACHE (read at run time); subclasses set another cache (same format)

    def run(self, graph, evidence, ctx):
        SRC.assert_allowed(ctx.stem)
        cdir = self.cache if self.cache is not None else globals()["CACHE"]
        th_path = cdir / "thresholds.json"
        if file_sha256(th_path) != self.params.cache_sha256:
            raise ValueError("score_lightness: the contour-score cache differs from the one the config pins")
        TH = json.loads(th_path.read_text())
        t = TH["thresholds"][f"{self.params.fpr:g}"]
        if file_sha256(cdir / f"{ctx.stem}.npz") != TH["npz_sha256"][ctx.stem]:
            raise ValueError(f"{ctx.stem}: contour-score file differs from the cache manifest")
        with np.load(cdir / f"{ctx.stem}.npz") as z:
            ids, logit = z["ids"], z["logit"]
        lab, _ = CU.contours(evidence.get("step.raw"))
        hot = set(int(i) for i, s in zip(ids, logit) if s >= t)
        node_c = lab[graph.rr, graph.cc]
        step = graph.labels["p_illum"] >= 0.5
        sel = np.flatnonzero(step & np.isin(node_c, list(hot))) if hot else np.zeros(0, np.int64)
        pm = graph.labels["p_mat"]
        ch = sel[pm[sel] < 1.0].astype(np.int64)
        deltas = (Delta(self.name, self.version, "p_mat", ch, pm[ch].copy(), np.ones(len(ch), np.float32), "lightness_edge"),) if len(ch) else ()
        log = tuple(ContourLog(self.name, "step", int(c), int(np.isin(ch, np.flatnonzero(node_c == c)).sum()),
                               dict(score=float(logit[list(ids).index(c)]), threshold=float(t))) for c in sorted(hot))
        return ResolverResult(deltas, log, sel.astype(np.int64))


@register
class ScoreLightnessSeg(ScoreLightness):
    """Phase 8j: the same rule with the adopted base-plus deployable score's contour cache (outputs/phase8j/cscores,
    tools/phase8j.py part6; a train image's scores are out of fold). Not adopted."""
    name = "score_lightness_seg"
    version = "1.0.0-phase8j"
    cache = SRC.OUT / "phase8j" / "cscores"
