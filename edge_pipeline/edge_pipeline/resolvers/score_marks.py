"""score_marks (Phase 8j Parts 16-17, parallel; not adopted): the Phase 8f relax rule driven by precomputed contour marks.

For each step contour (step.raw 8-components with >= 16 px, cues.contours numbering) marked under params.rule, the step
nodes on it (p_illum >= 0.5) get p_mat = 1 (tag "lightness_edge") and are recorded as examined; through the
subtraction rule they stop relaxing. p_illum is never changed.
Marks: outputs/phase8j/marks_v4/<stem>.npz (ids; marks_0.01 and marks_0.05 = score v4 at or above its fold's
out-of-fold threshold; marks_bound = the corrected brightness bound at its fold's 1% shadow-FPR threshold), written by
tools/phase8j.py part15 / part16; params.cache_sha256 pins manifest.json, which holds every per-image file's SHA-256.
Rules: "score1", "score5", "score5_or_bound".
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

CACHE = SRC.OUT / "phase8j" / "marks_v4"
RULES = {"score1": ("marks_0.01",), "score5": ("marks_0.05",), "score5_or_bound": ("marks_0.05", "marks_bound")}


@dataclass(frozen=True)
class ScoreMarksParams:
    rule: str = "score5"
    cache_sha256: str = ""


@register
class ScoreMarks(Resolver):
    name = "score_marks"
    version = "1.0.0-phase8j"
    requires = ("step.raw",)
    may_modify = {"p_mat": "up", "p_illum": "down"}
    Params = ScoreMarksParams
    affects_regions = False

    def run(self, graph, evidence, ctx):
        SRC.assert_allowed(ctx.stem)
        if self.params.rule not in RULES:
            raise ValueError(f"score_marks: unknown rule {self.params.rule!r}")
        man = CACHE / "manifest.json"
        if file_sha256(man) != self.params.cache_sha256:
            raise ValueError("score_marks: the marks cache differs from the one the config pins")
        M = json.loads(man.read_text())
        p = CACHE / f"{ctx.stem}.npz"
        if file_sha256(p) != M["npz_sha256"][ctx.stem]:
            raise ValueError(f"{ctx.stem}: marks file differs from the manifest")
        with np.load(p) as z:
            ids = z["ids"]
            marked = np.zeros(len(ids), bool)
            for k in RULES[self.params.rule]:
                marked |= z[k].astype(bool)
        hot = set(int(i) for i in ids[marked])
        lab, _ = CU.contours(evidence.get("step.raw"))
        node_c = lab[graph.rr, graph.cc]
        step = graph.labels["p_illum"] >= 0.5
        sel = np.flatnonzero(step & np.isin(node_c, list(hot))) if hot else np.zeros(0, np.int64)
        pm = graph.labels["p_mat"]
        ch = sel[pm[sel] < 1.0].astype(np.int64)
        deltas = (Delta(self.name, self.version, "p_mat", ch, pm[ch].copy(), np.ones(len(ch), np.float32), "lightness_edge"),) if len(ch) else ()
        log = (ContourLog(self.name, "step", 0, int(len(ch)), dict(rule=self.params.rule, n_marked=len(hot))),) if len(ch) else ()
        return ResolverResult(deltas, log, sel.astype(np.int64))
