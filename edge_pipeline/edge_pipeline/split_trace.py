"""Phase 8b Part T (parallel): trace the i splits of a region map to the merges that were refused (METRICS.md "Phase 8b
(parallel)"). Also Part G's re-classification of builder v3 (mode "v3": no merge log refusals; final-state repulsion).

Per split i pair (end regions differ, patch majority): the A–B segment is sampled every 0.5 px (rounded to pixels, as
Phase 5); every S2 label change is a crossing c between final regions R1 ≠ R2, with the S1 units (u_c, v_c) on either
side. Per crossing:
  refusals   (mode v1) the merge-log refusal rows whose two representatives (each a unit id) lie in R1 and R2 at the
             end; the log is replayed (union-find over unit ids), so each refusal's blocking cannot-links are the
             keep_split unit pairs between the two regions' members *at that step*, with their covered length.
             The last refusal's outcome must agree with the final-state class (checked; mismatches counted).
  direct     the crossing's own unit pair (u_c, v_c) is a blocking edge (v1: keep_split; v3: covered > 0);
  inherited  the regions are blocked only by edges between other member units of R1 and R2, off the crossing.
  false merge  R1 or R2 contains an annotated m or b pair with both ends in it (the region's own false merge), and
             whether any such pair is lightness-like (Study 1 class).
  distance   from the i pair's edge point (A + edge_pos along the segment) to the nearest covered Γ pixel of a blocking
             edge (final state), px.
  straddle   u_c or v_c holds ≥ STRADDLE_PX material-node pixels (p_mat ≥ 0.5) farther than r_b from its own boundary
             crack: the material contour runs through the unit's interior.
Class of a crossing (first that applies; Phase 5's a / b / c / d with b split four ways):
  a   the crossing pair is blocking, a node lies within r_b + 1 of the crossing and the crossing is within 2 + r_b of
      edge_pos (Phase 5 (a));
  b3  direct, with a straddling unit (a lost sliver);   b4  direct, no straddle (a material edge along the shadow edge);
  b1  inherited, with a false merge in R1 or R2;         b2  inherited, no false merge;
  c   (v1) not blocked, final-state D(R1, R2) > the veto threshold; (v3) adjacent, no covered edge (attraction ≤ 0);
  d   neither (v1: no merge path; v3: R1, R2 not adjacent).
A pair takes its highest-priority crossing, in the order a, b3, b4, b1, b2, c, d.
"""

from __future__ import annotations

import numpy as np

from . import regions as RE
from .policy import dist_to

CLASSES = ("a", "b3", "b4", "b1", "b2", "c", "d")
PRIO = {c: i for i, c in enumerate(CLASSES)}
STRADDLE_PX = 5


def region_of_units(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    K = int(s1.max())
    flat1, flat2 = s1.ravel(), s2.ravel()
    u, ix = np.unique(flat1, return_index=True)
    out = np.zeros(K + 1, np.int64)
    out[u] = flat2[ix]
    return out


def straddling(s1: np.ndarray, mat: np.ndarray, r_b: float, min_px: int = STRADDLE_PX) -> np.ndarray:
    deep = mat & (dist_to(RE.crack_pixels(s1)) > r_b)
    return np.bincount(s1[deep], minlength=int(s1.max()) + 1) >= min_px


def segment(q, shape):
    H, W = shape
    ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    ts = np.arange(0, L + 1e-9, 0.5)
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    pr = np.clip(np.round(ar + ts * u[0]).astype(int), 0, H - 1)
    pc = np.clip(np.round(ac + ts * u[1]).astype(int), 0, W - 1)
    return ts, pr, pc, (ar, ac), u


class Tracer:
    """Per image and region map. o: regions.RegionOutput (v1 or v3); mode "v1" uses its merge log, "v3" final state."""

    def __init__(self, o, s1, mat, im, core, prm, mode="v1"):
        self.o, self.s1, self.mode, self.prm, self.im, self.core = o, s1, mode, prm, im, core
        self.s2 = o.s2
        self.reg_of = region_of_units(s1, o.s2)
        R = o.rag
        self.cov = {(int(u), int(v)): int(c) for u, v, _, c, _ in R}
        self.keep = {(int(u), int(v)): bool(k) for u, v, _, _, k in R}
        blocking = (lambda e: self.keep[e]) if mode == "v1" else (lambda e: self.cov[e] > 0)
        self.block = {e: blocking(e) for e in self.cov}
        self.between = {}                               # (R1, R2) sorted -> [(u, v)] all unit edges between them
        for (u, v) in self.cov:
            a, b = self.reg_of[u], self.reg_of[v]
            if a != b:
                self.between.setdefault((min(a, b), max(a, b)), []).append((u, v))
        self.d_mat = dist_to(mat)
        self.straddle = straddling(s1, mat, prm.r_b)
        T = RE.gamma_triples(s1)
        cv = (dist_to(mat) <= prm.r_b).ravel()[T[:, 2]] if len(T) else np.zeros(0, bool)
        self.cov_px = {}
        W = s1.shape[1]
        for (u, v, p) in T[cv]:
            self.cov_px.setdefault((int(u), int(v)), []).append((p // W, p % W))
        self._stats = {}
        self.refusals = {}

    def reg_stats(self, r):
        if r not in self._stats:
            us = np.flatnonzero(self.reg_of == r)
            self._stats[r] = RE.stats_of(self.im, np.concatenate([self.core[int(u)] for u in us]))
        return self._stats[r]

    def replay(self, interest: set):
        """Merge-log replay (mode v1): per region pair of interest, the refusal records [(step, outcome, blocking edges)]."""
        K = int(self.s1.max())
        parent = np.arange(K + 1)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for step, a, b, d, oc in self.o.merge_log:
            a, b, oc = int(a), int(b), int(oc)
            if oc == 0:
                parent[max(a, b)] = min(a, b)
                continue
            key = (min(self.reg_of[a], self.reg_of[b]), max(self.reg_of[a], self.reg_of[b]))
            if key not in interest:
                continue
            blk = []
            if oc == 1:
                for (u, v) in self.between.get(key, []):
                    if self.keep[(u, v)] and {find(u), find(v)} == {a, b}:
                        blk.append((u, v, self.cov[(u, v)]))
            self.refusals.setdefault(key, []).append(dict(step=int(step), outcome=oc, distance=float(d), blocking=blk))

    def crossings(self, q):
        ts, pr, pc, _, _ = segment(q, self.s2.shape)
        lab = self.s2[pr, pc]
        out = []
        for k in np.flatnonzero(lab[1:] != lab[:-1]) + 1:
            uu, vv = int(self.s1[pr[k - 1], pc[k - 1]]), int(self.s1[pr[k], pc[k]])
            out.append(dict(k=int(k), t=float(ts[k]), R1=int(lab[k - 1]), R2=int(lab[k]), e=(min(uu, vv), max(uu, vv)),
                            r=int(pr[k]), c=int(pc[k])))
        return out

    def classify(self, p, fm_regions: dict):
        """(class, record of the deciding crossing). fm_regions: region -> (has a false-merged m/b pair, any lightness-like)."""
        q = p["q"]
        ts, pr, pc, (ar, ac), u = segment(q, self.s2.shape)
        er, ec = ar + p["edge_pos"] * u[0], ac + p["edge_pos"] * u[1]
        best = None
        for x in self.crossings(q):
            key = (min(x["R1"], x["R2"]), max(x["R1"], x["R2"]))
            edges = self.between.get(key, [])
            blk = [e for e in edges if self.block[e]]
            cross_blk = self.block.get(x["e"], False)
            near = self.d_mat[x["r"], x["c"]] <= self.prm.r_b + 1
            on_edge = abs(x["t"] - p["edge_pos"]) <= 2 + self.prm.r_b
            fm = [fm_regions.get(r, (False, False)) for r in key]
            if cross_blk and near and on_edge:
                cls = "a"
            elif cross_blk:
                cls = "b3" if (self.straddle[x["e"][0]] or self.straddle[x["e"][1]]) else "b4"
            elif blk:
                cls = "b1" if (fm[0][0] or fm[1][0]) else "b2"
            elif self.mode == "v1":
                cls = "c" if not (RE.region_distance(self.reg_stats(key[0]), self.reg_stats(key[1]), self.prm) <= self.prm.veto_threshold) else "d"
            else:
                cls = "c" if edges else "d"
            px = [pt for e in blk for pt in self.cov_px.get(e, [])]
            dist = float(np.min(np.hypot(np.array(px)[:, 0] - er, np.array(px)[:, 1] - ec))) if px else float("nan")
            refs = self.refusals.get(key, [])
            last = refs[-1] if refs else None
            want = {"a": 1, "b3": 1, "b4": 1, "b1": 1, "b2": 1, "c": 2, "d": None}[cls]
            rec = dict(cls=cls, R1=key[0], R2=key[1], cross_edge=list(x["e"]), cross_covered=self.cov.get(x["e"], 0),
                       n_blocking=len(blk), blocking_covered_sum=int(sum(self.cov[e] for e in blk)),
                       blocking_covered_max=int(max([self.cov[e] for e in blk], default=0)), direct=bool(cross_blk),
                       false_merge=bool(fm[0][0] or fm[1][0]), false_merge_lightness=bool(fm[0][1] or fm[1][1]),
                       dist_contour_px=dist, straddle=bool(self.straddle[x["e"][0]] or self.straddle[x["e"][1]]),
                       crossing=[x["r"], x["c"]])
            if self.mode == "v1":
                rec |= dict(n_refusals=len(refs), last_outcome=(last["outcome"] if last else None),
                            last_blocking=[list(b) for b in last["blocking"]] if last else [],
                            log_consistent=bool((last["outcome"] if last else None) == want or (cls == "d" and last is None)))
            if best is None or PRIO[cls] < PRIO[best["cls"]]:
                best = rec
        return (best["cls"] if best else "d"), best


def fm_regions(cells: dict) -> dict:
    """region -> (has a false-merged m or b pair inside it, any of them lightness-like)."""
    out = {}
    for c in cells.values():
        if c["type"] in ("m", "b") and c["fm"]:
            r = c["la"]
            a, l = out.get(r, (False, False))
            out[r] = (True, l or c.get("mcls") == "lightness")
    return out
