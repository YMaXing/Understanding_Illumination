"""Region builder v4 (Phase 8d Part B, parallel; METRICS.md "Phase 8d (parallel)"): evidence-typed support, a two-phase
merge order and conflict-driven repair. S1, coverage (v1 rule) and keep_split (v1 rule) are unchanged.

B1, support. Each Γ_uv pixel (regions.gamma_triples) takes the first class that applies:
  covered         v1's coverage rule (a node with p_mat ≥ tau_mat within r_b); weight 0 here (it counts toward keep_split)
  step-supported  within support_px (2) of a relaxed, unsuppressed illumination node (policy output `relaxed`); w_step
  weak ridge      S1 surface f ∈ [0.5, 1) and no graph node within support_px; w_weak
  no ridge        f < 0.5; w_none
  other           anything else (f ≥ 1 without a node, or f ∈ [0.5, 1) next to a non-relaxed node); weight 0
  support_uv = (Σ class weights over Γ_uv) × s_uv, s_uv = max(0, 1 − d_uv / lo) (d_uv: region_distance on the unit
  statistics, fixed per unit pair, as v3). A region pair's support is the sum over the unit edges between them.
B2, two phases.
  phase 1 (safe): adjacent regions merge, in descending support, iff no cannot-link (keep_split between members), and on
  their current robust statistics |Δ·n̄| ≤ dpar_max (n̄ = unit(isd_a + isd_b), Δ = level_a − level_b) and D_mu ≤ lo / 2.
  phase 2: every remaining adjacent pair, in descending support, under v1's rules: refused on a cannot-link, vetoed if
  D_mu > lo, else merged. A refused pair is reconsidered only after one of its regions changes (as v1).
  Merge forest: each merge adds one tree edge between the two regions' highest-support adjacent unit pair (ties: smaller
  unit ids), labelled with the merge's phase and support. A region's tree edges span its units, so undoing a merge
  (removing its edge) splits the region into exactly two parts, each a connected set of adjacent units.
B3, conflict-driven repair (phase 2, conflict_split on). Trigger: a phase-2 pair (R, R′) refused by a cannot-link, with
  support ≥ the median support over all adjacent region pairs at the start of phase 2. Conflicting units: the members of
  R (of R′) with a keep_split edge to a member of R′ (of R).
  Search (separation test): every phase-2 tree edge of R, and of R′. Removing it splits the region X into a subtree part
  and the rest; it qualifies iff one part, K, holds no conflicting unit and is adjacent to the other region, and the
  other part, D, holds all of X's conflicting units. Conflicts on both sides: a single cut on either side resolves the
  pair (the cannot-links need a member on each side), so both sides are searched and the cut with the smallest S_old
  wins (ties: the earlier merge). Repair iff S_old < S_new: remove the edge (X → K, D; new statistics), then merge (K,
  other region) if it is admissible now (no cannot-link by construction; D_mu ≤ lo), and re-queue the neighbours.
  The cut is made only if the new merge is admissible after it (D_mu(K, other) ≤ lo on K's statistics; no cannot-link by
  construction); otherwise the refusal stays (counted as repair_merge_vetoed).
  Guards: phase-1 edges are never cut; a repair's own merge is never cut (protected), so only original phase-2 merges are
  cut, each at most once, and repairs cannot undo each other (a label-free smoke run without this guard ping-ponged to
  the cap); repair_cap per image; deterministic order (heap keys, then region ids). D keeps its cannot-link to the
  merged region, so it cannot re-merge into it.
Merge log rows (step, a, b, value, outcome), a / b = the regions' smallest unit ids: outcome 0 merge (value = support;
the phase is in `phases`), 1 cannot-link refusal, 2 veto, 3 repair (a / b = the cut tree edge's units, value = S_old).
"""

from __future__ import annotations

import heapq

import numpy as np

from . import regions as RE
from .policy import dist_to

SUPPORT_PX = 2.0


def support_classes(units, mat, relaxed, nodes, f, prm):
    """Per unit edge (rows of the RAG order): weighted support sum, and per-class pixel counts."""
    T = RE.gamma_triples(units)
    pix = T[:, 2]
    cov = (dist_to(mat) <= prm.r_b).ravel()[pix]
    step = (dist_to(relaxed) <= SUPPORT_PX).ravel()[pix] & ~cov
    near_node = (dist_to(nodes) <= SUPPORT_PX).ravel()[pix]
    fv = f.ravel()[pix]
    weak = ~cov & ~step & ~near_node & (fv >= 0.5) & (fv < 1.0)
    none = ~cov & ~step & ~weak & (fv < 0.5)
    other = ~cov & ~step & ~weak & ~none
    w = prm.w_step * step + prm.w_weak * weak + prm.w_none * none
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.bincount(inv, weights=w, minlength=len(uv))
    counts = {k: np.bincount(inv, weights=m.astype(float), minlength=len(uv)).astype(np.int64)
              for k, m in (("covered", cov), ("step", step), ("weak", weak), ("none", none), ("other", other))}
    return uv, sums, counts


class TwoPhase:
    def __init__(self, units, R, keep, wsum, im, prm, base):
        self.prm, self.im = prm, im
        self.K = int(units.max())
        self.ust = base
        self.core = {k: base[k].idx for k in base}
        self.unb = {k: {} for k in range(1, self.K + 1)}            # unit -> {unit: (support, keep)}
        for (u, v, _, _), ks, ws in zip(R[:, :4], keep, wsum):
            u, v = int(u), int(v)
            d = RE.region_distance(base[u], base[v], prm)
            s = max(0.0, 1.0 - d / prm.veto_threshold) if np.isfinite(d) else 0.0
            self.unb[u][v] = self.unb[v][u] = (float(ws) * s, bool(ks))
        self.reg = np.arange(self.K + 1)                             # unit -> region id
        self.mem = {k: [k] for k in range(1, self.K + 1)}
        self.st = {k: base[k] for k in range(1, self.K + 1)}
        self.ver = {k: 0 for k in range(1, self.K + 1)}
        self.next_id = self.K + 1
        self.tree = {k: {} for k in range(1, self.K + 1)}           # unit -> {unit: event id}
        self.events = []                                             # dict(phase, support, edge)
        self.log, self.step = [], 0
        self.repairs = []
        self.counts = dict(merge_phase1=0, merge_phase2=0, cannot_link=0, appearance_veto=0, phase1_refused=0, repair=0,
                           repair_trigger=0, repair_no_cut=0, repair_not_cheaper=0, repair_merge_vetoed=0)

    # ---- region adjacency (recomputed from unit edges: exact under merges and splits) ----
    def adj(self, r):
        out = {}
        for u in self.mem[r]:
            for v, (s, ks) in self.unb[u].items():
                q = self.reg[v]
                if q != r:
                    a = out.setdefault(q, [0.0, 0, None])
                    a[0] += s
                    a[1] += ks
                    if a[2] is None or (s, -min(u, v), -max(u, v)) > a[2][0]:
                        a[2] = ((s, -min(u, v), -max(u, v)), (u, v))
        return out

    def rep(self, r):
        return min(self.mem[r])

    def push(self, heap, r):
        for q, (s, _, _) in self.adj(r).items():
            a, b = (r, q) if self.rep(r) < self.rep(q) else (q, r)
            heapq.heappush(heap, (-s, self.rep(a), self.rep(b), a, b, self.ver[a], self.ver[b]))

    def pair_ok_phase1(self, a, b):
        A, B = self.st[a], self.st[b]
        if A.n == 0 or B.n == 0:
            return False
        n = A.isd + B.isd
        n = n / max(np.linalg.norm(n), 1e-12)
        dpar = abs(float(n @ (A.level - B.level)))
        return dpar <= self.prm.dpar_max and RE.region_distance(A, B, self.prm) <= self.prm.veto_threshold / 2

    def merge(self, a, b, phase, support, edge):
        ra, rb = self.rep(a), self.rep(b)
        keep, drop = (a, b) if ra < rb else (b, a)
        self.st[keep] = RE.merged_stats(self.im, self.st[keep], self.st[drop])
        for u in self.mem[drop]:
            self.reg[u] = keep
        self.mem[keep] += self.mem.pop(drop)
        del self.st[drop], self.ver[drop]
        self.ver[keep] += 1
        eid = len(self.events)
        self.events.append(dict(phase=phase, support=support, edge=edge))
        u, v = edge
        self.tree[u][v] = self.tree[v][u] = eid
        self.log.append((self.step, min(ra, rb), max(ra, rb), support, 0))
        self.step += 1
        self.counts[f"merge_phase{phase}"] += 1
        return keep

    def refuse(self, a, b, d, oc):
        self.log.append((self.step, min(self.rep(a), self.rep(b)), max(self.rep(a), self.rep(b)), d, oc))
        self.step += 1

    # ---- phases ----
    def run(self, conflict_split: bool):
        heap = []
        for r in range(1, self.K + 1):
            self.push(heap, r)
        while heap:                                                  # phase 1
            s, _, _, a, b, va, vb = heapq.heappop(heap)
            if a not in self.ver or b not in self.ver or self.ver[a] != va or self.ver[b] != vb:
                continue
            ad = self.adj(a).get(b)
            if ad is None:
                continue
            if ad[1] > 0 or not self.pair_ok_phase1(a, b):
                self.counts["phase1_refused"] += 1
                continue
            k = self.merge(a, b, 1, ad[0], ad[2][1])
            self.push(heap, k)
        heap = []
        sup = []
        for r in sorted(self.mem):
            for q, (s, _, _) in self.adj(r).items():
                if self.rep(r) < self.rep(q):
                    sup.append(s)
            self.push(heap, r)
        self.median2 = float(np.median(sup)) if sup else float("inf")
        while heap:                                                  # phase 2
            s, _, _, a, b, va, vb = heapq.heappop(heap)
            if a not in self.ver or b not in self.ver or self.ver[a] != va or self.ver[b] != vb:
                continue
            ad = self.adj(a).get(b)
            if ad is None:
                continue
            d = RE.region_distance(self.st[a], self.st[b], self.prm)
            if ad[1] > 0:
                self.refuse(a, b, d, 1)
                self.counts["cannot_link"] += 1
                if conflict_split and ad[0] >= self.median2 and len(self.repairs) < self.prm.repair_cap:
                    self.counts["repair_trigger"] += 1
                    for r in self.try_repair(a, b, ad[0]):
                        self.push(heap, r)
                continue
            if not (d <= self.prm.veto_threshold):
                self.refuse(a, b, d, 2)
                self.counts["appearance_veto"] += 1
                continue
            k = self.merge(a, b, 2, ad[0], ad[2][1])
            self.push(heap, k)

    # ---- B3 ----
    def cuts(self, X, Y):
        """Qualifying phase-2 cuts of region X against Y: [(S_old, event id, K units, D units)]."""
        memX = self.mem[X]
        inY = set(self.mem[Y])
        conf = {u for u in memX if any(ks and v in inY for v, (_, ks) in self.unb[u].items())}
        adjY = {u for u in memX if any(v in inY for v in self.unb[u])}
        root = min(memX)
        parent, order, stack, seen = {root: (None, None)}, [], [root], {root}
        while stack:
            u = stack.pop()
            order.append(u)
            for v, e in sorted(self.tree[u].items()):
                if v not in seen and self.reg[v] == X:
                    seen.add(v)
                    parent[v] = (u, e)
                    stack.append(v)
        if len(seen) != len(memX):
            raise RuntimeError("merge forest does not span its region")
        cc = {u: int(u in conf) for u in memX}
        ca = {u: int(u in adjY) for u in memX}
        for u in reversed(order):
            p, _ = parent[u]
            if p is not None:
                cc[p] += cc[u]
                ca[p] += ca[u]
        out = []
        totc, tota = cc[root], ca[root]
        for u in order:
            p, e = parent[u]
            if p is None or self.events[e]["phase"] != 2 or self.events[e].get("protected"):
                continue
            if cc[u] == totc and tota - ca[u] > 0:                  # D = subtree, K = rest
                out.append((self.events[e]["support"], e, u, "rest"))
            elif cc[u] == 0 and ca[u] > 0:                           # K = subtree, D = rest
                out.append((self.events[e]["support"], e, u, "subtree"))
        return out, parent, order

    def subtree(self, start, parent, order):
        kids = {}
        for u in order:
            p, _ = parent[u]
            if p is not None:
                kids.setdefault(p, []).append(u)
        out, stack = [], [start]
        while stack:
            u = stack.pop()
            out.append(u)
            stack += kids.get(u, [])
        return out

    def try_repair(self, R, Rp, S_new):
        best = None
        for X, Y in ((R, Rp), (Rp, R)):
            cs, parent, order = self.cuts(X, Y)
            for S_old, e, u, which in cs:
                key = (S_old, e)
                if best is None or key < best[0]:
                    best = (key, X, Y, u, which, parent, order)
        if best is None:
            self.counts["repair_no_cut"] += 1
            return []
        (S_old, e), X, Y, u, which, parent, order = best
        if not S_old < S_new:
            self.counts["repair_not_cheaper"] += 1
            return []
        sub = self.subtree(u, parent, order)
        rest = sorted(set(self.mem[X]) - set(sub))
        K_units, D_units = (rest, sorted(sub)) if which == "rest" else (sorted(sub), rest)
        stK = RE.stats_of(self.im, np.concatenate([self.core[v] for v in K_units]))
        if not (RE.region_distance(stK, self.st[Y], self.prm) <= self.prm.veto_threshold):
            self.counts["repair_merge_vetoed"] += 1                  # the new merge would be vetoed: no cut
            return []
        a, b = self.events[e]["edge"]
        del self.tree[a][b], self.tree[b][a]
        self.events[e]["undone"] = True
        self.log.append((self.step, min(a, b), max(a, b), S_old, 3))
        self.step += 1
        new = []
        for part in (K_units, D_units):
            nid = self.next_id
            self.next_id += 1
            self.mem[nid] = list(part)
            for v in part:
                self.reg[v] = nid
            self.st[nid] = RE.stats_of(self.im, np.concatenate([self.core[v] for v in part]))
            self.ver[nid] = 0
            new.append(nid)
        del self.mem[X], self.st[X], self.ver[X]
        Kid, Did = new
        rec = dict(undone_event=e, S_old=S_old, S_new=S_new, K_units=K_units, D_units=D_units,
                   other_units=sorted(self.mem[Y]), merged=False)
        self.counts["repair"] += 1
        ad = self.adj(Kid).get(Y)
        if ad is None or ad[1] != 0:
            raise RuntimeError("repair: K lost its adjacency to the other region, or gained a cannot-link")
        k = self.merge(Kid, Y, 2, ad[0], ad[2][1])
        self.events[-1]["protected"] = True                          # a repair's merge is never undone (no ping-pong)
        rec["merged"] = True
        new = [k, Did]
        self.repairs.append(rec)
        return new

    def result(self):
        reps = sorted(self.mem, key=lambda r: min(self.mem[r]))
        lab = {r: i + 1 for i, r in enumerate(reps)}
        rep = np.zeros(self.K + 1, np.int64)
        for r in reps:
            for u in self.mem[r]:
                rep[u] = lab[r]
        return rep


def build_v4(units, R, keep, im, prm, base, extra):
    """(unit -> region label 1..N, merge log, counts, info) for region builder v4."""
    uv, wsum, cls = support_classes(units, extra["mat"], extra["relaxed"], extra["nodes"], extra["f"], prm)
    if not np.array_equal(uv, R[:, :2]):
        raise RE.RegionError("support edges differ from the RAG")
    tp = TwoPhase(units, R, keep, wsum, im, prm, base)
    tp.run(prm.conflict_split)
    info = dict(counts=tp.counts, median_phase2_support=tp.median2,
                class_px={k: int(v.sum()) for k, v in cls.items()},
                repairs=[dict(r, K_units=[int(x) for x in r["K_units"]], D_units=[int(x) for x in r["D_units"]],
                              other_units=[int(x) for x in r["other_units"]]) for r in tp.repairs])
    return tp.result(), np.array(tp.log, np.float64).reshape(-1, 5), tp.counts, info
