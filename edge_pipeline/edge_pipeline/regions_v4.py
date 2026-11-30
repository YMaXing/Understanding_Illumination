"""Region builder v4, V2 and V3 (Phase 8d, revised scope; METRICS.md "Phase 8d (parallel)"): evidence-tiered merge order
with cycle-based repair (V2), plus asymmetric cannot-links at ambiguous step boundaries (V3). S1 (v1's, or V1's), v1's
coverage and keep_split (L_min 8, φ 0.5) and the masks are unchanged.

Per unit edge (u, v) (a RAG row): |Γ_uv|; covered (v1 rule); step-covered = Γ pixels within step_px of a relaxed,
unsuppressed illumination node (policy output `relaxed`); the attraction A_uv = (|Γ| − covered) · max(0, 1 − d_uv / lo)
(v3's, d_uv = region_distance on the unit statistics); its Q2 contour points (pair-scale along-n depths from Q2's cache,
darkening only) within point_px of its Γ; the H29 continuation flag (P2: an H29 contour endpoint within p2_dist of its Γ
with the contour's outward direction within p2_angle of Γ's PCA tangent); the units' raw jump |Δ_raw·n̄| (robust levels).
Region pairs sum these over the unit edges between them.

V2, order: a candidate (adjacent regions r1, r2) is
  tier 1: covered = 0, step-covered = 0 and |Δ_raw·n̄| ≤ tier1_dpar (robust levels, n̄ = unit(isd_1 + isd_2)); key |Δ_raw·n̄|
  tier 2: step-covered / |Γ| ≥ tier2_step_cov and covered = 0; key D_mu (region_distance)
  tier 3: otherwise; key |Δ_raw·n̄|
  popped in (tier, key, smaller unit ids) order, re-queued whenever a region changes. On pop: refused on a cannot-link
  (keep_split or added), vetoed if D_mu > lo, else merged; the merge's tree edge is the candidate edge, the
  highest-attraction unit edge between the two regions that is not a cannot-link (ties: smaller unit ids).
V2, repair (repair on): a cannot-link refusal of (r1, r2) with a candidate edge (x, y), x ∈ r1, y ∈ r2. While a
  cannot-link (u, v), u ∈ reg(x), v ∈ reg(y), remains (taken in unit-id order): the cycle is the tree path x → u in reg(x),
  (u, v), the tree path v → y in reg(y), and (x, y). Its committed boundaries (the tree edges on the two paths) are ranked:
  P1 protected (never undone): its points' majority contour equals that of another boundary on the cycle or of (x, y),
     and their median depths agree within p1_depth_tol;
  then, lexicographically: P2 (continues an H29 contour) first; P3 the larger |depth − ρ| (ρ = the image's Q2 ρ, K = 1)
     for a boundary with points, else its units' raw jump; P4 the smaller merge support (the attraction summed at merge
     time); then unit ids.
  The top boundary is undone (tree edge removed: the region splits into two connected parts) and becomes a cannot-link;
  "decided by" = the first criterion separating it from the runner-up (P2 / P3 / P4; "only" if alone). If every boundary
  on a cycle is protected the repair stops. When no cannot-link remains, (reg(x), reg(y)) merges if D_mu ≤ lo.
  A boundary undone is a cannot-link for good, so it is undone at most once: termination and determinism.
V3 (v3_delta_rho set): a tier-2 candidate becomes a direct cannot-link (every unit edge between the two regions) if its
  pooled point depth d (median of the points of all its unit edges) has |d − ρ| > v3_delta_rho, or if R3′ fires:
  dark.level · n̄ + |ρ| − anchor > 0, with dark the region of lower mean robust level and anchor Q2's per-image anchor
  (the 99.5th percentile of log-RGB along the image's median ISD). No repair follows a direct cannot-link.
Merge log rows (step, a, b, value, outcome): 0 merge (value = the tier key), 1 cannot-link refusal, 2 veto, 3 repair
undo (a, b = the undone unit pair; value = 2, 3, 4 for P2, P3, P4, 0 for "only"), 4 V3 conversion (value = the depth or nan).
"""

from __future__ import annotations

import heapq
import json
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from . import regions as RE
from . import sources as SRC
from .hashing import file_sha256
from .policy import dist_to

RHO_DIR = SRC.OUT / "phase8d_rev" / "rho"
DECIDE = {"P2": 2, "P3": 3, "P4": 4, "only": 0}


def load_rho(stem: str) -> dict:
    """Q2's label-free cache: ρ (K = 1), the anchor along the image's median ISD, and the contour points."""
    SRC.assert_allowed(stem)
    info = json.loads((RHO_DIR / f"{stem}.json").read_text())
    p = RHO_DIR / f"{stem}.npz"
    if file_sha256(p) != info["npz_sha256"]:
        raise RE.RegionError(f"{stem}: rho cache differs from its record")
    with np.load(p) as z:
        pts = {k: z[k] for k in z.files}
    return dict(rho=info["rho_K1"][0], anchor=info["anchor_med"], pts=pts, sha256=info["npz_sha256"])


def h29_endpoints(mat):
    """H29 contour endpoints (8-components ≥ 10 px; exactly one 8-neighbour) and outward PCA directions (8 px)."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mat, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    nbr = ndi.convolve(mat.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - 1
    out = []
    for r, c in zip(*np.nonzero(mat & (nbr == 1))):
        k = lab[r, c]
        if size[k] < 10:
            continue
        rr, cc = np.nonzero(lab[max(r - 8, 0):r + 9, max(c - 8, 0):c + 9] == k)
        rr, cc = rr + max(r - 8, 0), cc + max(c - 8, 0)
        sel = (rr - r) ** 2 + (cc - c) ** 2 <= 64
        P = np.c_[rr[sel], cc[sel]].astype(float)
        if len(P) < 3:
            continue
        m = P.mean(0)
        _, _, vt = np.linalg.svd(P - m, full_matrices=False)
        d = vt[0] if vt[0] @ (np.array([r, c]) - m) >= 0 else -vt[0]
        out.append((r, c, d))
    return out


def line_angle(u, v):
    c = abs(float(u @ v)) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
    return float(np.degrees(np.arccos(min(c, 1.0))))


def edge_features(units, R, base, prm, relaxed, h29, rho):
    """Per RAG row: dict(gamma, covered, step, A, pts (point indices), p2, jump)."""
    T = RE.gamma_triples(units)
    W = units.shape[1]
    uv, inv = np.unique(T[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(uv, R[:, :2]):
        raise RE.RegionError("Γ edges differ from the RAG")
    step = (dist_to(relaxed) <= prm.step_px).ravel()[T[:, 2]] if relaxed.any() else np.zeros(len(T), bool)
    stepc = np.bincount(inv, weights=step.astype(float), minlength=len(uv)).astype(np.int64)
    rr, cc = T[:, 2] // W, T[:, 2] % W
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uv) + 1))
    P = rho["pts"]
    dark = P["depth"] < 0
    ptree = cKDTree(np.c_[P["pr"][dark], P["pc"][dark]]) if dark.any() else None
    pidx = np.flatnonzero(dark)
    ends = h29_endpoints(h29)
    etree = cKDTree(np.array([(r, c) for r, c, _ in ends], float)) if ends else None
    feats = []
    for i, (u, v, g, cov) in enumerate(R[:, :4]):
        sel = order[bounds[i]:bounds[i + 1]]
        px = np.c_[rr[sel], cc[sel]].astype(float)
        d = RE.region_distance(base[int(u)], base[int(v)], prm)
        s = max(0.0, 1.0 - d / prm.veto_threshold) if np.isfinite(d) else 0.0
        pts = []
        if ptree is not None:
            hits = ptree.query_ball_point(px, prm.point_px)
            pts = sorted({int(pidx[j]) for h in hits for j in h})
        p2 = False
        if etree is not None and len(px) >= 2:
            near = sorted({j for h in etree.query_ball_point(px, prm.p2_dist) for j in h})
            if near:
                _, _, vt = np.linalg.svd(px - px.mean(0), full_matrices=False)
                p2 = any(line_angle(ends[j][2], vt[0]) <= prm.p2_angle for j in near)
        a, b = base[int(u)], base[int(v)]
        if a.n and b.n:
            nb = a.isd + b.isd
            nb = nb / max(np.linalg.norm(nb), 1e-12)
            jump = abs(float(nb @ (a.level - b.level)))
        else:
            jump = float("inf")
        feats.append(dict(gamma=int(g), covered=int(cov), step=int(stepc[i]), A=float((g - cov) * s), pts=pts, p2=p2, jump=jump))
    return feats


class Tiered:
    def __init__(self, units, R, keep, im, prm, base, extra):
        self.prm, self.im = prm, im
        self.K = int(units.max())
        self.core = {k: base[k].idx for k in base}
        self.rho, self.anchor = extra["rho"]["rho"], extra["rho"]["anchor"]
        self.depth = extra["rho"]["pts"]["depth"]
        self.contour = extra["rho"]["pts"]["contour"]
        self.F = edge_features(units, R, base, prm, extra["relaxed"], extra["h29"], extra["rho"])
        self.rows = {}
        self.unb = {k: {} for k in range(1, self.K + 1)}
        for i, ((u, v), ks) in enumerate(zip(R[:, :2], keep)):
            u, v = int(u), int(v)
            self.unb[u][v] = self.unb[v][u] = i
            self.rows[(u, v)] = i
        self.cl = set(int(i) for i in np.flatnonzero(keep))          # cannot-link rows (keep_split, then added)
        self.added = set()
        self.reg = np.arange(self.K + 1)
        self.mem = {k: [k] for k in range(1, self.K + 1)}
        self.st = {k: base[k] for k in range(1, self.K + 1)}
        self.ver = {k: 0 for k in range(1, self.K + 1)}
        self.next_id = self.K + 1
        self.tree = {k: {} for k in range(1, self.K + 1)}          # unit -> {unit: support at merge}
        self.log, self.step = [], 0
        self.repairs = []
        self.counts = dict(merge_tier1=0, merge_tier2=0, merge_tier3=0, cannot_link=0, appearance_veto=0, v3_converted=0,
                           repair_attempted=0, repair_completed=0, repair_failed_protected=0, repair_direct=0, undone=0,
                           decided_P2=0, decided_P3=0, decided_P4=0, decided_only=0, protected_skips=0)

    # ---- region pairs ----
    def between(self, a, b):
        return [self.unb[u][v] for u in self.mem[a] for v in self.unb[u] if self.reg[v] == b]

    def adj_rows(self, a):
        """{neighbouring region: [RAG rows between them]} in one pass over a's members."""
        out = {}
        for u in self.mem[a]:
            for v, i in self.unb[u].items():
                q = self.reg[v]
                if q != a:
                    out.setdefault(q, []).append(i)
        return out

    def rep(self, r):
        return min(self.mem[r])

    def dpar(self, a, b):
        A, B = self.st[a], self.st[b]
        if A.n == 0 or B.n == 0:
            return float("inf"), None
        n = A.isd + B.isd
        n = n / max(np.linalg.norm(n), 1e-12)
        return abs(float(n @ (A.level - B.level))), n

    def tier(self, a, b, rows=None):
        rows = self.between(a, b) if rows is None else rows
        g = sum(self.F[i]["gamma"] for i in rows)
        cov = sum(self.F[i]["covered"] for i in rows)
        stp = sum(self.F[i]["step"] for i in rows)
        dp, _ = self.dpar(a, b)
        if self.prm.order == "v1":                                   # Phase 8e Part B: v1's order (ascending D_mu)
            return 1, RE.region_distance(self.st[a], self.st[b], self.prm), rows
        if cov == 0 and stp == 0 and dp <= self.prm.tier1_dpar:
            return 1, dp, rows
        if cov == 0 and g and stp / g >= self.prm.tier2_step_cov:
            return 2, RE.region_distance(self.st[a], self.st[b], self.prm), rows
        return 3, dp, rows

    def push(self, heap, r):
        for q, rows in self.adj_rows(r).items():
            a, b = (r, q) if self.rep(r) < self.rep(q) else (q, r)
            t, key, _ = self.tier(a, b, rows)
            heapq.heappush(heap, (t, key, self.rep(a), self.rep(b), a, b, self.ver[a], self.ver[b]))

    def candidate_edge(self, rows, a):
        best = None
        for i in rows:
            if i in self.cl:
                continue
            u, v = (int(x) for x in self.R[i, :2])
            key = (-self.F[i]["A"], u, v)
            if best is None or key < best[0]:
                best = (key, (u, v) if self.reg[u] == a else (v, u), i)
        return best

    def merge(self, a, b, edge, support, value):
        ra, rb = self.rep(a), self.rep(b)
        keep, drop = (a, b) if ra < rb else (b, a)
        self.st[keep] = RE.merged_stats(self.im, self.st[keep], self.st[drop])
        for u in self.mem[drop]:
            self.reg[u] = keep
        self.mem[keep] += self.mem.pop(drop)
        del self.st[drop], self.ver[drop]
        self.ver[keep] += 1
        x, y = edge
        self.tree[x][y] = self.tree[y][x] = support
        self.log.append((self.step, min(ra, rb), max(ra, rb), value, 0))
        self.step += 1
        return keep

    # ---- boundary scores ----
    def edge_depth(self, i):
        p = self.F[i]["pts"]
        if not p:
            return None, None
        c = np.bincount(self.contour[p]).argmax() if len(p) else None
        return float(np.median(self.depth[p])), int(c)

    def path(self, region, src, dst):
        """Tree path (list of unit pairs) from src to dst inside region."""
        prev = {src: None}
        dq = deque([src])
        while dq:
            u = dq.popleft()
            if u == dst:
                break
            for v in self.tree[u]:
                if v not in prev and self.reg[v] == region:
                    prev[v] = u
                    dq.append(v)
        if dst not in prev:
            raise RuntimeError("tree does not connect its region")
        out, u = [], dst
        while prev[u] is not None:
            out.append((prev[u], u))
            u = prev[u]
        return out

    def split(self, a, b):
        """Remove tree edge (a, b); its region splits into the part holding a and the rest. Returns the two new ids."""
        r = self.reg[a]
        del self.tree[a][b], self.tree[b][a]
        seen, dq = {a}, deque([a])
        while dq:
            u = dq.popleft()
            for v in self.tree[u]:
                if v not in seen and self.reg[v] == r:
                    seen.add(v)
                    dq.append(v)
        parts = (sorted(seen), sorted(set(self.mem[r]) - seen))
        del self.mem[r], self.st[r], self.ver[r]
        new = []
        for part in parts:
            nid = self.next_id
            self.next_id += 1
            self.mem[nid] = part
            for v in part:
                self.reg[v] = nid
            self.st[nid] = RE.stats_of(self.im, np.concatenate([self.core[v] for v in part]))
            self.ver[nid] = 0
            new.append(nid)
        return new

    def try_repair(self, a, b):
        ce = self.candidate_edge(self.between(a, b), a)
        if ce is None:
            self.counts["repair_direct"] += 1
            return []
        _, (x, y), ci = ce
        self.counts["repair_attempted"] += 1
        changed, undone = set(), []
        cand_depth = self.edge_depth(ci)
        while True:
            r1, r2 = self.reg[x], self.reg[y]
            block = sorted((min(u, v), max(u, v)) for i in self.between(r1, r2) if i in self.cl
                           for u, v in [tuple(int(z) for z in self.R[i, :2])])
            if not block:
                break
            u, v = block[0]
            if self.reg[u] != r1:
                u, v = v, u
            cyc = self.path(r1, x, u) + self.path(r2, y, v)
            info = []
            for (p, q) in cyc:
                i = self.rows[(min(p, q), max(p, q))]
                d, c = self.edge_depth(i)
                info.append(dict(e=(min(p, q), max(p, q)), row=i, depth=d, contour=c, p2=self.F[i]["p2"], jump=self.F[i]["jump"],
                                 support=self.tree[p][q]))
            others = info + [dict(e=None, depth=cand_depth[0], contour=cand_depth[1])]
            if self.prm.repair_mode == "p2_only":                    # Phase 8e Part B: one P2 boundary with evidence, once
                ok = [k for k in info if k["p2"] and (self.F[k["row"]]["step"] > 0 or self.F[k["row"]]["covered"] > 0)]
                if not ok or undone:
                    self.counts["repair_failed_protected"] += 1 if not ok and not undone else 0
                    self.counts["repair_no_p2"] = self.counts.get("repair_no_p2", 0) + (not ok and not undone)
                    break
                ok.sort(key=lambda k: (-(abs(k["depth"] - self.rho) if (k["depth"] is not None and np.isfinite(self.rho)) else k["jump"]),
                                       k["support"], k["e"]))
                cands = [(0, 0, 0, ok[0]["e"], ok[0])]
                why = "P2"
                p, q = ok[0]["e"]
                changed.discard(self.reg[p])
                changed.update(self.split(p, q))
                self.cl.add(ok[0]["row"])
                self.added.add(ok[0]["row"])
                self.counts["undone"] += 1
                self.counts["decided_P2"] += 1
                self.log.append((self.step, p, q, DECIDE[why], 3))
                self.step += 1
                undone.append(dict(e=[p, q], why=why, depth=ok[0]["depth"], p2=True))
                continue
            cands = []
            for k in info:
                prot = k["depth"] is not None and any(o is not k and o["contour"] is not None and o["contour"] == k["contour"]
                                                     and abs(o["depth"] - k["depth"]) <= self.prm.p1_depth_tol for o in others)
                if prot:
                    self.counts["protected_skips"] += 1
                    continue
                p3 = abs(k["depth"] - self.rho) if (k["depth"] is not None and np.isfinite(self.rho)) else k["jump"]
                cands.append((-int(k["p2"]), -p3, k["support"], k["e"], k))
            if not cands:
                self.counts["repair_failed_protected"] += 1
                break
            cands.sort(key=lambda z: z[:4])
            top = cands[0]
            if len(cands) == 1:
                why = "only"
            elif top[0] != cands[1][0]:
                why = "P2"
            elif abs(top[1] - cands[1][1]) > 1e-12:
                why = "P3"
            else:
                why = "P4"
            p, q = top[4]["e"]
            for z in (self.reg[p],):
                changed.discard(z)
            changed.update(self.split(p, q))
            self.cl.add(top[4]["row"])
            self.added.add(top[4]["row"])
            self.counts["undone"] += 1
            self.counts[f"decided_{why}"] += 1
            self.log.append((self.step, p, q, DECIDE[why], 3))
            self.step += 1
            undone.append(dict(e=[p, q], why=why, depth=top[4]["depth"], p2=bool(top[4]["p2"])))
        r1, r2 = self.reg[x], self.reg[y]
        done = False
        if not any(i in self.cl for i in self.between(r1, r2)) and RE.region_distance(self.st[r1], self.st[r2], self.prm) <= self.prm.veto_threshold:
            rows = self.between(r1, r2)
            ce2 = self.candidate_edge(rows, r1)
            k = self.merge(r1, r2, ce2[1], sum(self.F[i]["A"] for i in rows), -1.0)
            changed = {z for z in changed if z in self.mem} | {k}
            self.counts["repair_completed"] += 1
            done = True
        self.repairs.append(dict(candidate=[x, y], undone=undone, completed=done))
        return [z for z in changed if z in self.mem]

    def v3_convert(self, a, b, rows):
        p = sorted({j for i in rows for j in self.F[i]["pts"]})
        d = float(np.median(self.depth[p])) if p else None
        fire = d is not None and np.isfinite(self.rho) and abs(d - self.rho) > self.prm.v3_delta_rho
        if not fire and np.isfinite(self.rho):
            A, B = self.st[a], self.st[b]
            dp, n = self.dpar(a, b)
            if n is not None:
                dark = A if A.level.mean() <= B.level.mean() else B
                fire = float(dark.level @ n) + abs(self.rho) - self.anchor > 0
        if fire:
            for i in rows:
                self.cl.add(i)
                self.added.add(i)
            self.counts["v3_converted"] += 1
            self.log.append((self.step, self.rep(a), self.rep(b), d if d is not None else float("nan"), 4))
            self.step += 1
        return fire

    def run(self):
        heap = []
        for r in range(1, self.K + 1):
            self.push(heap, r)
        while heap:
            t, key, _, _, a, b, va, vb = heapq.heappop(heap)
            if a not in self.ver or b not in self.ver or self.ver[a] != va or self.ver[b] != vb:
                continue
            t, key, rows = self.tier(a, b)
            if not rows:
                continue
            if t == 2 and self.prm.v3_delta_rho is not None and not any(i in self.cl for i in rows):
                if self.v3_convert(a, b, rows):
                    continue
            if any(i in self.cl for i in rows):
                self.log.append((self.step, min(self.rep(a), self.rep(b)), max(self.rep(a), self.rep(b)), key, 1))
                self.step += 1
                self.counts["cannot_link"] += 1
                if self.prm.repair:
                    for r in self.try_repair(a, b):
                        self.push(heap, r)
                continue
            if not (RE.region_distance(self.st[a], self.st[b], self.prm) <= self.prm.veto_threshold):
                self.log.append((self.step, min(self.rep(a), self.rep(b)), max(self.rep(a), self.rep(b)), key, 2))
                self.step += 1
                self.counts["appearance_veto"] += 1
                continue
            ce = self.candidate_edge(rows, a)
            k = self.merge(a, b, ce[1], sum(self.F[i]["A"] for i in rows), key)
            self.counts[f"merge_tier{t}"] += 1
            self.push(heap, k)

    def result(self):
        reps = sorted(self.mem, key=lambda r: min(self.mem[r]))
        lab = {r: i + 1 for i, r in enumerate(reps)}
        rep = np.zeros(self.K + 1, np.int64)
        for r in reps:
            for u in self.mem[r]:
                rep[u] = lab[r]
        return rep


def build_tiered(units, R, keep, im, prm, base, extra):
    """(unit -> region label, merge log, counts, info, added cannot-link flags per RAG row)."""
    tp = Tiered.__new__(Tiered)
    tp.R = R
    Tiered.__init__(tp, units, R, keep, im, prm, base, extra)
    tp.run()
    added = np.zeros(len(R), bool)
    added[sorted(tp.added)] = True
    info = dict(counts=tp.counts, rho=tp.rho, rho_sha256=extra["rho"]["sha256"], repairs=tp.repairs)
    counts = dict(merge=tp.counts["merge_tier1"] + tp.counts["merge_tier2"] + tp.counts["merge_tier3"] + tp.counts["repair_completed"],
                  cannot_link=tp.counts["cannot_link"], appearance_veto=tp.counts["appearance_veto"])
    return tp.result(), np.array(tp.log, np.float64).reshape(-1, 5), counts, info, added
