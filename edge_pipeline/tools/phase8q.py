#!/usr/bin/env python3
"""Phase 8q (METRICS.md "Phase 8q (parallel)"): are configuration 3's false merges at lightness-like material edges direct
or chained? CPU only; reads bundles and caches, writes outputs/phase8q/ only.

    edge_pipeline/run_cpu.sh tools/phase8q.py gates   --workers 12     # gates A (definition), B (merge-log replay), C (clutter)
    edge_pipeline/run_cpu.sh tools/phase8q.py smoke   --workers 3      # step 1: the 3 images of leaks.json; overlays
    edge_pipeline/run_cpu.sh tools/phase8q.py full    --workers 12     # step 2: every image of the 80
    edge_pipeline/run_cpu.sh tools/phase8q.py summary                  # step 2 tables and the verdict

leaks.json (the smoke-test choice) is written by tools/phase8q_leaks.py in the grader env.
"""

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import multiprocessing
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8q"
LABELS = SRC.OUT / "phase4b" / "labels.json"
RB_V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
RB_C3 = SRC.OUT / "phase8f" / "bundles" / "C" / "illum_only_regions_v3_soft_b4_g0.5"
P5 = SRC.OUT / "sizing"
WALK = [SRC.IE / "walkthrough" / "desc_dev_frozen.json", SRC.IE / "heldout_frozen" / "desc_heldout.json"]
X084 = "taiwei_cui_084"
ZONE = 2.0                                   # validation.band's along-segment tolerance
CLASSES = ("s1_level", "direct", "one_link_elsewhere", "chained", "off_region")
PAIRS6 = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


# ---------------------------------------------------------------- geometry helpers
def seg_samples(q):
    """(t, rows, cols) every 0.5 px from A to B, rounded to pixels (Phase 5's i-split rule)."""
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    t = np.arange(0, L + 1e-9, 0.5)
    p = np.rint(a[None] + t[:, None] * u[None]).astype(int)
    return t, p[:, 0], p[:, 1]


def crack_between(lab, u, v, r0, r1, c0, c1):
    """Pixels of u with a 4-neighbour in v and of v with one in u, inside the window (as boolean mask of the window)."""
    w = lab[r0:r1, c0:c1]
    M = np.zeros(w.shape, bool)
    for a_, b_ in ((u, v), (v, u)):
        A = w == a_
        Bm = w == b_
        nb = np.zeros_like(A)
        nb[1:, :] |= Bm[:-1, :]
        nb[:-1, :] |= Bm[1:, :]
        nb[:, 1:] |= Bm[:, :-1]
        nb[:, :-1] |= Bm[:, 1:]
        M |= A & nb
    return M


def bfs(adj, s, banned=frozenset()):
    dist = {s: 0}
    dq = deque([s])
    while dq:
        x = dq.popleft()
        for y in adj.get(x, ()):
            if y not in dist and y not in banned:
                dist[y] = dist[x] + 1
                dq.append(y)
    return dist


def smallest_path(adj, s, t, dist_s):
    """The shortest s -> t path, smallest by unit ids (greedy from t back to s on BFS layers)."""
    if t not in dist_s:
        return None
    dist_t = bfs(adj, t)
    path = [s]
    x = s
    while x != t:
        x = min(y for y in adj[x] if dist_s.get(y, -1) == dist_s[x] + 1 and dist_t.get(y, -1) == dist_t[x] - 1)
        path.append(x)
    return path


# ---------------------------------------------------------------- thin units (METRICS "Thin unit")
def thin_units(units, im, prm):
    """(thin, shape_thin) boolean arrays indexed by unit id. A unit is seeded iff some 2 x 2 block lies in it, all four
    pixels valid, every pair with D_mu < veto_threshold (region_distance's form on single pixels; no texture term)."""
    H, W = units.shape
    K = int(units.max())
    P = im.p.reshape(H, W, 3)
    U = im.u.reshape(H, W, 3)
    V = im.valid
    blk = [(slice(0, H - 1), slice(0, W - 1)), (slice(0, H - 1), slice(1, W)), (slice(1, H), slice(0, W - 1)), (slice(1, H), slice(1, W))]
    L = [units[s] for s in blk]
    same = (L[0] == L[1]) & (L[0] == L[2]) & (L[0] == L[3])
    ok = same & V[blk[0]] & V[blk[1]] & V[blk[2]] & V[blk[3]]
    for i, j in PAIRS6:
        dm = P[blk[i]] - P[blk[j]]
        n = U[blk[i]] + U[blk[j]]
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        dpar = (n * dm).sum(-1)
        dperp = np.sqrt(np.maximum((dm * dm).sum(-1) - dpar * dpar, 0.0))
        D = np.maximum(dperp - prm.alpha * np.abs(dpar), 0.0) / prm.floor
        ok &= D < prm.veto_threshold
    seeded = np.zeros(K + 1, bool)
    seeded[np.unique(L[0][ok])] = True
    blocky = np.zeros(K + 1, bool)
    blocky[np.unique(L[0][same])] = True
    thin, shape_thin = ~seeded, ~blocky
    thin[0] = shape_thin[0] = False
    return thin, shape_thin


# ---------------------------------------------------------------- merge-log replay (gate B) and merge order
def replay(units, rag, log, s2, queries=()):
    """Replay GAEC's log. Returns (ok, info, {query: record}). queries: (u, v) unit pairs; the record is the first step that
    joined them, its c, the two regions' unit counts / areas then, and the unit-level RAG edges between them then."""
    K = int(units.max())
    area = np.bincount(units.ravel(), minlength=K + 1)
    rep = np.arange(K + 1)
    members = {k: [k] for k in range(1, K + 1)}
    nbr = {k: set() for k in range(1, K + 1)}
    for u, v in rag[:, :2]:
        nbr[int(u)].add(int(v))
        nbr[int(v)].add(int(u))
    pending = {q: None for q in queries if q[0] != q[1]}
    bad = []
    for step, a, b, c, _ in log:
        a, b = int(a), int(b)
        if rep[a] != a or rep[b] != b:
            bad.append((int(step), "not current regions"))
            break
        Ma, Mb = members[a], members[b]
        sb = set(Mb)
        links = [(x, y) for x in Ma for y in nbr[x] if y in sb]
        if not links:
            bad.append((int(step), "not adjacent"))
            break
        for q in [q for q, r in pending.items() if r is None]:
            ru, rv = rep[q[0]], rep[q[1]]
            if {ru, rv} == {a, b}:
                pending[q] = dict(step=int(step), c=float(c), n_steps=int(len(log)),
                                  units=[len(Ma), len(Mb)], area=[int(area[Ma].sum()), int(area[Mb].sum())],
                                  n_unit_links=len(links), uv_is_link=bool(q[1] in nbr[q[0]]),
                                  links=[[int(x), int(y)] for x, y in links[:50]])
        keep_r, drop_r = min(a, b), max(a, b)
        members[keep_r] = Ma + Mb
        del members[drop_r]
        for m in members[keep_r]:
            rep[m] = keep_r
    # compare the replayed partition with s2 (up to relabelling)
    flat_u, flat_s = units.ravel(), s2.ravel()
    first = np.full(K + 1, -1, np.int64)
    first[flat_u] = flat_s
    pairs = set(zip(rep[1:].tolist(), first[1:].tolist()))
    ok_part = len(pairs) == len(set(rep[1:].tolist())) == len(set(first[1:].tolist()))
    unit_in_one = bool(np.all(first[flat_u] == flat_s))
    ok = (not bad) and ok_part and unit_in_one
    return ok, dict(steps=int(len(log)), bad=bad, partition_equal=bool(ok_part), units_in_one_region=unit_in_one), pending, rep


# ---------------------------------------------------------------- per image
def _one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    sys.path.insert(0, str(SRC.IE))
    import validation as VA
    import walkthrough as WK
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    setname, stem, pairs, mode = job
    out = dict(set=setname, stem=stem, split=SRC.split_of(stem), mode=mode)
    ang = LB.angle_classes(setname, stem, pairs)
    b1 = BU.read(RB_V1, stem)
    s2_v1 = b1.region["arrays"]["s2"]
    b3 = BU.read(RB_C3, stem)
    ra = b3.region["arrays"]
    s1, s2, rag, log = ra["s1_units"], ra["s2"], ra["rag"], ra["merge_log"]
    H, W = s2.shape
    ends = {}
    recs = []
    for p in pairs:
        q = p["q"]
        ar_, ac_, br_, bc_ = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        la1, lb1 = RV.end_label(s2_v1, ar_, ac_, ha), RV.end_label(s2_v1, br_, bc_, hb)
        la3, lb3 = RV.end_label(s2, ar_, ac_, ha), RV.end_label(s2, br_, bc_, hb)
        r = dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1] if p["type"] in ("m", "b") else "",
                 fm_v1=bool(la1 > 0 and la1 == lb1), fm_c3=bool(la3 > 0 and la3 == lb3), region=int(la3),
                 desc_source=p.get("desc_source", ""))
        ends[p["t"]] = (ar_, ac_, ha, br_, bc_, hb)
        recs.append(r)
    out["recs"] = recs
    # gate B on every image
    tgt = [(p, r) for p, r in zip(pairs, recs) if r["type"] == "m" and r["cls"] == "lightness" and r["fm_c3"]]
    sides = {}
    for p, r in tgt:
        q = p["q"]
        t, rr, cc = seg_samples(q)
        e = float(p["edge_pos"])
        ar_, ac_, ha, br_, bc_, hb = ends[p["t"]]
        before, after = np.where(t < e - ZONE)[0], np.where(t > e + ZONE)[0]
        u = int(s1[rr[before[-1]], cc[before[-1]]]) if len(before) else RV.end_label(s1, ar_, ac_, ha)
        v = int(s1[rr[after[0]], cc[after[0]]]) if len(after) else RV.end_label(s1, br_, bc_, hb)
        sides[p["t"]] = (u, v, bool(len(before)), bool(len(after)))
    okB, infoB, order, rep = replay(s1, rag, log, s2, [(u, v) for u, v, _, _ in sides.values()])
    out["gateB"] = dict(ok=bool(okB), **infoB)
    if mode == "gates":
        # clutter for gate C (all pairs)
        ev, _, _ = AD.load(setname, stem)
        raw = ev.get("step.raw").astype(bool)
        for p, r in zip(pairs, recs):
            wr, wc, wd = WK.seg_dist_window(p["q"], (H, W), 10.0)
            ann = (wd > 2) & (wd <= 10)
            r["clutter"] = float(raw[wr[ann], wc[ann]].mean()) if ann.any() else 0.0
        return out
    # full analysis
    ev, _, _ = AD.load(setname, stem)
    raw = ev.get("step.raw").astype(bool)
    for p, r in zip(pairs, recs):
        wr, wc, wd = WK.seg_dist_window(p["q"], (H, W), 10.0)
        ann = (wd > 2) & (wd <= 10)
        r["clutter"] = float(raw[wr[ann], wc[ann]].mean()) if ann.any() else 0.0
    pc = HA.policy_config(b3)
    prm = pc.regions.builder
    im, _, _, _ = PL.region_inputs(setname, stem, ev, b3.graph, prm)
    thin, shape_thin = thin_units(s1, im, prm)
    K = int(s1.max())
    area = np.bincount(s1.ravel(), minlength=K + 1)
    out["units"] = dict(n=K, thin=int(thin[1:].sum()), shape_thin=int(shape_thin[1:].sum()))
    reg_of = rep                                            # unit -> its final region rep (replay; equal to s2 by gate B)
    s2_of = np.full(K + 1, -1, np.int64)
    s2_of[s1.ravel()] = s2.ravel()
    paths = []
    for p, r in tgt:
        u, v, hb_, ha_ = sides[p["t"]]
        R = r["region"]
        rec = dict(t=p["t"], u=u, v=v, side_from_segment=[hb_, ha_], region=R, u_in=bool(s2_of[u] == R), v_in=bool(s2_of[v] == R),
                   area_u=int(area[u]), area_v=int(area[v]), thin_u=bool(thin[u]), thin_v=bool(thin[v]))
        if u == v:
            rec.update(cls="s1_level", links=0, path=[u])
        elif not (rec["u_in"] and rec["v_in"]):
            rec.update(cls="off_region", links=None, path=None)
        else:
            inR = set(np.where(s2_of == R)[0].tolist())
            adj = {}
            for x, y in rag[:, :2]:
                x, y = int(x), int(y)
                if x in inR and y in inR:
                    adj.setdefault(x, set()).add(y)
                    adj.setdefault(y, set()).add(x)
            ds = bfs(adj, u)
            if v not in ds:
                rec.update(cls="disconnected", links=None, path=None)       # cannot happen under GAEC; reported if it does
            else:
                d = ds[v]
                path = smallest_path(adj, u, v, ds)
                rec.update(links=int(d), path=[int(x) for x in path])
                if d == 1:
                    zr, zc, _, _ = VA.band(p["q"], (H, W), float(p["edge_pos"]))
                    if len(zr):
                        r0, r1 = max(zr.min() - 2, 0), min(zr.max() + 3, H)
                        c0, c1 = max(zc.min() - 2, 0), min(zc.max() + 3, W)
                        Z = np.zeros((r1 - r0, c1 - c0), bool)
                        Z[zr - r0, zc - c0] = True
                        from scipy import ndimage as ndi
                        Z = ndi.binary_dilation(Z, np.ones((3, 3), bool))
                        G = crack_between(s1, u, v, r0, r1, c0, c1)
                        hit = bool((G & Z).any())
                    else:
                        hit = False
                    rec.update(cls="direct" if hit else "one_link_elsewhere")
                else:
                    rec["cls"] = "chained"
                    thin_int = {x for x in inR if thin[x]} - {u, v}
                    dt = bfs(adj, u, frozenset(thin_int))
                    dv_ = bfs(adj, v)
                    rec["thin_all"] = bool(dt.get(v, 10 ** 9) > d)            # every shortest path has a thin unit
                    rec["thin_some"] = bool(any(ds.get(x, 10 ** 9) + dv_.get(x, 10 ** 9) == d for x in thin_int))
                    rec["thin_necessary"] = bool(v not in dt)
                    shp_int = {x for x in inR if shape_thin[x]} - {u, v}
                    dsh = bfs(adj, u, frozenset(shp_int))
                    rec["shape_thin_all"] = bool(dsh.get(v, 10 ** 9) > d)
                rec["path_area"] = [int(area[x]) for x in rec["path"]]
                rec["path_thin"] = [bool(thin[x]) for x in rec["path"]]
                rec["path_shape_thin"] = [bool(shape_thin[x]) for x in rec["path"]]
                rec["region_units"] = len(inR)
                rec["region_thin_units"] = int(sum(thin[x] for x in inR))
        rec["merge_order"] = order.get((u, v))
        paths.append(rec)
    out["paths"] = paths
    if mode == "smoke":
        overlay(setname, stem, s1, s2, pairs, paths, thin, im)
    return out


def overlay(setname, stem, s1, s2, pairs, paths, thin, im):
    import cv2
    from edge_pipeline import regions as RE
    H, W = s2.shape
    P = np.exp(im.p.reshape(H, W, 3))
    v = np.percentile(P[im.valid], 99.5) if im.valid.any() else P.max()
    rgb = np.clip(P / max(v, 1e-9), 0, 1) ** (1 / 2.2)
    bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
    over = (bgr * 0.55).astype(np.uint8)
    over[RE.crack_pixels(s2)] = (255, 255, 255)
    over[RE.crack_pixels(s1) & ~RE.crack_pixels(s2)] = (90, 90, 90)
    byt = {p["t"]: p for p in pairs}
    cols = [(0, 200, 255), (255, 160, 0), (0, 255, 0), (255, 0, 255), (255, 255, 0), (0, 128, 255)]
    for k, rec in enumerate(paths):
        if not rec.get("path"):
            continue
        col = np.array(cols[k % len(cols)], np.float32)
        for x in rec["path"]:
            m = s1 == x
            over[m] = (0.45 * over[m] + 0.55 * col).astype(np.uint8)
            if thin[x]:
                over[m & RE.crack_pixels(np.where(m, 1, 0))] = (0, 0, 255)
                over[m & ((np.indices((H, W)).sum(0) % 4) == 0)] = (0, 0, 255)
        q = byt[rec["t"]]["q"]
        a_ = (int(round(float(q["a_col"]))), int(round(float(q["a_row"]))))
        b_ = (int(round(float(q["b_col"]))), int(round(float(q["b_row"]))))
        cv2.line(over, a_, b_, (255, 255, 255), 1)
        cv2.circle(over, a_, 2, (0, 255, 255), -1)
        cv2.circle(over, b_, 2, (0, 0, 0), -1)
        cv2.putText(over, f"{k}:{rec['cls']}", (b_[0] + 3, b_[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    d = OUT / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{stem}_overlay.png"), np.concatenate([bgr, over], 1))


# ---------------------------------------------------------------- drivers
def jobs(mode, stems=None):
    L = json.loads(LABELS.read_text())
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    J = [(s, st, T[(s, st)], mode) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    return [j for j in J if stems is None or j[1] in stems]


def run(J, workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_one, J))


def cmd_gates(a):
    res = run(jobs("gates", a.stems), a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gates_records.json").write_text(json.dumps(res, default=float))
    # gate A: fm / cls against Phase 5's records, and the shares against sizing.json
    P5R = {(R["stem"], r["t"]): r for R in json.loads((P5 / "records.json").read_text()) for r in R["recs"]}
    mism = []
    n_m = 0
    for R in res:
        for r in R["recs"]:
            if r["type"] != "m":
                continue
            n_m += 1
            o = P5R.get((R["stem"], r["t"]))
            if o is None or o["fm"] != r["fm_v1"] or o["cls"] != r["cls"]:
                mism.append([R["stem"], r["t"], None if o is None else [o["fm"], o["cls"]], [r["fm_v1"], r["cls"]]])
    S5 = json.loads((P5 / "sizing.json").read_text())["summary"]
    shares = {}
    for nm, sel in (("the 42", lambda R: R["set"] != SRC.FRESH_SET), ("the 38", lambda R: R["set"] == SRC.FRESH_SET)):
        num = den = 0.0
        for R in res:
            if sel(R):
                for r in R["recs"]:
                    if r["type"] == "m" and r["fm_v1"]:
                        den += r["w4"]
                        num += r["w4"] * (r["cls"] == "lightness")
        mine = num / den if den else float("nan")
        ref = S5[nm]["lightness_share"]["fm_m"]["w"]["value"]
        shares[nm] = dict(mine=mine, phase5=ref, equal=bool(abs(mine - ref) <= 1e-9))
    gateA = dict(ok=bool(not mism and all(s["equal"] for s in shares.values())), m_pairs=n_m, mismatches=mism[:50],
                 n_mismatch=len(mism), shares=shares)
    gateB = dict(ok=bool(all(R["gateB"]["ok"] for R in res)), failed=[[R["stem"], R["gateB"]] for R in res if not R["gateB"]["ok"]],
                 n=len(res))
    # gate C: clutter against the walkthrough's caches
    W_ = {}
    for f in WALK:
        for q in json.loads(f.read_text())["recs"]:
            W_[(q["image"], str(q["t"]))] = q["clutter"]
    shared, bad = 0, []
    for R in res:
        for r in R["recs"]:
            k = (R["stem"], str(r["t"]))
            if k in W_:
                shared += 1
                if abs(W_[k] - r["clutter"]) > 1e-9:
                    bad.append([R["stem"], r["t"], W_[k], r["clutter"], r["desc_source"]])
    moved = [b_ for b_ in bad if b_[4] == "fresh (moved)"]
    gateC = dict(ok=bool(shared > 0 and len(bad) == len(moved)), strict_ok=bool(shared > 0 and not bad), shared=shared,
                 n_mismatch=len(bad), n_mismatch_moved=len(moved), mismatches=bad[:30],
                 reading="pairs v1.1 moved (desc_source 'fresh (moved)') have a different segment, so they are not compared")
    G = dict(gateA=gateA, gateB=gateB, gateC=gateC)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gates.json").write_text(json.dumps(G, indent=1, default=float))
    print(json.dumps(dict(A=[gateA["ok"], gateA["n_mismatch"], shares], B=[gateB["ok"], len(gateB["failed"])],
                          C=[gateC["ok"], shared, len(bad)]), indent=1, default=float))


def cmd_smoke(a):
    G = json.loads((OUT / "gates.json").read_text())
    if not (G["gateA"]["ok"] and G["gateB"]["ok"]):
        raise SystemExit("gate A or B failed: stop")
    lk = json.loads((OUT / "leaks.json").read_text())
    have = {}
    for R in json.loads((OUT / "gates_records.json").read_text()):
        have[R["stem"]] = sum(1 for r in R["recs"] if r["type"] == "m" and r["cls"] == "lightness" and r["fm_c3"])
    cand = sorted(((-n, s) for s, n in lk["full_leak_m_tau030"].items() if n > 0 and have.get(s, 0) > 0))
    pick = [s for _, s in cand[:3]]
    res = run(jobs("smoke", set(pick)), a.workers)
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    txt = json.dumps(dict(picked=pick, full_leaks={s: lk["full_leak_m_tau030"][s] for s in pick},
                          lightness_fm={s: have[s] for s in pick}, images=res), indent=1, default=float)
    (OUT / "smoke" / "smoke.json").write_text(txt)
    for R in res:
        print(R["stem"], R["units"], "full leaks", lk["full_leak_m_tau030"][R["stem"]])
        for k, p in enumerate(R["paths"]):
            print("  ", k, p["t"], p["cls"], "links", p.get("links"), "u,v", p["u"], p["v"], "areas", p.get("path_area"),
                  "thin", p.get("path_thin"), "thin_all", p.get("thin_all"), "step", (p["merge_order"] or {}).get("step"))


def cmd_full(a):
    G = json.loads((OUT / "gates.json").read_text())
    if not (G["gateA"]["ok"] and G["gateB"]["ok"]):
        raise SystemExit("gate A or B failed: stop")
    res = run(jobs("full"), a.workers)
    (OUT / "records.json").write_text(json.dumps(res, default=float))
    print(len(res), "images;", sum(len(R["paths"]) for R in res), "lightness-like m false merges")


# ---------------------------------------------------------------- summary
def rate(groups, den, num):
    """Weighted (w4) and count ratio of sums over images, with 95% image-bootstrap CIs (harness.boot_index)."""
    out = {}
    for key in ("w", "u"):
        A = np.zeros((len(groups), 2))
        for i, rows in enumerate(groups):
            for r in rows:
                if den(r):
                    x = 1.0 if num(r) else 0.0
                    wt = r["w4"] if key == "w" else 1.0
                    A[i] += (wt * x, wt)
        idx = HA.boot_index(len(groups))
        out[key] = dict(value=HA._ratio(A), ci95=HA.ci(HA._ratio(A, idx)) if A[:, 1].sum() else [float("nan")] * 2)
    out["n"] = int(sum(1 for rows in groups for r in rows if den(r)))
    return out


def table(res, imgs):
    groups = []
    for R in res:
        if R["stem"] in imgs:
            w4 = {r["t"]: r for r in R["recs"]}
            groups.append([dict(p, w4=w4[p["t"]]["w4"], clutter_flag=w4[p["t"]].get("cluttered"),
                                clutter_flag2=w4[p["t"]].get("cluttered2")) for p in R["paths"]])
    T = dict(n_images=len(groups))
    allp = lambda r: True
    T["classes"] = {c: rate(groups, allp, lambda r, c=c: r["cls"] == c) for c in CLASSES + ("disconnected",)}
    ch = lambda r: r["cls"] == "chained"
    T["chained_thin_all"] = rate(groups, ch, lambda r: r.get("thin_all"))
    T["chained_thin_some"] = rate(groups, ch, lambda r: r.get("thin_some"))
    T["chained_thin_necessary"] = rate(groups, ch, lambda r: r.get("thin_necessary"))
    T["chained_shape_thin_all"] = rate(groups, ch, lambda r: r.get("shape_thin_all"))
    T["side_unit_thin"] = rate(groups, allp, lambda r: r["thin_u"] or r["thin_v"])
    L = {}
    for lab_, f in (("0", lambda k: k == 0), ("1", lambda k: k == 1), ("2", lambda k: k == 2), ("3", lambda k: k == 3),
                    ("4", lambda k: k == 4), (">=5", lambda k: k >= 5)):
        L[lab_] = rate(groups, lambda r: r.get("links") is not None, lambda r, f=f: f(r["links"]))
    T["path_links"] = L
    T["first_merge_uv_is_link"] = rate(groups, lambda r: r.get("merge_order") is not None, lambda r: r["merge_order"]["uv_is_link"])
    return T


def cmd_summary(a):
    res = json.loads((OUT / "records.json").read_text())
    G = json.loads((OUT / "gates.json").read_text())
    clutter_ok = G["gateC"]["ok"]
    allc = [r["clutter"] for R in res for r in R["recs"]]
    cut = float(np.percentile(allc, 90))
    tg = [r for R in res for r in R["recs"] if r["type"] == "m" and r["cls"] == "lightness" and r["fm_c3"]]
    cut2 = float(np.percentile([r["clutter"] for r in tg], 90))
    for R in res:
        for r in R["recs"]:
            r["cluttered"] = bool(r["clutter"] >= cut and r["clutter"] > 0)
            r["cluttered2"] = bool(r["clutter"] >= cut2 and r["clutter"] > 0)
    split = {R["stem"]: R["split"] for R in res}
    s42 = {R["stem"] for R in res if R["set"] != SRC.FRESH_SET}
    sets = dict(train={s for s in split if split[s] == "train"}, val={s for s in split if split[s] == "val"})
    sets["val_no084"] = sets["val"] - {X084}
    S = {}
    for nm, imgs in sets.items():
        S[nm] = table(res, imgs)
        S[nm + " | the 42"] = table(res, imgs & s42)
        S[nm + " | the 38"] = table(res, imgs - s42)
    if clutter_ok:
        for nm in ("train", "val", "val_no084"):
            for flag, lab_ in (("cluttered", "primary"), ("cluttered2", "secondary")):
                for b_ in (True, False):
                    sub = []
                    for R in res:
                        if R["stem"] in sets[nm]:
                            keep = {r["t"] for r in R["recs"] if r[flag] == b_}
                            sub.append(dict(R, paths=[p for p in R["paths"] if p["t"] in keep]))
                    S[f"{nm} | {lab_} {'cluttered' if b_ else 'not cluttered'}"] = table(sub, sets[nm])
    tr = S["train"]
    chained_w, thin_w = tr["classes"]["chained"]["w"]["value"], tr["chained_thin_all"]["w"]["value"]
    chained_u, thin_u = tr["classes"]["chained"]["u"]["value"], tr["chained_thin_all"]["u"]["value"]
    hold_w = bool(chained_w >= 0.5 and thin_w >= 0.5)
    hold_u = bool(chained_u >= 0.5 and thin_u >= 0.5)
    verdict = dict(rule_weighted=hold_w, rule_counts=hold_u, verdict="MERGE HYGIENE NEXT" if hold_w else "NOT MERGE HYGIENE",
                   flag_counts_differ=hold_w != hold_u, chained_w=chained_w, thin_of_chained_w=thin_w,
                   chained_u=chained_u, thin_of_chained_u=thin_u)
    unit_tot = {k: sum(R["units"][k] for R in res) for k in ("n", "thin", "shape_thin")}
    out = dict(verdict=verdict, clutter=dict(gate_ok=clutter_ok, cut_primary=cut, cut_secondary=cut2), units=unit_tot,
               tables=S, inputs=dict(labels=file_sha256(LABELS), records=file_sha256(OUT / "records.json")))
    txt = json.dumps(out, indent=1, default=float)
    (OUT / "summary.json").write_text(txt)
    print(json.dumps(dict(verdict=verdict, units=unit_tot, clutter=out["clutter"]), indent=1, default=float))
    print("summary.json", hashlib.sha256(txt.encode()).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gates", "smoke", "full", "summary"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stems", nargs="*", default=None, help="gates only: a subset, for debugging (gate A then covers only these)")
    a = ap.parse_args()
    if a.stems is not None:
        a.stems = set(a.stems)
    dict(gates=cmd_gates, smoke=cmd_smoke, full=cmd_full, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
