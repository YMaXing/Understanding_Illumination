#!/usr/bin/env python3
"""Phase 0.3 target lists and 0.5 boundary helper.

    illumination_edge/run.sh study1/targets.py build

Target lists, from the default's per-pair records (outputs/failure_review/dev_default/dev_default_data/records.json):
  lightness56  m pairs confused by the default (hit == True, failure == "precision") whose cause is
               cause_key == "at boundary: lightness-like" (MCAT category "4"; = cat == "4")
  i_hit        i pairs hit by the default (type == "i", hit == True): the shadow reference
  b_all        every b pair (type == "b"); hit recorded
Written to outputs/study1/targets.json with, per pair, the record fields the later phases use and the boundary point.

Boundary helper (crossing): for a pair, the point where its A-B segment crosses the relevant edge, and the local edge
normal there.
  relevant edge  the default's illumination mask for pairs it hits (i hit, m confused); else the raw step mask
  crossing       edge pixels within 1 px of the A-B centre segment (the scorer's hit rule); grouped along the segment
                 (gap > 2 px splits a group); the group whose mean position is nearest the record's step_pos (the
                 located step: i/b max |grad L_4|, m the m_confusion boundary) is used, and in it the pixel nearest the
                 segment (ties: nearest step_pos)
  normal         principal axis of the edge pixels within 4 px of that pixel in its 8-connected component gives the
                 tangent; the normal is perpendicular to it, signed to point from A to B. Fewer than 3 pixels: the
                 segment direction.
  no crossing    the segment midpoint (rounded), normal = segment direction; src = "midpoint"
Coordinates are (row, col); normals (n_row, n_col).
"""

import argparse
import json

import s1common as S

import numpy as np
from scipy import ndimage as ndi

KEEP = ("t", "image", "type", "a", "b", "half", "hit", "failure", "cause_key", "cat", "cls", "step_pos", "angle_deg_folded",
        "dpar", "dperp", "harmful", "harmful_strict", "S", "hit_raw")


def crossing(rec, edge, tol=1.0, gap=2.0, r_tan=4.0):
    ar, ac = (float(v) for v in rec["a"])
    br, bc = (float(v) for v in rec["b"])
    d = np.array([br - ar, bc - ac])
    L = float(np.hypot(*d))
    u = d / max(L, 1e-9)
    H, W = edge.shape
    r0, r1 = int(max(np.floor(min(ar, br) - tol), 0)), int(min(np.ceil(max(ar, br) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(ac, bc) - tol), 0)), int(min(np.ceil(max(ac, bc) + tol), W - 1))
    rr, cc = np.nonzero(edge[r0:r1 + 1, c0:c1 + 1])
    rr, cc = rr + r0, cc + c0
    if len(rr):
        t = np.clip((rr - ar) * u[0] + (cc - ac) * u[1], 0, L)
        dist = np.hypot(rr - ar - t * u[0], cc - ac - t * u[1])
        sel = dist <= tol + 1e-9
        rr, cc, t, dist = rr[sel], cc[sel], t[sel], dist[sel]
    if not len(rr):
        pr, pc = int(round((ar + br) / 2)), int(round((ac + bc) / 2))
        return dict(r=pr, c=pc, n=[float(u[0]), float(u[1])], pos=L / 2, src="midpoint", n_cross_groups=0)
    o = np.argsort(t)
    rr, cc, t, dist = rr[o], cc[o], t[o], dist[o]
    grp = np.concatenate([[0], np.cumsum(np.diff(t) > gap)])
    sp = float(rec.get("step_pos") if rec.get("step_pos") is not None else L / 2)
    means = np.array([t[grp == g].mean() for g in range(grp.max() + 1)])
    g = int(np.argmin(np.abs(means - sp)))
    k = np.flatnonzero(grp == g)
    k = k[np.lexsort((np.abs(t[k] - sp), dist[k]))[0]]
    pr, pc = int(rr[k]), int(cc[k])
    # tangent from the edge component near the crossing
    lab, _ = ndi.label(edge[max(pr - 6, 0):pr + 7, max(pc - 6, 0):pc + 7], structure=np.ones((3, 3)))
    oy, ox = max(pr - 6, 0), max(pc - 6, 0)
    me = lab[pr - oy, pc - ox]
    er, ec = np.nonzero(lab == me)
    er, ec = er + oy, ec + ox
    near = np.hypot(er - pr, ec - pc) <= r_tan
    n = u.copy()
    if near.sum() >= 3:
        X = np.stack([er[near] - er[near].mean(), ec[near] - ec[near].mean()], 1).astype(float)
        w, v = np.linalg.eigh(X.T @ X)
        tan = v[:, 1]
        n = np.array([-tan[1], tan[0]])
        if n @ u < 0:
            n = -n
    return dict(r=pr, c=pc, n=[float(n[0]), float(n[1])], pos=float(t[k]), src="edge", n_cross_groups=int(grp.max() + 1))


def relevant_edge(rec, illum, raw):
    return (illum, "illum") if rec["hit"] else (raw, "raw")


def cmd_build(a):
    R = S.records()
    groups = dict(lightness56=[r for r in R if r["type"] == "m" and r["hit"] and r.get("cause_key") == "at boundary: lightness-like"],
                  i_hit=[r for r in R if r["type"] == "i" and r["hit"]],
                  b_all=[r for r in R if r["type"] == "b"])
    assert all(r["cat"] == "4" and r["failure"] == "precision" for r in groups["lightness56"])
    out = {}
    cache = {}
    for g, rs in groups.items():
        L = []
        for r in rs:
            s = r["image"]
            if s not in cache:
                cache[s] = (np.load(S.DEFAULT_DET / "h29_h35sb" / f"{s}.npz")["illum"].astype(bool),
                            np.load(S.RAW_DIR / f"{s}.npz")["illum"].astype(bool))
            e, src = relevant_edge(r, *cache[s])
            x = crossing(r, e)
            if x["src"] == "midpoint" and src == "illum":
                raise SystemExit(f"hit pair without a crossing: {r['t']}")
            if x["src"] == "midpoint" and src == "raw":
                x2 = x
            else:
                x2 = dict(x, src=src)
            L.append(dict({k: r.get(k) for k in KEEP}, boundary=x2))
        out[g] = L
    counts = {g: dict(n=len(v), per_image={s: sum(r["image"] == s for r in v) for s in S.DEV_STEMS},
                      boundary_src={k: sum(r["boundary"]["src"] == k for r in v) for k in ("illum", "raw", "midpoint")})
              for g, v in out.items()}
    counts["b_all"]["hit"] = sum(r["hit"] for r in out["b_all"])
    (S.OUT / "targets.json").write_text(json.dumps(dict(source=str(S.RECORDS), source_sha256=S.sha(S.RECORDS), counts=counts, **out), indent=1))
    print(json.dumps(counts, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = ap.parse_args()
    cmd_build(a)


if __name__ == "__main__":
    main()
