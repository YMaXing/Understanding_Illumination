#!/usr/bin/env python3
"""Soft linking: the scale of λ_link from the material term (CPU, numpy; reads existing Stage 1 solves, solves nothing).

    training/run_cpu.sh tools/soft_link_scale.py [--out DIR]

Model units (pd_link): every term divided by N (eligible pixels), λ_m = 1, q = 0.95. With x held at a solve, the material
term's force on an anchor c_g per channel is f_g(c) = (N_g/N)·(F_g(c) − q), F_g the fraction of g's eligible residuals
log R below c. Lifting above the q-quantile is resisted by at most (1 − q)·N_g/N per channel; pulling down by q·N_g/N.

  - Lift-only (one term g ← h with weight 1/deg_g; ρ⁺ saturates at force 1 for deficits ≫ ε): the term alone holds g at
    its target t = ĉ_h − m (componentwise max with ĉ_g) when λ/deg_g ≥ ‖f_g(max(ĉ_g, t))‖. λ_full(g ← h) = deg_g·‖f_g‖,
    from the base solve (runs/d_soft_conf.g_none.r_<base>: its c is ĉ, its log R gives F_g). Reported over the active
    terms (some channel of t above ĉ_g).
  - Symmetric (pair weight 1/max(deg); clique of m kept members, weight 1/(m − 1)): at the hard-merge solve
    (runs/d_soft_conf.g_none.r_<variant>) the member forces f_g at the merged anchor c* sum to ~0; the flow
    (f_g − f_h)/m on each pair balances them, so λ ≥ (m − 1)·max‖f_g − f_h‖/m keeps the hard merge optimal (ε → 0): a
    sufficient merge threshold λ_merge per component.
Train images only (the 12 screening images); no grade is read.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training.pd_link import MARGIN, clique_pairs  # noqa: E402

PS = PP.root("pipeline_study")
Q = 0.95
SETS = {"v2_frozen_c0.10_a200_g0.7": "frozen", "v2b_cand_c0.10_a200_g0.7": "cand"}
QUANTS = (0.10, 0.25, 0.50, 0.75, 0.90)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(bundle, stem):
    z = np.load(PS / "bundles" / bundle / f"{stem}.npz")
    el = ~(z["region/mask/band"] | z["region/mask/sky"] | z["region/mask/saturated"] | z["region/mask/small"])
    return z, el


def run(run_id, stem, content_hash):
    d = PS / "runs" / run_id / stem
    rec = json.loads((d / f"{stem}_optimum.json").read_text())
    if rec["content_hash"] != content_hash:
        raise SystemExit(f"{run_id}/{stem}: content hash differs from the bundle's")
    z = np.load(d / f"{stem}_optimum.npz")
    return z["c"].astype(np.float64), z["log_R"].astype(np.float64), dict(it=rec["it"], gap_rel=rec["gap_rel"],
                                                                         npz_sha256=sha(d / f"{stem}_optimum.npz"))


def force(r, c, N):
    """f(c) per channel for residuals r (n, 3) at c (3,): (n/N)·(F(c) − q), ties counted half."""
    below = (r < c).mean(0) + 0.5 * (r == c).mean(0)
    return len(r) / N * (below - Q)


def per_image(variant, base, stem, man_b, man_v):
    zb, el = load(f"d_soft_conf.g_none.r_{base}", stem)
    zv, elv = load(f"d_soft_conf.g_none.r_{variant}", stem)
    s2 = zb["group_ids"].astype(np.int64)
    assert np.array_equal(s2, zv["region/s2"]) and np.array_equal(el, elv)
    N = int(el.sum())
    lab = s2[el]
    u, Ng = np.unique(lab, return_counts=True)
    lt = zv["region/link_table"]
    lut = dict(map(tuple, lt.tolist()))
    pairs = clique_pairs(lt[:, 0], lt[:, 1])
    keep = np.isin(pairs, u).all(1)
    pairs = pairs[keep]
    ia, ib = np.searchsorted(u, pairs[:, 0]), np.searchsorted(u, pairs[:, 1])
    deg = np.bincount(np.concatenate([ia, ib]), minlength=len(u))
    # lift-only, on the base solve
    ch, lR, rb = run(f"d_soft_conf.g_none.r_{base}", stem, man_b["content_hashes"][stem])
    assert ch.shape[0] == len(u)
    res = {i: lR[el][lab == u[i]] for i in np.unique(np.concatenate([ia, ib]))}
    lift = []
    for g, h in np.concatenate([np.stack([ia, ib], 1), np.stack([ib, ia], 1)]):
        t = ch[h] - MARGIN
        dfc = np.maximum(t - ch[g], 0)
        if not (dfc > 0).any():
            continue
        cg = np.maximum(ch[g], t)
        f = force(res[g], cg, N)
        lift.append(dict(deg=int(deg[g]), share=float(Ng[g] / N), deficit=float(np.linalg.norm(dfc)),
                         force=float(np.linalg.norm(np.maximum(f, 0))), lam_full=float(deg[g] * np.linalg.norm(np.maximum(f, 0)))))
    # symmetric, on the hard-merge solve
    cm, lRm, rm = run(f"d_soft_conf.g_none.r_{variant}", stem, man_v["content_hashes"][stem])
    gid = zv["group_ids"].astype(np.int64)
    gu = np.unique(gid[el])
    assert cm.shape[0] == len(gu)
    comps = []
    for G in np.unique(lt[:, 1]):
        mem = [m for m in lt[lt[:, 1] == G, 0] if m in set(u.tolist())]
        if len(mem) < 2:
            continue
        cstar = cm[np.searchsorted(gu, G)]
        fs = np.stack([force(lRm[el][lab == m], cstar, N) for m in mem])
        k = len(mem)
        dmax = max(np.linalg.norm(fs[i] - fs[j]) for i in range(k) for j in range(i + 1, k))
        comps.append(dict(m=k, share=float(sum(Ng[np.searchsorted(u, m)] for m in mem) / N), sum_force=float(np.linalg.norm(fs.sum(0))),
                          lam_merge=float((k - 1) / k * dmax)))
    a = Ng[np.unique(np.concatenate([ia, ib]))] / N if len(pairs) else np.zeros(0)
    return dict(stem=stem, N=N, R=int(len(u)), pairs=int(len(pairs)), linked_groups=int(len(a)),
                share_median=float(np.median(a)) if len(a) else None, lift=lift, comps=comps, base_run=rb, merge_run=rm)


def qs(v):
    v = np.asarray(v, float)
    return {f"q{int(p * 100)}": float(np.quantile(v, p)) for p in QUANTS} | dict(n=int(len(v)), max=float(v.max()) if len(v) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CM.OUT / "soft_link" / "scale")
    a = ap.parse_args()
    stems = json.loads((PS / "manifests" / "imagesets.json").read_text())["sets"]["screen12"]
    out = dict(rule=__doc__, q=Q, margin=MARGIN, stems=stems, sets={})
    for variant, base in SETS.items():
        mb = json.loads((PS / "manifests" / f"d_soft_conf.g_none.r_{base}__screen12.json").read_text())
        mv = json.loads((PS / "manifests" / f"d_soft_conf.g_none.r_{variant}__screen12.json").read_text())
        rows = [per_image(variant, base, s, mb, mv) for s in stems]
        lift = [t for r in rows for t in r["lift"]]
        comps = [c for r in rows for c in r["comps"]]
        n_terms = sum(2 * r["pairs"] for r in rows)
        out["sets"][variant] = dict(
            base=base, images=rows, n_directed_terms=n_terms, n_active_lift_terms=len(lift),
            lift_lam_full=qs([t["lam_full"] for t in lift]), lift_deficit=qs([t["deficit"] for t in lift]),
            lift_share=qs([t["share"] for t in lift]), lift_deg=qs([t["deg"] for t in lift]),
            sym_lam_merge=qs([c["lam_merge"] for c in comps]), sym_sum_force=qs([c["sum_force"] for c in comps]),
            comp_size=qs([c["m"] for c in comps]))
        S = out["sets"][variant]
        print(f"{variant}: terms {n_terms}, active lift {len(lift)}; lam_full {json.dumps(S['lift_lam_full'])}")
        print(f"   deficit {json.dumps(S['lift_deficit'])}")
        print(f"   sym lam_merge {json.dumps(S['sym_lam_merge'])}; sum_force {json.dumps(S['sym_sum_force'])}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "scale.json").write_text(json.dumps(out, indent=1))
    print(a.out / "scale.json")


if __name__ == "__main__":
    main()
