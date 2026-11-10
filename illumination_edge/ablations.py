#!/usr/bin/env python3
"""Phase 5 ablations on top of Phase 4 (each tuned on synthetic data only).

    illumination_edge/run.sh ablations.py tune  [--variants A B C D] [--n-configs 400] [--workers 8]
    illumination_edge/run.sh ablations.py apply [--variants A B C D]     # det folders + real-curve sweeps

Variants (Phase 4 = the tuned Phase 4 detector; contours = contours.py's linked contours and their features):
  A  Phase 4 + contour fragment veto: a Phase 4 illumination / ambiguous pixel is kept only if the contour it
     belongs to (nearest skeleton pixel within 1.5 px) passes: L >= L_min, step constancy res_s <= tau_s, direction
     consistency sigma_dir <= tau_dir, candidate density <= tau_iso, no texture difference (power >= tau_pow_c and
     chi2 > tau_chi_c). Pixel classes otherwise from Phase 4.
  B  A + coincident step carry: on kept contours whose own ISD agrees with the map (a_map <= c_wide), runs of contour
     pixels without Phase 4 illumination support (support = a Phase 4 illumination pixel within 1 px) of <= L_carry
     px that touch a supported section become illumination.
  C  B + ambiguous class: kept contours with a_map <= c_wide and no evidence (neither the neutral margin >= m0 nor
     K[col_j] >= 1) output their illumination pixels as ambiguous.
  D  full Phase 5 (contours.classify), re-tuned here on the corrected stress sets.
Objective (all variants): maximize v2 base recall (illumination) subject to
  synthetic confusion <= the reference's 0.368 = illumination rate on the corrected lightness-only set (single
     material, stress_lightonly.py) and the coincident set's albedo-only edges, pooled pixels;
  v2 FA <= 185.5 / 1k;
  partial-set coincident recall >= Phase 4's 0.149 (B, C, D; A cannot carry and is not held to it).
The neutral-shadow set is reported but never penalized (illumination or ambiguous is the expected output).
Search: random configurations (seed 0) + a permissive default, 2-fold CV by source image.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import contours as P5
import illum_edges as IE

OUT = C.OUT / "ablations"
P4P = json.loads((C.OUT / "p4" / "params.json").read_text())
REF_CONF, REF_FA, P4_PART = 0.368, 185.5, 0.149
VETO = dict(t_link=[1.5, 2.0, 3.0], L_min=[5, 10, 15, 25, 40], tau_s=[0.1, 0.2, 0.4, 9.0], tau_dir=[2.0, 3.0, 5.0, 99.0],
            tau_iso=[0.15, 0.25, 0.4, 1.1], tau_chi_c=[0.2, 0.4, 0.8, 99.0], tau_pow_c=[1e-4, 4e-4, 1.6e-3])
CARRY = dict(c_wide=[5.0, 6.0, 7.0, 8.0, 10.0], L_carry=[10, 25, 50, 100])
AMB = dict(m0=[0.0, 1.0, 2.0, 3.0, 99.0], col_j=[-1, 0, 1, 2])
GRIDS = {"A": VETO, "B": {**VETO, **CARRY}, "C": {**VETO, **CARRY, **AMB}}
PERMISSIVE = dict(t_link=2.0, L_min=5, tau_s=9.0, tau_dir=99.0, tau_iso=1.1, tau_chi_c=99.0, tau_pow_c=1.6e-3,
                  c_wide=10.0, L_carry=25, m0=99.0, col_j=-1)
P4_CACHE = {"orig": C.OUT / "p4" / "cache", "v2": C.OUT / "p4_v2" / "cache", "v2x": C.OUT / "p4_v2" / "cache"}


def d_grid():
    import contours_tune as CT
    return dict(CT.GRID)


# ---------------------------------------------------------------- per-image preparation and variant classification
def prep(setname, name, tl, E=None, keep_D=True):
    """Contour cache + Phase 4 masks (at its tuned parameters, or lo = hi = E) mapped onto the contours."""
    cc = P5.load_contours(setname, name, tl)
    p4dir = P4_CACHE.get(setname, P5.SETS[setname][1])
    shape, idx, F, D, _ = IE.load_cache(name, p4dir)
    return prep_from(cc, shape, idx, F, D, E=E, keep_D=keep_D)


def prep_from(cc, shape, idx, F, D, E=None, keep_D=True, p4p=None):
    """prep() on in-memory data: contours cc (as load_contours returns them) and Phase 4 candidates (as
    illum_edges.load_cache returns them). Used by candidates.py for new images."""
    P = {**IE.DEFAULTS, **(P4P if p4p is None else p4p), **({} if E is None else dict(lo=E, hi=E))}
    o = IE.classify(shape, idx, F, D, P)
    H, W = shape
    lab = np.zeros((H, W), np.int32)
    starts = np.r_[0, np.cumsum(cc["lens"])]
    cid_of_pt = np.repeat(np.arange(len(cc["lens"])), cc["lens"])
    lab[cc["pts"][:, 0], cc["pts"][:, 1]] = cid_of_pt + 1
    dist, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    def assign(mask):
        rr, cc_ = np.nonzero(mask)
        cid = np.where(dist[rr, cc_] <= 1.5, lab[ir[rr, cc_], ic[rr, cc_]] - 1, -1)
        return rr, cc_, cid
    ill, amb = assign(o["illum"]), assign(o["ambiguous"])
    sup = cv2.dilate(o["illum"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    support = sup[cc["pts"][:, 0], cc["pts"][:, 1]]
    cc["pts"] = cc["pts"].astype(np.int32)
    return dict(cc=cc, ill=ill, amb=amb, support=support, starts=starts, D=o["material"] if keep_D else None, shape=(H, W))


def classify_variant(V, pr, P):
    cc, f, H, W = pr["cc"], pr["cc"]["f"], *pr["shape"]
    if V == "D":
        if pr["D"] is None:
            cc = dict(cc, D=np.zeros(pr["shape"], bool))
        return P5.classify(cc, dict(P5.DEFAULTS, **P))
    n = len(cc["lens"])
    tex_diff = (f["pow"] >= P["tau_pow_c"]) & (f["chi2"] > P["tau_chi_c"]) if n else np.zeros(0, bool)
    kept = (f["L"] >= P["L_min"]) & (f["res_s"] <= P["tau_s"]) & (f["sigma_dir"] <= P["tau_dir"]) & \
           (f["density"] <= P["tau_iso"]) & ~tex_diff if n else np.zeros(0, bool)
    keepx = np.r_[kept, False]                                   # index -1 (no contour) -> vetoed
    illum = np.zeros((H, W), bool)
    amb = np.zeros((H, W), bool)
    rr, c_, cid = pr["ill"]
    illum[rr[keepx[cid]], c_[keepx[cid]]] = True
    rr, c_, cid = pr["amb"]
    amb[rr[keepx[cid]], c_[keepx[cid]]] = True
    if V in ("B", "C") and n:
        dir_ok = f["a_map"] <= P["c_wide"]
        pts, sup, st = cc["pts"], pr["support"], pr["starts"]
        for i in np.flatnonzero(kept & dir_ok):
            s = sup[st[i]:st[i + 1]]
            if s.all() or not s.any():
                continue
            rl, rn = ndi.label(~s)
            sizes = np.bincount(rl, minlength=rn + 1)
            ok = sizes <= P["L_carry"]
            ok[0] = False
            add = ok[rl]
            q = pts[st[i]:st[i + 1]][add]
            illum[q[:, 0], q[:, 1]] = True
    if V == "C" and n:
        evB = (f[f"K{int(P['col_j'])}"] >= 1) if int(P["col_j"]) >= 0 else np.zeros(n, bool)
        noev = kept & (f["a_map"] <= P["c_wide"]) & ~((f["margin"] >= P["m0"]) | evB)
        if noev.any():
            lab = np.zeros((H, W), np.int32)
            cid_of_pt = np.repeat(np.arange(n), cc["lens"])
            lab[cc["pts"][:, 0], cc["pts"][:, 1]] = cid_of_pt + 1
            near = ndi.grey_dilation(lab, size=(3, 3))           # contour id within 1 px
            conv = illum & (near > 0) & np.r_[False, noev][near]
            illum &= ~conv
            amb |= conv
    return dict(illum=illum, ambiguous=amb, material=None if pr["D"] is None else pr["D"].copy())


# ---------------------------------------------------------------- tuning
SETDEF = (("lightness", C.OUT / "stress_lightness"), ("neutral_shadow", C.OUT / "stress_neutral_shadow"),
          ("coincident", C.OUT / "stress_coincident"), ("partial", C.OUT / "stress_partial"))
_T = {}


def _init(V):
    cv2.setNumThreads(1)
    items = []
    with open(C.OUT / "benchmark_v2" / "manifest.csv") as f:
        for r in csv.DictReader(f):
            if r["set"] != "base":
                continue
            gt = np.load(C.OUT / "benchmark_v2" / r["gt"])
            t = max(2.0, float(r["w"]) / 2)
            sv = gt["score_valid"].astype(bool)
            Cl = gt["centerline"].astype(bool) & sv
            far_ok = sv & (C.dist_to(Cl) > t) & (C.dist_to(gt["gate_edge"].astype(bool)) > t)
            items.append(dict(kind="v2", set="v2", name=r["id"], stem=r["stem"], Cl=Cl, t=t, far_ok=far_ok))
    for setname, root in SETDEF:
        with open(root / "manifest.csv") as f:
            for r in csv.DictReader(f):
                gt = np.load(root / "gt" / f"{r['id']}.npz")
                B = gt["boundary"]
                kinds = gt["kind"][B] if "kind" in gt.files else np.full(int(B.sum()), 9, np.uint8)
                t = np.maximum(2.0, gt["w"][B] / 2) if "w" in gt.files else np.full(int(B.sum()), 2.0)
                items.append(dict(kind="stress", set=setname, name=r["id"], stem=r["stem"], B=B, kinds=kinds, t=t))
    _T.update(items=items, V=V, pr={})
    tls = (GRIDS.get(V) or d_grid())["t_link"]
    for it in items + [dict(set="orig", name=p.stem) for p in C.list_images()]:
        for tl in tls:
            _T["pr"][(it["set"], it["name"], tl)] = prep(it["set"], it["name"], tl, keep_D=False)


def evaluate(P):
    V, res, orig = _T["V"], [], {}
    for it in _T["items"]:
        o = classify_variant(V, _T["pr"][(it["set"], it["name"], P["t_link"])], P)
        if it["kind"] == "v2":
            if it["stem"] not in orig:
                oo = classify_variant(V, _T["pr"][("orig", it["stem"], P["t_link"])], P)
                orig[it["stem"]] = C.dist_to(oo["illum"]) > 2
            Cl, t = it["Cl"], it["t"]
            di, dc = C.dist_to(o["illum"])[Cl] <= t, C.dist_to(o["illum"] | o["ambiguous"])[Cl] <= t
            res.append(("v2", 0, it["stem"], int(Cl.sum()), int(di.sum()), int(dc.sum()),
                        int((o["illum"] & orig[it["stem"]] & it["far_ok"]).sum())))
        else:
            B, t = it["B"], it["t"]
            di, dc = C.dist_to(o["illum"])[B] <= t, C.dist_to(o["illum"] | o["ambiguous"])[B] <= t
            for k in np.unique(it["kinds"]):
                sel = it["kinds"] == k
                res.append((it["set"], int(k), it["stem"], int(sel.sum()), int(di[sel].sum()), int(dc[sel].sum()), 0))
    return res


def summarize(res, stems):
    def pool(st, kind=None, col=4):
        R = [r for r in res if r[0] == st and (kind is None or r[1] == kind) and r[2] in stems]
        n = sum(r[3] for r in R)
        return sum(r[col] for r in R) / n if n else float("nan")
    nv = sum(r[3] for r in res if r[0] == "v2" and r[2] in stems)
    R = [r for r in res if (r[0] == "lightness" or (r[0] == "coincident" and r[1] == 2)) and r[2] in stems]
    out = dict(v2_recall=pool("v2"), v2_recall_cand=pool("v2", col=5),
               v2_fa=1000 * sum(r[6] for r in res if r[0] == "v2" and r[2] in stems) / max(nv, 1),
               syn_conf=sum(r[4] for r in R) / sum(r[3] for r in R), lightonly_illum=pool("lightness"),
               lightonly_cand=pool("lightness", col=5), neutral_shadow_cand=pool("neutral_shadow", col=5),
               neutral_shadow_illum=pool("neutral_shadow"), coinc_albedo_illum=pool("coincident", 2),
               coinc_coinc_illum=pool("coincident", 1), coinc_coinc_cand=pool("coincident", 1, 5),
               part_coinc_illum=pool("partial", 1), part_shadow_illum=pool("partial", 3),
               part_albedo_in_shadow_illum=pool("partial", 4))
    return {k: round(float(v), 4) for k, v in out.items()}


def _job(P):
    return P, evaluate(P)


def tune(V, args):
    grid = GRIDS.get(V) or d_grid()
    rng = np.random.default_rng(args.seed)
    cfgs = [{k: PERMISSIVE.get(k, P5.DEFAULTS.get(k)) for k in grid}]
    while len(cfgs) < args.n_configs:
        cfgs.append({k: v[rng.integers(len(v))] for k, v in grid.items()})
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(V,)) as ex:
        results = list(ex.map(_job, cfgs, chunksize=2))
    stems = sorted(p.stem for p in C.list_images())
    folds = [set(stems[0::2]), set(stems[1::2])]
    table = []
    for P, res in results:
        row = dict(P)
        row.update({f"all_{k}": v for k, v in summarize(res, set(stems)).items()})
        for fi, fs in enumerate(folds):
            row.update({f"f{fi}_{k}": v for k, v in summarize(res, fs).items()})
        table.append(row)

    def feasible(r, pre):
        ok = r[f"{pre}_syn_conf"] <= REF_CONF and r[f"{pre}_v2_fa"] <= REF_FA
        return ok and (V == "A" or r[f"{pre}_part_coinc_illum"] >= P4_PART)

    def pick(pre):
        ok = [r for r in table if feasible(r, pre)]
        return max(ok, key=lambda r: (r[f"{pre}_v2_recall"], -r[f"{pre}_v2_fa"])) if ok else \
            min(table, key=lambda r: r[f"{pre}_syn_conf"])
    keys = [k[4:] for k in table[0] if k.startswith("all_")]
    cv = []
    for fi in (0, 1):
        b, o = pick(f"f{fi}"), 1 - fi
        cv.append(dict(train_fold=fi, feasible=feasible(b, f"f{fi}"), params={k: b[k] for k in grid},
                       **{f"test_{k}": b[f"f{o}_{k}"] for k in keys}))
    best = pick("all")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"tune_{V}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    summ = dict(variant=V, n_configs=len(cfgs), n_feasible=sum(feasible(r, "all") for r in table),
                constraints=dict(syn_conf=REF_CONF, v2_fa=REF_FA, part_coinc_illum=None if V == "A" else P4_PART),
                chosen={k: best[k] for k in grid}, chosen_feasible=feasible(best, "all"),
                chosen_in_sample={k: best[f"all_{k}"] for k in keys}, cross_validation=cv, runtime_s=round(time.time() - t0))
    (OUT / f"tune_{V}.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / f"params_{V}.json").write_text(json.dumps({k: best[k] for k in grid}, indent=1, default=float))
    print(f"{V}: feasible {summ['n_feasible']}/{len(cfgs)}; chosen {summ['chosen']}\n   in-sample {summ['chosen_in_sample']}")


# ---------------------------------------------------------------- apply: det folders and real-curve sweeps
SWEEP_E = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0]


def _apply_one(job):
    cv2.setNumThreads(1)
    V, P, setname, name, dest, E, sweep_key = job
    pr = prep(setname, name, P["t_link"], E=E)
    if sweep_key and V == "D":
        P = dict(P, e_c=sweep_key)
    o = classify_variant(V, pr, P)
    Path(dest).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(dest) / f"{name}.npz", illum=o["illum"], ambiguous=o["ambiguous"], material=o["material"])


def apply(V, args):
    P = json.loads(Path(args.params_file).read_text()) if args.params_file else json.loads((OUT / f"params_{V}.json").read_text())
    tag = args.tag or f"abl{V}"
    jobs = []
    dest = {"orig": C.OUT / "det" / tag, "v2": C.OUT / "det_v2" / tag, "v2x": C.OUT / "det_v2" / tag,
            "lightness": C.OUT / "det_stress_lightness" / tag, "neutral_shadow": C.OUT / "det_stress_neutral_shadow" / tag,
            "coincident": C.OUT / "det_stress_coincident" / tag, "partial": C.OUT / "det_stress_partial" / tag}
    for s, d in dest.items():
        for n, _, _ in P5.set_items(s):
            jobs.append((V, P, s, n, str(d), None, None))
    for p in C.list_images():
        jobs.append((V, P, "orig", p.stem, str(C.OUT / "det_v2" / tag), None, None))     # originals for "new" FA
        for x in SWEEP_E:                                                                # real curve sweep
            jobs.append((V, P, "orig", p.stem, str(C.OUT / "det" / f"{tag}_sweep" / f"e{x:g}"),
                         None if V == "D" else x, x if V == "D" else None))
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(_apply_one, jobs, chunksize=4))
    print(f"apply {V}: {len(jobs)} images -> det*/{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "apply"])
    ap.add_argument("--variants", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--n-configs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--params-file", help="apply: use these parameters instead of the tuned ones")
    ap.add_argument("--tag", help="apply: det folder name (default abl<V>)")
    args = ap.parse_args()
    for V in args.variants:
        (tune if args.cmd == "tune" else apply)(V, args)


if __name__ == "__main__":
    main()
