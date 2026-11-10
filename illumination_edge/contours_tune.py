"""Phase 5 tuning on synthetic data only (benchmark v2 base set + lightness / coincident / partial stress sets).
Called as `contours.py tune`. Never reads real pairs.

Objective: maximize v2 recall (illumination only) subject to
  synthetic material-edge illumination rate (lightness-only edges + albedo-only edges of the coincident set,
  pooled pixels) <= the reference's 0.352,
  v2 FA <= the reference's 185.5 / 1k centreline px,
  partial-set coincident recall (illumination only) >= Phase 4's on the same set.
Search: random configurations (seed 0) plus the defaults; 2-fold cross-validation by source image (the 10 stems).
Writes outputs/p5/tune.csv, tune_summary.json and params.json.
"""

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C
import contours as P5
import stress_partial as SPa

GRID = dict(t_link=[1.5, 2.0, 3.0], L_min=[5, 10, 15, 25, 40], e_c=[2.0, 3.0, 4.0, 5.0, 6.0], tau_s=[0.1, 0.2, 0.4, 9.0],
            tau_dir=[2.0, 3.0, 5.0, 99.0], tau_iso=[0.15, 0.25, 0.4, 1.1], tau_flip=[0.1, 0.2, 0.35, 1.1],
            c_wide=[5.0, 6.0, 7.0, 8.0, 10.0], m0=[0.0, 1.0, 2.0, 3.0, 99.0], col_j=[-1, 0, 1, 2],
            tau_chi_c=[0.2, 0.4, 0.8, 99.0], tau_pow_c=[1e-4, 4e-4, 1.6e-3], L_carry=[0, 10, 25, 50], out_all=[0, 1])
REF_CONF, REF_FA = 0.352, 185.5
_T = {}


def _init():
    import cv2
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
    for setname, root in (("lightness", C.OUT / "stress"), ("coincident", C.OUT / "stress_coincident"),
                          ("partial", C.OUT / "stress_partial")):
        with open(root / "manifest.csv") as f:
            for r in csv.DictReader(f):
                gt = np.load(root / "gt" / f"{r['id']}.npz")
                B = gt["boundary"]
                kinds = gt["kind"][B] if "kind" in gt.files else np.full(int(B.sum()), 9, np.uint8)
                t = np.maximum(2.0, gt["w"][B] / 2) if "w" in gt.files else np.full(int(B.sum()), 2.0)
                items.append(dict(kind="stress", set=setname, name=r["id"], stem=r["stem"], B=B, kinds=kinds, t=t))
    _T["items"] = items
    _T["cc"] = {}
    for it in items + [dict(set="orig", name=p.stem) for p in C.list_images()]:
        for tl in GRID["t_link"]:
            _T["cc"][(it["set"], it["name"], tl)] = P5.load_contours(it["set"], it["name"], tl)


def evaluate(P):
    res = []
    orig = {}
    for it in _T["items"]:
        o = P5.classify(_T["cc"][(it["set"], it["name"], P["t_link"])], P)
        if it["kind"] == "v2":
            if it["stem"] not in orig:
                oo = P5.classify(_T["cc"][("orig", it["stem"], P["t_link"])], P)
                orig[it["stem"]] = C.dist_to(oo["illum"]) > 2
            Cl, t = it["Cl"], it["t"]
            di, dc = C.dist_to(o["illum"])[Cl] <= t, C.dist_to(o["illum"] | o["ambiguous"])[Cl] <= t
            fa = int((o["illum"] & orig[it["stem"]] & it["far_ok"]).sum())
            res.append(("v2", "centre", it["stem"], int(Cl.sum()), int(di.sum()), int(dc.sum()), fa))
        else:
            B, t = it["B"], it["t"]
            di = C.dist_to(o["illum"])[B] <= t
            dc = C.dist_to(o["illum"] | o["ambiguous"])[B] <= t
            for k in np.unique(it["kinds"]):
                sel = it["kinds"] == k
                res.append((it["set"], int(k), it["stem"], int(sel.sum()), int(di[sel].sum()), int(dc[sel].sum()), 0))
    return res


def summarize(res, stems):
    def pool(st, kind=None, col=4):
        R = [r for r in res if r[0] == st and (kind is None or r[1] == kind) and r[2] in stems]
        n = sum(r[3] for r in R)
        return sum(r[col] for r in R) / n if n else float("nan"), n
    v2_n = pool("v2")[1]
    out = dict(v2_recall=pool("v2")[0], v2_recall_cand=pool("v2", col=5)[0],
               v2_fa=1000 * sum(r[6] for r in res if r[0] == "v2" and r[2] in stems) / max(v2_n, 1),
               light_illum=pool("lightness")[0], light_cand=pool("lightness", col=5)[0],
               coinc_albedo_illum=pool("coincident", 2)[0], coinc_coinc_illum=pool("coincident", 1)[0],
               coinc_coinc_cand=pool("coincident", 1, 5)[0], coinc_shadow_illum=pool("coincident", 3)[0],
               part_coinc_illum=pool("partial", 1)[0], part_coinc_cand=pool("partial", 1, 5)[0],
               part_shadow_illum=pool("partial", 3)[0], part_albedo_illum=pool("partial", 2)[0],
               part_albedo_in_shadow_illum=pool("partial", 4)[0])
    R = [r for r in res if ((r[0] == "lightness") or (r[0] == "coincident" and r[1] == 2)) and r[2] in stems]
    out["syn_conf"] = sum(r[4] for r in R) / sum(r[3] for r in R)
    return {k: round(float(v), 4) for k, v in out.items()}


def _job(P):
    return P, evaluate(P)


def p4_partial_baseline():
    rows = SPa.score_rows("p4", C.OUT / "det_stress_partial" / "p4")
    R = [r for r in rows if r["kind"] == "coincident"]
    return sum(r["illum"] for r in R) / sum(r["n"] for r in R)


def run(args):
    rng = np.random.default_rng(args.seed)
    cfgs = [dict(P5.DEFAULTS)]
    while len(cfgs) < args.n_configs:
        cfgs.append({k: v[rng.integers(len(v))] for k, v in GRID.items()})
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        results = list(ex.map(_job, cfgs, chunksize=2))
    stems = sorted({p.stem for p in C.list_images()})
    folds = [set(stems[0::2]), set(stems[1::2])]
    p4_part = round(p4_partial_baseline(), 4)
    table = []
    for P, res in results:
        row = dict(P)
        row.update({f"all_{k}": v for k, v in summarize(res, set(stems)).items()})
        for fi, fs in enumerate(folds):
            row.update({f"f{fi}_{k}": v for k, v in summarize(res, fs).items()})
        table.append(row)
    (C.OUT / "p5").mkdir(parents=True, exist_ok=True)
    with open(C.OUT / "p5" / "tune.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)

    def feasible(r, pre):
        return (r[f"{pre}_syn_conf"] <= REF_CONF and r[f"{pre}_v2_fa"] <= REF_FA and r[f"{pre}_part_coinc_illum"] >= p4_part)

    def pick(pre):
        ok = [r for r in table if feasible(r, pre)]
        if not ok:
            print(f"WARNING: no feasible config on {pre}; relaxing the partial-recall constraint")
            ok = [r for r in table if r[f"{pre}_syn_conf"] <= REF_CONF and r[f"{pre}_v2_fa"] <= REF_FA]
        return max(ok, key=lambda r: (r[f"{pre}_v2_recall"], -r[f"{pre}_v2_fa"])) if ok else None

    keys = ("v2_recall", "v2_recall_cand", "v2_fa", "syn_conf", "light_illum", "coinc_albedo_illum", "coinc_coinc_cand",
            "part_coinc_illum", "part_shadow_illum", "part_albedo_in_shadow_illum")
    cv = []
    for fi in (0, 1):
        b = pick(f"f{fi}")
        o = 1 - fi
        cv.append(dict(train_fold=fi, params={k: b[k] for k in GRID}, **{f"test_{k}": b[f"f{o}_{k}"] for k in keys},
                       train_v2_recall=b[f"f{fi}_v2_recall"]))
    best = pick("all")
    summary = dict(n_configs=len(cfgs), seed=args.seed, constraints=dict(syn_conf=REF_CONF, v2_fa=REF_FA, part_coinc_illum=p4_part),
                   n_feasible=sum(feasible(r, "all") for r in table), folds=[sorted(f) for f in folds], cross_validation=cv,
                   chosen={k: best[k] for k in GRID}, chosen_in_sample={k: best[f"all_{k}"] for k in keys},
                   runtime_s=round(time.time() - t0))
    (C.OUT / "p5" / "tune_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (C.OUT / "p5" / "params.json").write_text(json.dumps({k: best[k] for k in GRID}, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))
