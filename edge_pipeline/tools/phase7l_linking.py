#!/usr/bin/env python3
"""Phase 7l D2 groups (METRICS.md "Phase 7l" Part D and its amendment): Phase 8b Part L's lighting-safe linking at its
selected setting dp0.2_tc2_average_k1, recomputed here on regions v1. CPU only; train + val only.

    OMP_NUM_THREADS=1 taskset -c 0-3 edge_pipeline/run.sh tools/phase7l_linking.py [--workers 4]

Per image exactly as prep-8j tools/phase8b_linking.py _one (d66d4e5), for the one configuration: S1 units and regions v1
(the working_default_regions_v1 bundle's region/s1_units, s2 and rag via bundle_reader; s1_units checked against the S1
cache), unit nodes, linking.lsafe_distance(δ∥ 0.2, τ_c 2), linking.cluster (average, d ≤ 1), linking.region_links,
linking.guarded_groups (k = 1) with linking.cannot_regions. Writes outputs/phase7l/linking/<stem>.npz (unit_group,
region_group: index = S2 region id) and outputs/phase7l/linking.json: Phase 8b's metrics at the pick (train, val), the
reproduction check against Phase 8b's recorded figures, and the multi-region group counts.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase7l"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
LABELS = SRC.OUT / "phase4b" / "labels.json"
DPAR, TAUC, METHOD, K = 0.2, 2.0, "average", 1
NAME = "dp0.2_tc2_average_k1"
# Phase 8b's recorded figures at the pick (DECISIONS.md "Phase 8b (parallel): results"), to 3 decimals; d_L counts exact
RECORDED = dict(train_recovery_w=0.040, val_recovery_w=0.003, val_pooled_fl=0.023, val_dL_fl_count=0, val_dL_n=7,
                val_dR_recall=0.119, train_dL_fl_count=2)


def d_kind(p):                                                   # prep-8j tools/phase8a_linking.py
    lab = {"same", "different"}
    if p.get("material") in lab and p.get("illumination") in lab:
        if p["material"] == "same":
            return "d_R"
        if p["illumination"] == "same":
            return "d_L"
    return None


def rate(res, den, num, weighted):                               # prep-8j tools/phase8a_linking.py
    A = np.zeros((len(res), 2))
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                wt = r["w4"] if weighted else 1.0
                A[i] += (wt * bool(num(r)), wt)
    idx = HA.boot_index(len(res))
    return dict(value=HA._ratio(A), ci95=HA.ci(HA._ratio(A, idx)) if A[:, 1].sum() else [float("nan")] * 2,
                n=int(sum(1 for R in res for r in R["recs"] if den(r))))


def labels():                                                    # prep-8j tools/phase8b_regions.py
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    return {(r["set"], r["stem"]): r["v11"] for r in L["images"]}


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import linking as LK
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import split_trace as ST
    from edge_pipeline.hashing import file_sha256
    from edge_pipeline.provenance import LOCK
    setname, stem, ibm = job
    split = SRC.split_of(stem)
    if split not in ("train", "val"):
        raise SystemExit(f"{stem}: split {split} refused")
    prm = CF.load(SRC.ROOT / "configs" / "working_default_regions_v1.yaml").policy.regions.builder
    ev, g0, prov = AD.load(setname, stem)
    units, _ = RE.load_s1(stem, prm, prov["inputs"])
    b = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))
    if not np.array_equal(b["region"]["s1_units"], units):
        raise SystemExit(f"{stem}: bundle s1_units differ from the S1 cache")
    s2 = b["region"]["s2"].astype(np.int32)
    rag = b["region"]["rag"]
    reg_of = ST.region_of_units(units, s2)
    cannot = LK.cannot_regions(rag, reg_of)
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g0, prm)
    core = RE.unit_core(units, im, prm)
    N = LK.nodes(units, im, prm, {k: RE.stats_of(im, core[k]) for k in range(1, int(units.max()) + 1)}, core)
    Ku, R = int(units.max()), int(s2.max())
    ann, _ = LB.v11_file(stem)
    dp = []
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            dp.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0))
    P = [dict(p) for p in ibm] + dp
    ang = LB.angle_classes(setname, stem, P)
    ids = np.flatnonzero(N.linkable)
    D = LK.lsafe_distance(N, ids, prm, DPAR, TAUC)
    ug = LK.cluster(ids, D, Ku, METHOD, 1.0)
    links = LK.region_links(ids, D, ug, reg_of)
    rg, info = LK.guarded_groups(R, links, K, cannot)
    (OUT / "linking").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "linking" / f"{stem}.npz", unit_group=ug, region_group=rg)
    recs = []
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ra, rb = RV.end_label(s2, ar, ac, int(q["half_a"])), RV.end_label(s2, br, bc, int(q["half_b"]))
        recs.append(dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1], ra=ra, rb=rb,
                         linked=bool(ra > 0 and rb > 0 and rg[ra] == rg[rb])))
    # regions in multi-region groups (S2 ids 1..R), and their core-free pixel share is computed on the training side
    lab = np.arange(1, R + 1)
    gsize = np.bincount(rg[lab])
    multi = gsize[rg[lab]] > 1
    area = np.bincount(s2.ravel(), minlength=R + 1)[1:]
    return dict(set=setname, stem=stem, split=split, recs=recs, n_regions=R, n_regions_multi=int(multi.sum()),
                area_multi=int(area[multi].sum()), area_all=int(area.sum()), n_multi_groups=int((gsize[gsize > 0] > 1).sum()), info=info)


def split_r(r):
    return r["ra"] > 0 and r["rb"] > 0 and r["ra"] != r["rb"]


def metrics(res):
    G = lambda r: r["linked"]
    sp = lambda *ts: (lambda r: r["type"] in ts and split_r(r))
    return dict(recovery_w=rate(res, sp("i"), G, True), pooled_fl=rate(res, sp("m", "d_L"), G, False), dL_fl=rate(res, sp("d_L"), G, False),
                dR_recall=rate(res, sp("d_R"), G, False), m_fl_w=rate(res, sp("m"), G, True),
                dL_fl_count=int(sum(1 for R in res for r in R["recs"] if sp("d_L")(r) and G(r))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    T = labels()
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(st) in ("train", "val")]
    with ProcessPoolExecutor(min(a.workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    tr = [r for r in res if r["split"] == "train"]
    va = [r for r in res if r["split"] == "val"]
    M = dict(train=metrics(tr), val=metrics(va))
    got = dict(train_recovery_w=round(M["train"]["recovery_w"]["value"], 3), val_recovery_w=round(M["val"]["recovery_w"]["value"], 3),
               val_pooled_fl=round(M["val"]["pooled_fl"]["value"], 3), val_dL_fl_count=M["val"]["dL_fl_count"], val_dL_n=M["val"]["dL_fl"]["n"],
               val_dR_recall=round(M["val"]["dR_recall"]["value"], 3), train_dL_fl_count=M["train"]["dL_fl_count"])
    check = {k: dict(recorded=RECORDED[k], recomputed=got[k], equal=bool(got[k] == RECORDED[k])) for k in RECORDED}
    grp = {sp: dict(images=len(X), regions=sum(r["n_regions"] for r in X), regions_in_multi_region_groups=sum(r["n_regions_multi"] for r in X),
                    multi_region_groups=sum(r["n_multi_groups"] for r in X),
                    area_share_multi=sum(r["area_multi"] for r in X) / max(sum(r["area_all"] for r in X), 1)) for sp, X in (("train", tr), ("val", va))}
    S = dict(config=NAME, n_images=len(res), metrics=M, reproduction=check, reproduction_pass=all(v["equal"] for v in check.values()), groups=grp)
    (OUT / "linking.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(dict(reproduction=check, pass_=S["reproduction_pass"], groups=grp), indent=1))


if __name__ == "__main__":
    main()
