#!/usr/bin/env python3
"""Phase 8a Part B (parallel; CPU only; train + val only): linking prototype (build step 8, phases 3–4). Definitions and the
selection rule: METRICS.md "Phase 8a (parallel): Part B". Groups are written per config for evaluation; no bundle is written.

    edge_pipeline/run_cpu.sh tools/phase8a_linking.py [--workers 24]

Per image (the 60 train and 20 val images of the 80): S1 units (h 0.5 cache) and regions v1 (region/s2 of the
working_default_regions_v1 bundle, read with bundle_reader; its region/s1_units must equal the cache), the unit nodes
(linking.nodes), the distance matrix with texture off and on, and for every config (t, linkage, texture) the unit groups
(linking.cluster) and the S2 groups (linking.map_s2). Written to outputs/phase8a/linking/<config>/<stem>.npz
(unit_group, region_group). Pairs: v1.1 i / b / m (outputs/phase4b/labels.json, w4 = |s(4)|) and v1.1 d pairs (git tag
annotations-v1.1, kind by the grader's rule: d_R material same; d_L material different and illumination same; others
unscored and dropped). Each end maps to a unit and to an S2 region by patch majority (region_eval.end_label). m, b and d
pairs get the Study 1 class (labels.angle_classes; for d pairs the ISD at the segment midpoint, as for every pair).
Selection on the 60 train images, confirmation (the same rates with CIs) on the 20 val images.
Writes outputs/phase8a/linking/{records.json, link.json, link.md}.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_regions_v2 import single_thread_workers  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase8a" / "linking"
LABELS = SRC.OUT / "phase4b" / "labels.json"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
T_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
METHODS = ("average", "complete")
TEXTURE = (False, True)
CFGS = [(t, m, x) for t, m, x in product(T_GRID, METHODS, TEXTURE)]
FL_MAX = 0.05


def cname(t, m, x):
    return f"t{t:g}_{m}_tex{'on' if x else 'off'}"


def d_kind(p):
    lab = {"same", "different"}
    if p.get("material") in lab and p.get("illumination") in lab:
        if p["material"] == "same":
            return "d_R"
        if p["illumination"] == "same":
            return "d_L"
    return None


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
    from edge_pipeline.hashing import file_sha256
    from edge_pipeline.provenance import LOCK
    setname, stem, ibm = job
    split = SRC.split_of(stem)
    if split not in ("train", "val"):
        raise SystemExit(f"{stem}: split {split} refused")
    cfg = CF.load(SRC.ROOT / "configs" / "working_default_regions_v1.yaml")
    prm = cfg.policy.regions.builder
    ev, g0, prov = AD.load(setname, stem)
    units, key = RE.load_s1(stem, prm, prov["inputs"])
    b = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))
    s2 = b["region"]["s2"].astype(np.int32)
    if not np.array_equal(b["region"]["s1_units"], units):
        raise SystemExit(f"{stem}: bundle s1_units differ from the S1 cache")
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g0, prm)
    core = RE.unit_core(units, im, prm)
    base = {k: RE.stats_of(im, core[k]) for k in range(1, int(units.max()) + 1)}
    N = LK.nodes(units, im, prm, base, core)
    K = int(units.max())
    ann, _ = LB.v11_file(stem)
    dp = []
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            dp.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0, confidence=p.get("confidence")))
    P = [dict(p) for p in ibm] + dp
    ang = LB.angle_classes(setname, stem, P)
    recs = []
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ua, ub = RV.end_label(units, ar, ac, int(q["half_a"])), RV.end_label(units, br, bc, int(q["half_b"]))
        ra, rb = RV.end_label(s2, ar, ac, int(q["half_a"])), RV.end_label(s2, br, bc, int(q["half_b"]))
        recs.append(dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1] if p["type"] != "i" else "",
                         ua=ua, ub=ub, ra=ra, rb=rb, small_end=bool(not (N.linkable[ua] and N.linkable[ub])), cfg={}))
    summ = dict(n_units=K, n_linkable=int(N.linkable.sum()), n_regions=int(s2.max()), cfg={})
    for x in TEXTURE:
        ids, D = LK.distances(N, prm, x)
        for t, m in product(T_GRID, METHODS):
            nm = cname(t, m, x)
            ug = LK.cluster(ids, D, K, m, t)
            rg, info = LK.map_s2(units, s2, N.core_n, ug)
            d = OUT / nm
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{stem}.npz", unit_group=ug, region_group=rg)
            sizes = np.bincount(ug[1:])
            summ["cfg"][nm] = dict(info, n_unit_groups=int(len(np.unique(ug[1:]))), n_multi_unit_groups=int((sizes > 1).sum()),
                                   largest_unit_group=int(sizes.max()), linked_units=int(sizes[sizes > 1].sum()))
            for r in recs:
                r["cfg"][nm] = (bool(ug[r["ua"]] == ug[r["ub"]]), bool(rg[r["ra"]] == rg[r["rb"]]))
    return dict(set=setname, stem=stem, split=split, recs=recs, summ=summ)


# ---------------------------------------------------------------- aggregation
def rate(res, den, num, weighted):
    A = np.zeros((len(res), 2))
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                wt = r["w4"] if weighted else 1.0
                A[i] += (wt * bool(num(r)), wt)
    idx = HA.boot_index(len(res))
    return dict(value=HA._ratio(A), ci95=HA.ci(HA._ratio(A, idx)) if A[:, 1].sum() else [float("nan")] * 2, n=int(sum(
        1 for R in res for r in R["recs"] if den(r))))


def diff_units(r):
    return r["ua"] > 0 and r["ub"] > 0 and r["ua"] != r["ub"]


def metrics(res, nm):
    U = lambda r: r["cfg"][nm][0]
    S = lambda r: r["cfg"][nm][1]
    k = lambda *ts: (lambda r: r["type"] in ts and diff_units(r))
    out = dict(
        dR_recall=rate(res, k("d_R"), U, False),
        dL_false_link=rate(res, k("d_L"), U, False),
        m_false_link_w=rate(res, k("m"), U, True),
        m_false_link_u=rate(res, k("m"), U, False),
        i_recovery_w=rate(res, lambda r: r["type"] == "i" and r["ra"] != r["rb"], S, True),
        i_recovery_u=rate(res, lambda r: r["type"] == "i" and r["ra"] != r["rb"], S, False),
        b_false_link_w=rate(res, k("b"), U, True),
        m_false_link_w_lightness=rate(res, lambda r: k("m")(r) and r["cls"] == "lightness", U, True),
        m_false_link_w_chromatic=rate(res, lambda r: k("m")(r) and r["cls"] == "chromatic", U, True),
        dL_false_link_lightness=rate(res, lambda r: k("d_L")(r) and r["cls"] == "lightness", U, False),
        dL_false_link_chromatic=rate(res, lambda r: k("d_L")(r) and r["cls"] == "chromatic", U, False),
        dR_recall_lightness=rate(res, lambda r: k("d_R")(r) and r["cls"] == "lightness", U, False),
        dR_recall_chromatic=rate(res, lambda r: k("d_R")(r) and r["cls"] == "chromatic", U, False),
        # S2 level (the loss-facing groups; includes what S2 already merged)
        s2_dR_one_group=rate(res, lambda r: r["type"] == "d_R", S, False),
        s2_dL_one_group=rate(res, lambda r: r["type"] == "d_L", S, False),
        s2_m_one_group_w=rate(res, lambda r: r["type"] == "m", S, True),
        s2_m_added_w=rate(res, lambda r: r["type"] == "m" and r["ra"] != r["rb"], S, True),
        s2_dL_added=rate(res, lambda r: r["type"] == "d_L" and r["ra"] != r["rb"], S, False),
        s2_dR_added=rate(res, lambda r: r["type"] == "d_R" and r["ra"] != r["rb"], S, False),
    )
    return out


def baseline(res):
    k = lambda *ts: (lambda r: r["type"] in ts)
    return dict(
        dR_same_unit=rate(res, k("d_R"), lambda r: not diff_units(r), False),
        dR_same_region=rate(res, k("d_R"), lambda r: r["ra"] == r["rb"], False),
        dL_same_region=rate(res, k("d_L"), lambda r: r["ra"] == r["rb"], False),
        m_same_region_w=rate(res, k("m"), lambda r: r["ra"] == r["rb"], True),
        i_split_w=rate(res, k("i"), lambda r: r["ra"] != r["rb"], True),
        dR_small_end=rate(res, lambda r: r["type"] == "d_R" and diff_units(r), lambda r: r["small_end"], False),
        dL_small_end=rate(res, lambda r: r["type"] == "d_L" and diff_units(r), lambda r: r["small_end"], False),
        m_small_end=rate(res, lambda r: r["type"] == "m" and diff_units(r), lambda r: r["small_end"], False),
        counts={t: sum(1 for R in res for r in R["recs"] if r["type"] == t) for t in ("i", "b", "m", "d_R", "d_L")},
        counts_diff_units={t: sum(1 for R in res for r in R["recs"] if r["type"] == t and diff_units(r)) for t in ("m", "d_R", "d_L")})


def select(tab):
    adm = [(nm, M) for nm, M in tab.items() if M["m_false_link_w"]["value"] <= FL_MAX and M["dL_false_link"]["value"] <= FL_MAX]
    if not adm:
        return None, []
    order = {cname(*c): i for i, c in enumerate(CFGS)}

    def key(item):
        nm, M = item
        t, m, x = CFGS[order[nm]]
        return (-M["dR_recall"]["value"], -M["i_recovery_w"]["value"], t, 0 if m == "complete" else 1, 0 if x else 1)
    adm.sort(key=key)
    return adm[0][0], [nm for nm, _ in adm]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    w = single_thread_workers(a.workers)
    with ProcessPoolExecutor(w, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    tr = [r for r in res if r["split"] == "train"]
    va = [r for r in res if r["split"] == "val"]
    names = [cname(*c) for c in CFGS]
    tab_tr = {nm: metrics(tr, nm) for nm in names}
    tab_va = {nm: metrics(va, nm) for nm in names}
    pick, adm = select(tab_tr)
    S = dict(n_images=dict(train=len(tr), val=len(va)), configs=names, admissible=adm, pick=pick,
             train=tab_tr, val=tab_va, baseline=dict(train=baseline(tr), val=baseline(va)),
             groups={nm: {k: int(sum(r["summ"]["cfg"][nm][k] for r in res)) for k in ("n_joined", "n_tie", "n_multi_region_groups",
                                                                                         "n_multi_unit_groups", "linked_units")}
                     for nm in names},
             units=dict(n_units=int(sum(r["summ"]["n_units"] for r in res)), n_linkable=int(sum(r["summ"]["n_linkable"] for r in res)),
                        n_regions=int(sum(r["summ"]["n_regions"] for r in res))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "split", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "link.json").write_text(txt)
    (OUT / "link.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(pick=pick, admissible=adm, units=S["units"]), indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8a Part B: linking prototype (S1 units of regions v1); selection on train 60, confirmation on val 20", "",
         f"link.json SHA-256 `{sha}`. Units {S['units']['n_units']} (linkable, ≥ A_min: {S['units']['n_linkable']}); regions v1 {S['units']['n_regions']}.",
         f"Rule: admissible iff m false links (weighted) ≤ {FL_MAX} and d_L false links ≤ {FL_MAX} on train; then max d_R recall; then max split-i "
         "recovery (weighted); then smaller t, complete, texture on.", "",
         f"**Pick: {S['pick']}**. Admissible: {', '.join(S['admissible']) or 'none'}.", ""]
    for sp in ("train", "val"):
        B = S["baseline"][sp]
        L += [f"## {sp} ({S['n_images'][sp]} images)", "",
              f"Pairs: {B['counts']}; with ends in different units: {B['counts_diff_units']}. Without linking: d_R ends in one unit "
              f"{B['dR_same_unit']['value']:.3f}, in one S2 region {B['dR_same_region']['value']:.3f}; d_L in one S2 region "
              f"{B['dL_same_region']['value']:.3f}; m in one S2 region (w) {B['m_same_region_w']['value']:.3f}; i split (w) {B['i_split_w']['value']:.3f}. "
              f"Share of different-unit pairs with an end unit below A_min: d_R {B['dR_small_end']['value']:.3f}, d_L {B['dL_small_end']['value']:.3f}, "
              f"m {B['m_small_end']['value']:.3f}.", "",
              "| config | d_R recall | d_L false link | m false link (w) | split-i recovery (w) | m FL lightness / chromatic (w) | d_L FL lightness / chromatic | b FL (w) | S2: m added (w) / d_L added / d_R added |",
              "|---|---|---|---|---|---|---|---|---|"]
        for nm in S["configs"]:
            M = S[sp][nm]
            mark = " **(pick)**" if nm == S["pick"] else (" (adm.)" if nm in S["admissible"] else "")
            L.append(f"| {nm}{mark} | {f3(M['dR_recall'])} | {f3(M['dL_false_link'])} | {f3(M['m_false_link_w'])} | {f3(M['i_recovery_w'])} | "
                     f"{M['m_false_link_w_lightness']['value']:.3f} / {M['m_false_link_w_chromatic']['value']:.3f} | "
                     f"{M['dL_false_link_lightness']['value']:.3f} / {M['dL_false_link_chromatic']['value']:.3f} | {M['b_false_link_w']['value']:.3f} | "
                     f"{M['s2_m_added_w']['value']:.3f} / {M['s2_dL_added']['value']:.3f} / {M['s2_dR_added']['value']:.3f} |")
        L.append("")
    L += ["## Groups (all 80)", "", "| config | S2 regions joined to a group | ties | multi-region S2 groups | multi-unit groups | linked units |",
          "|---|---|---|---|---|---|"]
    for nm in S["configs"]:
        g = S["groups"][nm]
        L.append(f"| {nm} | {g['n_joined']} | {g['n_tie']} | {g['n_multi_region_groups']} | {g['n_multi_unit_groups']} | {g['linked_units']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
