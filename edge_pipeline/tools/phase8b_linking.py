#!/usr/bin/env python3
"""Phase 8b Part L (parallel; CPU only; train + val only): lighting-safe linking prototype. Definitions, grid and the
selection rule: METRICS.md "Phase 8b (parallel): Part L". Group assignments per config; no bundle is written.

    edge_pipeline/run_cpu.sh tools/phase8b_linking.py [--workers 24]

Per image: S1 units and regions v1 (the working_default_regions_v1 bundle's region/s1_units, s2 and rag, read with
bundle_reader; s1_units checked against the S1 cache), unit nodes (linking.nodes: median core levels, median core ISD,
the 8a texture energy), and for every (δ∥, τ_c, linkage): the normalised link distance (linking.lsafe_distance; texture
on), unit groups (linking.cluster at d ≤ 1), and for k ∈ {1, 2} the region-level groups (linking.region_links,
linking.guarded_groups with linking.cannot_regions). Written to outputs/phase8b/linking/<config>/<stem>.npz.
Pairs: v1.1 i / b / m (Phase 4b descriptors) and d_R / d_L (the grader's kind rule), Study 1 class for every pair, ends
mapped to S2 regions by patch majority. Writes outputs/phase8b/linking/{records.json, link.json, link.md}.
"""

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_linking import d_kind, rate  # noqa: E402
from phase8b_regions import labels, pool  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase8b" / "linking"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
DPAR = (0.05, 0.1, 0.2)
TAUC = (2.0, 1.0)                 # lo, lo / 2
METHODS = ("average", "complete")
KS = (1, 2)
CFGS = list(product(DPAR, TAUC, METHODS, KS))
FL_MAX, DL_MAX = 0.05, 2


def cname(dp, tc, m, k):
    return f"dp{dp:g}_tc{tc:g}_{m}_k{k}"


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
    K, R = int(units.max()), int(s2.max())
    ann, _ = LB.v11_file(stem)
    dp = []
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            dp.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0))
    P = [dict(p) for p in ibm] + dp
    ang = LB.angle_classes(setname, stem, P)
    recs = []
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ra, rb = RV.end_label(s2, ar, ac, int(q["half_a"])), RV.end_label(s2, br, bc, int(q["half_b"]))
        recs.append(dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1], ra=ra, rb=rb, cfg={}))
    ids = np.flatnonzero(N.linkable)
    summ = dict(n_units=K, n_linkable=int(len(ids)), n_regions=R, n_cannot_pairs=int(sum(len(v) for v in cannot.values()) // 2), cfg={})
    for dpar, tc, m in product(DPAR, TAUC, METHODS):
        D = LK.lsafe_distance(N, ids, prm, dpar, tc)
        ug = LK.cluster(ids, D, K, m, 1.0)
        links = LK.region_links(ids, D, ug, reg_of)
        sizes = np.bincount(ug[1:])
        for k in KS:
            nm = cname(dpar, tc, m, k)
            rg, info = LK.guarded_groups(R, links, k, cannot)
            d = OUT / nm
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{stem}.npz", unit_group=ug, region_group=rg)
            summ["cfg"][nm] = dict(info, n_region_links=int(sum(1 for c in links.values() if c >= k)),
                                   n_multi_unit_groups=int((sizes > 1).sum()), linked_units=int(sizes[sizes > 1].sum()))
            for r in recs:
                r["cfg"][nm] = bool(r["ra"] > 0 and r["rb"] > 0 and rg[r["ra"]] == rg[r["rb"]])
    return dict(set=setname, stem=stem, split=split, recs=recs, summ=summ)


def split_r(r):
    return r["ra"] > 0 and r["rb"] > 0 and r["ra"] != r["rb"]


def metrics(res, nm):
    G = lambda r: r["cfg"][nm]
    sp = lambda *ts, cls=None: (lambda r: r["type"] in ts and split_r(r) and (cls is None or r["cls"] == cls))
    out = dict(recovery_w=rate(res, sp("i"), G, True), recovery_u=rate(res, sp("i"), G, False),
               m_fl_w=rate(res, sp("m"), G, True), m_fl_u=rate(res, sp("m"), G, False),
               dL_fl=rate(res, sp("d_L"), G, False), pooled_fl=rate(res, sp("m", "d_L"), G, False),
               dR_recall=rate(res, sp("d_R"), G, False), b_fl_w=rate(res, sp("b"), G, True))
    for c in ("lightness", "chromatic"):
        out[f"recovery_w_{c}"] = rate(res, sp("i", cls=c), G, True)
        out[f"m_fl_w_{c}"] = rate(res, sp("m", cls=c), G, True)
        out[f"dL_fl_{c}"] = rate(res, sp("d_L", cls=c), G, False)
        out[f"dR_recall_{c}"] = rate(res, sp("d_R", cls=c), G, False)
    out["dL_fl_count"] = int(sum(1 for R in res for r in R["recs"] if sp("d_L")(r) and G(r)))
    out["m_fl_count"] = int(sum(1 for R in res for r in R["recs"] if sp("m")(r) and G(r)))
    return out


def select(tab):
    adm = [nm for nm, M in tab.items() if M["pooled_fl"]["value"] <= FL_MAX and M["dL_fl_count"] <= DL_MAX]
    order = {cname(*c): c for c in CFGS}

    def key(nm):
        dp, tc, m, k = order[nm]
        M = tab[nm]
        return (-M["recovery_w"]["value"], -M["dR_recall"]["value"], dp, tc, 0 if m == "complete" else 1, -k)
    adm.sort(key=key)
    return (adm[0] if adm else None), adm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    T = labels()
    res = pool(_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    tr = [r for r in res if r["split"] == "train"]
    va = [r for r in res if r["split"] == "val"]
    names = [cname(*c) for c in CFGS]
    tab_tr = {nm: metrics(tr, nm) for nm in names}
    tab_va = {nm: metrics(va, nm) for nm in names}
    pick, adm = select(tab_tr)
    cnt = lambda R: {t: dict(n=sum(1 for X in R for r in X["recs"] if r["type"] == t),
                             n_split=sum(1 for X in R for r in X["recs"] if r["type"] == t and split_r(r))) for t in ("i", "b", "m", "d_R", "d_L")}
    S = dict(n_images=dict(train=len(tr), val=len(va)), configs=names, admissible=adm, pick=pick, train=tab_tr, val=tab_va,
             counts=dict(train=cnt(tr), val=cnt(va)),
             groups={nm: {k: int(sum(r["summ"]["cfg"][nm][k] for r in res)) for k in ("links_used", "links_skipped_guard", "n_multi_region_groups",
                                                                                         "n_region_links", "n_multi_unit_groups", "linked_units")} for nm in names},
             units={k: int(sum(r["summ"][k] for r in res)) for k in ("n_units", "n_linkable", "n_regions", "n_cannot_pairs")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "split", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "link.json").write_text(txt)
    (OUT / "link.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(pick=pick, admissible=adm, units=S["units"]), indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8b Part L: lighting-safe linking (S1 units of regions v1; region-level groups with the covered-boundary guard)", "",
         f"link.json SHA-256 `{sha}`. Units {S['units']['n_units']} (linkable {S['units']['n_linkable']}); regions v1 {S['units']['n_regions']}; "
         f"region pairs with a direct covered boundary (guard) {S['units']['n_cannot_pairs']}.",
         f"Rule (train): admissible iff pooled false links on m ∪ d_L ≤ {FL_MAX} and d_L false links ≤ {DL_MAX}; max split-i recovery "
         "(weighted); ties: d_R recall, then smaller δ∥, smaller τ_c, complete, larger k.", "",
         f"**Pick: {S['pick']}**. Admissible ({len(S['admissible'])}): {', '.join(S['admissible']) or 'none'}.", ""]
    for sp in ("train", "val"):
        L += [f"## {sp} ({S['n_images'][sp]} images)", "", f"Pairs (all / ends in different S2 regions): {S['counts'][sp]}.", "",
              "| config | recovery (w) | recovery lightness / chromatic (w) | pooled FL m ∪ d_L | m FL (w) | m FL lightness / chromatic (w) | d_L FL (count) | "
              "d_L FL lightness / chromatic | d_R recall | d_R lightness / chromatic | b FL (w) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for nm in S["configs"]:
            M = S[sp][nm]
            mark = " **(pick)**" if nm == S["pick"] else (" (adm.)" if nm in S["admissible"] else "")
            L.append(f"| {nm}{mark} | {f3(M['recovery_w'])} | {M['recovery_w_lightness']['value']:.3f} / {M['recovery_w_chromatic']['value']:.3f} | "
                     f"{f3(M['pooled_fl'])} | {f3(M['m_fl_w'])} | {M['m_fl_w_lightness']['value']:.3f} / {M['m_fl_w_chromatic']['value']:.3f} | "
                     f"{M['dL_fl']['value']:.3f} ({M['dL_fl_count']}) | {M['dL_fl_lightness']['value']:.3f} / {M['dL_fl_chromatic']['value']:.3f} | "
                     f"{f3(M['dR_recall'])} | {M['dR_recall_lightness']['value']:.3f} / {M['dR_recall_chromatic']['value']:.3f} | {M['b_fl_w']['value']:.3f} |")
        L.append("")
    L += ["## Groups (all 80)", "", "| config | region links (≥ k) | links used | skipped by the guard | multi-region groups | multi-unit groups | linked units |",
          "|---|---|---|---|---|---|---|"]
    for nm in S["configs"]:
        g = S["groups"][nm]
        L.append(f"| {nm} | {g['n_region_links']} | {g['links_used']} | {g['links_skipped_guard']} | {g['n_multi_region_groups']} | "
                 f"{g['n_multi_unit_groups']} | {g['linked_units']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
