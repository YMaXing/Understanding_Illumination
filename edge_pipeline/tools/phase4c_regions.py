#!/usr/bin/env python3
"""Phase 4c: region builder selection on the 42 and confirmation on the 38 (spec v1 gate; DECISIONS.md 2026-11-27).

    edge_pipeline/run.sh tools/phase4c_regions.py select  [--workers 8]   # the 42, the full registered grid
    edge_pipeline/run.sh tools/phase4c_regions.py confirm [--workers 8]   # the 38, the selected config only

Per image: pipeline.run(working_default) gives the pass-1 graph (final p_mat); regions.prepare / build per grid config
on the cached S1 units (tools/phase4c_s1.py); region_eval maps the v1.1 pair ends (outputs/phase4b/labels.json, fresh
descriptors; i / b / m) to regions. Baselines: S1 units alone (per h) and the naive version (8-connected components of the
complement of the material mask dilated by r_b). m pairs are classified lightness-like / chromatic by labels.angle_classes;
on the 42 that is checked against the frozen labels' isd_angle_folded on shared m pairs.
Selection (registered): lowest weighted false-merge rate; among configs within 0.01 (absolute) of it, the lowest weighted
i-split rate; then the larger L_min; then (mine, registered) the lower weighted false-merge rate, the larger phi, the larger h.
Confirmation (registered): on the 38, the selected config beats the naive version on weighted false merges and S1 units
(at the selected h) on weighted i splits, both by the paired 95% image-bootstrap bound (97.5th percentile of the paired
difference < 0). Determinism: the selected config's region outputs are rebuilt in a second, independent process pool
(the 42 in select, the 38 in confirm) and their content hashes must be identical.
Writes outputs/phase4c/{select,confirm}.json and .md. Aggregates only are printed.
"""

import argparse
import dataclasses
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import region_eval as RV  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase4c"
LABELS = SRC.OUT / "phase4b" / "labels.json"
WD = SRC.ROOT / "configs" / "working_default.yaml"
H_GRID = (0.25, 0.5, 1.0)
L_GRID = (8, 16, 32)
PHI_GRID = (0.3, 0.5, 0.7)
MASKS = ("band", "small", "sky", "any")


def cfg_name(h, L, phi):
    return f"h{h:g}_L{L}_phi{phi:g}"


def summarize_cells(cells, masks=False):
    P = HA.per_image([RV.typed(cells)], RV.forms(MASKS if masks else ()))
    return {f: {k: v[k][0].tolist() for k in ("w", "u")} for f, v in P.items()}


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    from edge_pipeline import adapters as AD
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    setname, stem, pairs, configs, with_cells = job
    cfg = CF.load(WD)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    base = PO.RegionBuilderParams()
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, base)
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    res = dict(set=setname, stem=stem, n_pairs=len(P), configs={}, s1={})
    # angle check against the frozen labels (the 42 only)
    if setname != SRC.FRESH_SET:
        F = {f["t"]: f for f in LB.frozen_pairs(setname, stem)}
        chk = dict(n=0, equal=0, class_equal=0)
        for p in P:
            f = F.get(p["t"])
            if p["type"] != "m" or f is None or f["type"] != "m" or LB.geom_frozen(f["q"]) != tuple(float(p["q"][k]) for k in
                                                                                                  ("a_row", "a_col", "b_row", "b_col", "half_a", "half_b")):
                continue
            fa = float(f["q"]["isd_angle_folded"])
            a, cls = ang[p["t"]]
            chk["n"] += 1
            chk["equal"] += (a == fa) or (not np.isfinite(a) and not np.isfinite(fa))
            fc = "nan" if not np.isfinite(fa) else "lightness" if fa <= 15 else "chromatic"
            chk["class_equal"] += cls == fc
        res["angle_check"] = chk
    res["m_classes"] = {c: sum(1 for p in P if p["type"] == "m" and p["mcls"] == c) for c in ("lightness", "chromatic", "nan")}
    # naive baseline
    naive, _ = ndi.label(~(PO.dist_to(mat) <= base.r_b), structure=np.ones((3, 3), bool))
    nc = RV.pair_cells(naive.astype(np.int32), P)
    res["naive"] = dict(P=summarize_cells(nc), regions=RV.region_summary(naive, base.A_min_frac),
                        unassigned_ends=sum((c["la"] < 0) + (c["lb"] < 0) for c in nc.values()))
    for h in sorted({c[0] for c in configs}):
        prm_h = dataclasses.replace(base, h=h)
        units, key = RE.load_s1(stem, prm_h, prov["inputs"])
        prep = RE.prepare(units, mat, occ, im, prm_h, False)
        sc = RV.pair_cells(units, P)
        res["s1"][f"{h:g}"] = dict(P=summarize_cells(sc), regions=RV.region_summary(units, base.A_min_frac))
        for (hh, L, phi) in configs:
            if hh != h:
                continue
            prm = dataclasses.replace(prm_h, L_min=L, phi=phi)
            o = RE.build(units, mat, occ, sky, im, prm, False, key, prep)
            masks = dict(o.masks)
            masks["any"] = masks["band"] | masks["small"] | masks["sky"]
            cc = RV.pair_cells(o.s2, P, {k: masks[k] for k in MASKS})
            st = {k: v for k, v in o.stats.items() if k != "region_area"}
            res["configs"][cfg_name(h, L, phi)] = dict(P=summarize_cells(cc, True), regions=RV.region_summary(o.s2, base.A_min_frac),
                                                       merge=st, hash=o.content_hash(),
                                                       unique_refusals=dict(cannot_link=int(len({(int(a), int(b)) for _, a, b, _, oc in o.merge_log if oc == 1})),
                                                                            appearance_veto=int(len({(int(a), int(b)) for _, a, b, _, oc in o.merge_log if oc == 2}))))
    return res


def hashes_only(job):
    """The selected config's region content hash, rebuilt independently (determinism)."""
    r = _one(job)
    return r["stem"], {k: v["hash"] for k, v in r["configs"].items()}


def stack(res, getter):
    """{form: {"w": (n, 2), "u": (n, 2)}} from per-image summaries."""
    forms = getter(res[0]).keys()
    return {f: {k: np.array([getter(r)[f][k] for r in res], float) for k in ("w", "u")} for f in forms}


def table(Pst, idx):
    return HA.rate_table(Pst, idx)


def select(rows):
    best = min(r["false_merge_w"] for r in rows)
    cand = [r for r in rows if r["false_merge_w"] <= best + 0.01]
    cand.sort(key=lambda r: (r["i_split_w"], -r["L_min"], r["false_merge_w"], -r["phi"], -r["h"]))
    return cand[0], best, [r["name"] for r in cand]


def agg_regions(res, getter):
    vals = [getter(r) for r in res]
    n = np.array([v["n_regions"] for v in vals], float)
    return dict(n_regions_median=float(np.median(n)), n_regions_min=float(n.min()), n_regions_max=float(n.max()),
                area_frac_median_median=float(np.median([v["area_frac_median"] for v in vals])),
                area_frac_max_median=float(np.median([v["area_frac_max"] for v in vals])),
                small_regions_total=int(sum(v["n_small"] for v in vals)),
                small_area_frac_mean=float(np.mean([v["small_area_frac"] for v in vals])))


def jdump(obj):
    return json.dumps(obj, indent=1, default=float)


def fci(d):
    return f"{d['value']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"


def run_set(which, configs, workers):
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    jobs_ = SRC.jobs_42() if which == "42" else SRC.jobs_38()
    jobs = [(s, st, T[(s, st)], configs, False) for s, st in jobs_]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        res = list(ex.map(_one, jobs))
    return res, jobs


def determinism(jobs, sel_cfg, res, workers):
    j2 = [(s, st, P, [sel_cfg], False) for s, st, P, _, _ in jobs]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        h2 = dict(ex.map(hashes_only, j2))
    name = cfg_name(*sel_cfg)
    same = sum(r["configs"][name]["hash"] == h2[r["stem"]][name] for r in res)
    return dict(n=len(res), identical=same)


def cmd_select(a):
    configs = list(product(H_GRID, L_GRID, PHI_GRID))
    res, jobs = run_set("42", configs, a.workers)
    idx = HA.boot_index(len(res))
    rows, tables = [], {}
    for (h, L, phi) in configs:
        nm = cfg_name(h, L, phi)
        t = table(stack(res, lambda r: r["configs"][nm]["P"]), idx)
        tables[nm] = t
        rows.append(dict(name=nm, h=h, L_min=L, phi=phi, false_merge_w=t["false_merge"]["w"]["value"],
                         i_split_w=t["i_split"]["w"]["value"]))
    sel, best, cand = select(rows)
    base = dict(naive=table(stack(res, lambda r: r["naive"]["P"]), idx),
                s1={f"{h:g}": table(stack(res, lambda r, h=h: r["s1"][f"{h:g}"]["P"]), idx) for h in H_GRID})
    det = determinism(jobs, (sel["h"], sel["L_min"], sel["phi"]), res, a.workers)
    ang = dict(n=sum(r["angle_check"]["n"] for r in res), equal=sum(r["angle_check"]["equal"] for r in res),
               class_equal=sum(r["angle_check"]["class_equal"] for r in res))
    merges = {nm: {k: int(sum(r["configs"][nm]["merge"][k] for r in res)) for k in ("n_merge", "n_cannot_link", "n_appearance_veto",
                                                                                    "n_units", "n_regions", "n_keep_split", "n_rag_edges")}
              | {f"unique_{k}": int(sum(r["configs"][nm]["unique_refusals"][k] for r in res)) for k in ("cannot_link", "appearance_veto")}
              for nm in tables}
    regions = {nm: agg_regions(res, lambda r, nm=nm: r["configs"][nm]["regions"]) for nm in tables}
    regions["naive"] = agg_regions(res, lambda r: r["naive"]["regions"])
    for h in H_GRID:
        regions[f"s1_h{h:g}"] = agg_regions(res, lambda r, h=h: r["s1"][f"{h:g}"]["regions"])
    S = dict(selected=sel, min_false_merge_w=best, within_0_01=cand, rows=rows, tables=tables, baselines=base, determinism=det,
             angle_check=ang, m_classes={c: sum(r["m_classes"][c] for r in res) for c in ("lightness", "chromatic", "nan")},
             merges=merges, regions=regions, naive_unassigned_ends=sum(r["naive"]["unassigned_ends"] for r in res),
             per_image_regions={r["stem"]: r["configs"][sel["name"]]["regions"] for r in res},
             per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["configs"].items()} for r in res})
    OUT.mkdir(parents=True, exist_ok=True)
    txt = jdump(S)
    (OUT / "select.json").write_text(txt)
    (OUT / "select.md").write_text(render_select(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(selected=sel, within=cand, determinism=det, angle_check=ang), indent=1))


def cmd_confirm(a):
    S0 = json.loads((OUT / "select.json").read_text())
    sel = S0["selected"]
    c = (sel["h"], sel["L_min"], sel["phi"])
    res, jobs = run_set("38", [c], a.workers)
    idx = HA.boot_index(len(res))
    Psel = stack(res, lambda r: r["configs"][sel["name"]]["P"])
    Pn = stack(res, lambda r: r["naive"]["P"])
    Ps1 = stack(res, lambda r: r["s1"][f"{sel['h']:g}"]["P"])
    common = lambda A, B: {k: A[k] for k in B}            # baselines have no mask (coverage) forms
    d_fm = HA.delta_table(common(Psel, Pn), Pn, idx)["false_merge"]
    d_is = HA.delta_table(common(Psel, Ps1), Ps1, idx)["i_split"]
    ok_fm, ok_is = d_fm["w"]["ci95"][1] < 0, d_is["w"]["ci95"][1] < 0
    det = determinism(jobs, c, res, a.workers)
    regions = dict(selected=agg_regions(res, lambda r: r["configs"][sel["name"]]["regions"]),
                   naive=agg_regions(res, lambda r: r["naive"]["regions"]),
                   s1=agg_regions(res, lambda r: r["s1"][f"{sel['h']:g}"]["regions"]))
    S = dict(selected=sel, tables=dict(selected=table(Psel, idx), naive=table(Pn, idx), s1=table(Ps1, idx)),
             delta_false_merge_vs_naive=d_fm, delta_i_split_vs_s1=d_is, pass_false_merge=bool(ok_fm), pass_i_split=bool(ok_is),
             confirmation_pass=bool(ok_fm and ok_is), determinism=det, regions=regions,
             merges={k: int(sum(r["configs"][sel["name"]]["merge"][k] for r in res)) for k in ("n_merge", "n_cannot_link", "n_appearance_veto", "n_units", "n_regions")}
             | {f"unique_{k}": int(sum(r["configs"][sel["name"]]["unique_refusals"][k] for r in res)) for k in ("cannot_link", "appearance_veto")},
             m_classes={cl: sum(r["m_classes"][cl] for r in res) for cl in ("lightness", "chromatic", "nan")},
             naive_unassigned_ends=sum(r["naive"]["unassigned_ends"] for r in res),
             per_image_regions={r["stem"]: r["configs"][sel["name"]]["regions"] for r in res},
             per_image_hash={r["stem"]: r["configs"][sel["name"]]["hash"] for r in res})
    txt = jdump(S)
    (OUT / "confirm.json").write_text(txt)
    (OUT / "confirm.md").write_text(render_confirm(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(selected=sel["name"], d_fm_w=d_fm["w"], d_is_w=d_is["w"], confirmation_pass=S["confirmation_pass"],
                          determinism=det), indent=1))


# ---------------------------------------------------------------- reports
FORM_ROWS = ("false_merge", "i_split", "false_merge_m", "false_merge_b", "false_merge_m_lightness", "false_merge_m_chromatic",
             "false_merge_m_unclassified", "coverage_band", "coverage_small", "coverage_sky", "coverage_any")


def render_select(S, sha):
    sel = S["selected"]
    L = ["# Phase 4c: region builder selection on the 42 (v1.1, i / b / m)", "",
         f"select.json SHA-256 `{sha}`. Rule: lowest weighted false-merge rate (min {S['min_false_merge_w']:.4f}); within 0.01 of it: "
         f"{', '.join(S['within_0_01'])}; lowest weighted i-split rate; then larger L_min.", "",
         f"**Selected: {sel['name']}** (h {sel['h']}, L_min {sel['L_min']}, phi {sel['phi']}).", "",
         f"Determinism (selected config rebuilt in a second pool): {S['determinism']['identical']} / {S['determinism']['n']} identical region hashes. "
         f"Angle check vs frozen isd_angle_folded (shared m pairs): {S['angle_check']['equal']} / {S['angle_check']['n']} equal, "
         f"class {S['angle_check']['class_equal']} / {S['angle_check']['n']}. m classes: {S['m_classes']}.", "",
         "## Full grid (weighted, 95% image-bootstrap CI; unweighted in brackets)", "",
         "| config | false merge (m + b) | i split | regions / image (median) | merges | cannot-link refusals (unique) | veto refusals (unique) |",
         "|---|---|---|---|---|---|---|"]
    for r in S["rows"]:
        t, m, g = S["tables"][r["name"]], S["merges"][r["name"]], S["regions"][r["name"]]
        mark = " **(selected)**" if r["name"] == sel["name"] else ""
        L.append(f"| {r['name']}{mark} | {fci(t['false_merge']['w'])} ({t['false_merge']['u']['value']:.4f}) | {fci(t['i_split']['w'])} "
                 f"({t['i_split']['u']['value']:.4f}) | {g['n_regions_median']:.0f} | {m['n_merge']} | {m['n_cannot_link']} ({m['unique_cannot_link']}) | "
                 f"{m['n_appearance_veto']} ({m['unique_appearance_veto']}) |")
    B = S["baselines"]
    L += ["", "## Baselines", "", "| baseline | false merge | i split | regions / image (median) |", "|---|---|---|---|",
          f"| naive (CC of ~dilated material) | {fci(B['naive']['false_merge']['w'])} | {fci(B['naive']['i_split']['w'])} | {S['regions']['naive']['n_regions_median']:.0f} |"]
    for h, t in B["s1"].items():
        L.append(f"| S1 units, h {h} | {fci(t['false_merge']['w'])} | {fci(t['i_split']['w'])} | {S['regions'][f's1_h{h}']['n_regions_median']:.0f} |")
    L.append(f"\nNaive: {S['naive_unassigned_ends']} pair ends unassigned (patch entirely inside the dilated material mask).")
    t = S["tables"][sel["name"]]
    L += ["", f"## Selected config: all forms (weighted / unweighted)", "", "| form | weighted | unweighted | n pairs |", "|---|---|---|---|"]
    for f in FORM_ROWS:
        L.append(f"| {f} | {fci(t[f]['w'])} | {fci(t[f]['u'])} | {t[f]['w']['n']} |")
    g = S["regions"][sel["name"]]
    L += ["", f"Regions per image: median {g['n_regions_median']:.0f} [{g['n_regions_min']:.0f}, {g['n_regions_max']:.0f}]; median region area "
          f"{g['area_frac_median_median']:.5f} of the image; largest region median {g['area_frac_max_median']:.3f}; regions below A_min: "
          f"{g['small_regions_total']} (mean area share {g['small_area_frac_mean']:.4f})."]
    return "\n".join(L) + "\n"


def render_confirm(S, sha):
    sel = S["selected"]
    L = ["# Phase 4c: region builder confirmation on the 38 (v1.1, i / b / m)", "", f"confirm.json SHA-256 `{sha}`.", "",
         f"Selected config {sel['name']}. Criterion: paired 95% image-bootstrap upper bound of (selected − baseline) < 0, weighted.", "",
         "| comparison | Δ weighted [95% CI] | Δ unweighted [95% CI] | pass |", "|---|---|---|---|",
         f"| false merge: selected − naive | {fci(S['delta_false_merge_vs_naive']['w'])} | {fci(S['delta_false_merge_vs_naive']['u'])} | {S['pass_false_merge']} |",
         f"| i split: selected − S1 units | {fci(S['delta_i_split_vs_s1']['w'])} | {fci(S['delta_i_split_vs_s1']['u'])} | {S['pass_i_split']} |", "",
         f"**Confirmation {'PASSES' if S['confirmation_pass'] else 'FAILS'}.** Determinism: {S['determinism']['identical']} / {S['determinism']['n']}.", "",
         "| form | selected (w) | naive (w) | S1 units (w) | selected (unw) |", "|---|---|---|---|---|"]
    T = S["tables"]
    for f in FORM_ROWS:
        if f not in T["naive"]:
            L.append(f"| {f} | {fci(T['selected'][f]['w'])} | — | — | {fci(T['selected'][f]['u'])} |")
            continue
        L.append(f"| {f} | {fci(T['selected'][f]['w'])} | {fci(T['naive'][f]['w'])} | {fci(T['s1'][f]['w'])} | {fci(T['selected'][f]['u'])} |")
    g = S["regions"]["selected"]
    L += ["", f"Regions per image: median {g['n_regions_median']:.0f} [{g['n_regions_min']:.0f}, {g['n_regions_max']:.0f}]. Merges {S['merges']}. "
          f"m classes {S['m_classes']}. Naive unassigned ends {S['naive_unassigned_ends']}."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("select", "confirm"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"select": cmd_select, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    main()
