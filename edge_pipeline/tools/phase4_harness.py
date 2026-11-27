#!/usr/bin/env python3
"""Phase 4: harness gate, working_default baseline on v1.1, attribution (DECISIONS.md 2026-11-27; METRICS.md).

    edge_pipeline/run.sh tools/phase4_harness.py [--workers 8]

Inputs: outputs/bundles/working_default/ and outputs/phase4/variants/ (tools/phase4_bundles.py), outputs/phase4/labels.json
(tools/phase4_labels.py); c = harness.C_END (tools/phase4_calibrate.py, recorded in DECISIONS.md first).
Gate
  parity       legacy_illum_only on the bundles with frozen labels: the eight 42-image targets of
               outputs/phase1/parity_targets.json (pass/fail and continuous recall / confusion_long, weighted and
               unweighted), and per-pair cells equal to the def_* cells of illumination_edge/outputs/dperp/pairs.csv.
  determinism  the per-image scoring is run twice in independent process pools; the metric hash must be identical.
               (Bundle hashes: tools/phase4_bundles.py.)
Report (v1.1 labels, i / b / m)
  baseline     combined on the bundle w (the A/B reference), legacy_illum_only for reference; all forms, weighted and
               unweighted, 95% image-bootstrap CIs; the 42, with non-glossy 25 and glossy 17 alongside.
  source       relaxed pairs by source (illum / geom / mixed; descriptive).
  length rule  the pre-registered comparison on illumination-only relaxed zone pixels: contour rule vs skeleton rule.
  attribution  H35-SB (resolver level) and release / piece_drop (tag level): leave-one-out, alone, interaction; on final
               w (primary) and on T(R_i) (diagnostic); paired CIs; D(0.25), D(0.5); pairs whose cell changes.
  piece_drop   read-only: piece_drop pixels whose H29 component contains no released pixel.
Writes outputs/phase4/harness.json and harness.md. Printed output is aggregate only.
"""

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256, obj_hash  # noqa: E402

BUNDLES = SRC.OUT / "bundles" / "working_default"
VARIANTS = SRC.OUT / "phase4" / "variants"
LABELS = SRC.OUT / "phase4" / "labels.json"
TARGETS = SRC.OUT / "phase1" / "parity_targets.json"
PAIRS_CSV = SRC.IE_OUT / "dperp" / "pairs.csv"
OUT = SRC.OUT / "phase4"
ARMS = {"all": "all", "off": "off", "release": "h35sb.release", "piece_drop": "h35sb.piece_drop"}
TARGET_FORMS = ("recall_pf", "conf_long_pf", "recall_cont", "conf_long_cont")


def label_table():
    L = json.loads(LABELS.read_text())
    return {(r["set"], r["stem"]): r for r in L["images"]}, L["summary"], file_sha256(LABELS)


def piece_drop_question(b):
    """piece_drop pixels whose 8-connected H29 material component contains no released pixel."""
    from scipy import ndimage as ndi
    g = b.graph
    h29 = g.raster(g.src["mat"], False, bool)
    node = lambda tag: np.concatenate([d.idx for d in b.deltas if d.tag == tag] or [np.zeros(0, np.int64)])
    rel = g.raster(np.isin(np.arange(g.n), node("release")), False, bool)
    drop = g.raster(np.isin(np.arange(g.n), node("piece_drop")), False, bool)
    lab, n = ndi.label(h29, structure=HA.ST8)
    has_rel = np.zeros(n + 1, bool)
    has_rel[np.unique(lab[rel])] = True
    has_rel[0] = False
    unbroken = drop & ~has_rel[lab]
    comps = np.unique(lab[unbroken])
    sizes = np.bincount(lab[unbroken], minlength=n + 1)[comps] if len(comps) else np.zeros(0)
    return dict(piece_drop_px=int(drop.sum()), unbroken_px=int(unbroken.sum()), unbroken_pieces=int(len(comps)),
                unbroken_piece_sizes=sorted(int(x) for x in sizes), released_px=int(rel.sum()),
                drop_within_h29=bool(np.all(h29[drop])))


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    setname, stem, frozen, v11 = job
    b = BU.read(BUNDLES, stem)
    mask = HA.illum_node_set(b)
    ti, tg = b.w_illum_term, b.w_geom_term
    r = dict(set=setname, stem=stem, bundle_hash=b.content_hash())
    r["legacy_frozen"] = HA.legacy_cells(mask, ti, tg, frozen)
    r["legacy_v11"] = HA.legacy_cells(mask, ti, tg, v11)
    r["combined_v11"] = HA.combined_cells(b.w, v11, t_i=ti, t_g=tg)
    with np.load(VARIANTS / f"{stem}.npz") as z:
        V = {a: (z[f"{k}/w"], z[f"{k}/w_illum_term"]) for a, k in ARMS.items()}
    r["arm_all_eq_bundle"] = bool(np.array_equal(V["all"][0], b.w) and np.array_equal(V["all"][1], ti))
    r["arms_w"] = {a: HA.combined_cells(w, v11) for a, (w, _) in V.items()}
    r["arms_ti"] = {a: HA.combined_cells(t, v11) for a, (_, t) in V.items()}
    # pre-registered length-rule comparison, on illumination-only relaxed zone pixels
    SRC.ie_path()
    import validation as V_
    nl = HA.nearest_long(mask)
    lw = HA.long_map(b.w < 0.5, HA.end_correction(None))
    lr = {}
    for p in v11:
        zr, zc, _, _ = V_.band(p["q"], b.shape, p["edge_pos"])
        io = (ti[zr, zc] < 0.5) & (tg[zr, zc] >= 0.5)
        lr[p["t"]] = dict(type=p["type"], w4=p["w4"], has=bool(io.any()), contour=bool((io & nl[zr, zc]).any()),
                          skeleton=bool((io & lw[zr, zc]).any()))
    r["length_rule"] = lr
    r["piece_drop"] = piece_drop_question(b)
    return r


def score(jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_one, jobs))


def parity(res):
    T = json.loads(TARGETS.read_text())["targets"]["all 42"]
    P = HA.per_image([r["legacy_frozen"] for r in res], HA.LEGACY_FORMS)
    G = {}
    for f in TARGET_FORMS + ("harm_pf",):
        for k, kk in (("w", "weighted"), ("u", "unweighted")):
            v = HA._ratio(P[f][k])
            G[f"{f}_{kk}"] = dict(value=v, target=T[f][kk], exact=v == T[f][kk], abs_diff=abs(v - T[f][kk]),
                                  equal_4dp=round(v, 4) == round(T[f][kk], 4), counted=f != "harm_pf")
    # per-pair cells vs the def_* cells of pairs.csv
    with open(PAIRS_CSV, newline="") as fh:
        rows, _ = SRC.admit_rows(csv.DictReader(fh))
    ref = {(r["image"], r["t"]): r for r in rows}
    n = mis = 0
    for r in res:
        for t, c in r["legacy_frozen"].items():
            x = ref[(r["stem"], t)]
            n += 1
            mis += (c["wrel"] != bool(int(x["def_wrel"])) or c["wrel_long"] != bool(int(x["def_wrel_long"])) or
                    c["harm"] != bool(int(x["def_harm"])) or c["relax"] != float(x["def_relax"]) or
                    c["relax_long"] != float(x["def_relax_long"]))
    cells = dict(compared=n, mismatches=mis, csv_rows_42=len(rows), csv_sha256=file_sha256(PAIRS_CSV))
    ok = all(g["exact"] for g in G.values() if g["counted"]) and mis == 0 and n == len(rows)
    return dict(targets=G, cells=cells, pass_exact=ok, pass_4dp=all(g["equal_4dp"] for g in G.values()) and mis == 0)


def scopes(res):
    glossy = lambda r: r["set"] in SRC.GLOSSY_SETS
    return {"all 42": res, "non-glossy 25": [r for r in res if not glossy(r)], "glossy 17": [r for r in res if glossy(r)]}


def source_breakdown(cells_list):
    out = {}
    for nm, types, key in (("recall_pf", ("i", "b"), "wrel"), ("conf_long_pf", ("m",), "wrel_long")):
        acc = {"illum": [0.0, 0], "geom": [0.0, 0], "mixed": [0.0, 0]}
        for cells in cells_list:
            for c in cells.values():
                if c["type"] in types and c[key]:
                    acc[c["source"]][0] += c["w4"]
                    acc[c["source"]][1] += 1
        tw, tn = sum(v[0] for v in acc.values()), sum(v[1] for v in acc.values())
        out[nm] = {s: dict(share_w=v[0] / tw if tw else float("nan"), share_u=v[1] / tn if tn else float("nan"), n=v[1])
                   for s, v in acc.items()}
    return out


def length_rule(res):
    W = dict(agree_w=0.0, tot_w=0.0, agree_u=0, n=0, contour_only=0, skeleton_only=0)
    M = dict(contour_w=0.0, skeleton_w=0.0, den_w=0.0, contour_u=0, skeleton_u=0, n=0)
    for r in res:
        for c in r["length_rule"].values():
            if c["has"]:
                W["n"] += 1
                W["tot_w"] += c["w4"]
                if c["contour"] == c["skeleton"]:
                    W["agree_w"] += c["w4"]
                    W["agree_u"] += 1
                else:
                    W["contour_only" if c["contour"] else "skeleton_only"] += 1
            if c["type"] == "m":
                M["n"] += 1
                M["den_w"] += c["w4"]
                M["contour_w"] += c["w4"] * c["contour"]
                M["skeleton_w"] += c["w4"] * c["skeleton"]
                M["contour_u"] += c["contour"]
                M["skeleton_u"] += c["skeleton"]
    return dict(pairs_with_illum_only_px=W["n"], agreement_w=W["agree_w"] / W["tot_w"], agreement_u=W["agree_u"] / W["n"],
                disagree_contour_long_only=W["contour_only"], disagree_skeleton_long_only=W["skeleton_only"],
                m_conf_long_illum_only=dict(contour_w=M["contour_w"] / M["den_w"], skeleton_w=M["skeleton_w"] / M["den_w"],
                                            contour_u=M["contour_u"] / M["n"], skeleton_u=M["skeleton_u"] / M["n"], n_m=M["n"]))


def attribution(res, basis):
    idx = HA.boot_index(len(res))
    P = {a: HA.per_image([r[basis][a] for r in res]) for a in ARMS}
    C = {a: [r[basis][a] for r in res] for a in ARMS}
    A = {}
    A["H35-SB leave-one-out (= alone)"] = dict(stats=HA.delta_table(P["all"], P["off"], idx), changed=HA.changed_cells(C["all"], C["off"]))
    A["release leave-one-out"] = dict(stats=HA.delta_table(P["all"], P["piece_drop"], idx), changed=HA.changed_cells(C["all"], C["piece_drop"]))
    A["release alone"] = dict(stats=HA.delta_table(P["release"], P["off"], idx), changed=HA.changed_cells(C["release"], C["off"]))
    A["piece_drop leave-one-out"] = dict(stats=HA.delta_table(P["all"], P["release"], idx), changed=HA.changed_cells(C["all"], C["release"]))
    A["piece_drop alone"] = dict(stats=HA.delta_table(P["piece_drop"], P["off"], idx), changed=HA.changed_cells(C["piece_drop"], C["off"]))
    A["interaction (both tags)"] = dict(stats=HA.combo_table([(1.0, P["all"]), (-1.0, P["release"]), (-1.0, P["piece_drop"]), (1.0, P["off"])], idx),
                                        changed=None)
    A["arm rates"] = {a: HA.rate_table(P[a], idx) for a in ARMS}
    return A


def summarise(res, c):
    out = dict(c=c, n_images=len(res), parity=parity(res), arm_all_eq_bundle=sum(r["arm_all_eq_bundle"] for r in res))
    out["baseline"] = {}
    for nm, R in scopes(res).items():
        idx = HA.boot_index(len(R))
        out["baseline"][nm] = dict(images=len(R), combined=HA.rate_table(HA.per_image([r["combined_v11"] for r in R]), idx),
                                   legacy=HA.rate_table(HA.per_image([r["legacy_v11"] for r in R], HA.LEGACY_FORMS), idx))
    out["source_breakdown"] = source_breakdown([r["combined_v11"] for r in res])
    out["length_rule"] = length_rule(res)
    out["attribution_w"] = attribution(res, "arms_w")
    out["attribution_ti"] = attribution(res, "arms_ti")
    pd = [r["piece_drop"] for r in res]
    out["piece_drop_question"] = dict(total_piece_drop_px=sum(x["piece_drop_px"] for x in pd), unbroken_px=sum(x["unbroken_px"] for x in pd),
                                      unbroken_pieces=sum(x["unbroken_pieces"] for x in pd),
                                      images_with_unbroken=sum(x["unbroken_px"] > 0 for x in pd),
                                      drop_within_h29=all(x["drop_within_h29"] for x in pd),
                                      per_image={r["stem"]: r["piece_drop"] for r in res if r["piece_drop"]["unbroken_px"]})
    return out


# ---------------------------------------------------------------- report
def f4(x):
    return f"{x:.4f}"


def fci(d):
    return f"{d['value']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"


def fdci(d):
    return f"{d['value']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def render(S, meta):
    L = ["# Phase 4: harness gate, working_default baseline on v1.1, attribution", "",
         f"c = {S['c']} (label-free calibration, `outputs/phase4/calibration.md`). Bundles `outputs/bundles/working_default/`; "
         f"labels `outputs/phase4/labels.json` (SHA-256 `{meta['labels_sha256']}`). Metric hash `{meta['metric_hash']}`.", "",
         "## Gate", "", "| check | result |", "|---|---|"]
    P = S["parity"]
    for k, g in P["targets"].items():
        L.append(f"| legacy, frozen labels: {k}{'' if g['counted'] else ' (reference)'} | {g['value']:.4f} vs target {g['target']:.4f}; "
                 f"exact {g['exact']} (|diff| {g['abs_diff']:.1e}) |")
    L.append(f"| per-pair cells vs pairs.csv def_* | {P['cells']['compared']} compared, {P['cells']['mismatches']} mismatches |")
    L.append(f"| determinism: metric hash, two independent runs | {meta['determinism']} |")
    L.append(f"| all-deltas arm = bundle w and T(R_i) | {S['arm_all_eq_bundle']} / {S['n_images']} |")
    L += ["", "## Baseline: working_default on annotations-v1.1 (the A/B reference)", "",
          "Combined metric on the bundle w (no geometry exemption); legacy_illum_only for reference. Value [95% image-bootstrap CI].", ""]
    for nm, B in S["baseline"].items():
        L += [f"### {nm} ({B['images']} images)", "", "| form | combined, weighted | combined, unweighted | legacy, weighted | legacy, unweighted | n |",
              "|---|---|---|---|---|---|"]
        for f in TARGET_FORMS:
            c, l_ = B["combined"][f], B["legacy"][f]
            L.append(f"| {f} | {fci(c['w'])} | {fci(c['u'])} | {fci(l_['w'])} | {fci(l_['u'])} | {c['w']['n']} |")
        L.append(f"| harm_pf (legacy only) | | | {fci(B['legacy']['harm_pf']['w'])} | {fci(B['legacy']['harm_pf']['u'])} | |")
        L.append("")
    sb = S["source_breakdown"]
    L += ["Relaxed pairs by source (descriptive; the 42; share of |s(4)| / of pairs):", ""]
    for f, d in sb.items():
        L.append(f"- {f}: " + "; ".join(f"{s} {v['share_w']:.3f} / {v['share_u']:.3f} (n {v['n']})" for s, v in d.items()))
    lr = S["length_rule"]
    m = lr["m_conf_long_illum_only"]
    L += ["", "## Length rule on illumination-only relaxed zone pixels (pre-registered comparison)", "",
          f"- Pairs with an illumination-only relaxed zone pixel: {lr['pairs_with_illum_only_px']}. Contour rule vs skeleton rule "
          f"agreement: {lr['agreement_w']:.4f} weighted, {lr['agreement_u']:.4f} unweighted "
          f"({lr['disagree_contour_long_only']} long only under the contour rule, {lr['disagree_skeleton_long_only']} only under the skeleton rule).",
          f"- m confusion_long (pass/fail) on those pixels: contour rule {m['contour_w']:.4f} / {m['contour_u']:.4f}, skeleton rule "
          f"{m['skeleton_w']:.4f} / {m['skeleton_u']:.4f} (weighted / unweighted; {m['n_m']} m pairs).", ""]
    for basis, title in (("attribution_w", "Attribution on final w (primary)"), ("attribution_ti", "Attribution on T(R_i) (diagnostic; never for adoption)")):
        A = S[basis]
        L += [f"## {title}", "", "Paired Δ, value [95% CI], |s(4)|-weighted.", "",
              "| comparison | Δrecall p/f | Δconf_long p/f | D(0.25) p/f | D(0.5) p/f | pairs changed: recall (gain / loss), conf_long (up / down) |",
              "|---|---|---|---|---|---|"]
        for k, v in A.items():
            if k == "arm rates":
                continue
            s = v["stats"]
            ch = v["changed"]
            chs = "" if ch is None else (f"{ch['recall_pf']['gain']} / {ch['recall_pf']['loss']}; {ch['conf_long_pf']['up']} / {ch['conf_long_pf']['down']}")
            L.append(f"| {k} | {fdci(s['recall_pf']['w'])} | {fdci(s['conf_long_pf']['w'])} | {fdci(s['D_pf_0.25']['w'])} | "
                     f"{fdci(s['D_pf_0.5']['w'])} | {chs} |")
        L += ["", "Secondary (continuous, weighted; and pass/fail unweighted):", "",
              "| comparison | Δrecall cont. | Δconf_long cont. | D(0.25) cont. | Δrecall p/f unw. | Δconf_long p/f unw. | D(0.25) p/f unw. |",
              "|---|---|---|---|---|---|---|"]
        for k, v in A.items():
            if k == "arm rates":
                continue
            s = v["stats"]
            L.append(f"| {k} | {fdci(s['recall_cont']['w'])} | {fdci(s['conf_long_cont']['w'])} | {fdci(s['D_cont_0.25']['w'])} | "
                     f"{fdci(s['recall_pf']['u'])} | {fdci(s['conf_long_pf']['u'])} | {fdci(s['D_pf_0.25']['u'])} |")
        L += ["", "Arm rates (weighted, pass/fail): " + "; ".join(
            f"{a} recall {A['arm rates'][a]['recall_pf']['w']['value']:.4f}, conf_long {A['arm rates'][a]['conf_long_pf']['w']['value']:.4f}"
            for a in ARMS), ""]
    q = S["piece_drop_question"]
    L += ["## Does piece_drop remove material pieces the release did not break? (read-only)", "",
          f"- piece_drop pixels: {q['total_piece_drop_px']}; in H29 components with no released pixel: {q['unbroken_px']} pixels in "
          f"{q['unbroken_pieces']} pieces, {q['images_with_unbroken']} images. All piece_drop pixels lie in H29: {q['drop_within_h29']}.", ""]
    if q["per_image"]:
        L += ["| image | unbroken px | pieces | piece sizes |", "|---|---|---|---|"]
        for st, x in sorted(q["per_image"].items()):
            L.append(f"| {st} | {x['unbroken_px']} | {x['unbroken_pieces']} | {', '.join(map(str, x['unbroken_piece_sizes']))} |")
    return "\n".join(L) + "\n"


def strip(res):
    """Per-image results without the per-pair cells (kept out of the json; the metric hash covers them)."""
    return [dict(set=r["set"], stem=r["stem"], bundle_hash=r["bundle_hash"], piece_drop=r["piece_drop"]) for r in res]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    c = HA.end_correction(None)
    T, lsum, lsha = label_table()
    if not lsum["pass"]:
        raise SystemExit("labels.json control failed")
    jobs = [(s, st, T[(s, st)]["frozen"], T[(s, st)]["v11"]) for s, st in SRC.jobs_42()]
    r1 = score(jobs, a.workers)
    r2 = score(jobs, a.workers)                      # second, independent run (determinism)
    h1, h2 = obj_hash(r1), obj_hash(r2)
    S = summarise(r1, c)
    meta = dict(labels_sha256=lsha, metric_hash=h1, determinism=f"identical ({h1[:12]})" if h1 == h2 else f"DIFFER {h1[:12]} vs {h2[:12]}")
    S["determinism"] = dict(run1=h1, run2=h2, identical=h1 == h2)
    S["summary_hash"] = obj_hash(S)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "harness.json").write_text(json.dumps(dict(summary=S, meta=meta, per_image=strip(r1)), indent=1))
    (OUT / "harness.md").write_text(render(S, meta))
    print(json.dumps(dict(parity_pass_exact=S["parity"]["pass_exact"], parity_pass_4dp=S["parity"]["pass_4dp"],
                          cells=S["parity"]["cells"], determinism=S["determinism"], arm_all_eq_bundle=S["arm_all_eq_bundle"]), indent=1))


if __name__ == "__main__":
    main()
