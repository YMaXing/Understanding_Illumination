#!/usr/bin/env python3
"""Phase 4b report: sanity vs the 42, the working_default baseline on the 38 (v1.1), the 42 regression, the ruling-1
diagnostic, and the 60 train bundles (DECISIONS.md 2026-11-27, Phase 4 review rulings).

    edge_pipeline/run.sh tools/phase4b_report.py [--workers 8]

Inputs: outputs/bundles/working_default/ (the 42 and the 38), outputs/phase4b/labels.json (fresh v1.1 descriptors),
outputs/phase4b/caches.json and bundles.json, outputs/phase4/harness.json (the Phase 4 baseline, for the regression).
  sanity       per image: H35-SB release / piece_drop node counts (bundle deltas) and the unresolved share of step nodes
               (bundle mask / graph step nodes); 38 vs 42, pooled, median and range
  baseline     the 38: combined (A/B reference) and legacy_illum_only, pass/fail and continuous, weighted and unweighted,
               95% image-bootstrap CIs over the 38 (separate from the 42)
  regression   the 42 rescored with the fresh descriptors must equal the Phase 4 baseline exactly (values and CIs)
  diagnostic   "contour rule on the combined relaxed set" (METRICS.md; never for adoption), on the 38 and the 42
  train 60     every split100 train stem of the 42 and the 38 has a bundle that bundle_reader reads (env_hash checked)
  determinism  the per-image scoring twice, in independent process pools: identical metric hash
Writes outputs/phase4b/report.json and report.md. Aggregates only are printed.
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
from edge_pipeline.hashing import file_sha256, obj_hash  # noqa: E402

BUNDLES = SRC.OUT / "bundles" / "working_default"
OUT = SRC.OUT / "phase4b"
LABELS = OUT / "labels.json"
P4H = SRC.OUT / "phase4" / "harness.json"
FORMS = ("recall_pf", "conf_long_pf", "recall_cont", "conf_long_cont")


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    setname, stem, pairs = job
    b = BU.read(BUNDLES, stem)
    mask = HA.illum_node_set(b)
    ti, tg = b.w_illum_term, b.w_geom_term
    n_step = int(b.graph.src["step"].sum())
    tags = {}
    for d in b.deltas:
        tags[d.tag] = tags.get(d.tag, 0) + int(len(d.idx))
    return dict(set=setname, stem=stem, bundle_hash=b.content_hash(),
                sanity=dict(release=tags.get("release", 0), piece_drop=tags.get("piece_drop", 0),
                            unresolved=int(b.masks["unresolved"].sum()), step_nodes=n_step,
                            unresolved_share=float(b.masks["unresolved"].sum() / max(n_step, 1))),
                combined=HA.combined_cells(b.w, pairs, t_i=ti, t_g=tg),
                legacy=HA.legacy_cells(mask, ti, tg, pairs),
                contour_diag=HA.combined_cells(b.w, pairs, long_rule=HA.contour_long_on(b.w < 0.5, mask)))


def score(jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_one, jobs))


def tables(R):
    idx = HA.boot_index(len(R))
    return dict(images=len(R), combined=HA.rate_table(HA.per_image([r["combined"] for r in R]), idx),
                legacy=HA.rate_table(HA.per_image([r["legacy"] for r in R], HA.LEGACY_FORMS), idx),
                contour_diag=HA.rate_table(HA.per_image([r["contour_diag"] for r in R]), idx))


def sanity(R):
    out = {}
    for k in ("release", "piece_drop", "unresolved_share"):
        x = np.array([r["sanity"][k] for r in R], float)
        out[k] = dict(total=float(x.sum()) if k != "unresolved_share" else None, median=float(np.median(x)), min=float(x.min()),
                      max=float(x.max()), argmin=R[int(x.argmin())]["stem"], argmax=R[int(x.argmax())]["stem"],
                      images_zero=int((x == 0).sum()))
    out["unresolved_pooled"] = sum(r["sanity"]["unresolved"] for r in R) / sum(r["sanity"]["step_nodes"] for r in R)
    out["step_nodes"] = sum(r["sanity"]["step_nodes"] for r in R)
    out["unresolved"] = sum(r["sanity"]["unresolved"] for r in R)
    return out


def regression(T42):
    P = json.loads(P4H.read_text())["summary"]["baseline"]["all 42"]
    mism = []
    for kind in ("combined", "legacy"):
        for f in P[kind]:
            for k in ("w", "u"):
                a, b = T42[kind][f][k], P[kind][f][k]
                if a["value"] != b["value"] or a["ci95"] != b["ci95"] or a["n"] != b["n"]:
                    mism.append(f"{kind}.{f}.{k}")
    return dict(compared=sum(len(P[k]) * 2 for k in ("combined", "legacy")), mismatches=mism, equal=not mism,
                phase4_harness_sha256=file_sha256(P4H))


def train60():
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline.provenance import LOCK
    lock = file_sha256(LOCK)
    stems = [s for _, s in SRC.jobs_42() + SRC.jobs_38() if SRC.split_of(s) == "train"]
    ok, bad = 0, []
    for s in stems:
        try:
            BR.read_bundle(BUNDLES, s, expect_env_hash=lock)
            ok += 1
        except Exception as e:                       # noqa: BLE001 - reported, not hidden
            bad.append(f"{s}: {e}")
    n42 = sum(SRC.split_of(s) == "train" for _, s in SRC.jobs_42())
    return dict(n=len(stems), from_42=n42, from_38=len(stems) - n42, read_ok=ok, failed=bad,
                all_bundles_in_folder=len(list(BUNDLES.glob("*.json"))))


def fci(d):
    return f"{d['value']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"


def render(S):
    C, L4, B = S["caches"], S["labels"], S["bundles"]
    L = ["# Phase 4b: fresh caches and bundles for the 38", "", "## Gate", "", "| check | result |", "|---|---|",
         f"| export_fields: final illum and material = run_image | {C['checks']['export_gate_pass']} / 38 "
         f"(and = the frozen runner's files {C['checks']['export_eq_frozen_runner']} / 38) |",
         f"| geom_v1_1 keys, dtypes, ndim, shape pattern = the 42's | {C['checks']['geom_same_as_42']} / 38 |",
         f"| descriptor path on the 42: fresh w2 / w4 / w8 / edge_pos = desc_*.json on shared pairs | "
         f"{L4['descriptor_check_42']['equal']} / {L4['descriptor_check_42']['n']} "
         f"(i {L4['descriptor_check_42']['by_type']['i'][1]} / {L4['descriptor_check_42']['by_type']['i'][0]}, "
         f"b {L4['descriptor_check_42']['by_type']['b'][1]} / {L4['descriptor_check_42']['by_type']['b'][0]}, "
         f"m {L4['descriptor_check_42']['by_type']['m'][1]} / {L4['descriptor_check_42']['by_type']['m'][0]}) |",
         f"| the 42 rescored with fresh descriptors = Phase 4 baseline (values and CIs) | "
         f"{'equal' if S['regression_42']['equal'] else 'DIFFER ' + ', '.join(S['regression_42']['mismatches'])} |",
         f"| bundles read back by bundle_reader (content hash, env_hash) | {B['reader_ok']} / 38 |",
         f"| determinism: bundle content hashes, second run | {B['determinism']['content_hash']} / 38 |",
         f"| determinism: metric hash, second scoring run | {S['determinism']} |",
         f"| bundles for the 60 train images | {S['train60']['read_ok']} / {S['train60']['n']} "
         f"({S['train60']['from_42']} of the 42 + {S['train60']['from_38']} of the 38) |", "",
         "## Sanity vs the 42", "", "| quantity | the 42 | the 38 |", "|---|---|---|"]
    a, b = S["sanity"]["the 42"], S["sanity"]["the 38"]
    for k in ("release", "piece_drop"):
        L.append(f"| {k} nodes: total; median [min, max]; images with 0 | {a[k]['total']:.0f}; {a[k]['median']:.0f} "
                 f"[{a[k]['min']:.0f}, {a[k]['max']:.0f}]; {a[k]['images_zero']} | {b[k]['total']:.0f}; {b[k]['median']:.0f} "
                 f"[{b[k]['min']:.0f}, {b[k]['max']:.0f}]; {b[k]['images_zero']} |")
    k = "unresolved_share"
    L.append(f"| unresolved share of step nodes: pooled; median [min, max] | {a['unresolved_pooled']:.3f}; {a[k]['median']:.3f} "
             f"[{a[k]['min']:.3f} {a[k]['argmin']}, {a[k]['max']:.3f} {a[k]['argmax']}] | {b['unresolved_pooled']:.3f}; "
             f"{b[k]['median']:.3f} [{b[k]['min']:.3f} {b[k]['argmin']}, {b[k]['max']:.3f} {b[k]['argmax']}] |")
    for nm in ("the 38", "the 42"):
        T = S["baseline"][nm]
        L += ["", f"## working_default baseline, {nm} (annotations-v1.1){' — the 38’s A/B reference' if nm == 'the 38' else ' (regression; = Phase 4)'}",
              "", f"{T['images']} images; pairs i + b {T['combined']['recall_pf']['w']['n']}, m {T['combined']['conf_long_pf']['w']['n']}. "
              "Value [95% image-bootstrap CI]. Combined and legacy levels are not comparable (ruling 1).", "",
              "| form | combined, weighted | combined, unweighted | legacy, weighted | legacy, unweighted |", "|---|---|---|---|---|"]
        for f in FORMS:
            c, l_ = T["combined"][f], T["legacy"][f]
            L.append(f"| {f} | {fci(c['w'])} | {fci(c['u'])} | {fci(l_['w'])} | {fci(l_['u'])} |")
        L.append(f"| harm_pf (legacy only) | | | {fci(T['legacy']['harm_pf']['w'])} | {fci(T['legacy']['harm_pf']['u'])} |")
        d = T["contour_diag"]
        L += ["", f"Diagnostic (never for adoption), contour rule on the combined relaxed set: conf_long p/f {fci(d['conf_long_pf']['w'])} "
              f"weighted, {fci(d['conf_long_pf']['u'])} unweighted; continuous {fci(d['conf_long_cont']['w'])} / {fci(d['conf_long_cont']['u'])}."]
    L += ["", "## Wall-clock per stage (the 38)", "", "| stage | wall s | per image s |", "|---|---|---|"]
    for k, v in C["timing_s"].items():
        L.append(f"| {k} | {v} | {v / 38:.1f} |")
    L += ["", "Bundle writing (two runs, 8 workers): see outputs/phase4b/bundles.json. Per-image inventory: outputs/phase4b/caches.md."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    Lb = json.loads(LABELS.read_text())
    if not Lb["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    T = {(r["set"], r["stem"]): r["v11"] for r in Lb["images"]}
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    r1 = score(jobs, a.workers)
    r2 = score(jobs, a.workers)
    h1, h2 = obj_hash(r1), obj_hash(r2)
    R42 = [r for r in r1 if r["set"] != SRC.FRESH_SET]
    R38 = [r for r in r1 if r["set"] == SRC.FRESH_SET]
    caches = json.loads((OUT / "caches.json").read_text())
    bundles = json.loads((OUT / "bundles.json").read_text())["summary"]
    S = dict(caches=dict(timing_s=caches["timing_s"], checks={k: v for k, v in caches["checks"].items() if k != "geom_signature_42"}),
             labels=Lb["summary"], bundles=bundles, sanity={"the 42": sanity(R42), "the 38": sanity(R38)},
             baseline={"the 38": tables(R38), "the 42": tables(R42)}, train60=train60(),
             determinism=f"identical ({h1[:12]})" if h1 == h2 else f"DIFFER {h1[:12]} vs {h2[:12]}", metric_hash=h1)
    S["regression_42"] = regression(S["baseline"]["the 42"])
    S["pass"] = (caches["checks"]["pass"] and Lb["summary"]["pass"] and bundles["pass"] and S["regression_42"]["equal"]
                 and h1 == h2 and S["train60"]["read_ok"] == S["train60"]["n"] == 60)
    per = [dict(set=r["set"], stem=r["stem"], bundle_hash=r["bundle_hash"], **r["sanity"]) for r in r1]
    (OUT / "report.json").write_text(json.dumps(dict(summary=S, per_image=per), indent=1))
    (OUT / "report.md").write_text(render(S))
    print(json.dumps(dict(pass_=S["pass"], regression=S["regression_42"]["equal"], determinism=S["determinism"], train60=S["train60"]), indent=1))


if __name__ == "__main__":
    main()
