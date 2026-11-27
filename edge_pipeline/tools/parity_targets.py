#!/usr/bin/env python3
"""Phase 1 read-only check: parity targets on the 42 (ruling 5, DECISIONS.md 2026-11-26).

    edge_pipeline/run.sh tools/parity_targets.py

Source: the existing working-default cells in illumination_edge/outputs/dperp/pairs.csv (def_* columns, written by
dperp/p0.py default = armb2.cells_of + m_confusion.seg_hits on glossy_h35sb.run_image's h29_h35sb mask; frozen labels).
Nothing is re-run. The 4 network-test images are dropped from the rows before any aggregation.

Forms (armb2.cells_of semantics; rates are |s(4)|-weighted ratio-of-sums, and unweighted):
  recall, pass/fail        i + b pairs with an edge-zone pixel w_illum < 0.5                    (def_wrel)
  confusion_long, p/f      m pairs with such a pixel whose nearest detection is on a contour >= 16 px  (def_wrel_long)
  recall, continuous       mean over i + b of mean edge-zone (1 - w_illum)                       (def_relax)
  confusion_long, cont.    mean over m of mean edge-zone (1 - w_illum) * long                    (def_relax_long)
  harm (reference)         m pairs relaxed at an edge-zone pixel where geom w >= 0.5             (def_harm)
95% CIs: image bootstrap, 2000 resamples, numpy default_rng(0) (as dev25_h35sb.boot_stats).
Sanity: the published rows of walkthrough/dperp_report_2026-11-20.md section 0.3 that contain no network-test image
(dev, the 15, glossy dev 12, non-glossy 25) must be reproduced; test-split rows are dropped on read, never aggregated.
Writes edge_pipeline/outputs/phase1/parity_targets.{json,md}.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

PAIRS = SRC.IE_OUT / "dperp" / "pairs.csv"
OUT = SRC.OUT / "phase1"
FORMS = [("recall_pf", ("i", "b"), "def_wrel"), ("conf_long_pf", ("m",), "def_wrel_long"),
         ("recall_cont", ("i", "b"), "def_relax"), ("conf_long_cont", ("m",), "def_relax_long"),
         ("harm_pf", ("m",), "def_harm")]


def rates(R, types, col, weighted):
    S = [r for r in R if r["type"] in types]
    x = np.array([float(r[col]) for r in S])
    w = np.array([float(r["w4"]) for r in S]) if weighted else np.ones(len(S))
    return float((w * x).sum() / w.sum()) if len(S) else float("nan"), len(S)


def per_image(R, types, col):
    by = {}
    for r in R:
        if r["type"] in types:
            a = by.setdefault(r["image"], [0.0, 0.0])
            a[0] += float(r["w4"]) * float(r[col])
            a[1] += float(r["w4"])
    return by


def boot(R, types, col, stems):
    by = per_image(R, types, col)
    A = np.array([by.get(s, [0.0, 0.0]) for s in stems])
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    X = A[idx].sum(1)
    return np.percentile(X[:, 0] / np.maximum(X[:, 1], 1e-12), [2.5, 97.5]).tolist()


def scope_table(R, stems):
    out = dict(images=len(stems), n_i=sum(r["type"] == "i" for r in R), n_b=sum(r["type"] == "b" for r in R),
               n_m=sum(r["type"] == "m" for r in R))
    for nm, types, col in FORMS:
        wv, n = rates(R, types, col, True)
        uv, _ = rates(R, types, col, False)
        out[nm] = dict(weighted=wv, unweighted=uv, n=n, ci95_weighted=boot(R, types, col, stems))
    return out


def main():
    need = {"def_wrel", "def_wrel_long", "def_relax", "def_relax_long", "def_harm", "w4", "type", "image", "set"}
    with open(PAIRS, newline="") as f:
        rd = csv.DictReader(f)
        if not need <= set(rd.fieldnames):
            raise SystemExit(f"pairs.csv lacks {need - set(rd.fieldnames)}")
        excl = set()
        R = []
        for r in rd:                     # network-test rows are dropped on read and never aggregated (ruling 5)
            if SRC.split_of(r["image"]) == "test":
                excl.add(r["image"])
            else:
                R.append(r)
    excl = sorted(excl)
    if excl != sorted(SRC.EXCLUDED_TEST_46):
        raise SystemExit(f"unexpected test-split stems {excl}")
    glossy = lambda r: r["set"] in SRC.GLOSSY_SETS
    # sanity: the published section 0.3 rows that contain no network-test image must be reproduced (3 decimals)
    pub = {"dev": ("dev", (0.951, 0.934), (0.253, 0.230), (0.886, 0.861), (0.178, 0.166)),
           "the 15": ("heldout", (0.961, 0.940), (0.568, 0.375), (0.896, 0.870), (0.495, 0.314)),
           "glossy dev 12": ("glossy", (0.941, 0.908), (0.289, 0.231), (0.872, 0.834), (0.251, 0.198)),
           "non-glossy 25": (None, (0.956, 0.937), (0.449, 0.309), (0.891, 0.866), (0.375, 0.247))}
    sanity = {}
    for nm, (setname, *vals) in pub.items():
        S = [r for r in R if (r["set"] == setname if setname else not glossy(r))]
        t = scope_table(S, sorted({r["image"] for r in S}))
        for k, v in zip(("recall_pf", "conf_long_pf", "recall_cont", "conf_long_cont"), vals):
            got = (round(t[k]["weighted"], 3), round(t[k]["unweighted"], 3))
            sanity[f"{nm}: {k}"] = dict(got=got, published=v, ok=got == v)
    if not all(v["ok"] for v in sanity.values()):
        raise SystemExit(f"sanity failed: {[k for k, v in sanity.items() if not v['ok']]}")
    scopes = {"all 42": R, "non-glossy 25": [r for r in R if not glossy(r)], "glossy 17": [r for r in R if glossy(r)]}
    res = {nm: scope_table(S, sorted({r["image"] for r in S})) for nm, S in scopes.items()}
    out = dict(source=str(PAIRS.relative_to(SRC.CODEBASE)), source_sha256=file_sha256(PAIRS), excluded_test=excl,
               n_pairs_42=len(R), sanity_published_rows=sanity, targets=res,
               definition="armb2.cells_of semantics on the working default's w_illum (h29_h35sb), frozen labels; "
                          "|s(4)| = descriptor w4; ratio of weighted sums; CI = image bootstrap 2000, rng 0")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parity_targets.json").write_text(json.dumps(out, indent=1))
    L = ["# Parity targets on the 42 (Phase 1, read-only)", "",
         f"Source: `{out['source']}` (SHA-256 `{out['source_sha256']}`); def_* cells of the working default (frozen labels).",
         f"Excluded (network test split): {', '.join(excl)}. Pairs: {len(R)}.",
         f"Sanity: all {len(sanity)} values of the published dperp section 0.3 rows without network-test images (dev, the 15, "
         "glossy dev 12, non-glossy 25; recall / conf_long, pass/fail and continuous, weighted / unweighted) reproduced "
         "to 3 decimals.", "",
         "| scope | images | i / b / m | recall p/f (w / unw) | conf_long p/f (w / unw) | recall cont. (w / unw) | conf_long cont. (w / unw) | harm p/f (w / unw) |",
         "|---|---|---|---|---|---|---|---|"]
    for nm, t in res.items():
        c = lambda k: f"{t[k]['weighted']:.4f} / {t[k]['unweighted']:.4f}"
        L.append(f"| {nm} | {t['images']} | {t['n_i']} / {t['n_b']} / {t['n_m']} | {c('recall_pf')} | {c('conf_long_pf')} | "
                 f"{c('recall_cont')} | {c('conf_long_cont')} | {c('harm_pf')} |")
    L += ["", "95% image-bootstrap CIs (weighted):", ""]
    for nm, t in res.items():
        L.append(f"- {nm}: " + "; ".join(f"{k} [{t[k]['ci95_weighted'][0]:.3f}, {t[k]['ci95_weighted'][1]:.3f}]" for k, _, _ in FORMS))
    (OUT / "parity_targets.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
