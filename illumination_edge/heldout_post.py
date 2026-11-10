#!/usr/bin/env python3
"""Post-scoring analyses of the held-out run (read-only; after `heldout.py score`). Not part of the frozen scorer.

    illumination_edge/run.sh heldout_post.py [--root outputs/heldout] [--workers 10]

Reads R/report.json (the frozen scorer's per-pair rows) and never re-scores. Writes R/report_post.md and
R/report_post.json:
  - consistency check: the primary numbers recomputed from the rows equal the scorer's report;
  - absolute primary metrics (|s|-weighted at sigma* = 4) for step_minus_material and challenger_bc_s4, with
    image-bootstrap CIs (2000, seed 0);
  - leave-one-image-out ranges of the headline numbers (descriptive), with the image at each end;
  - per-image results;
  - dev (v2, development set, NOT unbiased) vs held-out side by side for both methods. Dev numbers come from
    prereg_diag._one on the 10 dev images (same weights, same hit rules, the sky rule on).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common as C

BASE, CHAL, SIG, LAMS = "step_minus_material", "challenger_bc_s4", 4.0, (0.25, 0.5)
COLS = ("rec", "conf_long", "conf")          # each: (num, den) per image


def sums_heldout(rows, stems):
    """Per-image (num, den) for recall, conf_long, conf; for both methods. Shape (n_img, 6) each, like prereg_diag."""
    S = {r["t"]: abs(r["s"]) for r in rows if r["kind"] == "pair_s" and r["sigma"] == SIG}
    out = {}
    for m in (BASE, CHAL):
        a = np.zeros((len(stems), 6))
        for r in rows:
            if r["kind"] != "pairhit" or r["method"] != m:
                continue
            i, w = stems.index(r["stem"]), S[r["t"]]
            if r["type"] in ("i", "b"):
                a[i, 0] += w * r["hit"]; a[i, 1] += w
            else:
                a[i, 2] += w * r["hit_long"]; a[i, 3] += w
                a[i, 4] += w * r["hit"]; a[i, 5] += w
        out[m] = a
    return out


def ratio(A, k, idx=None):
    A = A if idx is None else A[idx]
    return A[..., 2 * k].sum(-1) / np.maximum(A[..., 2 * k + 1].sum(-1), 1e-12)


def headline(B, Ch, idx=None):
    dr = ratio(Ch, 0, idx) - ratio(B, 0, idx)
    dcl = ratio(Ch, 1, idx) - ratio(B, 1, idx)
    h = dict(base_rec=ratio(B, 0, idx), chal_rec=ratio(Ch, 0, idx), base_conf_long=ratio(B, 1, idx),
             chal_conf_long=ratio(Ch, 1, idx), base_conf=ratio(B, 2, idx), chal_conf=ratio(Ch, 2, idx),
             d_rec=dr, d_conf_long=dcl, d_conf=ratio(Ch, 2, idx) - ratio(B, 2, idx))
    for lam in LAMS:
        h[f"D({lam:g})"] = dr - lam * dcl
    return h


def summarize(B, Ch):
    n = len(B)
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    pt, bs = headline(B, Ch), headline(B, Ch, idx)
    return {k: dict(value=float(pt[k]), ci=[round(float(x), 4) for x in np.percentile(bs[k], [2.5, 97.5])]) for k in pt}


def _dev_one(stem):
    import prereg_diag as PD
    return PD._one(stem)


def dev_sums(workers):
    os.environ["PAIRS_SNAPSHOT"] = "v2"
    stems = [p.stem for p in C.list_images()]
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(_dev_one, stems))
    return stems, np.array([r["base"] for r in R]), np.array([r["chal"] for r in R])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=C.OUT / "heldout")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    R = json.loads((args.root / "report.json").read_text())
    F = json.loads((args.root / "frozen.json").read_text())
    rows, stems = R["rows"], list(F["included"])
    S = sums_heldout(rows, stems)
    B, Ch = S[BASE], S[CHAL]
    H = summarize(B, Ch)
    prim = R["tables"]["weighted"]["primary"]
    chk = dict(outcome=prim["outcome"],
               D025=(prim["D"]["0.25"]["D"], H["D(0.25)"]["value"]), D05=(prim["D"]["0.5"]["D"], H["D(0.5)"]["value"]),
               D025_ci=(prim["D"]["0.25"]["ci"], H["D(0.25)"]["ci"]), D05_ci=(prim["D"]["0.5"]["ci"], H["D(0.5)"]["ci"]),
               d_rec=(prim["recall_gain"], H["d_rec"]["value"]), d_conf_long=(prim["conf_long_change"], H["d_conf_long"]["value"]))
    ok = all(abs(chk[k][0] - chk[k][1]) < 1e-9 for k in ("D025", "D05", "d_rec", "d_conf_long")) and \
        chk["D025_ci"][0] == chk["D025_ci"][1] and chk["D05_ci"][0] == chk["D05_ci"][1]
    L = ["# Held-out post-scoring analyses (descriptive; computed from report.json, no re-scoring)", "",
         f"Consistency with the frozen scorer's report: {'identical' if ok else 'MISMATCH'} "
         f"(D(0.25) {chk['D025'][0]:+.6f} vs {chk['D025'][1]:+.6f}; CI {chk['D025_ci'][0]} vs {chk['D025_ci'][1]}).", ""]
    f3 = lambda d: f"{d['value']:.3f} {d['ci']}"
    s3 = lambda d: f"{d['value']:+.4f} {d['ci']}"
    # absolute metrics
    L += ["## Absolute primary metrics (|s|-weighted, sigma* = 4; image bootstrap 2000, seed 0)", "",
          "| method | i+b recall [CI] | m-confusion, contours >= 16 px [CI] | any-m confusion [CI] |", "|---|---|---|---|",
          f"| {BASE} | {f3(H['base_rec'])} | {f3(H['base_conf_long'])} | {f3(H['base_conf'])} |",
          f"| {CHAL} | {f3(H['chal_rec'])} | {f3(H['chal_conf_long'])} | {f3(H['chal_conf'])} |", "",
          f"Paired, challenger - baseline: delta_recall {s3(H['d_rec'])}; delta_confusion_long {s3(H['d_conf_long'])}; "
          f"delta any-m confusion {s3(H['d_conf'])}; D(0.25) {s3(H['D(0.25)'])}; D(0.5) {s3(H['D(0.5)'])}.", ""]
    # leave-one-image-out
    loo = {}
    keys = ("D(0.25)", "D(0.5)", "d_rec", "d_conf_long", "base_rec", "chal_rec", "base_conf_long", "chal_conf_long")
    lo_ci = []
    for j, st in enumerate(stems):
        keep = [i for i in range(len(stems)) if i != j]
        h = headline(B[keep], Ch[keep])
        for k in keys:
            loo.setdefault(k, []).append((float(h[k]), st))
        idx = np.random.default_rng(0).integers(0, len(keep), (2000, len(keep)))
        hb = headline(B[keep], Ch[keep], idx)
        lo_ci.append((st, {lam: float(np.percentile(hb[f"D({lam:g})"], 2.5)) for lam in LAMS}))
    L += ["## Leave-one-image-out ranges (descriptive; 15 subsets of 14 images)", "",
          "| quantity | all 15 | LOO min (image left out) | LOO max (image left out) |", "|---|---|---|---|"]
    for k in keys:
        v = sorted(loo[k])
        L.append(f"| {k} | {H[k]['value']:+.4f} | {v[0][0]:+.4f} ({v[0][1]}) | {v[-1][0]:+.4f} ({v[-1][1]}) |")
    n_pass = {lam: sum(x[1][lam] > 0 for x in lo_ci) for lam in LAMS}
    L += ["", f"Bootstrap lower bound of D on each 14-image subset (2000 draws, seed 0): D(0.25) lower bound > 0 in "
          f"{n_pass[0.25]} / 15 subsets, D(0.5) in {n_pass[0.5]} / 15. Range of the D(0.25) lower bound: "
          f"[{min(x[1][0.25] for x in lo_ci):+.4f}, {max(x[1][0.25] for x in lo_ci):+.4f}]. Descriptive only; the "
          "decision uses all 15 images.", ""]
    # per image
    L += ["## Per-image results (|s|-weighted, sigma* = 4)", "",
          "| image | i/b pairs | m pairs | sum |s| i/b | sum |s| m | recall base | recall chal | conf_long base | conf_long chal | any-m conf base | any-m conf chal | D(0.25) on this image |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cnt = {st: [0, 0] for st in stems}
    for r in rows:
        if r["kind"] == "pairhit" and r["method"] == BASE:
            cnt[r["stem"]][0 if r["type"] in ("i", "b") else 1] += 1
    per = []
    for j, st in enumerate(stems):
        h = headline(B[j:j + 1], Ch[j:j + 1])
        per.append(dict(stem=st, n_ib=cnt[st][0], n_m=cnt[st][1], w_ib=float(B[j, 1]), w_m=float(B[j, 3]),
                        **{k: float(v) for k, v in h.items()}))
        p = per[-1]
        L.append(f"| {st} | {p['n_ib']} | {p['n_m']} | {p['w_ib']:.2f} | {p['w_m']:.2f} | {p['base_rec']:.3f} | {p['chal_rec']:.3f} | "
                 f"{p['base_conf_long']:.3f} | {p['chal_conf_long']:.3f} | {p['base_conf']:.3f} | {p['chal_conf']:.3f} | {p['D(0.25)']:+.4f} |")
    # dev vs held-out
    dstems, dB, dCh = dev_sums(args.workers)
    Dv = summarize(dB, dCh)
    k84 = [i for i, s in enumerate(dstems) if s != "taiwei_cui_084"]
    Dv84 = summarize(dB[k84], dCh[k84])
    L += ["", "## Dev vs held-out (dev = v2 development set, used to design and select the methods: NOT unbiased)", "",
          "| quantity | dev, 10 images (not unbiased) | dev without 084 (not unbiased) | held-out, 15 images (unbiased) |",
          "|---|---|---|---|"]
    for k, lab in (("base_rec", f"{BASE} i+b recall"), ("chal_rec", f"{CHAL} i+b recall"),
                   ("base_conf_long", f"{BASE} conf_long"), ("chal_conf_long", f"{CHAL} conf_long"),
                   ("base_conf", f"{BASE} any-m conf"), ("chal_conf", f"{CHAL} any-m conf"),
                   ("d_rec", "delta_recall"), ("d_conf_long", "delta_confusion_long"), ("D(0.25)", "D(0.25)"), ("D(0.5)", "D(0.5)")):
        fm = s3 if k.startswith(("d_", "D(")) else f3
        L.append(f"| {lab} | {fm(Dv[k])} | {fm(Dv84[k])} | {fm(H[k])} |")
    L.append("")
    (args.root / "report_post.md").write_text("\n".join(L) + "\n")
    (args.root / "report_post.json").write_text(json.dumps(dict(consistent=ok, check=chk, heldout=H, loo=loo, loo_lower=lo_ci,
                                                                per_image=per, dev=Dv, dev_wo084=Dv84), indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
