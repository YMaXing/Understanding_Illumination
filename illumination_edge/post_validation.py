#!/usr/bin/env python3
"""EXPLORATORY, POST-VALIDATION analysis of the 15 held-out images (VALIDATION_PROTOCOL.md is USED; nothing here can
change its outcome or any frozen variant).

    illumination_edge/run.sh post_validation.py attribute     # -> walkthrough/post_validation/attribution.md
    illumination_edge/run.sh post_validation.py fresh-power   # -> walkthrough/post_validation/fresh_power.md (FRESH_PROTOCOL.md §6)

attribute: candidate 1's changes vs frozen step - material split by component, from the validation run's own masks
(outputs/validation/heldout/det; no detector is re-run):
  B  baseline     step - material mask, soft map 2 / 1
  H  H29 alone    candidate-1 mask (H29 material edges), soft map 2 / 1
  S  soft alone   step - material mask, soft map 1 / 1
  C  candidate 1  candidate-1 mask, soft map 1 / 1
Soft maps via candidates_v2.w_illum (the frozen runner's function). Scoring as validation.py (weight form primary).
Interaction = C - H - S + B. Contributions are |s(4)|-weighted shares of all i+b (recall) or all m pairs
(confusion_long), by the frozen walkthrough class (desc_heldout.json: P-* for frozen confusions, R-* for frozen misses),
by thin / non-thin and per image.
fresh-power: FRESH_PROTOCOL.md §6 (see there).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import common as C
import validation as V

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "post_validation"
DET = C.OUT / "validation" / "heldout" / "det"
ARMS = ("B", "H", "S", "C")
NAMES = dict(B="baseline", H="H29 alone", S="soft 1/1 alone", C="candidate 1")


def _one(job):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import major_edges as MJ
    import pairs_score as PS
    stem, pairs, recs = job
    il0 = np.load(DET / "baseline" / f"{stem}.npz")["illum"].astype(bool)
    il1 = np.load(DET / "candidate1" / f"{stem}.npz")["illum"].astype(bool)
    w1_saved = np.load(DET / "candidate1" / f"{stem}.npz")["w_illum"].astype(np.float32)
    arms = dict(B=(il0, CV.w_illum(il0, 2, 1)), H=(il1, CV.w_illum(il1, 2, 1)), S=(il0, CV.w_illum(il0, 1, 1)), C=(il1, CV.w_illum(il1, 1, 1)))
    assert np.array_equal(arms["C"][1], w1_saved)
    out = {}
    for k, (il, wi) in arms.items():
        lg = MJ.long_only(il, V.LONG)
        _, (ir, ic) = distance_transform_edt(~il, return_indices=True)
        nl = lg[ir, ic]
        cell = {}
        for q in pairs:
            zr, zc, _, _ = V.band(q, il.shape, recs[str(q["t"])]["edge_pos"])
            rel = wi[zr, zc] < 0.5
            cell[str(q["t"])] = dict(hit=bool(PS.near_segment(q, il)), hit_long=bool(PS.near_segment(q, lg)),
                                     wrel=bool(rel.any()), wrel_long=bool((rel & nl[zr, zc]).any()))
        out[k] = cell
    return stem, out


def load():
    cfg = V.config("heldout")
    D = json.loads(Path(cfg["desc"]).read_text())["recs"]
    return cfg, D, {str(r["t"]): r for r in D}


def cmd_attribute(a):
    import walkthrough as W
    DOC.mkdir(parents=True, exist_ok=True)
    cfg, D, recs = load()
    jobs = [(s, [q for q in cfg["pairs"] if q["image"] == s], recs) for s in cfg["stems"]]
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, jobs))
    cells = {k: {t: c for _, o in res for t, c in o[k].items()} for k in ARMS}
    stems = cfg["stems"]
    R = [dict(t=str(r["t"]), image=r["image"], type=r["type"], w4=float(r["w4"])) for r in D]
    IB = [r for r in D if r["type"] != "m"]
    M = [r for r in D if r["type"] == "m"]
    wib, wm = sum(r["w4"] for r in IB), sum(r["w4"] for r in M)
    d = lambda X, k, f, tot: sum(r["w4"] * (int(cells[k][str(r["t"])][f]) - int(cells["B"][str(r["t"])][f])) for r in X) / tot
    L = ["# Candidate 1 on the 15: attribution by component and class", "",
         "**EXPLORATORY, POST-VALIDATION.** The validation (VALIDATION_PROTOCOL.md) is USED: (a) not adopted. Nothing here "
         "changes that outcome or any frozen variant. Definitions: `post_validation.py` docstring.", "",
         "## Components (weight form unless stated; Δ vs baseline)", "",
         "| arm | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI] | centre Δrecall / Δconf_long |", "|---|---|---|---|---|---|"]
    S = {k: V.scores(R, cells, stems, "B", k) for k in ("H", "S", "C")}
    for k in ("H", "S", "C"):
        w, c = S[k]["weight"], S[k]["centre"]
        L.append(f"| {NAMES[k]} | {w['drec'][0]:+.4f} [{w['drec'][1]:+.4f}, {w['drec'][2]:+.4f}] | {w['dconf'][0]:+.4f} [{w['dconf'][1]:+.4f}, {w['dconf'][2]:+.4f}] | "
                 f"{w['D0.25'][0]:+.4f} [{w['D0.25'][1]:+.4f}, {w['D0.25'][2]:+.4f}]; {w['D0.25'][3]:+.4f} to {w['D0.25'][4]:+.4f} | "
                 f"{w['D0.5'][0]:+.4f} [{w['D0.5'][1]:+.4f}, {w['D0.5'][2]:+.4f}] | {c['drec'][0]:+.4f} / {c['dconf'][0]:+.4f} |")
    ir = d(IB, "C", "wrel", wib) - d(IB, "H", "wrel", wib) - d(IB, "S", "wrel", wib)
    ic = d(M, "C", "wrel_long", wm) - d(M, "H", "wrel_long", wm) - d(M, "S", "wrel_long", wm)
    L += ["", f"Interaction (C − H − S + B): recall {ir:+.4f}, conf_long {ic:+.4f}.", "",
          "## Confusion_long change by frozen class (weight form; share of all m |s|; negative = fewer confusions)", "",
          "| class (frozen walkthrough) | m pairs | H29 alone | soft alone | candidate 1 | pairs no longer / newly confused (C) |", "|---|---|---|---|---|---|"]
    groups = {}
    for r in M:
        groups.setdefault(r["class"] if r.get("failure") == "precision" else "not a frozen confusion", []).append(r)
    for g, X in sorted(groups.items(), key=lambda kv: d(kv[1], "C", "wrel_long", wm)):
        gone = sum(cells["B"][str(r["t"])]["wrel_long"] and not cells["C"][str(r["t"])]["wrel_long"] for r in X)
        new = sum(cells["C"][str(r["t"])]["wrel_long"] and not cells["B"][str(r["t"])]["wrel_long"] for r in X)
        L.append(f"| {g} | {len(X)} | {d(X, 'H', 'wrel_long', wm):+.4f} | {d(X, 'S', 'wrel_long', wm):+.4f} | {d(X, 'C', 'wrel_long', wm):+.4f} | {gone} / {new} |")
    L += ["", "## Recall change (weight form; share of all i+b |s|)", "",
          "| group | i+b pairs | H29 alone | soft alone | candidate 1 | pairs lost / gained (C) |", "|---|---|---|---|---|---|"]
    rg = {}
    for r in IB:
        key = ("thin" if W.thin_of(r) else "non-thin") + f", {r['type']}" + (f", frozen miss {r['class']}" if r.get("failure") == "recall" else "")
        rg.setdefault(key, []).append(r)
    for g, X in sorted(rg.items(), key=lambda kv: d(kv[1], "C", "wrel", wib)):
        lost = sum(cells["B"][str(r["t"])]["wrel"] and not cells["C"][str(r["t"])]["wrel"] for r in X)
        gain = sum(cells["C"][str(r["t"])]["wrel"] and not cells["B"][str(r["t"])]["wrel"] for r in X)
        if lost or gain or abs(d(X, "H", "wrel", wib)) + abs(d(X, "S", "wrel", wib)) > 0:
            L.append(f"| {g} | {len(X)} | {d(X, 'H', 'wrel', wib):+.4f} | {d(X, 'S', 'wrel', wib):+.4f} | {d(X, 'C', 'wrel', wib):+.4f} | {lost} / {gain} |")
    L += ["", "(Groups with no change under any arm are omitted.)", "",
          "## Per image (weight form; Δ vs baseline as a share of the pooled totals, so rows add up to the pooled Δ)", "",
          "| image | Δrecall: H / S / C | Δconf_long: H / S / C | D(0.25) contribution (C) |", "|---|---|---|---|"]
    for s in stems:
        Xi, Xm = [r for r in IB if r["image"] == s], [r for r in M if r["image"] == s]
        rr_ = [d(Xi, k, "wrel", wib) for k in ("H", "S", "C")]
        cc_ = [d(Xm, k, "wrel_long", wm) for k in ("H", "S", "C")]
        L.append(f"| {s} | " + " / ".join(f"{x:+.4f}" for x in rr_) + " | " + " / ".join(f"{x:+.4f}" for x in cc_) + f" | {rr_[2] - 0.25 * cc_[2]:+.4f} |")
    rd = DOC / "attribution.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "attribution.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_fresh_power(a):
    """FRESH_PROTOCOL.md §6. Per-image held-out ratio components (weight form, candidate 1 vs baseline) from the
    validation cells. Fresh images are simulated by resampling the 15 held-out images (they carry the held-out effect,
    D(0.25) ~ +0.004; held-out is not the selection set). For n fresh images: pooled = the 15 actual + n simulated;
    fresh-only = the n simulated. Each simulated dataset gets the protocol's image bootstrap (2000 draws, seed 0);
    power = share of 2000 simulated datasets (seed 1) whose D(0.25) CI lower bound is > 0."""
    DOC.mkdir(parents=True, exist_ok=True)
    z = json.loads((C.OUT / "validation" / "heldout" / "cells.json").read_text())
    cells, R, stems = z["cells"], z["R"], z["stems"]
    A = {v: (V.ratio_arrays(R, cells, stems, v, "rec", "wrel"), V.ratio_arrays(R, cells, stems, v, "conf", "wrel_long")) for v in ("baseline", "candidate1")}
    X = np.concatenate([A["candidate1"][0], A["baseline"][0][:, :1], A["candidate1"][1], A["baseline"][1][:, :1]], 1)   # rec1n, recd, rec0n, conf1n, confd, conf0n

    def lower(rows, idx):
        S_ = rows[idx].sum(1)                                 # (NBOOT, 6)
        dr = (S_[:, 0] - S_[:, 2]) / np.maximum(S_[:, 1], 1e-12)
        dc = (S_[:, 3] - S_[:, 5]) / np.maximum(S_[:, 4], 1e-12)
        return np.percentile(dr - 0.25 * dc, 2.5), np.percentile(dr - 0.5 * dc, 2.5)

    def point(rows, lam):
        S_ = rows.sum(0)
        return (S_[0] - S_[2]) / S_[1] - lam * (S_[3] - S_[5]) / S_[4]

    rng = np.random.default_rng(1)
    ns = [15, 30, 45, 60, 90, 120, 180, 240]
    L = ["# Power for the fresh random set (FRESH_PROTOCOL.md §6)", "",
         "**EXPLORATORY, POST-VALIDATION.** Effect size and per-image variability from the 15 held-out images "
         "(re-use validation), not from dev (the selection set). Definitions: `post_validation.py` fresh-power.", "",
         f"Held-out point D(0.25) = {point(X, 0.25):+.4f}, D(0.5) = {point(X, 0.5):+.4f}.", "",
         "| fresh images n | pooled (15 + n): P(D(0.25) lower > 0) | fresh only: P(D(0.25) lower > 0) | pooled: P(D(0.5) lower > 0) | fresh only: P(D(0.5) lower > 0) |",
         "|---|---|---|---|---|"]
    out = {}
    for n in ns:
        idx_p = np.random.default_rng(0).integers(0, 15 + n, (V.NBOOT, 15 + n))
        idx_f = np.random.default_rng(0).integers(0, n, (V.NBOOT, n))
        hits = {k: 0 for k in ("p25", "f25", "p5", "f5")}
        for _ in range(2000):
            sim = X[rng.integers(0, 15, n)]
            pooled = np.concatenate([X, sim])
            p25, p5 = lower(pooled, idx_p)
            f25, f5 = lower(sim, idx_f)
            hits["p25"] += p25 > 0
            hits["f25"] += f25 > 0
            hits["p5"] += p5 > 0
            hits["f5"] += f5 > 0
        out[n] = {k: v / 2000 for k, v in hits.items()}
        L.append(f"| {n} | {out[n]['p25']:.3f} | {out[n]['f25']:.3f} | {out[n]['p5']:.3f} | {out[n]['f5']:.3f} |")
        print(L[-1], flush=True)
    L += ["", "Caveats: the simulated fresh images are resamples of the 15 (same image population assumed, effect taken as "
          "the held-out point estimate, which is itself uncertain: its CI spans −0.006 to +0.018). The pooled analysis "
          "re-uses the 15, whose result is known."]
    (DOC / "fresh_power.json").write_text(json.dumps(out, indent=1))
    (DOC / "fresh_power.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["attribute", "fresh-power"])
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"attribute": cmd_attribute, "fresh-power": cmd_fresh_power}[a.cmd](a)


if __name__ == "__main__":
    main()
