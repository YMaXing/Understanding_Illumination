#!/usr/bin/env python3
"""Power for the glossy test's primary comparison (owner, 2026-11-15): SM + H35-SB vs SM, pass/fail weight-form D(0.25) on
the main-set pairs (all pair types; strata excluded) of the test images; adopt if the 95 % image-bootstrap lower bound
> 0. Development data: the 12 glossy dev images (frozen labels; cells from glossy_eval / glossy_h35var, reproduced by
the frozen runner glossy_h35sb.py verify).

    illumination_edge/run.sh glossy_power.py [--sims 2000]   # -> walkthrough/study2/h35sb_power.md

Shift method (DECISIONS.md 2026-11-12): a simulated test set draws N images with replacement from the 12 dev images
(seed 1) and, per design, takes each drawn image's main-set pairs; its D(0.25) is bootstrapped over images (2000 draws,
seed 0). Every bootstrap value (and the point) is shifted by delta = mean simulated point D - target, so the
simulated sets centre on the target effect while keeping the dev spread; power = share of sets whose shifted 2.5 %
percentile is > 0.
Targets: (a) H35-SB's dev effect halved; (b) H35-SB's dev effect without baskar_akilan_030 (both from the 12-image pool, per
measure: thinned 30 px, and all pairs).
Designs: dev density (all of an image's main-set pairs; thinned primary, all pairs secondary) and 15 i + 15 m per image
(b in proportion to i: round(15 n_b / n_i)), drawn without replacement from the image's thinned main-set pairs (all of
a type when fewer).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C
import walkthrough as W

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "study2"


def load():
    import glossy_eval as GE
    GE.verify_frozen()
    E = json.loads((GE.OUT / "data.json").read_text())["cells"]
    X = json.loads((C.OUT / "glossy_h35var" / "data.json").read_text())["cells"]
    ca, cr = X["SM + H35-SB surface bound"], E["SM"]
    D = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"]}
    cfg = W.set_config("glossy")
    S = set().union(*({str(r["t"]) for r in json.loads((GE.STRATA / f"{n}.json").read_text())["pairs"]} for n in ("glass_over_backing", "glass_side", "bare_metal")))
    kept = {str(t) for t in json.loads((GE.STRATA / "thinning_kept.json").read_text())["30"]}
    main = [str(q["t"]) for q in cfg["pairs"] if str(q["t"]) not in S]
    rows = {}
    for t in main:
        r = D[t]
        w = r["w4"]
        if r["type"] == "m":
            v = [0, 0, 0, w * ca[t]["wrel_long"], w, w * cr[t]["wrel_long"]]
        else:
            v = [w * ca[t]["wrel"], w, w * cr[t]["wrel"], 0, 0, 0]
        rows[t] = (r["image"], r["type"], np.array(v, float), t in kept)
    return cfg["stems"], rows


def dval(S_, lam=0.25):
    dr = (S_[..., 0] - S_[..., 2]) / np.maximum(S_[..., 1], 1e-12)
    dc = (S_[..., 3] - S_[..., 5]) / np.maximum(S_[..., 4], 1e-12)
    return dr - lam * dc


def per_image(stems, rows, thinned):
    out = {}
    for s in stems:
        g = defaultdict(list)
        for t, (img, ty, v, k) in rows.items():
            if img == s and (k or not thinned):
                g[ty].append(v)
        out[s] = {ty: np.array(g[ty]).reshape(-1, 6) for ty in "imb"}
    return out


def pool_effect(per, stems):
    T = sum(np.concatenate([per[s][ty] for ty in "imb"]).sum(0) for s in stems)
    return float(dval(T))


def simulate(per, stems, n, design, target, sims, rng_seed=1):
    rng = np.random.default_rng(rng_seed)
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    los, pts = [], []
    for _ in range(sims):
        rows_ = []
        for j in rng.integers(0, len(stems), n):
            im = per[stems[j]]
            if design == "dev":
                X = np.concatenate([im[ty] for ty in "imb"])
            else:
                ni, nm, nb = len(im["i"]), len(im["m"]), len(im["b"])
                kb = int(round(15 * nb / max(ni, 1)))
                parts = [im[g][rng.choice(nn, min(kk, nn), replace=False)] for g, kk, nn in (("i", 15, ni), ("m", 15, nm), ("b", kb, nb)) if nn]
                X = np.concatenate(parts) if parts else np.zeros((0, 6))
            rows_.append(X.sum(0))
        A = np.array(rows_)
        pts.append(dval(A.sum(0)))
        los.append(np.percentile(dval(A[idx].sum(1)), 2.5))
    pts, los = np.array(pts), np.array(los)
    delta = pts.mean() - target
    return float(np.mean(los - delta > 0)), float(pts.mean()), float(delta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args()
    stems, rows = load()
    per_t, per_a = per_image(stems, rows, True), per_image(stems, rows, False)
    no30 = [s for s in stems if s != "baskar_akilan_030"]
    eff = {"thinned": (pool_effect(per_t, stems), pool_effect(per_t, no30)), "all pairs": (pool_effect(per_a, stems), pool_effect(per_a, no30))}
    L = ["# Glossy test: power for the primary (SM + H35-SB vs SM, weight-form D(0.25) on main-set pairs; adopt if the 95 % lower bound > 0)", "",
         "Development data (12 glossy dev images, frozen labels). Method: `glossy_power.py` docstring (shift method; "
         f"{a.sims} simulated sets, seed 1; inner image bootstrap 2000, seed 0).", "",
         "| measure | dev effect (12 images) | without baskar_akilan_030 | halved dev effect |", "|---|---|---|---|"]
    for k, (e, e30) in eff.items():
        L.append(f"| {k} | {e:+.4f} | {e30:+.4f} | {e / 2:+.4f} |")
    L += ["", "| design | target effect | N = 20 | N = 30 | N = 40 |", "|---|---|---|---|---|"]
    for dname, per, meas, design in (("dev density, thinned (primary)", per_t, "thinned", "dev"), ("dev density, all pairs (secondary)", per_a, "all pairs", "dev"),
                                     ("15 i + 15 m per image (from the thinned pool)", per_t, "thinned", "15+15")):
        e, e30 = eff[meas]
        for tname, target in ((f"halved dev effect ({e / 2:+.4f})", e / 2), (f"without 030 ({e30:+.4f})", e30)):
            cells = []
            for n in (20, 30, 40):
                p, mpt, dl = simulate(per, stems, n, design, target, a.sims)
                cells.append(f"{p:.3f}")
                print(dname, tname, n, round(p, 3), "sim mean", round(mpt, 4), "shift", round(dl, 4), flush=True)
            L.append(f"| {dname} | {tname} | " + " | ".join(cells) + " |")
    L += ["", "Mean pairs per image (main set): thinned " + f"{np.mean([sum(len(per_t[s][ty]) for ty in 'imb') for s in stems]):.0f}, all "
          f"{np.mean([sum(len(per_a[s][ty]) for ty in 'imb') for s in stems]):.0f}; 15 + 15 design about "
          f"{np.mean([min(15, len(per_t[s]['i'])) + min(15, len(per_t[s]['m'])) + min(len(per_t[s]['b']), int(round(15 * len(per_t[s]['b']) / max(len(per_t[s]['i']), 1)))) for s in stems]):.0f}."]
    rd = DOC / "h35sb_power.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "h35sb_power.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
