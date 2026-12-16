#!/usr/bin/env python3
"""Stage 4 region-map pre-check (METRICS.md "Reflection / gloss sizing", addendum "Stage 4 region-map pre-check";
ANALYSIS ONLY). For the Stage 0 region bundles (frozen, cand, candlink): the share of eligible d_R and m pairs whose
patches share a region group in the material term's inputs, by pair group, with image-bootstrap CIs.

    training/grade.sh tools/reflection_region_precheck.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reflection_sizing as RS  # noqa: E402
import reflection_followups as FU  # noqa: E402

CM, PE = RS.CM, RS.PE
ARMS = {"frozen": "a_cfg3.g_none.r_frozen", "cand": "a_cfg3.g_none.r_cand", "candlink": "a_cfg3.g_none.r_candlink"}
ARM_NAME = {"frozen": "frozen (configuration 3)", "cand": "α rule + depth bounds", "candlink": "+ tier-2 linking"}
OUTP = RS.OUT / "region_precheck"
CATS = ("same", "different", "none")
KN = {"d_R": "d", "m": "m"}


def main():
    OUTP.mkdir(parents=True, exist_ok=True)
    st = CM.split_table()
    P = [p for p in RS.load_pairs() if p["kind"] in ("d_R", "m") and p["el0.30"]]
    stems = sorted({p["image"] for p in RS.load_pairs()})
    br = CM.bundle_reader()
    maps, missing = {}, []
    for a, bid in ARMS.items():
        for s in stems:
            b = br.read_bundle(PE.SHARED / "bundles" / bid, s)
            r = b.get("region")
            if b.get("group_ids") is None or r is None or any(f"mask/{k}" not in r for k in ("band", "sky", "saturated", "small")):
                missing.append((a, s))
                continue
            el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
            maps[(a, s)] = (b["group_ids"].astype(np.int64), el)
    if missing:
        (OUTP / "missing.json").write_text(json.dumps(missing))
        raise SystemExit(f"STOP: {len(missing)} bundles lack group_ids or the region masks the material term uses: {missing[:5]}")
    rows = []
    for p in P:
        for a in ARMS:
            g, el = maps[(a, p["image"])]
            ga, gb = FU.patch_group(g, el, p["A"]), FU.patch_group(g, el, p["B"])
            p[f"cat_{a}"] = "none" if (ga is None or gb is None) else ("same" if ga == gb else "different")
        rows.append([p["image"], p["id"], KN[p["kind"]], p["split"], p["group"], int(p["glossy"]), int(p["fail0.30"])] + [p[f"cat_{a}"] for a in ARMS])
    with open(OUTP / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "pair_id", "type", "split", "group", "glossy", "fail_0.30"] + [f"group_{a}" for a in ARMS])
        w.writerows(rows)
    PG = {"glossy images": lambda p: p["glossy"], "non-glossy of the 42": lambda p: not p["glossy"] and p["group"] == "the42",
          "the 38": lambda p: p["group"] == "the38"}
    scopes = {"train + val (descriptive)": stems, "val": [s for s in stems if st[s]["split"] == "val"]}
    J, L = {}, ["# Stage 4 region-map pre-check (analysis only; configuration 3's eligible pairs at τ*)", "",
                "Shares in % [95% image-bootstrap CI, 10,000, seed 0]. d: \"different\" = split; m: \"same\" = merged across a real "
                "material edge. † fewer than 5 images.", ""]
    for sc, ims in scopes.items():
        cols = {}
        for gname, pr in PG.items():
            for k in ("d_R", "m"):
                cols[f"{gname}|{k}|n"] = lambda p, pr=pr, k=k: float(pr(p) and p["kind"] == k)
                for a in ARMS:
                    for c in CATS:
                        cols[f"{gname}|{k}|{a}|{c}"] = lambda p, pr=pr, k=k, a=a, c=c: float(pr(p) and p["kind"] == k and p[f"cat_{a}"] == c)
        Bt = FU.Boot(P, ims, cols)
        sh = lambda g, k, a, c: (lambda G: 100 * RS.div(G(f"{g}|{k}|{a}|{c}"), G(f"{g}|{k}|n")))
        res = {}
        L += [f"## {sc}", "", "| pairs | images of | images | n pairs | arm | same group | different groups | a patch with no group |", "|---|---|---|---|---|---|---|---|"]
        for k in ("d_R", "m"):
            for g in PG:
                ni, n = Bt.nimg(f"{g}|{k}|n"), int(Bt.S[Bt.ix[f"{g}|{k}|n"]])
                for a in ARMS:
                    v = {c: Bt.stat(sh(g, k, a, c)) for c in CATS}
                    res[f"{g}|{k}|{a}"] = dict(n_images=ni, n_pairs=n, **v)
                    L.append(f"| {KN[k]} | {g} | {ni}{' †' if ni < 5 else ''} | {n} | {ARM_NAME[a]} | " + " | ".join(FU.fmt(v[c]) for c in CATS) + " |")
        L += ["", "Paired differences (points):", "", "| pairs | images of | share | cand − frozen | candlink − frozen | candlink − cand |", "|---|---|---|---|---|---|"]
        for k, c in (("d_R", "different"), ("d_R", "same"), ("m", "same")):
            for g in PG:
                d = {f"{x} − {y}": Bt.stat(lambda G, x=x, y=y: sh(g, k, x, c)(G) - sh(g, k, y, c)(G))
                     for x, y in (("cand", "frozen"), ("candlink", "frozen"), ("candlink", "cand"))}
                res[f"diff|{g}|{k}|{c}"] = d
                L.append(f"| {KN[k]} | {g} | {c} | " + " | ".join(FU.fmt(v, 1, True) for v in d.values()) + " |")
        gap = lambda a: (lambda G: sh("glossy images", "d_R", a, "different")(G) - sh("non-glossy of the 42", "d_R", a, "different")(G))
        gp = {a: Bt.stat(gap(a)) for a in ARMS}
        ch = {a: Bt.stat(lambda G, a=a: gap(a)(G) - gap("frozen")(G)) for a in ("cand", "candlink")}
        closes = bool(gp["candlink"]["ci"][0] is not None and gp["candlink"]["ci"][0] <= 0 <= gp["candlink"]["ci"][1]
                      and ch["candlink"]["ci"][1] is not None and ch["candlink"]["ci"][1] < 0)
        res["gap"], res["gap_change"], res["linking_closes_gap"] = gp, ch, closes
        L += ["", "Glossy gap in d splitting (glossy − non-glossy of the 42, points):", "",
              "| arm | gap | change from frozen |", "|---|---|---|"]
        for a in ARMS:
            L.append(f"| {ARM_NAME[a]} | {FU.fmt(gp[a], 1, True)} | {FU.fmt(ch[a], 1, True) if a in ch else '–'} |")
        L += ["", f"**Linking closes the glossy gap (registered rule): {'yes' if closes else 'no'}.**", ""]
        J[sc] = res
    (OUTP / "precheck.json").write_text(json.dumps(J, indent=1, default=float))
    (OUTP / "precheck.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
