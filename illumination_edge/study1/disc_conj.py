#!/usr/bin/env python3
"""Part D: signature-conjunction bound (DISCOVERY, NOT ADOPTION-ELIGIBLE; reviewer-judged; read-only).

    illumination_edge/run.sh study1/disc_conj.py   # -> outputs/study1/discovery/partD.md, partD.json (not committed)

Blind sub-deck items only, |s(4)| / pi weights, 95% image bootstrap (2000, seed 0), as Part B (phaseb.py).
Pre-listed rules (owner), each read as "suppress relaxation if true"; ORIENT = aligned, or aligned or curved (both reported):
  a  ORIENT
  b  ORIENT and visible occluder != yes
  c  ORIENT and darker side in direct sun = yes
  d  ORIENT and (visible occluder != yes or darker side in direct sun = yes)
Populations:
  lightness-like m, all blind                       (stratum = export angle <= 15 deg)
  lightness-like m, labels_v2 failures              [definition mine] primary status "should not relax" and relaxed by
                                                    the working default's weight rule (def_wrel_long = 1), i.e. the pairs
                                                    that count in labels_v2 confusion
  i controls, excluding labels_v2 indifferent i     (primary status != indifferent)
Cell = weighted share of the population for which the rule is true ("caught").
"""

import json
import sys

import s1common as S

import numpy as np

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))

OUT = S.OUT / "discovery"
ALIGNED = "aligned (along a structural direction)"
CURVED = "curved / irregular"
ORIENTS = {"aligned": (ALIGNED,), "aligned or curved": (ALIGNED, CURVED)}
RULES = {"a": "ORIENT",
         "b": "ORIENT and visible occluder ≠ yes",
         "c": "ORIENT and darker side in direct sun = yes",
         "d": "ORIENT and (visible occluder ≠ yes or darker side in direct sun = yes)"}


def rule(x, r, orients):
    o = x["v"]["orient"] in orients
    occ_not_yes = x["v"]["occluder"] != "yes"
    sun = x["v"]["dark_sun"] == "yes"
    return {"a": o, "b": o and occ_not_yes, "c": o and sun, "d": o and (occ_not_yes or sun)}[r]


def main():
    import phaseb as PB
    OUT.mkdir(parents=True, exist_ok=True)
    items, *_ = PB.load()
    blind = [x for x in items if not x["unblinded"]]
    pops = {"lightness-like m, all": [x for x in blind if x["type"] == "m" and x["stratum"] == "lightness"],
            "lightness-like m, labels_v2 failures": [x for x in blind if x["type"] == "m" and x["stratum"] == "lightness"
                                                     and x["st_primary"] == "should not relax" and x["def_wrel_long"] == 1],
            "i controls, excl. labels_v2 indifferent": [x for x in blind if x["type"] == "i" and x["st_primary"] != "indifferent"]}
    res = dict(label="discovery, not adoption-eligible (reviewer-judged)", n={k: len(v) for k, v in pops.items()},
               excluded_i_indifferent=sum(1 for x in blind if x["type"] == "i" and x["st_primary"] == "indifferent"), cells={})
    for on, orients in ORIENTS.items():
        for r in RULES:
            key = f"{r} ({on})"
            res["cells"][key] = {}
            for p, I in pops.items():
                M = PB.boot_mult([x["image"] for x in I], np.random.default_rng(PB.SEED))
                W = M * np.array([x["wt"] for x in I])[None]
                hit = np.array([rule(x, r, orients) for x in I], float)
                res["cells"][key][p] = dict(n_caught=int(hit.sum()), w_share=PB.ci((W * hit).sum(1) / W.sum(1)))
    (OUT / "partD.json").write_text(json.dumps(res, indent=1))
    f = lambda e: f"{e['n_caught']} · {e['w_share'][0]:.2f} [{e['w_share'][1]:.2f}, {e['w_share'][2]:.2f}]"
    L = ["# Part D: signature-conjunction bound (discovery, not adoption-eligible)", "",
         "Reviewer-judged, same reviewer as the labels; read-only; blind sub-deck items only; |s(4)| / π weights; 95% image "
         "bootstrap (2000, seed 0), as Part B. Code: `study1/disc_conj.py` (uncommitted). Each rule is read as "
         "\"suppress relaxation if true\"; a cell is the weighted share of the population for which the rule is true "
         "(count caught · weighted share [CI]).", "",
         "**i controls are matched to the cases** (same image and |d∥| bin), not a sample of i pairs, so their row is "
         "not a recall estimate. It shows only how often each rule would fire on shadows like the matched ones.", "",
         "**Populations:**",
         f"- lightness-like m, all blind: {res['n']['lightness-like m, all']};",
         f"- lightness-like m, labels_v2 failures: {res['n']['lightness-like m, labels_v2 failures']}. **[flag] Definition "
         "mine:** primary labels_v2 status \"should not relax\" and relaxed by the working default's weight rule "
         "(wrel_long = 1), i.e. the pairs counted in labels_v2 confusion;",
         f"- i controls, excluding labels_v2 indifferent i pairs: {res['n']['i controls, excl. labels_v2 indifferent']} "
         f"({res['excluded_i_indifferent']} excluded, all thin shadows).", "",
         "Visible occluder ≠ yes includes no, unsure, \"n/a (outline of an object or material region)\" and blank.", ""]
    for on in ORIENTS:
        L += [f"## ORIENT = {on}", "", "| rule | " + " | ".join(pops) + " |", "|---|" + "---|" * len(pops)]
        for r, txt in RULES.items():
            e = res["cells"][f"{r} ({on})"]
            L.append(f"| {r}. {txt.replace('ORIENT', on)} | " + " | ".join(f(e[p]) for p in pops) + " |")
        L.append("")
    (OUT / "partD.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
