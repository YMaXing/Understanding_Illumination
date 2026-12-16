"""Stairs follow-up, items 2 and 3 (edge_pipeline env; reads the existing outputs only):

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Item 2: the stair shadow pairs whose call differs between (b) and (a), with ||Δ log R|| (E), and whether each lies on the
handrail's cast shadow (a visual classification of the 20 stair shadow pairs, from 4× crops of the input: see HANDRAIL);
the lit − shaded R gap on the input-reference tread masks for (a), (b), (c).
Item 3: arm d as stored against d with grouping (b) (stairs023_solve_d.py): the 8 handrail-shadow pairs d newly fails
against configuration 3, D1–D3, every eligible pair, the R gap on the reference masks, and crops of d's R and L on the
handrail shadow (stored against (b), one shared tone scale per quantity).
Writes OUT/followup/.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402

OUTF = SC.OUT / "followup"
# Visual classification (4x crops of the input, 2026-12-13): the handrail casts (i) a sawtooth band across the treads and
# risers at the far left (S11-S20) and (ii) sharp dark blocks on the risers right beside the visible rail (S2-S5).
# S1 and S6-S10 straddle the building's own diagonal shadow edge.
HANDRAIL = {"t=1794283515270": "rail blocks on risers", "t=1794283520415": "rail blocks on risers",
            "t=1794283534928": "rail blocks on risers", "t=1794283543218": "rail blocks on risers",
            **{t: "sawtooth band" for t in ("t=1794283800994", "t=1794283809638", "t=1794283825334", "t=1794283828801",
                                            "t=1794283841251", "t=1794283845261", "t=1794283854311", "t=1794283858565",
                                            "t=1794283866218", "t=1794283879398")}}
D_NEW = ("t=1794283800994", "t=1794283809638", "t=1794283841251", "t=1794283845261", "t=1794283854311", "t=1794283858565",
         "t=1794283866218", "t=1794283879398")
HR_CROP = (slice(695, 831), slice(0, 136))          # the sawtooth handrail shadow (rows y 695-830, columns x 0-135)


def tone(x, ref):
    v = np.clip(x / np.percentile(ref, 99), 0, 1) ** (1 / 2.2)
    return np.ascontiguousarray((v * 255).astype(np.uint8)[..., ::-1])


def main():
    SC.split_guard()
    OUTF.mkdir(parents=True, exist_ok=True)
    G = json.loads((SC.OUT / "work" / "grades.json").read_text())["solves"]
    res = json.loads((SC.OUT / "results.json").read_text())
    tag = {m["t"]: m["tag"] for m in res["marks"]}
    stair_i = res["shadow_pairs_on_stairs"]
    call = lambda g: "pass" if g["passed"] else ("fail" if g["fail"] else "not scored")
    ref = np.load(SC.OUT / "step4_masks_input_reference.npz")
    litI, shdI = ref["lit_tread_input"], ref["shaded_tread_input"]
    sol = {"stored_cfg3": SC.RUNS["cfg3"], "a": SC.OUT / "solves" / "a" / f"{SC.STEM}_optimum.npz",
           "b": SC.OUT / "solves" / "b" / f"{SC.STEM}_optimum.npz", "c": SC.OUT / "solves" / "c" / f"{SC.STEM}_optimum.npz",
           "stored_d": SC.RUNS["d"], "d_b": SC.OUT / "solves" / "d_b" / SC.STEM / f"{SC.STEM}_optimum.npz"}
    lr = {k: np.load(p)["log_R"].astype(np.float64) for k, p in sol.items()}
    gap = {k: dict(lit=np.median(v[litI], 0).tolist(), shaded=np.median(v[shdI], 0).tolist(),
                   lit_minus_shaded=(np.median(v[litI], 0) - np.median(v[shdI], 0)).tolist()) for k, v in lr.items()}
    gk = dict(stored_cfg3="stored_cfg3", a="cf_a", b="cf_b", c="cf_c", stored_d="stored_d", d_b="cf_d_b")

    # ---- item 2
    rows2 = []
    for t in stair_i:
        ga, gb, gc = G["cf_a"]["pairs"][t], G["cf_b"]["pairs"][t], G["cf_c"]["pairs"][t]
        rows2.append(dict(mark=tag[t], pair_id=t, handrail_shadow=HANDRAIL.get(t, "no (building shadow)"),
                          E_a=ga["E"], call_a=call(ga), E_b=gb["E"], call_b=call(gb), E_c=gc["E"], call_c=call(gc),
                          tol=ga["tolE"], flips_b_vs_a=call(ga) != call(gb)))
    with open(OUTF / "item2_stair_shadow_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0]))
        w.writeheader()
        w.writerows(rows2)

    # ---- item 3
    def pairrow(t):
        out = dict(mark=tag.get(t, ""), pair_id=t, handrail_shadow=HANDRAIL.get(t, ""))
        for k in ("stored_cfg3", "cf_b", "stored_d", "cf_d_b"):
            g = G[k]["pairs"][t]
            out[f"E_{k}"], out[f"call_{k}"] = g["E"], call(g)
        out["tol"] = G["stored_d"]["pairs"][t]["tolE"]
        return out
    rows3 = [pairrow(t) for t in D_NEW]
    dist = [pairrow(t) for t in SC.DISTANT]
    for r, t in zip(dist, SC.DISTANT):
        r["mark"] = tag[t]
    changed = []
    counts = {}
    for k in ("stored_d", "cf_d_b"):
        P = G[k]["pairs"]
        counts[k] = {ty: dict(eligible=sum(1 for x in P.values() if x["eligible"] and x["kind"] == ty),
                              passed=sum(1 for x in P.values() if x["passed"] and x["kind"] == ty)) for ty in ("i", "m", "s_random", "d_R")}
        counts[k]["all"] = dict(eligible=sum(1 for x in P.values() if x["eligible"]), passed=sum(1 for x in P.values() if x["passed"]))
    for t, x in G["stored_d"]["pairs"].items():
        y = G["cf_d_b"]["pairs"][t]
        if x["eligible"] and call(x) != call(y):
            changed.append(dict(pair_id=t, mark=tag.get(t, ""), type=x["kind"], stair_shadow_pair=t in stair_i, handrail_shadow=HANDRAIL.get(t, ""),
                                E_d=x["E"], E_d_b=y["E"], tol=x["tolE"], d=call(x), d_b=call(y)))
    with open(OUTF / "item3_d_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows3[0]))
        w.writeheader()
        w.writerows(rows3 + dist)
    with open(OUTF / "item3_d_changed_calls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(changed[0]) if changed else ["pair_id"])
        w.writeheader()
        w.writerows(changed)

    # crops: d's R and L on the handrail shadow, stored against (b); one tone scale per quantity (from stored d)
    zd, zb = np.load(sol["stored_d"]), np.load(sol["d_b"])
    I = cv2.imread(str(SC.WORK / "images" / f"{SC.STEM}.tif"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
    marks = [m for m in res["marks"] if m["t"] in HANDRAIL and HANDRAIL[m["t"]] == "sawtooth band"]

    def panel(img, title):
        o = img[HR_CROP].copy()
        o = cv2.resize(o, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        y0, x0 = HR_CROP[0].start, HR_CROP[1].start
        for m in marks:
            col = (0, 0, 255) if m["t"] in D_NEW else (0, 200, 255)
            for (x, y, r) in (m["A"], m["B"]):
                cv2.rectangle(o, (4 * (x - x0 - r), 4 * (y - y0 - r)), (4 * (x - x0 + r + 1), 4 * (y - y0 + r + 1)), col, 1)
            cv2.putText(o, m["tag"], (4 * (m["A"][0] - x0) + 6, 4 * (m["A"][1] - y0) - 6), 0, 0.45, col, 1)
        cv2.putText(o, title, (6, 18), 0, 0.55, (255, 255, 255), 2)
        cv2.putText(o, title, (6, 18), 0, 0.55, (0, 0, 0), 1)
        return o
    Rd, Rb = np.exp(zd["log_R"].astype(np.float64)), np.exp(zb["log_R"].astype(np.float64))
    Ld, Lb = np.exp(zd["log_L"].astype(np.float64)), np.exp(zb["log_L"].astype(np.float64))
    pin = panel(tone(I, I), "input")
    sheet = np.vstack([np.hstack([pin, panel(tone(Rd, Rd), "d R (stored)"), panel(tone(Rb, Rd), "d R (b)")]),
                       np.hstack([pin, panel(tone(Ld, Ld), "d L (stored)"), panel(tone(Lb, Ld), "d L (b)")])])
    cv2.imwrite(str(OUTF / "item3_handrail_shadow_d_R_L.png"), sheet)
    for nm, img in (("R_stored", tone(Rd, Rd)), ("R_b", tone(Rb, Rd)), ("L_stored", tone(Ld, Ld)), ("L_b", tone(Lb, Ld))):
        cv2.imwrite(str(OUTF / f"item3_d_{nm}_handrail_fullres.png"), img[HR_CROP])

    out = dict(item2=dict(rows=rows2, flips_b_vs_a=[r for r in rows2 if r["flips_b_vs_a"]],
                          reference_gap={k: gap[k] for k in ("a", "b", "c")}),
               item3=dict(new_d_fails=rows3, distant=dist, counts=counts, changed=changed,
                          reference_gap={k: gap[k] for k in ("stored_d", "d_b")},
                          d_b_record={k: json.loads((sol["d_b"].parent / f"{SC.STEM}_optimum.json").read_text())[k]
                                      for k in ("it", "P_over_N", "gap_rel", "arm")}))
    (OUTF / "items23.json").write_text(json.dumps(out, indent=1, default=float))
    f3 = lambda v: " ".join(f"{x:+.3f}" for x in v)
    print("item 2 flips:", [(r["mark"], r["handrail_shadow"], round(r["E_a"], 3), r["call_a"], round(r["E_b"], 3), r["call_b"]) for r in rows2 if r["flips_b_vs_a"]])
    for k in ("a", "b", "c", "stored_d", "d_b"):
        print("gap", k, f3(gap[k]["lit_minus_shaded"]))
    for r in rows3 + dist:
        print(r["mark"], r["pair_id"][-6:], {k: (round(r[f"E_{k}"], 3), r[f"call_{k}"]) for k in ("stored_cfg3", "cf_b", "stored_d", "cf_d_b")}, "tol", round(r["tol"], 3))
    print("counts", json.dumps(counts))
    for c in changed:
        print("changed", c)


if __name__ == "__main__":
    main()
