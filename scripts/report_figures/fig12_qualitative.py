"""Figure 12: qualitative R and L on three val images chosen by a stated rule.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig12_qualitative.py \
        [--arms "configuration 3,discrete + confidence,cue fusion q02"]

Arms: plain names, comma-separated; the first must be "configuration 3" (the reference); the LAST arm is the selecting
arm. To add an arm not in RUNS (e.g. the final candidate), add one line to RUNS (plain name -> evaluation folder, run id)
and, if its evaluation folder is new, one line to EVALS (folder -> recorded SHA-256 prefixes of results.json and
rows.json, and the DECISIONS.md entry @ d05f4ac that records them), plus a colour in fig_style.ARMS.

Selection rule (stated before the images were looked at): per-image S of the selecting arm minus configuration 3's per-image
S, both from the selecting arm's evaluation results.json (per_image_S), on val without taiwei_cui_084 (the decision scope,
19 images). Images whose per-image S is undefined (no eligible pair of one kind) are left out. Sort by (ΔS, stem name)
ascending: largest gain = first (most negative ΔS), largest loss = last (most positive), median = the image at position
floor((n - 1) / 2) (0-based; the lower median when n is even); ties in ΔS are broken by stem name, alphabetically.

Read-only. Inputs (each hash-checked, see figimg_common.py): the evaluations' results.json / rows.json (SHA-256 prefixes
quoted in DECISIONS.md @ d05f4ac); each solve via the sidecar manifests eval_manifests/<eval>.csv @ 7efc2a0 (the file the
evaluation scored); canonical images against image_sha256 in metrics/annotations/<stem>.json @ annotations-v1.1.
Display: val_page.py's mapping; per image, one R divisor and one L divisor pooled over the arms shown.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSTEM = "fig12_qualitative"
BAD = "taiwei_cui_084"
EVALS = {  # folder -> (results.json prefix, rows.json prefix, recording entry)
    "stage6": ("0cbee1117ae97fe52dc5", "ad5f1244ab888099d93d", "87f7ae3 (validation, val look 1)"),
    "cfuse_val": ("69c91ab7", "ec6becd8", "471aaf2 (cue fusion at the optimum; val scoring)"),
}
RUNS = {  # plain name -> list of (evaluation folder, run id); the first that verifies is used
    "configuration 3": [("cfuse_val", "cfg3.batch20k"), ("stage6", "cfg3.batch20k")],
    "discrete + confidence": [("cfuse_val", "c_long"), ("stage6", "info.c_long")],
    "cue fusion q02": [("cfuse_val", "c_fuse_q02")],
    "cue fusion q05": [("cfuse_val", "c_fuse_q05")],
    "cue fusion q10": [("cfuse_val", "c_fuse_q10")],
    "soft step + confidence": [("stage6", "final.d_long")],
    "Sobel continuous": [("stage6", "info.e_long")],
    "discrete candidate": [("stage6", "info.cand_long")],
}
SHORT = {"discrete + confidence": "discrete\n+ confidence", "soft step + confidence": "soft step\n+ confidence", "configuration 3": "configuration 3\n",
         "cue fusion q02": "cue fusion\nq02", "cue fusion q05": "cue fusion\nq05", "cue fusion q10": "cue fusion\nq10"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="configuration 3,discrete + confidence,cue fusion q02")
    a = ap.parse_args()
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    assert arms[0] == "configuration 3" and len(arms) >= 2, "first arm must be configuration 3"
    for n in arms:
        FS.arm(n)
        if n not in RUNS:
            raise SystemExit(f"arm {n!r} has no evaluation run in RUNS; add it (see the docstring)")
    FS.setup()
    S = C.Sources(FIGSTEM)

    ev = {}
    for e in {e for n in arms for e, _ in RUNS[n]}:
        pr, pw, entry = EVALS[e]
        ev[e] = (json.loads(S.verify_decisions(C.PS / "eval" / e / "results.json", pr, entry).read_text()),
                 json.loads(S.verify_decisions(C.PS / "eval" / e / "rows.json", pw, entry).read_text()))
    src = {}
    for n in arms:
        for e, run in RUNS[n]:
            if e in ev and run in ev[e][1]:
                src[n] = (e, run)
                break
        else:
            raise SystemExit(f"no run for {n}")

    # ---------------- selection
    sel_arm = arms[-1]
    e_sel, run_sel = src[sel_arm]
    res = ev[e_sel][0]
    ref_run = "cfg3.batch20k"
    assert res["ref"] == ref_run
    scope = res["scopes"]["val_without_084"]["images"]
    assert len(scope) == 19 and BAD not in scope
    for s in scope:
        assert C.split_of(s) == "val"
    dS, undefined = [], []
    for s in scope:
        a_, r_ = res["per_image_S"][s]["S"][run_sel], res["per_image_S"][s]["S"][ref_run]
        if a_ is None or r_ is None:
            undefined.append(s)
            continue
        d = a_ - r_
        st = res["per_image_S"][s].get("dS", {}).get(run_sel)
        assert st is None or abs(st - d) < 1e-9, (s, st, d)  # self-check against the stored per-image ΔS
        dS.append((d, s))
    dS.sort()
    n = len(dS)
    picks = [("largest gain", dS[0]), ("median", dS[(n - 1) // 2]), ("largest loss", dS[-1])]
    print(f"selecting arm {sel_arm} ({e_sel}:{run_sel}); n {n}; undefined {undefined}")
    for k, (d, s) in picks:
        print(f"  {k:13s} {s}  ΔS {d:+.4f}")
    # configuration 3's per-image S in the selecting evaluation equals the validation's (stage6) where both are loaded
    if "stage6" in ev and e_sel != "stage6":
        for d, s in dS:
            assert ev["stage6"][0]["per_image_S"][s]["S"][ref_run] == res["per_image_S"][s]["S"][ref_run], s

    # ---------------- per image: solves
    blocks = []
    for k, (d, s) in picks:
        img = S.verify_image(s, C.image_candidates(s))
        rgb = C.read_rgb(img)
        H, W = rgb.shape[:2]
        sols, Sv = {}, {}
        for nme in arms:
            e, run = src[nme]
            p = S.verify_solve(e, run, s)
            chk = ev[e][0]["checks"][run][s]
            if p is None:
                S.skipped.append(dict(panel=f"{s} {nme}", reason="solve has no matching SHA-256 in the sidecar manifest"))
                continue
            oj = json.loads((p.parent / f"{s}_optimum.json").read_text())
            assert oj["it"] == chk["it"], (s, nme, oj["it"], chk["it"])
            sols[nme] = C.load_solve(p)
            assert sols[nme][0].shape[:2] == (H, W)
            Sv[nme] = ev[e][0]["per_image_S"][s]["S"][run]
        pR, pL = C.pooled_divisors(list(sols.values()))
        blocks.append(dict(kind=k, stem=s, dS=d, H=H, W=W, inp=C.show_input(rgb), sols=sols, S=Sv, pR=pR, pL=pL))

    # ---------------- figure: one row per image; columns input | R per arm | L per arm; row label at the left
    na = len(arms)
    ncol = 1 + 2 * na
    cw, gap, sep, left, top_t, rowgap = 0.74, 0.03, 0.08, 0.98, 0.58, 0.20
    hs = [cw * b["H"] / b["W"] for b in blocks]
    fw = left + 0.05 + ncol * cw + (ncol - 1) * gap + 2 * sep
    fh = top_t + sum(hs) + rowgap * len(blocks)
    fig = plt.figure(figsize=(fw, fh))
    y = fh - top_t
    for bi, b in enumerate(blocks):
        h = hs[bi]
        y -= h
        cells = [("input", b["inp"], None)]
        cells += [("R", C.tone(b["sols"][nm][0], b["pR"]), nm) for nm in arms if nm in b["sols"]]
        cells += [("L", C.tone(b["sols"][nm][1], b["pL"]), nm) for nm in arms if nm in b["sols"]]
        x = left
        for j, (lab, im, nm) in enumerate(cells):
            if j in (1, 1 + na):
                x += sep
            ax = fig.add_axes([x / fw, y / fh, cw / fw, h / fh])
            x += cw + gap
            ax.imshow(im, interpolation="lanczos")
            C.clean(ax)
            if nm is not None:
                C.arm_rule(ax, nm)
            if bi == 0:
                ax.set_title("input" if nm is None else f"{lab}\n{SHORT.get(nm, nm)}", fontsize=6.3, pad=4)
            if nm is not None and lab == "R":
                ax.text(0.5, -0.025, f"S {b['S'][nm]:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=5.6)
        d = f"{b['dS']:+.2f}".replace("-", "\u2212")
        fig.text((left - 0.07) / fw, (y + h / 2) / fh, f"{b['kind']}\n{b['stem']}\n\u0394S {d}", ha="right", va="center",
                 fontsize=6.0, linespacing=1.35)
        y -= rowgap
    out = FS.save(fig, FIGSTEM)
    S.write(dict(arms=arms, sources_per_arm={k: f"eval/{e}:{r}" for k, (e, r) in src.items()}, selecting_arm=sel_arm,
                 rule="ΔS = per-image S (selecting arm) − per-image S (configuration 3), val without 084, images with defined S; "
                      "sort (ΔS, stem) ascending; gain = first, loss = last, median = index floor((n-1)/2)",
                 n_ranked=n, undefined=undefined, ranking=[dict(stem=s, dS=d) for d, s in dS],
                 picks=[dict(kind=k, stem=s, dS=d) for k, (d, s) in picks],
                 per_image_S={b["stem"]: b["S"] for b in blocks},
                 display={b["stem"]: dict(p_R=b["pR"], p_L=b["pL"]) for b in blocks},
                 split_check="all 19 scope images val in split100.json @ annotations-v1.1"))
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
