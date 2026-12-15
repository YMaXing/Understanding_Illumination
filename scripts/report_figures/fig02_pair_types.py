"""Figure 2: one example per scored pair type (shadow, material, long-range), as crops of the input with the pair marked.

Selection rule (stated in advance): on the val image acharya_mrudula_039, in annotation order
(metrics/annotations/acharya_mrudula_039.json @ annotations-v1.1), the first pair of each type that is eligible at
tau* 0.30 (configuration 3's rows in eval/stage6/rows.json; kinds i = shadow, m = material, d_R = long-range) and whose two
patch squares fit inside a 160 x 160 px crop with an 8 px margin (span of both squares <= 144 px on each axis). The crop is
centred on the pair's midpoint and moved inside the image if needed. No arm output is shown.

Read-only. Inputs (each hash-checked, see figimg_common.py): eval/stage6/rows.json (SHA-256 prefix in DECISIONS.md
@ d05f4ac, validation entry 87f7ae3; eligibility only); the annotation (git object at the tag); the canonical image
against the annotation's image_sha256.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig02_pair_types.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSTEM = "fig02_pair_types"
STEM = "acharya_mrudula_039"
CROP, MARGIN = 160, 8
TYPES = [("i", "shadow pair", "one surface, lit and shadowed:\nR should match"),
         ("m", "material pair", "two materials, same light:\nL should match"),
         ("d_R", "long-range pair", "same material, far apart:\nR should match")]


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "val"
    rows = json.loads(S.verify_decisions(C.PS / "eval" / "stage6" / "rows.json", "ad5f1244ab888099d93d", "87f7ae3 (validation, val look 1)").read_text())
    el = {p["id"]: p for p in rows["cfg3.batch20k"][STEM]}
    ann = C.annotation(STEM)
    img = S.verify_image(STEM, C.image_candidates(STEM))
    rgb = C.read_rgb(img)
    H, W = rgb.shape[:2]
    disp = C.show_input(rgb)

    picks = []
    for kind, label, _ in TYPES:
        for p in ann["pairs"]:
            q = el.get(p["id"])
            if q is None or q["kind"] != kind or not q["el0.30"]:
                continue
            r = max(p["A"]["r"], p["B"]["r"])
            xs, ys = (p["A"]["x"], p["B"]["x"]), (p["A"]["y"], p["B"]["y"])
            sx, sy = max(xs) - min(xs) + 2 * r + 1, max(ys) - min(ys) + 2 * r + 1
            if max(sx, sy) <= CROP - 2 * MARGIN:
                cx, cy = (xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2
                x0 = int(min(max(round(cx - CROP / 2), 0), W - CROP))
                y0 = int(min(max(round(cy - CROP / 2), 0), H - CROP))
                extra = {k: p[k] for k in ("lit_end", "material", "illumination") if k in p}
                picks.append(dict(kind=kind, label=label, id=p["id"], A=p["A"], B=p["B"], x0=x0, y0=y0, span=[sx, sy], extra=extra))
                break
        else:
            S.skipped.append(dict(panel=label, reason="no eligible pair of this type fits the crop on this image"))

    n = len(picks)
    cw, gap, top, left = 1.55, 0.12, 0.42, 0.05
    fig = plt.figure(figsize=(left * 2 + n * cw + (n - 1) * gap, top + cw + 0.05))
    fh = top + cw + 0.05
    fw = left * 2 + n * cw + (n - 1) * gap
    for j, pk in enumerate(picks):
        ax = fig.add_axes([(left + j * (cw + gap)) / fw, 0.05 / fh, cw / fw, cw / fh])
        x0, y0 = pk["x0"], pk["y0"]
        ax.imshow(disp[y0:y0 + CROP, x0:x0 + CROP], interpolation="lanczos", extent=(x0 - 0.5, x0 + CROP - 0.5, y0 + CROP - 0.5, y0 - 0.5))
        C.draw_pair(ax, C.end(pk["A"]), C.end(pk["B"]), lw=0.9, halo=1.4)
        if pk["kind"] == "i" and "lit_end" in pk["extra"]:
            e = pk["extra"]["lit_end"]
            ax.annotate("lit end", (pk[e]["x"] + pk[e]["r"] + 1, pk[e]["y"]), xytext=(4, -3), textcoords="offset points", ha="left", va="top",
                        fontsize=6, color="white", path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=1.5, foreground="black")])
        ax.set_xlim(x0 - 0.5, x0 + CROP - 0.5), ax.set_ylim(y0 + CROP - 0.5, y0 - 0.5)
        C.clean(ax)
        desc = dict(TYPES_D)[pk["kind"]]
        ax.set_title(f"{pk['label']}\n{desc}", fontsize=6.6)
    out = FS.save(fig, FIGSTEM)
    S.write(dict(split_check=f"{STEM}: val in split100.json @ annotations-v1.1",
                 rule=f"first pair of each kind (annotation order) eligible at tau* 0.30 in configuration 3's stage6 rows whose patch squares span <= {CROP - 2 * MARGIN} px; {CROP} px crop centred on the midpoint, clamped",
                 picks=picks, display="input: linear / own 99.5th percentile (whole image), clipped, gamma 1/2.2 (val_page.py @ 4b68b92)"))
    for pk in picks:
        print(pk["label"], pk["id"], "A", pk["A"], "B", pk["B"], "crop", pk["x0"], pk["y0"], "span", pk["span"], pk["extra"])
    print(*out, sep="\n")


TYPES_D = [(k, d) for k, _, d in TYPES]

if __name__ == "__main__":
    main()
