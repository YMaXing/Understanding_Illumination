"""Figure 10: taiwei_cui_084 (val) under configuration 3: input with the shadow-pair groups marked, R, L, and
relaxation 1 - w.

Pair groups: the group rule copied verbatim (group_of, below) from illumination_edge/report_assets/isd084_diag.py
@ b1e375d (itself verbatim from training/tools/check084_groups.py), applied to the midpoint of every annotated shadow
pair (type i) on 084, as that script does: upper rail line ("the line"), lower rail band, wall cast shadow, steps
(stone stairs). The counts must equal the script's OWNER_COUNTS (51 / 33 / 6 / 7).

Read-only. Inputs (each hash-checked, see figimg_common.py):
  - configuration 3's solve batch_cfg3/taiwei_cui_084 (20k), via the sidecar manifest eval_manifests/stage6.csv
    @ 7efc2a0 (run cfg3.batch20k, the solve validation scored);
  - its weight w: batch_cfg3/taiwei_cui_084/bundle/taiwei_cui_084.npz, checked against the SHA-256 that
    manifests/a_cfg3.g_none.r_frozen__panel4.json lists for configuration 3's pipeline-study bundle (the two files are
    byte-identical), through DECISIONS.md @ d05f4ac (entry 64170c9) -> ready_index.json -> manifest;
  - pair geometry: metrics/annotations/taiwei_cui_084.json @ annotations-v1.1; canonical image against its image_sha256.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig10_taiwei_cui_084.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIGSTEM = "fig10_taiwei_cui_084"
STEM = "taiwei_cui_084"
ISD_SCRIPT = ("b1e375d", "illumination_edge/report_assets/isd084_diag.py")

# ---- copied verbatim from illumination_edge/report_assets/isd084_diag.py @ b1e375d
GROUPS = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
OWNER_COUNTS = {"upper rail line": 51, "lower rail band": 33, "wall cast shadow": 6, "steps": 7}


def group_of(mx, my):
    if my < 0.129 * mx + 55:
        return GROUPS[0]
    if my < 230:
        return GROUPS[1]
    if mx >= 700 and my < 360:
        return GROUPS[2]
    return GROUPS[3]
# ---- end of the copy


LABEL = {"upper rail line": "rail line", "lower rail band": "lower rail", "wall cast shadow": "wall cast shadow", "steps": "stairs"}
GCOL = {"upper rail line": "#FFD400", "lower rail band": "#FFFFFF", "wall cast shadow": "#FF5FD2", "steps": "#7CFC00"}  # not arm colours
GMARK = {"upper rail line": "o", "lower rail band": "s", "wall cast shadow": "^", "steps": "D"}


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "val"
    src = C.git_show(f"{ISD_SCRIPT[0]}:{ISD_SCRIPT[1]}")
    for line in ('if my < 0.129 * mx + 55:', 'if my < 230:', 'if mx >= 700 and my < 360:',
                 'OWNER_COUNTS = {"upper rail line": 51, "lower rail band": 33, "wall cast shadow": 6, "steps": 7}'):
        assert line in src, line  # the copy above matches the committed script
    ann = C.annotation(STEM)
    img = S.verify_image(STEM, C.image_candidates(STEM))
    rgb = C.read_rgb(img)
    H, W = rgb.shape[:2]
    shadow = [p for p in ann["pairs"] if p["type"] == "i"]
    grp = {}
    for p in shadow:
        g = group_of((p["A"]["x"] + p["B"]["x"]) / 2, (p["A"]["y"] + p["B"]["y"]) / 2)
        grp.setdefault(g, []).append(p)
    counts = {g: len(grp.get(g, [])) for g in GROUPS}
    assert counts == OWNER_COUNTS, counts

    sol = S.verify_solve("stage6", "cfg3.batch20k", STEM)
    wf = C.CFG3_DIR / STEM / "bundle" / f"{STEM}.npz"
    p_ref, h_ref = S.verify_bundle("a_cfg3.g_none.r_frozen", STEM)
    h_w = C.sha256(wf)
    ok_w = p_ref is not None and h_w == h_ref
    S._add(wf, h_w, "manifests/a_cfg3.g_none.r_frozen__panel4.json files[bundles/a_cfg3.g_none.r_frozen/taiwei_cui_084.npz] (byte-identical)", ok_w)

    panels = [("input, shadow-pair groups", C.show_input(rgb), "img")]
    if sol is not None:
        R, L = C.load_solve(sol)
        pR, pL = C.pooled_divisors([(R, L)])
        panels += [("R, configuration 3", C.tone(R, pR), "img"), ("L, configuration 3", C.tone(L, pL), "img")]
    else:
        pR = pL = None
        S.skipped.append(dict(panel="R and L", reason="solve has no matching SHA-256 in the sidecar manifest"))
    if ok_w:
        w = np.load(wf)["w"].astype(np.float64)
        assert w.shape == (H, W)
        panels.append(("relaxation 1 − w, configuration 3", 1 - w, "relax"))
    else:
        S.skipped.append(dict(panel="relaxation", reason="bundle w has no matching committed hash"))

    cw, gap, top, bot, left, cbw = 2.9, 0.08, 0.25, 0.05, 0.05, 0.08
    ch = cw * H / W
    fw = left + 2 * cw + gap + 0.08 + cbw + 0.5
    fh = top + 2 * ch + top + gap + bot + 0.45
    fig = plt.figure(figsize=(fw, fh))
    im_relax = None
    axes = []
    for i, (title, im, kind) in enumerate(panels):
        r, c = divmod(i, 2)
        x = left + c * (cw + gap)
        y = fh - top - ch - r * (ch + top + gap)
        ax = fig.add_axes([x / fw, y / fh, cw / fw, ch / fh])
        axes.append(ax)
        if kind == "relax":
            im_relax = ax.imshow(im, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(im, interpolation="lanczos")
        C.clean(ax)
        if i > 0:
            C.arm_rule(ax, "configuration 3")
        ax.set_title(title, fontsize=7)
    a0 = axes[0]
    for g in GROUPS:
        for p in grp[g]:
            C.draw_pair(a0, C.end(p["A"]), C.end(p["B"]), color=GCOL[g], lw=0.6, halo=1.0, square=False, marker=GMARK[g], ms=2.2)
    a0.set_xlim(-0.5, W - 0.5), a0.set_ylim(H - 0.5, -0.5)
    hd = [Line2D([], [], color=GCOL[g], marker=GMARK[g], mec="black", mew=0.5, ms=4, lw=0.8, label=f"{LABEL[g]} ({counts[g]})") for g in GROUPS]
    leg = fig.legend(handles=hd, loc="lower left", bbox_to_anchor=(left / fw, 0.0), ncol=4, frameon=True, fontsize=6.5,
                     title="shadow-pair groups (pairs)", title_fontsize=6.5, handlelength=2.2, facecolor="#555555", edgecolor="none")
    for t in leg.get_texts() + [leg.get_title()]:
        t.set_color("white")
    if im_relax is not None:
        yb = fh - top - ch - (ch + top + gap)
        cax = fig.add_axes([(left + 2 * cw + gap + 0.08) / fw, yb / fh, cbw / fw, ch / fh])
        cb = fig.colorbar(im_relax, cax=cax)
        cb.set_label("relaxation 1 − w (0 = full smoothness)", fontsize=6.5)
        cb.outline.set_linewidth(0.4)
    out = FS.save(fig, FIGSTEM)
    S.notes.append(f"group rule: group_of() copied verbatim from {ISD_SCRIPT[1]} @ {ISD_SCRIPT[0]}, applied to the midpoint of each annotated shadow pair; counts {counts} = OWNER_COUNTS")
    S.write(dict(split_check=f"{STEM}: val in split100.json @ annotations-v1.1", group_counts=counts,
                 group_rule=f"{ISD_SCRIPT[1]} @ {ISD_SCRIPT[0]}",
                 display=dict(p_R=pR, p_L=pL, note="R, L divisors from configuration 3 alone (val_page.py mapping, one arm shown)")))
    print("groups", counts, f"p_R {pR} p_L {pL}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
