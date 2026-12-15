"""Figure 11: the three-layer prototype I = R·L + S, synthetic scene of amendment 2 (branch three-layer @ 7fc055c).

Top row: the synthetic input I and its true R, L and S, plus the scene's structure (regions, mask M, relaxed weight
columns, blob centre). Bottom row: the recovered R, L and S and the false-S check, drawn as labelled placeholders,
because no recovered output of the synthetic tests is stored with a committed SHA-256 (the CPU tests write nothing;
DECISIONS.md @ 7fc055c lists no output hash for them) and this script runs no optimiser. The placeholders quote the
committed test results (DECISIONS.md @ 7fc055c, entry "amendment 2 tests").

Read-only. Inputs (git objects at the pinned commit, read with git show; SHA-256 of the bytes printed):
  - training/tests/test_three_layer.py @ 7fc055c: the scene() function and its constants (SIG, BLOB_SIG, BLOB_PEAK,
    SH_COLS, SH_DROP, W_EDGE, N0), executed here unchanged (taken from the source text by ast);
  - training/training/three_layer.py @ 7fc055c: G3 (the grey direction (1, 1, 1)/√3) and EPS_I;
  - illumination_edge/DECISIONS.md @ 7fc055c: the quoted test results (checked to be present verbatim).
Self-checks (assert): true Σ S = 82,896 (DECISIONS "true 82,896", rounded to the unit); |M ∩ shadow| = 160 pixels
(DECISIONS "2 of the 160 M ∩ shadow pixels"); the masked share of region 2 is 30 %.

Display: I, R and L with the val page's mapping (linear / its own 99.5th percentile, clipped, gamma 1/2.2; R and L
each by their own 99.5th percentile, since only the truth is shown); S as Σ_ch S / Σ_ch I on the fixed 0-0.5 scale
the prototype's registration set for its S panels (DECISIONS.md @ 7fc055c, entry d4bcb51).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig11_three_layer.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402

import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FIGSTEM = "fig11_three_layer"
PIN = "7fc055c"
TEST = "training/tests/test_three_layer.py"
MODEL = "training/training/three_layer.py"
DEC = "illumination_edge/DECISIONS.md"
CONSTS = ("SIG", "LAM_S", "BLOB_SIG", "BLOB_PEAK", "SH_COLS", "SH_DROP", "W_EDGE", "N0")
# committed results quoted in the placeholders: (text drawn, verbatim phrase that must be in DECISIONS.md @ PIN)
QUOTES = {
    "R": ("R and L rule passes\nfor options A and B", "for both options, the R and L rule, and rounds and identity"),
    "L": ("R and L rule passes for A and B;\nthe shadow step in L is within\n0.0004 of the truth in every\nchannel (the shadow lands in L)",
          "The recovered L step across the shadow inside M is within 0.0004 of the truth in every channel."),
    "S": ("Σ S found after the last round:\nA 92.2 %, B 87.7 % of the true 82,896\nrelative L1 (R / G / B, tolerance 0.15):\n"
          "A 0.079 / 0.089 / 0.153\nB 0.236 / 0.245 / 0.342\nS test fails for both",
          "| A | 77,591 (93.6 %) | 76,691 (92.5 %) | 76,432 (92.2 %) |"),
    "false": ("S ≠ 0 at 2 of the 160 M ∩ shadow\npixels (1.25 %; tolerance ≤ 1 %),\nat most 0.2 (A) and 1.1 (B) raw;\n"
              "S ≠ 0 at 4.3 % (A) and 4.5 % (B)\nof masked pixels > 4 blob σ\nfrom the blob (tolerance ≤ 1 %)",
              "S is non-zero at 2 of the 160 M ∩ shadow pixels (1.25 % against ≤ 1 %)"),
}
EXTRA_PHRASES = ["The values there are at most 0.2 (A) and 1.1 (B) raw.",
                 "at 4.3 % (A) and 4.5 % (B) of the masked pixels more than 4 blob σ from the blob",
                 "| B | 12,380 (14.9 %) | 38,916 (46.9 %) | 63,221 (76.3 %) | 72,698 (87.7 %) |",
                 "0.079 / 0.089 / **0.153**", "**0.236 / 0.245 / 0.342**", "true 82,896",
                 "(S as Σ_ch S / Σ_ch I, fixed scale 0 to 0.5)"]
PLACEHOLDER = "not stored; the CPU tests were not re-run"
PLACEHOLDER_DRAWN = "not stored;\nthe CPU tests were not re-run"


def git(args, text=True):
    return subprocess.run(["git", "-C", str(FS.REPO), *args], check=True, capture_output=True, text=text).stdout


def show(path):
    b = git(["show", f"{PIN}:{path}"], text=False)
    blob = git(["rev-parse", f"{PIN}:{path}"]).strip()
    h = hashlib.sha256(b).hexdigest()
    print(f"input {path} @ {PIN} (git blob {blob}) sha256 {h}")
    return b.decode("utf-8"), dict(path=f"{path} @ {PIN}", git_blob=blob, sha256=h, record=f"git object at {PIN} (branch three-layer head)", ok=True)


def pick(src, names=(), funcs=()):
    """Module-level assignments to `names` and function definitions `funcs`, as source, in file order."""
    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            tg = [t for t in node.targets]
            ids = [e.id for t in tg for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)]
            if any(i in names for i in ids):
                out.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            out.append(ast.get_source_segment(src, node))
    return "\n".join(out)


def tone(x):
    return np.clip(x / np.percentile(x, 99.5), 0, 1) ** (1 / 2.2)


def placeholder(ax, title, quote):
    ax.set_facecolor("#F4F4F4")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(FS.MUTED), sp.set_linewidth(0.6), sp.set_linestyle((0, (3, 2)))
    ax.text(0.5, 0.92, title, ha="center", va="top", fontsize=6.6, transform=ax.transAxes, fontweight="bold")
    ax.text(0.5, 0.72, PLACEHOLDER_DRAWN, ha="center", va="top", fontsize=6.0, color="#B00020", transform=ax.transAxes)
    ax.text(0.5, 0.50, "committed result\n(DECISIONS @ 7fc055c):\n" + quote, ha="center", va="top", fontsize=4.9,
            color=FS.INK, transform=ax.transAxes, linespacing=1.25)


def main():
    FS.setup()
    inputs = []
    tsrc, rec = show(TEST)
    inputs.append(rec)
    msrc, rec = show(MODEL)
    inputs.append(rec)
    dsrc, rec = show(DEC)
    inputs.append(rec)
    for k, (_, phrase) in QUOTES.items():
        assert phrase in dsrc, (k, phrase)
    for phrase in EXTRA_PHRASES:
        assert phrase in dsrc, phrase
    ns = {"np": np}
    exec(pick(msrc, names=("G3", "EPS_I")), ns)
    ns["TL"] = SimpleNamespace(G3=ns["G3"], EPS_I=ns["EPS_I"])
    code = pick(tsrc, names=CONSTS, funcs=("scene",))
    exec(code, ns)
    sc = ns["scene"]()                                           # the test's own call: seed 0, with S
    H, W = sc["reg"].shape
    M = sc["comp"] > 0
    sumS = float(sc["S"].sum())
    n_ms = int((M & sc["shadow"]).sum())
    share2 = float(M[sc["reg"] == 2].mean())
    print(f"scene {H} x {W}; true sum S {sumS:.3f}; |M ∩ shadow| {n_ms}; masked share of region 2 {share2:.3f}")
    assert round(sumS) == 82896, sumS
    assert n_ms == 160 and abs(share2 - 0.30) < 1e-12

    I = np.exp(sc["lI"])                                         # = max(I_noisy, 1), as the test feeds the model
    R, L, S = sc["R"], np.exp(sc["logL"]), sc["S"]
    s_ratio = S.sum(-1) / I.sum(-1)

    # ---------------------------------------------------------------- layout: 2 rows x 5 columns
    cw, gap, left, top, rowgap, bot = 1.30, 0.10, 0.08, 0.36, 0.78, 0.05
    ch = cw * H / W
    fw = left * 2 + 5 * cw + 4 * gap
    fh = top + ch + rowgap + cw * 1.15 + bot
    fig = plt.figure(figsize=(fw, fh))
    y_top = bot + cw * 1.15 + rowgap

    def ax_at(j, y, h):
        return fig.add_axes([(left + j * (cw + gap)) / fw, y / fh, cw / fw, h / fh])

    def img(ax, im, title, **kw):
        ax.imshow(im, interpolation="nearest", **kw)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FS.MUTED), sp.set_linewidth(0.5)
        ax.set_title(title, fontsize=6.8)

    img(ax_at(0, y_top, ch), tone(I), "synthetic input I\n= R·L + S + noise")
    img(ax_at(1, y_top, ch), tone(R), "true R\n(four regions)")
    img(ax_at(2, y_top, ch), tone(L), "true L\n(flat, cast-shadow band)")
    ax = ax_at(3, y_top, ch)
    imS = ax.imshow(s_ratio, cmap="magma", vmin=0, vmax=0.5, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("true S, Σ S / Σ I\n(coloured highlight blob)", fontsize=6.8)
    cax = fig.add_axes([(left + 3 * (cw + gap) + 0.08) / fw, (y_top - 0.16) / fh, (cw - 0.16) / fw, 0.06 / fh])
    cb = fig.colorbar(imS, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label("Σ_ch S / Σ_ch I (fixed 0–0.5)", fontsize=5.6)

    # structure panel
    ax = ax_at(4, y_top, ch)
    base = np.full((H, W, 3), 1.0)
    base[M] = (0.80, 0.86, 0.95)
    ax.imshow(base, interpolation="nearest")
    ax.axhline(H // 2 - 0.5, color=FS.MUTED, lw=0.5)
    ax.axvline(W // 2 - 0.5, color=FS.MUTED, lw=0.5)
    relaxed = sc["w"] < 1
    ax.imshow(np.ma.masked_where(~relaxed, relaxed.astype(float)), cmap="Greys", vmin=0, vmax=1.6, alpha=0.9, interpolation="nearest")
    ax.contour(sc["shadow"].astype(float), levels=[0.5], colors=[FS.INK], linewidths=0.6, linestyles="dashed")
    cy, cx = 3 * H // 4, 6
    ax.plot([cx], [cy], marker="+", ms=5, mew=0.9, color="#D55E00", ls="none")
    for r in range(1, 5):
        yy, xx = np.nonzero(sc["reg"] == r)
        ax.text(xx.mean() + (6 if r in (1, 3) else 0), yy.mean() + (5 if r in (1, 2) else -4), str(r), fontsize=5.5, color=FS.MUTED, ha="center", va="center")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(FS.MUTED), sp.set_linewidth(0.5)
    ax.set_title("scene structure\n(regions 1–4, mask M)", fontsize=6.8)
    ax.legend(handles=[Patch(fc=(0.80, 0.86, 0.95), ec="none", label="mask M"),
                       Patch(fc="#7A7A7A", ec="none", label="relaxed links (w 0.05)"),
                       Line2D([], [], color=FS.INK, lw=0.6, ls="--", label="shadow band"),
                       Line2D([], [], color="#D55E00", marker="+", ls="none", ms=5, label="blob centre")],
              loc="upper left", bbox_to_anchor=(0.0, -0.03), fontsize=5.2, frameon=False, ncol=1, handlelength=1.4)

    # bottom row: placeholders under R, L, S and the structure panel
    ph_h = cw * 1.15
    ax0 = ax_at(0, bot, ph_h)
    ax0.axis("off")
    ax0.text(0.0, 0.62, "recovered by\nthe prototype\n(round-1 options\nA and B, K = 4,\nλ_S 15)", fontsize=6.6,
             transform=ax0.transAxes, ha="left", va="center", fontweight="bold")
    ax0.text(0.0, 0.22, "no stored output with\na committed SHA-256;\nno optimiser run\nfor this figure", fontsize=5.8,
             transform=ax0.transAxes, ha="left", va="center", color=FS.MUTED)
    placeholder(ax_at(1, bot, ph_h), "recovered R", QUOTES["R"][0])
    placeholder(ax_at(2, bot, ph_h), "recovered L", QUOTES["L"][0])
    placeholder(ax_at(3, bot, ph_h), "recovered S", QUOTES["S"][0])
    placeholder(ax_at(4, bot, ph_h), "false-S case\n(S where the truth is 0)", QUOTES["false"][0])
    out = FS.save(fig, FIGSTEM)

    src = dict(figure=FIGSTEM, script=f"scripts/report_figures/{FIGSTEM}.py", inputs=inputs,
               skipped_panels=[dict(panel=p, reason=f"{PLACEHOLDER}: the synthetic tests store no output and DECISIONS.md @ "
                                    f"{PIN} records no output hash for them; the brief allows no solves")
                               for p in ("recovered R", "recovered L", "recovered S", "false-S case")],
               notes=["scene generated by the committed scene() of training/tests/test_three_layer.py @ 7fc055c, executed "
                      "unchanged (default seed 0, with S); no optimiser run",
                      "placeholder texts quote DECISIONS.md @ 7fc055c (entry 'amendment 2 tests'); each quoted phrase is "
                      "asserted present verbatim"],
               scene=dict(H=H, W=W, true_sum_S=sumS, M_and_shadow_px=n_ms, region2_masked_share=share2,
                          constants={k: (np.asarray(ns[k]).tolist()) for k in CONSTS}),
               display=dict(I_R_L="each / its own 99.5th percentile, clipped, gamma 1/2.2 (val page mapping)",
                            S="sum_ch S / sum_ch I, magma, fixed [0, 0.5] (registration d4bcb51 panels)"))
    p = FS.FIG / "sources" / f"{FIGSTEM}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(src, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
