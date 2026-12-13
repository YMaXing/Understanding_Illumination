"""Monday slides: baselines on val without 084: configuration 3, all-R, all-L, classic Retinex and colour Retinex (the
settings selected on train), split error with the shadow and material failure rates side by side. da3 env.

    python slides_baselines.py

Source: the Retinex baseline run (report-assets, registered 5507635 / be28ee1; results entry 7c4eb85 and addendum
6d0eef9): <Project>/report_assets/retinex/eval/all80/results.json, scored by the pipeline-study evaluation tool.
Every plotted value is checked against that entry.
"""
import numpy as np

from ra_common import ARMS, OUT, Part, figure, new_fig, note, INK

P = Part("slides_baselines", "Monday slides, baselines")
res = P.json(OUT / "retinex" / "eval" / "all80" / "results.json", "report-assets 7c4eb85 (Retinex baseline results)", "924b5b2f26bb96acabe1")
sel = P.json(OUT / "retinex" / "eval" / "selection.json", "report-assets 7c4eb85", "15508e1998fab7acf3a2")["pick"]
SC = "val_without_084"
R = res["scopes"][SC]["runs"]
ROWS = [("a_cfg3.g_none.r_frozen", "configuration 3"), ("trivial_all_R", "all-R\n(log R = log I)"), ("trivial_all_L", "all-L\n(log R = 0)"),
        (sel["classic"], f"classic Retinex\n(threshold {sel['classic'].split('_t')[1]})"),
        (sel["colour"], "colour Retinex\n(T_Y {} / T_ρ {})".format(*sel["colour"].split("_y")[1].split("_r")))]
ENTRY = {"a_cfg3.g_none.r_frozen": (34.3, 14.2, 54.5), "trivial_all_R": (50.0, 100.0, 0.0), "trivial_all_L": (50.0, 0.0, 100.0),
         "retinex_classic_t0.08": (50.2, 97.4, 2.9), "retinex_colour_y0.05_r0.02": (50.5, 99.8, 1.1)}
for run, (s, i, m) in ENTRY.items():
    P.check(f"baselines: {run} S", s, R[run]["S"]["value"], 0.05)
    P.check(f"baselines: {run} ER_i", i, R[run]["ER_i@0.30"]["value"], 0.05, 100)
    P.check(f"baselines: {run} ER_m", m, R[run]["ER_m@0.30"]["value"], 0.05, 100)
METRICS = [("S", 1.0, "split error S", "#3D2203"), ("ER_i@0.30", 100.0, "shadow failure rate ER_i", "#B07A2A"), ("ER_m@0.30", 100.0, "material failure rate ER_m", "#D9B46E")]


def draw(mode, base):
    fig, ax = new_fig(mode)
    x = np.arange(len(ROWS))
    w = 0.27
    for k, (key, sc_, lab, col) in enumerate(METRICS):
        for i, (run, _) in enumerate(ROWS):
            d = R[run][key]
            v, c = d["value"] * sc_, np.array(d["ci"]) * sc_
            xx = i + (k - 1) * w
            ax.bar(xx, v, width=w * 0.92, color=col, edgecolor=ARMS["cfg3"]["color"] if run.startswith("a_cfg3") else col,
                   lw=2.2 if (run.startswith("a_cfg3") and mode == "slides") else (0.9 if run.startswith("a_cfg3") else 0), label=lab if i == 0 else None)
            ax.errorbar(xx, v, yerr=[[v - c[0]], [c[1] - v]], color=INK, capsize=3 if mode == "slides" else 1.2, lw=1 if mode == "slides" else 0.4)
            ax.text(xx, c[1] + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=base * 0.55)
    ax.axhline(50, color="#999999", ls=":", lw=1.2 if mode == "slides" else 0.5)
    ax.text(len(ROWS) - 0.45, 50.5, "split 50 = trivial", fontsize=base * 0.6, color="#666666", ha="right", va="bottom")
    ax.set_xticks(x, [lab for _, lab in ROWS], fontsize=base * 0.72)
    ax.set_ylabel("points (%), lower is better", fontsize=base * 0.8)
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=3, fontsize=base * 0.65)
    n = res["scopes"][SC]["n_images"]
    ax.set_title(f"Baselines on val without 084 ({n} images): a split near 50 hides which pair type fails", fontsize=base * 0.95)
    note(fig, "Source: report-assets Retinex baseline run (7c4eb85, addendum 6d0eef9), report_assets/retinex/eval/all80/results.json, scored read-only by the "
              "pipeline-study evaluation tool; τ* 0.30; 95 % image-bootstrap CIs. Retinex settings selected on train S (classic × 16 of Phase 7's 0.005; colour T_ρ at "
              "the loose end of its grid). Configuration 3 = Part M's 20k batch solve (parity with Stage 1's). Baseline rows only, never study arms.", base)
    return fig


files = figure("BL1_baselines_val_wo084", draw)
P.add("figure", "BL1_baselines_val_wo084",
      "Baselines on val without 084, split / shadow failure / material failure: " + "; ".join(
          f"{lab.split(chr(10))[0]} {R[run]['S']['value']:.1f} / {R[run]['ER_i@0.30']['value'] * 100:.1f} % / {R[run]['ER_m@0.30']['value'] * 100:.1f} %"
          for run, lab in ROWS) + ". Retinex is all-R-like: nearly every shadow pair fails and almost no material pair does.",
      files, [str(OUT / "retinex" / "eval" / "all80" / "results.json")])
P.write()
