"""Part F: alignment. The cos^n theta falloff (analytic, n = 30 / 100 / 460) and the softened-alignment trend
(confidence-sub 916cdac: AUC and 084 upper-rail relaxation against n)."""
import numpy as np

from ra_common import ARMS, WT, Part, figure, new_fig, note, table, ordered_colors, SCOPE_STYLE, INK, MUTED, f3, ci3

P = Part("F", "Alignment")
SA = WT["confsub"] / "illumination_edge" / "outputs" / "soft_align" / "results.json"
sa = P.json(SA, "916cdac", "57a7b9d4d8a745204f57")
alpha_r = P.json(WT["sobel"] / "illumination_edge" / "outputs" / "alpha" / "results.json", "5b2e5a7", "203f6090c8f4c3f29a1e5843d4b5f8f97822d9a1eb921afe8d8369389ddd0bd4")
med_alpha = float(np.median([x["alpha"] for x in alpha_r["alpha_table"]]))
NS = [30, 100, 460]
half = {n: float(np.degrees(np.arccos(0.5 ** (1 / n)))) for n in NS}
for n, v in zip(NS, (12.3, 6.7, 3.1)):
    P.check(f"F half-weight angle n {n}", v, half[n], 0.05)


def draw_f1(mode, base):
    fig, ax = new_fig(mode)
    th = np.linspace(0, 20, 801)
    cols = ordered_colors(3)
    for n, c, ls in zip(NS, cols, ("-", "--", "-.")):
        ax.plot(th, np.cos(np.radians(th)) ** n, color=c, ls=ls, label=rf"$\cos^{{{n}}}\theta$ (half weight at {half[n]:.1f}°)")
        ax.plot([half[n], half[n]], [0, 0.5], color=c, ls=":", lw=1.2 if mode == "slides" else 0.6)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1 if mode == "slides" else 0.5)
    ax.axvline(med_alpha, color=INK, lw=1.4 if mode == "slides" else 0.7)
    vals = ", ".join(f"n {n}: {np.cos(np.radians(med_alpha)) ** n:.2f}" for n in NS)
    ax.text(med_alpha + 0.25, 0.93, f"median image α {med_alpha:.1f}°:\na pure lightness edge sits near θ ≈ α\nweight there: {vals}",
            fontsize=base * 0.75, va="top")
    ax.set_xlim(0, 20), ax.set_ylim(0, 1.03)
    ax.set_xlabel("angle θ between the colour change and the ISD (degrees)")
    ax.set_ylabel("alignment weight g = cosⁿθ")
    ax.set_title("cosⁿθ alignment: a steeper n rejects lightness edges, and mis-mapped shadows too")
    ax.legend(loc="upper right")
    note(fig, "Analytic curves (METRICS 'Continuous Sobel-base relaxation' and 'Softened alignment' define g = cosⁿθ); median α from sobel-base 5b2e5a7 alpha/results.json.", base)
    return fig


files = figure("F1_cos_n_falloff", draw_f1)
P.add("figure", "F1_cos_n_falloff",
      f"Alignment weight cosⁿθ for n = 30, 100, 460: half weight at 12.3°, 6.7° and 3.1°; at the median image α ({med_alpha:.1f}°), "
      f"where a pure lightness edge sits, the weight is {np.cos(np.radians(med_alpha)) ** 30:.2f} / {np.cos(np.radians(med_alpha)) ** 100:.2f} / "
      f"{np.cos(np.radians(med_alpha)) ** 460:.2f}.", files, ["analytic", str(WT["sobel"] / "illumination_edge" / "outputs" / "alpha" / "results.json")])

TR = [t for t in sa["trend"] if isinstance(t["g"], int)]
REF = {t["g"]: t for t in sa["trend"] if not isinstance(t["g"], int)}
rep = {1: (0.799, 0.791, 0.717, 0.44, 0.74), 10: (0.812, 0.803, 0.736, 0.37, 0.64), 30: (0.822, 0.813, 0.747, 0.29, 0.56),
       100: (0.833, 0.824, 0.760, 0.17, 0.45), 460: (0.834, 0.828, 0.767, 0.06, 0.26)}
for t in TR:
    r = rep[t["g"]]
    for k, sc in enumerate(("train", "val_without_084", "val")):
        P.check(f"F trend g{t['g']} AUC {sc}", r[k], t["auc"][sc], 0.0005)
    P.check(f"F trend g{t['g']} rail i", r[3], t["rail_i"], 0.005)
    P.check(f"F trend g{t['g']} rail m", r[4], t["rail_m"], 0.005)
lab = {1: "none (g = 1)", 10: "10", 30: "30", 100: "100", 460: "460*"}


def ci_of(tid, sc):
    try:
        return sa["results"][tid][sc]["plain"]["auc"]["ci"]
    except KeyError:
        return None


rows = []
for t in TR + [REF["cont_ref_cand_soft3"], REF["disc_capveto_D4_s1.0_coarse_sd3"]]:
    name = lab.get(t["g"], {"cont_ref_cand_soft3": "previous continuous reference (Sobel continuous)",
                            "disc_capveto_D4_s1.0_coarse_sd3": "discrete + confidence"}.get(t["g"], t["g"]))
    rows.append([name, t["id"]] + [f"{f3(t['auc'][sc])} {ci3(ci_of(t['id'], sc))}" for sc in ("val_without_084", "val", "train")]
                + [f"{t['rail_i']:.2f}", f"{t['rail_m']:.2f}"])
files = table("F2_softened_alignment_trend",
              ["alignment exponent n", "configuration", "AUC val without 084", "AUC val with 084", "AUC train", "084 upper rail i (mean max relaxation)", "084 upper rail m"],
              rows, "Softened alignment on the continuous base (σ 0.05, frozen normaliser, D0 2, σd 2): AUC and 084's rail",
              ["Source: confidence-sub 916cdac, soft_align/results.json trend (CIs from results). * n = 460 is information only (registered grid: none, 10, 30, 100).",
               "Val with 084 changes the size, not the direction: AUC rises with n in all three scopes; on 084's rail, softer alignment relaxes the i pairs (0.06 → 0.44) and the m pairs (0.26 → 0.74) about equally fast."])
P.add("table", "F2_softened_alignment_trend",
      "Softened alignment: AUC falls as alignment softens (val without 084 0.828 at n 460, 0.824 at 100, 0.813 at 30, 0.803 at 10, 0.791 "
      "with none; val with 084 0.767 → 0.717); 084's rail i relaxation rises 0.06 → 0.44 but rail m rises 0.26 → 0.74.", files, [str(SA)])


def draw_f2(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2)
    x = np.arange(len(TR))
    ms = 12 if mode == "slides" else 5
    for sc in ("train", "val_without_084", "val"):
        st = SCOPE_STYLE[sc]
        y = [t["auc"][sc] for t in TR]
        a1.plot(x, y, color=st["color"], marker="o", mfc=st["mfc"], mec=st["mec"], ms=ms, label=st["label"])
    for key, arm in (("disc_capveto_D4_s1.0_coarse_sd3", "dconf"), ("cont_ref_cand_soft3", "cont")):
        v = REF[key]["auc"]["val_without_084"]
        a1.axhline(v, color=ARMS[arm]["color"], ls=ARMS[arm]["ls"], lw=2 if mode == "slides" else 0.9)
        a1.text(x[0] - 0.1, v + 0.002, f"{ARMS[arm]['name']} (val w/o 084) {v:.3f}", color=INK, fontsize=base * 0.7)
    a1.set_xticks(x, [lab[t["g"]] for t in TR])
    a1.set_xlabel("alignment exponent n (softer ←)")
    a1.set_ylabel("i-vs-m AUC")
    a1.set_ylim(0.70, 0.88)
    a1.set_title("AUC falls as alignment softens")
    a1.legend(loc="lower right")
    for key, mk, name in (("rail_i", "o", "rail i pairs (should relax)"), ("rail_m", "s", "rail m pairs (should not)")):
        a2.plot(x, [t[key] for t in TR], color=INK, marker=mk, ms=ms, ls="-" if key == "rail_i" else "--", label=name)
    a2.set_xticks(x, [lab[t["g"]] for t in TR])
    a2.set_xlabel("alignment exponent n (softer ←)")
    a2.set_ylabel("084 upper rail: mean max relaxation")
    a2.set_ylim(0, 0.85)
    a2.set_title("084's rail: shadows and paint relax together")
    a2.legend(loc="upper right")
    fig.suptitle("Softened alignment on the continuous base does not let confidence take over the separation")
    note(fig, "Source: confidence-sub 916cdac, soft_align/results.json trend (σ 0.05, frozen, D0 2, σd 2). n = 460 information only.", base)
    return fig


files = figure("F2_softened_alignment_trend", draw_f2)
P.add("figure", "F2_softened_alignment_trend",
      "Softened-alignment trend: AUC against n (val without 084 0.791 → 0.828 from none to 460; val with 084 0.717 → 0.767; train "
      "0.799 → 0.834) and 084's upper-rail mean max relaxation (i 0.44 → 0.06, m 0.74 → 0.26); discrete + confidence (0.866) "
      "and the previous continuous reference (0.828) as lines.", files, [str(SA)])
P.write()
