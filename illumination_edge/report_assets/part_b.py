"""Part B: colour limits (alpha run 5b2e5a7; signed lightness 7d8b8a6; ISD recalibration 81eb8b2 / b139487).

B1 histogram of the per-image ISD-to-grey angle alpha_img (alpha run alpha_table).
B2 the material detector's blind spot: the registered score max(0, d_mu - 0.06 |d_par|) / sqrt(0.03^2 + T/2) for a pure
   lightness edge dm = c g gives c (sin a - 0.06 cos a) / 0.03 with no texture (METRICS "Three uses of alpha", item 0).
   Plotted analytically (a re-plot of the registered formula, not a new measurement), with the alpha distribution below.
B3 m false relaxation (frozen default) and colour AUC by alpha tercile and by the physics groups.
"""
import numpy as np

from ra_common import IE, Part, figure, new_fig, note, table, ordered_colors, INK, MUTED, pp, ci_pp

P = Part("B", "Colour limits")
A = "5b2e5a7"
r = P.json(IE / "alpha" / "results.json", A, "203f6090c8f4c3f29a1e5843d4b5f8f97822d9a1eb921afe8d8369389ddd0bd4")
sl = P.json(IE / "signed_lightness" / "results.json", "7d8b8a6", "569904972d8a3eb9f9250fc2001bcb91b59c01860ab6e20408bc7c977a554729")
AR = str(IE / "alpha" / "results.json")
tab = r["alpha_table"]
alpha = np.array([x["alpha"] for x in tab])
is38 = np.array([x["set"] == "38" for x in tab])
isval = np.array([x["split"] == "val" for x in tab])
BLIND = float(np.degrees(np.arctan(0.06)))  # 3.434
cuts = np.quantile(alpha, [1 / 3, 2 / 3])
n_blind = int((alpha <= BLIND).sum())
n_floor = int((alpha < 3.1).sum())
P.check("B images flagged at floor 3.1° (alpha run entry: 16)", 16, n_floor, 0)
P.check("B tercile cut 1 (entry 4.70°)", 4.70, cuts[0], 0.005)
P.check("B tercile cut 2 (entry 7.20°)", 7.20, cuts[1], 0.005)
P.notes.append(f"alpha_img (alpha run) = angle(component-wise median map ISD, grey): median {np.median(alpha):.2f}°, range "
               f"{alpha.min():.2f}–{alpha.max():.2f}°. The Sobel-base entry's 0.9–12.8° / median 6.0° is the angle of each image's "
               "mean ISD (a different estimator), so it is not compared. The signed-lightness run's tercile cut 7.19° comes from "
               f"per-image median per-pixel α (stored cuts {sl['alpha_terciles']['cuts_deg'][0]:.3f}° / {sl['alpha_terciles']['cuts_deg'][1]:.3f}°), "
               f"the alpha run's 7.20° from α_img ({cuts[0]:.3f}° / {cuts[1]:.3f}°): two definitions, not a mismatch.")


def hist_axes(ax, base, mode):
    bins = np.arange(0, 13.5, 0.5)
    ax.hist([alpha[~is38], alpha[is38]], bins=bins, stacked=True, color=["#7A4A0C", "#D9B46E"],
            label=["the 42", "the 38"], edgecolor="white", linewidth=1.2 if mode == "slides" else 0.5)
    ax.axvspan(0, BLIND, color="#000000", alpha=0.07, lw=0)
    ax.axvline(BLIND, color=INK, lw=1.5 if mode == "slides" else 0.8)
    for c in cuts:
        ax.axvline(c, color=MUTED, ls="--", lw=1.2 if mode == "slides" else 0.6)
    ax.set_xlim(0, 13.5)
    ax.set_ylabel("images")
    ax.legend(loc="upper right")


def draw_b1(mode, base):
    fig, ax = new_fig(mode)
    hist_axes(ax, base, mode)
    ymax = ax.get_ylim()[1]
    ax.text(BLIND - 0.1, ymax * 0.97, f"α ≤ 3.43°: {n_blind} of 80 images\n(material detector blind\nto pure lightness edges)",
            ha="right", va="top", fontsize=base * 0.8)
    ax.text(cuts[0], ymax * 0.6, f" tercile cut {cuts[0]:.2f}°", fontsize=base * 0.75, color="#555555")
    ax.text(cuts[1], ymax * 0.6, f" tercile cut {cuts[1]:.2f}°", fontsize=base * 0.75, color="#555555")
    ax.set_xlabel("per-image ISD-to-grey angle α (degrees)")
    ax.set_title(f"The map ISD lies close to grey: median α {np.median(alpha):.1f}° (range {alpha.min():.1f}–{alpha.max():.1f}°), 80 train + val images")
    note(fig, "Source: sobel-base 5b2e5a7, alpha/results.json alpha_table (α_img = angle of the median map ISD to grey).", base)
    return fig


files = figure("B1_alpha_histogram", draw_b1)
P.add("figure", "B1_alpha_histogram",
      f"Per-image ISD-to-grey angle α over the 80 train + val images: median {np.median(alpha):.1f}°, range {alpha.min():.1f}–"
      f"{alpha.max():.1f}°; {n_blind} images lie at α ≤ 3.43° (16 below the 3.1° floor); tercile cuts {cuts[0]:.2f}° / {cuts[1]:.2f}°.",
      files, [AR])

# ------------------------------------------------ B2 blind spot
a = np.linspace(0.01, 13.5, 1000)
rad = np.radians(a)
num = np.sin(rad) - 0.06 * np.cos(rad)  # per unit contrast
cmin = {lo: np.where(num > 0, lo * 0.03 / np.maximum(num, 1e-12), np.nan) for lo in (2, 4)}
c6 = 2 * 0.03 / (np.sin(np.radians(6)) - 0.06 * np.cos(np.radians(6)))
P.check("B blind spot: contrast needed at α = 6° (registration: 1.33 log units)", 1.33, c6, 0.01)


def draw_b2(mode, base):
    import matplotlib.pyplot as plt
    fig, (ax, ah) = new_fig(mode, 2, 1, sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    ax.plot(a, cmin[2], color=INK, label="score > 2 (coarse lo; fine NMS threshold)")
    ax.plot(a, cmin[4], color=INK, ls="--", label="score > 4 (coarse hi)")
    ax.axvspan(0, BLIND, color="#000000", alpha=0.07, lw=0)
    ax.axvline(BLIND, color=INK, lw=1.5 if mode == "slides" else 0.8)
    ax.text(BLIND / 2, 4.3, "invisible at\nany contrast\n(score = 0)", ha="center", va="top", fontsize=base * 0.8)
    ax.plot([6], [c6], marker="o", color=INK)
    ax.annotate(f"α 6°: c > {c6:.2f} log units", xy=(6, c6), xytext=(7.2, 2.6), fontsize=base * 0.8,
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1))
    ax.set_ylim(0, 4.5)
    ax.set_ylabel("lightness contrast c needed\n(log units, untextured)")
    ax.set_title("Material detector score for a pure lightness edge: c (sin α − 0.06 cos α) / 0.03, zero for α ≤ 3.43°")
    ax.legend(loc="upper right")
    hist_axes(ah, base, mode)
    ah.set_xlabel("ISD-to-grey angle α (degrees)")
    ah.text(BLIND + 0.1, ah.get_ylim()[1] * 0.9, f" {n_blind} images ≤ 3.43°", fontsize=base * 0.75, va="top")
    note(fig, "Source: registered formula (METRICS 'Three uses of α', item 0: D_mu = max(0, d_mu − 0.06|d_par|)/sqrt(0.03² + T/2), "
              "T = 0); α distribution: sobel-base 5b2e5a7 alpha/results.json.", base)
    return fig


files = figure("B2_material_blind_spot_vs_alpha", draw_b2)
P.add("figure", "B2_material_blind_spot_vs_alpha",
      f"The material detector's blind spot: a pure lightness edge scores c (sin α − 0.06 cos α) / 0.03 with no texture, so it "
      f"is invisible at any contrast for α ≤ 3.43° ({n_blind} of 80 images) and needs c > {c6:.2f} log units to pass lo = 2 at "
      "α = 6°; the image α distribution is drawn underneath.", files, [AR, "METRICS.md 'Three uses of the ISD-to-grey angle α' item 0 (formula)"])

# ------------------------------------------------ B3 by tercile
G = r["groups"]
rep_t = {"T1 < 4.70": (56.4, 0.796), "T2 4.70-7.20": (47.3, 0.807), "T3 >= 7.20": (38.5, 0.876)}
rep_p = {"< 3.1": (49.0, 0.758, 92.9), "3.1-6": (59.6, 0.818, 96.6), ">= 6": (40.4, 0.858, 91.6)}
for k, (fr, auc) in rep_t.items():
    P.check(f"B tercile {k} m false relaxation", fr, G["tercile"][k]["m_false_relax"]["v"], 0.05, 100)
    P.check(f"B tercile {k} colour AUC (all)", auc, G["tercile"][k]["colour_auc_all"], 0.0005)
for k, (fr, auc, rec) in rep_p.items():
    P.check(f"B physics {k} m false relaxation", fr, G["physics"][k]["m_false_relax"]["v"], 0.05, 100)
    P.check(f"B physics {k} colour AUC (all)", auc, G["physics"][k]["colour_auc_all"], 0.0005)
    P.check(f"B physics {k} i recall", rec, G["physics"][k]["i_recall"]["v"], 0.05, 100)
rows = []
for grp, lab in (("tercile", "α tercile"), ("physics", "physics group")):
    for k, g in G[grp].items():
        rows.append([lab, k.replace(">=", "≥").replace("-", "–") + "°", g["n_images"], f"{g['n_42']} / {g['n_38']}", g["n_val"],
                     f"{g['n_i']} / {g['n_m']}", f"{g['m_false_relax']['v'] * 100:.1f} {ci_pp(g['m_false_relax']['ci']).replace('+', '')}",
                     f"{g['i_recall']['v'] * 100:.1f} {ci_pp(g['i_recall']['ci']).replace('+', '')}",
                     f"{g['colour_auc_all']:.3f}", f"{g['colour_auc_val']:.3f}"])
sp = r["spearman_alpha_mfr"]


def ci3s(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


notes_b3 = ["Source: sobel-base 5b2e5a7, alpha/results.json groups. Colour AUC = i vs m of the Sobel-base colour logistic; no CI stored for it.",
            f"Spearman(α_img, per-image m false relaxation): all 80 {sp['all80']['rho']:+.3f} {ci3s(sp['all80']['ci'])}; the 42 "
            f"{sp['the42']['rho']:+.3f} {ci3s(sp['the42']['ci'])}; the 38 {sp['the38']['rho']:+.3f} {ci3s(sp['the38']['ci'])}.",
            "Scope: the groups pool all 80 images (the run's grouping); no per-group val-without-084 split is stored. 084 (α 8.3°) is in the top tercile."]
P.check("B Spearman all 80 (entry −0.302)", -0.302, sp["all80"]["rho"], 0.0005)
P.check("B Spearman the 42 (entry −0.431)", -0.431, sp["the42"]["rho"], 0.0005)
files = table("B3_alpha_groups", ["grouping", "α", "images", "the 42 / the 38", "val images", "i / m pairs",
                                  "m false relaxation % [CI]", "i recall % [CI]", "colour AUC (all 80)", "colour AUC (val)"], rows,
              "Frozen default by α group (all 80 images; CIs = image bootstrap)", notes_b3)
P.add("table", "B3_alpha_groups",
      "By α tercile (< 4.70°, 4.70–7.20°, ≥ 7.20°): m false relaxation 56.4 / 47.3 / 38.5 % and colour AUC 0.796 / 0.807 / 0.876 "
      "(all 80); by physics group (< 3.1°, 3.1–6°, ≥ 6°) 49.0 / 59.6 / 40.4 % and 0.758 / 0.818 / 0.858. Spearman(α, m false "
      "relaxation) −0.30 [−0.50, −0.09] on all 80, −0.43 in the 42, −0.24 (CI spans 0) in the 38.", files, [AR])

T = list(G["tercile"].items())


def draw_b3(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2)
    x = np.arange(3)
    labs = ["< 4.70°", "4.70–7.20°", "≥ 7.20°"]
    col = ordered_colors(3)
    for i, (k, g) in enumerate(T):
        v, c = g["m_false_relax"]["v"] * 100, np.array(g["m_false_relax"]["ci"]) * 100
        a1.bar(i, v, color=col[i], width=0.6)
        a1.errorbar(i, v, yerr=[[v - c[0]], [c[1] - v]], color=INK, capsize=8 if mode == "slides" else 3, lw=1.5 if mode == "slides" else 0.8)
        a1.text(i, c[1] + 1.5, f"{v:.1f} %", ha="center", fontsize=base * 0.85)
        a2.plot(i, g["colour_auc_all"], marker="o", color=col[i], ls="none", markersize=14 if mode == "slides" else 6, label="all 80" if i == 0 else None)
        a2.plot(i, g["colour_auc_val"], marker="o", mfc="white", mec=col[i], ls="none", markersize=14 if mode == "slides" else 6, mew=2, label="val only" if i == 0 else None)
        a2.text(i + 0.12, g["colour_auc_all"], f"{g['colour_auc_all']:.3f}", va="center", fontsize=base * 0.8)
    for a in (a1, a2):
        a.set_xticks(x, labs)
        a.set_xlabel("per-image α tercile")
    a1.set_ylim(0, 75)
    a1.set_ylabel("m false relaxation, frozen default (%)")
    a1.set_title("More m pairs relaxed at low α")
    a2.set_ylim(0.75, 0.9)
    a2.set_ylabel("colour AUC (i vs m)")
    a2.set_title("Colour separates i from m better at high α")
    a2.legend(loc="upper left")
    fig.suptitle("Frozen default by per-image α tercile (all 80 images; m false relaxation with image-bootstrap CI)")
    note(fig, f"Source: sobel-base 5b2e5a7, alpha/results.json groups.tercile. Spearman(α, m false relaxation): all 80 {sp['all80']['rho']:+.2f} "
              f"{ci3s(sp['all80']['ci'])}; the 42 {sp['the42']['rho']:+.2f}; the 38 {sp['the38']['rho']:+.2f} (CI spans 0). Colour AUC: no CI stored.", base)
    return fig


files = figure("B3_alpha_tercile_mfr_auc", draw_b3)
P.add("figure", "B3_alpha_tercile_mfr_auc",
      "By α tercile, the frozen default's m false relaxation falls 56.4 → 47.3 → 38.5 % while the colour AUC rises 0.796 → "
      "0.807 → 0.876 (all 80; val only 0.805 / 0.820 / 0.870).", files, [AR])
P.write()
