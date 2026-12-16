"""Part D: material detector (cone sweep 5fb5395; material trace + region sweep 019e143; rescue run bc214d5; shadow
guards 7976088; thin veto f85d274). Re-plots stored results.json values."""
import numpy as np

from ra_common import IE, Part, figure, new_fig, note, table, ordered_colors, SCOPE_STYLE, SCOPE_NAMES, INK, MUTED, pp, ci_pp

P = Part("D", "Material detector")
cone = P.json(IE / "cone_sweep" / "results.json", "5fb5395", "e6eaa37eb411949af0abb7a9ce9aa021bb23233ede826b7a1a1fb1d6f20555ab")
tr = P.json(IE / "material_trace" / "results.json", "019e143", "39e7e1d4a29e41e9617ba39193f6169afd85fa7f6bc286ff562e5232b044bee0")
tv = P.json(IE / "thin_veto" / "results.json", "f85d274", "ca6a48498ec85a3592f7")
mv = P.json(IE / "material_variants" / "results.json", "bc214d5", "58d0cddf0167237e739c")
sg = P.json(IE / "shadow_guards" / "results.json", "7976088", "0c01fca5c324f0e8d938")
S_CONE, S_TR, S_TV = (str(IE / d / "results.json") for d in ("cone_sweep", "material_trace", "thin_veto"))
S_MV, S_SG = str(IE / "material_variants" / "results.json"), str(IE / "shadow_guards" / "results.json")

# ------------------------------------------------ D1 cone sweep trade-off
PHI = [1.0, 1.5, 2.0, 2.5, 3.0, 3.43]
rep = {1.0: {"train": (-6.1, -6.7), "val": (-4.4, -4.5), "val_without_084": (-5.1, -4.9)},
       1.5: {"train": (-3.8, -5.2), "val": (-2.3, -4.8), "val_without_084": (-3.4, -5.3)},
       2.0: {"train": (-2.1, -3.9), "val": (-0.9, -3.5), "val_without_084": (-1.5, -3.6)},
       2.5: {"train": (-1.0, -2.4), "val": (0.2, -2.2), "val_without_084": (-0.2, -2.5)},
       3.0: {"train": (-0.7, -1.1), "val": (0.0, -0.8), "val_without_084": (0.0, -0.8)}}


def cone_pt(phi, sc):
    key = f"phi{phi:.1f}_h1.0" if phi != 3.43 else "phi3.43_h1.0"
    s = cone["settings"][key]["scopes"][sc]
    return s["d_recall"], s["d_false_relax"]


for phi, d in rep.items():
    for sc, (dr, df) in d.items():
        r_, f_ = cone_pt(phi, sc)
        P.check(f"D cone φ{phi} {sc} Δ i recall", dr, r_["v"], 0.05, 100)
        P.check(f"D cone φ{phi} {sc} Δ m false relaxation", df, f_["v"], 0.05, 100)


def draw_d1(mode, base):
    fig, ax = new_fig(mode)
    ms = 13 if mode == "slides" else 5.5
    for sc in ("train", "val_without_084", "val"):
        st = SCOPE_STYLE[sc]
        xs, ys = [], []
        for phi in PHI:
            r_, f_ = cone_pt(phi, sc)
            xs.append(f_["v"] * 100), ys.append(r_["v"] * 100)
        ax.plot(xs, ys, color=st["color"], lw=1.6 if mode == "slides" else 0.8, zorder=1)
        ax.plot(xs, ys, ls="none", marker="o", mfc=st["mfc"], mec=st["mec"], ms=ms, mew=2 if mode == "slides" else 0.9, label=st["label"], zorder=3)
        if sc == "val_without_084":
            for phi, x, y in zip(PHI, xs, ys):
                r_, f_ = cone_pt(phi, sc)
                ax.errorbar(x, y, xerr=[[x - f_["ci"][0] * 100], [f_["ci"][1] * 100 - x]], yerr=[[y - r_["ci"][0] * 100], [r_["ci"][1] * 100 - y]],
                            color=INK, alpha=0.35, lw=1 if mode == "slides" else 0.5, zorder=2)
                ax.annotate(f"φ {phi:g}°" + (" (current)" if phi == 3.43 else ""), (x, y), textcoords="offset points",
                            xytext=(12, -22) if mode == "slides" else (5, -9), fontsize=base * 0.8)
    lim = [-8, 1]
    ax.plot([-8, 0], [-8, 0], color=MUTED, ls=":", lw=1.2 if mode == "slides" else 0.6)
    ax.plot([-8, 0], [-4, 0], color=MUTED, ls="--", lw=1.2 if mode == "slides" else 0.6)
    ax.text(-7.6, -7.1, "1 : 1", color=MUTED, fontsize=base * 0.8)
    ax.text(-7.6, -3.4, "1 : 2", color=MUTED, fontsize=base * 0.8)
    ax.set_xlim(*lim), ax.set_ylim(-7.5, 1)
    ax.axhline(0, color="#999999", lw=0.8), ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("Δ m false relaxation (pp; left is better)")
    ax.set_ylabel("Δ i recall (pp; up is better)")
    ax.set_title("Narrowing the material detector's ISD cone: i recall traded for m separation (h = 1, against φ 3.43°)")
    ax.legend(loc="upper left")
    note(fig, "Source: sobel-base 5fb5395, cone_sweep/results.json settings.phi*_h1.0. Bars: image-bootstrap CIs (val without 084).", base)
    return fig


files = figure("D1_cone_sweep_tradeoff", draw_d1)
P.add("figure", "D1_cone_sweep_tradeoff",
      "Cone sweep: narrowing φ from 3.43° trades i recall for m false relaxation at about 1 : 2 at φ 2–2.5° (val without 084 "
      "−1.5 / −3.6 pp at 2.0°, −0.2 / −2.5 at 2.5°) and about 1 : 1 at φ 1° (−5.1 / −4.9); train lies on the same curve.",
      files, [S_CONE])
rows = []
for phi in PHI[:-1]:
    row = [f"{phi:g}°"]
    for sc in ("train", "val_without_084", "val", "the42", "the38"):
        r_, f_ = cone_pt(phi, sc)
        row.append(f"{pp(r_['v'])} / {pp(f_['v'])}")
    rows.append(row)
files = table("D1_cone_sweep_table", ["φ", "train", "val without 084", "val with 084", "the 42", "the 38"], rows,
              "Cone sweep (h = 1): Δ i recall / Δ m false relaxation, pp against the current cone φ 3.43°",
              ["Source: sobel-base 5fb5395, cone_sweep/results.json. CIs in the source tables.md; on val the Δ false-relaxation CI excludes 0 for φ ≤ 2.5°."])
P.add("table", "D1_cone_sweep_table", "Cone sweep numbers behind D1, all five scopes.", files, [S_CONE])

# ------------------------------------------------ D2 stage attribution
STAGES = ["1 cone", "2 texture", "3 below thresholds /\nno support", "4 NMS", "5 component < 10", "6 H35-SB", "7 material > 2 px\nfrom the step"]
att = tr["attribution"]
rep_att = {"now": [0, 0, 48.1, 2.0, 6.3, 1.0, 42.6], "2.0": [0, 0, 39.8, 2.1, 8.6, 1.6, 47.8]}
for cone_k, vals in rep_att.items():
    for i, v in enumerate(vals):
        P.check(f"D attribution {cone_k} stage {i + 1}", v, att[cone_k]["all80"]["missed m"][str(i + 1)]["share"], 0.05, 100)
P.check("D attribution n (current)", 1209, att["now"]["all80"]["missed m"]["n"], 0)
P.check("D attribution n (2.0°)", 1110, att["2.0"]["all80"]["missed m"]["n"], 0)


def draw_d2(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2, sharey=True)
    y = np.arange(7)[::-1]
    col = ordered_colors(2)
    h = 0.38
    for a, scopes, ttl in ((a1, [("all80", "missed m", "all 80"), ("all80", "missed m, strict", "all 80, strict subset")], "Current cone (φ 3.43°)"),
                           (a2, [("the42", "missed m", "the 42"), ("the38", "missed m", "the 38")], "Current cone, by set")):
        for j, (sc, key, lab) in enumerate(scopes):
            d = att["now"][sc][key]
            v = [d[str(i + 1)]["share"] * 100 for i in range(7)]
            a.barh(y + (h / 2 if j == 0 else -h / 2), v, height=h, color=col[j], label=f"{lab} (n = {d['n']})")
            for yy, vv in zip(y, v):
                a.text(vv + 0.8, yy + (h / 2 if j == 0 else -h / 2), f"{vv:.1f}", va="center", fontsize=base * 0.7)
        a.set_title(ttl)
        a.set_xlim(0, 75)
        a.set_xlabel("share of missed m pairs (%)")
        a.legend(loc="upper right")
        a.grid(axis="y", visible=False)
    a1.set_yticks(y, STAGES)
    d20 = att["2.0"]["all80"]["missed m"]
    fig.suptitle("Where missed m pairs fail: first failing stage of the furthest-progressing band pixel")
    note(fig, f"Source: sobel-base 019e143, material_trace/results.json attribution. At φ 2.0° (n = {d20['n']}): stage 3 {d20['3']['share'] * 100:.1f} %, "
              f"stage 7 {d20['7']['share'] * 100:.1f} %. Stages 1–2 never decide (cone suppression shows up as a reduced gap, stage 3).", base)
    return fig


files = figure("D2_missed_m_stage_attribution", draw_d2)
P.add("figure", "D2_missed_m_stage_attribution",
      "Missed m pairs (all 80, n = 1,209): 48.1 % stop below threshold / without coarse support (stage 3) and 42.6 % have "
      "material more than 2 px from the relaxing step (stage 7); the strict subset is 62.4 / 30.8 %, the 42 leans to stage 3 "
      "(52.2 %) and the 38 to stage 7 (54.1 %).", files, [S_TR])
rows = []
for i in range(7):
    row = [STAGES[i].replace("\n", " ")]
    for ck, sc, key in (("now", "all80", "missed m"), ("now", "all80", "missed m, strict"), ("now", "the42", "missed m"), ("now", "the38", "missed m"), ("2.0", "all80", "missed m")):
        row.append(f"{att[ck][sc][key][str(i + 1)]['share'] * 100:.1f}")
    rows.append(row)
rows.append(["n"] + [str(att[ck][sc][key]["n"]) for ck, sc, key in (("now", "all80", "missed m"), ("now", "all80", "missed m, strict"), ("now", "the42", "missed m"), ("now", "the38", "missed m"), ("2.0", "all80", "missed m"))])
files = table("D2_missed_m_stage_attribution", ["stage", "all 80 (current)", "all 80 strict", "the 42", "the 38", "all 80 at φ 2.0°"], rows,
              "Missed m pairs by first failing stage (% of missed m)", ["Source: sobel-base 019e143, material_trace/results.json attribution."])
P.add("table", "D2_missed_m_stage_attribution", "Stage attribution numbers behind D2.", files, [S_TR])

# ------------------------------------------------ D3 single-stage relaxations
RL = [("cap_median", "texture cap at the median"), ("cap_p75", "texture cap at P75"), ("hyst_x0.75", "hysteresis × 0.75"),
      ("hyst_x0.5", "hysteresis × 0.5"), ("minlen_7", "minimum length 7"), ("minlen_5", "minimum length 5"),
      ("tol_3", "subtraction tolerance 3 px"), ("tol_4", "subtraction tolerance 4 px")]
rep_rl = {"cap_median": {"train": (-0.6, -2.6), "val": (-0.7, -2.9)}, "cap_p75": {"train": (-0.2, -1.4), "val": (0.2, -1.3)},
          "hyst_x0.75": {"train": (-1.1, -2.7), "val": (-0.7, -2.1)}, "hyst_x0.5": {"train": (-3.1, -4.5), "val": (-3.0, -3.8)},
          "tol_3": {"train": (-1.3, -4.5), "val": (-3.0, -5.4), "val_without_084": (-0.9, -5.3)},
          "tol_4": {"train": (-2.6, -7.5), "val": (-6.6, -9.4), "val_without_084": (-2.4, -8.5)}}
for k, d in rep_rl.items():
    for sc, (dr, df) in d.items():
        P.check(f"D relax {k} {sc} Δ recall", dr, tr["relax"][k][sc]["d_recall"]["v"], 0.05, 100)
        P.check(f"D relax {k} {sc} Δ FR", df, tr["relax"][k][sc]["d_false_relax"]["v"], 0.05, 100)
rows = []
for k, lab in RL:
    row = [lab]
    for sc in ("train", "val_without_084", "val"):
        s = tr["relax"][k][sc]
        row += [f"{pp(s['d_recall']['v'])} {ci_pp(s['d_recall']['ci'])}", f"{pp(s['d_false_relax']['v'])} {ci_pp(s['d_false_relax']['ci'])}"]
    s = tr["relax"][k]["train"]
    row += [f"{s['recovered']['v'] * 100:.1f}", f"{s['new_false']['v'] * 100:.1f}"]
    rows.append(row)
files = table("D3_single_stage_relaxations",
              ["relaxation", "train Δ i recall", "train Δ m FR", "val w/o 084 Δ i recall", "val w/o 084 Δ m FR", "val Δ i recall", "val Δ m FR",
               "train recovered misses %", "train new false material %"], rows,
              "Single-stage relaxations of the material detector (pp against frozen; [CI] image bootstrap)",
              ["Source: sobel-base 019e143, material_trace/results.json relax. FR = m false relaxation (lower is better).",
               "Subtraction tolerances change no material, so their recovered / new-false shares are 0 by construction.",
               "With 084 the 4 px tolerance costs −6.6 pp of i recall on val against −2.4 without it (084's handrail shadows)."])
P.add("table", "D3_single_stage_relaxations",
      "Single-stage relaxations: the subtraction tolerance is the largest lever (4 px: train −2.6 / −7.5 pp, val without 084 "
      "−2.4 / −8.5, val with 084 −6.6 / −9.4, Δ i recall / Δ m false relaxation); the texture cap at the median gives −0.6 / −2.6 "
      "(train) and recovers 17.9 % of misses; minimum length moves ≤ 0.4.", files, [S_TR],
      flag084="Tolerance 3 / 4 px: the i-recall cost on val is −3.0 / −6.6 with 084 but −0.9 / −2.4 without it.")

# ------------------------------------------------ D4 thin veto comparison
TVA = [("tol4_cap", "tolerance 4 px + cap"), ("veto_w8_stageA", "+ stage-A veto (w 8)"), ("tol4_cap_g3w8", "+ dark-thin-band guard (G3, w 8)")]
rep_tv = {"tol4_cap": (8.5, 9.0, 3.3), "veto_w8_stageA": (8.2, 7.8, 6.6), "tol4_cap_g3w8": (5.7, 4.9, 6.5)}
rep_thin = {"tol4_cap": (6.1, 8.4, 32.3), "veto_w8_stageA": (6.1, 8.4, 17.7), "tol4_cap_g3w8": (2.6, 6.5, 7.9)}
SC3 = ("train", "val_without_084", "val")
for k, v in rep_tv.items():
    for sc, x in zip(SC3, v):
        P.check(f"D thin veto {k} {sc} net", x, tv["configs"][k]["scopes"][sc]["net"]["v"], 0.05, 100)
    for sc, x in zip(SC3, rep_thin[k]):
        P.check(f"D thin veto {k} {sc} thin erased %", x, tv["configs"][k]["scopes"][sc]["thin"]["share"], 0.05, 100)
rows = []
for k, lab in TVA:
    row = [lab]
    for sc in SC3:
        s = tv["configs"][k]["scopes"][sc]
        hold = "holds" if s["net"]["ci"][0] > 0 else "does not hold"
        row.append(f"{pp(s['net']['v'])} {ci_pp(s['net']['ci'])} ({hold})" if sc != "train" else f"{pp(s['net']['v'])} {ci_pp(s['net']['ci'])}")
    for sc in SC3:
        s = tv["configs"][k]["scopes"][sc]
        row.append(f"{s['thin']['share'] * 100:.1f} ({s['thin']['erased']}/{s['thin']['n']})")
    s = tv["configs"][k]["scopes"]["train"]
    row.append(pp(s["giveback"]["v"]))
    row += [pp(tv["configs"][k]["scopes"][sc]["net"]["v"]) for sc in ("the42", "the38")]
    rows.append(row)
for sc in ("the42", "the38"):
    pass
files = table("D4_thin_veto_comparison",
              ["arm", "net train", "net val without 084", "net val with 084", "thin shadows erased train %", "erased val w/o 084 %",
               "erased val %", "m give-back train (pp)", "net the 42", "net the 38"], rows,
              "Thin-shadow veto: tolerance 4 px + texture cap, and the two ways of protecting thin shadows (pp against frozen)",
              ["Source: sobel-base f85d274, thin_veto/results.json (tol4_cap, veto_w8_stageA, tol4_cap_g3w8; G3 from the shadow-guard run 7976088).",
               "net = Δ i recall − Δ m false relaxation; holds = CI excludes 0. Thin = i pairs with β ≥ 0.5, W ≤ 10 relaxed by frozen.",
               "Val with 084 changes the reading: tolerance 4 + cap holds without 084 (+9.0) but not with it (+3.3 [−6.0, +10.8]); both protections hold in both."])
P.add("table", "D4_thin_veto_comparison",
      "Thin-veto comparison: tolerance 4 + cap nets +8.5 train / +9.0 val without 084 / +3.3 val with 084 (not holding) and "
      "erases 32.3 % of val thin shadows; adding the stage-A veto gives +8.2 / +7.8 / +6.6 (holds with and without 084, "
      "erasure 17.7 %); the dark-thin-band guard G3 gives +5.7 / +4.9 / +6.5 (erasure 7.9 %).", files, [S_TV],
      flag084="Tolerance 4 + cap holds without 084 but not with it; the stage-A veto and G3 hold in both.")


def draw_d4(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
    y = np.arange(3)[::-1]
    ms = 13 if mode == "slides" else 5.5
    offs = {"train": 0.22, "val_without_084": 0.0, "val": -0.22}
    for yy, (k, lab) in zip(y, TVA):
        for sc in SC3:
            s = tv["configs"][k]["scopes"][sc]
            st = SCOPE_STYLE[sc]
            x, c = s["net"]["v"] * 100, np.array(s["net"]["ci"]) * 100
            a1.errorbar(x, yy + offs[sc], xerr=[[x - c[0]], [c[1] - x]], fmt="o", mfc=st["mfc"], mec=st["mec"], color=st["color"], ms=ms,
                        capsize=6 if mode == "slides" else 2, lw=1.6 if mode == "slides" else 0.7, label=st["label"] if yy == 2 else None)
            a1.text(c[1] + 0.4, yy + offs[sc], f"{x:+.1f}".replace("-", "−"), va="center", fontsize=base * 0.7)
            th = s["thin"]["share"] * 100
            a2.barh(yy + offs[sc], th, height=0.2, color=st["mfc"], edgecolor=st["mec"], lw=1.2 if mode == "slides" else 0.5)
            a2.text(th + 0.6, yy + offs[sc], f"{th:.1f}", va="center", fontsize=base * 0.7)
    a1.axvline(0, color="#888888", lw=1)
    a1.set_yticks(y, [lab for _, lab in TVA])
    a1.set_xlabel("pair-level net against frozen (pp)")
    a1.set_title("Net (95 % CI)")
    a1.legend(loc="lower left")
    a2.set_yticks(y, [""] * 3)
    a2.set_xlabel("thin-shadow i pairs erased (%)")
    a2.set_title("Thin shadows erased")
    a2.set_xlim(0, 40)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    fig.suptitle("Tolerance 4 px + texture cap: 084 decides whether it holds; the stage-A veto holds in both scopes")
    note(fig, "Source: sobel-base f85d274, thin_veto/results.json (G3 = the shadow-guard run's dark-thin-band guard, 7976088). "
              "Thin = β ≥ 0.5, W ≤ 10 i pairs relaxed by frozen.", base)
    return fig


files = figure("D4_thin_veto_comparison", draw_d4)
P.add("figure", "D4_thin_veto_comparison",
      "Thin-veto comparison with and without 084: tolerance 4 + cap +9.0 [+6.1, +11.6] without 084 but +3.3 [−6.0, +10.8] with "
      "it (32.3 % of val thin shadows erased, mostly 084); + stage-A veto +7.8 / +6.6 (17.7 %); + dark-thin-band guard +4.9 / "
      "+6.5 (7.9 %).", files, [S_TV], flag084="Tolerance 4 + cap holds without 084 but not with it.")
P.write()
