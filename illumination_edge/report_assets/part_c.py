"""Part C: the six registered negative tests (adeba50, 180b2db, 7d8b8a6, 81eb8b2, b139487, 7b03324).

One summary table (what each tested, its registered primary comparison, delta with CI in val without 084 and val with
084, reading, takeaway) and a forest plot of the deltas. Values are read from each run's stored results.json; the
numbers quoted in the results entries are checked against them.
"""
import numpy as np

from ra_common import IE, Part, figure, new_fig, note, table, INK, f3, ci3, pp, ci_pp

P = Part("C", "Six registered negative tests")
ep = P.json(IE / "edge_profile" / "results.json", "adeba50", "75678ab95910fe5222cf383f2229f312fb5f897e709421075c7dc8a788992391")
ep2 = P.json(IE / "edge_profile_v2" / "results.json", "180b2db", "cdfd40f5d2b99e1463e7b68ef001d45a30001f397223105b94643be7c845322c")
sl = P.json(IE / "signed_lightness" / "results.json", "7d8b8a6", "569904972d8a3eb9f9250fc2001bcb91b59c01860ab6e20408bc7c977a554729")
it = P.json(IE / "isd_texture" / "results.json", "81eb8b2", "9b81bf4956dcd8bb6efe3567467621625f8d2eb9aacbddcb134039f3db9133ae")
si = P.json(IE / "shadow_isd" / "results.json", "b139487", "03a777ac02378b1d6277a138c32ca50b59dd874aba5ccc0b2547df9c8f80c6d9")
orc = P.json(IE / "isd_oracle" / "results.json", "7b03324", "2fb235cbca4947141a1a")
SRC = {k: str(IE / d / "results.json") for k, d in
       dict(ep="edge_profile", ep2="edge_profile_v2", sl="signed_lightness", it="isd_texture", si="shadow_isd", orc="isd_oracle").items()}


def mc(r, sc, sub, key):
    x = r["eval"][sc][sub]["minus_colour"][key]
    return x["diff"], x["ci"]


def auc_r(sc):
    x = ep["scopes"][sc]["auc"]["r"]
    return x["auc"], x["ci"]


def net(arm, sc):
    x = orc["arms"]["s3_global"][arm][sc]["net"]
    return x["v"], x["ci"]


R = [  # key, test, commit, tested, primary, kind ('auc' | 'dauc' | 'pp'), values(sc), reading, takeaway, flag084
    ("profile", "Edge-profile cues", "adeba50",
     "Whether edge-profile shape (softness r, band β, polarity, depth-near-cap q) separates i from m where colour is ambiguous",
     "AUC of −r (softness) on the colour-ambiguous subset (no Δ registered)", "auc", auc_r,
     "Softness and |log q| carry signal (AUC 0.59–0.77); polarity and the cap do not; band shape points the wrong way (m pairs are the bands)",
     "Profile shape carries some signal on its own, but the cue is weak and differs between the 42 and the 38.", None),
    ("rerun", "Edge-profile rerun", "180b2db",
     "Whether the profile cues add to colour (and a KDE-peak shadow-depth estimator)",
     "AUC(colour + profile) − AUC(colour), all val pairs", "dauc",
     lambda sc: (ep2["model_eval"][sc]["all"]["combined_minus_colour"]["diff"], ep2["model_eval"][sc]["all"]["combined_minus_colour"]["ci"]),
     "No gain over colour; D_peak not adopted (train Spearman 0.588 < 0.657)",
     "The profile cues add nothing to colour.", None),
    ("signed", "Signed lightness", "7d8b8a6",
     "Whether the signed in-plane direction ℓ (lightness ≈ +1, shadow ≈ 0) adds to θ and d_perp",
     "AUC(colour + signed) − AUC(colour), val strictly ambiguous subset", "dauc",
     lambda sc: mc(sl, sc, "strict", "colour+signed"),
     "No gain: an ISD error of about 1° moves ℓ by 0.3–0.4, the size of the i–m gap",
     "Signed lightness is swamped by ISD error.", None),
    ("recal", "ISD recalibration (A)", "81eb8b2",
     "Whether an image-recalibrated ISD (mean shift on strong edges) beats the map ISD",
     "AUC(recalibrated) − AUC(colour), val strictly ambiguous subset", "dauc",
     lambda sc: mc(it, sc, "strict", "recal"),
     "Hurts: the mean shift locks toward grey on 49 of 80 images, though it fixes 084's map (4.6° → 0.7°)",
     "Image-wide recalibration hurts: it locks onto lightness edges.", None),
    ("texture", "Texture continuity (B)", "81eb8b2",
     "Whether texture continuity across the edge adds to colour",
     "AUC(colour + texture) − AUC(colour), val strictly ambiguous subset", "dauc",
     lambda sc: mc(it, sc, "strict", "colour+texture"),
     "No gain (every share at t = 0.01 ≤ 0.03)",
     "Texture continuity adds nothing measurable.", None),
    ("selective", "Shadow-selective ISD", "b139487",
     "Whether recalibrating the ISD on shadow-like candidates only beats the map ISD",
     "AUC(selective) − AUC(colour), all val pairs", "dauc",
     lambda sc: mc(si, sc, "all", "selective"),
     "No gain: falls back on 60 of 80 images; where applied it moves the ISD away from the i-pair ISD on 16 of 20",
     "Too few clean shadow candidates to recalibrate.", None),
    ("oracle", "Oracle ISD correction", "7b03324",
     "Whether tolerance 4 + cap holds on val once the badly-mapped images' ISDs are fixed (oracle upper bound)",
     "net of tol 4 + cap with fixed maps (d) against frozen, val with 084 (global, s 3); also (d) − (c)", "pp",
     lambda sc: net("d", sc),
     "Does not hold on val with 084 (net −0.3 to +1.7, CIs span 0); (d) − (c) on val −3.6 [−7.2, +0.0]; 084's handrail loss comes from the subtraction, not the map",
     "Even fixed maps do not rescue tolerance 4 + cap with 084, and the fix alone is not positive.",
     "Without 084, (d) holds (+5.5 [+0.2, +10.2]) but is still below (c) unfixed (+9.0)."),
]

# ---- check entry numbers against stored values
chk = [("C profile −r AUC val", 0.679, auc_r("val")[0], 0.0005), ("C profile −r AUC val−084", 0.712, auc_r("val_without_084")[0], 0.0005),
       ("C rerun Δ val", 0.005, R[1][6]("val")[0], 0.0005), ("C rerun Δ val−084", 0.017, R[1][6]("val_without_084")[0], 0.0005),
       ("C signed Δ val strict", 0.0021, R[2][6]("val")[0], 0.00005), ("C signed Δ val−084 strict", 0.0067, R[2][6]("val_without_084")[0], 0.00005),
       ("C recal A val strict", -0.191, R[3][6]("val")[0], 0.0005), ("C recal A val−084 strict", -0.256, R[3][6]("val_without_084")[0], 0.0005),
       ("C texture B val strict", 0.0022, R[4][6]("val")[0], 0.00005), ("C texture B val−084 strict", 0.0034, R[4][6]("val_without_084")[0], 0.00005),
       ("C selective val all", 0.0019, R[5][6]("val")[0], 0.00005), ("C selective val−084 all", 0.0017, R[5][6]("val_without_084")[0], 0.00005),
       ("C oracle (d) val net pp", -0.3, net("d", "val")[0] * 100, 0.05), ("C oracle (d) val−084 net pp", 5.5, net("d", "val_without_084")[0] * 100, 0.05),
       ("C oracle (d)−(c) val net pp", -3.6, net("d_minus_c", "val")[0] * 100, 0.05)]
for lab, rep, st, tol in chk:
    P.check(lab, rep, st, tol)
for lab, rep, ci in [("C recal A val strict CI", (-0.334, -0.049), R[3][6]("val")[1]), ("C signed Δ val CI", (-0.006, 0.012), R[2][6]("val")[1]),
                     ("C oracle (d) val CI pp", (-10.1, 9.0), [c * 100 for c in net("d", "val")[1]])]:
    tol = 0.05 if "pp" in lab else 0.0005
    for a, b in zip(rep, ci):
        if abs(a - b) > tol + 1e-9:
            P.mismatches.append(f"{lab}: entry {rep}, stored {ci}")


def fmt(kind, v):
    x, c = v
    if kind == "pp":
        return f"{pp(x)} {ci_pp(c)} pp"
    return f"{f3(x, kind == 'dauc')} {ci3(c, kind == 'dauc')}"


rows = []
for key, test, com, tested, prim, kind, fn, reading, take, f84 in R:
    rows.append([test, com, tested, prim, fmt(kind, fn("val_without_084")), fmt(kind, fn("val")), reading, take])
files = table("C1_negative_tests_summary",
              ["test", "results commit", "what it tested", "primary comparison (as registered)", "val without 084", "val with 084",
               "reading", "takeaway"], rows, "The six registered negative tests (nothing adopted in any)",
              ["Registered primary scope: val with 084 for all six (they predate the val-without-084 decision scope, c49faf1); "
               "val without 084 is shown first as the current decision scope.",
               "CIs: paired image bootstrap (2000, rng 0). AUC rows: i vs m. Oracle row: pair-level net = Δ i recall − Δ m false relaxation, pp.",
               "Edge-profile cues: the first run registered no Δ; the softness AUC is its strongest single cue (logistic bound val 0.721, val without 084 0.734).",
               "Val with 084 changes the reading only for the oracle row: without 084, tol 4 + cap with fixed maps holds (+5.5 [+0.2, +10.2]), "
               "though it stays below tol 4 + cap with the unfixed maps (+9.0)."])
P.add("table", "C1_negative_tests_summary",
      "The six negative tests: profile cues (softness AUC 0.712 val w/o 084), profile rerun (+0.017 [−0.010, +0.047]), signed "
      "lightness (+0.007 [−0.000, +0.014]), ISD recalibration (−0.256 [−0.369, −0.134]) and texture (+0.003 [−0.002, +0.010]), "
      "shadow-selective ISD (+0.002 [−0.001, +0.006]), oracle ISD correction (net val with 084 −0.3 [−10.1, +9.0] pp); none "
      "adds a measurable gain, all val without 084 first with val with 084 beside it.", files, list(SRC.values()),
      flag084="Oracle ISD correction: tol 4 + cap with fixed maps holds without 084 (+5.5 [+0.2, +10.2]) but not with it (−0.3 [−10.1, +9.0]).")
take_rows = [[r[1], r[8]] for r in R]
files = table("C2_negative_tests_takeaways", ["test", "one-line takeaway"], take_rows, "One-line takeaways")
P.add("table", "C2_negative_tests_takeaways", "One-line takeaway per negative test (slide-ready).", files, list(SRC.values()))


def draw(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2, gridspec_kw=dict(width_ratios=[2.3, 1]))
    rowsA = [r for r in R if r[5] == "dauc"]
    y = np.arange(len(rowsA))[::-1]
    ms = 14 if mode == "slides" else 6
    for yy, r in zip(y, rowsA):
        for sc, off, face in (("val_without_084", 0.12, INK), ("val", -0.12, "white")):
            x, c = r[6](sc)
            a1.errorbar(x, yy + off, xerr=[[x - c[0]], [c[1] - x]], fmt="o", color=INK, mfc=face, mec=INK, ms=ms,
                        capsize=6 if mode == "slides" else 2, lw=1.8 if mode == "slides" else 0.8)
    a1.axvline(0, color="#888888", lw=1)
    a1.set_yticks(y, [r[1] for r in rowsA])
    a1.set_xlabel("Δ AUC against colour only (i vs m)")
    a1.set_title("AUC tests: no CI clears zero upward")
    a1.grid(axis="y", visible=False)
    yo = np.array([1, 0])
    labs = ["(d) tol 4 + cap, fixed maps\nvs frozen", "(d) − (c): effect of\nthe fix under tol 4 + cap"]
    for yy, arm in zip(yo, ("d", "d_minus_c")):
        for sc, off, face in (("val_without_084", 0.12, INK), ("val", -0.12, "white")):
            x, c = net(arm, sc)
            a2.errorbar(x * 100, yy + off, xerr=[[(x - c[0]) * 100], [(c[1] - x) * 100]], fmt="o", color=INK, mfc=face, mec=INK, ms=ms,
                        capsize=6 if mode == "slides" else 2, lw=1.8 if mode == "slides" else 0.8,
                        label=("val without 084 (decision)" if sc == "val_without_084" else "val with 084") if yy == 1 else None)
    a2.axvline(0, color="#888888", lw=1)
    a2.set_yticks(yo, labs)
    a2.set_ylim(-0.6, 1.6)
    a2.set_xlabel("pair-level net (pp)")
    a2.set_title("Oracle ISD correction")
    a2.grid(axis="y", visible=False)
    fig.legend(*a2.get_legend_handles_labels(), loc="upper right", ncols=2)
    fig.suptitle("Registered negative tests: Δ with 95 % image-bootstrap CI", x=0.3)
    note(fig, "Sources: sobel-base 180b2db, 7d8b8a6, 81eb8b2, b139487, 7b03324 (results.json of edge_profile_v2, signed_lightness, isd_texture, "
              "shadow_isd, isd_oracle). The first edge-profile run (adeba50) registered no Δ and is in the table only.", base)
    return fig


files = figure("C1_negative_tests_forest", draw)
P.add("figure", "C1_negative_tests_forest",
      "Forest plot of the negative tests' deltas (val without 084 filled, val with 084 open): profile rerun, signed lightness, "
      "texture and shadow-selective ISD sit at 0.002–0.017 with CIs spanning 0; ISD recalibration is −0.19 to −0.26; the "
      "oracle fix under tol 4 + cap is −3.6 [−7.2, +0.0] pp on val.", files, [v for k, v in SRC.items() if k != "ep"],
      flag084="Oracle panel: (d) holds without 084 (+5.5) but not with 084 (−0.3).")
P.write()
