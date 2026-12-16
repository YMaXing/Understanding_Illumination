"""Part G: illumination ceiling (first run d460002, v2 1f7c5c2, contour voting b95ffba). Re-plots stored stage-1
setting readouts, the dense subtraction nets, and the stored label-free masks / stripes / region maps of 075."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import cv2
import numpy as np

from ra_common import IE, WT, PROJECT, Part, figure, new_fig, note, table, ordered_colors, SCOPE_STYLE, INK, MUTED, pp, ci_pp

P = Part("G", "Illumination ceiling")
CO = WT["contour"] / "illumination_edge" / "outputs" / "ceiling_contour"
COR = WT["contour"] / "edge_pipeline" / "outputs" / "ceiling_contour_regions"
s1 = P.json(IE / "ceiling" / "stage1.json", "d460002", "e50d8fa94d7fbb62706e")
r1 = P.json(IE / "ceiling" / "results2.json", "d460002", "b38a72b949024f525e66")
s2 = P.json(IE / "ceiling2" / "stage1.json", "1f7c5c2", "90270cca87cbbfbf82c3")
r2 = P.json(IE / "ceiling2" / "results2.json", "1f7c5c2", "5d09755e83c929a881cd")
s3 = P.json(CO / "stage1.json", "b95ffba", "cbb6cd8a70986ee465bc")
r3 = P.json(CO / "results_sub.json", "b95ffba", "6a6b9df06b26c2717ee0")
SRC = [str(IE / "ceiling" / "stage1.json"), str(IE / "ceiling" / "results2.json"), str(IE / "ceiling2" / "stage1.json"),
       str(IE / "ceiling2" / "results2.json"), str(CO / "stage1.json"), str(CO / "results_sub.json")]


def pts(stage, keys, sc, mk, ik):
    out = []
    for k in keys:
        s = stage["settings"][k][sc]
        out.append((s[ik]["v"], s[mk]["v"], k))
    return out


S1K = list(s1["settings"])
S2K = [k for k in s2["settings"] if not k.startswith("first_run")]
S3K = [k for k in s3["settings"] if k[0] in "ABC" and "_w" in k]
P.check("G first run settings (48)", 48, len(S1K), 0)
P.check("G v2 distinct settings (576)", 576, len(S2K), 0)
P.check("G contour settings (48)", 48, len(S3K), 0)
TOP1, CH2, TOP3 = s1["top3"][0], s2["chosen"], s3["top3"]
rep = {  # (train missed caught, train i called, val-084 missed, val-084 i) from the entries
    ("s1", TOP1): (26.5, 18.2, 23.2, 12.4), ("s2", CH2[0]): (21.9, 3.8, 14.9, 4.1), ("s2", CH2[1]): (22.1, 4.8, 16.0, 4.1),
    ("s2", CH2[2]): (20.9, 3.8, 14.4, 3.4), ("s3", "B_w40_g0_v0.3_L10"): (29.8, 7.3, 23.2, 4.1), ("s3", "C_w40_g0_v0.3_L10"): (26.7, 5.6, 21.5, 3.4),
    ("s3", "A_w40_g0_v0.3_L10"): (26.7, 5.6, 23.2, 4.3)}
for (st, k), (mt, it, mv, iv) in rep.items():
    stage, mk, ik = {"s1": (s1, "caught_missed", "i_false"), "s2": (s2, "missed", "i"), "s3": (s3, "missed", "i")}[st]
    d = stage["settings"][k]
    P.check(f"G {st} {k} train missed caught", mt, d["train"][mk]["v"], 0.05, 100)
    P.check(f"G {st} {k} train i called", it, d["train"][ik]["v"], 0.05, 100)
    P.check(f"G {st} {k} val−084 missed caught", mv, d["val_without_084"][mk]["v"], 0.05, 100)
    P.check(f"G {st} {k} val−084 i called", iv, d["val_without_084"][ik]["v"], 0.05, 100)
RUNS = [("first run (48 settings)", s1, S1K, "caught_missed", "i_false", [TOP1], "o"),
        ("second iteration (576)", s2, S2K, "missed", "i", CH2, "s"),
        ("contour voting (48)", s3, S3K, "missed", "i", TOP3, "D")]


def draw_g1(mode, base):
    fig, axs = new_fig(mode, 1, 2, sharey=True)
    cols = ordered_colors(3)
    ms = 7 if mode == "slides" else 2.5
    for ax, sc, ttl in ((axs[0], "train", "train (the choice scope)"), (axs[1], "val_without_084", "val without 084 (decision scope)")):
        ax.add_patch(__import__("matplotlib").patches.Rectangle((0, 15), 5, 25, color="#000000", alpha=0.06, lw=0))
        ax.text(0.3, 38.5, "v2 gate:\ni ≤ 5 %, missed m ≥ 15 %\n(train)", fontsize=base * 0.65, va="top", color="#444444")
        for (name, st, keys, mk, ik, tops, m), c in zip(RUNS, cols):
            p = pts(st, keys, sc, mk, ik)
            ax.plot([a * 100 for a, b, k in p], [b * 100 for a, b, k in p], ls="none", marker=m, ms=ms, color=c, alpha=0.45, mec="none")
            tp = pts(st, tops, sc, mk, ik)
            ax.plot([a * 100 for a, b, k in tp], [b * 100 for a, b, k in tp], ls="none", marker=m, ms=ms * 2.3, mfc=c, mec=INK,
                    mew=1.5 if mode == "slides" else 0.6, label=f"{name}; chosen / top: large")
        ax.set_xlabel("i pairs called material (%)")
        ax.set_title(ttl)
        ax.set_xlim(0, 30), ax.set_ylim(0, 40)
    axs[0].set_ylabel("missed m pairs caught (%)")
    axs[0].legend(loc="lower right", fontsize=base * 0.72)
    fig.suptitle("Illumination ceiling at the pair points: catch more missed m without calling i pairs material")
    note(fig, "Sources: ceiling/stage1.json (sobel-base d460002), ceiling2/stage1.json (1f7c5c2), ceiling_contour/stage1.json (ceiling-contour b95ffba). "
              "Large markers: first run's top setting, v2's chosen A/B/C, contour's top three.", base)
    return fig


files = figure("G1_ceiling_missed_m_vs_i_called", draw_g1)
P.add("figure", "G1_ceiling_missed_m_vs_i_called",
      "Ceiling settings at the pair points, train and val without 084: the first run's top setting catches 26.5 % of missed m "
      "but calls 18.2 % of i (train; 23.2 / 12.4 % without 084); v2's chosen A/B/C catch 20.9–22.1 % at 3.8–4.8 % i (14.4–16.0 / "
      "3.4–4.1 %); contour voting's top three catch 26.7–29.8 % at 5.6–7.3 % i (21.5–23.2 / 3.4–4.3 %).", files, SRC[0::2])
rows = []
for name, st, keys, mk, ik, tops, m in RUNS:
    for k in tops:
        d = st["settings"][k]
        row = [name.split(" (")[0], k]
        for sc in ("train", "val_without_084", "val"):
            row.append(f"{d[sc][mk]['v'] * 100:.1f} / {d[sc][ik]['v'] * 100:.1f} / {pp(d[sc]['score']['v'])} {ci_pp(d[sc]['score']['ci'])}")
        rows.append(row)
files = table("G1_ceiling_pair_calls", ["run", "setting", "train: missed m caught / i called / score", "val without 084", "val with 084"], rows,
              "Illumination ceiling at the pair points: chosen settings (%; score = missed m caught − i called, pp [CI])",
              ["Sources: d460002 ceiling/stage1.json, 1f7c5c2 ceiling2/stage1.json, b95ffba ceiling_contour/stage1.json."])
P.add("table", "G1_ceiling_pair_calls", "Numbers behind G1 for the chosen / top settings, three scopes.", files, SRC[0::2])

# ------------------------------------------------ G2 dense subtraction nets (against the discrete candidate)
SUB = [("first run", r1, ["R80_P75_d0.06_a0.2_b0.1", "R80_P75_d0.06_a0.2_b0.2", "R80_P75_d0.06_a0.2_b0.3"], lambda k: "m2 " + k.split("_b")[1]),
       ("second iteration", r2, list(r2["configs"]), lambda k: {CH2[0]: "A", CH2[1]: "B", CH2[2]: "C"}[k.split("__")[0]] + " " + k.split("__")[1]),
       ("contour voting", r3, ["A_w40_g0_v0.3_L10", "B_w40_g0_v0.3_L10", "C_w40_g0_v0.3_L10"], lambda k: k[0])]
rep_sub = {("first run", "R80_P75_d0.06_a0.2_b0.2"): (-7.0, -4.3, -5.3), ("contour voting", "C_w40_g0_v0.3_L10"): (3.9, 3.3, 3.1),
           ("contour voting", "B_w40_g0_v0.3_L10"): (3.5, 3.0, 2.9), ("contour voting", "A_w40_g0_v0.3_L10"): (3.8, 3.0, 2.9)}
for (run, k), v in rep_sub.items():
    rr = {"first run": r1, "contour voting": r3}[run]
    for sc, x in zip(("train", "val_without_084", "val"), v):
        P.check(f"G subtraction {run} {k} {sc}", x, rr["configs"][k][sc]["net"]["v"], 0.05, 100)
for k, v in zip(list(r2["configs"]), [(1.9, 0.9, 0.1), (0.8, -0.4, -0.6), (2.1, 0.7, 0.1), (0.9, -0.0, -0.3), (2.3, 0.6, 0.5), (1.3, 0.2, -0.2)]):
    for sc, x in zip(("train", "val_without_084", "val"), v):
        P.check(f"G subtraction v2 {k} {sc}", x, r2["configs"][k][sc]["net"]["v"], 0.05, 100)
rows, flat = [], []
for run, rr, keys, lab in SUB:
    for k in keys:
        d = rr["configs"][k]
        hold = d["val_without_084"]["net"]["ci"][0] > 0
        rows.append([run, lab(k), k] + [f"{pp(d[sc]['net']['v'])} {ci_pp(d[sc]['net']['ci'])}" for sc in ("train", "val_without_084", "val")]
                    + [f"{pp(d['val_without_084']['d_recall']['v'])} / {pp(d['val_without_084']['d_false_relax']['v'])}", "holds" if hold else "does not hold"]
                    + [pp(d[sc]["net"]["v"]) if sc in d else "–" for sc in ("the42", "the38")])
        flat.append((run, lab(k), d))
files = table("G2_ceiling_subtraction_nets",
              ["run", "arm", "setting", "net train", "net val without 084", "net val with 084", "val w/o 084 Δ i recall / Δ m FR", "decision scope", "net the 42", "net the 38"], rows,
              "Dense ceiling masks subtracted on top of the discrete candidate: pair-level net (pp against the candidate)",
              ["Sources: d460002 ceiling/results2.json, 1f7c5c2 ceiling2/results2.json, b95ffba ceiling_contour/results_sub.json.",
               "net = Δ i recall − Δ m false relaxation (pairs crossed by illumination, the near_segment rule); holds = val-without-084 CI above 0.",
               "Only contour voting's C holds (+3.3 [+0.8, +5.9]); B holds too (+3.0 [+0.2, +5.7]), A reaches −0.2. With 084 the contour nets are +2.9 to +3.1."])
P.add("table", "G2_ceiling_subtraction_nets",
      "Dense subtraction nets against the discrete candidate (train / val without 084 / val): first run −6.6 to −7.3 / −3.6 to −4.9 / "
      "−4.5 to −5.7; second iteration +0.8 to +2.3 / −0.4 to +0.9 / −0.6 to +0.5 (none holds); contour voting +3.5 to +3.9 / +3.0 "
      "to +3.3 / +2.9 to +3.1 (C and B hold).", files, SRC[1::2])


def draw_g2(mode, base):
    fig, ax = new_fig(mode)
    y = np.arange(len(flat))[::-1].astype(float)
    gap = 0
    ys = []
    prev = None
    for i, (run, lab, d) in enumerate(flat):
        if prev is not None and run != prev:
            gap += 0.8
        ys.append(-(i + gap))
        prev = run
    ms = 12 if mode == "slides" else 5
    offs = {"train": 0.25, "val_without_084": 0.0, "val": -0.25}
    for yy, (run, lab, d) in zip(ys, flat):
        for sc in ("train", "val_without_084", "val"):
            st = SCOPE_STYLE[sc]
            x, c = d[sc]["net"]["v"] * 100, np.array(d[sc]["net"]["ci"]) * 100
            ax.errorbar(x, yy + offs[sc], xerr=[[x - c[0]], [c[1] - x]], fmt="o", mfc=st["mfc"], mec=st["mec"], color=st["color"], ms=ms,
                        capsize=4 if mode == "slides" else 1.5, lw=1.4 if mode == "slides" else 0.6, label=st["label"] if yy == ys[0] else None)
    ax.axvline(0, color="#888888", lw=1)
    ax.set_yticks(ys, [f"{run}: {lab}" for run, lab, d in flat])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("pair-level net against the discrete candidate (pp)")
    ax.legend(loc="lower left")
    ax.set_title("Dense ceiling subtraction: only contour voting (B, C) holds without 084")
    note(fig, "Sources: d460002 ceiling/results2.json, 1f7c5c2 ceiling2/results2.json, b95ffba ceiling_contour/results_sub.json. Bars: image-bootstrap 95 % CI.", base)
    return fig


files = figure("G2_ceiling_subtraction_nets", draw_g2)
P.add("figure", "G2_ceiling_subtraction_nets",
      "Forest plot of the dense subtraction nets (train light, val without 084 filled, val with 084 open): the first run loses "
      "(−7.0 train for m2 0.2), the second iteration's ridge masks sit near zero, contour voting gains +3.0 to +3.3 without 084.",
      files, SRC[1::2])

# ------------------------------------------------ G3 075 painted lines: before / after stripe filling
STEM = "taiwei_cui_075"
man = {}
for f, h in ((CO / "masks_sha256.txt", "872d1a3dcf9147ef912c"), (CO / "stripes_sha256.txt", "e1830e9edf38fabd988b"), (COR / "maps_sha256.txt", "5de933f863241a6bb69c")):
    for line in P.src(f, "b95ffba", h).read_text().split("\n"):
        if line.strip():
            hh, p = line.split(None, 1)
            man[(f.parent / p.replace("./", "")).resolve()] = hh
fm = CO / "masks" / "C_w40_g0_v0.3_L10" / f"{STEM}.npz"
fs = CO / "stripes" / f"{STEM}.npz"
fr = COR / "maps" / f"{STEM}.npz"
for f in (fm, fs, fr):
    P.src(f, "b95ffba", man.get(f.resolve()))
Cm = np.load(fm)["C"]
stripes = np.load(fs)["C_w40_g0_v0.3_L10__As50"]
Z = np.load(fr)
before, after = Z["map/candidate"], Z["map/C_w40_g0_v0.3_L10__As50"]
tif = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3" / STEM / "images" / f"{STEM}.tif"
P.src(tif, "canonical image")
rgb = cv2.cvtColor(cv2.imread(str(tif), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)  # explicit BGR -> RGB
rgb = np.clip(rgb / np.percentile(rgb, 99.5), 0, 1) ** (1 / 2.2)
PAIRS = [(981.5, 492.5, "t=…422173"), (1012.5, 502.5, "t=…444532")]
y0, y1, x0, x1 = 400, 600, 823, 1023
crop = lambda a: a[y0:y1, x0:x1]


def boundaries(lab):
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    return b


STRIPE_IDS = Z["stripes/C_w40_g0_v0.3_L10__As50"]


def region_view(lab, fill_ids=None):
    l = crop(lab)
    out = crop(rgb) * 0.6
    if fill_ids is not None and len(fill_ids):
        m = np.isin(l, fill_ids)
        out[m] = 0.35 * out[m] + 0.65 * np.array((0.94, 0.89, 0.26))
    out[boundaries(l)] = 1.0
    return out


def overlay(mask, col):
    out = crop(rgb).copy()
    m = crop(mask)
    out[m] = 0.35 * out[m] + 0.65 * np.array(col)
    return out


n_before = len(np.unique(crop(before)))
n_after = len(np.unique(crop(after)))
n_stripe_crop = int(np.isin(np.unique(crop(after)), STRIPE_IDS).sum())


def draw_g3(mode, base):
    fig, ax = new_fig(mode, 2, 3)
    panels = [(crop(rgb), "075 painted lines (two m pairs)"), (overlay(Cm, (0.0, 0.45, 0.70)), "voted ceiling mask C (blue)"),
              (overlay(stripes > 0, (0.94, 0.89, 0.26)), "stripe filling (yellow), A_s 50"),
              (region_view(before), "region boundaries before: the region candidate"),
              (region_view(after, STRIPE_IDS), "after: C + stripe regions carved (yellow)")]
    for a, (im, t) in zip(ax.flat, panels):
        a.imshow(im, interpolation="nearest")
        a.set_title(t, fontsize=base * 0.8, fontweight="normal")
        for mx, my, lab in PAIRS:
            a.plot(mx - x0, my - y0, marker="o", mfc="none", mec="white", ms=12 if mode == "slides" else 5, mew=2 if mode == "slides" else 0.8)
    ax.flat[5].axis("off")
    ax.flat[5].text(0.0, 0.9, "White: region boundaries. Circles: pair midpoints\n(t=…422173, t=…444532; both m pairs).\n\n"
                    f"In this crop: {n_before} regions before, {n_after} after,\n{n_stripe_crop} of them stripe regions.\n\n"
                    "Registered reading (b95ffba): the painted lines are split\ninto their own regions in every stripe arm, but the\n"
                    "region route fails its gate (val w/o 084 −1.3 [−6.1, +4.1]):\nover-segmentation cancels the gain.",
                    fontsize=base * 0.72, va="top", transform=ax.flat[5].transAxes)
    for a in ax.flat[:5]:
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.suptitle("075 painted lines before and after stripe filling (contour voting, setting C)")
    note(fig, "Sources: ceiling-contour b95ffba: ceiling_contour/masks/C_w40_g0_v0.3_L10, stripes/, ceiling_contour_regions/maps/ (075), each checked against its "
              "pinned manifest. Crop x 823–1023, y 400–600; image display-scaled (BGR→RGB explicit).", base)
    return fig


files = figure("G3_075_painted_lines_stripe_filling", draw_g3)
P.add("figure", "G3_075_painted_lines_stripe_filling",
      "075 painted lines, crop of the image, the voted ceiling mask C, the stripe fill, and the regions before (candidate) and after "
      "(C + stripes, A_s 50): the line becomes a region of its own after stripe filling.", files,
      [str(fm), str(fs), str(fr)])
P.write()
