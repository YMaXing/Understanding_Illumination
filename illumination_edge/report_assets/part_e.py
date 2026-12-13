"""Part E: smoothness-weight candidates at pair level (continuous screen 78806a2, confidence 919a1d3, softened alignment
916cdac, soft step + confidence 8c426ab, ceiling contour b95ffba / arm f 6ade659).

AUC and rho readouts of arms a-e are the stored ones (results.json); recomputing them from the stored per-pair values is
used as a check (they reproduce exactly). Arm f (discrete candidate + ceiling contour) has no registered AUC: its AUC,
CI and curve are computed here from its stored per-pair max relaxation with the same code, and are labelled so.
"""
import json

import numpy as np

import pairs_data as PD
from ra_common import ARMS, ARM_ORDER, Part, figure, new_fig, note, table, INK, f3, ci3

P = Part("E", "Smoothness-weight candidates at pair level")
X, img, typ, thin, meta = PD.load(P)
SC = PD.scopes(P)
RES = {}
for arm, (f, col, com, h) in PD.RESULTS.items():
    RES[arm] = P.json(f, com, h)["results"][col]
SRCS = sorted({str(v[0]) for v in PD.COLS.values()} | {str(v[0]) for v in PD.RESULTS.values()} | {str(PD.F_PAIRS)})
RHO = np.round(np.arange(0.0, 0.951, 0.01), 2)


def readouts(arm, sc):
    sel, pi, cnt = PD.scope_setup(img, SC[sc])
    t = typ[sel]
    im = (t == "i") | (t == "m")
    x = X[arm][sel][im]
    pos = t[im] == "i"
    a = PD.weighted_auc(x, pos, np.ones((1, len(x))))[0]
    ab = PD.weighted_auc(x, pos, cnt[:, pi][:, im])
    th = thin[sel] & (t == "i")
    xs = X[arm][sel]
    curve = dict(rec=[float(np.mean(x[pos] >= r)) for r in RHO], fr=[float(np.mean(x[~pos] >= r)) for r in RHO])
    return dict(auc=float(a), ci=PD.ci(ab), rec05=float(np.mean(x[pos] >= 0.5)), fr05=float(np.mean(x[~pos] >= 0.5)),
                thin05=float(np.mean(xs[th] >= 0.5)), curve=curve, n_i=int(pos.sum()), n_m=int((~pos).sum()))


R = {arm: {sc: readouts(arm, sc) for sc in PD.SCOPES} for arm in ARM_ORDER}
# ---- stored vs recomputed (arms a-e) and stored vs entry
for arm in RES:
    for sc in PD.SCOPES:
        st = RES[arm][sc]
        if abs(st["plain"]["auc"]["v"] - R[arm][sc]["auc"]) > 1e-9 or max(abs(a - b) for a, b in zip(st["plain"]["auc"]["ci"], R[arm][sc]["ci"])) > 1e-9:
            P.mismatches.append(f"E {arm} {sc}: stored AUC {st['plain']['auc']} vs recomputed {R[arm][sc]['auc']} {R[arm][sc]['ci']}")
        if "rho" in st and abs(st["rho"]["0.5"]["recall"] - R[arm][sc]["rec05"]) > 1e-9:
            P.mismatches.append(f"E {arm} {sc}: stored i recall at 0.5 {st['rho']['0.5']['recall']} vs recomputed {R[arm][sc]['rec05']}")
entry_auc = {("cfg3", "train"): 0.697, ("cfg3", "val_without_084"): 0.699, ("cfg3", "val"): 0.695, ("cfg3", "the42"): 0.703, ("cfg3", "the38"): 0.671,
             ("cand", "train"): 0.747, ("cand", "val_without_084"): 0.767, ("cand", "val"): 0.759, ("cand", "the42"): 0.757, ("cand", "the38"): 0.721,
             ("cont", "train"): 0.834, ("cont", "val_without_084"): 0.828, ("cont", "val"): 0.790, ("cont", "the42"): 0.822, ("cont", "the38"): 0.824,
             ("dconf", "train"): 0.829, ("dconf", "val_without_084"): 0.866, ("dconf", "val"): 0.833, ("dconf", "the42"): 0.817, ("dconf", "the38"): 0.864,
             ("sconf", "train"): 0.858, ("sconf", "val_without_084"): 0.835, ("sconf", "val"): 0.828}
for (arm, sc), v in entry_auc.items():
    P.check(f"E AUC {arm} {sc}", v, R[arm][sc]["auc"], 0.0005)
entry_rho = {"cfg3": (98.1, 62.4), "cand": (96.6, 46.9), "cont": (77.3, 31.9), "dconf": (98.1, 55.6)}
for arm, (rc, fr) in entry_rho.items():
    P.check(f"E ρ 0.5 val w/o 084 {arm} i recall", rc, R[arm]["val_without_084"]["rec05"], 0.05, 100)
    P.check(f"E ρ 0.5 val w/o 084 {arm} m false relaxation", fr, R[arm]["val_without_084"]["fr05"], 0.05, 100)
P.check("E ρ 0.5 val with 084 discrete + confidence i recall (entry 94.7)", 94.7, R["dconf"]["val"]["rec05"], 0.05, 100)
P.check("E ρ 0.5 val with 084 discrete + confidence m FR (entry 54.4)", 54.4, R["dconf"]["val"]["fr05"], 0.05, 100)
P.check("E thin i relaxed ρ 0.5 val w/o 084 candidate (entry 94.6)", 94.6, R["cand"]["val_without_084"]["thin05"], 0.05, 100)
P.check("E thin i relaxed ρ 0.5 val w/o 084 discrete + confidence (entry 96.1)", 96.1, R["dconf"]["val_without_084"]["thin05"], 0.05, 100)
P.notes.append("Soft step + confidence is the pipeline-study arm d column c_w0.1_capveto_D3_sd3 (the one configuration that held on AUC "
               "against the candidate); the 8c426ab entry's headline 'top arm' is capveto D4 (val without 084 AUC 0.832, ρ 0.5 87.8 / 38.7).")
P.notes.append("Discrete candidate + ceiling contour: AUC, CI, ρ curves and thin-shadow share are computed here from the stored per-pair "
               "max relaxation (pipeline_study weights/f_cand_ceiling/export_pairs.json, SHA-256 d17735516a…, pinned in 6ade659) with "
               "the continuous screen's own AUC / bootstrap code; no results entry reports them. Arms a–e reproduce their stored "
               "AUC, CI and ρ readouts exactly with the same code.")

order_vw = sorted(ARM_ORDER, key=lambda a: -R[a]["val_without_084"]["auc"])
order_v = sorted(ARM_ORDER, key=lambda a: -R[a]["val"]["auc"])
flag = None if order_vw == order_v else ("AUC order changes with 084: val without 084 " + " > ".join(ARMS[a]["name"] for a in order_vw)
                                         + "; val with 084 " + " > ".join(ARMS[a]["name"] for a in order_v) + ".")
rows = []
for arm in ARM_ORDER:
    lab = ARMS[arm]["name"] + (" †" if arm == "ceil" else "")
    col = PD.COLS[arm][1] if arm in PD.COLS else "f_cand_ceiling relax_max"
    row = [lab, col]
    for sc in ("val_without_084", "val", "train", "the42", "the38"):
        row.append(f"{f3(R[arm][sc]['auc'])} {ci3(R[arm][sc]['ci'])}")
    for sc in ("val_without_084", "val"):
        row.append(f"{R[arm][sc]['rec05'] * 100:.1f} / {R[arm][sc]['fr05'] * 100:.1f} / {R[arm][sc]['thin05'] * 100:.1f}")
    rows.append(row)
files = table("E1_pair_level_auc",
              ["arm", "stored column", "AUC val without 084", "AUC val with 084", "AUC train", "AUC the 42", "AUC the 38",
               "ρ 0.5 val w/o 084: i recall / m FR / thin i %", "ρ 0.5 val: i recall / m FR / thin i %"], rows,
              "Pair-level i-vs-m AUC of the per-pair max relaxation (image-bootstrap 95 % CI)",
              ["Sources: continuous_screen (78806a2), confidence_sub (919a1d3), soft_step_conf (8c426ab) results.json and pair_values.npz; "
               "arm f: pipeline_study f_cand_ceiling/export_pairs.json (6ade659; setting C_w40_g0_v0.3_L10 from b95ffba).",
               "† Computed here from stored per-pair values (no registered AUC); arms a–e are the stored values, reproduced exactly by the same code.",
               "Soft step + confidence = the pipeline-study column c_w0.1_capveto_D3_sd3 (not the entry's top arm D4).",
               "FR = m false relaxation; thin i = thin-shadow i pairs relaxed (β ≥ 0.5, W ≤ 10).",
               (flag or "The AUC order of the arms is the same with and without 084.")])
P.add("table", "E1_pair_level_auc",
      "i-vs-m AUC, val without 084 / val with 084: configuration 3 " + ", ".join(
          f"{ARMS[a]['name']} {R[a]['val_without_084']['auc']:.3f} / {R[a]['val']['auc']:.3f}" for a in ARM_ORDER).replace("configuration 3 configuration 3", "configuration 3")
      + "; plus i recall / m false relaxation / thin-shadow recall at ρ 0.5 (discrete candidate 96.6 / 46.9 / 94.6 without 084).",
      files, SRCS, flag084=flag)


def draw_curves(mode, base):
    fig, axs = new_fig(mode, 1, 2, sharey=True)
    lw = 2.6 if mode == "slides" else 1.2
    ms = 12 if mode == "slides" else 5
    for ax, sc, ttl in ((axs[0], "val_without_084", "val without 084 (decision scope)"), (axs[1], "val", "val with 084")):
        for arm in ARM_ORDER:
            st = ARMS[arm]
            c = R[arm][sc]["curve"]
            ax.plot(np.array(c["fr"]) * 100, np.array(c["rec"]) * 100, color=st["color"], ls=st["ls"], lw=lw,
                    label=st["name"] + (" †" if arm == "ceil" else ""), drawstyle="steps-post" if False else "default")
            ax.plot(R[arm][sc]["fr05"] * 100, R[arm][sc]["rec05"] * 100, marker=st["marker"], color=st["color"], ms=ms,
                    mec="white", mew=1.5 if mode == "slides" else 0.6, ls="none", zorder=5)
        x0, y0 = R["cand"][sc]["fr05"] * 100, R["cand"][sc]["rec05"] * 100
        ax.plot(x0, y0, marker="o", ms=ms * 2.1, mfc="none", mec=INK, mew=2 if mode == "slides" else 0.8, zorder=6)
        ax.annotate(f"discrete candidate, ρ 0.5\n{y0:.1f} % i / {x0:.1f} % m", (x0, y0), textcoords="axes fraction",
                    xytext=(0.56, 0.66), fontsize=base * 0.75,
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1))
        ax.set_title(ttl)
        ax.set_xlabel("m false relaxation (%)")
        ax.set_xlim(0, 100), ax.set_ylim(40, 101)
    axs[0].set_ylabel("i recall (%)")
    axs[0].legend(loc="lower right", fontsize=base * 0.72)
    fig.suptitle("i recall against m false relaxation over the relaxation level ρ (0 → 0.95; markers at ρ = 0.5)")
    note(fig, "Re-plotted from stored per-pair max relaxation (continuous_screen 78806a2, confidence_sub 919a1d3, soft_step_conf 8c426ab; "
              "† discrete candidate + ceiling contour: pipeline_study export_pairs.json, 6ade659). Upper left is better.", base)
    return fig


files = figure("E1_recall_vs_false_relaxation_curves", draw_curves)
P.add("figure", "E1_recall_vs_false_relaxation_curves",
      "i recall against m false relaxation over ρ for the six arms, val without 084 and val with 084 as two panels; markers at "
      "ρ = 0.5, ring = the discrete candidate's operating point (96.6 % i / 46.9 % m without 084; 92.9 / 45.1 with 084). "
      "The continuous arms reach lower false relaxation only at lower recall.", files, SRCS, flag084=flag)


def draw_auc(mode, base):
    fig, ax = new_fig(mode)
    y = np.arange(len(ARM_ORDER))[::-1]
    ms = 15 if mode == "slides" else 6
    offs = {"train": 0.22, "val_without_084": 0.0, "val": -0.22}
    lab = {"train": "train", "val_without_084": "val without 084 (decision)", "val": "val with 084"}
    for yy, arm in zip(y, ARM_ORDER):
        st = ARMS[arm]
        for sc in ("train", "val_without_084", "val"):
            r = R[arm][sc]
            face = {"train": "#DDDDDD", "val_without_084": st["color"], "val": "white"}[sc]
            ax.errorbar(r["auc"], yy + offs[sc], xerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt=st["marker"], color=st["color"],
                        mfc=face, mec=st["color"], ms=ms, mew=2 if mode == "slides" else 0.8, capsize=5 if mode == "slides" else 2,
                        lw=1.6 if mode == "slides" else 0.7, alpha=0.6 if sc == "train" else 1)
            ax.text(r["ci"][1] + 0.004, yy + offs[sc], f"{r['auc']:.3f}", va="center", fontsize=base * 0.7)
    for sc in ("train", "val_without_084", "val"):
        ax.plot([], [], marker="o", ls="none", ms=ms, color=INK, mfc={"train": "#DDDDDD", "val_without_084": INK, "val": "white"}[sc], label=lab[sc])
    ax.set_yticks(y, [ARMS[a]["name"] + (" †" if a == "ceil" else "") for a in ARM_ORDER])
    ax.set_xlabel("i-vs-m AUC of the per-pair max relaxation")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Ranking i over m: confidence-weighted arms lead without 084")
    note(fig, "Stored AUC + image-bootstrap CI (78806a2, 919a1d3, 8c426ab); † computed here from stored per-pair values (export_pairs.json, 6ade659).", base)
    return fig


files = figure("E2_pair_level_auc_by_arm", draw_auc)
P.add("figure", "E2_pair_level_auc_by_arm",
      "AUC by arm with CIs, train / val without 084 / val with 084: " + "; ".join(
          f"{ARMS[a]['name']} {R[a]['train']['auc']:.3f} / {R[a]['val_without_084']['auc']:.3f} / {R[a]['val']['auc']:.3f}" for a in ARM_ORDER) + ".",
      files, SRCS, flag084=flag)
# curves as CSV for anyone re-plotting
import csv
from ra_common import OUT, rel
with open(OUT / "tables" / "E1_curves_rho.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "scope", "rho", "i_recall", "m_false_relaxation"])
    for arm in ARM_ORDER:
        for sc in ("val_without_084", "val", "train"):
            for r, a, b in zip(RHO, R[arm][sc]["curve"]["rec"], R[arm][sc]["curve"]["fr"]):
                w.writerow([ARMS[arm]["name"], sc, f"{r:.2f}", f"{a:.5f}", f"{b:.5f}"])
P.add("table", "E1_curves_rho", "The ρ curves of E1 as CSV (arm, scope, ρ, i recall, m false relaxation; train included).",
      [rel(OUT / "tables" / "E1_curves_rho.csv")], SRCS)
json.dump({a: {sc: {k: v for k, v in R[a][sc].items() if k != "curve"} for sc in PD.SCOPES} for a in ARM_ORDER},
          open(OUT / "sources" / "E_readouts.json", "w"), indent=1)
P.write()
