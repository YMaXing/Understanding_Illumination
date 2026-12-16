"""Figure 13: the single test look (20 test images, run once on 2026-12-15 19:41; pipeline-study ba0d300).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig13_test_forest.py

Panels (each its own value axis, zero reference line, 95% CIs as lines):
  (a) the registered primary comparison: cue fusion q02 + soft step - configuration 3, Delta S [CI], p, "not confirmed";
  (b) the four registered secondary comparisons under Holm (family-wise 0.05): Delta [CI], p, Holm rank and threshold,
      rejected or not (H1 soft step + confidence - discrete + confidence, S; H2 mixed loss - first-derivative loss, S;
      H3 candidate regions - frozen regions, long-range error; H4 candidate regions - frozen regions, S);
  (c) each arm against configuration 3: Delta S, Delta shadow failure rate, Delta material failure rate (x 100,
      percentage points), three small panels sharing the arm axis; every point descriptive.

Read-only. Test images only through the two aggregate files of the look; no test image, annotation, rows.json or
per-image entry is opened or read here (results.json's per_image_S / checks / image lists are never accessed):
  - <Project>/pipeline_study/eval/test_look/protocol/test_look.json (SHA-256 b7a78c19...): primary, secondary (value, ci,
    p, holm_reject), map (role -> run), n_images;
  - <Project>/pipeline_study/eval/test_look/results.json (SHA-256 ee8b665c...): scopes.test.runs[run].vs_ref (S,
    ER_i@0.30, ER_m@0.30; value and ci) against ref a_cfg3.g_none.r_frozen, and each arm's S.
Both full SHA-256 are recorded in illumination_edge/DECISIONS.md @ ba0d300 (pipeline-study, the single test look entry);
checked here. Full-precision values are plotted. Self-checks before drawing: the primary in test_look.json equals the
final candidate's vs_ref S in results.json exactly; Holm ranks and thresholds recomputed from the four p values (step-down,
alpha 0.05 / (m - k)) equal the stored holm_reject flags and the expected ranks; every plotted value rounds to the
2-decimal value in the ba0d300 DECISIONS tables. Bootstrap as recorded (training/tools/test_look.py @ ba0d300 and
pipeline_eval): paired image bootstrap, B 2000, numpy default_rng(0), percentile 95% CI; p two-sided,
2 x min(share <= 0, share >= 0), floored at 1/2000.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIGSTEM = "fig13_test_forest"
PIN = "ba0d300"
ENTRY = "ba0d300 (the single test look, 2026-12-15 19:43)"
TL = C.PS / "eval" / "test_look"
F_PROT = TL / "protocol" / "test_look.json"
F_RES = TL / "results.json"
SHA = {F_PROT: "b7a78c19fd87efca9edcb3f3898feccb9c3b9adf249b431b6c00d070d0ac323e",
       F_RES: "ee8b665ca4bb3d8532ba4bd5efc4ba5d38034d46de931c2a524ba5ceaacd3dcd"}
REF = "configuration 3"
# role in test_look.json map -> plain name
ROLE = {"cfg3": "configuration 3", "final": "cue fusion q02 + soft step", "d": "soft step + confidence",
        "c": "discrete + confidence", "dmix": "soft step + confidence, mixed loss",
        "reg": "soft step + confidence, candidate regions"}
# secondary name in test_look.json -> (label, metric, plain name of the tested arm, expected Holm rank)
SEC = {
    "H1 d − c (S)": ("H1  soft step + confidence\n− discrete + confidence", "S", "soft step + confidence", 4),
    "H2 d + mix − d (S)": ("H2  mixed loss − first-derivative loss\n(soft step + confidence)", "S", "soft step + confidence, mixed loss", 2),
    "H3 region candidate − d (long-range error)": ("H3  candidate regions − frozen regions\n(soft step + confidence)", "long-range error",
                                                   "soft step + confidence, candidate regions", 1),
    "H4 region candidate − d (S)": ("H4  candidate regions − frozen regions\n(soft step + confidence)", "S",
                                    "soft step + confidence, candidate regions", 3),
}
ARMS_C = ["final", "c", "d", "dmix", "reg"]   # panel (c) order (top to bottom)
SHORT = {"cue fusion q02 + soft step": "cue fusion q02 + soft step\n(final candidate)",
         "soft step + confidence, mixed loss": "soft step + confidence,\nmixed loss",
         "soft step + confidence, candidate regions": "soft step + confidence,\ncandidate regions"}
MET = [("S", 1.0, "ΔS (points)"), ("ER_i@0.30", 100.0, "Δ shadow failure rate\n(percentage points)"),
       ("ER_m@0.30", 100.0, "Δ material failure rate\n(percentage points)")]
# 2-decimal values in the ba0d300 DECISIONS entry (checked against the full-precision values below)
DEC_ROW = {"c_fuse_q02_step (final)": "final", "d": "d", "c": "c", "d + mix": "dmix", "region candidate": "reg"}


def num(t):
    return float(t.replace("−", "-").replace("+", ""))


def parse_ci(cell):
    m = re.match(r"\s*([−+\-]?[\d.]+)\s*\[([−+\-]?[\d.]+),\s*([−+\-]?[\d.]+)\]", cell)
    return num(m.group(1)), num(m.group(2)), num(m.group(3))


def r2(x):
    return float(f"{x:.2f}")


def entry_text():
    d = C.git_show(f"{PIN}:{C.DEC}")
    i = d.index("THE SINGLE TEST LOOK (20 test images")
    return d[i:i + 8000]


def holm_ranks(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, out, stop = len(ps), {}, False
    for k, i in enumerate(order):
        thr = alpha / (m - k)
        rej = (not stop) and ps[i] <= thr
        stop = stop or not rej
        out[i] = dict(rank=k + 1, threshold=thr, threshold_text=f"0.05/{m - k}", reject=rej)
    return out


def ci_row(ax, y, v, lo, hi, st, open_marker=False, ms=5.2, lw=1.3):
    ax.plot([lo, hi], [y, y], color=st["color"], lw=lw, solid_capstyle="butt", zorder=3)
    ax.plot([v], [y], marker=st["marker"], ms=ms, mfc="white" if open_marker else st["color"], mec=st["color"], mew=1.1,
            ls="none", zorder=4)


def style_axis(ax, xlabel):
    ax.axvline(0, color=FS.INK, lw=0.7, zorder=1)
    ax.grid(axis="x", color=FS.GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, labelpad=2)


def fmt(x, nd=2):
    return f"{x:+.{nd}f}".replace("-", "−")


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    for f, h in SHA.items():
        S.verify_decisions(f, h, ENTRY, pin=PIN)
    prot = json.loads(F_PROT.read_text())
    res = json.loads(F_RES.read_text())
    # aggregate fields only (never per_image_S / checks / image lists)
    n_img = prot["n_images"]
    assert n_img == 20 and res["scopes"]["test"]["n_images"] == 20
    mp = prot["map"]
    assert res["ref"] == mp["cfg3"]
    runs = res["scopes"]["test"]["runs"]
    vs = {}
    for role in ARMS_C:
        vr = runs[mp[role]]["vs_ref"]
        assert vr["against"] == mp["cfg3"], (role, vr["against"])
        vs[role] = {k: dict(value=vr[k]["value"] * sc, ci=[c * sc for c in vr[k]["ci"]]) for k, sc, _ in MET}
        vs[role]["S_arm"] = runs[mp[role]]["S"]["value"]
    S_ref = runs[mp["cfg3"]]["S"]["value"]
    assert S_ref == prot["S_cfg3"]
    P = prot["primary"]
    assert P["value"] == vs["final"]["S"]["value"] and P["ci"] == vs["final"]["S"]["ci"], "primary != results.json vs_ref S"
    assert prot["final_name"] == "c_fuse_q02_step" and P["confirmed"] is False
    sec = prot["secondary"]
    assert [s["name"] for s in sec] == list(SEC)
    hr = holm_ranks([s["p"] for s in sec])
    for i, s in enumerate(sec):
        assert hr[i]["reject"] == s["holm_reject"] is False, s["name"]
        assert hr[i]["rank"] == SEC[s["name"]][3], (s["name"], hr[i])

    # ---- check every plotted value against the 2-decimal DECISIONS tables of ba0d300
    txt = entry_text()
    checks = []
    m = re.search(r"ΔS ([−+][\d.]+) \[([−+][\d.]+), ([−+][\d.]+)\]\. The CI includes 0", txt)
    checks.append(("primary", (r2(P["value"]), *map(r2, P["ci"])), tuple(num(g) for g in m.groups())))
    for s in sec:
        lab = s["name"]
        row = [ln for ln in txt.splitlines() if ln.strip().startswith(f"| {lab} |")]
        assert len(row) == 1, lab
        cells = [c.strip() for c in row[0].strip().strip("|").split("|")]
        checks.append((lab, (r2(s["value"]), *map(r2, s["ci"]), s["p"]), (*parse_ci(cells[1]), float(cells[2]))))
    for name, role in DEC_ROW.items():
        row = [ln for ln in txt.splitlines() if ln.strip().startswith(f"| {name} |")]
        assert len(row) == 1, name
        cells = [c.strip() for c in row[0].strip().strip("|").split("|")]
        got = (r2(vs[role]["S_arm"]),) + tuple(x for k, _, _ in MET for x in (r2(vs[role][k]["value"]), *map(r2, vs[role][k]["ci"])))
        exp = (float(cells[1]),) + tuple(x for c in cells[2:5] for x in parse_ci(c))
        checks.append((name, got, exp))
    bad = [c for c in checks if tuple(c[1]) != tuple(c[2])]
    for c in checks:
        print(f"check vs ba0d300 table: {c[0]}: plotted (2 dp) {c[1]} | table {c[2]} -> {'OK' if c not in bad else 'MISMATCH'}")
    if bad:
        raise SystemExit(f"plotted values differ from the ba0d300 tables: {bad}")

    # ---------------------------------------------------------------- layout
    fig = plt.figure(figsize=(7.2, 6.55))
    L, Rr = 0.255, 0.70          # left edge of axes, right edge of (a)/(b) axes (annotations to the right)
    ax_a = fig.add_axes([L, 0.865, Rr - L, 0.055])
    ax_b = fig.add_axes([L, 0.505, Rr - L, 0.255])
    wC, gC = 0.215, 0.035
    ax_c = [fig.add_axes([L + j * (wC + gC), 0.125, wC, 0.275]) for j in range(3)]

    # (a) primary
    st = FS.arm(ROLE["final"])
    v, (lo, hi) = P["value"], P["ci"]
    ci_row(ax_a, 0, v, lo, hi, st)
    ax_a.set_yticks([0], ["cue fusion q02 + soft step\n− configuration 3"])
    ax_a.set_ylim(-0.6, 0.6)
    ax_a.set_xlim(-6.2, 3.2)
    style_axis(ax_a, "ΔS (points; lower is better)")
    ax_a.text(1.02, 0.5, f"ΔS {fmt(v)} [{fmt(lo)}, {fmt(hi)}]\np {P['p']:.3f}; CI includes 0:\nnot confirmed",
              transform=ax_a.transAxes, ha="left", va="center", fontsize=6.8, linespacing=1.3)
    fig.text(0.01, 0.945, "(a) Primary comparison (registered; one look, 20 test images)", fontsize=8.2, fontweight="bold")

    # (b) secondaries (order H1..H4 top to bottom)
    for i, s in enumerate(sec):
        lab, metric, arm_name, _ = SEC[s["name"]]
        y = -i
        ci_row(ax_b, y, s["value"], s["ci"][0], s["ci"][1], FS.arm(arm_name))
        h = hr[i]
        ax_b.text(1.02, (len(sec) - 1 - i + 0.5) / len(sec), f"{metric}: {fmt(s['value'])} [{fmt(s['ci'][0])}, {fmt(s['ci'][1])}]\n"
                  f"p {s['p']:.3f}; Holm rank {h['rank']}, threshold {h['threshold']:.4g}\nnot rejected",
                  transform=ax_b.transAxes, ha="left", va="center", fontsize=6.4, linespacing=1.3)
    ax_b.set_yticks([-i for i in range(len(sec))], [SEC[s["name"]][0] for s in sec], fontsize=6.6)
    ax_b.set_ylim(-len(sec) + 0.45, 0.55)
    ax_b.set_xlim(-6.2, 16.0)
    style_axis(ax_b, "Δ (points: S for H1, H2, H4; long-range failure rate × 100 for H3)")
    fig.text(0.01, 0.785, "(b) Secondary comparisons (registered; Holm step-down, family-wise 0.05; none rejected)", fontsize=8.2,
             fontweight="bold")

    # (c) each arm against configuration 3, descriptive
    ys = {role: -k for k, role in enumerate(ARMS_C)}
    lims = [(-6.2, 3.2), (-7.5, 10.0), (-16.0, 3.0)]
    for j, (k, _, xl) in enumerate(MET):
        ax = ax_c[j]
        for role in ARMS_C:
            d = vs[role][k]
            ci_row(ax, ys[role], d["value"], d["ci"][0], d["ci"][1], FS.arm(ROLE[role]), open_marker=True, ms=4.8, lw=1.2)
        ax.set_ylim(-len(ARMS_C) + 0.45, 0.55)
        ax.set_xlim(*lims[j])
        style_axis(ax, xl)
        if j == 0:
            ax.set_yticks(list(ys.values()), [SHORT.get(ROLE[r], ROLE[r]) for r in ARMS_C], fontsize=6.6)
        else:
            ax.set_yticks(list(ys.values()), [""] * len(ARMS_C))
    for role in ARMS_C:
        ax_c[2].text(1.04, ys[role], "descriptive", transform=ax_c[2].get_yaxis_transform(), ha="left", va="center",
                     fontsize=6.0, color=FS.MUTED, style="italic")
    fig.text(0.01, 0.43, "(c) Each arm − configuration 3 (descriptive; no test, no multiplicity correction)", fontsize=8.2,
             fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=FS.INK, lw=1.2, marker="o", ms=4.8, mfc=FS.INK, mec=FS.INK,
                               label="registered comparison: point, 95% CI"),
                        Line2D([], [], color=FS.INK, lw=1.2, marker="o", ms=4.8, mfc="white", mec=FS.INK,
                               label="descriptive: point, 95% CI")],
               loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=6.6, handlelength=2.2)
    out = FS.save(fig, FIGSTEM)

    S.notes.append("Values plotted at full precision from test_look.json (primary, secondary) and results.json (vs_ref; ER x 100). "
                   "Every plotted value rounds to the 2-decimal value in the ba0d300 DECISIONS tables (checked).")
    S.notes.append("No test image, annotation, rows.json or per-image value was read: only the aggregate fields named in "
                   "the script's docstring.")
    S.write(dict(values_source="full precision (test_look.json, results.json); ba0d300's 2-decimal tables used only as a check",
                 n_test_images=n_img, bootstrap="paired image bootstrap, B 2000, numpy default_rng(0), percentile 95% CI; "
                 "p two-sided 2 x min(share <= 0, share >= 0), floored at 1/2000 (training/tools/test_look.py @ ba0d300)",
                 primary=dict(comparison="cue fusion q02 + soft step − configuration 3", metric="S", **P),
                 secondary=[dict(name=s["name"], label=SEC[s["name"]][0].replace("\n", " "), metric=SEC[s["name"]][1],
                                 value=s["value"], ci=s["ci"], p=s["p"], holm_rank=hr[i]["rank"], holm_threshold=hr[i]["threshold"],
                                 holm_threshold_text=hr[i]["threshold_text"], rejected=s["holm_reject"]) for i, s in enumerate(sec)],
                 each_arm_vs_configuration_3={ROLE[r]: dict(run=mp[r], S=vs[r]["S_arm"], S_configuration_3=S_ref,
                                                             dS=vs[r]["S"], d_shadow_pp=vs[r]["ER_i@0.30"], d_material_pp=vs[r]["ER_m@0.30"],
                                                             status="descriptive") for r in ARMS_C},
                 table_checks=[dict(item=c[0], plotted_2dp=list(c[1]), ba0d300_table=list(c[2])) for c in checks]))
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
