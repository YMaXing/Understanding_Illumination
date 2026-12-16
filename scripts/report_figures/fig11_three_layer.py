"""Figure 11: the three-layer prototype I = R·L + H (highlight layer H; S in the code), synthetic scene of amendment 2
(branch three-layer @ 7fc055c), with the recovered R, L and H for round-1 options A and B.

Top row: the synthetic input I and its true R, L and H, plus the scene's structure (regions, mask M, relaxed weight
columns, blob centre). Rows 2 and 3 (only if the re-run's gate passed): options A and B, recovered R, L and H and the
false-H map (H > 0 where the true H is 0). The recovered arrays come from scripts/report_figures/fig11_three_layer_run.py,
which re-ran the committed CPU tests' synthetic solves (owner's exception, CPU only) and wrote
report/derived/three_layer/{A,B}.npz with their SHA-256 in report/derived/three_layer/manifest.json together with the
gate (committed shares and A's relative L1 errors reproduced at the stored precision). If manifest.json says the gate
failed, or an array's SHA-256 differs from the manifest, the recovered rows are dropped and only the scene and the
ground truth are drawn.

Inputs (SHA-256 printed and written to report/figures/sources/fig11_three_layer.json):
  - training/tests/test_three_layer.py @ 7fc055c: scene() and its constants, executed here unchanged (taken from the
    source text by ast) for the truth;
  - training/training/three_layer.py @ 7fc055c: G3 and EPS_I;
  - illumination_edge/DECISIONS.md @ 7fc055c: the committed test results (asserted present verbatim);
  - report/derived/three_layer/manifest.json, A.npz, B.npz (each array file checked against the manifest's SHA-256).
Self-checks (assert): true Σ H = 82,896 (DECISIONS "true 82,896"); |M ∩ shadow| = 160 px; region 2 masked share 30 %.

Display: I with the val page's mapping (linear / its own 99.5th percentile, clipped, gamma 1/2.2). R and L as on the
val comparison pages (illumination_edge/report_assets/val_page.py: exp(log R), exp(log L), one divisor per layer = the
99.5th percentile pooled over the panels shown, here truth + A + B, clipped, gamma 1/2.2), after removing from each
recovered log R and log L the one global per-channel offset the tests also remove (gauge_err: the median log error).
H as Σ_ch H / Σ_ch I on the fixed 0-0.5 scale the prototype's registration set for its S panels (entry d4bcb51).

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
from matplotlib.patches import Circle, Patch  # noqa: E402

FIGSTEM = "fig11_three_layer"
PIN = "7fc055c"
TEST = "training/tests/test_three_layer.py"
MODEL = "training/training/three_layer.py"
DEC = "illumination_edge/DECISIONS.md"
DERIVED = FS.REPO / "report" / "derived" / "three_layer"
CONSTS = ("SIG", "LAM_S", "BLOB_SIG", "BLOB_PEAK", "SH_COLS", "SH_DROP", "W_EDGE", "N0")
# committed phrases the figure relies on (asserted verbatim in DECISIONS.md @ PIN)
PHRASES = ["| A | 77,591 (93.6 %) | 76,691 (92.5 %) | 76,432 (92.2 %) |",
           "| B | 12,380 (14.9 %) | 38,916 (46.9 %) | 63,221 (76.3 %) | 72,698 (87.7 %) |",
           "0.079 / 0.089 / **0.153**", "**0.236 / 0.245 / 0.342**", "true 82,896",
           "S is non-zero at 2 of the 160 M ∩ shadow pixels (1.25 % against ≤ 1 %)",
           "The values there are at most 0.2 (A) and 1.1 (B) raw.",
           "at 4.3 % (A) and 4.5 % (B) of the masked pixels more than 4 blob σ from the blob",
           "for both options, the R and L rule, and rounds and identity",
           "The recovered L step across the shadow inside M is within 0.0004 of the truth in every channel.",
           "(S as Σ_ch S / Σ_ch I, fixed scale 0 to 0.5)"]
OPT_TEXT = {"A": "option A\n(masked pixels out of\nround 1's material term)",
            "B": "option B\n(smoothness × 10 on\nunrelaxed links in M,\nround 1)"}


def git(args, text=True):
    return subprocess.run(["git", "-C", str(FS.REPO), *args], check=True, capture_output=True, text=text).stdout


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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
            ids = [e.id for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)]
            if any(i in names for i in ids):
                out.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            out.append(ast.get_source_segment(src, node))
    return "\n".join(out)


def tone(x, p=None):
    p = np.percentile(x, 99.5) if p is None else p
    return np.clip(x / p, 0, 1) ** (1 / 2.2)


def gauge(est, true):
    """est − the one global per-channel offset the tests remove (gauge_err: median of est − true)."""
    return est - np.median((est - true).reshape(-1, 3), 0)


def load_recovered(inputs):
    """({opt: arrays}, manifest, None) if the manifest exists, its gate passed and every array matches its SHA-256;
    else (None, manifest or None, reason)."""
    mp = DERIVED / "manifest.json"
    if not mp.exists():
        return None, None, "report/derived/three_layer/manifest.json not found (re-run not done)"
    man = json.loads(mp.read_text(encoding="utf-8"))
    h = sha(mp)
    print(f"input report/derived/three_layer/manifest.json sha256 {h}")
    inputs.append(dict(path="report/derived/three_layer/manifest.json", sha256=h,
                       record="written by scripts/report_figures/fig11_three_layer_run.py (re-run of the committed CPU tests @ 7fc055c); "
                              "its SHA-256 is recorded here and committed with this sources file", ok=True))
    out = {}
    for opt in ("A", "B"):
        rec = man["options"][opt]
        p = FS.REPO / rec["file"]
        h = sha(p)
        ok = h == rec["sha256"]
        print(f"input {rec['file']} sha256 {h} {'== manifest' if ok else '!= manifest ' + rec['sha256']}")
        inputs.append(dict(path=rec["file"], sha256=h, record=f"report/derived/three_layer/manifest.json (sha256 {rec['sha256']})", ok=ok))
        if not ok:
            return None, man, f"{rec['file']} SHA-256 differs from the manifest"
        with np.load(p) as z:
            out[opt] = {k: z[k] for k in z.files}
    if not man.get("gate_passed"):
        return None, man, "the re-run did not reproduce the committed numbers (gate failed)"
    return out, man, None


def main():
    FS.setup()
    inputs = []
    tsrc, rec = show(TEST)
    inputs.append(rec)
    msrc, rec = show(MODEL)
    inputs.append(rec)
    dsrc, rec = show(DEC)
    inputs.append(rec)
    for phrase in PHRASES:
        assert phrase in dsrc, phrase
    ns = {"np": np}
    exec(pick(msrc, names=("G3", "EPS_I")), ns)
    ns["TL"] = SimpleNamespace(G3=ns["G3"], EPS_I=ns["EPS_I"])
    exec(pick(tsrc, names=CONSTS, funcs=("scene",)), ns)
    sc = ns["scene"]()                                           # the test's own call: seed 0, with S
    H, W = sc["reg"].shape
    M = sc["comp"] > 0
    sumS = float(sc["S"].sum())
    n_ms = int((M & sc["shadow"]).sum())
    share2 = float(M[sc["reg"] == 2].mean())
    print(f"scene {H} x {W}; true sum H {sumS:.3f}; |M ∩ shadow| {n_ms}; masked share of region 2 {share2:.3f}")
    assert round(sumS) == 82896, sumS
    assert n_ms == 160 and abs(share2 - 0.30) < 1e-12

    rec_arr, man, skip_reason = load_recovered(inputs)
    show_rec = rec_arr is not None
    print("recovered rows:", "drawn" if show_rec else f"dropped ({skip_reason})")

    I = np.exp(sc["lI"])                                         # = max(I_noisy, 1), as the test feeds the model
    Rt, Lt = sc["R"], np.exp(sc["logL"])
    ratio = lambda S: S.sum(-1) / I.sum(-1)                      # noqa: E731
    Rs, Ls = {"true": Rt}, {"true": Lt}
    if show_rec:
        for o, z in rec_arr.items():
            assert z["M"].shape == M.shape and (z["M"] == M).all(), o
            Rs[o] = np.exp(gauge(z["log_R"], np.log(Rt)))
            Ls[o] = np.exp(gauge(z["log_L"], sc["logL"]))
    pR = np.percentile(np.concatenate([v.ravel() for v in Rs.values()]), 99.5)
    pL = np.percentile(np.concatenate([v.ravel() for v in Ls.values()]), 99.5)

    # ---------------------------------------------------------------- layout: (1 or 3) rows x 5 columns
    nrow = 3 if show_rec else 1
    cw, gap, left, top, bot = 1.30, 0.10, 0.08, 0.36, 0.05
    ch = cw * H / W
    leg_h = 0.95                                                 # room under the top row (colour bar, legend)
    rgap = 0.62                                                  # room under rows 2-3 (false-H counts) + next title
    fw = left * 2 + 5 * cw + 4 * gap
    fh = top + ch + (leg_h + (nrow - 1) * (ch + rgap) - rgap if nrow > 1 else leg_h) + bot
    fig = plt.figure(figsize=(fw, fh))
    ys = [fh - top - ch]
    for k in range(1, nrow):
        ys.append(ys[0] - leg_h - (k - 1) * (ch + rgap) - ch)

    def ax_at(j, y):
        return fig.add_axes([(left + j * (cw + gap)) / fw, y / fh, cw / fw, ch / fh])

    def frame(ax):
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FS.MUTED), sp.set_linewidth(0.5)

    def img(ax, im, title, **kw):
        out = ax.imshow(im, interpolation="nearest", **kw)
        frame(ax)
        ax.set_title(title, fontsize=6.6)
        return out

    y0 = ys[0]
    img(ax_at(0, y0), tone(I), "synthetic input I\n= R·L + H + noise")
    img(ax_at(1, y0), tone(Rt, pR), "true R\n(four regions)")
    img(ax_at(2, y0), tone(Lt, pL), "true L\n(flat, cast-shadow band)")
    imS = img(ax_at(3, y0), ratio(sc["S"]), "true H, Σ H / Σ I\n(coloured highlight blob)", cmap="magma", vmin=0, vmax=0.5)
    cax = fig.add_axes([(left + 3 * (cw + gap) + 0.08) / fw, (y0 - 0.16) / fh, (cw - 0.16) / fw, 0.06 / fh])
    cb = fig.colorbar(imS, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label("Σ_ch H / Σ_ch I (fixed 0–0.5)", fontsize=5.6)

    # structure panel
    cy, cx = 3 * H // 4, 6
    ax = ax_at(4, y0)
    base = np.full((H, W, 3), 1.0)
    base[M] = (0.80, 0.86, 0.95)
    ax.imshow(base, interpolation="nearest")
    ax.axhline(H // 2 - 0.5, color=FS.MUTED, lw=0.5)
    ax.axvline(W // 2 - 0.5, color=FS.MUTED, lw=0.5)
    relaxed = sc["w"] < 1
    ax.imshow(np.ma.masked_where(~relaxed, relaxed.astype(float)), cmap="Greys", vmin=0, vmax=1.6, alpha=0.9, interpolation="nearest")
    ax.contour(sc["shadow"].astype(float), levels=[0.5], colors=[FS.INK], linewidths=0.6, linestyles="dashed")
    ax.plot([cx], [cy], marker="+", ms=5, mew=0.9, color="#D55E00", ls="none")
    for r in range(1, 5):
        yy, xx = np.nonzero(sc["reg"] == r)
        ax.text(xx.mean() + (6 if r in (1, 3) else 0), yy.mean() + (5 if r in (1, 2) else -4), str(r), fontsize=5.5, color=FS.MUTED, ha="center", va="center")
    frame(ax)
    ax.set_title("scene structure\n(regions 1–4, mask M)", fontsize=6.6)
    ax.legend(handles=[Patch(fc=(0.80, 0.86, 0.95), ec="none", label="mask M"),
                       Patch(fc="#7A7A7A", ec="none", label="relaxed links (w 0.05)"),
                       Line2D([], [], color=FS.INK, lw=0.6, ls="--", label="shadow band"),
                       Line2D([], [], color="#D55E00", marker="+", ls="none", ms=5, label="blob centre")],
              loc="upper left", bbox_to_anchor=(0.0, -0.03), fontsize=5.2, frameon=False, ncol=1, handlelength=1.4)

    plotted = {}
    if show_rec:
        far_ex = (4 * ns["BLOB_SIG"])                            # the tests' "more than 4 blob σ from the blob"
        for k, o in enumerate(("A", "B"), start=1):
            z, y = rec_arr[o], ys[k]
            r = man["options"][o]
            Hh = z["H"]
            fh_ = r["false_H"]
            a0 = ax_at(0, y)
            a0.axis("off")
            sh = " / ".join(f"{v:.1f}" for v in r["share_pct_per_round"])
            rl = " / ".join(f"{v:.3f}" for v in r["rel_l1_RGB"])
            a0.text(0.0, 1.10, OPT_TEXT[o], fontsize=6.2, fontweight="bold", transform=a0.transAxes, ha="left", va="top")
            a0.text(0.0, 0.42 if o == "A" else 0.30, f"Σ H found, per round:\n{sh} %\nrel. L1 R / G / B\n(tolerance 0.15):\n{rl}",
                    fontsize=5.2, transform=a0.transAxes, ha="left", va="top", color=FS.INK, linespacing=1.2)
            img(ax_at(1, y), tone(Rs[o], pR), f"recovered R ({o})")
            img(ax_at(2, y), tone(Ls[o], pL), f"recovered L ({o})")
            img(ax_at(3, y), ratio(Hh), f"recovered H ({o}), Σ H / Σ I", cmap="magma", vmin=0, vmax=0.5)
            # false H: H > 0 inside M where the truth is ~0 (on the shadow, and > 4 blob σ from the blob)
            ax = ax_at(4, y)
            base = np.full((H, W, 3), 1.0)
            base[M] = (0.80, 0.86, 0.95)
            base[M & (sc["d2"] <= far_ex ** 2)] = (0.90, 0.90, 0.90)
            ax.imshow(base, interpolation="nearest")
            ax.contour(sc["shadow"].astype(float), levels=[0.5], colors=[FS.INK], linewidths=0.6, linestyles="dashed")
            ax.add_patch(Circle((cx, cy), far_ex, fill=False, ec=FS.MUTED, lw=0.5, ls=":"))
            fy, fx = np.nonzero(M & (sc["d2"] > far_ex ** 2) & (Hh.sum(-1) > 0))
            ax.plot(fx, fy, ls="none", marker="s", ms=1.3, mew=0, color="#B00020")
            ax.set_xlim(-0.5, W - 0.5), ax.set_ylim(H - 0.5, -0.5)   # the circle must not widen the image extent
            frame(ax)
            ax.set_title(f"false H ({o}):\nH > 0 where true H = 0", fontsize=6.0)
            ax.text(0.0, -0.04, f"H > 0 at {fh_['nonzero_on_M_and_shadow']} of {fh_['M_and_shadow_px']} M ∩ shadow px\n"
                                f"(max {fh_['max_on_M_and_shadow']:.1f} raw) and at {fh_['nonzero_far_masked_pct']:.1f} %\n"
                                f"of masked px > 4 blob σ from the blob",
                    fontsize=4.9, transform=ax.transAxes, ha="left", va="top", color=FS.INK, linespacing=1.15)
            plotted[o] = dict(share_pct_per_round=[round(v, 1) for v in r["share_pct_per_round"]],
                              rel_l1_RGB=[round(v, 3) for v in r["rel_l1_RGB"]],
                              false_H=dict(nonzero_on_M_and_shadow=fh_["nonzero_on_M_and_shadow"],
                                           max_on_M_and_shadow=round(fh_["max_on_M_and_shadow"], 1),
                                           nonzero_far_masked_pct=round(fh_["nonzero_far_masked_pct"], 1)))
            # the drawn false-H numbers recomputed from the array itself
            ms = M & sc["shadow"]
            assert int((Hh.sum(-1)[ms] > 0).sum()) == fh_["nonzero_on_M_and_shadow"]
            assert abs(100 * float((Hh.sum(-1)[M & (sc["d2"] > far_ex ** 2)] > 0).mean()) - fh_["nonzero_far_masked_pct"]) < 1e-9
        fig.legend(handles=[Patch(fc=(0.80, 0.86, 0.95), ec="none", label="mask M (true H ≈ 0)"),
                            Patch(fc=(0.90, 0.90, 0.90), ec="none", label="≤ 4 blob σ (not counted)"),
                            Line2D([], [], color="#B00020", marker="s", ls="none", ms=2.5, label="H > 0"),
                            Line2D([], [], color=FS.INK, lw=0.6, ls="--", label="shadow band")],
                   loc="upper left", bbox_to_anchor=((left + 1 * (cw + gap)) / fw, (ys[2] - 0.06) / fh), fontsize=5.2,
                   frameon=False, ncol=4, handlelength=1.2, columnspacing=1.0)
    out = FS.save(fig, FIGSTEM)

    panels = ["input I", "true R", "true L", "true H", "scene structure"]
    rec_panels = [f"{p} ({o})" for o in ("A", "B") for p in ("recovered R", "recovered L", "recovered H", "false H")]
    src = dict(figure=FIGSTEM, script=f"scripts/report_figures/{FIGSTEM}.py", inputs=inputs,
               panels=panels + (rec_panels if show_rec else []),
               skipped_panels=([] if show_rec else [dict(panel=p, reason=skip_reason) for p in rec_panels]),
               naming="highlight layer H; S in the code (training/training/three_layer.py, the tests and DECISIONS.md)",
               committed_numbers=dict(
                   source=f"{DEC} @ {PIN}, entries 045c12e (first CPU tests), ae757cb (amendment 2 registration) and 7fc055c "
                          "(amendment 2 tests: the table and the shadow check)",
                   quoted_verbatim=PHRASES,
                   shares_pct=dict(A=[93.6, 92.5, 92.2], B=[14.9, 46.9, 76.3, 87.7]),
                   sum_per_round=dict(A=[77591, 76691, 76432], B=[12380, 38916, 63221, 72698], true=82896),
                   rel_l1_RGB=dict(A=[0.079, 0.089, 0.153], B=[0.236, 0.245, 0.342]),
                   false_H=dict(M_and_shadow="2 of 160 px non-zero under both options; max 0.2 (A), 1.1 (B) raw",
                                far_masked="4.3 % (A), 4.5 % (B) of masked px > 4 blob σ from the blob")),
               rerun=(None if man is None else dict(gate_passed=man["gate_passed"], tolerance=man["tolerance"],
                                                    env=man["env"], exported_commit=man["exported_commit"]["full"],
                                                    reproduced={o: dict(share_pct_per_round=man["options"][o]["share_pct_per_round"],
                                                                        sum_H_per_round=man["options"][o]["sum_H_per_round"],
                                                                        rel_l1_RGB=man["options"][o]["rel_l1_RGB"],
                                                                        peak_RGB=man["options"][o]["peak_RGB"],
                                                                        false_H=man["options"][o]["false_H"],
                                                                        rounds=man["options"][o]["rounds"],
                                                                        stopped=man["options"][o]["stopped"])
                                                                for o in man["options"]})),
               plotted_values=plotted,
               notes=["truth generated by the committed scene() of training/tests/test_three_layer.py @ 7fc055c, executed "
                      "unchanged (default seed 0, with H); the recovered layers come from the re-run's arrays (manifest above)",
                      "recovered log R and log L: one global per-channel offset removed (median log error, as the tests' gauge_err) "
                      "before display; H is shown as stored",
                      "H drawn is res['S'] of the last solve (the layer the tests score; with R and L it satisfies the identity)"],
               scene=dict(H=H, W=W, true_sum_H=sumS, M_and_shadow_px=n_ms, region2_masked_share=share2,
                          constants={k: (np.asarray(ns[k]).tolist()) for k in CONSTS}),
               display=dict(I="/ its own 99.5th percentile, clipped, gamma 1/2.2 (val page mapping)",
                            R_L="val_page.py mapping: one divisor per layer = 99.5th percentile pooled over truth"
                                + (" + A + B" if show_rec else "") + f" (p_R {pR:.6g}, p_L {pL:.6g}), clipped, gamma 1/2.2",
                            H="sum_ch H / sum_ch I, magma, fixed [0, 0.5] (registration d4bcb51 panels)"))
    p = FS.FIG / "sources" / f"{FIGSTEM}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(src, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
