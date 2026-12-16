"""Figure 6: partial relaxation. The newly failing shadow pair whose relaxation is the median of the [0.5, 0.9) bin
(val without taiwei_cui_084; report item J): visaria_keval_069, pair t=1794797672852. Crop around the pair: the input,
then for configuration 3 and for soft step + confidence the relaxation 1 - w (fixed 0-1 scale), R and L, with the two
patches and the segment marked; each arm's call at tau* 0.30 and its E from the validation rows.

Read-only. Inputs (each hash-checked, see figimg_common.py):
  - <Project>/pipeline_study/eval/stage6/results.json and rows.json (validation, DECISIONS.md @ d05f4ac entry 87f7ae3):
    runs cfg3.batch20k (configuration 3) and final.d_long (soft step + confidence, the run validation scored); the
    pair's E, el0.30 and fail0.30;
  - the two solves the evaluation scored, via the sidecar manifest eval_manifests/stage6.csv @ 7efc2a0;
  - w from each arm's bundle: bundles/a_cfg3.g_none.r_frozen (bit-equal to the canonical configuration-3 bundle on all
    80, DECISIONS.md @ d05f4ac entry 64170c9) and bundles/d_soft_conf.g_none.r_frozen, through ready_index.json and
    the manifests (entry 64170c9);
  - weights/export_pairs.json (label-free weight export; SHA-256 prefix in DECISIONS.md @ d05f4ac, entry ad1b70e):
    the pair's relaxation per arm and the pixel where it is taken;
  - pair geometry: metrics/annotations/visaria_keval_069.json @ annotations-v1.1; canonical image against its
    image_sha256.
Self-checks (assert): the pair is eligible under both arms, passes under configuration 3 and fails under soft step +
confidence; E recomputed from each solve's log R (channel RMS of the difference of the two patch medians) equals the
stored E; the band maximum of 1 - w (pixels within 1 px of the segment) equals the export's relaxation per arm;
the soft step + confidence relaxation equals the bin median of report item J (0.7176824808120728).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig06_partial_relaxation.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import json  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIGSTEM = "fig06_partial_relaxation"
STEM = "visaria_keval_069"
PID = "t=1794797672852"
EV = C.PS / "eval" / "stage6"
EXP = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json"
# plain name, stage6 run, bundle, export arm key
ARMS = [("configuration 3", "cfg3.batch20k", "a_cfg3.g_none.r_frozen", "a_cfg3"),
        ("soft step + confidence", "final.d_long", "d_soft_conf.g_none.r_frozen", "d_soft_conf")]
TAU = "0.30"
J_MEDIAN = 0.7176824808120728      # report item J, J_newfail_bins.py: [0.5, 0.9) bin median, val without 084
SZ = 176                           # crop side (px)


def band_max(relax, A, B):
    """max of relax over pixels whose centre lies within 1 px of segment A-B (centre to centre); returns value, (row, col)."""
    (xa, ya, _), (xb, yb, _) = A, B
    y0, y1 = int(min(ya, yb)) - 2, int(max(ya, yb)) + 3
    x0, x1 = int(min(xa, xb)) - 2, int(max(xa, xb)) + 3
    yy, xx = np.mgrid[y0:y1, x0:x1]
    P = np.stack([xx, yy], -1).astype(float)
    a, d = np.array([xa, ya], float), np.array([xb - xa, yb - ya], float)
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    m = np.linalg.norm(P - (a + t[..., None] * d), axis=-1) <= 1.0
    v = relax[y0:y1, x0:x1][m]
    i = int(np.argmax(v))
    return float(v[i]), (int(yy[m][i]), int(xx[m][i]))


def patch_E(logR, A, B):
    def med(x, y, r):
        return np.median(logR[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0)
    d = med(B[0], B[1], B[2]) - med(A[0], A[1], A[2])
    return float(np.sqrt(np.mean(d ** 2)))


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "val"
    res = json.loads(S.verify_decisions(EV / "results.json", "0cbee1117ae97fe52dc5", "87f7ae3 (validation, val look 1)").read_text())
    rows = json.loads(S.verify_decisions(EV / "rows.json", "ad5f1244ab888099d93d", "87f7ae3 (validation, val look 1)").read_text())
    exp = json.loads(S.verify_decisions(EXP, "52c3bd0bea58ea45da73", "ad1b70e (Stage 0 registration, label-free maps pinned)").read_text())
    ann = C.annotation(STEM)
    g = {p["id"]: p for p in ann["pairs"]}[PID]
    assert g["type"] == "i", g
    A, B = C.end(g["A"]), C.end(g["B"])
    img = S.verify_image(STEM, C.image_candidates(STEM))
    rgb = C.read_rgb(img)
    H, W = rgb.shape[:2]

    info, sols, relax = {}, {}, {}
    for name, run, bid, ek in ARMS:
        row = [q for q in rows[run][STEM] if q["id"] == PID]
        assert len(row) == 1, (run, len(row))
        row = row[0]
        assert row["kind"] == "i" and row[f"el{TAU}"], row
        e = [q for q in exp[STEM][ek] if q["id"] == PID][0]
        p = S.verify_solve("stage6", run, STEM)
        if p is None:
            raise SystemExit(f"solve for {run} has no matching SHA-256 in the sidecar manifest")
        oj = json.loads((p.parent / f"{STEM}_optimum.json").read_text())
        assert oj["it"] == res["checks"][run][STEM]["it"], (run, oj["it"])
        z = np.load(p)
        logR = z["log_R"].astype(np.float64)
        E_re = patch_E(logR, A, B)
        assert abs(E_re - row["E"]) < 1e-12, (run, E_re, row["E"])     # self-check: stored E from the solve's log R
        sols[name] = (np.exp(logR), np.exp(z["log_L"].astype(np.float64)))
        bp, _ = S.verify_bundle(bid, STEM)
        if bp is None:
            raise SystemExit(f"bundle {bid} failed its hash check")
        w = np.load(bp)["w"]
        assert w.shape == (H, W)
        rmap = (np.float32(1) - w).astype(np.float64)
        bm, at = band_max(rmap, A, B)
        assert abs(bm - e["value"]) < 1e-6 and list(at) == e["at"], (name, bm, at, e)   # self-check vs export
        relax[name] = rmap
        info[name] = dict(run=run, bundle=bid, E=row["E"], nI=row["nI"], eligible=row[f"el{TAU}"], fails=row[f"fail{TAU}"],
                          relaxation=e["value"], relaxation_at_row_col=e["at"], iterations=oj["it"])
    assert not info["configuration 3"]["fails"] and info["soft step + confidence"]["fails"]
    assert info["soft step + confidence"]["relaxation"] == J_MEDIAN
    pR, pL = C.pooled_divisors(list(sols.values()))   # full images, both arms (val_page.py mapping)

    cx, cy = (A[0] + B[0]) / 2, (A[1] + B[1]) / 2
    X0, Y0 = int(round(cx - SZ / 2)), int(round(cy - SZ / 2))
    X0, Y0 = min(max(X0, 0), W - SZ), min(max(Y0, 0), H - SZ)
    cr = (slice(Y0, Y0 + SZ), slice(X0, X0 + SZ))
    Ac, Bc = (A[0] - X0, A[1] - Y0, A[2]), (B[0] - X0, B[1] - Y0, B[2])
    inp = C.show_input(rgb)

    # ---------------------------------------------------------------- layout: 2 rows x 4 columns
    cw, gap, lab_w, top, rowgap, bot = 1.30, 0.06, 1.62, 0.30, 0.42, 0.55
    fw = 0.08 + cw + 0.22 + lab_w + 3 * cw + 2 * gap + 0.08
    fh = top + 2 * cw + rowgap + bot
    fig = plt.figure(figsize=(fw, fh))

    def axes(x, row):
        y = bot + (1 - row) * (cw + rowgap)
        return fig.add_axes([x / fw, y / fh, cw / fw, cw / fh])

    # column 1: full input with crop box (row 0), input crop (row 1)
    ax = axes(0.08, 0)
    ax.imshow(inp, interpolation="lanczos")
    ax.add_patch(Rectangle((X0 - 0.5, Y0 - 0.5), SZ, SZ, fill=False, ec=C.MARK, lw=0.9))
    C.clean(ax)
    ax.set_title(f"input, {STEM} (val)", fontsize=6.5)
    ax = axes(0.08, 1)
    ax.imshow(inp[cr], interpolation="nearest")
    C.draw_pair(ax, Ac, Bc, lw=0.8, halo=1.3)
    C.clean(ax)
    ax.set_title(f"input, crop ({SZ} × {SZ} px)", fontsize=6.5)
    ax.text(Ac[0] + Ac[2] + 3, Ac[1] - Ac[2] - 2, "A (lit)", color=C.MARK, fontsize=5.5, ha="left", va="bottom",
            path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
    ax.text(Bc[0] - Bc[2] - 3, Bc[1] + Bc[2] + 2, "B", color=C.MARK, fontsize=5.5, ha="right", va="top",
            path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])

    x_lab = 0.08 + cw + 0.22
    x_maps = x_lab + lab_w
    im_w = None
    for r, (name, run, bid, ek) in enumerate(ARMS):
        R, L = sols[name]
        it = info[name]
        call = "fails" if it["fails"] else "passes"
        # row label (arm, call, E, relaxation)
        y = bot + (1 - r) * (cw + rowgap)
        st = FS.arm(name)
        fig.text((x_lab + lab_w - 0.08) / fw, (y + cw - 0.02) / fh, name, ha="right", va="top", fontsize=7.2,
                 color=st["color"], fontweight="bold")
        fig.text((x_lab + lab_w - 0.08) / fw, (y + cw - 0.22) / fh,
                 f"{call} at τ* 0.30\nE = {it['E']!r}\n\nrelaxation at the pair\n(max of 1 − w within 1 px\nof the segment)\n= {it['relaxation']!r}",
                 ha="right", va="top", fontsize=6, linespacing=1.25)
        panels = [("1 − w", relax[name][cr], "relax"), ("R", C.tone(R, pR)[cr], "img"), ("L", C.tone(L, pL)[cr], "img")]
        for j, (lab, im, kind) in enumerate(panels):
            ax = axes(x_maps + j * (cw + gap), r)
            if kind == "relax":
                im_w = ax.imshow(im, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(im, interpolation="nearest")
            C.clean(ax)
            C.arm_rule(ax, name)
            C.draw_pair(ax, Ac, Bc, lw=0.8, halo=1.3)
            if kind == "relax":
                ry, rx = it["relaxation_at_row_col"]
                ax.plot([rx - X0], [ry - Y0], marker="x", ms=3.2, mew=0.9, color="#00E5FF", ls="none")
            ax.set_title(lab, fontsize=7)
            ax.set_xlim(-0.5, SZ - 0.5), ax.set_ylim(SZ - 0.5, -0.5)
    # colour bar under the 1 - w column
    cax = fig.add_axes([(x_maps + 0.05) / fw, (bot - 0.24) / fh, (cw - 0.10) / fw, 0.07 / fh])
    cb = fig.colorbar(im_w, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label("relaxation 1 − w (fixed 0–1; at most 0.95)\n× = pixel where the pair's relaxation is read", fontsize=5.8)
    out = FS.save(fig, FIGSTEM)

    S.notes.append(f"crop x {X0}-{X0 + SZ}, y {Y0}-{Y0 + SZ} (image {W} x {H}); relaxation 1 - w, magma, fixed [0, 1]")
    S.notes.append("configuration 3's w is read from bundles/a_cfg3.g_none.r_frozen, bit-equal to the canonical "
                   "configuration-3 bundle on all 80 (DECISIONS.md @ d05f4ac, entry 64170c9)")
    S.write(dict(split_check=f"{STEM}: val in split100.json @ annotations-v1.1", pair=dict(id=PID, A=g["A"], B=g["B"], lit_end=g.get("lit_end")),
                 per_arm=info, j_bin_median=J_MEDIAN, crop=dict(x0=X0, y0=Y0, size=SZ),
                 display=dict(p_R=pR, p_L=pL, note="R and L divisors pooled over the full images of the two arms shown (val_page.py mapping)")))
    for k, v in info.items():
        print(k, v)
    print(f"p_R {pR:.6g}  p_L {pL:.6g}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
