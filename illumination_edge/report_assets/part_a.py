"""Part A: continuous Sobel base (sobel-base 18a5fdd). Re-plots stored synth.json and the k = 9 caches."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import cv2
import numpy as np

from ra_common import IE, EP, PROJECT, Part, figure, new_fig, note, table, ordered_colors, INK

C = "18a5fdd"
P = Part("A", "Continuous Sobel base")
syn = P.json(IE / "sobel_base" / "synth.json", C, "ec7ec34a27ff3e6fed72883f335b5dc1c39f0ef71771d85607475c4e197bbfcf")
pan = P.json(IE / "sobel_base" / "panels" / "panels.json", C, "d2bcb65fc4f23d1dae751ab19466c07d0d2b195758b229bd62de6edd8ed93b2b")
build = P.json(IE / "sobel_base" / "parity" / "build.json", C, "aededfe7434a1979295dba574d551c66cb72ab0a48c89ce4237c84cac15cc3f9")
SYN = str(IE / "sobel_base" / "synth.json")

# ------------------------------------------------ A1 peak and FWHM against penumbra width
K = [3, 7, 9]
blur = {k: sorted([b for b in syn["blur"] if b["k"] == k], key=lambda b: b["w"]) for k in K}
reported = {  # DECISIONS 18a5fdd, "Blurred step (h = 1), peak / FWHM in px"
    0: {3: (0.500, 2.00), 7: (0.3125, 3.00), 9: (0.273, 3.50)}, 2: {3: (0.356, 2.58), 7: (0.264, 3.61), 9: (0.239, 3.97)},
    4: {3: (0.229, 4.11), 7: (0.198, 4.73), 9: (0.186, 5.01)}, 8: {3: (0.124, 7.57), 7: (0.118, 7.93), 9: (0.116, 8.11)},
    16: {3: (0.063, 14.80), 7: (0.063, 14.98), 9: (0.062, 15.08)}}
for w, d in reported.items():
    for k, (pk, fw) in d.items():
        b = [x for x in blur[k] if x["w"] == w][0]
        P.check(f"A blur k{k} w{w} peak", pk, b["peak"], 0.0006 if pk != 0.3125 else 0.00006)
        P.check(f"A blur k{k} w{w} FWHM", fw, b["fwhm"], 0.006)
cols = dict(zip(K, ordered_colors(3)))
mk = {3: "o", 7: "s", 9: "D"}


def draw_a1(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2)
    for k in K:
        w = [b["w"] for b in blur[k]]
        a1.plot(w, [b["peak"] for b in blur[k]], marker=mk[k], color=cols[k], label=f"k = {k}")
        a2.plot(w, [b["fwhm"] for b in blur[k]], marker=mk[k], color=cols[k], label=f"k = {k}")
    ww = np.linspace(0.6, 16, 100)
    a1.plot(ww, 1 / ww, color="#999999", ls=":", lw=1.5 if mode == "slides" else 0.8, label="1 / w")
    a2.plot([0, 16], [0, 16], color="#999999", ls=":", lw=1.5 if mode == "slides" else 0.8, label="FWHM = w")
    a1.set_ylim(0, 0.55)
    a1.set(xlabel="penumbra width w (px)", ylabel="peak |v| (log units / px)", title="Peak falls about as 1/w")
    a2.set(xlabel="penumbra width w (px)", ylabel="FWHM of |v| (px)", title="FWHM follows the penumbra from w ≥ 4 px")
    a2.annotate("kernel floor: 2 / 3 / 3.5 px\nfor a sharp step", xy=(0, 3.0), xytext=(3.0, 11), fontsize=base * 0.8,
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1))
    for a in (a1, a2):
        a.set_xticks([0, 2, 4, 8, 16])
        a.legend(loc="upper right" if a is a1 else "upper left")
    fig.suptitle("Continuous Sobel base: blurred step of height 1 (synthetic)")
    note(fig, "Source: sobel-base 18a5fdd, sobel_base/synth.json (blur). Σ|v| across the edge = 1.0000 in every case.", base)
    return fig


files = figure("A1_sobel_peak_fwhm_vs_penumbra", draw_a1)
P.add("figure", "A1_sobel_peak_fwhm_vs_penumbra",
      "Blurred unit step: peak |v| falls about as 1/w (k = 9: 0.273 at w 0 → 0.062 at w 16 log/px) and the FWHM tracks the "
      "penumbra once w ≥ 4 px (k = 9: 5.01 px at w 4, 15.08 px at w 16); the kernel floor for a sharp step is 2 / 3 / 3.5 px "
      "for k = 3 / 7 / 9.", files, [SYN])
rows = [[w] + [f"{[b for b in blur[k] if b['w'] == w][0]['peak']:.3f} / {[b for b in blur[k] if b['w'] == w][0]['fwhm']:.2f}" for k in K]
        for w in (0, 2, 4, 8, 16)]
files = table("A1_sobel_peak_fwhm_table", ["w (px)", "k = 3 peak / FWHM", "k = 7 peak / FWHM", "k = 9 peak / FWHM"], rows,
              "Blurred step (height 1): peak |v| (log/px) / FWHM (px)", ["Source: sobel-base 18a5fdd, synth.json blur."])
P.add("table", "A1_sobel_peak_fwhm_table", "The numbers behind A1: peak / FWHM per k and penumbra w.", files, [SYN])

# ------------------------------------------------ A2 anisotropy
an = syn["aniso"]
rows = []
rep_aniso = {(3, 22.5): 1.075, (3, 45.0): 1.061, (7, 22.5): 1.028, (7, 45.0): 1.021, (9, 22.5): 1.021, (9, 45.0): 1.016}
for k in K:
    for ang in (0.0, 22.5, 45.0):
        r = [x for x in an if x["k"] == k and x["angle"] == ang][0]
        rows.append([k, f"{ang:g}°", f"{r['ramp_mean_vmag_over_s']:.4f}", f"{r['step_w0_peak_ratio_to_0deg']:.3f}",
                     f"{r['step_w2_peak_ratio_to_0deg']:.3f}", f"{r['step_w4_peak_ratio_to_0deg']:.3f}"])
        if (k, ang) in rep_aniso:
            P.check(f"A anisotropy k{k} {ang}° sharp step", rep_aniso[(k, ang)], r["step_w0_peak_ratio_to_0deg"], 0.0006)
        for w in (2, 4):
            lim = 0.03 if k == 3 else 0.01
            v = r[f"step_w{w}_peak_ratio_to_0deg"]
            if abs(v - 1) > lim + 1e-9:
                P.mismatches.append(f"A anisotropy k{k} {ang}° w{w}: entry says within {lim * 100:.0f} %, stored {v:.4f}")
files = table("A2_sobel_anisotropy", ["k", "edge angle", "ramp |v|/s", "sharp step (w 0)", "w 2", "w 4"], rows,
              "Anisotropy: step peak |v| relative to the 0° edge (ramp: |v| / s)",
              ["Source: sobel-base 18a5fdd, synth.json aniso.",
               "Sharp step 22.5° / 45°: k = 3 1.075 / 1.061, k = 7 1.028 / 1.021, k = 9 1.021 / 1.016; w 2–4 within 1 % (k 7, 9) and 3 % (k 3)."])
P.add("table", "A2_sobel_anisotropy",
      "Anisotropy: the ramp reads 1.0000 at every angle; a sharp step peaks 7.5 / 6.1 % high at 22.5° / 45° for k = 3 but "
      "only 2.1 / 1.6 % for k = 9; blurred steps (w 2–4) are within 1 % for k = 7 and 9.", files, [SYN])

# ------------------------------------------------ A3 |v| panels (k = 9 caches)
STEMS = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_084"]
imgs, vm = {}, {}
for s in STEMS:
    npz = EP / "sobel_base" / "k9" / f"{s}.npz"
    P.src(npz, C, build["images"][s]["npz_sha256"]["9"])
    vm[s] = np.load(npz)["vmag"]
    tif = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3" / s / "images" / f"{s}.tif"
    P.src(tif, "canonical image (pipeline_study README)")
    bgr = cv2.imread(str(tif), cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64)  # explicit BGR -> RGB
    rgb = np.clip(rgb / np.percentile(rgb, 99.5), 0, 1) ** (1 / 2.2)  # display only
    imgs[s] = rgb
    assert rgb.shape[:2] == vm[s].shape


def draw_a3(mode, base):
    fig, ax = new_fig(mode, 2, 3)
    for j, s in enumerate(STEMS):
        ax[0, j].imshow(imgs[s])
        vmax = pan[s]["vmax"]
        im = ax[1, j].imshow(vm[s], cmap="magma", vmin=0, vmax=vmax)
        ax[0, j].set_title(s.replace("taiwei_cui_", ""))
        ax[1, j].set_title(f"|v|, k = 9 (0 to {vmax:.2f} log/px; median {pan[s]['median_vmag']['9']:.3f})", fontsize=base * 0.8, fontweight="normal")
        for a in (ax[0, j], ax[1, j]):
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax[1, j], fraction=0.04, pad=0.01)
        cb.ax.tick_params(labelsize=base * 0.7)
    fig.suptitle("Continuous Sobel base |v| (k = 9): shadows, texture and material edges all respond")
    note(fig, "Source: sobel-base 18a5fdd, sobel_base/k9/<stem>.npz vmag; colour limit = stored panel vmax. Image display-scaled.", base)
    return fig


files = figure("A3_sobel_vmag_panels_070_075_084", draw_a3)
P.add("figure", "A3_sobel_vmag_panels_070_075_084",
      "|v| at k = 9 for 070, 075 and 084 beside the image (colour limit = the stored panel vmax: 0.65 / 1.12 / 0.87 log/px; "
      "median |v| 0.035 / 0.066 / 0.044). Above the median, cosθ is near 1 almost everywhere, so magnitude alone does not "
      "separate shadows from material.", files,
      [str(EP / "sobel_base" / "k9" / f"{s}.npz") for s in STEMS] + [str(IE / "sobel_base" / "panels" / "panels.json")])
P.write()
