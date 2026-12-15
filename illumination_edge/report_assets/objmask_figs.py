"""Object masks: crop sheets and log L profile plots for the four criterion objects (owner 2026-12-15; read-only on the
existing solves; val only; any numpy + scipy + cv2 + matplotlib env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

a. One crop sheet per object (the SAM 3 mask's bounding box plus 40 px). Rows: stored, split (t 0.5, shift 0), mat
   (material edge), pin0.5, lit2, lit6 (whichever exist). Columns: input, R, L, smoothness weight w.
   - input: linear / its own 99.5th percentile; R: exp(log R) / D, one divisor D per image shared by every R panel
     (99.5th percentile of exp(log R) over the image's valid pixels, pooled over all the rows' solves); L: exp(log L - lit),
     lit = the image's lit level (median mean-channel log L over the brighter Otsu class of valid pixels, stored solve), one
     divisor per image shared by every L panel. All three clipped to [0, 1], gamma 1/2.2. w: grey on a fixed 0-1 scale.
   - Overlays on every panel: the SAM 3 mask outline, lit-side segments green, shadow-side red (objmask_segments); the
     boundaries of the row's regions still shared with the surroundings (>= 50 valid pixels outside the mask) in yellow
     (stored regions for the stored row; the t 0.5, shift 0 split for every other row).
b. One profile plot per object: mean log L against signed distance from the outline (-12 ... +12 px, negative inside), a
   line per variant, panels for lit-side and shadow-side segments, the +-2 and +-6 px bands shaded
   (OUT/objmask/outline/profiles.json, objmask_profiles.py).
Writes OUT/objmask/outline/figs/<stem>_<object>_sheet.png and <stem>_<object>_profile.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_segments as SG  # noqa: E402
import objmask_profiles as PR  # noqa: E402

ROWS = ["stored", "split", "mat", "pin0.5", "lit2", "lit6"]
ROW_NAME = {"stored": "stored", "split": "split alone (t 0.5, shift 0)", "mat": "material edge (= pin 1.0)", "pin0.5": "pin 0.5",
            "lit2": "lit-side off, +-2 px", "lit6": "lit-side off, +-6 px"}
MARGIN = 40
OM = MT.OUT / "objmask"


def lit_level(lL, valid):
    mL = lL.mean(-1)
    t = SG.otsu(mL[valid])
    return float(np.median(mL[valid & (mL >= t)]))


def crack_all(lab):
    b = np.zeros(lab.shape, bool)
    d = lab[:-1] != lab[1:]
    b[:-1] |= d
    b[1:] |= d
    d = lab[:, :-1] != lab[:, 1:]
    b[:, :-1] |= d
    b[:, 1:] |= d
    return b


def shared_boundaries(regions, m, valid):
    sh = np.zeros(m.shape, bool)
    for g in np.unique(regions[m & valid]):
        rm = regions == g
        if int((rm & ~m & valid).sum()) >= MT.GLOSS_MIN_OVERLAP_PX:
            sh |= rm
    lab = np.where(sh, regions, -1)
    return crack_all(lab) & sh


def paint(rgb, ol, shadow, shb):
    o = rgb.copy()
    o[shb] = (1.0, 1.0, 0.0)
    o[ol & ~shadow] = (0.0, 1.0, 0.0)
    o[ol & shadow] = (1.0, 0.0, 0.0)
    return o


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = OM / "outline" / "figs"
    od.mkdir(parents=True, exist_ok=True)
    prof = json.loads((OM / "outline" / "profiles.json").read_text())
    for stem, obj in PR.OBJS:
        MT.split_guard(stem)
        m, valid, C, k = PR.object_setup(stem, obj)
        dirs = PR.variant_dirs(stem)
        rows = [r for r in ROWS if r in dirs]
        sols = {r: np.load(dirs[r] / f"{stem}_optimum.npz") for r in rows}
        D = float(np.percentile(np.concatenate([np.exp(sols[r]["log_R"].astype(np.float64))[valid].ravel() for r in rows]), 99.5))
        lit = lit_level(sols["stored"]["log_L"].astype(np.float64), valid)
        lin = MT.load_linear(stem)
        inp = np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        regs = {"stored": b["group_ids"].astype(np.int64),
                "split": np.load(OM / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64)}
        wmaps = {"stored": b["w"].astype(np.float64)}
        for r in rows:
            if r == "split":
                wmaps[r] = wmaps["stored"]
            elif r in ("mat", "pin0.5"):
                wmaps[r] = np.load(OM / "outline" / "work" / f"{stem}_{r}.npz")["w"].astype(np.float64)
            elif r.startswith("lit"):
                wmaps[r] = np.load(OM / "outline_lit" / "work" / f"{stem}_{r}.npz")["w"].astype(np.float64)
        rr, cc = np.nonzero(m)
        r0, r1 = max(0, rr.min() - MARGIN), min(m.shape[0], rr.max() + MARGIN + 1)
        c0, c1 = max(0, cc.min() - MARGIN), min(m.shape[1], cc.max() + MARGIN + 1)
        crop = (slice(r0, r1), slice(c0, c1))
        ol, shadow = C["ol"], C["shadow"]
        fig, axes = plt.subplots(len(rows), 4, figsize=(4 * 3.2 * (c1 - c0) / max(r1 - r0, c1 - c0) + 1.5, len(rows) * 3.2 * (r1 - r0) / max(r1 - r0, c1 - c0) + 1.6),
                                 squeeze=False)
        for i, r in enumerate(rows):
            shb = shared_boundaries(regs["stored" if r == "stored" else "split"], m, valid)
            R = np.clip(np.exp(sols[r]["log_R"].astype(np.float64)) / D, 0, 1) ** (1 / 2.2)
            Ld = np.clip(np.exp(sols[r]["log_L"].astype(np.float64) - lit), 0, 1) ** (1 / 2.2)
            Wd = np.repeat(np.clip(wmaps[r], 0, 1)[..., None], 3, -1)
            for j, (img, ttl) in enumerate(((inp, "input"), (R, "R"), (Ld, "L"), (Wd, "w"))):
                ax = axes[i, j]
                ax.imshow(paint(img, ol, shadow, shb)[crop], interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if i == 0:
                    ax.set_title(ttl, fontsize=9)
                if j == 0:
                    ax.set_ylabel(ROW_NAME[r], fontsize=8)
        fig.suptitle(f"{stem} {obj} (SAM 3 instance {k})\ninput / its own p99.5;  R / D, D = {D:.0f} (p99.5 of R pooled over the rows; one divisor per image)\n"
                     f"L / exp(lit), lit = {lit:.2f} (lit level of the stored solve; one divisor per image);  all clipped to [0, 1], gamma 1/2.2;  w grey, fixed 0-1\n"
                     "overlays: mask outline lit-side green, shadow-side red; boundaries of regions still shared with the surroundings yellow",
                     fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.savefig(od / f"{stem}_{obj}_sheet.png", dpi=150)
        plt.close(fig)
        # profile plot
        e = prof[f"{stem}/{obj}"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, seg in zip(axes, ("lit", "shadow")):
            ax.axvspan(-6, 6, color="0.92")
            ax.axvspan(-2, 2, color="0.82")
            ax.axvline(0, color="0.4", lw=0.8)
            for v in [x for x in ROWS if x in e["variants"]]:
                P = e["variants"][v]["profile"][seg]
                xs = [d for d in PR.BINS if P[str(d)] is not None]
                ax.plot(xs, [P[str(d)] for d in xs], marker=".", ms=3, lw=1.2, label=ROW_NAME[v])
            ax.set_title(f"{seg}-side segments", fontsize=9)
            ax.set_xlabel("signed distance from the outline (px; negative inside the mask)", fontsize=8)
            ax.set_xlim(-12.5, 12.5)
        axes[0].set_ylabel("mean log L (mean channel)", fontsize=8)
        axes[1].legend(fontsize=7, loc="best")
        fig.suptitle(f"{stem} {obj}: log L across the SAM 3 outline (shadow-side share {e['share_shadow']:.2f}); bands +-2 (dark) and +-6 px (light)", fontsize=9)
        fig.tight_layout()
        fig.savefig(od / f"{stem}_{obj}_profile.png", dpi=150)
        plt.close(fig)
        print("wrote", stem, obj, rows)


if __name__ == "__main__":
    main()
