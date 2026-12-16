"""Object masks: crops of the visaria_keval_069 shadow pairs lost under combo arm a (owner 2026-12-15; read-only; val only;
any numpy + cv2 + matplotlib env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Pairs: the shadow (i) pairs eligible in both solves that pass in the split alone (t 0.5, shift 0; arm a's base on this image's
regions) and fail under arm a (OUT/work/grades_objmask.json, grades_objmask_combo_full.json). One row per pair: input, R and L
of the stored configuration 3 solve, R and L of arm a. Crop: 3x the A-B distance (at least 90 px) around the pair's midpoint;
A and B patches drawn (A cyan, B magenta), the rigid-object mask outline yellow. Display: input / its own p99.5; R / D with one
D for the image (p99.5 of R pooled over both solves); L / exp(lit), lit = the stored solve's lit level; clipped [0, 1],
gamma 1/2.2. Each row's label gives the pair id, E stored -> arm a and the stored and arm-a calls.
Writes OUT/objmask/combo_full/figs/visaria_keval_069_lost_shadow_pairs.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_figs as FG  # noqa: E402
import objmask_jobs as OJ  # noqa: E402
from objmask_check import crack  # noqa: E402

STEM = "visaria_keval_069"
RIGID = {"car", "truck", "van", "trash can", "fire hydrant", "bench"}


def main():
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MT.split_guard(STEM)
    OM = MT.OUT / "objmask"
    gs = json.loads((MT.OUT / "work" / "grades_objmask.json").read_text())["grades"][STEM]
    ga = json.loads((MT.OUT / "work" / "grades_objmask_combo_full.json").read_text())["grades"][STEM]["matoff"]["pairs"]
    split, stored = gs["t0.5_s+0"]["pairs"], gs["stored_cfg3"]["pairs"]
    geo = {p["pair_id"]: p for p in MT.pairs(STEM)}
    lost = [t for t, p in split.items() if p["kind"] == "i" and p["eligible"] and p["passed"] and ga[t]["eligible"] and not ga[t]["passed"]]
    z = np.load(OM / "masks" / "sam3" / f"{STEM}.npz")
    inst = OJ.instance_map(z["masks"], z["scores"], 0.5, 0, set())
    rig = [int(k) for k in np.unique(inst) if k >= 0 and str(z["labels"][k]) in RIGID]
    ol = crack(np.isin(inst, rig))
    b = np.load(MT.bundle_dir("cfg3", STEM) / f"{STEM}.npz")
    valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
    st = np.load(MT.stored_run("cfg3", STEM) / f"{STEM}_optimum.npz")
    aa = np.load(OM / "combo_full" / "solves" / "matoff" / STEM / f"{STEM}_optimum.npz")
    D = float(np.percentile(np.concatenate([np.exp(x["log_R"].astype(np.float64))[valid].ravel() for x in (st, aa)]), 99.5))
    lit = FG.lit_level(st["log_L"].astype(np.float64), valid)
    lin = MT.load_linear(STEM)
    panels = dict(input=np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2),
                  R_stored=np.clip(np.exp(st["log_R"].astype(np.float64)) / D, 0, 1) ** (1 / 2.2),
                  L_stored=np.clip(np.exp(st["log_L"].astype(np.float64) - lit), 0, 1) ** (1 / 2.2),
                  R_arm_a=np.clip(np.exp(aa["log_R"].astype(np.float64)) / D, 0, 1) ** (1 / 2.2),
                  L_arm_a=np.clip(np.exp(aa["log_L"].astype(np.float64) - lit), 0, 1) ** (1 / 2.2))
    H, W = ol.shape
    fig, axes = plt.subplots(len(lost), 5, figsize=(13, 2.7 * len(lost) + 1.2), squeeze=False)
    for i, t in enumerate(lost):
        g = geo[t]
        ax_, ay_, bx_, by_ = (int(float(g[k])) for k in ("A_x", "A_y", "B_x", "B_y"))
        ra, rb = int(g["A_r"]), int(g["B_r"])
        half = max(45, int(1.5 * np.hypot(ax_ - bx_, ay_ - by_)))
        cy, cx = (ay_ + by_) // 2, (ax_ + bx_) // 2
        r0, r1, c0, c1 = max(0, cy - half), min(H, cy + half), max(0, cx - half), min(W, cx + half)
        for j, (nm, im) in enumerate(panels.items()):
            o = (im.copy() * 255).astype(np.uint8)
            o[ol] = (255, 255, 0)
            cv2.rectangle(o, (ax_ - ra, ay_ - ra), (ax_ + ra, ay_ + ra), (0, 255, 255), 1)
            cv2.rectangle(o, (bx_ - rb, by_ - rb), (bx_ + rb, by_ + rb), (255, 0, 255), 1)
            ax = axes[i, j]
            ax.imshow(o[r0:r1, c0:c1], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(nm.replace("_", " "), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{t}\nE {stored[t]['E']:.2f} -> {ga[t]['E']:.2f}\nstored {'pass' if stored[t]['passed'] else 'fail'}, arm a fail", fontsize=7)
    fig.suptitle(f"{STEM}: shadow pairs passing in the split and lost under arm a (material term off inside rigid masks)\n"
                 f"input / own p99.5; R / D, D = {D:.0f} (one per image, pooled over both solves); L / exp(lit), lit = {lit:.2f} (stored);"
                 " clipped [0, 1], gamma 1/2.2; A cyan, B magenta, rigid-mask outline yellow", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    od = OM / "combo_full" / "figs"
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(od / f"{STEM}_lost_shadow_pairs.png", dpi=140)
    print(len(lost), "pairs;", od / f"{STEM}_lost_shadow_pairs.png")


if __name__ == "__main__":
    main()
