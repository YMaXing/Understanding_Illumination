"""Figure 7: acharya_mrudula_039 (val): input, then R and L for configuration 3 and for soft step + confidence, with each
arm's failing material pairs marked (eligible material pairs failing at tau* 0.30 under that arm).

Read-only. Inputs (each hash-checked, see figimg_common.py):
  - <Project>/pipeline_study/eval/stage6/results.json and rows.json (validation results entry 87f7ae3, DECISIONS.md
    @ d05f4ac): runs cfg3.batch20k (configuration 3) and final.d_long (soft step + confidence, the run validation
    scored); per-pair el0.30 / fail0.30; per-image S used as a self-check (ER_i, ER_m recounted from the rows);
  - the two solves the evaluation scored, via the sidecar manifest eval_manifests/stage6.csv @ 7efc2a0 (run -> real file,
    SHA-256): configuration 3 batch_cfg3/acharya_mrudula_039 (20k), soft step + confidence
    runs/d_soft_conf.g_none.r_frozen/acharya_mrudula_039 (20k);
  - pair geometry: metrics/annotations/acharya_mrudula_039.json @ annotations-v1.1 (git object), matched by pair id;
  - canonical image, against image_sha256 in the same annotation.
A panel whose solve fails its check is skipped (listed in the sources json).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig07_acharya_mrudula_039.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSTEM = "fig07_acharya_mrudula_039"
STEM = "acharya_mrudula_039"
EV = C.PS / "eval" / "stage6"
ARMS = [("configuration 3", "cfg3.batch20k"), ("soft step + confidence", "final.d_long")]
TAU = "0.30"


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "val"
    res = json.loads(S.verify_decisions(EV / "results.json", "0cbee1117ae97fe52dc5", "87f7ae3 (validation, val look 1)").read_text())
    rows = json.loads(S.verify_decisions(EV / "rows.json", "ad5f1244ab888099d93d", "87f7ae3 (validation, val look 1)").read_text())
    ann = C.annotation(STEM)
    geo = {p["id"]: p for p in ann["pairs"]}
    img = S.verify_image(STEM, C.image_candidates(STEM))
    rgb = C.read_rgb(img)
    H, W = rgb.shape[:2]

    fails, counts, sols = {}, {}, {}
    for name, run in ARMS:
        rr = rows[run][STEM]
        el = {k: [p for p in rr if p["kind"] == k and p[f"el{TAU}"]] for k in "im"}
        er = {k: sum(p[f"fail{TAU}"] for p in el[k]) / len(el[k]) for k in "im"}
        s_img = 100 * (er["i"] + er["m"]) / 2
        stored = res["per_image_S"][STEM]["S"][run]
        assert abs(s_img - stored) < 1e-9, (run, s_img, stored)  # self-check: rows reproduce the stored per-image S
        fails[name] = [p["id"] for p in el["m"] if p[f"fail{TAU}"]]
        for pid in fails[name]:
            assert geo[pid]["type"] == "m", pid
        counts[name] = dict(material_eligible=len(el["m"]), material_failing=len(fails[name]), shadow_eligible=len(el["i"]),
                            shadow_failing=sum(p[f"fail{TAU}"] for p in el["i"]), per_image_S=stored)
        chk = res["checks"][run][STEM]
        p = S.verify_solve("stage6", run, STEM)
        if p is None:
            S.skipped.append(dict(panel=f"R and L, {name}", reason="solve has no matching SHA-256 in the sidecar manifest"))
            continue
        oj = json.loads((p.parent / f"{STEM}_optimum.json").read_text())
        assert oj["it"] == chk["it"], (run, oj["it"], chk["it"])
        counts[name]["iterations"] = chk["it"]
        sols[name] = C.load_solve(p)
        assert sols[name][0].shape[:2] == (H, W)
    pR, pL = C.pooled_divisors(list(sols.values()))
    inp = C.show_input(rgb)

    panels = [("input", inp, None)]
    for name, _ in ARMS:
        if name in sols:
            R, L = sols[name]
            panels += [(f"R", C.tone(R, pR), name), (f"L", C.tone(L, pL), name)]
    n = len(panels)
    cw, gap, top, bot, left = 1.36, 0.05, 0.62, 0.05, 0.05
    ch = cw * H / W
    fw, fh = left * 2 + n * cw + (n - 1) * gap + 0.06 * (n > 3), top + ch + bot
    fig = plt.figure(figsize=(fw, fh))
    xs, x = [], left
    for i, (lab, im, name) in enumerate(panels):
        if i in (1, 3):
            x += 0.06 if i == 3 else 0.0
        ax = fig.add_axes([x / fw, bot / fh, cw / fw, ch / fh])
        x += cw + gap
        ax.imshow(im, interpolation="lanczos")
        C.clean(ax)
        if name is None:
            ax.set_title("input\n", fontsize=7)
            continue
        C.arm_rule(ax, name)
        c = counts[name]
        ax.set_title(f"{lab}, {name}\n{c['material_failing']} of {c['material_eligible']} material pairs fail", fontsize=6.5)
        for pid in fails[name]:
            g = geo[pid]
            C.draw_pair(ax, C.end(g["A"]), C.end(g["B"]), lw=0.7, halo=1.2)
        ax.set_xlim(-0.5, W - 0.5), ax.set_ylim(H - 0.5, -0.5)
    out = FS.save(fig, FIGSTEM)
    S.write(dict(split_check=f"{STEM}: val in split100.json @ annotations-v1.1", counts=counts,
                 failing_material_pairs=fails, display=dict(p_R=pR, p_L=pL, note="R and L divisors pooled over the two arms shown (val_page.py mapping)")))
    for k, v in counts.items():
        print(k, v)
    print(f"p_R {pR:.6g}  p_L {pL:.6g}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
