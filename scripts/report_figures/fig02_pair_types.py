"""Figure 2: one example per scored pair type (shadow, material, long-range), as crops of the input with the pair marked.

Selection rules (stated in advance):
- Shadow and material (unchanged from 6384b94): on the val image acharya_mrudula_039, in annotation order
  (metrics/annotations/acharya_mrudula_039.json @ annotations-v1.1), the first pair of each type that is eligible at
  tau* 0.30 (configuration 3's rows in eval/stage6/rows.json; kinds i = shadow, m = material) and whose two patch squares
  fit inside a 160 x 160 px crop with an 8 px margin (span of both squares <= 144 px on each axis).
- Long-range (owner's rule, 2026-12-15, verbatim): "Among eligible long-range pairs on non-glossy training images whose
  patch-to-patch distance is at or above the median, take the pair with the lowest mean within-patch standard deviation
  of log I." Example chosen for legibility. Definitions used here:
    long-range      = kind d_R (type d, material "same": the grader's kind_of, metrics/core/pair_metrics.py @ 65f8c5c);
    eligible        = el0.30 true in configuration 3's train rows (run a_cfg3.snapshot20k) of eval/stage1_rerank60/rows.json
                      (the weight re-rank, 60 train images); eval/losscheck60/rows.json (same run) is checked to give the
                      identical eligible set;
    non-glossy train = split "train" and glossy_pool false in metrics/splits/split100.json @ annotations-v1.1 (47 images);
    distance        = Euclidean distance between the two patch centres (x, y), in px (the grader's pair length);
    median          = np.median of that distance over the whole eligible non-glossy-train long-range set;
    within-patch std = for each end, the grader's patch (square of (2r + 1)^2 px centred on the end, r = the annotated
                      half-size of that end; valid pixels only: every channel > 0 DN and < 65000 DN, inside the image;
                      metrics/core/patches.py, io.py, config.yaml @ 65f8c5c), the population standard deviation (ddof 0)
                      of log I = log(max(I, 1)) (the grader's log_i hook; I the linear uint16 input) per channel; the mean
                      over the 3 channels and then over the two ends (each end weighted equally);
    ties            = broken by (stem, pair id) ascending.
  The long-range crop is square, of side max(160, span + 2 x 8) px (span = the larger axis extent of both squares),
  centred on the pair's midpoint and moved inside the image if needed; it is shown at the same panel size as the others,
  so its scale is smaller (stated on the panel).
No arm output is shown. Every crop is centred on its pair's midpoint and clamped inside the image.

Read-only. Inputs (each hash-checked, see figimg_common.py): eval/stage6/rows.json (SHA-256 prefix in DECISIONS.md
@ d05f4ac, validation entry 87f7ae3; eligibility only); eval/stage1_rerank60/rows.json (prefix in DECISIONS.md @ d05f4ac,
entry febbf31) and eval/losscheck60/rows.json (entry 6c0b387); the annotations and the split (git objects at the tag);
each canonical image read (codebase/image_data/val_set/<stem>.tif, the grader's dataset folder) against its annotation's
image_sha256.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig02_pair_types.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSTEM = "fig02_pair_types"
STEM = "acharya_mrudula_039"
CROP, MARGIN = 160, 8
LR_RUN = "a_cfg3.snapshot20k"
EPS_DN, SAT_DN = 0, 65000          # metrics/config.yaml @ 65f8c5c, validity
TYPES = [("i", "shadow pair", "one surface, lit and shadowed:\nR should match"),
         ("m", "material pair", "two materials, same light:\nL should match"),
         ("d_R", "long-range pair", "same material, far apart:\nR should match")]
TYPES_D = dict((k, d) for k, _, d in TYPES)
FX = [pe.withStroke(linewidth=1.5, foreground="black")]


def dataset_image(stem):
    return [PP.legacy("codebase") / "image_data" / "val_set" / f"{stem}.tif"]


def span_of(p):
    r = max(p["A"]["r"], p["B"]["r"])
    xs, ys = (p["A"]["x"], p["B"]["x"]), (p["A"]["y"], p["B"]["y"])
    return max(xs) - min(xs) + 2 * r + 1, max(ys) - min(ys) + 2 * r + 1


def crop_at(p, side, H, W):
    cx, cy = (p["A"]["x"] + p["B"]["x"]) / 2, (p["A"]["y"] + p["B"]["y"]) / 2
    x0 = int(min(max(round(cx - side / 2), 0), W - side))
    y0 = int(min(max(round(cy - side / 2), 0), H - side))
    return x0, y0


def patch_logstd(rgb, end):
    """Grader patch of one end: per-channel population std of log(max(I, 1)) over its valid pixels; and the valid share."""
    H, W = rgb.shape[:2]
    x, y, r = int(end["x"]), int(end["y"]), int(end["r"])
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    rr, cc = (y + dy).ravel(), (x + dx).ravel()
    inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    rr, cc = rr[inb], cc[inb]
    v = rgb[rr, cc]
    ok = np.all(v > EPS_DN, axis=-1) & np.all(v < SAT_DN, axis=-1)
    v = v[ok]
    return np.log(np.maximum(v, 1.0)).std(axis=0, ddof=0), len(v) / (2 * r + 1) ** 2


def eligible_long_range(rows, split):
    out = []
    for s in sorted(rows):
        if split[s]["split"] != "train" or split[s]["glossy_pool"]:
            continue
        ann = {p["id"]: p for p in C.annotation(s)["pairs"]}
        for q in rows[s]:
            if q["kind"] != "d_R" or not q["el0.30"]:
                continue
            p = ann[q["id"]]
            assert p["type"] == "d" and p["material"] == "same" and p["illumination"] in ("same", "different"), (s, p["id"])
            out.append((s, p["id"], math.hypot(p["A"]["x"] - p["B"]["x"], p["A"]["y"] - p["B"]["y"])))
    return out


def pick_long_range(S):
    split = {r["stem"]: r for r in json.loads(C.git_show(f"{C.ANN_TAG}:metrics/splits/split100.json"))["images"]}
    rr = json.loads(S.verify_decisions(C.PS / "eval" / "stage1_rerank60" / "rows.json", "b8c726ef5bd7e31b46d8",
                                       "febbf31 (weight re-rank, 60 train images)").read_text())[LR_RUN]
    lc = json.loads(S.verify_decisions(C.PS / "eval" / "losscheck60" / "rows.json", "23ee889e5be2e4b5441c",
                                       "6c0b387 (loss-term check, 60 train images)").read_text())[LR_RUN]
    assert len(rr) == 60 and all(C.split_of(s) == "train" for s in rr), "rows must hold the 60 train images"
    cand = eligible_long_range(rr, split)
    assert sorted(cand) == sorted(eligible_long_range(lc, split)), "losscheck60 gives a different eligible set"
    stems = sorted({s for s, _, _ in cand})
    med = float(np.median([d for _, _, d in cand]))
    top = [c for c in cand if c[2] >= med]
    ranked, imgs = [], {}
    for s, pid, d in top:
        if s not in imgs:
            imgs = {s: C.read_rgb(S.verify_image(s, dataset_image(s)))}   # one image held at a time (stems are sorted)
        rgb = imgs[s]
        p = {q["id"]: q for q in C.annotation(s)["pairs"]}[pid]
        (sa, fa), (sb, fb) = patch_logstd(rgb, p["A"]), patch_logstd(rgb, p["B"])
        assert fa >= 0.70 and fb >= 0.70, (s, pid, fa, fb)   # eligible pairs have valid patches
        ranked.append(dict(stem=s, id=pid, distance=d, std=float((sa.mean() + sb.mean()) / 2),
                           std_A=sa.tolist(), std_B=sb.tolist(), valid_A=fa, valid_B=fb))
    ranked.sort(key=lambda t: (t["std"], t["stem"], t["id"]))
    stats = dict(run=f"eval/stage1_rerank60:{LR_RUN} (identical eligible set in eval/losscheck60:{LR_RUN})",
                 n_nonglossy_train_images=sum(1 for s in split.values() if s["split"] == "train" and not s["glossy_pool"]),
                 n_images_with_eligible_long_range=len(stems), n_eligible=len(cand), median_distance=med,
                 n_at_or_above_median=len(top), ranking_top10=ranked[:10])
    return ranked[0], stats


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "val"
    rows = json.loads(S.verify_decisions(C.PS / "eval" / "stage6" / "rows.json", "ad5f1244ab888099d93d", "87f7ae3 (validation, val look 1)").read_text())
    el = {p["id"]: p for p in rows["cfg3.batch20k"][STEM]}
    ann = C.annotation(STEM)
    rgb = C.read_rgb(S.verify_image(STEM, C.image_candidates(STEM)))
    H, W = rgb.shape[:2]
    disp039 = C.show_input(rgb)

    picks = []
    for kind, label, _ in TYPES[:2]:
        for p in ann["pairs"]:
            q = el.get(p["id"])
            if q is None or q["kind"] != kind or not q["el0.30"]:
                continue
            sx, sy = span_of(p)
            if max(sx, sy) <= CROP - 2 * MARGIN:
                x0, y0 = crop_at(p, CROP, H, W)
                extra = {k: p[k] for k in ("lit_end", "material", "illumination") if k in p}
                picks.append(dict(kind=kind, label=label, stem=STEM, split="val", id=p["id"], A=p["A"], B=p["B"], x0=x0, y0=y0,
                                  side=CROP, span=[sx, sy], extra=extra, disp=disp039))
                break
        else:
            S.skipped.append(dict(panel=label, reason="no eligible pair of this type fits the crop on this image"))

    lr, lr_stats = pick_long_range(S)
    s = lr["stem"]
    assert C.split_of(s) == "train"
    rgb = C.read_rgb(S.verify_image(s, dataset_image(s)))
    H, W = rgb.shape[:2]
    p = {q["id"]: q for q in C.annotation(s)["pairs"]}[lr["id"]]
    sx, sy = span_of(p)
    side = max(CROP, max(sx, sy) + 2 * MARGIN)
    assert side <= min(H, W)
    x0, y0 = crop_at(p, side, H, W)
    picks.append(dict(kind="d_R", label="long-range pair", stem=s, split="train", id=p["id"], A=p["A"], B=p["B"], x0=x0, y0=y0,
                      side=side, span=[sx, sy], extra={k: p[k] for k in ("material", "illumination")}, disp=C.show_input(rgb),
                      distance=lr["distance"], std=lr["std"]))

    n = len(picks)
    cw, gap, top, left, bot = 1.55, 0.12, 0.42, 0.05, 0.30
    fh = top + cw + bot
    fw = left * 2 + n * cw + (n - 1) * gap
    fig = plt.figure(figsize=(fw, fh))
    for j, pk in enumerate(picks):
        ax = fig.add_axes([(left + j * (cw + gap)) / fw, bot / fh, cw / fw, cw / fh])
        x0, y0, sd = pk["x0"], pk["y0"], pk["side"]
        ax.imshow(pk["disp"][y0:y0 + sd, x0:x0 + sd], interpolation="lanczos", extent=(x0 - 0.5, x0 + sd - 0.5, y0 + sd - 0.5, y0 - 0.5))
        C.draw_pair(ax, C.end(pk["A"]), C.end(pk["B"]), lw=0.9, halo=1.4)
        if pk["kind"] == "i" and "lit_end" in pk["extra"]:
            e = pk["extra"]["lit_end"]
            ax.annotate("lit end", (pk[e]["x"] + pk[e]["r"] + 1, pk[e]["y"]), xytext=(4, -3), textcoords="offset points", ha="left", va="top",
                        fontsize=6, color="white", path_effects=FX)
        ax.set_xlim(x0 - 0.5, x0 + sd - 0.5), ax.set_ylim(y0 + sd - 0.5, y0 - 0.5)
        C.clean(ax)
        ax.set_title(f"{pk['label']}\n{TYPES_D[pk['kind']]}", fontsize=6.6)
        sub = f"{pk['split']} image {pk['stem']}\ncrop {sd} × {sd} px"
        if sd != CROP:
            sub += f" (scale × {CROP / sd:.2f})"
        ax.text(0.5, -0.03, sub, transform=ax.transAxes, ha="center", va="top", fontsize=5.6, linespacing=1.3)
    out = FS.save(fig, FIGSTEM)
    S.write(dict(split_check=f"{STEM}: val; {s}: train (glossy_pool false) in split100.json @ annotations-v1.1; "
                             "every image read for the long-range rule is a train image",
                 rule=dict(shadow_material=f"val image {STEM}: first pair of each kind (annotation order) eligible at tau* 0.30 in configuration 3's "
                                           f"stage6 rows whose patch squares span <= {CROP - 2 * MARGIN} px; {CROP} px crop centred on the midpoint, clamped",
                           long_range="owner's rule (2026-12-15): among eligible long-range (d_R) pairs on non-glossy train images with patch-centre "
                                      "distance >= the median of that set, the lowest mean within-patch std of log I (per-channel population std of "
                                      "log(max(I,1)) over the grader patch's valid pixels, mean over 3 channels, then over the 2 ends); ties by "
                                      "(stem, pair id); crop side max(160, span + 16) px, centred, clamped. Example chosen for legibility."),
                 long_range_selection=lr_stats,
                 picks=[{k: v for k, v in pk.items() if k != "disp"} for pk in picks],
                 display="input: linear / own 99.5th percentile (whole image), clipped, gamma 1/2.2 (val_page.py @ 4b68b92)"))
    for pk in picks:
        print(pk["label"], pk["stem"], pk["id"], "A", pk["A"], "B", pk["B"], "crop", pk["x0"], pk["y0"], pk["side"], "span", pk["span"], pk["extra"])
    print("long-range:", {k: v for k, v in lr_stats.items() if k != "ranking_top10"})
    print("picked:", lr["stem"], lr["id"], "distance", repr(lr["distance"]), "std", repr(lr["std"]))
    print("runner-up:", lr_stats["ranking_top10"][1]["stem"], lr_stats["ranking_top10"][1]["id"], repr(lr_stats["ranking_top10"][1]["std"]))
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
