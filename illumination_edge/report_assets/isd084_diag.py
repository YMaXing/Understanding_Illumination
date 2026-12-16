"""Report-only ISD diagnostic for taiwei_cui_084 against the other 19 val images (da3 env; OpenCV + numpy only).

    python isd084_diag.py

Val images only (the 20 of Stage 6; development data); no test image or annotation is read.

Per annotated shadow pair (annotations-v1.1, type i, its lit_end):
  - Δ = P_lit − P_dark, P = per-channel median of log(max(I, 1)) over the end's square (2r + 1)² patch, valid pixels
    only (every channel in (0, 65000) DN), the evaluator's patch statistic; gated against the evaluator's stored patch
    medians (review/val_pairs/pairs_full.json PA_I / PB_I) on every val shadow pair.
  - n̂ = the image's estimated ISD at the pair: normalise(n_A/‖n_A‖ + n_B/‖n_B‖), n_A, n_B the per-channel medians of
    the bundle ISD map (configuration 3's batch bundle, key isd) over the same patch pixels (as METRICS.md's
    ISD-residual readouts).
  - θ = angle between Δ and n̂ (degrees; 0 = the lit-minus-dark step lies along the ISD).
084's surfaces: the registered group rule of check084_groups.py (copied from prep-8n phase8n_084.py): upper rail line
(51; "the line"), lower rail band (33) and wall cast shadow (6) = the blue wall, steps (7) = the stone stairs; checked
per patch by colour (blue paint if log B − log R ≥ 0.8, the same script's rule).
Blue wall, linear values: per-channel median DN of the lit and dark patches; a numpy noise estimate (1.4826 · MAD of
horizontal neighbour differences / √2 within the patch); the image's 0.1st-percentile DN per channel (pedestal); blue
pixels at or above 64,224 / 65,000 DN. Bounce-light check: dark / lit ratios per channel (sky-only shading predicts
ratio_R ≤ ratio_G ≤ ratio_B, since skylight is bluer than sunlight), and the dark end's residual after the ISD step,
compared with the stairs and the other 19 images.
Writes <Project>/report_assets/review/isd084/ (README.md, numbers.json, pairs.csv).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ra_common import OUT, PROJECT, Part

PS = PP.root("pipeline_study")
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
DEST = OUT / "review" / "isd084"
STEM = "taiwei_cui_084"
SAT, NEAR = 65000, 64224
# ---- copied verbatim from training/tools/check084_groups.py (itself verbatim from prep-8n phase8n_084.py)
GROUPS = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
OWNER_COUNTS = {"upper rail line": 51, "lower rail band": 33, "wall cast shadow": 6, "steps": 7}


def group_of(mx, my):
    if my < 0.129 * mx + 55:
        return GROUPS[0]
    if my < 230:
        return GROUPS[1]
    if mx >= 700 and my < 360:
        return GROUPS[2]
    return GROUPS[3]
# ---- end of the copy


GREY_BR = 0.8  # check084_groups.py: grey (not blue paint) if log B − log R < 0.8
SURFACE = {"upper rail line": "the line (upper rail line)", "lower rail band": "blue wall", "wall cast shadow": "blue wall", "steps": "stone stairs"}


def patch_pix(I, x, y, r):
    H, W = I.shape[:2]
    d = np.arange(-r, r + 1)
    yy, xx = np.meshgrid(y + d, x + d, indexing="ij")
    yy, xx = yy.ravel(), xx.ravel()
    inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yy, xx = yy[inb], xx[inb]
    v = I[yy, xx]
    ok = np.all((v > 0) & (v < SAT), axis=1)
    return yy[ok], xx[ok]


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def noise_sd(I, x, y, r):
    """1.4826 · MAD of horizontal neighbour differences / √2 over the patch (per channel, DN); robust to smooth ramps."""
    H, W = I.shape[:2]
    y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
    P = I[y0:y1, x0:x1].astype(np.float64)
    d = (P[:, 1:] - P[:, :-1]).reshape(-1, 3)
    return 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0) / np.sqrt(2)


def stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return dict(n=0)
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return dict(n=int(len(v)), median=float(q[2]), q25=float(q[1]), q75=float(q[3]), iqr=float(q[3] - q[1]), p10=float(q[0]), p90=float(q[4]),
                mean=float(v.mean()))


def main():
    P = Part("isd084", "ISD diagnostic, taiwei_cui_084 against the other 19 val images")
    res = P.json(PS / "eval" / "stage6" / "results.json", "87f7ae3", "0cbee1117ae97fe52dc5")
    rows = P.json(PS / "eval" / "stage6" / "rows.json", "87f7ae3", "ad5f1244ab888099d93d")
    full = P.json(OUT / "review" / "val_pairs" / "pairs_full.json", "review_val_pairs.py (evaluator re-grade; equals rows.json)")["pairs"]["cfg3"]
    val = res["scopes"]["val"]["images"]
    assert len(val) == 20 and STEM in val
    recs, gate_max, ped = [], 0.0, {}
    for stem in val:
        ann = json.loads(subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"annotations-v1.1:metrics/annotations/{stem}.json"],
                                        check=True, capture_output=True, text=True).stdout)
        assert ann["split"] == "val", stem
        img_path = Path(json.loads((PS / "runs" / "d_soft_conf.g_none.r_frozen" / stem / f"{stem}_optimum.json").read_text())["inputs"]["image"])
        P.src(img_path, "canonical image")
        I = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        assert I.dtype == np.uint16 and (I.shape[1], I.shape[0]) == (ann["width"], ann["height"]), (stem, I.shape)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        bf = CFG3_DIR / stem / "bundle" / f"{stem}.npz"
        P.src(bf, "configuration 3 batch bundle (isd)")
        isd = np.load(bf)["isd"].astype(np.float64)
        assert isd.shape == I.shape, (stem, isd.shape)
        ped[stem] = [float(np.percentile(I[..., c], 0.1)) for c in range(3)]
        F = {r["id"]: r for r in full[stem]}
        R6 = {k: {r["id"]: r for r in rows[run][stem]} for k, run in (("cfg3", "cfg3.batch20k"), ("d", "final.d_long"), ("c", "info.c_long"))}
        for p in ann["pairs"]:
            if p["type"] != "i":
                continue
            lit = p.get("lit_end")
            assert lit in ("A", "B"), (stem, p["id"], lit)
            ends = {}
            for e in ("A", "B"):
                yy, xx = patch_pix(I, p[e]["x"], p[e]["y"], p[e]["r"])
                med = np.median(lI[yy, xx], axis=0)
                ref = np.array(F[p["id"]][f"P{e}_I"])
                gate_max = max(gate_max, float(np.abs(med - ref).max()))
                n = np.median(isd[yy, xx], axis=0)
                ends[e] = dict(P=med, n=n, dn=np.median(I[yy, xx].astype(np.float64), axis=0), npx=len(yy),
                               nsd=noise_sd(I, p[e]["x"], p[e]["y"], p[e]["r"]),
                               blue_sat=int((I[yy, xx, 2] >= SAT).sum()), blue_near=int((I[yy, xx, 2] >= NEAR).sum()),
                               blue_max=int(I[p[e]["y"] - p[e]["r"]:p[e]["y"] + p[e]["r"] + 1, p[e]["x"] - p[e]["r"]:p[e]["x"] + p[e]["r"] + 1, 2].max()),
                               n_total=(2 * p[e]["r"] + 1) ** 2)
            dark = "B" if lit == "A" else "A"
            L, D = ends[lit], ends[dark]
            nh = unit(unit(ends["A"]["n"]) + unit(ends["B"]["n"]))
            delta = L["P"] - D["P"]
            k = float(delta @ nh)
            resid_dark = D["P"] - (L["P"] - k * nh)  # the dark end minus its sky-only prediction along the ISD
            mx, my = (p["A"]["x"] + p["B"]["x"]) / 2, (p["A"]["y"] + p["B"]["y"]) / 2
            grp = group_of(mx, my) if stem == STEM else None
            el = R6["cfg3"][p["id"]]["el0.30"] if p["id"] in R6["cfg3"] else False
            recs.append(dict(image=stem, id=p["id"], group=grp, surface=SURFACE.get(grp) if grp else "other 19 val images", lit_end=lit,
                             theta=angle(delta, nh), delta=delta.tolist(), isd=nh.tolist(), step_along_isd=k, resid_dark=resid_dark.tolist(),
                             lit_blue_paint=bool(L["P"][2] - L["P"][0] >= GREY_BR), dark_blue_paint=bool(D["P"][2] - D["P"][0] >= GREY_BR),
                             lit_dn=L["dn"].tolist(), dark_dn=D["dn"].tolist(), lit_noise=L["nsd"].tolist(), dark_noise=D["nsd"].tolist(),
                             lit_valid=f"{L['npx']}/{L['n_total']}", dark_valid=f"{D['npx']}/{D['n_total']}",
                             lit_blue_sat=L["blue_sat"], lit_blue_near=L["blue_near"], lit_blue_max=L["blue_max"],
                             eligible=bool(el), **{f"fail_{k_}": (bool(R6[k_][p["id"]]["fail0.30"]) if el else None) for k_ in R6}))
    if gate_max > 1e-9:
        P.mismatches.append(f"patch medians differ from the evaluator's by up to {gate_max:.3g}")
    r084 = [r for r in recs if r["image"] == STEM]
    cnt = {g: sum(r["group"] == g for r in r084) for g in GROUPS}
    if cnt != OWNER_COUNTS:
        P.mismatches.append(f"084 group counts {cnt} vs registered {OWNER_COUNTS}")
    oth = [r for r in recs if r["image"] != STEM]

    # ---------------- tables
    def ang_row(name, R):
        s = stats([r["theta"] for r in R])
        se = stats([r["theta"] for r in R if r["eligible"]])
        return (f"| {name} | {s['n']} | {s['median']:.1f} | {s['q25']:.1f}–{s['q75']:.1f} | {s['p10']:.1f}–{s['p90']:.1f} | "
                f"{se.get('n', 0)} | {se.get('median', float('nan')):.1f} |"), dict(all=s, eligible=se)

    out = dict(gate_patch_median_max_abs_diff=gate_max, group_counts=cnt, angles={}, wall={}, bounce={}, pedestal=ped)
    T = ["| set | shadow pairs | median θ (°) | IQR (°) | 10th–90th (°) | eligible at τ 0.30 | median θ, eligible (°) |", "|---|---|---|---|---|---|---|"]
    sets = [("084: blue wall (lower rail band + wall cast shadow)", [r for r in r084 if r["surface"] == "blue wall"]),
            ("084: stone stairs (steps)", [r for r in r084 if r["surface"] == "stone stairs"]),
            ("084: the line (upper rail line)", [r for r in r084 if r["group"] == "upper rail line"]),
            ("084: all shadow pairs", r084),
            ("other 19 val images, pooled", oth)]
    for nm, R in sets:
        line, d = ang_row(nm, R)
        T.append(line)
        out["angles"][nm] = d
    for g in ("lower rail band", "wall cast shadow"):
        line, d = ang_row(f"084: {g} (part of the blue wall)", [r for r in r084 if r["group"] == g])
        T.append(line)
        out["angles"][f"084: {g}"] = d
    per_img = {s: stats([r["theta"] for r in oth if r["image"] == s])["median"] for s in val if s != STEM and any(r["image"] == s for r in oth)}
    out["angles"]["other 19, per-image medians"] = per_img
    # colour check of the surfaces
    col = ["| 084 group | pairs | lit end on blue paint | dark end on blue paint |", "|---|---|---|---|"]
    for g in GROUPS:
        R = [r for r in r084 if r["group"] == g]
        col.append(f"| {g} | {len(R)} | {sum(r['lit_blue_paint'] for r in R)} | {sum(r['dark_blue_paint'] for r in R)} |")
    # line failures
    line = [r for r in r084 if r["group"] == "upper rail line"]
    lf = {k: sum(bool(r[f"fail_{k}"]) for r in line if r["eligible"]) for k in ("cfg3", "d", "c")}
    out["line_failures"] = dict(eligible=sum(r["eligible"] for r in line), **lf)

    # ---------------- blue wall: linear values
    wall = [r for r in r084 if r["surface"] == "blue wall"]
    W = ["| | R | G | B |", "|---|---|---|---|"]
    for side in ("lit", "dark"):
        dn = np.array([r[f"{side}_dn"] for r in wall])
        nz = np.array([r[f"{side}_noise"] for r in wall])
        snr = dn / np.maximum(nz, 1e-9)
        W.append(f"| {side} side: median DN (10th–90th over pairs) | " + " | ".join(f"{np.median(dn[:, c]):.0f} ({np.percentile(dn[:, c], 10):.0f}–{np.percentile(dn[:, c], 90):.0f})" for c in range(3)) + " |")
        W.append(f"| {side} side: noise SD, DN (median) | " + " | ".join(f"{np.median(nz[:, c]):.1f}" for c in range(3)) + " |")
        W.append(f"| {side} side: median DN / noise SD | " + " | ".join(f"{np.median(snr[:, c]):.1f}" for c in range(3)) + " |")
        out["wall"][side] = dict(dn_median=np.median(dn, 0).tolist(), dn_p10=np.percentile(dn, 10, 0).tolist(), dn_p90=np.percentile(dn, 90, 0).tolist(),
                                 noise_median=np.median(nz, 0).tolist(), snr_median=np.median(snr, 0).tolist())
    W.append("| image 0.1st-percentile DN (pedestal check) | " + " | ".join(f"{v:.0f}" for v in ped[STEM]) + " |")
    sat_pairs = sum(r["lit_blue_sat"] > 0 for r in wall)
    near_pairs = sum(r["lit_blue_near"] > 0 for r in wall)
    bmax = max(r["lit_blue_max"] for r in wall)
    out["wall"]["blue_clipping"] = dict(lit_patches_with_sat=sat_pairs, lit_patches_with_near=near_pairs, max_blue_dn_lit_patch=bmax,
                                        lit_patch_blue_sat_px=sum(r["lit_blue_sat"] for r in wall))
    # whole-wall clipping: blue paint pixels (log B − log R ≥ 0.8) above the stairs region (y < 360, as the group rule's wall)
    I084 = cv2.cvtColor(cv2.imread(str(Path(json.loads((PS / "runs" / "d_soft_conf.g_none.r_frozen" / STEM / f"{STEM}_optimum.json").read_text())["inputs"]["image"])),
                                   cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    l84 = np.log(np.maximum(I084.astype(np.float64), 1.0))
    bluepx = (l84[..., 2] - l84[..., 0]) >= GREY_BR
    out["wall"]["image_blue_paint_px"] = int(bluepx.sum())
    out["wall"]["image_blue_paint_blue_sat_px"] = int((bluepx & (I084[..., 2] >= SAT)).sum())
    out["wall"]["image_blue_paint_blue_near_px"] = int((bluepx & (I084[..., 2] >= NEAR)).sum())
    out["wall"]["image_any_channel_sat_px"] = int((I084 >= SAT).any(-1).sum())

    # ---------------- bounce-light check
    def ratios(R, sub_ped=False):
        ped_ = np.array(ped[STEM]) if sub_ped else 0.0
        lit = np.array([r["lit_dn"] for r in R]) - ped_
        dk = np.array([r["dark_dn"] for r in R]) - ped_
        return dk / np.maximum(lit, 1e-9)

    B = ["| set | pairs | dark/lit R | dark/lit G | dark/lit B | pairs with ratio_R > ratio_G | dark-end residual after the ISD step, R / G / B (median, log) | red excess: res_R − mean(res_G, res_B) (median, IQR) |",
         "|---|---|---|---|---|---|---|---|"]
    for nm, R in (("084: blue wall", wall), ("084: stone stairs", [r for r in r084 if r["surface"] == "stone stairs"]),
                  ("084: the line", line), ("other 19 val images, pooled", oth)):
        rt = ratios(R)
        res_ = np.array([r["resid_dark"] for r in R])
        ex = res_[:, 0] - res_[:, 1:].mean(1)
        exs = stats(ex)
        B.append(f"| {nm} | {len(R)} | {np.median(rt[:, 0]):.3f} | {np.median(rt[:, 1]):.3f} | {np.median(rt[:, 2]):.3f} | {int((rt[:, 0] > rt[:, 1]).sum())} | "
                 + " / ".join(f"{np.median(res_[:, c]):+.3f}" for c in range(3)) + f" | {exs['median']:+.3f} ({exs['q25']:+.3f} to {exs['q75']:+.3f}) |")
        out["bounce"][nm] = dict(ratio_median=np.median(rt, 0).tolist(), ratio_R_gt_G=int((rt[:, 0] > rt[:, 1]).sum()), n=len(R),
                                 resid_dark_median=np.median(res_, 0).tolist(), red_excess=exs)
    B2 = ["| 084 group | pairs | dark side median DN, R / G / B | dark/lit, raw, R / G / B | dark/lit, pedestal subtracted, R / G / B | ratio_R > ratio_G, pedestal subtracted |",
          "|---|---|---|---|---|---|"]
    for g in GROUPS:
        R = [r for r in r084 if r["group"] == g]
        rt, rp = ratios(R), ratios(R, sub_ped=True)
        dk = np.array([r["dark_dn"] for r in R])
        B2.append(f"| {g} | {len(R)} | " + " / ".join(f"{v:.0f}" for v in np.median(dk, 0)) + " | " + " / ".join(f"{v:.3f}" for v in np.median(rt, 0))
                  + " | " + " / ".join(f"{v:.3f}" for v in np.median(rp, 0)) + f" | {int((rp[:, 0] > rp[:, 1]).sum())} |")
        out["bounce"][f"group {g}"] = dict(ratio_raw=np.median(rt, 0).tolist(), ratio_ped=np.median(rp, 0).tolist(), R_gt_G_ped=int((rp[:, 0] > rp[:, 1]).sum()))
    rtp = ratios(wall, sub_ped=True)
    out["bounce"]["084: blue wall, pedestal subtracted"] = dict(ratio_median=np.median(rtp, 0).tolist(), ratio_R_gt_G=int((rtp[:, 0] > rtp[:, 1]).sum()))

    # ---------------- write
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "numbers.json").write_text(json.dumps(out, indent=1))
    with open(DEST / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        hdr = ["image", "pair_id", "group_084", "surface", "lit_end", "theta_deg", "step_along_isd", "dlog_R", "dlog_G", "dlog_B", "isd_R", "isd_G", "isd_B",
               "dark_resid_R", "dark_resid_G", "dark_resid_B", "lit_DN_R", "lit_DN_G", "lit_DN_B", "dark_DN_R", "dark_DN_G", "dark_DN_B",
               "lit_noise_R", "lit_noise_G", "lit_noise_B", "dark_noise_R", "dark_noise_G", "dark_noise_B", "lit_valid_px", "dark_valid_px",
               "lit_blue_px_ge_65000", "lit_blue_px_ge_64224", "lit_blue_paint", "dark_blue_paint", "eligible_tau0.30", "fail_cfg3", "fail_d", "fail_c"]
        w.writerow(hdr)
        for r in recs:
            w.writerow([r["image"], r["id"], r["group"] or "", r["surface"], r["lit_end"], f"{r['theta']:.3f}", f"{r['step_along_isd']:.4f}",
                        *[f"{v:.4f}" for v in r["delta"]], *[f"{v:.4f}" for v in r["isd"]], *[f"{v:.4f}" for v in r["resid_dark"]],
                        *[f"{v:.0f}" for v in r["lit_dn"]], *[f"{v:.0f}" for v in r["dark_dn"]], *[f"{v:.1f}" for v in r["lit_noise"]],
                        *[f"{v:.1f}" for v in r["dark_noise"]], r["lit_valid"], r["dark_valid"], r["lit_blue_sat"], r["lit_blue_near"],
                        r["lit_blue_paint"], r["dark_blue_paint"], r["eligible"], r["fail_cfg3"], r["fail_d"], r["fail_c"]])
    md = ["# ISD diagnostic: taiwei_cui_084 against the other 19 val images (report only)", "",
          "Val images only (development data); no test image or annotation was read. OpenCV + numpy; script "
          "`codebase-report/illumination_edge/report_assets/isd084_diag.py`. Per pair: `pairs.csv`; all numbers: `numbers.json`.", "",
          "**Definitions.** Δ = P_lit − P_dark, with P the per-channel median of log(max(I, 1)) over the end's square (2r + 1)² patch "
          f"(valid pixels; the evaluator's statistic; equal to its stored medians on every val shadow pair, max |Δ| {gate_max:.1e}). n̂ = normalise(n_A/‖n_A‖ + "
          "n_B/‖n_B‖), n the per-channel median of the image's estimated ISD (configuration 3's bundle isd map) over the same patch pixels. θ = the angle "
          "between Δ and n̂. 084's surfaces from the registered group rule (check084_groups.py): the line = upper rail line, blue wall = lower rail band "
          "+ wall cast shadow, stone stairs = steps.", "",
          "## 1. Angle between the lit-minus-dark step and the ISD", "", *T, "",
          f"Per-image median θ on the other 19 images: {', '.join(f'{v:.1f}' for v in sorted(per_img.values()))} (°).", "",
          "Surface check (patch colour, log B − log R ≥ 0.8 = blue paint):", "", *col, "",
          f"The line: {out['line_failures']['eligible']} eligible at τ 0.30; failing: configuration 3 {lf['cfg3']}, d {lf['d']}, c {lf['c']}.", "",
          "## 2. Blue wall: linear values on both sides of the shadow boundary", "",
          f"{len(wall)} pairs (lower rail band and wall cast shadow); per-channel median DN of each patch, then the median over pairs. Noise SD = 1.4826 · MAD of "
          "horizontal neighbour differences / √2 within the patch (numpy; an upper bound where the patch has texture).", "", *W, "",
          f"Blue clipping: {sat_pairs} of {len(wall)} lit patches have a blue pixel ≥ 65,000 DN (the evaluator's saturation level), {near_pairs} one ≥ 64,224; "
          f"the largest blue value in a lit wall patch is {bmax} DN. Over the whole image, {out['wall']['image_blue_paint_blue_sat_px']} of "
          f"{out['wall']['image_blue_paint_px']} blue-paint pixels have blue ≥ 65,000 ({out['wall']['image_blue_paint_blue_near_px']} ≥ 64,224).", "",
          "## 3. Is the wall's dark side redder than sky light alone would make it?", "",
          "Sky-only shading multiplies each channel by sky / (sun + sky); skylight is bluer than sunlight, so the dark / lit ratio should satisfy "
          "ratio_R ≤ ratio_G ≤ ratio_B whatever the ISD estimate. The residual column takes the dark end minus its prediction from the lit end along the "
          "image's ISD (P_lit − (Δ·n̂) n̂); a positive red excess means the dark end is redder than the ISD step predicts.", "", *B, "",
          f"Blue wall with the image's 0.1st-percentile DN subtracted as a pedestal: dark/lit ratios "
          + " / ".join(f"{v:.3f}" for v in out['bounce']['084: blue wall, pedestal subtracted']['ratio_median'])
          + f"; ratio_R > ratio_G on {out['bounce']['084: blue wall, pedestal subtracted']['ratio_R_gt_G']} of {len(wall)} pairs.", "",
          "By group (pedestal = the image's 0.1st-percentile DN per channel, 205 / 274 / 445; whether it is a true offset or real dark content is not "
          "known from the image alone):", "", *B2, ""]
    (DEST / "README.md").write_text("\n".join(md), encoding="utf-8")
    P.add("report", "review/isd084", "ISD diagnostic for taiwei_cui_084 (report only)", [str(DEST / x) for x in ("README.md", "numbers.json", "pairs.csv")],
          [str(PS / "eval" / "stage6" / "rows.json")], flag084="the subject of the report")
    P.write()
    print("\n".join(md))


if __name__ == "__main__":
    main()
