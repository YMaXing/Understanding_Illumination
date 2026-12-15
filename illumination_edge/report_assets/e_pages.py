"""Comparison pages for the continuous-Sobel arm e (for Prof. Maxwell): configuration 3, e, c and c_fuse_q02, with two
reserved columns (e_conf, e_cand) drawn as "solves pending" until their solves exist. Four self-contained HTML files:
val 20 first, then train 60 in three files of 20 (da3 env; read-only on stored solves; OpenCV + numpy on image data).

    python e_pages.py [--long 800] [--quality 80]      # after e_page_data.py (metrics env)

Same generator, layout and display mapping as val_page_cfuse.py (its helpers are imported, and its CSS and script are
taken from its source text). Arms and their stored evaluations: e_page_arms.py. Scored solves, as those evaluations
scored them:
  - val: configuration 3 = its stored 20k batch solves (batch_cfg3); e = eval/stage6 info.e_long
    (runs/e_sobel_cont.g_none.r_frozen, .cap40k on the 3 images the stability rule continued); c = stage6 info.c_long;
    c_fuse_q02 = eval/cfuse_val (all-60 model);
  - train: configuration 3 = the 20k snapshot (eval/cfuse_train a_cfg3.snapshot20k; coefficients pinned by
    manifests/snapshot_60.json, log L = x0 · n + x1 · (1, 1, 1)/√3, log R = log I − log L); e = eval/stage1_rerank60
    (20k-cap solves; no train image has a 40k continuation); c = eval/cfuse_train c_tr; c_fuse_q02 = eval/cfuse_train
    (each image's own fold model; .cap40k for amir_adnan_096 and visaria_keval_018).
Pooled numbers: sources/e_page_summary.json (pipeline_eval's own bootstrap on the stored rows, equal to every stored
value). No test image or annotation is read: every annotation is checked to be of the page's split.
Writes <Project>/report_assets/e_page/e_comparison_val.html and e_comparison_train_{1,2,3}of3.html.
"""
import argparse
import hashlib
import html
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import e_page_arms as EA
from ra_common import OUT, PROJECT, Part
from val_page_cfuse import fmt_er, jpeg, magma_lut, overlay_svg, pts, sgn, tone

PS = PROJECT / "pipeline_study"
EV = PS / "eval"
CFG3_VAL = PROJECT / "codebase" / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
SNAP_DIR = PROJECT / "codebase" / "training" / "outputs" / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
WEXP = PROJECT / "codebase-pipeline" / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "c_fuse_q02"
G3 = np.ones(3) / np.sqrt(3)
BAD = "taiwei_cui_084"
DEST = OUT / "e_page"
FILES = ["e_comparison_val.html"] + [f"e_comparison_train_{i}of3.html" for i in (1, 2, 3)]
LABELS = ["val (20 images)"] + [f"train {20 * i + 1}–{20 * i + 20}" for i in range(3)]
ARM = {a["key"]: a for a in EA.ARMS}
OVL = [a["key"] for a in EA.SOLVED if a["key"] != "cfg3"]     # one overlay per solved arm, against configuration 3
VS_C = ("e", "cf")                                           # arms also compared with c


def ci(c, nd=2, scale=1.0):
    return f"[{sgn(c[0] * scale, nd)}, {sgn(c[1] * scale, nd)}]"


def val_style():
    src = (Path(__file__).with_name("val_page_cfuse.py")).read_text(encoding="utf-8")
    css = src.split('    css = """', 1)[1].split('"""', 1)[0]
    js = src.split('    js = """', 1)[1].split('"""', 1)[0].replace("\\\\", "\\")
    return css, js


def solve_label(it):
    return "40k continuation" if it == 40000 else "20k solve" if it == 20000 else f"20k-cap solve, converged at {it:,}"


def build(split, P, S, a):
    src = EA.src(split)
    folders = sorted({f for f, _ in src.values()})
    res = {f: P.json(EV / f / "results.json", "pipeline-study (read-only)") for f in folders}
    rows = {f: P.json(EV / f / "rows.json", "pipeline-study (read-only)") for f in folders}
    snapman = P.json(PS / "manifests" / "snapshot_60.json", "snapshot_60 manifest") if split == "train" else None
    imgs = S[split]["scopes"]["val" if split == "val" else "train60"]["images"]
    the42 = set(S["train"]["scopes"]["the42"]["images"]) if split == "train" else set()
    lut = magma_lut()
    blocks = []
    for stem in imgs:
        ann = json.loads(subprocess.run(["git", "-C", str(PROJECT / "codebase"), "show", f"annotations-v1.1:metrics/annotations/{stem}.json"],
                                        check=True, capture_output=True, text=True).stdout)
        assert ann["split"] == split, (stem, ann["split"])   # never a test image (or one of the other split)
        coords = {p["id"]: (p["type"], (p["A"]["x"], p["A"]["y"]), (p["B"]["x"], p["B"]["y"])) for p in ann["pairs"]}
        rr = {k: rows[f][r][stem] for k, (f, r) in src.items()}
        ids = [p["id"] for p in rr["cfg3"]]
        for k in rr:
            assert [p["id"] for p in rr[k]] == ids, (stem, k)
        el = {p["id"] for p in rr["cfg3"] if p["kind"] in "im" and p["el0.30"]}
        for k in rr:
            assert el == {p["id"] for p in rr[k] if p["kind"] in "im" and p["el0.30"]}, (stem, k)
        calls = {k: {p["id"]: bool(p["fail0.30"]) for p in rr[k] if p["id"] in el} for k in rr}
        kind_of = {p["id"]: p["kind"] for p in rr["cfg3"]}
        pairs = [(pid, coords[pid][0], coords[pid][1], coords[pid][2]) for pid in ids if pid in el]
        assert all(coords[pid][0] == kind_of[pid] for pid, *_ in pairs), stem
        stats = {}
        for k in src:
            er = {}
            for t in "im":
                e = [p for p in rr[k] if p["kind"] == t and p["id"] in el]
                er[t] = (sum(p["fail0.30"] for p in e) / len(e), len(e)) if e else (None, 0)
            s_img = None if None in (er["i"][0], er["m"][0]) else 100 * (er["i"][0] + er["m"][0]) / 2
            stored = S[split]["per_image_S"][stem]["S"][k]
            if (s_img is None) != (stored is None) or (s_img is not None and abs(s_img - stored) > 1e-9):
                P.mismatches.append(f"{split} {stem} {k}: S from rows {s_img} vs per-image S {stored}")
            stats[k] = dict(S=stored, er=er)
        # the image: the solver's input (from e's solve record; e's log R + log L is checked against it)
        eb = ARM["e"]["bundle"]
        ej = json.loads((PS / "runs" / eb / stem / f"{stem}_optimum.json").read_text())
        img_path = Path(ej["inputs"]["image"])
        P.src(img_path, "canonical image")
        rgb = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)
        lI = np.log(np.maximum(rgb, 1.0))
        H, W = rgb.shape[:2]
        assert (W, H) == (ann["width"], ann["height"]), stem
        sol, wts = {}, {}
        for k, (f, r) in src.items():
            chk = res[f]["checks"][r][stem]
            bundle = ARM[k]["bundle"]
            if k == "cfg3" and split == "val":
                fs = CFG3_VAL / stem / f"{stem}_optimum.npz"
                P.src(fs, "configuration 3 stored 20k val solve (read-only)")
                z = np.load(fs)
                sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
                wf = CFG3_VAL / stem / "bundle" / f"{stem}.npz"
                P.src(wf, "configuration 3 batch bundle (w)")
                wts[k] = np.load(wf)["w"].astype(np.float64)
                stats[k]["solve"] = "stored 20k batch solve"
                continue
            if k == "cfg3":
                fx = SNAP_DIR / f"{stem}.npz"
                P.src(fx, "configuration 3 20k snapshot (x)")
                if snapman["files"].get(stem) != P.sources[str(fx)]["sha256"]:
                    P.mismatches.append(f"{stem}: snapshot file not the one pinned in snapshot_60.json")
                x = np.load(fx)["x"].astype(np.float64)
                bf = PS / "bundles" / "a_cfg3.g_none.r_frozen" / f"{stem}.npz"
                P.src(bf, "a_cfg3 bundle (isd, w)")
                zb = np.load(bf)
                L = x[0][..., None] * zb["isd"].astype(np.float64) + x[1][..., None] * G3
                sol[k] = (lI - L, L)
                wts[k] = zb["w"].astype(np.float64)
                stats[k]["solve"] = "20k snapshot"
                continue
            folder = PS / "runs" / (bundle + (".cap40k" if chk["it"] == 40000 else ""))
            fs = folder / stem / f"{stem}_optimum.npz"
            oj = json.loads((fs.parent / f"{stem}_optimum.json").read_text())
            assert oj["it"] == chk["it"] and oj["arm"] == bundle, (stem, k, oj["it"], chk["it"])
            P.src(fs, f"scored solve ({f} {r}; read-only)")
            scored = Path(chk["file"])
            if scored.exists() and scored.resolve() != fs.resolve():
                if hashlib.sha256(scored.read_bytes()).hexdigest() != P.sources[str(fs)]["sha256"]:
                    P.mismatches.append(f"{stem} {k}: solve read ({fs}) differs from the file {f} scored ({scored})")
            elif not scored.exists():
                P.notes.append(f"{split} {stem} {k}: scored path {scored} no longer exists (folder of links); used {fs} (it {chk['it']}, arm checked)")
            z = np.load(fs)
            sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
            wf = PS / "bundles" / bundle / f"{stem}.npz"
            P.src(wf, "weight bundle (read-only)")
            wts[k] = np.load(wf)["w"].astype(np.float64)
            stats[k]["solve"] = solve_label(chk["it"])
            if chk["it"] == 40000:
                stats[k]["cap"] = 40000
        assert all(sol[k][0].shape[:2] == (H, W) for k in sol), stem
        dev = float(np.abs(sol["e"][0] + sol["e"][1] - lI).max())
        if dev > 1e-4:
            P.mismatches.append(f"{stem}: e's log R + log L differs from log I of {img_path.name} by {dev:.3g}")
        model = None
        if split == "train":
            model = json.loads((WEXP / f"{stem}.json").read_text())["info"]["model"]
            if not model.startswith("fold"):
                P.mismatches.append(f"{stem}: c_fuse_q02 train weight from {model}, not a fold model")
        inp = tone(rgb, np.percentile(rgb, 99.5))
        pR = np.percentile(np.concatenate([np.exp(sol[k][0]).ravel() for k in EA.BASE]), 99.5)
        pL = np.percentile(np.concatenate([np.exp(sol[k][1]).ravel() for k in EA.BASE]), 99.5)
        cells = {"input": jpeg(inp, a.long, a.quality)}
        counts = {}
        for k in OVL:
            cells[f"ov_{k}"], counts[k] = overlay_svg(W, H, pairs, calls["cfg3"], calls[k], f"ov-{k}")
        cells["ov_cfg3"] = overlay_svg(W, H, pairs, calls["cfg3"], calls["cfg3"], "ov-3", own=True)[0]
        for k in VS_C:
            counts[f"{k}_vs_c"] = overlay_svg(W, H, pairs, calls["c"], calls[k], "ov-x")[1]
        for k in sol:
            cells[f"R_{k}"] = jpeg(tone(np.exp(sol[k][0]), pR), a.long, a.quality)
            cells[f"L_{k}"] = jpeg(tone(np.exp(sol[k][1]), pL), a.long, a.quality)
            cells[f"X_{k}"] = jpeg(lut[(np.clip(1 - wts[k], 0, 0.95) / 0.95 * 255 + 0.5).astype(np.uint8)], a.long, a.quality)
        blocks.append(dict(stem=stem, cells=cells, stats=stats, counts=counts, pR=pR, pL=pL, n_i=stats["cfg3"]["er"]["i"][1],
                           n_m=stats["cfg3"]["er"]["m"][1], set=("the 42" if stem in the42 else "the 38") if split == "train" else None,
                           fold=model, logdev=dev))
        print(split, stem, "done", flush=True)
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=800)
    ap.add_argument("--quality", type=int, default=80)
    a = ap.parse_args()
    P = Part("e_pages", "Continuous-Sobel (arm e) comparison pages: configuration 3, e, c, c_fuse_q02 (+ reserved e_conf, e_cand); val 20 and train 60")
    S = P.json(OUT / "sources" / "e_page_summary.json", "e_page_data.py (pipeline_eval scope_block on the stored rows)")
    css, js = val_style()
    DEST.mkdir(parents=True, exist_ok=True)
    files = []
    vb = build("val", P, S, a)
    out = DEST / FILES[0]
    out.write_text(render(0, "val", vb, vb, S, a, css, js), encoding="utf-8")
    files.append((out, out.stat().st_size))
    print(out, out.stat().st_size, "bytes", flush=True)
    del vb
    tb = build("train", P, S, a)
    for part in range(3):
        out = DEST / FILES[part + 1]
        out.write_text(render(part + 1, "train", tb[20 * part:20 * part + 20], tb, S, a, css, js), encoding="utf-8")
        files.append((out, out.stat().st_size))
        print(out, out.stat().st_size, "bytes")
    P.add("pages", "e_page", "Continuous-Sobel comparison pages: " + ", ".join(f"{p.name} {s / 1e6:.2f} MB" for p, s in files),
          [str(p) for p, _ in files], [str(OUT / "sources" / "e_page_summary.json")],
          flag084="taiwei_cui_084 shown on the val page and marked outside the decision scope",
          extra=dict(bytes={p.name: s for p, s in files}, summary_mismatches=S["mismatches"]))
    P.write()


# ---------------------------------------------------------------------------------------------------- page text
def arm_e_box(S):
    above = S["e_train_above_G"]
    gap = {s: S["e_train_solves"][s]["gap_rel"] for s in above}
    above_txt = ", ".join(f"{s} (gap {gap[s]:.3f})" for s in above) or "none"
    return f"""
<div class=econt><b>What arm e contains</b> (bundle e_sobel_cont.g_none.r_frozen; METRICS.md "Pipeline study, Stage 0", §2, and
"Continuous Sobel-base relaxation"):
<table class=ec>
<tr><th>base detector</th><td><b>Continuous Sobel base</b>: OpenCV Sobel derivatives with normalised 9 × 9 kernels (k 9) of log I in each channel;
the colour-change vector v is the dominant direction of the 3 × 2 Jacobian [G<sub>x</sub> G<sub>y</sub>] (|v| = √λ<sub>max</sub> of JᵀJ, in log units per pixel).
No threshold, no thinning, no non-maximum suppression and no band: the relaxation is a continuous map R = m · g · s, with<br>
· magnitude gate m = |v|² / (|v|² + σ²), σ 0.10;<br>
· ISD alignment g = cos⁴⁶⁰ θ, θ = arctan2(‖v − (v·n) n‖, |v·n|), with n the image's stored per-pixel ISD (unit length) (shadow edges change I along the ISD,
so g ≈ 1 there and falls off steeply away from it);<br>
· s = the material factor (next row).</td></tr>
<tr><th>material subtraction</th><td><b>Yes, soft.</b> The discrete candidate's material mask (veto_w8_stageA m1) as a soft mask:
s = 1 − exp(−d² / 18), d = distance to the mask in pixels (σd 3). No confidence term (unlike c and c_fuse_q02).</td></tr>
<tr><th>weight</th><td>The shared shaping of every arm: w = clip(0.05 + 0.95 · (1 − clip(R, 0, 1)), 0.05, 1); R is not capped before shaping.</td></tr>
<tr><th>geometry</th><td><b>None</b> (g_none).</td></tr>
<tr><th>regions</th><td><b>Frozen</b> (configuration 3's region map, r_frozen).</td></tr>
<tr><th>loss</th><td><b>The first-derivative smoothness loss</b> (Stage 1's loss; no second-derivative term), same solver as every arm, 20k cap.
Val: the Stage 6 solves (info.e_long), continued to 40k on the 3 images the stability rule continued (acharya_mrudula_094, adke_neel_026,
baskar_akilan_005; no pair call changed). Train: the 20k-cap solves of the 60-image re-rank (eval/stage1_rerank60); 13 converged before the
cap; stopped above the gap threshold G 0.03747: {above_txt}; no train image has a 40k continuation.</td></tr>
</table>
<p class=small style="margin:6px 0 0"><b>Where e stands in the registered results.</b> Train 60 (Stage 1 re-rank, febbf31): S 33.18, ΔS −3.66 [−5.98, −1.50]
against configuration 3, all of it from material pairs (ΔER<sub>material</sub> −8.84, ΔER<sub>shadow</sub> +1.51 [−1.65, +4.40]); <b>blocked</b> by the
tolerance rule (shadow-pair mean error +2.76 [+0.78, +4.56] points, margin 0.5), so not carried. Val without 084 (Stage 6 information row, 87f7ae3):
S 34.75, ΔS +0.40 [−2.04, +2.91]. e is a reference arm here, not a candidate.</p>
<p class=small style="margin:4px 0 0"><b>Reserved columns:</b> e_conf and e_cand are drawn as empty columns marked "solves pending". They enter no number on these
pages until their solves exist and are scored.</p>
</div>"""


ARMS_TEXT = {
    "cfg3": """<b>configuration 3</b> (the default): smoothness relaxed at 0.95 within a 2 px band of the frozen discrete shadow-step detector's edges,
switched off where the material detector fires (binary subtraction); weight floor 0.05. {solve}""",
    "e": """<b>e · continuous Sobel</b>: as in the box above.""",
    "c": """<b>c · discrete + confidence</b>: the same discrete step band as configuration 3 (relaxation 0.95), multiplied by (1 − material confidence);
the confidence is a logistic of the material detector's strength, spread over a few pixels, so material evidence dims the relaxation gradually
instead of cutting it. Geometry none, frozen regions, first-derivative loss. {solve}""",
    "cf": """<b>c_fuse_q02 · c + cue fusion</b> (exploratory): c's weight, with the relaxation removed within 5 px of c-relaxed edge points that a
gradient-boosted model of 13 label-free cues (step, confidence, cone angle, α, SAM 2.1 segment cues, texture, ceiling-contour call) scores as material
(P ≥ 0.826, the threshold that loses 2 % of c-relaxed shadow pairs out of fold on train). {solve}""",
}
SOLVE_TEXT = {
    "val": {"cfg3": "Its stored 20k val solves.",
            "c": "Stage 6 solves (info.c_long), 40k on the 4 images the stability rule continued.",
            "cf": "The cue set was chosen on the 60 train images; val images use the model refit on all 60 (eval/cfuse_val); 4 val images use the 40k continuation."},
    "train": {"cfg3": "On train its scored solve is the stored 20k snapshot: log L = x0·n + x1·g from the stored coefficients, log R = log I − log L, as the evaluator builds it.",
              "c": "eval/cfuse_train c_tr; no train image has a 40k continuation.",
              "cf": "<b>Train weights come from each image's own fold model (out of fold by image: 5 folds of 12 images), not from the refit on all 60</b>; the fold is printed on each row. The cue set itself was chosen on these 60 images. amir_adnan_096 and visaria_keval_018 use their 40k continuations."},
}


def render(fileno, split, mine, allb, S, a, css, js):
    e = html.escape
    sc = S[split]["scopes"]
    nav = " · ".join(f"<b>{LABELS[i]}</b> (this file)" if i == fileno else f"<a href='{n}'>{LABELS[i]}</a>" for i, n in enumerate(FILES))
    where = {b["stem"]: (FILES[0] if split == "val" else FILES[1 + i // 20]) for i, b in enumerate(allb)}

    def num(v, scale=1.0):
        return f"{v['value'] * scale:.2f} <span class=ci>[{v['ci'][0] * scale:.2f}, {v['ci'][1] * scale:.2f}]</span>"

    def dlt(v, scale=1.0, bold=False):
        s = sgn(v["value"] * scale)
        return f"{'<b>' + s + '</b>' if bold else s} <span class=ci>{ci(v['ci'], scale=scale)}</span>"

    def summ_rows(scope, label):
        r = sc[scope]["runs"]
        out = []
        for i, arm in enumerate(EA.ARMS):
            k, name, col = arm["key"], arm["name"], arm["col"]
            lab = label if i == 0 else ""
            if arm["val"] is None:
                out.append(f"<tr class=pend><td>{lab}</td><td><span class='sw swp'></span>{e(name)}</td><td colspan=7><i>solves pending: column reserved</i></td></tr>")
                continue
            v = r[k]
            d3 = "reference" if k == "cfg3" else dlt(v["vs_cfg3"]["S"], bold=True)
            dc = "reference" if k == "c" else dlt(v["vs_c"]["S"])
            dei = "" if k == "cfg3" else dlt(v["vs_cfg3"]["ER_i@0.30"], 100)
            dem = "" if k == "cfg3" else dlt(v["vs_cfg3"]["ER_m@0.30"], 100)
            out.append(f"<tr><td>{lab}</td><td><span class=sw style='background:{col}'></span>{e(name)}</td><td>{num(v['S'])}</td><td>{d3}</td><td>{dc}</td>"
                       f"<td>{pts(v['ER_i@0.30']['value'])}</td><td>{dei}</td><td>{pts(v['ER_m@0.30']['value'])}</td><td>{dem}</td></tr>")
        return "\n".join(out)

    head = ("<thead><tr><th>scope</th><th>arm</th><th>S (lower is better) [95% CI]</th><th>ΔS vs configuration 3</th><th>ΔS vs c</th>"
            "<th>ER<sub>shadow</sub> %</th><th>Δ vs cfg3</th><th>ER<sub>material</sub> %</th><th>Δ vs cfg3</th></tr></thead>")
    if split == "val":
        n_wo = sc["val_without_084"]["n_images"]
        body = (summ_rows("val_without_084", f"<b>val without 084 ({n_wo})</b><br><span class=n>decision scope</span>")
                + "<tr class=gap><td colspan=9></td></tr>" + summ_rows("val", "val including 084 (20)"))
        note = """<p class=small>S = 100 × (ER<sub>shadow</sub> + ER<sub>material</sub>) / 2 at τ* 0.30, failure rates pooled over the scope's eligible pairs;
CIs are image bootstraps (2000 resamples, rng 0), paired for the differences. Computed with pipeline_eval's own scope_block on the stored rows
(eval/stage6 for configuration 3, e and c; eval/cfuse_val for c_fuse_q02, whose configuration 3 and c rows equal Stage 6's) and equal to every stored value
(each arm's S and CI and its Δ against configuration 3; c_fuse_q02 − c against eval/cfuse). Matches the results entries: Stage 6 (87f7ae3) configuration 3
34.34 / 35.27, e 34.75 with ΔS +0.40 [−2.04, +2.91], c 34.18 with ΔS −0.16 [−1.42, +1.02]; c_fuse (471aaf2) c_fuse_q02 − c −0.80 without 084.
e − c (paired) is computed here from the same stored rows; no entry prints it. Val is development data since Stage 6 (val look 1); none of this is a
val confirmation.</p>"""
        title_scope = "the 20 val images (development data since Stage 6; nothing from the test split) · taiwei_cui_084 is the known bad-ISD image and sits outside the decision scope"
        banner = ""
    else:
        body = (summ_rows("train60", "<b>train (60)</b><br><span class=n>selection set</span>") + "<tr class=gap><td colspan=9></td></tr>"
                + summ_rows("the42", f"the 42 ({sc['the42']['n_images']})") + "<tr class=gap><td colspan=9></td></tr>"
                + summ_rows("the38", f"the 38 ({sc['the38']['n_images']})"))
        disc = [m for m in S["mismatches"]]
        disc_html = ""
        if disc:
            known = "entry 471aaf2 train train60 cf dS_lo: entry -5.01 vs stored -5.0614"
            other = [m for m in disc if m != known]
            disc_html = ("<p class=small><b>Discrepancy with a results entry (reported, not resolved):</b> "
                         + ("the c_fuse results entry (471aaf2) prints −5.01 as the lower bound of c_fuse_q02 − configuration 3 on train 60; eval/cfuse_train and "
                            "eval/cfuse both store −5.06, and pipeline_eval's own bootstrap reproduces −5.06. The table shows the stored value."
                            if known in disc else "") + ("" if not other else " Other: " + "; ".join(e(m) for m in other) + ".") + "</p>")
        note = f"""<p class=small>S = 100 × (ER<sub>shadow</sub> + ER<sub>material</sub>) / 2 at τ* 0.30, failure rates pooled over the scope's eligible pairs;
CIs are image bootstraps (2000 resamples, rng 0), paired for the differences. Computed with pipeline_eval's own scope_block on the stored rows
(eval/stage1_rerank60 for e; eval/cfuse_train for configuration 3, c and c_fuse_q02, whose configuration 3 and c rows equal the re-rank's) and equal to every
stored value. Matches the results entries: Stage 1 re-rank on 60 (febbf31) configuration 3 36.84, e 33.18 with ΔS −3.66 [−5.98, −1.50]
(the 42 −2.17 [−4.85, +0.32], the 38 −6.92 [−9.98, −4.22]), c 33.94 with ΔS −2.90 [−4.61, −1.31]; c_fuse (471aaf2) c_fuse_q02 33.62, c_fuse_q02 − c
−0.32 [−0.94, +0.30]. e − c (paired) is computed here from the same stored rows; no entry prints it.</p>{disc_html}"""
        title_scope = f"the 60 train images, scored solves as the evaluations scored them · this file: images {20 * (fileno - 1) + 1}–{20 * fileno} in image order"
        banner = """<div class=sel><b>Selection set — not a held-out check.</b> These 60 train images are where the arms, their settings and c_fuse's cues were chosen
(Stages 1–4, the loss-term re-rank, the contour rounds). Every difference on the train pages is in-sample. Held-out evidence is on the val page (development data
since Stage 6) and, once run, the test look.</div>"""
    summary = f"<table class=summ>{head}<tbody>{body}</tbody></table>{note}"
    arms = "<ul class=arms>" + "".join(
        f"<li><span class=sw style='background:{ARM[k]['col']}'></span>" + ARMS_TEXT[k].format(solve=SOLVE_TEXT[split].get(k, "")) + "</li>"
        for k in ("cfg3", "e", "c", "cf")) + "".join(
        f"<li><span class='sw swp'></span><b>{e(p['name'])}</b>: reserved column; solves pending.</li>" for p in EA.PENDING) + "</ul>"
    mapping = """
<p class=small><b>Display mapping</b> (as on the earlier val and train pages). Input: linear image ÷ its 99.5th percentile, clipped to [0, 1], gamma 1/2.2.
<b>R and L:</b> exp(log R) and exp(log L) from each scored solve, per channel; for each image one divisor p<sub>R</sub> = the 99.5th percentile of exp(log R)
pooled over all pixels and channels of configuration 3's, e's and c's R (likewise p<sub>L</sub> for L); c_fuse_q02, and later e_conf and e_cand, use the same
divisors, so adding a column never changes a panel. Then clip to [0, 1] and gamma 1/2.2. Within a row, R panels (and L panels) share one scale; the divisors
are printed under each row. Because the divisors now pool e instead of d, configuration 3's and c's panels can differ slightly in brightness from the earlier
pages. <b>Relaxation 1 − w:</b> the arm's smoothness weight w (from its bundle), magma fixed at [0, 0.95]: <span class=cbar></span> 0 (full smoothness) … 0.95
(fully relaxed). Click any image to enlarge it (800 px).</p>"""
    legend = """
<div class=legend><b>Pair overlay</b> (eligible pairs at τ* 0.30; pairs annotated in annotations-v1.1):
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#56B4E9 stroke-width=1 /><circle cx=6 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /><circle cx=40 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /></svg> shadow pair (circles)</span>
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#CC79A7 stroke-width=1 /><rect x=1.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /><rect x=35.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /></svg> material pair (squares)</span>
<span class=k>hollow, thin = same call as configuration 3</span>
<span class=k><svg width=16 height=16><circle cx=8 cy=8 r=6 fill=#56B4E9 stroke=#000 stroke-width=1 /></svg> filled in the type colour = <b>newly failing</b> under the arm</span>
<span class=k><svg width=18 height=18><circle cx=9 cy=9 r=7.5 fill=none stroke=#000 stroke-width=1 /><circle cx=9 cy=9 r=6 fill=#fff stroke=#56B4E9 stroke-width=2 /></svg> filled white = <b>newly passing</b> under the arm</span>
<span class=k>(configuration 3 view: hollow = passes, filled = fails)</span>
</div>"""

    # image index (all images of the split)
    idx = []
    for i, b in enumerate(allb):
        st = b["stats"]
        sfmt = lambda k: "–" if st[k]["S"] is None else f"{st[k]['S']:.1f}"
        dd = lambda k, ref="cfg3": "–" if st[k]["S"] is None or st[ref]["S"] is None else sgn(st[k]["S"] - st[ref]["S"], 1)
        href = f"#{b['stem']}" if where[b["stem"]] == FILES[fileno] else f"{where[b['stem']]}#{b['stem']}"
        bad = " <span class=bad>known bad-ISD image</span>" if b["stem"] == BAD else ""
        setcol = f"<td>{b['set']}</td>" if split == "train" else ""
        idx.append(f"<tr><td>{i + 1}</td><td><a href='{href}'>{b['stem']}</a>{bad}</td>{setcol}<td>{b['n_i']}</td><td>{b['n_m']}</td><td>{sfmt('cfg3')}</td>"
                   f"<td>{sfmt('e')}</td><td>{dd('e')}</td><td>{dd('e', 'c')}</td><td>{sfmt('c')}</td><td>{dd('c')}</td><td>{sfmt('cf')}</td><td>{dd('cf')}</td><td>{dd('cf', 'c')}</td>"
                   + "".join("<td class=pend>pending</td>" for _ in EA.PENDING) + "</tr>")
    index = ("<table class=idx><thead><tr><th>#</th><th>image</th>" + ("<th>set</th>" if split == "train" else "")
             + "<th>shadow pairs</th><th>material pairs</th><th>S cfg3</th><th>S e</th><th>ΔS e vs cfg3</th><th>ΔS e vs c</th>"
             "<th>S c</th><th>ΔS c vs cfg3</th><th>S c_fuse_q02</th><th>ΔS c_fuse_q02 vs cfg3</th><th>ΔS c_fuse_q02 vs c</th>"
             + "".join(f"<th>S {e(p['name'])}</th>" for p in EA.PENDING) + "</tr></thead><tbody>" + "\n".join(idx) + "</tbody></table>"
             "<p class=small>" + ("All 60 train images; links go to the file that holds the row. " if split == "train" else "")
             + "Per-image S over that image's eligible pairs, from the stored rows (identical to the stored per-image S); – where the image has no eligible shadow "
             "or no eligible material pair (its pairs still count in the pooled numbers).</p>")

    def img(src, cap):
        return f"<figure><img loading=lazy src='{src}' alt='{e(cap)}'><figcaption>{cap}</figcaption></figure>"

    ov_label = {k: f"{ARM[k]['name'].split(' · ')[0]} vs cfg3" for k in OVL}
    rows_html = []
    for b in mine:
        c, st, stem = b["cells"], b["stats"], b["stem"]
        bad = stem == BAD
        extra = f" <span class=n>· {b['set']} · c_fuse_q02 weights from {b['fold']} (out of fold)</span>" if split == "train" else ""
        head = (f"<h3 id='{stem}'>{stem}" + (" <span class=bad>known bad-ISD image (excluded from the decision scope)</span>" if bad else "") + f"{extra}</h3>")
        inp = ("<div class=inp><div class=stack>"
               f"<img loading=lazy src='{c['input']}' alt='input with pair overlay'>" + "".join(c[f"ov_{k}"] for k in OVL) + c["ov_cfg3"] + "</div>"
               "<figcaption>input · " + "".join(f"<span class=ov-{k}>pairs: {ov_label[k]}</span>" for k in OVL)
               + "<span class=ov-3>pairs: cfg3 calls</span><span class=ov-0>no overlay</span></figcaption></div>")
        groups = []
        for arm in EA.ARMS:
            k, name, col = arm["key"], arm["name"], arm["col"]
            if arm["val"] is None:
                groups.append(f"<div class='grp pendg'><div class=gname>{e(name)}</div><div class=pbox>solves pending<br><span class=n>column reserved</span></div></div>")
            else:
                groups.append(f"<div class=grp style='border-top-color:{col}'><div class=gname>{e(name)}</div><div class=g3>"
                              + img(c[f"R_{k}"], "R") + img(c[f"L_{k}"], "L") + img(c[f"X_{k}"], "1 − w") + "</div></div>")
        trs = []
        for arm in EA.SOLVED:
            k, name, col = arm["key"], arm["name"], arm["col"]
            s = st[k]
            Sv = "–" if s["S"] is None else f"{s['S']:.1f}"
            if k == "cfg3":
                dS, chg = "", "reference"
            else:
                n3 = b["counts"][k]
                dS = "" if s["S"] is None else f" ({sgn(s['S'] - st['cfg3']['S'], 1)}" + (
                    f"; vs c {sgn(s['S'] - st['c']['S'], 1)}" if k in VS_C and st["c"]["S"] is not None else "") + ")"
                chg = (f"{'vs cfg3 · ' if k in VS_C else ''}shadow: {n3['newfail']['i']} newly failing, {n3['newpass']['i']} newly passing · "
                       f"material: {n3['newfail']['m']} newly failing, {n3['newpass']['m']} newly passing")
                if k in VS_C:
                    nc = b["counts"][f"{k}_vs_c"]
                    chg += (f"<br>vs c · shadow: {nc['newfail']['i']} newly failing, {nc['newpass']['i']} newly passing · "
                            f"material: {nc['newfail']['m']} newly failing, {nc['newpass']['m']} newly passing")
            cap = " · 40k solution" if s.get("cap") == 40000 else ""
            trs.append(f"<tr{' class=cfr' if k == 'cf' else ''}><td><span class=sw style='background:{col}'></span>{e(name)}{cap}</td><td><b>{Sv}</b>{dS}</td>"
                       f"<td>{fmt_er(s['er']['i'])}</td><td>{fmt_er(s['er']['m'])}</td><td class=chg>{chg}</td></tr>")
        trs.append("<tr class=pend><td colspan=5>" + ", ".join(e(p["name"]) for p in EA.PENDING) + ": solves pending</td></tr>")
        solves = "; ".join(f"{ARM[k]['name'].split(' · ')[0]}: {st[k]['solve']}" for k in st)
        tbl = ("<table class=st><thead><tr><th>arm</th><th>S (Δ vs cfg3)</th><th>ER<sub>shadow</sub> % (eligible)</th>"
               "<th>ER<sub>material</sub> % (eligible)</th><th>calls changed against configuration 3 (and c)</th></tr></thead><tbody>"
               + "".join(trs) + f"</tbody></table><p class=small>Display divisors for this row: p<sub>R</sub> = {b['pR']:.4g}, p<sub>L</sub> = {b['pL']:.4g}. "
               f"Scored solves: {solves}.</p>")
        rows_html.append(f"<section class='row{' badrow' if bad else ''}'>{head}<div class=strip>{inp}{''.join(groups)}<div class=tbl>{tbl}</div></div></section>")

    # layout: the val page's strip, with one 3fr column per solved arm and a narrow reserved column per pending arm
    cols = "2fr " + " ".join("3fr" if arm["val"] is not None else "1.1fr" for arm in EA.ARMS)
    ids = ["o-" + k for k in OVL] + ["o-3", "o-0"]
    sw_css = "".join(f"#o-{k}:checked~main .inp svg.ov-{k}{{display:block}}#o-{k}:checked~main .inp span.ov-{k}{{display:inline}}"
                     f"#o-{k}:checked~main label[for=o-{k}]{{font-weight:700;text-decoration:underline}}.inp span.ov-{k}{{display:none}}" for k in OVL)
    extra_css = (f".strip{{grid-template-columns:{cols}}}.strip>.tbl{{grid-column:2/-1}}"
                 ".pendg{border-top:4px dashed #bbb}.pbox{border:1.5px dashed #bbb;border-radius:3px;color:#777;font-size:12.5px;text-align:center;padding:26px 4px;background:#fafafa}"
                 ".sw.swp{background:repeating-linear-gradient(45deg,#ddd 0 2px,#fff 2px 4px);border:1px solid #bbb}"
                 "tr.pend td{color:#888}td.pend{color:#999;font-style:italic}"
                 ".econt{background:#fbf3ee;border-left:5px solid #D55E00;padding:9px 13px;margin:12px 0 10px;max-width:1500px;font-size:14.5px}"
                 ".ec th{white-space:nowrap;padding-right:14px;vertical-align:top;text-align:left;font-weight:600}.ec td{padding-bottom:4px}"
                 ".sel{background:#fff4e5;border:2px solid #E69F00;border-radius:4px;padding:9px 13px;margin:10px 0 14px;max-width:1300px;font-size:15px}"
                 ".nav{font-size:14px;margin:6px 0 10px}.idx td:nth-child(2),.idx th:nth-child(2){text-align:left}" + sw_css)
    radios = "".join(f"<input type=radio name=ov id={i} class=sw-r{' checked' if j == 0 else ''}>" for j, i in enumerate(ids))
    ctl = ("<div class=ctl>Overlay on the input: " + "".join(f"<label for=o-{k}>{ov_label[k].replace('cfg3', 'configuration 3')}</label>" for k in OVL)
           + "<label for=o-3>configuration 3's own calls</label><label for=o-0>none</label>"
           "<span class=n>· S per row is per image (pairs of that image only); counts in brackets are eligible pairs.</span></div>")
    if split == "val":
        h1 = "Continuous Sobel (arm e), val: configuration 3, e, c and c_fuse_q02"
        pg = "val (20 images)"
    else:
        h1 = f"Continuous Sobel (arm e), train (selection set), part {fileno} of 3: configuration 3, e, c and c_fuse_q02"
        pg = f"train part {fileno} of 3"
    scope_h = "Pooled summary (val without 084 = decision scope; val including 084 beside it)" if split == "val" else "Pooled summary (train 60, the 42, the 38)"
    sources = ("pipeline_study/eval/stage6 (87f7ae3) and eval/cfuse_val, eval/cfuse (471aaf2); configuration 3's stored val solves under "
               "codebase/training/outputs/phase7m/M/batch_cfg3/" if split == "val" else
               "pipeline_study/eval/stage1_rerank60 (febbf31), eval/cfuse_train and eval/cfuse (471aaf2); configuration 3's snapshot under "
               "codebase/training/outputs/phase7m/M/iters_cfg3/cap_20000 (pinned by manifests/snapshot_60.json); c_fuse_q02 fold per image from its weight export records")
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Continuous Sobel (arm e) comparison: {pg}</title><style>{css}{extra_css}</style></head>
<body>
{radios}
<main>
<h1>{h1}</h1>
<p class=sub>Understanding Illumination · pipeline study · {title_scope}.</p>
<div class=nav>Files: {nav}</div>
{banner}
{arm_e_box(S)}
<h2>{scope_h}</h2>
{summary}
<h2>The arms</h2>
{arms}
<h2>How to read the rows</h2>
{mapping}
{legend}
<h2>Images</h2>
{index}
{ctl}
{''.join(rows_html)}
<div class=nav style="margin-top:24px">Files: {nav}</div>
<p class=small style="margin-top:20px">Sources (read-only): {sources}; solves under pipeline_study/runs/ (e: e_sobel_cont.g_none.r_frozen and its .cap40k);
weights from the arms' bundles; pair coordinates from annotations-v1.1 ({split} images only; nothing from the test split).
Built by report_assets/e_pages.py with val_page_cfuse.py's helpers and style (branch report-assets); JPEG quality {a.quality}, long side {a.long} px.</p>
<div id=lb><img alt=""><section class=inp></section><div class=cap></div></div>
</main>
<script>{js}</script>
</body></html>
"""


if __name__ == "__main__":
    main()
