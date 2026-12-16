"""Assemble <Project>/report_assets/README.md from sources/part_*.json (written by the part scripts)."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json
import subprocess
import sys

from ra_common import ARMS, ARM_ORDER, OUT, PROJECT

ORDER = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "I_fig", "I_seg", "J"]
TITLES = {"A": "A. Continuous Sobel base", "B": "B. Colour limits", "C": "C. The six registered negative tests",
          "D": "D. Material detector", "E": "E. Smoothness-weight candidates at pair level", "F": "F. Alignment",
          "G": "G. Illumination ceiling", "H": "H. Regions and linking", "I": "I. Calibration prep (new; registered before computing)",
          "J": "J. Retinex baseline rows and the two trivial rows (baseline only; registered before computing)"}
parts = {}
for k in ORDER:
    f = OUT / "sources" / f"part_{k}.json"
    if f.exists():
        parts[k] = json.loads(f.read_text())
head = subprocess.run(["git", "-C", str(PP.REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
resources = sys.argv[1] if len(sys.argv) > 1 else ""
cal = json.loads((PP.root("pipeline_study") / "manifests" / "calibration.json").read_text())
ires = json.loads((OUT / "sources" / "I_calibration_results.json").read_text())

L = ["# Report assets: figures and tables for Monday's presentation and Wednesday's report", "",
     f"Generated on branch **report-assets** (worktree ../codebase-report, cut from sobel-base 1f7c5c2), scripts in "
     f"`illumination_edge/report_assets/` (commit {head} or later). Every number is read from a registered results entry's stored "
     "outputs (DECISIONS.md) or re-plotted from stored per-pair values. Part I is the only new computation, registered "
     "in 5c6eb69 before it ran. No test image was read. The frozen default, caches, loss, weights and optimum were not touched.", "",
     "## Layout", "",
     "- `slides/<name>.png`: 1920 × 1080 px, fonts ≥ 14 pt at that size.",
     "- `report/<name>.png`: the same figure at 300 dpi (7.2 × 4.05 in).",
     "- `tables/<name>.md` and `.csv`: every table in both formats; `tables/E1_curves_rho.csv` holds the ρ curves.",
     "- `sources/part_<X>.json`: per part, every file read with its path, SHA-256, results commit and hash check, plus captions, "
     "mismatches and 084 flags. `sources/E_readouts.json` and `sources/I_calibration_results.json` hold the computed readouts.", "",
     "## Conventions", "",
     "- **Scopes:** val without taiwei_cui_084 is the decision scope and is always shown, with val including 084 beside it. "
     "In point plots, val without 084 is filled, val with 084 is open and train is light grey. The 42 and the 38 are given where the source has them.",
     "- **Weight-arm colours** (identical in every figure; Okabe–Ito plus dark grey; each arm also has its own marker and line style, "
     "because the worst deuteranope pair, green and pink, is OKLab ΔE 7.6):", ""]
for a in ARM_ORDER:
    st = ARMS[a]
    L.append(f"  - {st['name']}: `{st['color']}`, marker `{st['marker']}`")
L += ["", "- Non-arm ordered categories (k, n, tercile, run) use a brown ramp, so they never borrow an arm's hue.",
      "- **Configuration 3** (the GPU session's registration, branch training, 2026-12-12): log L = a·n + b·g (g the grey axis); "
      "smoothness = Charbonnier (ε 1e-3) on 4-neighbour differences of log L, jointly over the three channels; link weight min(w_p, w_q), "
      "floor 0.05, normalised by the weight sum; primal–dual solver, gap 1e-3 or the 20,000 cap.",
      "- Plain names only: e.g. \"discrete + confidence\" = confidence_sub `disc_capveto_D4_s1.0_coarse_sd3`, the pipeline study's arm c. "
      "Each table names the stored column it reads.", ""]
if resources:
    L += ["## Resources", "", resources, ""]

# ---- mismatches and flags
L += ["## Mismatches between stored values and results entries", ""]
allmm = [(k, m) for k, p in parts.items() for m in p["mismatches"]]
nsrc = sum(len(p["sources"]) for p in parts.values())
nchk = sum(1 for p in parts.values() for s in p["sources"] if s["expected"])
nok = sum(1 for p in parts.values() for s in p["sources"] if s["hash_ok"])
L.append(f"- {nsrc} source reads; {nchk} carry a SHA-256 (or prefix) quoted in their results entry or pinned manifest, and {nok} of those match.")
if allmm:
    for k, m in allmm:
        L.append(f"- Part {k}: {m}")
else:
    L.append("- No stored value disagrees with the number quoted in its results entry. Every quoted number checked by the scripts "
             "matched to its quoted precision; the checks are the `P.check` lines in each part script.")
L += ["- **The brief, not a results entry:** it gave the discrete candidate's train i recall at ρ 0.5 as 96.6 %; the stored train value "
      "is 92.79 % (96.6 % is its val-without-084 value). Owner ruling: train 92.79 % is the target; the 96.6 % fits are kept in "
      "calibration.json, labelled secondary and unused.", ""]
notes = [(k, n) for k, p in parts.items() for n in p["notes"]]
if notes:
    L += ["### Notes on definitions (not mismatches)", ""] + [f"- Part {k}: {n}" for k, n in notes] + [""]
L += ["## Where val with 084 changes the reading", ""]
for k in ORDER:
    if k not in parts:
        continue
    for it in parts[k]["items"]:
        if it.get("flag084"):
            L.append(f"- **{it['name']}** (Part {k[0]}): {it['flag084']}")
L += ["", "Everywhere else the reading is the same with and without 084 (the size can differ)."]

# ---- calibration summary
L += ["", "## Calibration p values (Part I; pipeline_study/manifests/calibration.json; Stage 5 uses the primary p; nothing adopted)", "",
      "| arm | primary p (train 92.79 %) | val w/o 084 i recall at p | val i recall at p | Δ m FR vs candidate, train (pp) | Δ m FR vs candidate, val w/o 084 (pp) |",
      "|---|---|---|---|---|---|"]
dd = lambda d: f"{d['v'] * 100:+.1f} [{d['ci'][0] * 100:+.1f}, {d['ci'][1] * 100:+.1f}]".replace("-", "−")
for arm in ("dconf", "sconf", "cont", "cont_bundle"):
    f = ires["arms"][arm]["fits"]["primary_train_recall"]
    r = f["readouts"]
    L.append(f"| {ires['arms'][arm]['name']} | {f['p']:.4f} | {r['val_without_084']['i_recall']['v'] * 100:.1f} % | {r['val']['i_recall']['v'] * 100:.1f} % | "
             f"{dd(r['train']['m_false_relax_minus_cand'])} | {dd(r['val_without_084']['m_false_relax_minus_cand'])} |")
sb = ires["sobel_bundle_rule"]
L += ["", f"Sobel continuous: the bundle-weight fit (p {sb['p_bundle']:.4f}) differs from the pair-run fit ({sb['p_pair_run']:.4f}) by {sb['diff']:+.4f} "
      f"{'> 0.01, so it replaces the pair-run fit in calibration.json' if sb['bundle_replaces'] else '≤ 0.01, so the pair-run fit stays'}. The same pairs cross ρ 0.5 under both, "
      "so the readouts are identical. Discrete candidate: i recall val w/o 084 96.6 %, val 92.9 %. "
      f"calibration.json SHA-256 `{ires['calibration_json']['sha256']}`.", ""]
# ---- Retinex
if "J" in parts:
    jd = json.loads((OUT / "sources" / "J_detector.json").read_text())
    sel = json.loads((OUT / "retinex" / "eval" / "selection.json").read_text())
    L += ["## Retinex baseline rows (Part J)", "",
          "- Retrieved: classic Retinex (metrics/core/retinex.classic_retinex, threshold 0.005, metrics-v1 65f8c5c) and colour Retinex "
          "(training/training/retinex.py, MIT form, T_Y 0.05 / T_ρ 0.005; Phase 7, 25130fe / 450678f); earlier only grades were stored "
          "(training/outputs/phase7/refs.json: Split train / val trivial 0.4996 / 0.5000, classic 0.4996 / 0.5000, colour 0.507 / 0.519).",
          "- Rebuilt (registered 5507635, amendment be28ee1) with saved maps in report_assets/retinex/runs/: Phase 7 code unchanged except a numpy DCT "
          "backend (OpenCV + numpy only on image data). Scored by the pipeline-study evaluation tool, read-only and unchanged.",
          f"- Selected on train S: classic {sel['pick']['classic']}, colour {sel['pick']['colour']}. Tables J1–J4, figure J1.",
          f"- Detector variant (colour-Retinex link map, pair level): beats the discrete candidate: {'yes' if jd['beats_candidate'] else 'no'} (table J5).",
          "- Baseline rows only: never arms of the study; nothing goes to the GPU.", ""]

# ---- per part
L += ["## Figures and tables", ""]
for k in ORDER:
    if k not in parts or k in ("I_fig", "I_seg"):
        continue
    extra = [x for x in ("I_fig", "I_seg") if k == "I" and x in parts]
    items = parts[k]["items"] + [it for x in extra for it in parts[x]["items"]]
    srcmap = {s["path"]: s for s in parts[k]["sources"] + [sv for x in extra for sv in parts[x]["sources"]]}
    L += [f"### {TITLES[k]}", ""]
    for it in items:
        L.append(f"**{it['name']}** ({it['kind']})")
        L.append(f"- Files: " + ", ".join(f"`{f.replace('report_assets/', '')}`" for f in it["files"]))
        L.append(f"- Caption: {it['caption']}")
        srcs = []
        for s in it["sources"]:
            meta = srcmap.get(s)
            if meta:
                chk = "hash ✓" if meta["hash_ok"] else ("hash ✗" if meta["hash_ok"] is False else "no registered hash")
                srcs.append(f"`{s}` ({meta['commit']}; sha256 {meta['sha256'][:12]}…; {chk})")
            else:
                srcs.append(s)
        L.append("- Sources: " + "; ".join(srcs))
        if it.get("flag084"):
            L.append(f"- **084 flag:** {it['flag084']}")
        L.append("")
# ---- Monday slides (ablations)
sl = sorted((OUT / "sources").glob("part_slides_*.json"))
if sl:
    L += ["## Monday slides: ablations (rerunnable)", "",
          "- `slides_ablation1.py [--eval DIR --tag N]`: three panels: ΔS against configuration 3 (smooth d / e vs discrete b / c / f), each arm's ΔS "
          "split into Δ shadow (ER_i) and Δ material (ER_m) failure rate, and the controlled pairs (d − c, e − b) per scope from the evaluation output's "
          "`compare` block; plus per-scope bars (the 42 vs the 38). Both versions kept: _12img (Stage 1 screen, arms b–f; controlled pairs not in that "
          "output) and _60img (re-rank, pipeline-study febbf31; arms c–f, b has only its 12-image result; d − c train −1.70 [−3.09, −0.37], the 42 "
          "−0.68, the 38 −3.33; every plotted number checked against the febbf31 entry).",
          "- `slides_panel_054.py`: adke_neel_054 input and the weight maps of arms a–f (f appears when its bundle exists), one colour scale, crop on the cast shadow.",
          "- `slides_ablation2.py --eval <eval folder> --weights d c e --gap-threshold G --gap-source <entry>`: three panels per loss term × weight "
          "(S, shadow failure rate ER_i, material failure rate ER_m; configuration 3 as lines). Hollow = unranked under the Stage 2 stability rule "
          "(517cd6f), read from the evaluation's stage2_rank.json; labels give ΔS (2× − stop) and the median gap at G / at 2×; tolerance-rule blocks are "
          "noted per column; the Laplacian is marked not identifiable; arm e is labelled the requested reference arm. Run on eval/stage2_all "
          "(f9cf5ad, 679c629) with the registered G = 0.0374725623221707 (amendments 5–6; the rounded 0.03747 sits just below the largest stop-at-G gap, "
          "0.0374714); every plotted S, stability change and ΔER_i / ΔER_m matches the two results entries.", ""]
    L += ["- `slides_stage34.py stage3|stage4 --eval <folder> [--expect expect.json] [--tag N]`: ready for Stages 3 and 4 (registered 5b42734, ranking "
          "script 9a0aac4). Per geometry option (Stage 3) or region arm (Stage 4): S, shadow and material failure rate for d first derivative and d + mix, "
          "configuration 3 as a line, hollow = unranked and 'blocked' from the stage's *_rank.json, the geometry pre-screen under each option; Stage 4 adds "
          "long-range on glossy vs non-glossy images of the 42 and marks the winners. Checks: the rank file's S against results.json; --expect takes the "
          "numbers from the stage's results entry. Stage 3 run on eval/stage3 (pipeline-study f494de3; 2 × 2 layout): a fourth panel puts each option's "
          "pre-screen prediction (m pairs newly relaxed at ρ 0.5: depth 5.3, depth + folds 13.4, full 27.5 %) beside the measured ΔER_m against geometry none "
          "(first derivative +0.8 / +2.6 / +7.1, mix +1.1 / +3.0 / +6.8 points); every S, ΔER_m, pre-screen share and the carry match the entry. Stage 4 "
          "not yet run.",
          "- `slides_mix60.py --eval <folder>`: the loss term for d (mix vs first derivative) per scope in the Stage 2 format. 12-image version drawn from "
          "eval/stage2_all (checked against f9cf5ad, paired ΔS +0.74 [−1.02, +3.16]); the 60-image version is drawn from the re-rank's folder when it is "
          "committed (file names end in _12img / _60img).",
          "- `slides_gloss.py`: from the reflection session's follow-ups (read-only; bf3f69f): split and long-range error, glossy vs non-glossy of the 42, "
          "and d-pair failure by region group with the share split across groups (76 % vs 60 %); plus the labelled comparison (e8fb6a3, "
          "reflection_labels/step1.json): visible-reflection yes rate in failing vs passing pairs, d +0.0 [−10.0, +9.8], i +0.5 [−6.6, +7.6], m +7.7 "
          "[+1.4, +12.8] (unsure as no), and the line: gloss's long-range penalty runs through depth-separated pieces and ISD drift, not visible "
          "reflections. All numbers checked against bf3f69f and e8fb6a3.",
          "- `slides_baselines.py`: configuration 3, all-R, all-L and the selected classic / colour Retinex on val without 084: split error with shadow and "
          "material failure rates side by side; checked against the Retinex results entry.", ""]
    for f in sl:
        d = json.loads(f.read_text())
        for it in d["items"]:
            L += [f"**{it['name']}** ({it['kind']})", "- Files: " + ", ".join(f"`{x.replace('report_assets/', '')}`" for x in it["files"]),
                  f"- Caption: {it['caption']}", "- Sources: " + "; ".join(f"`{x}`" for x in it["sources"]), ""]

# ---- val comparison page
vp = OUT / "sources" / "part_val_page.json"
if vp.exists():
    d = json.loads(vp.read_text())
    it = d["items"][0]
    L += ["## Val comparison page (Stage 6), for Prof. Maxwell", "",
          "- `val_page.py [--long 800 --quality 80]` (da3 env, read-only on pipeline_study): one self-contained HTML file, "
          "`val_page/val_comparison_stage6.html`. The 20 val images (development data since Stage 6; no test image), taiwei_cui_084 marked. "
          "Per image: the tone-mapped input with the shadow / material pairs as an inline-SVG overlay (switchable: d vs configuration 3, c vs "
          "configuration 3, configuration 3's own calls, none; filled = newly failing, white = newly passing), then R, L and the relaxation 1 − w "
          "for configuration 3 (stored 20k val solves, batch_cfg3), d and c (the solves Stage 6 scored: 20k, or 40k where the stability rule continued "
          "the image). R and L share one display divisor per image across the three arms (the 99.5th percentile of the pooled exp(log R), "
          "resp. exp(log L)); 1 − w on one fixed scale [0, 0.95]. Under each row: per-image S, ER_i, ER_m and the changed calls. At the top: the "
          "Stage 6 summary with CIs (val without 084 and val), the arms, and the two-sentence diagnosis.",
          f"- Size {it['extra']['bytes'] / 1e6:.1f} MB (JPEG q 80, long side 800 px, base64 in the page). Checks: every quoted number against the "
          "Stage 6 entry (87f7ae3), the diagnostics (d807f41) and the strength checks (64317e3); per-image S counted from rows.json equals the stored "
          f"per-image S; eligibility identical across arms; {len(d['mismatches'])} mismatches. Sources and SHA-256 in `sources/part_val_page.json`.", ""]

# ---- per-image val exports and the region trade-off figure
if (OUT / "sources" / "part_val_exports.json").exists():
    L += ["### Per-image exports (val comparison page)", "",
          "- `val_pairs_measure.py` (metrics env, run from codebase-pipeline/training with uv): re-runs the evaluator read-only on the "
          "Stage 6 val solves (configuration 3, d, c) and keeps every pair's full record (‖Δ log R‖, ‖Δ log L‖, patch centres). Gate: E, ‖Δ log I‖, "
          "split fraction and eligible / fail at τ 0.10 and 0.30 reproduce rows.json on all 5,667 pair × arm rows, else nothing is written. "
          "Output `val_page/pairs_measured.json`.",
          "- `val_exports.py` (da3): `val_page/per_image/<image>_row.jpg` (the page's row as one composite, numbers printed on it) and "
          "`<image>_pairs.csv` (every annotated pair: type, patch centres, per arm call at τ* 0.30, R and L difference, stored relaxation "
          "from the Stage 0 export, disagreement with configuration 3); `COLUMNS.md` defines the columns. 1,889 pairs over the 20 val images.", ""]
if (OUT / "sources" / "part_region_tradeoff.json").exists():
    L += ["## Region trade-off (report and email)", "",
          "- `region_tradeoff_data.py` (metrics env): ΔS and Δlong-range against d with frozen regions, paired 95% CIs, for every region / "
          "linking arm on the 12 screening images (twelve hard-link variants, four hard links with the lift-only merge guard, two symmetric soft "
          "links, region candidate, candidate + linking), with pipeline_eval.paired on each stage's stored rows.json; on the 12 and on the 11 "
          "without taiwei_cui_075. 52 checks against the stored rank / compare blocks pass. Extra eval folders (the re-issued lift-only soft-link "
          "arms, once scored) are passed by name. Output `sources/region_tradeoff.json`.",
          "- `region_tradeoff.py` (da3): `REG_tradeoff_12img` and `REG_tradeoff_12img_without_075` (slides and report): ΔS against Δlong-range, "
          "error bars = paired CIs, shaded = the registered acceptance region (long-range improves, ΔS ≤ +0.5), numbered points with a key "
          "of plain names. On the 12 no arm is inside; without 075, candidate + linking (Stage 4) is inside at point estimates "
          "(+0.11, −3.05; information only).", ""]

# ---- val pair review
if (OUT / "review" / "val_pairs" / "step2_adke_neel_074.md").exists():
    L += ["## Val pair review (review/val_pairs/)", "",
          "- `review_val_pairs.py` (metrics env): evaluator re-grade of the Stage 6 val solves keeping every thresholded quantity "
          "(pairs_full.json; equal to rows.json on 5,667 rows); step2_adke_neel_074.md (per pair and arm: the quantities and the rule line that "
          "returns fail); step4_counts.md (failing shadow results with R_diff < τ).",
          "- `val_exports.py --csv-only`: the val pair CSVs with E / E_tol / H / H_tol / failed_test per arm, se_tex and H_I, and signed per-channel "
          "d_logR, d_logL, d_logI (B − A); written to val_page/per_image/ and review/val_pairs/.",
          "- `review_crops.py step4b`: newly failing shadow pairs by failed test, with the profile-only margins (step4b_newfail_by_test.md).",
          "- `review_val_profiles.py <stems>` (metrics env) then `review_crops.py crops <stems>`: crop sheets <image>_crops_NN.png (pairs needing "
          "review; input, R, L, 1 − w per arm from the full-resolution solves, nearest-neighbour, segment, band and patches drawn; the "
          "evaluator's profiles with H against tolerance). Done: adke_neel_074, acharya_mrudula_039.", ""]

# ---- continuous-Sobel (arm e) comparison pages
if (OUT / "sources" / "part_e_pages.json").exists():
    L += ['## Continuous-Sobel (arm e) comparison pages, for Prof. Maxwell (e_page/)', '', '- `e_page_arms.py`: the arm registry shared by both scripts: configuration 3, e (e_sobel_cont.g_none.r_frozen), c, c_fuse_q02, e_conf and e_cand. The last two were reserved columns ("solves pending") until their solves were scored (registered 00a702c, scored dcd06b7); they now read eval/e2_val and eval/e2_train, whose configuration 3, c and e rows are checked identical to the ones the pages use. Colours: e_conf #F0E442, e_cand #44AA99 (all arm pairs ≥ 12.6 OKLab ΔE under simulated protan / deutan / tritan vision, ≥ 15.6 for normal vision; names are printed beside every swatch).', "- `e_page_data.py` (metrics env, run from codebase-pipeline/training with uv): pooled S, ER_i, ER_m and paired differences against configuration 3 and against c, using pipeline_eval's scope_block on the stored rows. Val: eval/stage6 (configuration 3, info.e_long, info.c_long) and eval/cfuse_val (c_fuse_q02), for val without 084 and val. Train: eval/stage1_rerank60 (e) and eval/cfuse_train (configuration 3, c, c_fuse_q02), for train 60, the 42 and the 38. Differences against e come from a second scope_block call with e as the reference. 346 checks: every stored S, CI and Δ against configuration 3, c_fuse_q02 − c against eval/cfuse, every e2 pair (e, e_conf, e_cand against configuration 3, c and e: ΔS, ΔER_i, ΔER_m) against eval/e2, per-image S, row identity across folders, the printed numbers of entries 87f7ae3, febbf31, 471aaf2 and dcd06b7, SHA-256 of every eval file against its entry, and eval/e2/tables.md's three tables against the computed numbers and eval/e2's relaxation block. 345 pass; the one failure is the known 471aaf2 lower bound (−5.01 printed, −5.06 stored). Output `sources/e_page_summary.json`.", '- `e_pages.py` (da3): `e_comparison_val.html` (20 val images, 084 marked outside the decision scope), then `e_comparison_train_{1,2,3}of3.html` (60 train images, 20 per file, marked as the selection set). Same generator, layout and display mapping as val_page_cfuse.py. A box at the top states what arm e contains (base detector, material subtraction, weight, geometry, regions, loss). The box also states what e_conf and e_cand change and their registered reading. Solves are the scored ones; e uses its .cap40k solve on the 3 val images Stage 6 continued, and no train image has one; e_conf and e_cand use theirs on the same 3 val images and on amir_adnan_096 (train). Below the pooled summary, the registered eval/e2/tables.md tables (summary with the 42 and the 38 as separate pooled rows, shadow pairs by relaxation band, and the paired differences in a collapsed block) with plain names, decision scope first. Per-row tables compare e_conf and e_cand with configuration 3 and with e. R / L divisors come from configuration 3, e and c, so adding the columns did not change any panel. 0 mismatches. Sources in `sources/part_e_pages.json`.', '']

L += ["## Reproduce", "",
      "From `illumination_edge/report_assets/` (single process each; figures in the `da3` env, which has matplotlib and OpenCV; "
      "the calibration in the metrics env, numpy only):", "",
      "```", "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_a.py   # ... part_h.py",
      "env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python part_i_calibration.py",
      "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_i_figure.py",
      "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python build_readme.py \"<resources line>\"", "```", ""]
(OUT / "README.md").write_text("\n".join(L))
print(f"README: {len(L)} lines, {sum(len(p['items']) for p in parts.values())} items, {len(allmm)} mismatches")
