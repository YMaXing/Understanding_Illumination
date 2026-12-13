"""Assemble <Project>/report_assets/README.md from sources/part_*.json (written by the part scripts)."""
import json
import subprocess
import sys

from ra_common import ARMS, ARM_ORDER, OUT, PROJECT

ORDER = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "I_fig"]
TITLES = {"A": "A. Continuous Sobel base", "B": "B. Colour limits", "C": "C. The six registered negative tests",
          "D": "D. Material detector", "E": "E. Smoothness-weight candidates at pair level", "F": "F. Alignment",
          "G": "G. Illumination ceiling", "H": "H. Regions and linking", "I": "I. Calibration prep (new; registered before computing)"}
parts = {}
for k in ORDER:
    f = OUT / "sources" / f"part_{k}.json"
    if f.exists():
        parts[k] = json.loads(f.read_text())
head = subprocess.run(["git", "-C", str(PROJECT / "codebase-report"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
resources = sys.argv[1] if len(sys.argv) > 1 else ""
cal = json.loads((PROJECT / "pipeline_study" / "manifests" / "calibration.json").read_text())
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
L += ["- **The brief, not a results entry:** it gives the discrete candidate's train i recall at ρ 0.5 as 96.6 %. The stored train value "
      "is 92.79 %; 96.6 % (96.57 %) is its val-without-084 value. Part I therefore fits both, labelled (primary = train 92.79 %, "
      "secondary = 96.6 %), and picks neither for Stage 5.", ""]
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
L += ["", "## Calibration p values (Part I; written to pipeline_study/manifests/calibration.json, nothing adopted)", "",
      "| arm | p (primary: train 92.79 %) | train m FR at p | val w/o 084 m FR at p | val m FR at p | p (secondary: 96.6 %) |", "|---|---|---|---|---|---|"]
for arm, aid in (("dconf", "c_disc_conf"), ("sconf", "d_soft_conf"), ("cont", "e_sobel_cont")):
    f = ires["arms"][arm]["fits"]
    r = f["primary_train_recall"]["readouts"]
    sec = f["secondary_quoted_0.966"]
    L.append(f"| {ARMS[arm]['name']} | {f['primary_train_recall']['p']:.4f} | {r['train']['m_false_relax']['v'] * 100:.1f} % | "
             f"{r['val_without_084']['m_false_relax']['v'] * 100:.1f} % | {r['val']['m_false_relax']['v'] * 100:.1f} % | "
             f"{sec['p']:.4f}{' (bound 4; train recall reaches only ' + format(sec['train_recall_at_p'] * 100, '.2f') + ' %)' if sec['flag'] else ''} |")
c = ires["candidate"]
L += ["", f"Discrete candidate for reference: train m FR {c['train']['m_false_relax']['v'] * 100:.1f} %, val without 084 "
      f"{c['val_without_084']['m_false_relax']['v'] * 100:.1f} %, val {c['val']['m_false_relax']['v'] * 100:.1f} %. "
      f"calibration.json SHA-256 `{ires['calibration_json']['sha256']}`.", ""]

# ---- Retinex addition (retrieval only)
L += ["## Retinex baseline: retrieved, not added (no cached outputs)", "",
      "- **What exists:** two Retinex forms, both evaluation-only reference rows (Phase 6 ruling 5: never used in training).",
      "  - **Classic Retinex:** `metrics/core/retinex.classic_retinex`. Small log-I gradients go to L and the rest to R, then a Poisson "
      "reintegration; threshold 0.005, channel_norm.",
      "    - Picked on train in metrics Checkpoint 8 (3f0d15a) and re-swept on the frozen annotations-v1.1 (65f8c5c); the pick is unchanged.",
      "    - Sweep in `metrics/reference/retinex_sweep.json`: no threshold reaches a mid-range Split; the minimum is the all-R end.",
      "  - **Colour Retinex, the MIT intrinsic-images form** (the \"detector variant\"): `training/training/retinex.py`, built in Phase 7 "
      "(registration 25130fe, results 450678f, branch training).",
      "    - A 4-neighbour log-I link goes to R iff |ΔℓY| > T_Y or ‖Δρ‖₂ > T_ρ; ℓR_Y comes from a Neumann Poisson solve; ℓL is grey.",
      "    - Grid T_Y {0.05, 0.1, 0.2, 0.4} × T_ρ {0.005, 0.01, 0.02, 0.04, ∞}; selected T_Y 0.05 / T_ρ 0.005 (the grid's most-to-R corner).",
      "    - Definitions: METRICS.md \"Phase 7\", Part D.",
      "- **Earlier results** (DECISIONS 2026-11-27 Phase 7 results; `training/outputs/phase7/refs.json`):",
      "  - Split, train / val: trivial 0.4996 / 0.5000; classic Retinex 0.4996 / 0.5000; colour Retinex 0.5068 [0.4989, 0.5140] / "
      "0.5190 [0.5045, 0.5440].",
      "  - All 20 colour configurations are worse than trivial on train.",
      "  - On the Phase 7d region-correct subset, colour Retinex scores 0.504 [0.493, 0.515].",
      "- **Why it was not added:** both forms ran in process inside the grader (`training/tools/grade_refs.py`, "
      "`metrics/tools/retinex_sweep.py`), and only grades were written.",
      "  - No reflectance / illumination maps are cached.",
      "  - No colour-Retinex link (edge) map is cached.",
      "  - The only stored R / L values are samples along pair profiles (`metrics/runs/baselines_*/profiles.npz`), from the "
      "pre-split 100-image baseline runs.",
      "  - The pipeline-study evaluation tool needs full log R / log L maps, and the pair-level AUC needs an edge or relaxation map.",
      "  - As instructed, the addition stops here: nothing was rebuilt or registered, and no baseline row or detector AUC was computed.", ""]

# ---- per part
L += ["## Figures and tables", ""]
for k in ORDER:
    if k not in parts or k == "I_fig":
        continue
    items = parts[k]["items"] + (parts["I_fig"]["items"] if k == "I" and "I_fig" in parts else [])
    srcmap = {s["path"]: s for s in parts[k]["sources"] + (parts["I_fig"]["sources"] if k == "I" and "I_fig" in parts else [])}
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
L += ["## Reproduce", "",
      "From `illumination_edge/report_assets/` (single process each; figures in the `da3` env, which has matplotlib and OpenCV; "
      "the calibration in the metrics env, numpy only):", "",
      "```", "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_a.py   # ... part_h.py",
      "env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python part_i_calibration.py",
      "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_i_figure.py",
      "env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python build_readme.py \"<resources line>\"", "```", ""]
(OUT / "README.md").write_text("\n".join(L))
print(f"README: {len(L)} lines, {sum(len(p['items']) for p in parts.values())} items, {len(allmm)} mismatches")
