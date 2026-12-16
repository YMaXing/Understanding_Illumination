"""Figure 12: qualitative R and L on three val images chosen by a stated rule.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig12_qualitative.py \
        [--arms "configuration 3,discrete + confidence,cue fusion q02 + soft step"] [--dry-run]

Arms: plain names, comma-separated; the first must be "configuration 3" (the reference); the LAST arm is the selecting
arm. "--arms all" means every arm in RUNS. Every arm that can be the final candidate of the pooled rule (the 16 arms of
the deviation's arm list, 9a6d23a @ d05f4ac) is in RUNS, so after the final rule figure 12 is one command:
    ... fig12_qualitative.py --arms "configuration 3,discrete + confidence,<final candidate>"
"--dry-run" renders nothing and writes nothing: for each arm it reports whether its val evaluation exists and is
hash-verified, whether its run id is in that evaluation, and, for each of the 19 decision-scope images, whether its
solve file exists and matches a committed SHA-256 record; it lists everything missing and exits 1 if anything is.
A normal run stops with the same list (SystemExit) if any evaluation, run or solve it needs is missing or not
hash-verified; nothing is skipped silently.

Where each arm's val solves are (or will be): RUNS gives the evaluation folder and run id; RUN_FOLDERS gives the run folder
under <Project>/pipeline_study/runs/<bundle id>[.cap40k]/<stem>/<stem>_optimum.npz for arms solved by the pipeline-study
harness (the 40k continuation, where one exists, is in the .cap40k folder). An evaluation that is not committed yet has
None in EVALS: once its results.json / rows.json SHA-256 prefixes are recorded in a committed DECISIONS.md entry, fill
results / rows / entry / pin; once its scored solve files are listed with SHA-256 in a committed sidecar manifest
(illumination_edge/report_assets/eval_manifests/<folder>.csv, the format of eval_manifests.py @ 7efc2a0), set solves to
that commit.

Second verification route (solves = "reproduce" in EVALS; used for eval/step4_val, whose scored solve files no committed
record lists with a SHA-256): no hash record is invented. The evaluation's results.json / rows.json are verified by their
recorded prefixes (c0580c0), and every value used from them is reproduced against the full-SHA-256 pooled results of the
same scoring (eval/step4/results.json, 85cca65a…, c0580c0): per-image S from rows.json equals results.json's per_image_S
and the val / val-without-084 block S equals the pooled file's. Each solve file (the run folder the evaluation's own record
names; the .cap40k continuation where cap = 40000) is accepted only if its iteration count equals the evaluation's record
and every pair's E recomputed from its log R exactly as the grader does equals the stored E (|dE| <= 1e-9) on every row of
rows.json for that image (see reproduce_solve). The SHA-256 of each such file is recorded as observed, with the check
counts, in report/figures/sources/fig12_qualitative.json; any failure stops the script as before.

Selection rule (stated before the images were looked at): per-image S of the selecting arm minus configuration 3's per-image
S, both from the selecting arm's evaluation results.json (per_image_S), on val without taiwei_cui_084 (the decision scope,
19 images). Images whose per-image S is undefined (no eligible pair of one kind) are left out. Sort by (ΔS, stem name)
ascending: largest gain = first (most negative ΔS), largest loss = last (most positive), median = the image at position
floor((n - 1) / 2) (0-based; the lower median when n is even); ties in ΔS are broken by stem name, alphabetically.

Read-only. Inputs (each hash-checked, see figimg_common.py): the evaluations' results.json / rows.json (SHA-256 prefixes
quoted in DECISIONS.md @ d05f4ac); each solve via the sidecar manifests eval_manifests/<eval>.csv @ 7efc2a0 (the file the
evaluation scored); canonical images against image_sha256 in metrics/annotations/<stem>.json @ annotations-v1.1.
Display: val_page.py's mapping; per image, one R divisor and one L divisor pooled over the arms shown.
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSTEM = "fig12_qualitative"
BAD = "taiwei_cui_084"
REF_RUN = "cfg3.batch20k"
SIDECAR = "illumination_edge/report_assets/eval_manifests/{}.csv"
REPRODUCE = "reproduce"   # EVALS[...]["solves"]: verify each solve by reproducing every stored pair error (reproduce_solve)
E_TOL = 1e-9              # |recomputed E - stored E| allowed on every pair (stored E is the grader's float64, JSON round-trip)
# evaluation folder -> SHA-256 prefixes of results.json and rows.json, the DECISIONS.md entry and the pipeline-study commit
# that record them, and the report-assets commit of the sidecar manifest that lists each scored solve with its SHA-256.
# None = no committed record yet (the script stops with a message naming what is missing).
EVALS = {
    "stage6": dict(results="0cbee1117ae97fe52dc5", rows="ad5f1244ab888099d93d", entry="87f7ae3 (validation, val look 1)",
                   pin="d05f4ac", solves="7efc2a0"),
    "cfuse_val": dict(results="69c91ab7", rows="ec6becd8", entry="471aaf2 (cue fusion at the optimum; val scoring)",
                      pin="d05f4ac", solves="7efc2a0"),
    "cceil_val": dict(results="aadf9e80", rows="e6e44660",
                      entry="20158c6 (+ ceiling contour and + level control at the optimum; val scoring)", pin="d05f4ac", solves="7efc2a0"),
    # results / rows recorded; no committed sidecar manifest lists its solves (7efc2a0 predates it)
    "cfcomb_val": dict(results="a4df977f", rows="5f43a409", entry="771faa6 (combined refit at the optimum; val scoring)",
                       pin="d05f4ac", solves=None),
    # the four soft-step arms of the deviation (9a6d23a); pooled_rule.py @ d05f4ac reads eval/step4_val. results / rows
    # recorded by 8-hex prefixes in c0580c0 (rule re-applied from them at 943b9d6); no committed record lists their val
    # solve files with SHA-256 (no sidecar manifest after 7efc2a0; none on pipeline-study up to c82f9ee)
    # solves="reproduce": the second verification route (no committed file hash; see reproduce_solve)
    "step4_val": dict(results="4c8d5408", rows="d5dcf48c",
                      entry="c0580c0 (the four step arms at the optimum; val scoring)", pin="c0580c0", solves=REPRODUCE,
                      cross=dict(path="step4/results.json",
                                 sha256="85cca65a083ca223b3c1a209bc9bfe1c35b8efc332f40d8affdf23243f14056e",
                                 runs={"cfg3.batch20k": "cfg3", "c_long": "c"})),
}
RUNS = {  # plain name -> list of (evaluation folder, run id); the first that verifies is used
    "configuration 3": [("cfuse_val", "cfg3.batch20k"), ("stage6", "cfg3.batch20k")],
    "discrete + confidence": [("cfuse_val", "c_long"), ("stage6", "info.c_long")],
    "cue fusion q02": [("cfuse_val", "c_fuse_q02")],
    "cue fusion q05": [("cfuse_val", "c_fuse_q05")],
    "cue fusion q10": [("cfuse_val", "c_fuse_q10")],
    "soft step + confidence": [("stage6", "final.d_long")],
    "Sobel continuous": [("stage6", "info.e_long")],
    # stage6's info.cand_long is the region candidate (bundle d_soft_conf.g_none.r_cand; pooled_rule.py @ d05f4ac); the
    # 6384b94 table had it under "discrete candidate", which has no val run
    "soft step + confidence, candidate regions": [("stage6", "info.cand_long")],
    "soft step + confidence, mixed loss": [("stage6", "d_soft_conf.g_none.r_frozen.l_mix")],
    "discrete + confidence + ceiling contour": [("cceil_val", "cceil")],
    "discrete + confidence + level control": [("cceil_val", "clvl")],
    "combined refit q02": [("cfcomb_val", "c_fcomb_q02")],
    "combined refit q05": [("cfcomb_val", "c_fcomb_q05")],
    # the four soft-step arms (deviation 9a6d23a; run ids as pooled_rule.py @ d05f4ac)
    "Sobel soft step r0 0.5, k 8": [("step4_val", "e_step_r05_k08")],
    "cue fusion q02 + soft step": [("step4_val", "c_fuse_q02_step")],
    "combined refit q02 + soft step": [("step4_val", "c_fcomb_q02_step")],
    "combined refit q05 + soft step": [("step4_val", "c_fcomb_q05_step")],
}
RUN_FOLDERS = {  # plain name -> bundle id of its val run folder in <Project>/pipeline_study/runs (harness-solved arms)
    "cue fusion q02": "c_fuse_q02.g_none.r_frozen", "cue fusion q05": "c_fuse_q05.g_none.r_frozen",
    "cue fusion q10": "c_fuse_q10.g_none.r_frozen",
    "discrete + confidence + ceiling contour": "c_ceil.g_none.r_frozen", "discrete + confidence + level control": "c_lvl.g_none.r_frozen",
    "combined refit q02": "c_fcomb_q02.g_none.r_frozen", "combined refit q05": "c_fcomb_q05.g_none.r_frozen",
    "Sobel soft step r0 0.5, k 8": "e_step_r05_k08.g_none.r_frozen", "cue fusion q02 + soft step": "c_fuse_q02_step.g_none.r_frozen",
    "combined refit q02 + soft step": "c_fcomb_q02_step.g_none.r_frozen", "combined refit q05 + soft step": "c_fcomb_q05_step.g_none.r_frozen",
}
ALIASES = {"+ level control": "discrete + confidence + level control", "+ ceiling contour": "discrete + confidence + ceiling contour"}
SHORT = {"discrete + confidence": "discrete\n+ confidence", "soft step + confidence": "soft step\n+ confidence", "configuration 3": "configuration 3\n",
         "cue fusion q02": "cue fusion\nq02", "cue fusion q05": "cue fusion\nq05", "cue fusion q10": "cue fusion\nq10",
         "Sobel continuous": "Sobel\ncontinuous", "soft step + confidence, candidate regions": "soft step + confidence,\ncandidate regions",
         "soft step + confidence, mixed loss": "soft step + confidence,\nmixed loss",
         "discrete + confidence + ceiling contour": "discrete + confidence\n+ ceiling contour",
         "discrete + confidence + level control": "discrete + confidence\n+ level control",
         "combined refit q02": "combined\nrefit q02", "combined refit q05": "combined\nrefit q05",
         "Sobel soft step r0 0.5, k 8": "Sobel soft step\nr0 0.5, k 8", "cue fusion q02 + soft step": "cue fusion q02\n+ soft step",
         "combined refit q02 + soft step": "combined refit\nq02 + soft step", "combined refit q05 + soft step": "combined refit\nq05 + soft step"}


def sidecar_rows(commit, e):
    return list(csv.DictReader(io.StringIO(C.git_show(f"{commit}:{SIDECAR.format(e)}"))))


# ---------------------------------------------------------------------------------------------------------------
# Second verification route (EVALS[e]["solves"] == REPRODUCE), for scored solves that no committed record lists with a
# SHA-256. No hash record is invented: the solve file is accepted only if every pair error E stored in the evaluation's
# rows.json (itself hash-verified) is reproduced from the file's log R, and its iteration count equals the evaluation's.
# E is recomputed exactly as the grader (metrics/core @ annotations-v1.1: io.load_image / validity_mask,
# patches.patch_index / patch_median, pair_metrics.measure_pred / kind_of, profiles.channel_norm; loader hooks
# illumination_edge/common.py load_rgb / log_rgb per metrics/config.yaml):
#   I = the canonical uint16 RGB image; lI = log(max(I, 1)) (float64); valid = every channel > 0 and < 65000 DN;
#   patch = the square (2r + 1)^2 around (x, y), in-bounds pixels; P = per-channel np.median over its valid pixels;
#   dI = P_B(lI) - P_A(lI), dR = P_B(lR) - P_A(lR), dL = dI - dR; E = RMS over channels of dR for the R-flat kinds
#   (i, s_random, s_targeted, d_R), of dL for the L-flat kinds (m, d_L), NaN otherwise.
#   (A patch with fewer than 70 % valid pixels makes the pair ineligible; its E is still stored and checked.)
R_FLAT, L_FLAT = {"i", "s_random", "s_targeted", "d_R"}, {"m", "d_L"}
_IMG = {}
REPRO = {}   # (eval, run, stem) -> check record (written to the sources file)


def kind_of(p):
    t = p["type"]
    if t == "s":
        return f"s_{p['pool']}"
    if t == "d":
        lab = {"same", "different"}
        if p["material"] in lab and p["illumination"] in lab:
            if p["material"] == "same":
                return "d_R"
            if p["illumination"] == "same":
                return "d_L"
        return "d_unscored"
    return t


def grader_image(S, stem):
    if stem not in _IMG:
        import cv2
        p = S.verify_image(stem, C.image_candidates(stem))
        I = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        assert I is not None and I.ndim == 3 and I.shape[2] == 3 and I.dtype == np.uint16, p
        I = np.ascontiguousarray(I[..., ::-1])
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid = np.all(I > 0, axis=-1) & np.all(I < 65000, axis=-1)
        _IMG[stem] = (lI, valid)
    return _IMG[stem]


def _patch_idx(valid, e):
    r = int(e["r"])
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    rr, cc = int(e["y"]) + dy.ravel(), int(e["x"]) + dx.ravel()
    H, W = valid.shape
    inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    rr, cc = rr[inb], cc[inb]
    v = valid[rr, cc]
    return rr[v], cc[v], len(d) ** 2


def _pmed(X, idx):
    return np.median(X[idx[0], idx[1]], axis=0) if len(idx[0]) else np.full(X.shape[-1], np.nan)


def pair_E(lI, valid, lR, pair):
    iA, iB = _patch_idx(valid, pair["A"]), _patch_idx(valid, pair["B"])
    dI = _pmed(lI, iB) - _pmed(lI, iA)
    dR = _pmed(lR, iB) - _pmed(lR, iA)
    dL = dI - dR
    cn = lambda v: float(np.sqrt(np.mean(np.square(np.asarray(v, float)))))
    k = kind_of(pair)
    E = cn(dR) if k in R_FLAT else (cn(dL) if k in L_FLAT else float("nan"))
    ok = len(iA[0]) / iA[2] >= 0.70 and len(iB[0]) / iB[2] >= 0.70
    return k, E, ok


def arm_of_run(e, run):
    hit = [n for n, lst in RUNS.items() if (e, run) in lst]
    assert len(hit) == 1, (e, run, hit)
    return hit[0]


def reproduce_solve(S, e, run, stem, ev):
    """(path or None, reason). The second route: the evaluation's own record names the file (checks[run][stem]: file,
    it, cap); it must resolve to this arm's run folder (the .cap40k continuation when cap = 40000), its optimum.json
    iteration count must equal checks' it, and every row of rows[run][stem] must be reproduced (|dE| <= E_TOL; NaN
    stored -> NaN recomputed; kind equal; patch validity consistent with eligibility)."""
    if ev is None or e not in ev:
        return None, f"eval/{e}: evaluation not verified (route {REPRODUCE} needs its rows.json)"
    res, rows = ev[e]
    nme = arm_of_run(e, run)
    if nme not in RUN_FOLDERS:
        return None, f"{nme}: no run folder in RUN_FOLDERS (route {REPRODUCE})"
    chk = res["checks"][run].get(stem)
    if chk is None or stem not in rows[run]:
        return None, f"eval/{e} {run} {stem}: not in the evaluation's checks / rows"
    folder = RUN_FOLDERS[nme] + (".cap40k" if chk["cap"] == 40000 else "")
    p = C.PS / "runs" / folder / stem / f"{stem}_optimum.npz"
    if not p.exists():
        return None, f"eval/{e} {run} {stem}: {C.rel(p)} missing"
    rec_file = Path(chk["file"])
    link = "exists" if rec_file.exists() else "absent"
    if rec_file.exists() and rec_file.resolve() != p.resolve():
        return None, f"eval/{e} {run} {stem}: the evaluation's file {chk['file']} resolves to {rec_file.resolve()}, not {p}"
    oj = json.loads((p.parent / f"{stem}_optimum.json").read_text())
    if oj["it"] != chk["it"] or oj.get("cap", chk["cap"]) != chk["cap"]:
        return None, f"eval/{e} {run} {stem}: iterations {oj['it']} (cap {oj.get('cap')}) != evaluation's {chk['it']} (cap {chk['cap']})"
    h = C.sha256(p)
    with np.load(p) as z:
        lR = z["log_R"].astype(np.float64)
    lI, valid = grader_image(S, stem)
    if lR.shape != lI.shape:
        return None, f"eval/{e} {run} {stem}: log R shape {lR.shape} != image {lI.shape}"
    pairs = {q["id"]: q for q in C.annotation(stem)["pairs"]}
    n = dict(rows=0, eligible_030=0, eligible_010=0, finite_E=0, nan_E=0, exact=0)
    worst, bad = 0.0, []
    for row in rows[run][stem]:
        q = pairs.get(row["id"])
        if q is None or q.get("used_in_loss"):
            bad.append(f"{row['id']}: no such scored pair in the annotation")
            continue
        k, E, patch_ok = pair_E(lI, valid, lR, q)
        Es = row["E"]
        n["rows"] += 1
        n["eligible_030"] += bool(row["el0.30"])
        n["eligible_010"] += bool(row["el0.10"])
        if k != row["kind"]:
            bad.append(f"{row['id']}: kind {k} != stored {row['kind']}")
        if (row["el0.30"] or row["el0.10"]) and not patch_ok:
            bad.append(f"{row['id']}: eligible but a patch is under 70 % valid")
        if Es is None or not np.isfinite(Es):
            n["nan_E"] += 1
            if np.isfinite(E):
                bad.append(f"{row['id']}: stored E {Es}, recomputed {E!r}")
            continue
        n["finite_E"] += 1
        d = abs(E - Es)
        worst = max(worst, d)
        n["exact"] += E == Es
        if not d <= E_TOL:
            bad.append(f"{row['id']} ({row['kind']}, eligible {row['el0.30']}): stored E {Es!r}, recomputed {E!r}, |dE| {d:.3g}")
    ok = not bad
    REPRO[(e, run, stem)] = dict(eval=e, run=run, stem=stem, file=C.rel(p), sha256_observed=h, iterations=oj["it"], cap=chk["cap"],
                                 iterations_recorded=chk["it"], evaluation_file=chk["file"], evaluation_file_link=link,
                                 counts=n, max_abs_dE=worst, tolerance=E_TOL, passed=ok, failures=bad[:20])
    S._add(p, h, f"no committed file hash; verified by reproducing every pair's stored E in eval/{e}/rows.json "
                 f"(prefix {EVALS[e]['rows']}, {C.DEC} @ {EVALS[e]['pin']}): {n['rows']} rows, {n['eligible_030']} eligible at τ* 0.30, "
                 f"{n['finite_E']} finite E ({n['exact']} bit-equal), max |dE| {worst:.3g}; iterations {oj['it']} = evaluation's {chk['it']}", ok,
           route=REPRODUCE)
    print(f"  reproduce {run} {stem}: {n} max |dE| {worst:.3g} it {oj['it']}/{chk['it']} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        return None, f"eval/{e} {run} {stem}: {len(bad)} pair(s) not reproduced; first: {bad[0]}"
    return p, None


def verify_solve(S, e, run, stem, ev=None):
    """(path or None, reason). Through Sources.verify_solve for the 7efc2a0 sidecars; the same check for a later sidecar
    commit; reproduce_solve for the second route."""
    commit = EVALS[e]["solves"]
    if commit is None:
        return None, f"no committed SHA-256 record of eval/{e}'s solve files (EVALS['{e}']['solves'] is None)"
    if commit == REPRODUCE:
        return reproduce_solve(S, e, run, stem, ev)
    if commit == C.SIDECAR_COMMIT:
        p = S.verify_solve(e, run, stem)
        return (p, None) if p is not None else (None, f"eval/{e} {run} {stem}: no sidecar row, file missing or SHA-256 mismatch ({SIDECAR.format(e)} @ {commit})")
    try:
        rows = sidecar_rows(commit, e)
    except Exception:  # noqa: BLE001
        return None, f"{SIDECAR.format(e)} not found @ {commit}"
    hit = [r for r in rows if r["eval"] == e and r["run"] == run and r["stem"] == stem]
    if not hit:
        return None, f"eval/{e} {run} {stem}: no row in {SIDECAR.format(e)} @ {commit}"
    p = Path(hit[0]["real_path"].replace("<Project>", str(C.PROJECT)))
    if not p.exists():
        return None, f"eval/{e} {run} {stem}: {C.rel(p)} missing"
    h = C.sha256(p)
    ok = h == hit[0]["sha256"]
    S._add(p, h, f"{SIDECAR.format(e)} @ {commit} (eval {e}, run {run})", ok)
    return (p, None) if ok else (None, f"eval/{e} {run} {stem}: SHA-256 mismatch against {SIDECAR.format(e)} @ {commit}")


def load_evals(S, names, missing):
    """Verify and load each evaluation the arms need (EVALS order). Returns {folder: (results, rows)}; appends to missing."""
    need = [e for e in EVALS if any(e == x for n in names for x, _ in RUNS[n])]
    ev = {}
    for e in need:
        rec = EVALS[e]
        d = C.PS / "eval" / e
        files = [d / "results.json", d / "rows.json"]
        if not all(f.exists() for f in files):
            missing.append(f"eval/{e}: {', '.join(f.name for f in files if not f.exists())} missing ({C.rel(d)})")
            continue
        if not (rec["results"] and rec["rows"] and rec["entry"] and rec["pin"]):
            missing.append(f"eval/{e}: files exist but no committed SHA-256 record (EVALS['{e}'] not filled; needs the DECISIONS.md entry "
                           "on pipeline-study that records the results.json / rows.json SHA-256)")
            continue
        out = []
        for f, pre in zip(files, (rec["results"], rec["rows"])):
            h = C.sha256(f)
            ok = h.startswith(pre) and pre in C.git_show(f"{rec['pin']}:{C.DEC}")
            S._add(f, h, f"{C.DEC} @ {rec['pin']}, entry {rec['entry']} (prefix {pre})", ok, recorded_prefix=pre)
            if not ok:
                missing.append(f"eval/{e}/{f.name}: SHA-256 {h[:12]}… does not match the recorded prefix {pre} ({C.DEC} @ {rec['pin']})")
            out.append(json.loads(f.read_text()) if ok else None)
        if all(o is not None for o in out):
            if rec.get("cross") and not cross_check(S, e, rec, out, missing):
                continue
            ev[e] = tuple(out)
    return ev


CROSS = {}


def cross_check(S, e, rec, out, missing):
    """The 8-hex-prefix evaluation (route REPRODUCE) against the full-SHA-256 pooled results of the same scoring
    (EVALS[e]['cross']): per run, the per-image S recomputed from rows.json (pipeline_eval's per_image / stats, copy in
    scripts/report_tables/U_rule_guards_by_scope.py) must equal results.json's per_image_S on every val image, and the
    block S on val without 084 and val 20 must equal the pooled file's blocks (exact float equality)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report_tables"))
    import U_rule_guards_by_scope as U  # noqa: E402  (pipeline_eval @ d05f4ac copy; main() not called)
    cr = rec["cross"]
    f = C.PS / "eval" / cr["path"]
    h = C.sha256(f)
    ok = h == cr["sha256"] and cr["sha256"] in C.git_show(f"{rec['pin']}:{C.DEC}")
    S._add(f, h, f"{C.DEC} @ {rec['pin']}, entry {rec['entry']} (full SHA-256)", ok)
    if not ok:
        missing.append(f"eval/{cr['path']}: SHA-256 {h[:12]}… does not match its full record ({C.DEC} @ {rec['pin']})")
        return False
    pooled = json.loads(f.read_text())
    res, rows = out
    v20 = res["scopes"]["val"]["images"]
    v19 = res["scopes"]["val_without_084"]["images"]
    fails, n = [], dict(per_image_S=0, block_S=0)
    for run in res["runs"]:
        prun = cr["runs"].get(run, run)
        for s_ in v20:
            st = res["per_image_S"][s_]["S"][run]
            S1 = U.stats(U.per_image(rows[run], [s_]).sum(0))["S"]
            S1 = None if not np.isfinite(S1) else float(S1)
            n["per_image_S"] += 1
            if st != S1:
                fails.append(f"{run} {s_}: per_image_S {st} != recomputed {S1}")
        for sc, im in (("val_without_084", v19), ("val20", v20)):
            if pooled["blocks"][sc]["images"] != im:
                fails.append(f"{sc}: image lists differ")
                continue
            b = pooled["blocks"][sc]["runs"].get(prun)
            if b is None:
                fails.append(f"{prun} not in {cr['path']} blocks[{sc}]")
                continue
            n["block_S"] += 1
            if float(U.stats(U.per_image(rows[run], im).sum(0))["S"]) != b["S"]["value"]:
                fails.append(f"{run} {sc}: block S differs from {cr['path']}")
    CROSS[e] = dict(file=C.rel(f), sha256=h, counts=n, passed=not fails, failures=fails[:20])
    print(f"cross-check eval/{e} against eval/{cr['path']}: {n} -> {'OK' if not fails else 'FAIL'}")
    if fails:
        missing.append(f"eval/{e}: {len(fails)} value(s) do not reproduce against eval/{cr['path']}; first: {fails[0]}")
        return False
    return True


def resolve(names, ev, missing):
    src = {}
    for n in names:
        for e, run in RUNS[n]:
            if e in ev and run in ev[e][1]:
                src[n] = (e, run)
                break
        else:
            have = [f"eval/{e} {r}" for e, r in RUNS[n]]
            if any(e in ev for e, _ in RUNS[n]):
                missing.append(f"{n}: run not in its verified evaluation ({'; '.join(have)})")
            else:
                missing.append(f"{n}: no verified evaluation ({'; '.join(have)})")
    return src


def run_folder_status(n, stems):
    b = RUN_FOLDERS.get(n)
    if b is None:
        return None
    base = C.PS / "runs"
    have = [s for s in stems if (base / b / s / f"{s}_optimum.npz").exists()]
    c40 = [s for s in stems if (base / f"{b}.cap40k" / s / f"{s}_optimum.npz").exists()]
    return dict(folder=f"pipeline_study/runs/{b}[.cap40k]/<stem>/<stem>_optimum.npz", n_20k=len(have), n_40k=len(c40), n=len(stems),
                absent=[s for s in stems if s not in have])


def dry_run(arms):
    S = C.Sources(FIGSTEM)
    missing = []
    ev = load_evals(S, arms, missing)
    src = resolve(arms, ev, missing)
    split = json.loads(C.git_show(f"{C.ANN_TAG}:metrics/splits/split100.json"))["images"]
    scope = sorted(r["stem"] for r in split if r["split"] == "val" and r["stem"] != BAD)
    assert len(scope) == 19
    print(f"dry run: {len(arms)} arms; decision scope = the 19 val images without {BAD} (from split100.json @ {C.ANN_TAG})")
    for n in arms:
        st = run_folder_status(n, scope)
        line = f"- {n}: " + ", ".join(f"eval/{e} {r}" for e, r in RUNS[n])
        if n in src:
            e, run = src[n]
            bad = []
            for s in scope:
                p, why = verify_solve(S, e, run, s, ev)
                if p is None:
                    bad.append(why)
            line += f" -> using eval/{e} {run}; solves verified {19 - len(bad)}/19"
            if bad:
                missing.append(f"{n}: {len(bad)} of 19 scope solves not hash-verified; first: {bad[0]}")
        else:
            line += " -> evaluation or run not available"
        if st:
            line += f"; run folder {st['folder']}: 20k {st['n_20k']}/19, 40k continuation {st['n_40k']}/19"
            if st["absent"]:
                line += f" (20k absent: {', '.join(st['absent'][:4])}{' …' if len(st['absent']) > 4 else ''})"
        print(line)
    print("MISSING:" if missing else "nothing missing")
    for m in missing:
        print(f"  - {m}")
    return 1 if missing else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="configuration 3,discrete + confidence,cue fusion q02 + soft step")
    ap.add_argument("--dry-run", action="store_true", help="check evaluations, runs and solve records; render nothing")
    a = ap.parse_args()
    arms = list(RUNS) if a.arms.strip() == "all" else [ALIASES.get(s.strip(), s.strip()) for s in a.arms.split(",") if s.strip()]
    assert arms[0] == "configuration 3" and len(arms) >= 2, "first arm must be configuration 3"
    for n in arms:
        FS.arm(n)
        if n not in RUNS:
            raise SystemExit(f"arm {n!r} has no evaluation run in RUNS; add it (see the docstring)")
    if a.dry_run:
        raise SystemExit(dry_run(arms))
    FS.setup()
    S = C.Sources(FIGSTEM)

    missing = []
    ev = load_evals(S, arms, missing)
    src = resolve(arms, ev, missing)
    if missing:
        raise SystemExit("fig12: cannot draw; missing or not hash-verified:\n  - " + "\n  - ".join(missing)
                         + "\n(run with --dry-run for the full report)")

    # ---------------- selection
    sel_arm = arms[-1]
    e_sel, run_sel = src[sel_arm]
    res = ev[e_sel][0]
    ref_run = REF_RUN
    assert res["ref"] == ref_run
    scope = res["scopes"]["val_without_084"]["images"]
    assert len(scope) == 19 and BAD not in scope
    for s in scope:
        assert C.split_of(s) == "val"
    dS, undefined = [], []
    for s in scope:
        a_, r_ = res["per_image_S"][s]["S"][run_sel], res["per_image_S"][s]["S"][ref_run]
        if a_ is None or r_ is None:
            undefined.append(s)
            continue
        d = a_ - r_
        st = res["per_image_S"][s].get("dS", {}).get(run_sel)
        assert st is None or abs(st - d) < 1e-9, (s, st, d)  # self-check against the stored per-image ΔS
        dS.append((d, s))
    dS.sort()
    n = len(dS)
    picks = [("largest gain", dS[0]), ("median", dS[(n - 1) // 2]), ("largest loss", dS[-1])]
    print(f"selecting arm {sel_arm} ({e_sel}:{run_sel}); n {n}; undefined {undefined}")
    for k, (d, s) in picks:
        print(f"  {k:13s} {s}  ΔS {d:+.4f}")
    # configuration 3's per-image S in the selecting evaluation equals the validation's (stage6) where both are loaded
    if "stage6" in ev and e_sel != "stage6":
        for d, s in dS:
            assert ev["stage6"][0]["per_image_S"][s]["S"][ref_run] == res["per_image_S"][s]["S"][ref_run], s
    # ... and equals it in the evaluation configuration 3's panels are drawn from
    e_ref, r_ref = src["configuration 3"]
    for d, s in dS:
        assert ev[e_ref][0]["per_image_S"][s]["S"][r_ref] == res["per_image_S"][s]["S"][ref_run], (s, e_ref)

    # ---------------- per image: solves (every one must verify; nothing is skipped)
    blocks = []
    for k, (d, s) in picks:
        img = S.verify_image(s, C.image_candidates(s))
        rgb = C.read_rgb(img)
        H, W = rgb.shape[:2]
        sols, Sv = {}, {}
        for nme in arms:
            e, run = src[nme]
            p, why = verify_solve(S, e, run, s, ev)
            if p is None:
                raise SystemExit(f"fig12: cannot draw {s} / {nme}: {why}")
            chk = ev[e][0]["checks"][run][s]
            oj = json.loads((p.parent / f"{s}_optimum.json").read_text())
            assert oj["it"] == chk["it"], (s, nme, oj["it"], chk["it"])
            sols[nme] = C.load_solve(p)
            assert sols[nme][0].shape[:2] == (H, W)
            Sv[nme] = ev[e][0]["per_image_S"][s]["S"][run]
        pR, pL = C.pooled_divisors(list(sols.values()))
        blocks.append(dict(kind=k, stem=s, dS=d, H=H, W=W, inp=C.show_input(rgb), sols=sols, S=Sv, pR=pR, pL=pL))

    # ---------------- figure: one row per image; columns input | R per arm | L per arm; row label at the left
    na = len(arms)
    ncol = 1 + 2 * na
    nl = max(SHORT.get(nm, nm).count("\n") + 1 for nm in arms)
    cw, gap, sep, left, top_t, rowgap = 0.74, 0.03, 0.08, 0.98, 0.58 + 0.1 * max(nl - 2, 0), 0.20
    hs = [cw * b["H"] / b["W"] for b in blocks]
    fw = left + 0.05 + ncol * cw + (ncol - 1) * gap + 2 * sep
    fh = top_t + sum(hs) + rowgap * len(blocks)
    fig = plt.figure(figsize=(fw, fh))
    y = fh - top_t
    for bi, b in enumerate(blocks):
        h = hs[bi]
        y -= h
        cells = [("input", b["inp"], None)]
        cells += [("R", C.tone(b["sols"][nm][0], b["pR"]), nm) for nm in arms if nm in b["sols"]]
        cells += [("L", C.tone(b["sols"][nm][1], b["pL"]), nm) for nm in arms if nm in b["sols"]]
        x = left
        for j, (lab, im, nm) in enumerate(cells):
            if j in (1, 1 + na):
                x += sep
            ax = fig.add_axes([x / fw, y / fh, cw / fw, h / fh])
            x += cw + gap
            ax.imshow(im, interpolation="lanczos")
            C.clean(ax)
            if nm is not None:
                C.arm_rule(ax, nm)
            if bi == 0:
                ax.set_title("input" if nm is None else f"{lab}\n{SHORT.get(nm, nm)}", fontsize=6.3, pad=4)
            if nm is not None and lab == "R":
                ax.text(0.5, -0.025, f"S {b['S'][nm]:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=5.6)
        d = f"{b['dS']:+.2f}".replace("-", "−")
        fig.text((left - 0.07) / fw, (y + h / 2) / fh, f"{b['kind']}\n{b['stem']}\nΔS {d}", ha="right", va="center",
                 fontsize=6.0, linespacing=1.35)
        y -= rowgap
    out = FS.save(fig, FIGSTEM)
    S.write(dict(arms=arms, sources_per_arm={k: f"eval/{e}:{r}" for k, (e, r) in src.items()}, selecting_arm=sel_arm,
                 rule="ΔS = per-image S (selecting arm) − per-image S (configuration 3), val without 084, images with defined S; "
                      "sort (ΔS, stem) ascending; gain = first, loss = last, median = index floor((n-1)/2)",
                 n_ranked=n, undefined=undefined, ranking=[dict(stem=s, dS=d) for d, s in dS],
                 picks=[dict(kind=k, stem=s, dS=d) for k, (d, s) in picks],
                 per_image_S={b["stem"]: b["S"] for b in blocks},
                 display={b["stem"]: dict(p_R=b["pR"], p_L=b["pL"]) for b in blocks},
                 split_check="all 19 scope images val in split100.json @ annotations-v1.1",
                 solve_routes={nm: ("sidecar manifest @ " + EVALS[src[nm][0]]["solves"]) if EVALS[src[nm][0]]["solves"] != REPRODUCE
                               else "reproduced (no committed file hash): every pair's stored E in the evaluation's rows.json "
                                    "recomputed from the solve's log R, |dE| <= 1e-9, and the iteration count equal to the "
                                    "evaluation's record" for nm in arms},
                 reproduction_route=dict(
                     rule="E recomputed as the grader (metrics/core @ annotations-v1.1): lI = log(max(I, 1)); valid = every channel "
                          "> 0 and < 65000 DN; square (2r+1)^2 patch, per-channel median over valid in-bounds pixels; E = RMS over "
                          "channels of dR (kinds i, s_random, s_targeted, d_R) or dL = dI - dR (kinds m, d_L); NaN otherwise. "
                          "Every row of rows[run][stem] checked (|dE| <= 1e-9; NaN -> NaN; kind equal; eligible rows have both "
                          "patches >= 70 % valid); optimum.json it == results.json checks[run][stem].it; the file the evaluation "
                          "recorded (checks.file, a symlink farm) resolves to the run folder used.",
                     cross_checks=CROSS,
                     solves=[v for v in REPRO.values()],
                     totals=dict(images=len({k[2] for k in REPRO}), solves=len(REPRO),
                                 rows=sum(v["counts"]["rows"] for v in REPRO.values()),
                                 eligible_030=sum(v["counts"]["eligible_030"] for v in REPRO.values()),
                                 finite_E=sum(v["counts"]["finite_E"] for v in REPRO.values()),
                                 bit_equal=sum(v["counts"]["exact"] for v in REPRO.values()),
                                 max_abs_dE=max([v["max_abs_dE"] for v in REPRO.values()], default=None),
                                 all_passed=all(v["passed"] for v in REPRO.values())))))
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
