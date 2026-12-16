"""Figure 12: qualitative R and L on three val images chosen by a stated rule.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig12_qualitative.py \
        [--arms "configuration 3,discrete + confidence,cue fusion q02"] [--dry-run]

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
    "step4_val": dict(results="4c8d5408", rows="d5dcf48c",
                      entry="c0580c0 (the four step arms at the optimum; val scoring)", pin="c0580c0", solves=None),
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


def verify_solve(S, e, run, stem):
    """(path or None, reason). Through Sources.verify_solve for the 7efc2a0 sidecars; the same check for a later sidecar commit."""
    commit = EVALS[e]["solves"]
    if commit is None:
        return None, f"no committed SHA-256 record of eval/{e}'s solve files (EVALS['{e}']['solves'] is None)"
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
            ev[e] = tuple(out)
    return ev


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
                p, why = verify_solve(S, e, run, s)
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
    ap.add_argument("--arms", default="configuration 3,discrete + confidence,cue fusion q02")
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

    # ---------------- per image: solves (every one must verify; nothing is skipped)
    blocks = []
    for k, (d, s) in picks:
        img = S.verify_image(s, C.image_candidates(s))
        rgb = C.read_rgb(img)
        H, W = rgb.shape[:2]
        sols, Sv = {}, {}
        for nme in arms:
            e, run = src[nme]
            p, why = verify_solve(S, e, run, s)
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
                 split_check="all 19 scope images val in split100.json @ annotations-v1.1"))
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
