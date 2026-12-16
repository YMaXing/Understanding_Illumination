#!/usr/bin/env python3
"""Report tables, item S (owner ruling: "accepted as a recomputation"): re-run the committed 084 ISD diagnostic
illumination_edge/report_assets/isd084_diag.py @ b1e375d (report-assets; with its ra_common.py as of b1e375d) and write
its outputs (README.md, numbers.json, pairs.csv) into <codebase-report>/report/derived/isd084/, together with
manifest.json and MANIFEST.md giving the script path @ hash, every input's path and SHA-256 (raw images, ISD maps in the
configuration 3 batch bundles, configuration 3 solves, pair files) and the SHA-256 match against the uncommitted
originals in <Project>/report_assets/review/isd084/ (read only; never modified).

Also derives (item S, ruling 4a) the 084 shadow-pair failures per arm for each pair group, from the re-run pairs.csv,
with a self-check against numbers.json line_failures and against the 084 totals implied by DECISIONS df8e584
(val 20 - val without 084: 121 - 66, 137 - 74, 159 - 92).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python S_isd084_commit.py <scratch_dir>

<scratch_dir> receives only the extracted copy of the committed code. Val images only; no test image is read.
The diagnostic's Part bookkeeping write (report_assets/sources/part_isd084.json) and folder creation are disabled.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJ = PP.root("project")
REPO = PP.legacy("codebase")
PIN = "b1e375d"
CODE_PATHS = ["illumination_edge/report_assets/isd084_diag.py", "illumination_edge/report_assets/ra_common.py"]
DEST = PP.REPO / "report" / "derived" / "isd084"
ORIG = PP.root("report_assets") / "review" / "isd084"
ANN_TAG = "annotations-v1.1"
STEM084 = "taiwei_cui_084"
# 084 totals from DECISIONS df8e584 (report-assets 4b68b92): failing shadow pairs, val 20 and val without 084
DF8E584 = {"cfg3": (121, 66), "c": (137, 74), "d": (159, 92)}
ARM = {"cfg3": "configuration 3", "c": "discrete + confidence", "d": "soft step + confidence"}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*a, text=True):
    return subprocess.run(["git", "-C", str(REPO), *a], check=True, capture_output=True, text=text).stdout


def mtime(p):
    return datetime.fromtimestamp(os.stat(p).st_mtime).astimezone().isoformat(timespec="seconds")


def main():
    scratch = Path(sys.argv[1]).resolve()
    code = scratch / "code_b1e375d"
    code.mkdir(parents=True, exist_ok=True)
    code_info = []
    for cp in CODE_PATHS:
        src = git("show", f"{PIN}:{cp}", text=False)
        (code / Path(cp).name).write_bytes(src)
        last = git("log", "-1", "--format=%h %ad", "--date=iso", PIN, "--", cp).strip()
        code_info.append(dict(path=cp, commit=PIN, blob=git("rev-parse", f"{PIN}:{cp}").strip(), sha256=sha_bytes(src), last_change=last))
        print(f"code {cp} @ {PIN}: blob {code_info[-1]['blob']} sha256 {code_info[-1]['sha256']} (last change {last})")
    sys.path.insert(0, str(code))
    rc = importlib.import_module("ra_common")

    class ReadOnlyPart(rc.Part):
        def __init__(self, part, title):  # no folder creation under report_assets
            self.part, self.title = part, title
            self.sources, self.items, self.mismatches, self.notes = {}, [], [], []

        def write(self):  # no report_assets/sources/part_isd084.json write
            print("diagnostic mismatches:", self.mismatches)

    rc.Part = ReadOnlyPart
    m = importlib.import_module("isd084_diag")
    m.Part = ReadOnlyPart
    m.DEST = DEST
    m.main()

    # ---------------- inputs (every file the diagnostic reads, plus each image's configuration 3 solve)
    PS = PP.root("pipeline_study")
    res = json.loads((PS / "eval" / "stage6" / "results.json").read_text())
    val = res["scopes"]["val"]["images"]
    assert len(val) == 20
    tag_commit = git("rev-parse", f"{ANN_TAG}^{{commit}}").strip()
    inputs = dict(shared=[], per_image={})
    for p, role in ((PS / "eval" / "stage6" / "results.json", "Stage 6 (validation) results: val image list; SHA-256 recorded in DECISIONS 87f7ae3 (prefix 0cbee1117ae97fe52dc5)"),
                    (PS / "eval" / "stage6" / "rows.json", "validation per-pair rows: eligible / fail at tau 0.30 for configuration 3 (cfg3.batch20k), soft step + confidence (final.d_long), discrete + confidence (info.c_long); SHA-256 recorded in DECISIONS 87f7ae3 (prefix ad5f1244ab888099d93d)"),
                    (PP.root("report_assets") / "review" / "val_pairs" / "pairs_full.json", "evaluator re-grade, stored patch medians PA_I / PB_I (gate); SHA-256 recorded in DECISIONS df8e584 (report-assets)")):
        inputs["shared"].append(dict(path=str(p), role=role, sha256=sha(p)))
    for stem in val:
        opt = PS / "runs" / "d_soft_conf.g_none.r_frozen" / stem / f"{stem}_optimum.json"
        img = Path(json.loads(opt.read_text())["inputs"]["image"])
        cdir = REPO / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3" / stem
        bundle = cdir / "bundle" / f"{stem}.npz"
        solve = cdir / f"{stem}_optimum.npz"
        ann_path = f"metrics/annotations/{stem}.json"
        ann = git("show", f"{ANN_TAG}:{ann_path}", text=False)
        inputs["per_image"][stem] = dict(
            raw_image=dict(path=str(img), sha256=sha(img), role="canonical 16-bit image (path taken from the soft step + confidence optimum.json inputs.image)"),
            image_path_pointer=dict(path=str(opt), sha256=sha(opt), role="read for inputs.image only"),
            isd_map=dict(path=str(bundle), sha256=sha(bundle), role="configuration 3 batch bundle; key isd = the ISD map"),
            cfg3_solve=dict(path=str(solve), sha256=sha(solve), role="configuration 3 20k batch solve (cfg3.batch20k in Stage 6 results.json); NOT read by the diagnostic: it enters only through rows.json's fail flags"),
            pair_file=dict(path=f"{ANN_TAG}:{ann_path}", tag_commit=tag_commit, blob=git("rev-parse", f"{ANN_TAG}:{ann_path}").strip(), sha256=sha_bytes(ann),
                           role="annotated pairs (type i, lit_end, patch centres and radii)"))
    # ---------------- outputs vs originals
    outs = []
    for f in ("README.md", "numbers.json", "pairs.csv"):
        a, b = sha(DEST / f), sha(ORIG / f)
        outs.append(dict(file=f, recomputed_sha256=a, original_path=str(ORIG / f), original_sha256=b, original_mtime=mtime(ORIG / f), identical=a == b))
        print(f"{f}: recomputed {a} | original {b} | {'IDENTICAL' if a == b else 'DIFFERENT'}")

    # ---------------- 4a: failures per arm for each pair group on 084 (from the re-run pairs.csv)
    rows = list(csv.DictReader(open(DEST / "pairs.csv", newline="", encoding="utf-8")))
    r84 = [r for r in rows if r["image"] == STEM084]
    groups = [("the line (upper rail line)", lambda r: r["group_084"] == "upper rail line"),
              ("blue wall (lower rail band + wall cast shadow)", lambda r: r["group_084"] in ("lower rail band", "wall cast shadow")),
              ("lower rail band (part of the wall)", lambda r: r["group_084"] == "lower rail band"),
              ("wall cast shadow (part of the wall)", lambda r: r["group_084"] == "wall cast shadow"),
              ("stone stairs (steps)", lambda r: r["group_084"] == "steps"),
              ("all shadow pairs on 084", lambda r: True)]
    gf = []
    for name, sel in groups:
        R = [r for r in r84 if sel(r)]
        E = [r for r in R if r["eligible_tau0.30"] == "True"]
        gf.append(dict(group=name, pairs=len(R), eligible=len(E), **{f"fail_{k}": sum(r[f"fail_{k}"] == "True" for r in E) for k in ARM}))
    nums = json.loads((DEST / "numbers.json").read_text())
    lf = nums["line_failures"]
    checks = []
    line = gf[0]
    checks.append(("line failures equal numbers.json line_failures", (line["eligible"], line["fail_cfg3"], line["fail_d"], line["fail_c"]) == (lf["eligible"], lf["cfg3"], lf["d"], lf["c"])))
    tot = gf[-1]
    for k, (a20, a19) in DF8E584.items():
        checks.append((f"084 total failing, {ARM[k]}: {tot['fail_' + k]} == df8e584 {a20} - {a19}", tot["fail_" + k] == a20 - a19))
    checks.append(("084 eligible shadow pairs 97 (d807f41 / df8e584: 563 - 466)", tot["eligible"] == 97))
    for c, ok in checks:
        print("check", "OK " if ok else "FAIL", c)
    assert all(ok for _, ok in checks)
    assert all(o["identical"] for o in outs)

    runner = Path(__file__).resolve()
    manifest = dict(
        ruling="owner: 084 accepted as a recomputation; cells marked 'recomputed (committed script)'",
        script=code_info, runner=dict(path=str(runner.relative_to(PP.REPO)), sha256=sha(runner)),
        run_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        python=sys.version.split()[0], outputs=outs, inputs=inputs, group_failures=gf, checks=[dict(check=c, ok=ok) for c, ok in checks],
        notes=["The diagnostic was run unchanged; only DEST was redirected and its Part bookkeeping write disabled.",
               "README.md names the script path codebase-report/illumination_edge/report_assets/isd084_diag.py as text; it is byte-identical to the original.",
               "Failures use tau 0.30 eligibility and fail flags from Stage 6 (validation) rows.json, as stored in pairs.csv."])
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    L = ["# report/derived/isd084: recomputed 084 ISD diagnostic", "",
         "Owner ruling: accepted as a recomputation. The three output files were recomputed by the committed script and are byte-identical "
         "to the uncommitted originals (which were not modified).", "",
         "## Script", ""]
    for c in code_info:
        L.append(f"- `{c['path']}` @ {c['commit']} (blob {c['blob']}; SHA-256 {c['sha256']}; last change {c['last_change']})")
    L += [f"- runner: `{manifest['runner']['path']}` (SHA-256 {manifest['runner']['sha256']}); run {manifest['run_at']}, Python {manifest['python']}", "",
          "## Outputs and match against the originals", "", "| file | recomputed SHA-256 | original (path, mtime) | original SHA-256 | match |", "|---|---|---|---|---|"]
    for o in outs:
        L.append(f"| {o['file']} | {o['recomputed_sha256']} | {o['original_path']} ({o['original_mtime']}) | {o['original_sha256']} | {'identical' if o['identical'] else 'DIFFERENT'} |")
    L += ["", "## Shared inputs", "", "| path | SHA-256 | role |", "|---|---|---|"]
    for s in inputs["shared"]:
        L.append(f"| {s['path']} | {s['sha256']} | {s['role']} |")
    L += ["", f"## Per-image inputs (20 val images; pair files from tag {ANN_TAG}, commit {tag_commit})", "",
          "| image | raw image SHA-256 | ISD map (configuration 3 bundle) SHA-256 | configuration 3 solve SHA-256 | pair file SHA-256 (blob) |", "|---|---|---|---|---|"]
    for stem, d in inputs["per_image"].items():
        L.append(f"| {stem} | {d['raw_image']['sha256']} | {d['isd_map']['sha256']} | {d['cfg3_solve']['sha256']} | {d['pair_file']['sha256']} ({d['pair_file']['blob'][:12]}) |")
    L += ["", "Paths: raw image = the soft step + confidence optimum.json's inputs.image (`codebase/training/outputs/phase7m/M/e2e_cfg3/<image>/images/<image>.tif`); "
          "ISD map = `codebase/training/outputs/phase7m/M/batch_cfg3/<image>/bundle/<image>.npz` (key isd); configuration 3 solve = "
          "`codebase/training/outputs/phase7m/M/batch_cfg3/<image>/<image>_optimum.npz` (not read by the diagnostic; its evaluation enters through rows.json); "
          f"pair file = `{ANN_TAG}:metrics/annotations/<image>.json`. Full paths and the optimum.json pointers' SHA-256 are in manifest.json.", "",
          "## 084 shadow-pair failures per arm, by pair group (tau 0.30; from pairs.csv)", "",
          "| pair group | shadow pairs | eligible | configuration 3 | discrete + confidence | soft step + confidence |", "|---|---|---|---|---|---|"]
    for g in gf:
        L.append(f"| {g['group']} | {g['pairs']} | {g['eligible']} | {g['fail_cfg3']} | {g['fail_c']} | {g['fail_d']} |")
    L += ["", "Checks:", ""] + [f"- {'OK' if ok else 'FAIL'}: {c}" for c, ok in checks] + [""]
    (DEST / "MANIFEST.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-20:]))


if __name__ == "__main__":
    main()
