"""Region trade-off data (metrics env, read-only): every region / linking arm solved on the 12 screening images,
ΔS and Δlong-range against d with frozen regions (d_soft_conf.g_none.r_frozen), paired 95% CIs, on the 12 and on the
11 without taiwei_cui_075.

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file> [extra eval folder ...]

The paired differences come from pipeline_eval.paired (the evaluator's own image bootstrap: 2000 resamples, rng 0,
images in the scope's job order) applied to each folder's stored rows.json. No grading, no solves. Checks: every
with-075 value against the stored rank / compare blocks; the without-075 values against the stored compare blocks
where the folder has them; the reference rows identical across folders. Extra folders (e.g. the re-issued lift-only
soft-link arms, once scored) are picked up by name. Writes <Project>/report_assets/sources/region_tradeoff.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import sys
from pathlib import Path

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import pipeline_eval as PE  # noqa: E402

EV = PP.root("pipeline_study") / "eval"
REF = "d_soft_conf.g_none.r_frozen"
X075 = "taiwei_cui_075"
# folder -> (registered results commit, expected SHA-256 prefix of results.json and rows.json)
FOLDERS = {"regionvars12": ("pipeline-study, B (region variants on the 12)", "9f01fb6aac5ce1415e6b", "574665de24681af4b866"),
           "linkfix12": ("pipeline-study, hard linking with the lift-only merge guard", "1ab46338de00fa6c1e4a", "f2b7409363d7ee56d529"),
           "stage4": ("pipeline-study, Stage 4 (regions)", "69bb43d31e71cf8bb04e", "f2b0eade496e907f1039"),
           "softlink12": ("pipeline-study e4c8d10, symmetric soft link", "a90490d2e05df138a78d", "864f112d084de659eaa0")}


def family(run):
    v = run.split(".r_", 1)[1]
    if ".sl_" in run:
        return "soft link (symmetric)" if "_sym_" in run else "soft link (lift-only)"
    if "_lift" in v:
        return "hard link + lift-only merge guard"
    if v in ("cand", "candlink"):
        return "Stage 4 region arm"
    return "hard-link variant"


def main():
    extra = sys.argv[1:]
    folders = dict(FOLDERS)
    for e in extra:
        folders[e] = (f"{e} (extra folder)", None, None)
    out = dict(reference=REF, scopes={}, arms=[], checks=[], mismatches=[], sources={})
    ref_rows = None
    seen = {}
    for name, (entry, h_res, h_rows) in folders.items():
        d = EV / name
        for fn, exp in (("results.json", h_res), ("rows.json", h_rows)):
            h = hashlib.sha256((d / fn).read_bytes()).hexdigest()
            out["sources"][f"eval/{name}/{fn}"] = dict(sha256=h, entry=entry, expected=exp, ok=None if exp is None else h.startswith(exp))
            if exp and not h.startswith(exp):
                out["mismatches"].append(f"eval/{name}/{fn}: SHA-256 {h[:20]} vs entry {exp}")
        res = json.loads((d / "results.json").read_text())
        rows = json.loads((d / "rows.json").read_text())
        imgs = res["scopes"]["train"]["images"]
        assert len(imgs) == 12 and X075 in imgs, name
        imgs11 = [s for s in imgs if s != X075]
        if "train_without_075" in res["scopes"]:
            assert res["scopes"]["train_without_075"]["images"] == imgs11
        out["scopes"].setdefault("the12", imgs)
        out["scopes"].setdefault("without_075", imgs11)
        assert out["scopes"]["the12"] == imgs
        # the reference rows are the same Stage 1 solves in every folder
        rr = {s: rows[REF][s] for s in imgs}
        if ref_rows is None:
            ref_rows = rr
        elif rr != ref_rows:
            out["mismatches"].append(f"{name}: reference rows differ from the first folder's")
        runs = [r for r in res["runs"] if r.startswith("d_soft_conf.g_none.r_") and r != REF]
        for run in runs:
            if run in seen:  # the same arm in two folders (r_cand in stage4 and softlink12): rows must agree
                if {s: rows[run][s] for s in imgs} != seen[run]:
                    out["mismatches"].append(f"{run}: rows differ between folders")
                continue
            seen[run] = {s: rows[run][s] for s in imgs}
            p12 = PE.paired(rows, run, REF, imgs)
            p11 = PE.paired(rows, run, REF, imgs11)
            a = dict(run=run, folder=name, family=family(run), S=res["scopes"]["train"]["runs"][run]["S"]["value"],
                     the12=dict(dS=p12["split"], dLR=p12["long_range"], dER_i=p12["ER_i"], dER_m=p12["ER_m"]),
                     without_075=dict(dS=p11["split"], dLR=p11["long_range"], dER_i=p11["ER_i"], dER_m=p11["ER_m"]),
                     blocked=res["scopes"]["train"]["runs"][run].get("blocked_by", []))
            out["arms"].append(a)
            # checks against the stored blocks (12 images)
            stored = None
            if name in ("regionvars12", "linkfix12"):
                vr = json.loads((d / "variants_rank.json").read_text())["arms"][run]["vs_reference"]
                stored = dict(split=vr["split"], long_range=vr["long_range"])
            elif name == "stage4":
                st = json.loads((d / "stage4_rank.json").read_text())["per_combination"][REF]["arms"][run]["vs_reference"]
                stored = dict(split=st["split"], long_range=st["long_range"])
            key = f"{run} - {REF}"
            if key in res.get("compare", {}):
                c = res["compare"][key]
                stored = dict(split=c["train"]["split"], long_range=c["train"]["long_range"])
                if "train_without_075" in c:
                    for m, mine in (("split", p11["split"]), ("long_range", p11["long_range"])):
                        ok = all(abs(x - y) < 1e-9 for x, y in zip([c["train_without_075"][m]["value"]] + c["train_without_075"][m]["ci"], [mine["value"]] + mine["ci"]))
                        out["checks"].append(dict(arm=run, scope="without_075", metric=m, ok=ok))
                        if not ok:
                            out["mismatches"].append(f"{run} without 075 {m}: stored {c['train_without_075'][m]} vs {mine}")
            if stored is None:
                out["mismatches"].append(f"{run}: no stored block to check against")
                continue
            for m, mine in (("split", p12["split"]), ("long_range", p12["long_range"])):
                ok = all(abs(x - y) < 1e-9 for x, y in zip([stored[m]["value"]] + stored[m]["ci"], [mine["value"]] + mine["ci"]))
                out["checks"].append(dict(arm=run, scope="the12", metric=m, ok=ok))
                if not ok:
                    out["mismatches"].append(f"{run} {m}: stored {stored[m]} vs computed {mine}")
    dst = PP.root("report_assets") / "sources" / "region_tradeoff.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{len(out['arms'])} arms, {len(out['checks'])} checks, {len(out['mismatches'])} mismatches -> {dst}")
    for m in out["mismatches"]:
        print("  MISMATCH", m)


if __name__ == "__main__":
    main()
