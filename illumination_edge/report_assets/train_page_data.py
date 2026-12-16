"""Pooled numbers for the train comparison pages (metrics env; read-only; no grading, no solves):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file>

The 60 train images. Rows as stored by the evaluations that scored each arm:
  - configuration 3 (a_cfg3.snapshot20k), c (c_tr) and c_fuse_q02: eval/cfuse_train (pipeline-study 471aaf2);
  - d (d_long: d first derivative, amir_adnan_096 on its 40k continuation): eval/losscheck60.
configuration 3's rows must be identical in both. Pooled S, ER_i, ER_m and paired differences (against configuration 3 and
against c) come from pipeline_eval's own scope_block (image bootstrap, 2000 resamples, rng 0, images in job order) on the
merged rows, for train 60, the 42 and the 38 (the folders' own scope lists). Checks: every stored value the folders
hold (S and its CI per arm and scope; Δ against configuration 3) and the c_fuse results entry's train-60 numbers.
Writes <Project>/report_assets/sources/train_page_summary.json.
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
SRC = {"cfg3": ("cfuse_train", "a_cfg3.snapshot20k"), "d": ("losscheck60", "d_long"), "c": ("cfuse_train", "c_tr"), "cf": ("cfuse_train", "c_fuse_q02")}
EXPECT = {"cfuse_train/results.json": "7060b784", "cfuse_train/rows.json": "3a222417", "cfuse/results.json": "08cfe69f"}


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def main():
    out = dict(sources={}, checks=[], mismatches=[], arms={k: dict(folder=f, run=r) for k, (f, r) in SRC.items()})
    loaded = {}
    for f in ("cfuse_train", "losscheck60"):
        for fn in ("results.json", "rows.json"):
            p = EV / f / fn
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            exp = EXPECT.get(f"{f}/{fn}")
            out["sources"][f"eval/{f}/{fn}"] = dict(sha256=h, expected=exp)
            if exp and not h.startswith(exp):
                out["mismatches"].append(f"eval/{f}/{fn}: SHA-256 {h[:16]} vs entry {exp}")
            loaded[(f, fn)] = json.loads(p.read_text())
    pool = json.loads((EV / "cfuse" / "results.json").read_text())
    out["sources"]["eval/cfuse/results.json"] = dict(sha256=hashlib.sha256((EV / "cfuse" / "results.json").read_bytes()).hexdigest(), expected=EXPECT["cfuse/results.json"])
    resT, resL = loaded[("cfuse_train", "results.json")], loaded[("losscheck60", "results.json")]
    imgs = resT["scopes"]["train"]["images"]
    assert len(imgs) == 60 and resL["scopes"]["train"]["images"] == imgs
    rows = {k: {s: loaded[(f, "rows.json")][r][s] for s in imgs} for k, (f, r) in SRC.items()}
    # configuration 3: identical rows in both folders
    a = {s: [(x["id"], x["kind"], x["el0.30"], x["fail0.30"], x["el0.10"], x["fail0.10"]) for x in loaded[("cfuse_train", "rows.json")]["a_cfg3.snapshot20k"][s]] for s in imgs}
    b = {s: [(x["id"], x["kind"], x["el0.30"], x["fail0.30"], x["el0.10"], x["fail0.10"]) for x in loaded[("losscheck60", "rows.json")]["a_cfg3.snapshot20k"][s]] for s in imgs}
    if a != b:
        out["mismatches"].append("configuration 3 rows differ between cfuse_train and losscheck60")
    scopes = {"train60": imgs, "the42": resT["scopes"]["the42"]["images"], "the38": resT["scopes"]["the38"]["images"]}
    assert len(scopes["the42"]) + len(scopes["the38"]) == 60
    out["scopes"] = {}
    runs = ["cfg3", "d", "c", "cf"]
    for sc, st in scopes.items():
        blk = PE.scope_block(rows, runs, st, "cfg3", "c")
        out["scopes"][sc] = dict(images=st, n_images=len(st), runs={k: {m: blk["runs"][k][m] for m in ("S", "ER_i@0.30", "ER_m@0.30", "n")}
                                                                   | ({"vs_cfg3": {m: blk["runs"][k]["vs_ref"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "cfg3" else {})
                                                                   | ({"vs_c": {m: blk["runs"][k]["vs_best"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "c" else {})
                                                                   for k in runs})
        # checks against the stored folders (same bootstrap, same images: CIs reproduce exactly)
        key = {"train60": "train", "the42": "the42", "the38": "the38"}[sc]
        for k, (f, r) in SRC.items():
            stored = (resT if f == "cfuse_train" else resL)["scopes"][key]["runs"][r]
            mine = out["scopes"][sc]["runs"][k]
            ok = close(mine["S"]["value"], stored["S"]["value"]) and all(close(x, y) for x, y in zip(mine["S"]["ci"], stored["S"]["ci"]))
            out["checks"].append(dict(scope=sc, arm=k, what="S and CI vs stored", ok=ok))
            if not ok:
                out["mismatches"].append(f"{sc} {k} S: {mine['S']} vs stored {stored['S']}")
            if k != "cfg3":
                sv = stored["vs_ref"]["S"]
                ok = close(mine["vs_cfg3"]["S"]["value"], sv["value"]) and all(close(x, y) for x, y in zip(mine["vs_cfg3"]["S"]["ci"], sv["ci"]))
                out["checks"].append(dict(scope=sc, arm=k, what="ΔS vs cfg3 vs stored", ok=ok))
                if not ok:
                    out["mismatches"].append(f"{sc} {k} ΔS vs cfg3: {mine['vs_cfg3']['S']} vs stored {sv}")
    # the c_fuse results entry (471aaf2): train 60
    t = out["scopes"]["train60"]["runs"]
    for lab, val, got in (("train60 cfg3 S", 36.84, t["cfg3"]["S"]["value"]), ("train60 c S", 33.94, t["c"]["S"]["value"]),
                          ("train60 q02 S", 33.62, t["cf"]["S"]["value"]), ("q02 - c", -0.32, t["cf"]["vs_c"]["S"]["value"]),
                          ("q02 - c lo", -0.94, t["cf"]["vs_c"]["S"]["ci"][0]), ("q02 - c hi", 0.30, t["cf"]["vs_c"]["S"]["ci"][1]),
                          ("q02 - cfg3", -3.22, t["cf"]["vs_cfg3"]["S"]["value"]), ("q02 - cfg3 lo", -5.01, t["cf"]["vs_cfg3"]["S"]["ci"][0]),
                          ("q02 - cfg3 hi", -1.62, t["cf"]["vs_cfg3"]["S"]["ci"][1])):
        ok = abs(round(got, 2) - val) < 1e-9
        out["checks"].append(dict(what=f"entry 471aaf2: {lab}", ok=ok, entry=val, got=got))
        if not ok:
            out["mismatches"].append(f"entry 471aaf2 {lab}: {val} vs {got:.4f}")
    # eval/cfuse's train60 paired block (pooled script), as information
    pc = pool["compare"]["c_fuse_q02 - c"]["train60"]["split"]
    out["checks"].append(dict(what="eval/cfuse train60 q02 - c (pooled script) vs mine", ok=close(pc["value"], t["cf"]["vs_c"]["S"]["value"], 1e-9)
                              and all(close(x, y, 1e-9) for x, y in zip(pc["ci"], t["cf"]["vs_c"]["S"]["ci"])), stored=pc, mine=t["cf"]["vs_c"]["S"]))
    out["per_image_S"] = PE.per_image_S(rows, runs, imgs, "cfg3")
    # stored per-image S per folder agrees
    for k, (f, r) in SRC.items():
        st = (resT if f == "cfuse_train" else resL)["per_image_S"]
        bad = [s for s in imgs if (st[s]["S"][r] is None) != (out["per_image_S"][s]["S"][k] is None)
               or (st[s]["S"][r] is not None and not close(st[s]["S"][r], out["per_image_S"][s]["S"][k]))]
        if bad:
            out["mismatches"].append(f"per-image S differs for {k} on {bad[:3]}")
    out["checks_summary"] = dict(n=len(out["checks"]), passed=sum(bool(c["ok"]) for c in out["checks"]))
    dst = PP.root("report_assets") / "sources" / "train_page_summary.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{out['checks_summary']}, {len(out['mismatches'])} mismatches -> {dst}")
    for m in out["mismatches"]:
        print("  MISMATCH", m)
    for c in out["checks"]:
        if not c["ok"]:
            print("  check not passed:", c)


if __name__ == "__main__":
    main()
