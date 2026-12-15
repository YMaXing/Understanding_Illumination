"""Pooled numbers for the continuous-Sobel (arm e) comparison pages (metrics env; read-only; no grading, no solves):

    cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file>

Arms: configuration 3, e (e_sobel_cont.g_none.r_frozen), c (c_disc_conf.g_none.r_frozen), c_fuse_q02. Rows as stored by
the evaluations that scored each arm (the 40k continuation where the stability rule continued an image):
  - val 20: eval/stage6 (results entry 87f7ae3): cfg3.batch20k, info.e_long, info.c_long; eval/cfuse_val (471aaf2):
    c_fuse_q02 (its configuration 3 and c rows must equal Stage 6's);
  - train 60: eval/stage1_rerank60 (febbf31): e_sobel_cont.g_none.r_frozen; eval/cfuse_train (471aaf2):
    a_cfg3.snapshot20k, c_tr, c_fuse_q02 (configuration 3's and c's rows must equal the re-rank's).
Pooled S, ER_i, ER_m and paired differences against configuration 3 and against c come from pipeline_eval's own
scope_block (image bootstrap, 2000 resamples, rng 0) on the merged rows, over the stored scope lists (val without 084,
val; train 60, the 42, the 38). Checks: every stored value (S and CI per arm and scope, Δ against configuration 3,
c_fuse_q02 − c from eval/cfuse) and the results entries' printed numbers. Pending arms (e_conf, e_cand) have no rows yet.
Also reads e's stored train solve records (status files) for the stopping gap. Writes
<Project>/report_assets/sources/e_page_summary.json.
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
assert (PROJECT / "pipeline_study").is_dir(), PROJECT
CP = PROJECT / "codebase-pipeline"
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import pipeline_eval as PE  # noqa: E402

PS = PROJECT / "pipeline_study"
EV = PS / "eval"
G = 0.03747
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e_page_arms as EA  # noqa: E402

SRC = {sp: EA.src(sp) for sp in ("val", "train")}
SAME = EA.SAME
EXPECT = {"stage6/results.json": "0cbee1117ae97fe52dc5", "stage6/rows.json": "ad5f1244ab888099d93d",
          "stage1_rerank60/results.json": "64087bd3e99c3f5aa01f", "stage1_rerank60/rows.json": "b8c726ef5bd7e31b46d8",
          "cfuse_val/results.json": "69c91ab7", "cfuse_val/rows.json": "ec6becd8",
          "cfuse_train/results.json": "7060b784", "cfuse_train/rows.json": "3a222417", "cfuse/results.json": "08cfe69f"}
SCOPES = {"val": {"val_without_084": "val_without_084", "val": "val"}, "train": {"train60": "train", "the42": "the42", "the38": "the38"}}
RUNS = [a["key"] for a in EA.SOLVED]
# results entries' printed numbers: (split, scope, arm, field, value); field S / dS / dS_lo / dS_hi / dERi / dERm / dc / dc_lo / dc_hi
ENTRY = [
    # 87f7ae3 (Stage 6): val without 084
    ("87f7ae3", "val", "val_without_084", "cfg3", "S", 34.34), ("87f7ae3", "val", "val", "cfg3", "S", 35.27),
    ("87f7ae3", "val", "val_without_084", "e", "S", 34.75), ("87f7ae3", "val", "val_without_084", "e", "dS", 0.40),
    ("87f7ae3", "val", "val_without_084", "e", "dS_lo", -2.04), ("87f7ae3", "val", "val_without_084", "e", "dS_hi", 2.91),
    ("87f7ae3", "val", "val_without_084", "c", "S", 34.18), ("87f7ae3", "val", "val_without_084", "c", "dS", -0.16),
    ("87f7ae3", "val", "val_without_084", "c", "dS_lo", -1.42), ("87f7ae3", "val", "val_without_084", "c", "dS_hi", 1.02),
    # 471aaf2 (c_fuse): val without 084
    ("471aaf2", "val", "val_without_084", "cf", "dc", -0.80),
    # febbf31 (Stage 1 re-rank on 60): train
    ("febbf31", "train", "train60", "cfg3", "S", 36.84),
    ("febbf31", "train", "train60", "e", "S", 33.18), ("febbf31", "train", "train60", "e", "dS", -3.66),
    ("febbf31", "train", "train60", "e", "dS_lo", -5.98), ("febbf31", "train", "train60", "e", "dS_hi", -1.50),
    ("febbf31", "train", "train60", "e", "dERi", 1.51), ("febbf31", "train", "train60", "e", "dERm", -8.84),
    ("febbf31", "train", "the42", "e", "dS", -2.17), ("febbf31", "train", "the42", "e", "dS_lo", -4.85), ("febbf31", "train", "the42", "e", "dS_hi", 0.32),
    ("febbf31", "train", "the42", "e", "dERi", 4.09), ("febbf31", "train", "the42", "e", "dERm", -8.42),
    ("febbf31", "train", "the38", "e", "dS", -6.92), ("febbf31", "train", "the38", "e", "dS_lo", -9.98), ("febbf31", "train", "the38", "e", "dS_hi", -4.22),
    ("febbf31", "train", "the38", "e", "dERi", -3.55), ("febbf31", "train", "the38", "e", "dERm", -10.29),
    ("febbf31", "train", "train60", "c", "S", 33.94), ("febbf31", "train", "train60", "c", "dS", -2.90),
    ("febbf31", "train", "train60", "c", "dS_lo", -4.61), ("febbf31", "train", "train60", "c", "dS_hi", -1.31),
    ("febbf31", "train", "the42", "c", "dS", -2.60), ("febbf31", "train", "the38", "c", "dS", -3.84),
    # 471aaf2 (c_fuse): train 60
    ("471aaf2", "train", "train60", "cf", "S", 33.62), ("471aaf2", "train", "train60", "cf", "dc", -0.32),
    ("471aaf2", "train", "train60", "cf", "dc_lo", -0.94), ("471aaf2", "train", "train60", "cf", "dc_hi", 0.30),
    ("471aaf2", "train", "train60", "cf", "dS", -3.22), ("471aaf2", "train", "train60", "cf", "dS_lo", -5.01),
    ("471aaf2", "train", "train60", "cf", "dS_hi", -1.62),
]


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def field(blk, f):
    if f == "S":
        return blk["S"]["value"]
    if f.startswith("dS"):
        v = blk["vs_cfg3"]["S"]
    elif f.startswith("dc"):
        v = blk["vs_c"]["S"]
    elif f == "dERi":
        return 100 * blk["vs_cfg3"]["ER_i@0.30"]["value"]
    elif f == "dERm":
        return 100 * blk["vs_cfg3"]["ER_m@0.30"]["value"]
    return v["value"] if "_" not in f else v["ci"][0 if f.endswith("lo") else 1]


def main():
    out = dict(sources={}, checks=[], mismatches=[], arms={sp: {k: dict(folder=f, run=r) for k, (f, r) in d.items()} for sp, d in SRC.items()},
               pending=[a["name"] for a in EA.PENDING])
    loaded = {}
    for key, exp in EXPECT.items():
        p = EV / key
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        out["sources"][f"eval/{key}"] = dict(sha256=h, expected=exp)
        if not h.startswith(exp):
            out["mismatches"].append(f"eval/{key}: SHA-256 {h[:16]} vs entry {exp}")
        loaded[key] = json.loads(p.read_text())
    pool = loaded["cfuse/results.json"]

    def res(f):
        return loaded[f"{f}/results.json"]

    def rws(f):
        return loaded[f"{f}/rows.json"]

    for sp in ("val", "train"):
        src = SRC[sp]
        ref_folder = src["e"][0]
        scope_lists = {mine: res(ref_folder)["scopes"][theirs]["images"] for mine, theirs in SCOPES[sp].items()}
        imgs = scope_lists["val" if sp == "val" else "train60"]
        for f, _ in src.values():   # every folder holds the same scope lists
            for mine, theirs in SCOPES[sp].items():
                if res(f)["scopes"][theirs]["images"] != scope_lists[mine]:
                    out["mismatches"].append(f"{sp} {mine}: image list differs between {f} and {ref_folder}")
        for (fa, ra), (fb, rb) in SAME[sp]:
            ka = {s: [(x["id"], x["kind"], x["el0.30"], x["fail0.30"], x["el0.10"], x["fail0.10"]) for x in rws(fa)[ra][s]] for s in imgs}
            kb = {s: [(x["id"], x["kind"], x["el0.30"], x["fail0.30"], x["el0.10"], x["fail0.10"]) for x in rws(fb)[rb][s]] for s in imgs}
            ok = ka == kb
            out["checks"].append(dict(split=sp, what=f"rows {fa}:{ra} == {fb}:{rb}", ok=ok))
            if not ok:
                out["mismatches"].append(f"{sp}: rows {fa}:{ra} differ from {fb}:{rb}")
        rows = {k: {s: rws(f)[r][s] for s in imgs} for k, (f, r) in src.items()}
        out[sp] = dict(scopes={}, per_image_S=PE.per_image_S(rows, RUNS, imgs, "cfg3"))
        for sc, st in scope_lists.items():
            blk = PE.scope_block(rows, RUNS, st, "cfg3", "c")
            out[sp]["scopes"][sc] = dict(images=st, n_images=len(st), runs={
                k: {m: blk["runs"][k][m] for m in ("S", "ER_i@0.30", "ER_m@0.30", "n")}
                | ({"vs_cfg3": {m: blk["runs"][k]["vs_ref"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "cfg3" else {})
                | ({"vs_c": {m: blk["runs"][k]["vs_best"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "c" else {})
                for k in RUNS})
            theirs = SCOPES[sp][sc]
            for k, (f, r) in src.items():
                stored = res(f)["scopes"][theirs]["runs"][r]
                mine = out[sp]["scopes"][sc]["runs"][k]
                ok = close(mine["S"]["value"], stored["S"]["value"]) and all(close(x, y) for x, y in zip(mine["S"]["ci"], stored["S"]["ci"]))
                out["checks"].append(dict(split=sp, scope=sc, arm=k, what="S and CI vs stored", ok=ok))
                if not ok:
                    out["mismatches"].append(f"{sp} {sc} {k} S: {mine['S']} vs stored {stored['S']}")
                if k != "cfg3":
                    for m in ("S", "ER_i@0.30", "ER_m@0.30"):
                        sv = stored["vs_ref"][m]
                        ok = close(mine["vs_cfg3"][m]["value"], sv["value"]) and all(close(x, y) for x, y in zip(mine["vs_cfg3"][m]["ci"], sv["ci"]))
                        out["checks"].append(dict(split=sp, scope=sc, arm=k, what=f"Δ{m} vs cfg3 vs stored", ok=ok))
                        if not ok:
                            out["mismatches"].append(f"{sp} {sc} {k} Δ{m} vs cfg3: {mine['vs_cfg3'][m]} vs stored {sv}")
            # c_fuse_q02 − c: eval/cfuse's pooled-script block
            pk = {"val_without_084": "val_without_084", "val": "val20", "train60": "train60"}.get(sc)
            if pk and pk in pool["compare"]["c_fuse_q02 - c"]:
                pc = pool["compare"]["c_fuse_q02 - c"][pk]["split"]
                mine = out[sp]["scopes"][sc]["runs"]["cf"]["vs_c"]["S"]
                ok = close(pc["value"], mine["value"]) and all(close(x, y) for x, y in zip(pc["ci"], mine["ci"]))
                out["checks"].append(dict(split=sp, scope=sc, what="c_fuse_q02 − c vs eval/cfuse", ok=ok, stored=pc, mine=mine))
                if not ok:
                    out["mismatches"].append(f"{sp} {sc} c_fuse_q02 − c: {mine} vs eval/cfuse {pc}")
        # stored per-image S agrees
        for k, (f, r) in src.items():
            st = res(f)["per_image_S"]
            mine = out[sp]["per_image_S"]
            bad = [s for s in imgs if (st[s]["S"][r] is None) != (mine[s]["S"][k] is None)
                   or (st[s]["S"][r] is not None and not close(st[s]["S"][r], mine[s]["S"][k]))]
            out["checks"].append(dict(split=sp, arm=k, what="per-image S vs stored", ok=not bad))
            if bad:
                out["mismatches"].append(f"{sp} per-image S differs for {k} on {bad[:3]}")
    # the results entries' printed numbers (rounded to 2 dp)
    for commit, sp, sc, k, f, val in ENTRY:
        got = field(out[sp]["scopes"][sc]["runs"][k], f)
        ok = abs(round(got, 2) - val) < 1e-9
        out["checks"].append(dict(what=f"entry {commit}: {sp} {sc} {k} {f}", ok=ok, entry=val, got=got))
        if not ok:
            out["mismatches"].append(f"entry {commit} {sp} {sc} {k} {f}: entry {val} vs stored {got:.4f}")
    # e's train solves: stopping record from the run's status files (stored), against G
    gaps = {}
    for sf in sorted((PS / "runs" / "e_sobel_cont.g_none.r_frozen").glob("_status__*.json")):
        for s, v in json.loads(sf.read_text())["per_image"].items():
            gaps[s] = dict(it=v.get("it"), converged=v.get("converged"), gap_rel=v.get("gap_rel"), status_file=sf.name)
    tr = out["train"]["scopes"]["train60"]["images"]
    out["e_train_solves"] = {s: gaps.get(s) for s in tr}
    out["e_train_above_G"] = sorted(s for s in tr if gaps.get(s) and gaps[s]["gap_rel"] is not None and gaps[s]["gap_rel"] > G)
    out["e_train_missing_gap"] = sorted(s for s in tr if not gaps.get(s) or gaps[s]["gap_rel"] is None)
    out["checks_summary"] = dict(n=len(out["checks"]), passed=sum(bool(c["ok"]) for c in out["checks"]))
    dst = PROJECT / "report_assets" / "sources" / "e_page_summary.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{out['checks_summary']}, {len(out['mismatches'])} mismatches -> {dst}")
    print("e train above G:", len(out["e_train_above_G"]), out["e_train_above_G"], "missing gap:", out["e_train_missing_gap"])
    for m in out["mismatches"]:
        print("  MISMATCH", m)


if __name__ == "__main__":
    main()
