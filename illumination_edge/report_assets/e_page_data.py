"""Pooled numbers for the continuous-Sobel (arm e) comparison pages (metrics env; read-only; no grading, no solves):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file>

Arms: configuration 3, e (e_sobel_cont.g_none.r_frozen), c (c_disc_conf.g_none.r_frozen), c_fuse_q02, e_conf, e_cand. Rows as stored by
the evaluations that scored each arm (the 40k continuation where the stability rule continued an image):
  - val 20: eval/stage6 (results entry 87f7ae3): cfg3.batch20k, info.e_long, info.c_long; eval/cfuse_val (471aaf2):
    c_fuse_q02 (its configuration 3 and c rows must equal Stage 6's); eval/e2_val (dcd06b7): e_conf, e_cand (its
    configuration 3, c and e rows must equal Stage 6's);
  - train 60: eval/stage1_rerank60 (febbf31): e_sobel_cont.g_none.r_frozen; eval/cfuse_train (471aaf2):
    a_cfg3.snapshot20k, c_tr, c_fuse_q02 (configuration 3's and c's rows must equal the re-rank's); eval/e2_train
    (dcd06b7): e_conf, e_cand (its configuration 3, c and e rows must equal the ones used here).
Pooled S, ER_i, ER_m and paired differences against configuration 3 and against c come from pipeline_eval's own
scope_block (image bootstrap, 2000 resamples, rng 0) on the merged rows, over the stored scope lists (val without 084,
val; train 60, the 42, the 38). Checks: every stored value (S and CI per arm and scope, Δ against configuration 3,
c_fuse_q02 − c from eval/cfuse; every e2 pair − configuration 3 / c / e from eval/e2) and the results entries' printed
numbers. Differences against e come from a second scope_block call with e as the reference. eval/e2/tables.md (the
registered summary, paired-difference and shadow-relaxation tables) is parsed, hash-checked and cross-checked.
Also reads e's stored train solve records (status files) for the stopping gap. Writes
<Project>/report_assets/sources/e_page_summary.json.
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

PS = PP.root("pipeline_study")
EV = PS / "eval"
G = 0.03747
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e_page_arms as EA  # noqa: E402

SRC = {sp: EA.src(sp) for sp in ("val", "train")}
SAME = EA.SAME
EXPECT = {"stage6/results.json": "0cbee1117ae97fe52dc5", "stage6/rows.json": "ad5f1244ab888099d93d",
          "stage1_rerank60/results.json": "64087bd3e99c3f5aa01f", "stage1_rerank60/rows.json": "b8c726ef5bd7e31b46d8",
          "cfuse_val/results.json": "69c91ab7", "cfuse_val/rows.json": "ec6becd8",
          "cfuse_train/results.json": "7060b784", "cfuse_train/rows.json": "3a222417", "cfuse/results.json": "08cfe69f",
          # dcd06b7 (e_conf / e_cand at the optimum)
          "e2_val/results.json": "4d75c140c7df5168e29c", "e2_val/rows.json": "bc926368bfc760d7b696",
          "e2_train/results.json": "43f19c76103096c61f2c", "e2_train/rows.json": "3607f1edabdf6c1b974e",
          "e2/results.json": "f7a00d677a711cef50be"}
E2_FILES = {"e2/tables.md": "1285c1b5611071446863", "e2/pair_relax.json": "192a0a4cc8b662288335"}
E2_NAME = {"cfg3": "cfg3", "c": "c", "e_sobel_cont": "e", "e_conf": "econf", "e_cand": "ecand"}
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
    # dcd06b7 (e_conf / e_cand): val without 084 and train 60; de = vs e
    ("dcd06b7", "val", "val_without_084", "econf", "S", 35.49), ("dcd06b7", "val", "val_without_084", "ecand", "S", 35.92),
    ("dcd06b7", "val", "val_without_084", "econf", "dS", 1.14), ("dcd06b7", "val", "val_without_084", "econf", "dS_lo", -1.70), ("dcd06b7", "val", "val_without_084", "econf", "dS_hi", 4.03),
    ("dcd06b7", "val", "val_without_084", "ecand", "dS", 1.58), ("dcd06b7", "val", "val_without_084", "ecand", "dS_lo", -1.67), ("dcd06b7", "val", "val_without_084", "ecand", "dS_hi", 4.67),
    ("dcd06b7", "val", "val_without_084", "econf", "dc", 1.30), ("dcd06b7", "val", "val_without_084", "econf", "dc_lo", -1.33), ("dcd06b7", "val", "val_without_084", "econf", "dc_hi", 3.93),
    ("dcd06b7", "val", "val_without_084", "ecand", "dc", 1.74), ("dcd06b7", "val", "val_without_084", "ecand", "dc_lo", -1.30), ("dcd06b7", "val", "val_without_084", "ecand", "dc_hi", 4.78),
    ("dcd06b7", "val", "val_without_084", "econf", "de", 0.74), ("dcd06b7", "val", "val_without_084", "econf", "de_lo", -0.17), ("dcd06b7", "val", "val_without_084", "econf", "de_hi", 1.82),
    ("dcd06b7", "val", "val_without_084", "ecand", "de", 1.17), ("dcd06b7", "val", "val_without_084", "ecand", "de_lo", -0.26), ("dcd06b7", "val", "val_without_084", "ecand", "de_hi", 2.59),
    ("dcd06b7", "val", "val_without_084", "econf", "deERi", 1.93), ("dcd06b7", "val", "val_without_084", "ecand", "deERi", 2.58),
    ("dcd06b7", "val", "val_without_084", "econf", "deERm", -0.45), ("dcd06b7", "val", "val_without_084", "ecand", "deERm", -0.23),
    ("dcd06b7", "train", "train60", "econf", "S", 33.08), ("dcd06b7", "train", "train60", "ecand", "S", 32.98),
    ("dcd06b7", "train", "train60", "econf", "dS", -3.76), ("dcd06b7", "train", "train60", "econf", "dS_lo", -6.23), ("dcd06b7", "train", "train60", "econf", "dS_hi", -1.40),
    ("dcd06b7", "train", "train60", "ecand", "dS", -3.86), ("dcd06b7", "train", "train60", "ecand", "dS_lo", -6.34), ("dcd06b7", "train", "train60", "ecand", "dS_hi", -1.45),
    ("dcd06b7", "train", "train60", "econf", "dc", -0.86), ("dcd06b7", "train", "train60", "econf", "dc_lo", -2.34), ("dcd06b7", "train", "train60", "econf", "dc_hi", 0.69),
    ("dcd06b7", "train", "train60", "ecand", "dc", -0.96), ("dcd06b7", "train", "train60", "ecand", "dc_lo", -2.52), ("dcd06b7", "train", "train60", "ecand", "dc_hi", 0.69),
    ("dcd06b7", "train", "train60", "econf", "de", -0.09), ("dcd06b7", "train", "train60", "econf", "de_lo", -0.70), ("dcd06b7", "train", "train60", "econf", "de_hi", 0.49),
    ("dcd06b7", "train", "train60", "ecand", "de", -0.19), ("dcd06b7", "train", "train60", "ecand", "de_lo", -0.92), ("dcd06b7", "train", "train60", "ecand", "de_hi", 0.54),
]


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def field(blk, f):
    if f == "S":
        return blk["S"]["value"]
    if f in ("deERi", "deERm"):
        return 100 * blk["vs_e"]["ER_i@0.30" if f == "deERi" else "ER_m@0.30"]["value"]
    if f.startswith("de"):
        v = blk["vs_e"]["S"]
    elif f.startswith("dS"):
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
    e2res = loaded["e2/results.json"]
    for key, exp in E2_FILES.items():
        h = hashlib.sha256((EV / key).read_bytes()).hexdigest()
        out["sources"][f"eval/{key}"] = dict(sha256=h, expected=exp)
        if not h.startswith(exp):
            out["mismatches"].append(f"eval/{key}: SHA-256 {h[:16]} vs entry {exp}")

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
            blk_e = PE.scope_block(rows, RUNS, st, "e", "c")
            out[sp]["scopes"][sc] = dict(images=st, n_images=len(st), runs={
                k: {m: blk["runs"][k][m] for m in ("S", "ER_i@0.30", "ER_m@0.30", "n")}
                | ({"vs_cfg3": {m: blk["runs"][k]["vs_ref"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "cfg3" else {})
                | ({"vs_c": {m: blk["runs"][k]["vs_best"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "c" else {})
                | ({"vs_e": {m: blk_e["runs"][k]["vs_ref"][m] for m in ("S", "ER_i@0.30", "ER_m@0.30")}} if k != "e" else {})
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
            # e2 pooled-script pairs (eval/e2 compare): X − cfg3 / c / e, per-split block
            pk2 = {"val_without_084": "val_without_084", "val": "val20", "train60": "train60"}.get(sc)
            if pk2:
                for pair, cmp in e2res["compare"].items():
                    a_, b_ = (E2_NAME[x] for x in pair.split(" - "))
                    vs = {"cfg3": "vs_cfg3", "c": "vs_c", "e": "vs_e"}[b_]
                    mr = out[sp]["scopes"][sc]["runs"][a_][vs]
                    for theirs_m, mine_m, scale in (("split", "S", 1.0), ("ER_i", "ER_i@0.30", 100.0), ("ER_m", "ER_m@0.30", 100.0)):
                        pc = cmp[pk2][theirs_m]
                        mv = mr[mine_m]
                        ok = close(pc["value"], scale * mv["value"], 1e-7) and all(close(x, scale * y, 1e-7) for x, y in zip(pc["ci"], mv["ci"]))
                        out["checks"].append(dict(split=sp, scope=sc, what=f"{pair} Δ{theirs_m} vs eval/e2", ok=ok))
                        if not ok:
                            out["mismatches"].append(f"{sp} {sc} {pair} Δ{theirs_m}: mine {scale * mv['value']:.4f} {mv['ci']} vs eval/e2 {pc}")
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
    # eval/e2/tables.md: the three registered tables, as text cells, cross-checked against the numbers above
    md = (EV / "e2" / "tables.md").read_text(encoding="utf-8")
    tabs, cur = [], None
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [x.strip() for x in line.strip().strip("|").split("|")]
            if cur is None:
                cur = dict(head=cells, rows=[])
                tabs.append(cur)
            elif not set("".join(cells)) <= set("-: "):
                cur["rows"].append(cells)
        else:
            cur = None
    assert len(tabs) == 3, len(tabs)
    out["e2_tables"] = dict(title=md.splitlines()[0].lstrip("# ").strip(), summary=tabs[0], pairs=tabs[1], relax=tabs[2])
    sc_map = {"val_without_084": ("val", "val_without_084"), "val20": ("val", "val"), "train60": ("train", "train60")}
    for row in tabs[0]["rows"]:
        if row[0] in sc_map:
            sp, sc = sc_map[row[0]]
            r = out[sp]["scopes"][sc]["runs"][E2_NAME[row[1]]]
            got = [r["S"]["value"], 100 * r["ER_i@0.30"]["value"], 100 * r["ER_m@0.30"]["value"]]
            ok = all(f"{g:.2f}" == t for g, t in zip(got, row[2:5]))
            out["checks"].append(dict(what=f"e2/tables.md summary {row[0]} {row[1]}", ok=ok, table=row[2:5], got=[f"{g:.2f}" for g in got]))
            if not ok:
                out["mismatches"].append(f"e2/tables.md summary {row[0]} {row[1]}: {row[2:5]} vs {[f'{g:.2f}' for g in got]}")
    for row in tabs[1]["rows"]:
        if row[1] in sc_map:
            sp, sc = sc_map[row[1]]
            a_, b_ = (E2_NAME[x] for x in row[0].split(" - "))
            v = out[sp]["scopes"][sc]["runs"][a_][{"cfg3": "vs_cfg3", "c": "vs_c", "e": "vs_e"}[b_]]["S"]
            txt = f"{v['value']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
            ok = txt == row[2]
            out["checks"].append(dict(what=f"e2/tables.md ΔS {row[0]} {row[1]}", ok=ok, table=row[2], got=txt))
            if not ok:
                out["mismatches"].append(f"e2/tables.md ΔS {row[0]} {row[1]}: {row[2]} vs {txt}")
    part = e2res["partial"]
    for row in tabs[2]["rows"]:
        p_ = part[row[0]][row[1]]
        got = [str(p_["n_i"])] + [f"{100 * p_[k]:.1f} %" for k in ("share_partial", "fail_partial", "share_ge_0_9", "fail_ge_0_9")]
        ok = got == row[2:7]
        out["checks"].append(dict(what=f"e2/tables.md relaxation {row[0]} {row[1]}", ok=ok, table=row[2:7], got=got))
        if not ok:
            out["mismatches"].append(f"e2/tables.md relaxation {row[0]} {row[1]}: {row[2:7]} vs {got}")
    # e_conf / e_cand solve caps as scored (from the e2 evaluations' solve checks)
    out["e2_caps"] = {sp: {k: sorted(s for s, v in loaded[f"{f}/results.json"]["checks"][r].items() if not s.startswith("_") and v["it"] == 40000)
                           for k, (f, r) in SRC[sp].items() if f.startswith("e2")} for sp in ("val", "train")}
    out["checks_summary"] = dict(n=len(out["checks"]), passed=sum(bool(c["ok"]) for c in out["checks"]))
    dst = PP.root("report_assets") / "sources" / "e_page_summary.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{out['checks_summary']}, {len(out['mismatches'])} mismatches -> {dst}")
    print("e train above G:", len(out["e_train_above_G"]), out["e_train_above_G"], "missing gap:", out["e_train_missing_gap"])
    for m in out["mismatches"]:
        print("  MISMATCH", m)


if __name__ == "__main__":
    main()
