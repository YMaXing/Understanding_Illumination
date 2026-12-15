#!/usr/bin/env python3
"""Pipeline study, end-of-study protocol (DECISIONS 196a811; timing 281aa4d): the pooled final-candidate rule on the 79
development images (60 train + 19 val without taiwei_cui_084), from the stored grade rows of each arm's registered
solves. grade env:

    training/grade.sh tools/pooled_rule.py --check     # completeness only: which arms have rows on all 79; no score
    training/grade.sh tools/pooled_rule.py             # the rule

Rule: among arms with complete pooled solves, the arm with the lowest pooled S that passes the guards and the tolerance
rule against configuration 3 on the pooled data (stage kind weights; the region candidate: regions kind, and long-range
must improve with the paired CI below 0 because its regions differ). If none beats configuration 3 by point estimate,
the final candidate is c, the least-risk arm, for information.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

EV = PE.SHARED / "eval"
OUT = EV / "pooled_rule"
X084 = "taiwei_cui_084"
REG = "d_soft_conf.g_none.r_cand"
# arm -> ((train eval, run), (val eval, run)); as 196a811's table, plus the exploratory arms with pooled solves
ARMS = {
    "cfg3": (("stage1_rerank60", "a_cfg3.snapshot20k"), ("stage6", "cfg3.batch20k")),
    "d": (("losscheck60", "d_long"), ("stage6", "final.d_long")),
    "c": (("stage1_rerank60", "c_disc_conf.g_none.r_frozen"), ("stage6", "info.c_long")),
    "e": (("stage1_rerank60", "e_sobel_cont.g_none.r_frozen"), ("stage6", "info.e_long")),
    "d_mix": (("losscheck60", "d_soft_conf.g_none.r_frozen.l_mix"), ("stage6", "d_soft_conf.g_none.r_frozen.l_mix")),
    REG: (("regions60_A", "d_soft_conf.g_none.r_cand"), ("stage6", "info.cand_long")),
    "c_ceil": (("cceil_train", "cceil"), ("cceil_val", "cceil")),
    "c_lvl": (("cceil_train", "clvl"), ("cceil_val", "clvl")),
    "c_fuse_q02": (("cfuse_train", "c_fuse_q02"), ("cfuse_val", "c_fuse_q02")),
    "c_fuse_q05": (("cfuse_train", "c_fuse_q05"), ("cfuse_val", "c_fuse_q05")),
    "c_fuse_q10": (("cfuse_train", "c_fuse_q10"), ("cfuse_val", "c_fuse_q10")),
    "c_fcomb_q02": (("cfcomb_train", "c_fcomb_q02"), ("cfcomb_val", "c_fcomb_q02")),     # owner, bf091e9
    "c_fcomb_q05": (("cfcomb_train", "c_fcomb_q05"), ("cfcomb_val", "c_fcomb_q05")),
    # owner's final reopening, deviation 9a6d23a (step of 888b9a8, r0 0.5, k 8)
    "e_step_r05_k08": (("step4_train", "e_step_r05_k08"), ("step4_val", "e_step_r05_k08")),
    "c_fuse_q02_step": (("step4_train", "c_fuse_q02_step"), ("step4_val", "c_fuse_q02_step")),
    "c_fcomb_q02_step": (("step4_train", "c_fcomb_q02_step"), ("step4_val", "c_fcomb_q02_step")),
    "c_fcomb_q05_step": (("step4_train", "c_fcomb_q05_step"), ("step4_val", "c_fcomb_q05_step")),
}


def load():
    st = PE.CM.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    val = sorted(s for s, r in st.items() if r["split"] == "val")
    pooled = train + [s for s in val if s != X084]
    cache, rows, src, complete = {}, {}, {}, {}
    for arm, ((et, rt), (ev, rv)) in ARMS.items():
        rows[arm] = {}
        for e, r, stems in ((et, rt, train), (ev, rv, val)):
            if e not in cache:
                p = EV / e / "rows.json"
                cache[e] = json.loads(p.read_text()) if p.exists() else {}
            R = cache[e].get(r, {})
            for s in stems:
                if s in R:
                    rows[arm][s] = R[s]
        src[arm] = dict(train=f"eval/{et} {rt}", val=f"eval/{ev} {rv}")
        complete[arm] = all(s in rows[arm] for s in pooled)
    return rows, pooled, train, val, src, complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rows, pooled, train, val, src, complete = load()
    if a.check:
        print(json.dumps(dict(n_pooled=len(pooled), complete=complete, sources=src), indent=1))
        return
    arms = [k for k, v in complete.items() if v]
    if "cfg3" not in arms:
        raise SystemExit("configuration 3 lacks pooled rows")
    res = dict(rule="196a811", pooled_images=len(pooled), complete=complete, sources=src)
    W = PE.scope_block(rows, arms, pooled, "cfg3", None, "weights")
    G = PE.scope_block(rows, ["cfg3", REG], pooled, "cfg3", None, "regions") if REG in arms else None
    Scfg3 = W["runs"]["cfg3"]["S"]["value"]
    table = {}
    for k in arms:
        if k == "cfg3":
            continue
        b = W["runs"][k] if k != REG else G["runs"][k]
        blocked = list(b.get("blocked_by", []))
        if k == REG and not b["long_range_improves"]:
            blocked.append("long_range_not_improved (regions differ)")
        table[k] = dict(S=b["S"]["value"], dS_vs_cfg3=b["vs_ref"]["S"], blocked_by=blocked,
                        kind="regions" if k == REG else "weights", passes=not blocked,
                        beats_cfg3_point=b["S"]["value"] < Scfg3)
    eligible = sorted((v["S"], k) for k, v in table.items() if v["passes"] and v["beats_cfg3_point"])
    if eligible:
        final, how = eligible[0][1], "lowest pooled S among arms passing the guards and tolerance rule"
    else:
        final, how = "c", "no arm beats configuration 3 by point estimate while passing: c, the least-risk arm, for information"
    res.update(S_cfg3=Scfg3, arms=table, eligible_order=[k for _, k in eligible], final_candidate=final, how=how)
    per = {}
    for sc, im in (("train60", train), ("val_without_084", [s for s in val if s != X084]), ("val20", val)):
        B = PE.scope_block(rows, arms, im, "cfg3", None, "weights")
        per[sc] = {k: dict(S=B["runs"][k]["S"]["value"], blocked_by=B["runs"][k].get("blocked_by")) for k in arms}
    res["per_split_information"] = per
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda d: f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
    L = ["# Pooled final-candidate rule (DECISIONS 196a811)", "", f"Pooled images: {len(pooled)}; configuration 3 S {Scfg3:.2f}", "",
         "| arm | pooled S | ΔS vs configuration 3 | kind | blocked by | passes |", "|---|---|---|---|---|---|"]
    for k, v in sorted(table.items(), key=lambda kv: kv[1]["S"]):
        L.append(f"| {k} | {v['S']:.2f} | {f(v['dS_vs_cfg3'])} | {v['kind']} | {v['blocked_by']} | {v['passes']} |")
    L += ["", f"**Final candidate: {final}** ({how})", "", "Per split (information): S"]
    for sc, d in per.items():
        L.append(f"- {sc}: " + ", ".join(f"{k} {v['S']:.2f}" for k, v in d.items()))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
