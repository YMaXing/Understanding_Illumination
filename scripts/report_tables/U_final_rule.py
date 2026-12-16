#!/usr/bin/env python3
"""Report tables, item U3 (derived; owner's item 10): the pooled rule as re-applied at 13:59 on 2026-12-15
(pipeline-study 943b9d6; step-arm scoring c0580c0), for all 17 arms of training/tools/pooled_rule.py @ c82f9ee
(unchanged since d05f4ac):

  - every arm's pooled S, Delta S vs configuration 3 [95% CI], blocked-by list and completeness (re-computed; must equal
    eval/pooled_rule/results.json exactly);
  - Delta S vs configuration 3 [95% CI] on the pooled-79 members of the 42 (41) and of the 38 (38), every arm (new for
    the four step arms; the 12 earlier arms must equal U_rule_guards_by_scope.json exactly);
  - S per split (train 60, val without 084, val 20, the 42 (41), the 38 (38));
  - the final candidate against discrete + confidence, pooled 79 (Delta S, Delta ER_i, Delta ER_m);
  - each soft-step arm against its base arm, pooled 79 (Delta S, Delta ER_i, Delta ER_m);
  - the final candidate's guard lower bounds against configuration 3.

Read-only. Uses the copy of training/tools/pipeline_eval.py @ d05f4ac in U_rule_guards_by_scope.py (per_image, stats,
ci, tolerance, scope_block's vs_ref logic; pipeline_eval.py is unchanged from d05f4ac to c82f9ee) and pipeline_eval's
paired() (same resampled images as scope_block). Paired image bootstrap, B 2000, numpy default_rng(0), percentile 95%
CI, ratio of per-image sums. Image order as pooled_rule.py: sorted train + sorted val without taiwei_cui_084.

Self-check first (exits non-zero on any mismatch, exact float equality):
  - eval/pooled_rule/results.json (943b9d6): S_cfg3, every arm's S, dS_vs_cfg3 value and CI, blocked_by, passes,
    complete, the final candidate and eligible order, and every per-split S and blocked_by list;
  - eval/step4/results.json (c0580c0): every compare entry among the rule's arms (split, ER_i, ER_m, meanE_i, all six
    scopes) and every block's S, with step4's run names mapped (e_sobel_cont = Sobel continuous);
  - report/derived/rule_guards/U_rule_guards_by_scope.json (report-assets 41d6d5d): the 12 earlier arms' pooled-79
    the 42 / the 38 Delta S [CI].
Prints the SHA-256 of every input and its committed record.

Output: report/derived/final_rule/U_final_rule.{json,md} in the codebase-report worktree.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import U_rule_guards_by_scope as U  # noqa: E402  (pipeline_eval @ d05f4ac copy; main() not called)

PROJECT = U.PROJECT
EV = U.EV
REPO = PP.REPO
OUTD = REPO / "report" / "derived" / "final_rule"
REG = U.REG
PIN = "c82f9ee"
ARMS = dict(U.ARMS)
ARMS.update({  # pooled_rule.py @ c82f9ee (added at d05f4ac under deviation 9a6d23a)
    "e_step_r05_k08": (("step4_train", "e_step_r05_k08"), ("step4_val", "e_step_r05_k08")),
    "c_fuse_q02_step": (("step4_train", "c_fuse_q02_step"), ("step4_val", "c_fuse_q02_step")),
    "c_fcomb_q02_step": (("step4_train", "c_fcomb_q02_step"), ("step4_val", "c_fcomb_q02_step")),
    "c_fcomb_q05_step": (("step4_train", "c_fcomb_q05_step"), ("step4_val", "c_fcomb_q05_step")),
})
PLAIN = dict(U.PLAIN)
PLAIN.update({"cfg3": "configuration 3", "e_step_r05_k08": "Sobel soft step r0 0.5, k 8",
              "c_fuse_q02_step": "cue fusion q02 + soft step", "c_fcomb_q02_step": "combined refit q02 + soft step",
              "c_fcomb_q05_step": "combined refit q05 + soft step"})
BASE = {"e_step_r05_k08": "e", "c_fuse_q02_step": "c_fuse_q02", "c_fcomb_q02_step": "c_fcomb_q02",
        "c_fcomb_q05_step": "c_fcomb_q05"}
STEP4_NAME = {"e_sobel_cont": "e"}   # step4 run name -> rule arm name (others identical)
GNAME = dict(U.GNAME)
GNAME["long_range_not_improved (regions differ)"] = "long-range not improved"

# committed record of each input: (full SHA-256 or prefix as recorded, where)
D_PS = f"illumination_edge/DECISIONS.md @ pipeline-study {PIN}"
RECORDED = {k: (v[0], v[1].replace("DECISIONS @ d05f4ac", D_PS)) for k, v in U.RECORDED.items() if k != "pooled_rule/results.json"}
RECORDED.update({
    "pooled_rule/results.json": ("802164a87f21bf815b9726ee95610d04bd1c3a368f671842b63d708d5eb34a56",
                                 f"{D_PS}, pooled rule re-applied entry (943b9d6), full"),
    "pooled_rule/tables.md": ("88a1bcabe96b8bfe4924fe51d3a55fe23204d8ba6a7242ffbb3c89a88a6f7040",
                              f"{D_PS}, pooled rule re-applied entry (943b9d6), full"),
    "step4/results.json": ("85cca65a083ca223b3c1a209bc9bfe1c35b8efc332f40d8affdf23243f14056e",
                           f"{D_PS}, step arms scored entry (c0580c0), full"),
    "step4_train/rows.json": ("f3a9dd88", f"{D_PS}, step arms scored entry (c0580c0), 8-hex prefix"),
    "step4_val/rows.json": ("d5dcf48c", f"{D_PS}, step arms scored entry (c0580c0), 8-hex prefix"),
})
U1B = REPO / "report" / "derived" / "rule_guards" / "U_rule_guards_by_scope.json"
U1B_REC = ("f68ad78a97dfa44e6d9925a4109aa74e875f6788bbd06114dc9fc68dd7e84677",
           "report/tables_for_report.md @ report-assets 41d6d5d (item U notes, f68ad78a97df…); file committed at 41d6d5d")
G42, G38 = "the 42, pooled-79 members (train + val without 084)", "the 38, pooled-79 members (train + val without 084)"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paired(rows, x, y, images):
    """pipeline_eval.paired @ d05f4ac (x − y), restricted to S, ER_i, ER_m and meanE_i (points)."""
    idx = np.random.default_rng(U.SEED).integers(0, len(images), (U.B, len(images)))
    Ax, Ay = U.per_image(rows[x], images), U.per_image(rows[y], images)
    vx, vy, bx, by = U.stats(Ax.sum(0)), U.stats(Ay.sum(0)), U.stats(Ax[idx].sum(1)), U.stats(Ay[idx].sum(1))
    out = {}
    for h, (m, sc_) in {"split": ("S", 1.0), "ER_i": (f"ER_i@{U.TS:.2f}", 100.0), "ER_m": (f"ER_m@{U.TS:.2f}", 100.0),
                        "meanE_i": ("meanE_i", 100.0)}.items():
        out[h] = dict(value=float(vx[m] - vy[m]) * sc_, ci=[None if c is None else c * sc_ for c in U.ci(bx[m] - by[m])])
    return out


def main():
    bad = []
    inputs = {}
    for f in sorted(RECORDED):
        h = sha(EV / f)
        pre, where = RECORDED[f]
        ok = h.startswith(pre)
        kind = "full" if len(pre) == 64 else f"prefix {len(pre)} hex"
        inputs[f"pipeline_study/eval/{f}"] = dict(sha256=h, recorded=pre, record=where, match=ok, recorded_as=kind)
        print(f"input pipeline_study/eval/{f} sha256 {h} recorded {pre} ({kind}; {where}) {'MATCH' if ok else 'DIFFERS'}")
        if not ok:
            bad.append(f)
    h = sha(U1B)
    inputs["report/derived/rule_guards/U_rule_guards_by_scope.json"] = dict(sha256=h, recorded=U1B_REC[0], record=U1B_REC[1],
                                                                            match=h == U1B_REC[0], recorded_as="full")
    print(f"input {U1B.relative_to(REPO)} sha256 {h} recorded {U1B_REC[0]} ({U1B_REC[1]}) {'MATCH' if h == U1B_REC[0] else 'DIFFERS'}")
    if h != U1B_REC[0]:
        bad.append(str(U1B))
    if bad:
        raise SystemExit(f"hash check failed: {bad}")

    cache = {}
    get = lambda e: cache.setdefault(e, json.loads((EV / e / "rows.json").read_text()))
    sc1 = json.loads((EV / "stage1_rerank60" / "results.json").read_text())["scopes"]
    sc6 = json.loads((EV / "stage6" / "results.json").read_text())["scopes"]
    train = sorted(sc1["train"]["images"])
    val = sorted(sc6["val"]["images"])
    v19 = [s for s in val if s != U.X084]
    pooled = train + v19
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    the38 = set(sc1["the38"]["images"]) | set(sc6["the38"]["images"])
    p42, p38 = [s for s in pooled if s in the42], [s for s in pooled if s in the38]
    assert len(train) == 60 and len(val) == 20 and len(p42) == 41 and len(p38) == 38 and not (the42 & the38)
    rows, complete = {}, {}
    for arm, ((et, rt), (ev, rv)) in ARMS.items():
        Rt, Rv = get(et)[rt], get(ev)[rv]
        complete[arm] = all(s in Rt for s in train) and all(s in Rv for s in v19)
        rows[arm] = {**{s: Rt[s] for s in train if s in Rt}, **{s: Rv[s] for s in val if s in Rv}}
    stored = json.loads((EV / "pooled_rule" / "results.json").read_text())
    s4 = json.loads((EV / "step4" / "results.json").read_text())
    u1b = json.loads(U1B.read_text())["results"]
    fails = []

    # ---------------- self-check 1: the rule output (exact)
    kind = lambda a: "regions" if a == REG else "weights"
    res = {}
    for arm in ARMS:
        if arm == "cfg3":
            continue
        r = U.compare(rows, arm, pooled, kind(arm))
        bl = list(r["blocked_by"])
        if arm == REG:   # pooled_rule.py appends this after scope_block's own list
            bl = [b for b in bl if not b.startswith("long_range")] + ["long_range_not_improved (regions differ)"]
        r["blocked_rule"] = bl
        res[arm] = r
        st = stored["arms"][arm]
        ok = (r["S"] == st["S"] and r["dS"]["value"] == st["dS_vs_cfg3"]["value"] and r["dS"]["ci"] == st["dS_vs_cfg3"]["ci"]
              and bl == st["blocked_by"] and (not bl) == st["passes"] and st["kind"] == kind(arm))
        print(f"check rule pooled79 {arm}: S {r['S']} dS {U.fcf(r['dS'])} blocked {bl} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fails.append(("rule", arm))
    S3 = res["d"]["S_cfg3"]
    if S3 != stored["S_cfg3"] or complete != stored["complete"]:
        fails.append(("S_cfg3 / complete", S3, stored["S_cfg3"], complete, stored["complete"]))
    elig = [k for _, k in sorted((v["S"], k) for k, v in res.items() if not v["blocked_rule"] and v["S"] < S3)]
    if elig != stored["eligible_order"] or elig[0] != stored["final_candidate"]:
        fails.append(("eligible", elig, stored["eligible_order"], stored["final_candidate"]))
    final = elig[0]
    print(f"check final candidate {final} (stored {stored['final_candidate']}); eligible {elig}")
    per = {}
    for scn, im in (("train60", train), ("val_without_084", v19), ("val20", val)):
        per[scn] = {}
        for arm in ARMS:
            st = stored["per_split_information"][scn][arm]
            r = U.compare(rows, "d" if arm == "cfg3" else arm, im, "weights")
            S = r["S_cfg3"] if arm == "cfg3" else r["S"]
            per[scn][arm] = S
            if S != st["S"] or (arm != "cfg3" and r["blocked_by"] != st["blocked_by"]):
                fails.append(("per-split", scn, arm, S, st["S"]))
        print(f"check per-split {scn}: S and blocked_by for 17 arms -> {'OK' if not fails else 'see failures'}")

    # ---------------- new values (and self-check 2 / 3)
    sub = {}
    for gname, im in ((G42, p42), (G38, p38)):
        sub[gname] = {}
        for arm in ARMS:
            if arm == "cfg3":
                continue
            r = U.compare(rows, arm, im, "weights")
            sub[gname][arm] = dict(S=r["S"], S_cfg3=r["S_cfg3"], dS=r["dS"], n_images=len(im))
            if arm in u1b[gname]:
                o = u1b[gname][arm]
                ok = o["S"] == r["S"] and o["dS"]["value"] == r["dS"]["value"] and o["dS"]["ci"] == r["dS"]["ci"]
                print(f"check U1b {gname[:6]} {arm}: dS {U.fcf(r['dS'])} -> {'OK' if ok else 'MISMATCH'}")
                if not ok:
                    fails.append(("U1b", gname, arm))
    for g, im in ((G42, p42), (G38, p38)):
        per[g[:6]] = {arm: (sub[g]["d"]["S_cfg3"] if arm == "cfg3" else sub[g][arm]["S"]) for arm in ARMS}

    s4_scopes = {"pooled79": pooled, "train60": train, "val_without_084": v19, "val20": val, "pooled79_the42": p42,
                 "pooled79_the38": p38}
    for sc, im in s4_scopes.items():
        if s4["blocks"][sc]["images"] != im:
            fails.append(("step4 images", sc))
        for run, b in s4["blocks"][sc]["runs"].items():
            arm = STEP4_NAME.get(run, run)
            S = U.stats(U.per_image(rows[arm], im).sum(0))["S"]
            if float(S) != b["S"]["value"]:
                fails.append(("step4 block S", sc, run))
    n4 = 0
    for key, V in s4["compare"].items():
        x, y = [STEP4_NAME.get(t, t) for t in key.split(" - ")]
        for sc, d in V.items():
            r = paired(rows, x, y, s4_scopes[sc])
            for h in ("split", "ER_i", "ER_m", "meanE_i"):
                n4 += 1
                if r[h]["value"] != d[h]["value"] or r[h]["ci"] != d[h]["ci"]:
                    fails.append(("step4 compare", key, sc, h, r[h], d[h]))
    print(f"check step4/results.json: {n4} paired values and every block S -> {'OK' if not fails else 'see failures'}")
    if fails:
        print("SELF-CHECK FAILED:", fails)
        sys.exit(1)
    print("SELF-CHECK PASSED")

    vs_c = paired(rows, final, "c", pooled)
    step = {a: paired(rows, a, b, pooled) for a, b in BASE.items()}
    guards = res[final]["tolerance"]

    out = dict(script=Path(__file__).name, pin=f"pipeline-study {PIN}", inputs=inputs,
               bootstrap=dict(B=U.B, seed=U.SEED, ci="percentile 2.5/97.5", paired="image"), margin=U.MARGIN,
               scopes={"pooled 79": pooled, G42: p42, G38: p38}, S_cfg3=S3, final_candidate=final, eligible_order=elig,
               arms={a: dict(plain=PLAIN[a], kind=kind(a), complete_on_79=complete[a], S=res[a]["S"], dS_vs_cfg3=res[a]["dS"],
                             blocked_by=res[a]["blocked_rule"], passes=not res[a]["blocked_rule"],
                             dS_vs_cfg3_the42=sub[G42][a]["dS"], dS_vs_cfg3_the38=sub[G38][a]["dS"],
                             tolerance=res[a]["tolerance"]) for a in ARMS if a != "cfg3"},
               per_split_S={sc: dict(v) for sc, v in per.items()},
               final_vs_disc_conf=vs_c, step_vs_base={a: dict(base=BASE[a], **step[a]) for a in BASE})
    md = ["# Item U3 (derived): the pooled rule re-applied at 13:59 (943b9d6), all 17 arms", "",
          f"Script {Path(__file__).name}; rows as pooled_rule.py @ {PIN}; paired image bootstrap B {U.B}, rng {U.SEED}, "
          f"percentile 95% CI; tolerance margin {U.MARGIN}. Full precision (shortest float repr).", "",
          f"Configuration 3 pooled S: {S3}. Final candidate: {PLAIN[final]}.", "",
          "| arm | kind | complete on 79 | pooled S | ΔS vs configuration 3 [95% CI] | blocked by | passes | ΔS the 42 (41) [95% CI] | ΔS the 38 (38) [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in sorted((a for a in ARMS if a != "cfg3"), key=lambda a: res[a]["S"]):
        A = out["arms"][a]
        md.append(f"| {PLAIN[a]} | {A['kind']} | {'yes' if A['complete_on_79'] else 'no'} | {A['S']} | {U.fcf(A['dS_vs_cfg3'])} | "
                  f"{', '.join(GNAME.get(b, b) for b in A['blocked_by']) or 'none'} | {'yes' if A['passes'] else 'no'} | "
                  f"{U.fcf(A['dS_vs_cfg3_the42'])} | {U.fcf(A['dS_vs_cfg3_the38'])} |")
    md += ["", "S per split (information).", "", "| arm | train (60) | val without 084 (19) | val (20) | the 42 (41) | the 38 (38) | pooled 79 |",
           "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        md.append(f"| {PLAIN[a]} | {per['train60'][a]} | {per['val_without_084'][a]} | {per['val20'][a]} | {per['the 42'][a]} | "
                  f"{per['the 38'][a]} | {S3 if a == 'cfg3' else res[a]['S']} |")
    md += ["", f"Final candidate ({PLAIN[final]}) − discrete + confidence, pooled 79: ΔS {U.fcf(vs_c['split'])}; "
           f"ΔER_i {U.fcf(vs_c['ER_i'])}; ΔER_m {U.fcf(vs_c['ER_m'])}.", "",
           "Each soft-step arm − its base arm, pooled 79.", "", "| step arm | base | ΔS [95% CI] | ΔER_i [95% CI] | ΔER_m [95% CI] |",
           "|---|---|---|---|---|"]
    for a, b in BASE.items():
        d = step[a]
        md.append(f"| {PLAIN[a]} | {PLAIN[b]} | {U.fcf(d['split'])} | {U.fcf(d['ER_i'])} | {U.fcf(d['ER_m'])} |")
    md += ["", f"Final candidate's guards against configuration 3 (pooled 79; worsening, points; blocked if the lower bound > {U.MARGIN}).", "",
           "| guard | Δ [95% CI] |", "|---|---|"]
    for g, t in guards.items():
        md.append(f"| {GNAME.get(g, g)} | {U.fcf(t)} |")
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "U_final_rule.json").write_text(json.dumps(out, indent=1, default=float))
    (OUTD / "U_final_rule.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for p in ("U_final_rule.json", "U_final_rule.md"):
        print(f"output {OUTD / p} sha256 {sha(OUTD / p)}")


if __name__ == "__main__":
    main()
