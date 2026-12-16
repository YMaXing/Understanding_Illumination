#!/usr/bin/env python3
"""Report tables, item U (derived; owner ruling 4d): for every arm of the 01:10 pooled-rule table (459d005), the guard
lower bounds and Delta S vs configuration 3 [95% CI] on train (60), val without taiwei_cui_084 (19), val (20), the
pooled 79, and the 42 / the 38 within each of those scopes (members as each evaluation defines them: train members for
train, val members for val, both for the pooled 79).

Read-only. Re-implements training/tools/pipeline_eval.py @ d05f4ac (per_image, stats, ci, tolerance, scope_block's
vs_ref / tolerance / long-range logic) and training/tools/pooled_rule.py @ d05f4ac (ARMS sources, image order:
sorted train + sorted val without 084). Paired image bootstrap, B 2000, numpy default_rng(0), percentile 95% CI,
ratio of per-image sums. Guard kind per arm as pipeline_eval: weights kind (leak + six continuous errors) for every
arm, regions kind (split + six continuous errors; long-range must improve) for the region candidate.

Self-check first (exits non-zero on any mismatch): every stored pooled S, Delta S [CI] and blocked_by list in
eval/pooled_rule/results.json (exact float equality), the per-split S and blocked_by lists stored there, and the
pick's closest guard "mean E i +1.49 [+0.24, +2.83]" (DECISIONS 459d005). Prints the SHA-256 of every input.

Output: report/derived/rule_guards/U_rule_guards_by_scope.{json,md} in the codebase-report worktree.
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

PROJECT = PP.root("project")
EV = PP.root("pipeline_study") / "eval"
OUTD = PP.REPO / "report" / "derived" / "rule_guards"
T0, TS = 0.10, 0.30
TAUS = (T0, TS)
KINDS = ("i", "m", "s_random", "d_R")
B, SEED = 2000, 0
X084 = "taiwei_cui_084"
GUARD = ("meanE_i", "meanE_m", "meanE_s_random", "meanE_d_R", "leakfrac_i", "leakfrac_m")
HEADLINE3 = {"split": ("S", 1.0), "leak": (f"ER_s_random@{TS:.2f}", 100.0), "long_range": (f"ER_d_R@{TS:.2f}", 100.0)}
MARGIN = 0.5
CONT_GUARD = {k: (k, 100.0) for k in GUARD}
GUARDED = {"weights": {"leak": HEADLINE3["leak"], **CONT_GUARD}, "regions": {"split": HEADLINE3["split"], **CONT_GUARD}}
REG = "d_soft_conf.g_none.r_cand"
ARMS = {  # pooled_rule.py @ d05f4ac, the 13 arms complete at 01:10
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
    "c_fcomb_q02": (("cfcomb_train", "c_fcomb_q02"), ("cfcomb_val", "c_fcomb_q02")),
    "c_fcomb_q05": (("cfcomb_train", "c_fcomb_q05"), ("cfcomb_val", "c_fcomb_q05")),
}
PLAIN = {"d": "soft step + confidence", "c": "discrete + confidence", "e": "Sobel continuous",
         "d_mix": "soft step + confidence, mixed loss", REG: "soft step + confidence, candidate regions",
         "c_ceil": "+ ceiling contour", "c_lvl": "+ level control", "c_fuse_q02": "cue fusion q02",
         "c_fuse_q05": "cue fusion q05", "c_fuse_q10": "cue fusion q10", "c_fcomb_q02": "combined refit q02",
         "c_fcomb_q05": "combined refit q05"}
GNAME = {"leak": "leak", "split": "split (S)", "meanE_i": "mean E i", "meanE_m": "mean E m",
         "meanE_s_random": "mean E s_random", "meanE_d_R": "mean E d_R", "leakfrac_i": "leaked fraction i",
         "leakfrac_m": "leaked fraction m"}
# committed record of each input (prefix as recorded) -> checked below
RECORDED = {
    "stage1_rerank60/rows.json": ("b8c726ef5bd7e31b46d8", "DECISIONS @ d05f4ac, re-rank results entry (febbf31)"),
    "stage1_rerank60/results.json": ("64087bd3e99c3f5aa01f", "DECISIONS @ d05f4ac, re-rank results entry (febbf31)"),
    "losscheck60/rows.json": ("23ee889e5be2e4b5441c", "DECISIONS @ d05f4ac, loss-term re-rank entry (6c0b387)"),
    "stage6/rows.json": ("ad5f1244ab888099d93d", "DECISIONS @ d05f4ac, validation entry (13744)"),
    "stage6/results.json": ("0cbee1117ae97fe52dc5", "DECISIONS @ d05f4ac, validation entry (13744)"),
    "regions60_A/rows.json": ("9acfe00b37015801d2e9", "DECISIONS @ d05f4ac, region re-rank entry (5d3fa9a)"),
    "cceil_train/rows.json": ("57d0d0fb", "DECISIONS @ d05f4ac, c_ceil / c_lvl results entry (20158c6), 8-hex prefix"),
    "cceil_val/rows.json": ("e6e44660", "DECISIONS @ d05f4ac, c_ceil / c_lvl results entry (20158c6), 8-hex prefix"),
    "cfuse_train/rows.json": ("3a222417", "DECISIONS @ d05f4ac, c_fuse results entry (471aaf2), 8-hex prefix"),
    "cfuse_val/rows.json": ("ec6becd8", "DECISIONS @ d05f4ac, c_fuse results entry (471aaf2), 8-hex prefix"),
    "cfcomb_train/rows.json": ("a53a1073", "DECISIONS @ d05f4ac, c_fcomb results entry (771faa6), 8-hex prefix"),
    "cfcomb_val/rows.json": ("5f43a409", "DECISIONS @ d05f4ac, c_fcomb results entry (771faa6), 8-hex prefix"),
    "pooled_rule/results.json": ("6e5e64f7c26a", "DECISIONS @ d05f4ac, pooled rule entry (459d005)"),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- pipeline_eval @ d05f4ac (copied)
def per_image(rows_by_img, images):
    F = []
    for s in images:
        v = []
        R = rows_by_img.get(s, [])
        for t in TAUS:
            for k in KINDS:
                v += [sum(r[f"fail{t:.2f}"] for r in R if r["kind"] == k), sum(r[f"el{t:.2f}"] for r in R if r["kind"] == k)]
        for k in KINDS:
            E = [r["E"] for r in R if r["kind"] == k and r[f"el{T0:.2f}"] and r["E"] is not None and np.isfinite(r["E"])]
            v += [float(np.sum(E)), len(E)]
        for k in ("i", "m"):
            lf = [r["E"] / r["nI"] for r in R if r["kind"] == k and r[f"el{T0:.2f}"] and r["E"] is not None and r["nI"]
                  and np.isfinite(r["E"]) and np.isfinite(r["nI"]) and r["nI"] > 0]
            v += [float(np.sum(lf)), len(lf)]
        F.append(v)
    return np.array(F, float)


def col(t, k):
    return (TAUS.index(t) * len(KINDS) + KINDS.index(k)) * 2


NC = len(TAUS) * len(KINDS) * 2


def stats(S):
    S = np.asarray(S, float)
    rate = lambda t, k: S[..., col(t, k)] / np.where(S[..., col(t, k) + 1] > 0, S[..., col(t, k) + 1], np.nan)
    out = {}
    for t in TAUS:
        for k in KINDS:
            out[f"ER_{k}@{t:.2f}"] = rate(t, k)
        out[f"Split@{t:.2f}"] = (rate(t, "i") + rate(t, "m")) / 2
    out["S"] = 100 * out[f"Split@{TS:.2f}"]
    for j, k in enumerate(KINDS):
        a = NC + 2 * j
        out[f"meanE_{k}"] = S[..., a] / np.where(S[..., a + 1] > 0, S[..., a + 1], np.nan)
    for j, k in enumerate(("i", "m")):
        a = NC + 2 * len(KINDS) + 2 * j
        out[f"leakfrac_{k}"] = S[..., a] / np.where(S[..., a + 1] > 0, S[..., a + 1], np.nan)
    return out


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [None, None]


def tolerance(d, scale):
    v = d["value"] * scale
    lo, hi = (None, None) if d["ci"][0] is None else (d["ci"][0] * scale, d["ci"][1] * scale)
    return dict(value=v, ci=[lo, hi], blocked=bool(lo is not None and lo > MARGIN))


def compare(rows, arm, images, kind):
    """vs_ref block of pipeline_eval.scope_block for one arm against cfg3 on `images` (same idx for every arm)."""
    idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))
    A, R0 = per_image(rows[arm], images), per_image(rows["cfg3"], images)
    ea = A[:, [col(t, k) + 1 for t in TAUS for k in KINDS]]
    er = R0[:, [col(t, k) + 1 for t in TAUS for k in KINDS]]
    if not np.array_equal(ea, er):
        raise SystemExit(f"eligible pairs differ: {arm} vs cfg3")
    v, vo = stats(A.sum(0)), stats(R0.sum(0))
    b, bo = stats(A[idx].sum(1)), stats(R0[idx].sum(1))
    keys = ("S", f"ER_i@{TS:.2f}", f"ER_m@{TS:.2f}", f"ER_s_random@{TS:.2f}", f"ER_d_R@{TS:.2f}") + GUARD
    d = {k: dict(value=float(v[k] - vo[k]), ci=ci(b[k] - bo[k])) for k in keys}
    tol = {g: tolerance(d[m], sc) for g, (m, sc) in GUARDED[kind].items()}
    blocked = [g for g, t in tol.items() if t["blocked"]]
    lr = dict(value=d[HEADLINE3["long_range"][0]]["value"] * 100, ci=[c * 100 for c in d[HEADLINE3["long_range"][0]]["ci"]])
    lr_imp = bool(lr["ci"][1] < 0)
    if kind == "regions" and not lr_imp:
        blocked.append("long_range_not_improved")
    return dict(n_images=len(images), S=float(v["S"]), S_cfg3=float(vo["S"]), dS=d["S"], tolerance=tol,
                blocked_by=blocked, long_range=lr, long_range_improves=lr_imp,
                n_pairs={f"{k}@{TS:.2f}": int(A[:, col(TS, k) + 1].sum()) for k in KINDS})


def f2(x):
    return f"{x:+.2f}"


def ff(x):
    """full precision (shortest repr), signed"""
    return f"{x:+}"


def fcf(d):
    return f"{ff(d['value'])} [{ff(d['ci'][0])}, {ff(d['ci'][1])}]"


def fci(d):
    return f"{f2(d['value'])} [{f2(d['ci'][0])}, {f2(d['ci'][1])}]"


def main():
    files = sorted(RECORDED)
    bad = []
    for f in files:
        h = sha(EV / f)
        pre, where = RECORDED[f]
        ok = h.startswith(pre)
        print(f"input pipeline_study/eval/{f} sha256 {h} recorded {pre} ({where}) {'MATCH' if ok else 'DIFFERS'}")
        if not ok:
            bad.append(f)
    if bad:
        raise SystemExit(f"hash check failed: {bad}")
    cache = {}
    get = lambda e: cache.setdefault(e, json.loads((EV / e / "rows.json").read_text()))
    sc1 = json.loads((EV / "stage1_rerank60" / "results.json").read_text())["scopes"]
    sc6 = json.loads((EV / "stage6" / "results.json").read_text())["scopes"]
    train = sorted(sc1["train"]["images"])
    val = sorted(sc6["val"]["images"])
    v19 = [s for s in val if s != X084]
    pooled = train + v19
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    the38 = set(sc1["the38"]["images"]) | set(sc6["the38"]["images"])
    assert len(train) == 60 and len(val) == 20 and len(the42) == 42 and len(the38) == 38 and not (the42 & the38)
    rows = {}
    for arm, ((et, rt), (ev, rv)) in ARMS.items():
        Rt, Rv = get(et)[rt], get(ev)[rv]
        rows[arm] = {**{s: Rt[s] for s in train}, **{s: Rv[s] for s in val}}
    stored = json.loads((EV / "pooled_rule" / "results.json").read_text())

    # ---------------- self-check (exact)
    fails = []
    for arm in ARMS:
        if arm == "cfg3":
            continue
        kind = "regions" if arm == REG else "weights"
        r = compare(rows, arm, pooled, kind)
        st = stored["arms"][arm]
        bl = list(r["blocked_by"])
        bl = [b if b != "long_range_not_improved" else "long_range_not_improved (regions differ)" for b in bl]
        if arm == REG:   # pooled_rule.py appends this after scope_block's own list (which, regions kind, has none)
            bl = [b for b in bl if not b.startswith("long_range")] + ["long_range_not_improved (regions differ)"]
        ok = (r["S"] == st["S"] and r["dS"]["value"] == st["dS_vs_cfg3"]["value"] and r["dS"]["ci"] == st["dS_vs_cfg3"]["ci"]
              and bl == st["blocked_by"])
        print(f"check pooled79 {arm}: S {r['S']:.2f} dS {fci(r['dS'])} blocked {bl} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fails.append(("pooled", arm, r["S"], st["S"], r["dS"], st["dS_vs_cfg3"], bl, st["blocked_by"]))
    if compare(rows, "d", pooled, "weights")["S_cfg3"] != stored["S_cfg3"]:
        fails.append("S_cfg3")
    g = compare(rows, "c_fuse_q02", pooled, "weights")["tolerance"]["meanE_i"]
    gs = fci(g)
    print(f"check pick closest guard mean E i (stored +1.49 [+0.24, +2.83]): {gs}")
    if gs != "+1.49 [+0.24, +2.83]":
        fails.append(("pick guard", gs))
    for scn, im in (("train60", train), ("val_without_084", v19), ("val20", val)):
        for arm in ARMS:
            st = stored["per_split_information"][scn][arm]
            if arm == "cfg3":
                r = compare(rows, "d", im, "weights")
                if r["S_cfg3"] != st["S"]:
                    fails.append((scn, arm))
                continue
            r = compare(rows, arm, im, "weights")     # pooled_rule's per-split block uses the weights kind for all
            if not (r["S"] == st["S"] and r["blocked_by"] == st["blocked_by"]):
                fails.append((scn, arm, r["S"], st["S"], r["blocked_by"], st["blocked_by"]))
        print(f"check per-split {scn}: S and blocked_by for 13 arms -> {'OK' if not fails else 'see failures'}")
    if fails:
        print("SELF-CHECK FAILED:", fails)
        sys.exit(1)
    print("SELF-CHECK PASSED")

    # ---------------- new values
    scopes = {
        "train (60)": train, "val without 084 (19)": v19, "val (20)": val, "pooled 79": pooled,
        "the 42, train members": [s for s in train if s in the42], "the 38, train members": [s for s in train if s in the38],
        "the 42, val members": [s for s in val if s in the42], "the 38, val members": [s for s in val if s in the38],
        "the 42, val members without 084": [s for s in v19 if s in the42], "the 38, val members without 084": [s for s in v19 if s in the38],
        "the 42, pooled-79 members (train + val without 084)": [s for s in pooled if s in the42],
        "the 38, pooled-79 members (train + val without 084)": [s for s in pooled if s in the38],
    }
    out = dict(script=Path(__file__).name, inputs={f: sha(EV / f) for f in files}, bootstrap=dict(B=B, seed=SEED, ci="percentile 2.5/97.5"),
               margin=MARGIN, scopes={k: dict(n=len(v), images=v) for k, v in scopes.items()}, results={})
    md = ["# Item U (derived): guard lower bounds and ΔS vs configuration 3 by scope, the 01:10 rule arms", "",
          f"Script {Path(__file__).name}; paired image bootstrap B {B}, rng {SEED}, percentile 95% CI; tolerance margin {MARGIN}.",
          "Guard columns: lower bound of the paired 95% CI of the worsening (arm − configuration 3), points, full precision; blocked if > 0.5 (marked *).", ""]
    for scn, im in scopes.items():
        out["results"][scn] = {}
        md += [f"## {scn}, n = {len(im)}", "",
               "| arm | kind | S | ΔS [CI] | leak / split LB | mean E i | mean E m | mean E s_random | mean E d_R | leaked fr. i | leaked fr. m | long-range Δ [CI] | blocked by |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        S3 = None
        for arm in ARMS:
            if arm == "cfg3":
                continue
            kind = "regions" if arm == REG else "weights"
            r = compare(rows, arm, im, kind)
            S3 = r["S_cfg3"]
            out["results"][scn][arm] = r
            t = r["tolerance"]
            lb = lambda g: "–" if t[g]["ci"][0] is None else (ff(t[g]["ci"][0]) + ("*" if t[g]["blocked"] else ""))
            first = "split" if kind == "regions" else "leak"
            md.append(f"| {PLAIN[arm]} | {kind} | {r['S']} | {fcf(r['dS'])} | {first} {lb(first)} | " +
                      " | ".join(lb(g) for g in GUARD) + f" | {fcf(r['long_range'])} | {', '.join(GNAME.get(b, b) for b in r['blocked_by']) or 'none'} |")
        md += ["", f"Configuration 3 S on this scope: {S3}.", ""]
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "U_rule_guards_by_scope.json").write_text(json.dumps(out, indent=1, default=float))
    (OUTD / "U_rule_guards_by_scope.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for p in ("U_rule_guards_by_scope.json", "U_rule_guards_by_scope.md"):
        print(f"output {OUTD / p} sha256 {sha(OUTD / p)}")


if __name__ == "__main__":
    main()
