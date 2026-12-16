#!/usr/bin/env python3
"""Pipeline study, Stage 6 diagnostics (DECISIONS 8efa6d9; analysis only, no solves, no new grade). log_chromaticity env:

    illumination_edge/run.sh ../training/tools/stage6_diag.py

Reads stored grade rows (eval/stage6, eval/losscheck60, eval/stage1_rerank60), the weight export's pair relaxations,
edge_profile_v2 profiles, the soft-step maps and the registered R files. Writes <Project>/pipeline_study/eval/stage6_diag/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CB = HERE.parents[2]
IE = CB / "illumination_edge"
sys.path.insert(0, str(IE))
import common as C  # noqa: E402
import pipeline_weights as PW  # noqa: E402
import confidence_sub as CF  # noqa: E402
import cone_sweep as CS  # noqa: E402

P = PP.root("pipeline_study")
EV = P / "eval"
OUT = EV / "stage6_diag"
W = CB / "edge_pipeline" / "outputs" / "pipeline_study" / "weights"
CONE = math.degrees(math.atan(0.06))          # 3.43 deg, the frozen material detector's cone
B, SEED = 2000, 0
X084 = "taiwei_cui_084"


def rows(path, run):
    R = json.loads((EV / path / "rows.json").read_text())[run]
    return {s: {r["id"]: r for r in L} for s, L in R.items()}


def per_image(R):
    out = {}
    for s, D in R.items():
        c = {k: [0, 0] for k in ("i", "m")}
        for r in D.values():
            if r["kind"] in c and r["el0.30"]:
                c[r["kind"]][0] += r["fail0.30"]
                c[r["kind"]][1] += 1
        er = {k: (100 * v[0] / v[1] if v[1] else None) for k, v in c.items()}
        out[s] = dict(ER_i=er["i"], ER_m=er["m"], n_i=c["i"][1], n_m=c["m"][1],
                      S=None if er["i"] is None or er["m"] is None else (er["i"] + er["m"]) / 2)
    return out


def boot_median_diff(a_by_img, b_by_img, seed=SEED):
    """median(b) − median(a) with an image bootstrap (each set resampled over its own images)."""
    rng = np.random.default_rng(seed)
    A = [np.array(v) for v in a_by_img.values() if len(v)]
    Bv = [np.array(v) for v in b_by_img.values() if len(v)]
    if not A or not Bv:
        return None
    pa, pb = np.concatenate(A), np.concatenate(Bv)
    d = float(np.median(pb) - np.median(pa))
    bs = []
    for _ in range(B):
        ra = np.concatenate([A[i] for i in rng.integers(0, len(A), len(A))])
        rb = np.concatenate([Bv[i] for i in rng.integers(0, len(Bv), len(Bv))])
        bs.append(np.median(rb) - np.median(ra))
    return dict(value=d, ci=np.percentile(bs, [2.5, 97.5]).tolist())


def q(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)])
    return dict(n=int(len(v)), median=float(np.median(v)) if len(v) else None,
                q1=float(np.percentile(v, 25)) if len(v) else None, q3=float(np.percentile(v, 75)) if len(v) else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.loads((CB / "metrics" / "splits" / "split100.json").read_text())["images"]
    st = {r["stem"]: r for r in st} if isinstance(st, list) else st
    alpha = {s: v["alpha_map"] for s, v in json.loads((IE / "outputs" / "shadow_isd" / "shadow_isd.json").read_text()).items()}
    group = lambda s: "the38" if st[s]["set"] == "draw54" else "the42"
    exp = json.loads((W / "export_pairs.json").read_text())
    relax = {a: {(s, r["id"]): r for s, A in exp.items() for r in A[a]} for a in ("a_cfg3", "c_disc_conf", "d_soft_conf")}
    prof = {(r["image"], r["id"]): r for r in map(json.loads, open(IE / "outputs" / "edge_profile_v2" / "pairs.jsonl"))}
    val = {"cfg3": rows("stage6", "cfg3.batch20k"), "d": rows("stage6", "final.d_long"), "c": rows("stage6", "info.c_long")}
    tr = {"cfg3": rows("losscheck60", "a_cfg3.snapshot20k"), "d": rows("losscheck60", "d_long"),
          "c": rows("stage1_rerank60", "c_disc_conf.g_none.r_frozen")}
    res = {}

    # 1. per image (val)
    pv = {k: per_image(v) for k, v in val.items()}
    img = []
    for s in sorted(pv["cfg3"]):
        r = dict(image=s, is084=s == X084, group=group(s), alpha=alpha[s], n_i=pv["cfg3"][s]["n_i"], n_m=pv["cfg3"][s]["n_m"])
        for arm in ("d", "c"):
            for k in ("S", "ER_i", "ER_m"):
                a, b = pv[arm][s][k], pv["cfg3"][s][k]
                r[f"{arm}_d{k}"] = None if a is None or b is None else a - b
        # newly failing shadow pairs under d (fail d, pass cfg3)
        r["d_new_i_fail"] = sum(1 for pid, x in val["d"][s].items() if x["kind"] == "i" and x["el0.30"] and x["fail0.30"]
                                and not val["cfg3"][s][pid]["fail0.30"])
        r["d_new_i_pass"] = sum(1 for pid, x in val["d"][s].items() if x["kind"] == "i" and x["el0.30"] and not x["fail0.30"]
                                and val["cfg3"][s][pid]["fail0.30"])
        img.append(r)
    img.sort(key=lambda r: -(r["d_dER_i"] or 0))
    res["per_image"] = img

    # 2. newly failing shadow pairs under d (val): causes, and the same pairs under c
    cases = []
    for s in sorted(val["d"]):
        new = [pid for pid, x in val["d"][s].items() if x["kind"] == "i" and x["el0.30"] and x["fail0.30"] and not val["cfg3"][s][pid]["fail0.30"]]
        if not new:
            continue
        Sm = np.load(C.OUT / "soft_step_conf" / "maps" / f"{s}.npz")["s_w0.1"].astype(np.float64)
        raw = np.load(CS.S6 / "inputs" / "raw" / f"{s}.npz")["illum"].astype(bool)
        Kc = CF.disc_kernel(C.dist_to(raw)).astype(np.float64)
        pairs, bands = PW.pair_bands(s, Sm.shape)
        bd = {p["id"]: b for p, b in zip(pairs, bands)}
        for pid in new:
            b = bd.get(pid)
            rd = relax["d_soft_conf"].get((s, pid), {}).get("value")
            rc = relax["c_disc_conf"].get((s, pid), {}).get("value")
            pr = prof.get((s, pid), {})
            th = math.degrees(math.acos(max(-1.0, min(1.0, pr["cos7"])))) if pr.get("cos7") is not None else None
            out_cone = th is not None and th > CONE

            def cause(rel, strong_max):
                if rel is None or b is None:
                    return "n/a"
                if rel >= 0.5:
                    return "relaxed (solve side)"
                if strong_max < 0.5:
                    return "weak"
                return "suppressed, outside cone" if out_cone else "suppressed, inside cone"
            s_max = float((0.95 * Sm[b[:, 0], b[:, 1]]).max()) if b is not None else None
            k_max = float((0.95 * Kc[b[:, 0], b[:, 1]]).max()) if b is not None else None
            cases.append(dict(image=s, id=pid, d_relax=rd, c_relax=rc, soft_step_max=s_max, raw_step_max=k_max, theta_deg=th,
                              d_cause=cause(rd, s_max), c_cause=cause(rc, k_max).replace("weak", "raw step missed")))
    tally = lambda key: {k: sum(1 for c in cases if c[key] == k) for k in sorted({c[key] for c in cases})}
    tally_wo = lambda key: {k: sum(1 for c in cases if c[key] == k and c["image"] != X084) for k in sorted({c[key] for c in cases})}
    res["new_fail_cases"] = dict(n=len(cases), d=tally("d_cause"), c=tally("c_cause"), cases=cases,
                                 n_without_084=sum(1 for c in cases if c["image"] != X084), d_without_084=tally_wo("d_cause"),
                                 c_without_084=tally_wo("c_cause"),
                                 per_image={s: sum(1 for c in cases if c["image"] == s) for s in sorted({c["image"] for c in cases})})

    # 3. train vs val distributions of shadow pairs (eligible at tau*), by d relaxed / missed
    def feats(R, stems):
        out = {}
        mats = {}
        for s in stems:
            m = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{s}.npz")["material"].astype(bool)
            mats[s] = C.dist_to(m)
        for s in stems:
            for pid, x in R[s].items():
                if x["kind"] != "i" or not x["el0.30"]:
                    continue
                rd = relax["d_soft_conf"].get((s, pid), {}).get("value")
                if rd is None:
                    continue
                pr = prof.get((s, pid), {})
                at = pr.get("at")
                key = "relaxed" if rd >= 0.5 else "missed"
                f = out.setdefault(key, {k: {} for k in ("contrast", "W", "alpha", "dist_material")})
                f["contrast"].setdefault(s, []).append(x["nI"])
                if pr.get("W") is not None and np.isfinite(pr["W"]) and not pr.get("W_cens"):
                    f["W"].setdefault(s, []).append(pr["W"])
                f["alpha"].setdefault(s, []).append(alpha[s])
                if at is not None:
                    f["dist_material"].setdefault(s, []).append(float(min(mats[s][at[0], at[1]], 1e3)))
        return out
    tr_stems = sorted(tr["d"]); va_stems = sorted(val["d"])
    ft, fv = feats(tr["d"], tr_stems), feats(val["d"], va_stems)
    dist = {}
    for key in ("relaxed", "missed"):
        for f in ("contrast", "W", "alpha", "dist_material"):
            a, b = ft.get(key, {}).get(f, {}), fv.get(key, {}).get(f, {})
            dist[f"{key}/{f}"] = dict(train=q([x for v in a.values() for x in v]), val=q([x for v in b.values() for x in v]),
                                      val_minus_train=boot_median_diff(a, b))
    cens = {nm: sum(1 for (s, pid), pr in prof.items() if pr["type"] == "i" and pr.get("W_cens") and st[s]["split"] == nm) for nm in ("train", "val")}
    res["distributions"] = dict(by=dist, W_censored_i_pairs=cens)

    # 4. level: relaxation rate at rho 0.5, train vs val, for d / c / cfg3 (all annotated i pairs; and eligible at tau*)
    lvl = {}
    for nm, R, stems in (("train", tr["d"], tr_stems), ("val", val["d"], va_stems), ("val_without_084", val["d"], [s for s in va_stems if s != X084])):
        for arm, key in (("d", "d_soft_conf"), ("c", "c_disc_conf"), ("cfg3", "a_cfg3")):
            allv = [r["value"] for (s, pid), r in relax[key].items() if s in stems and r["type"] == "i"]
            elv = [relax[key][(s, pid)]["value"] for s in stems for pid, x in R[s].items() if x["kind"] == "i" and x["el0.30"] and (s, pid) in relax[key]]
            lvl[f"{nm}/{arm}"] = dict(all_i=dict(n=len(allv), recall=float(np.mean([v >= 0.5 for v in allv]))),
                                       eligible_i=dict(n=len(elv), recall=float(np.mean([v >= 0.5 for v in elv]))),
                                       mean_relax_eligible=float(np.mean(elv)))
    # failure rates of relaxed / missed eligible shadow pairs under d, train vs val (solve side vs detection side)
    for nm, R, stems in (("train", tr["d"], tr_stems), ("val", val["d"], va_stems), ("val_without_084", val["d"], [s for s in va_stems if s != X084])):
        for key in ("relaxed", "missed"):
            fl = [x["fail0.30"] for s in stems for pid, x in R[s].items() if x["kind"] == "i" and x["el0.30"] and (s, pid) in relax["d_soft_conf"]
                  and ((relax["d_soft_conf"][(s, pid)]["value"] >= 0.5) == (key == "relaxed"))]
            lvl[f"{nm}/d_fail_rate_{key}"] = dict(n=len(fl), rate=float(np.mean(fl)) if fl else None)
    # supplementary, added after the registered items (not registered; information for item 5): d's failure rate on its
    # relaxed eligible shadow pairs by relaxation strength; strength of the 36 relaxed new-fail pairs
    bins = (("0.50-0.80", 0.5, 0.8), ("0.80-0.90", 0.8, 0.9), ("0.90-0.95", 0.9, 1.0))
    sup = {}
    for nm, R, stems in (("train", tr["d"], tr_stems), ("val", val["d"], va_stems), ("val_without_084", val["d"], [s for s in va_stems if s != X084])):
        for lab, lo, hi in bins:
            fl = [x["fail0.30"] for s in stems for pid, x in R[s].items() if x["kind"] == "i" and x["el0.30"]
                  and (s, pid) in relax["d_soft_conf"] and lo <= relax["d_soft_conf"][(s, pid)]["value"] < hi]
            sup[f"{nm}/{lab}"] = dict(n=len(fl), rate=float(np.mean(fl)) if fl else None)
    sup["new_fail_relaxed_d_relax"] = q([c["d_relax"] for c in cases if c["d_cause"].startswith("relaxed")])
    sup["new_fail_relaxed_cfg3_relax"] = q([relax["a_cfg3"].get((c["image"], c["id"]), {}).get("value") for c in cases
                                           if c["d_cause"].startswith("relaxed")])
    res["level"] = lvl
    res["supplementary_strength"] = sup
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))

    # tables
    L = ["# Stage 6 diagnostics (val used for diagnosis; DECISIONS 8efa6d9)", "", "## 1. Per val image (points, τ*; ranked by d's ΔER_i)", "",
         "| image | group | α | n_i | d ΔS | d ΔER_i | d ΔER_m | new i fails / new i passes (d) | c ΔS | c ΔER_i | c ΔER_m |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if v is None else f"{v:+.1f}"
    for r in img:
        L.append(f"| {r['image']}{' (084)' if r['is084'] else ''} | {r['group']} | {r['alpha']:.1f} | {r['n_i']} | {f(r['d_dS'])} | {f(r['d_dER_i'])} | {f(r['d_dER_m'])} | "
                 f"{r['d_new_i_fail']} / {r['d_new_i_pass']} | {f(r['c_dS'])} | {f(r['c_dER_i'])} | {f(r['c_dER_m'])} |")
    nf = res["new_fail_cases"]
    L += ["", f"## 2. Shadow pairs failing under d, passing under configuration 3 (val): {nf['n']}", "",
          f"- d: {nf['d']}", f"- the same pairs under c: {nf['c']}", f"- without 084 ({nf['n_without_084']}): d {nf['d_without_084']}; c {nf['c_without_084']}", f"- per image: {nf['per_image']}", ""]
    L += ["## 3. Shadow pairs (eligible at τ*), train vs val", "", "| set / feature | train median [q1, q3] (n) | val median [q1, q3] (n) | val − train median [95% CI] |", "|---|---|---|---|"]
    for k, v in dist.items():
        t, w, d = v["train"], v["val"], v["val_minus_train"]
        g = lambda x: "–" if x["median"] is None else f"{x['median']:.3f} [{x['q1']:.3f}, {x['q3']:.3f}] ({x['n']})"
        L.append(f"| {k} | {g(t)} | {g(w)} | {'–' if not d else f'{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]'} |")
    L += ["", f"Censored widths (i pairs): {cens}", "", "## 4. Level (pair-level i recall at ρ 0.5)", "", "| set / arm | all i pairs | eligible i at τ* | mean relaxation (eligible) |", "|---|---|---|---|"]
    for k, v in lvl.items():
        if "fail_rate" in k:
            continue
        L.append(f"| {k} | {100 * v['all_i']['recall']:.1f} % ({v['all_i']['n']}) | {100 * v['eligible_i']['recall']:.1f} % ({v['eligible_i']['n']}) | {v['mean_relax_eligible']:.3f} |")
    L += ["", "d's shadow-pair failure rate at τ*, by whether d relaxes the pair:", ""]
    for k, v in lvl.items():
        if "fail_rate" in k:
            L.append(f"- {k}: {'–' if v['rate'] is None else f'{100 * v['rate']:.1f} %'} (n {v['n']})")
    L += ["", "## Supplementary (added after registration; information only): d's failure rate on relaxed eligible shadow pairs by relaxation strength", ""]
    for k, v in sup.items():
        if "/" in k:
            L.append(f"- {k}: {'–' if v['rate'] is None else f'{100 * v['rate']:.1f} %'} (n {v['n']})")
    a_, b_ = sup["new_fail_relaxed_d_relax"], sup["new_fail_relaxed_cfg3_relax"]
    L.append(f"- the relaxed new-fail pairs: d relaxation median {a_['median']:.3f} [{a_['q1']:.3f}, {a_['q3']:.3f}] (n {a_['n']}); "
             f"configuration 3 on the same pairs median {b_['median']:.3f} [{b_['q1']:.3f}, {b_['q3']:.3f}]")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
