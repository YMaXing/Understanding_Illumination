#!/usr/bin/env python3
"""Pipeline study, strength checks (DECISIONS 23f6e14; train only, val as diagnosis in item 3; analysis only, no solves).
log_chromaticity env:

    illumination_edge/run.sh ../training/tools/strength_checks.py

Reads stored grade rows (eval/stage1_rerank60, eval/stage1, eval/stage6), the weight export's pair relaxations, the
stored d R maps, the soft-step maps and edge_profile_v2. Writes <Project>/pipeline_study/eval/strength/.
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

P = PP.root("pipeline_study")
EV = P / "eval"
OUT = EV / "strength"
W = CB / "edge_pipeline" / "outputs" / "pipeline_study" / "weights"
CONE = math.degrees(math.atan(0.06))
B, SEED = 2000, 0
X084 = "taiwei_cui_084"
KINDS = ("i", "m")
BANDS = (("<0.5", 0.0, 0.5), ("0.5-0.8", 0.5, 0.8), ("0.8-0.9", 0.8, 0.9), (">=0.9", 0.9, 9.0))
EDGES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])     # 10 base bins; the last is [0.9, 0.95]
NB = len(EDGES) + 1
TS = (0.5, 0.6, 0.7, 0.8)
ARMKEY = {"a": "a_cfg3", "b": "b_disc_cand", "c": "c_disc_conf", "d": "d_soft_conf", "e": "e_sobel_cont"}


def rows(path, run):
    R = json.loads((EV / path / "rows.json").read_text())[run]
    return {s: {r["id"]: r for r in L if r["kind"] in KINDS and r["el0.30"]} for s, L in R.items()}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [None, None]


def val_ci(v, bs):
    return dict(value=float(v), ci=ci(bs))


def band_of(v):
    for lab, lo, hi in BANDS:
        if lo <= v < hi:
            return lab
    raise ValueError(v)


def binidx(v):
    return int(np.digitize(v, EDGES))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exp = json.loads((W / "export_pairs.json").read_text())
    relax = {a: {(s, r["id"]): r for s, A in exp.items() for r in A[k]} for a, k in ARMKEY.items()}
    prof = {(r["image"], r["id"]): r for r in map(json.loads, open(IE / "outputs" / "edge_profile_v2" / "pairs.jsonl"))}
    tr = {a: rows("stage1_rerank60", f"{ARMKEY[a]}.g_none.r_frozen" if a != "a" else "a_cfg3.snapshot20k") for a in "acde"}
    s12 = {a: rows("stage1", f"{ARMKEY[a]}.g_none.r_frozen") for a in "bd"}
    va = {"d": rows("stage6", "final.d_long"), "c": rows("stage6", "info.c_long")}
    stems = sorted(tr["d"])
    stems12 = sorted(s12["b"])
    vstems = sorted(va["d"])
    rng = np.random.default_rng(SEED)
    idx60 = rng.integers(0, len(stems), (B, len(stems)))
    idx12 = np.random.default_rng(SEED).integers(0, len(stems12), (B, len(stems12)))
    res = dict(runs=dict(train="stage1_rerank60 (a_cfg3.snapshot20k, c/d/e .g_none.r_frozen)", b12="stage1 b/d on the 12",
                         val="stage6 final.d_long / info.c_long"))
    # eligible sets identical across arms; every eligible pair has an export value
    for R in list(tr.values())[1:]:
        assert {s: set(v) for s, v in R.items()} == {s: set(v) for s, v in tr["a"].items()}
    missing = sum(1 for a in "acde" for s in stems for pid in tr[a][s] if (s, pid) not in relax[a])
    assert missing == 0, missing

    def table(R, arm, stl):
        """list of (stem, kind, v, fail) for eligible pairs."""
        return [(s, x["kind"], relax[arm][(s, pid)]["value"], int(x["fail0.30"])) for s in stl for pid, x in R[s].items()]

    # ------------------------------------------------------------ 1. material pairs by d's band
    nm_img = np.array([sum(1 for x in tr["d"][s].values() if x["kind"] == "m") for s in stems], float)
    fd = np.zeros((len(stems), len(BANDS))); fa = np.zeros_like(fd); nb = np.zeros_like(fd)
    for j, s in enumerate(stems):
        for pid, x in tr["d"][s].items():
            if x["kind"] != "m":
                continue
            k = [b[0] for b in BANDS].index(band_of(relax["d"][(s, pid)]["value"]))
            nb[j, k] += 1; fd[j, k] += x["fail0.30"]; fa[j, k] += tr["a"][s][pid]["fail0.30"]
    it1 = {}
    for k, (lab, _, _) in enumerate(BANDS):
        con = 100 * (fd[:, k].sum() - fa[:, k].sum()) / nm_img.sum()
        bcon = 100 * (fd[idx60, k].sum(1) - fa[idx60, k].sum(1)) / nm_img[idx60].sum(1)
        it1[lab] = dict(n=int(nb[:, k].sum()), fail_d=float(fd[:, k].sum() / max(nb[:, k].sum(), 1)),
                        fail_cfg3=float(fa[:, k].sum() / max(nb[:, k].sum(), 1)), contribution_dERm=val_ci(con, bcon))
    tot = 100 * (fd.sum() - fa.sum()) / nm_img.sum()
    it1["total_dERm_d_vs_cfg3"] = val_ci(tot, 100 * (fd[idx60].sum((1, 2)) - fa[idx60].sum((1, 2))) / nm_img[idx60].sum(1))
    res["item1"] = it1

    # ------------------------------------------------------------ 2. sources of partial relaxation (and pixel data for 5)
    parts, gate_err = [], 0.0
    sel = {t: {} for t in TS}          # selective v' per (stem, pid), pixel-wise over the band
    for s in stems:
        Rd = np.load(W / "d_soft_conf" / f"{s}.npz")["R"].astype(np.float64)
        Sm = np.load(C.OUT / "soft_step_conf" / "maps" / f"{s}.npz")["s_w0.1"].astype(np.float64)
        pairs, bands = PW.pair_bands(s, Rd.shape)
        bd = {p["id"]: b for p, b in zip(pairs, bands)}
        fc_map = np.where(Sm > 0, Rd / np.where(Sm > 0, Sm, 1), 0.0)
        for pid, x in tr["d"][s].items():
            r = relax["d"][(s, pid)]
            b = bd[pid]
            vb = 0.95 * Rd[b[:, 0], b[:, 1]]
            gate_err = max(gate_err, abs(float(vb.max()) - r["value"]))
            for t in TS:
                sel[t][(s, pid)] = float(np.where(vb >= t, 0.95 * fc_map[b[:, 0], b[:, 1]], vb).max())
            v = r["value"]
            if not (0.5 <= v < 0.9):
                continue
            y, xx = r["at"]
            fs, fcv = float(Sm[y, xx]), float(fc_map[y, xx])
            src = "step" if -math.log(max(fs, 1e-12)) >= -math.log(max(fcv, 1e-12)) else "confidence"
            pr = prof.get((s, pid), {})
            th = math.degrees(math.acos(max(-1.0, min(1.0, pr["cos7"])))) if pr.get("cos7") is not None else None
            if src == "confidence":
                src = "confidence, cone n/a" if th is None else ("cone alignment (outside the cone)" if th > CONE
                                                                 else "confidence suppression (inside the cone)")
            parts.append(dict(image=s, id=pid, kind=x["kind"], v=v, f_step=fs, f_conf=fcv, theta=th, source=src,
                              step_alone=0.95 * fs < 0.9, conf_alone=0.95 * fcv < 0.9, fail_d=int(x["fail0.30"])))
    assert gate_err <= 1e-6, gate_err
    it2 = dict(gate_max_abs_err=gate_err)
    for k in KINDS:
        P_ = [p for p in parts if p["kind"] == k]
        srcs = sorted({p["source"] for p in P_})
        it2[k] = dict(n=len(P_), source={sv: sum(1 for p in P_ if p["source"] == sv) for sv in srcs},
                      fail_rate_by_source={sv: float(np.mean([p["fail_d"] for p in P_ if p["source"] == sv])) for sv in srcs},
                      step_alone_below_0_9=sum(p["step_alone"] for p in P_), conf_alone_below_0_9=sum(p["conf_alone"] for p in P_),
                      both_below_0_9=sum(p["step_alone"] and p["conf_alone"] for p in P_),
                      median_f_step=float(np.median([p["f_step"] for p in P_])) if P_ else None,
                      median_f_conf=float(np.median([p["f_conf"] for p in P_])) if P_ else None)
    it2["pairs"] = parts
    res["item2"] = it2
    step_share_i = it2["i"]["source"].get("step", 0) / max(it2["i"]["n"], 1)

    # ------------------------------------------------------------ 3. d vs c at matched strength
    def matched(Rd_, Rc_, stl):
        n = len(stl)
        idx = np.random.default_rng(SEED).integers(0, n, (B, n))
        out = {}
        for k in KINDS:
            A = {a: np.zeros((n, len(BANDS), 2)) for a in "dc"}
            for j, s in enumerate(stl):
                for a, R_ in (("d", Rd_), ("c", Rc_)):
                    for pid, x in R_[s].items():
                        if x["kind"] != k:
                            continue
                        kb = [b[0] for b in BANDS].index(band_of(relax[a][(s, pid)]["value"]))
                        A[a][j, kb, 0] += x["fail0.30"]; A[a][j, kb, 1] += 1

            def stat(Ad, Ac):
                pd_ = Ad[..., 0] / np.where(Ad[..., 1] > 0, Ad[..., 1], np.nan)
                pc_ = Ac[..., 0] / np.where(Ac[..., 1] > 0, Ac[..., 1], np.nan)
                wc = Ac[..., 1] / Ac[..., 1].sum(-1, keepdims=True)
                m = 100 * np.nansum(wc * (pd_ - pc_), -1)
                raw = 100 * (Ad[..., 0].sum(-1) / Ad[..., 1].sum(-1) - Ac[..., 0].sum(-1) / Ac[..., 1].sum(-1))
                return m, raw, pd_, pc_
            m, raw, pd_, pc_ = stat(A["d"].sum(0), A["c"].sum(0))
            mb, rawb, _, _ = stat(A["d"][idx].sum(1), A["c"][idx].sum(1))
            out[k] = dict(bands={lab: dict(n_d=int(A["d"][:, j, 1].sum()), fail_d=None if np.isnan(pd_[j]) else float(pd_[j]),
                                           n_c=int(A["c"][:, j, 1].sum()), fail_c=None if np.isnan(pc_[j]) else float(pc_[j]))
                                  for j, (lab, _, _) in enumerate(BANDS)},
                          raw_d_minus_c=val_ci(raw, rawb), matched_d_minus_c=val_ci(m, mb))
            mm = out[k]["matched_d_minus_c"]
            out[k]["vanishes"] = bool(abs(mm["value"]) <= 0.5 and mm["ci"][0] <= 0 <= mm["ci"][1])
        return out
    res["item3"] = dict(train=matched(tr["d"], tr["c"], stems),
                        val_without_084=matched(va["d"], va["c"], [s for s in vstems if s != X084]),
                        val=matched(va["d"], va["c"], vstems))

    # supplementary, added after the registered items (not registered; information): the same pairs, d's band against
    # another arm (shared setup) that relaxes them at >= 0.9: failure rate under d and under that arm
    sup = {}
    for k in KINDS:
        for o in ("a", "c"):
            for lab, lo, hi in BANDS:
                L_ = [(x["fail0.30"], tr[o][s][pid]["fail0.30"]) for s in stems for pid, x in tr["d"][s].items()
                      if x["kind"] == k and lo <= relax["d"][(s, pid)]["value"] < hi and relax[o][(s, pid)]["value"] >= 0.9]
                sup[f"{k}/{ {'a': 'cfg3', 'c': 'c'}[o]}/d {lab}"] = dict(n=len(L_), fail_d=float(np.mean([a for a, _ in L_])) if L_ else None,
                                                                       fail_other=float(np.mean([b for _, b in L_])) if L_ else None)
    res["supplementary_same_pairs"] = sup

    # ------------------------------------------------------------ 4. strength model
    def counts(R, arm, stl, vfun=None):
        """(n_img, kind, NB, 2): fails and pairs per base bin of the pair's relaxation (vfun overrides the value)."""
        A = np.zeros((len(stl), len(KINDS), NB, 2))
        for j, s in enumerate(stl):
            for pid, x in R[s].items():
                v = relax[arm][(s, pid)]["value"] if vfun is None else vfun(s, pid)
                A[j, KINDS.index(x["kind"]), binidx(v), 0] += x["fail0.30"]
                A[j, KINDS.index(x["kind"]), binidx(v), 1] += 1
        return A
    Dfit = counts(tr["d"], "d", stems)
    groups = {}
    for ki, k in enumerate(KINDS):
        n = Dfit[:, ki, :, 1].sum(0)
        G = [[j] for j in range(NB)]
        j = len(G) - 1
        while j >= 1:
            if sum(n[g] for g in G[j]) < 20:
                G[j - 1] = G[j - 1] + G[j]; del G[j]
            j -= 1
        if len(G) > 1 and sum(n[g] for g in G[0]) < 20:
            G[1] = G[0] + G[1]; del G[0]
        groups[k] = G

    def fit(Dsum):
        """Dsum (kind, NB, 2) -> per kind, per base bin failure probability (merged groups)."""
        p = np.full((len(KINDS), NB), np.nan)
        for ki, k in enumerate(KINDS):
            for g in groups[k]:
                f, n = Dsum[ki, g, 0].sum(), Dsum[ki, g, 1].sum()
                p[ki, g] = f / n if n > 0 else np.nan
        return p

    def er_of(Asum, p=None):
        """Asum (kind, NB, 2): actual (p None) or predicted ER per kind (rates) and S (points)."""
        if p is None:
            er = Asum[..., 0].sum(-1) / Asum[..., 1].sum(-1)
        else:
            er = np.nansum(Asum[..., 1] * p, -1) / Asum[..., 1].sum(-1)
        return dict(ER_i=100 * er[..., 0], ER_m=100 * er[..., 1], S=100 * (er[..., 0] + er[..., 1]) / 2)

    p_full = fit(Dfit.sum(0))
    p_boot = np.stack([fit(Dfit[i].sum(0)) for i in idx60])
    p_boot = np.where(np.isnan(p_boot), p_full[None], p_boot)
    model = {k: dict(groups=[[float(EDGES[g[0] - 1]) if g[0] > 0 else 0.0, float(EDGES[g[-1]]) if g[-1] < NB - 1 else 0.95] for g in groups[k]],
                     p=[float(p_full[ki, g[0]]) for g in groups[k]],
                     n=[int(Dfit[:, ki, g, 1].sum()) for g in groups[k]]) for ki, k in enumerate(KINDS)}

    def check(A, idx):
        """actual, predicted and error with CI (model refit on the 60 resample, arm on its own resample)."""
        act, pre = er_of(A.sum(0)), er_of(A.sum(0), p_full)
        actb = er_of(A[idx].sum(1))
        preb = {k: np.array([er_of(A[i].sum(0), p_boot[b_])[k] for b_, i in enumerate(idx)]) for k in ("ER_i", "ER_m", "S")}
        return {k: dict(actual=float(act[k]), predicted=float(pre[k]), error=val_ci(act[k] - pre[k], actb[k] - preb[k]))
                for k in ("ER_i", "ER_m", "S")}
    arms4 = {a: counts(tr[a], a, stems) for a in "acde"}
    it4 = dict(model=model, check={a: check(arms4[a], idx60) for a in "acde"})
    it4["check"]["b (the 12)"] = check(counts(s12["b"], "b", stems12), idx12)
    it4["check"]["d (the 12, information)"] = check(counts(s12["d"], "d", stems12), idx12)
    ok = {a: all(abs(it4["check"][a][k]["error"]["value"]) <= lim for k, lim in (("S", 1.0), ("ER_i", 2.0), ("ER_m", 2.0)))
          for a in ("b (the 12)", "c", "e")}
    it4["validates_per_arm"] = ok
    it4["validates"] = all(ok.values())
    res["item4"] = it4

    # ------------------------------------------------------------ 5. variants
    it5 = dict(step_share_partial_i=step_share_i, selective_built=step_share_i >= 0.5)
    variants = {f"decisive_t{t}": (lambda t: (lambda s, pid: 0.95 if relax["d"][(s, pid)]["value"] >= t else relax["d"][(s, pid)]["value"]))(t)
                for t in TS}
    if it5["selective_built"]:
        variants.update({f"selective_t{t}": (lambda t: (lambda s, pid: sel[t][(s, pid)]))(t) for t in TS})
    Ad, Aa = arms4["d"], arms4["a"]
    pred = {}
    for nm, vf in variants.items():
        A = counts(tr["d"], "d", stems, vf)
        pv = er_of(A.sum(0), p_full)
        pb = {k: np.array([er_of(A[i].sum(0), p_boot[b_])[k] for b_, i in enumerate(idx60)]) for k in ("ER_i", "ER_m", "S")}
        db = {k: np.array([er_of(Ad[i].sum(0), p_boot[b_])[k] for b_, i in enumerate(idx60)]) for k in ("ER_i", "ER_m", "S")}
        ab = er_of(Aa[idx60].sum(1))
        dv, av = er_of(Ad.sum(0), p_full), er_of(Aa.sum(0))
        pred[nm] = {k: dict(predicted=float(pv[k]), vs_d=val_ci(pv[k] - dv[k], pb[k] - db[k]),
                            vs_cfg3=val_ci(pv[k] - av[k], pb[k] - ab[k])) for k in ("ER_i", "ER_m", "S")}
        pred[nm]["n_pairs_changed"] = int(sum(1 for s in stems for pid in tr["d"][s] if abs(vf(s, pid) - relax["d"][(s, pid)]["value"]) > 1e-9))
    it5["predictions"] = pred
    if it4["validates"]:
        el = [(nm, v["S"]["predicted"], v["S"]["vs_d"]["value"]) for nm, v in pred.items() if v["S"]["vs_d"]["value"] <= -0.5]
        el.sort(key=lambda r: r[1])
        rec = []
        for r in el:
            if len(rec) == 2:
                break
            rec.append(r)
        # ties within 0.1 point go to the larger t
        if len(el) > 2 and abs(el[2][1] - rec[1][1]) <= 0.1 and float(el[2][0].split("_t")[1]) > float(rec[1][0].split("_t")[1]):
            rec[1] = el[2]
        it5["recommended"] = [r[0] for r in rec]
        it5["rule"] = "item 4 validated: two lowest predicted S with predicted ΔS vs d ≤ −0.5"
    else:
        it5["recommended"] = ["decisive_t0.6", "decisive_t0.8"]
        it5["rule"] = "item 4 did not validate: t 0.6 and 0.8 decisive, as the owner fixed in advance"
    res["item5"] = it5
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tables(res)


def tables(res):
    f2 = lambda d: f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
    pc = lambda v: "–" if v is None else f"{100 * v:.1f} %"
    L = ["# Strength checks (train only; DECISIONS 23f6e14)", "", "## 1. Material pairs by d's relaxation band (train 60)", "",
         "| d band | n | fail d | fail cfg3 | contribution to d ΔER_m vs cfg3 (points) |", "|---|---|---|---|---|"]
    for lab, _, _ in BANDS:
        r = res["item1"][lab]
        L.append(f"| {lab} | {r['n']} | {pc(r['fail_d'])} | {pc(r['fail_cfg3'])} | {f2(r['contribution_dERm'])} |")
    L += [f"| total | | | | {f2(res['item1']['total_dERm_d_vs_cfg3'])} |", "", "## 2. Sources of partial relaxation (d in [0.5, 0.9), train)", "",
          f"Gate: max |0.95·R_d(x*) − export value| = {res['item2']['gate_max_abs_err']:.2e}", ""]
    for k in KINDS:
        r = res["item2"][k]
        L.append(f"- {k}: n {r['n']}; source {r['source']}; d failure rate by source "
                 f"{ {a: round(100 * b, 1) for a, b in r['fail_rate_by_source'].items()} }; step alone < 0.9: {r['step_alone_below_0_9']}, "
                 f"confidence alone < 0.9: {r['conf_alone_below_0_9']}, both: {r['both_below_0_9']}; median f_step {r['median_f_step']:.3f}, "
                 f"median f_conf {r['median_f_conf']:.3f}")
    L += ["", "## 3. d vs c at matched strength (each arm's own band)", ""]
    for sc, D in res["item3"].items():
        for k in KINDS:
            r = D[k]
            L.append(f"### {sc}, {k}: raw d − c {f2(r['raw_d_minus_c'])}; matched {f2(r['matched_d_minus_c'])}; vanishes: {r['vanishes']}")
            L += ["", "| band | n d | fail d | n c | fail c |", "|---|---|---|---|---|"]
            for lab, b in r["bands"].items():
                L.append(f"| {lab} | {b['n_d']} | {pc(b['fail_d'])} | {b['n_c']} | {pc(b['fail_c'])} |")
            L.append("")
    L += ["## Supplementary (added after registration; information): the same pairs under d and under an arm relaxing them at ≥ 0.9 (train)", "",
          "| type / other arm / d band | n | fail d | fail other |", "|---|---|---|---|"]
    for key, r in res["supplementary_same_pairs"].items():
        L.append(f"| {key} | {r['n']} | {pc(r['fail_d'])} | {pc(r['fail_other'])} |")
    L.append("")
    m = res["item4"]["model"]
    L += ["## 4. Strength model (fit on train d) and check", ""]
    for k in KINDS:
        L.append(f"- p_{k}: " + "; ".join(f"[{g[0]:.1f}, {g[1]:.2f}) {100 * p:.1f} % (n {n})" for g, p, n in zip(m[k]["groups"], m[k]["p"], m[k]["n"])))
    L += ["", "| arm | ER_i actual / pred / error | ER_m actual / pred / error | S actual / pred / error |", "|---|---|---|---|"]
    for a, r in res["item4"]["check"].items():
        L.append(f"| {a} | " + " | ".join(f"{r[k]['actual']:.2f} / {r[k]['predicted']:.2f} / {f2(r[k]['error'])}" for k in ("ER_i", "ER_m", "S")) + " |")
    L += ["", f"Validates per arm: {res['item4']['validates_per_arm']}; validates: {res['item4']['validates']}", "",
          "## 5. Variant predictions (train 60; model from item 4)", "",
          f"Partial shadow pairs sourced by the step: {100 * res['item5']['step_share_partial_i']:.1f} %; selective built: {res['item5']['selective_built']}", "",
          "| variant | pairs changed | pred S | ΔS vs d | ΔER_i vs d | ΔER_m vs d | ΔS vs cfg3 |", "|---|---|---|---|---|---|---|"]
    for nm, r in res["item5"]["predictions"].items():
        L.append(f"| {nm} | {r['n_pairs_changed']} | {r['S']['predicted']:.2f} | {f2(r['S']['vs_d'])} | {f2(r['ER_i']['vs_d'])} | "
                 f"{f2(r['ER_m']['vs_d'])} | {f2(r['S']['vs_cfg3'])} |")
    L += ["", f"Recommended: {res['item5']['recommended']} ({res['item5']['rule']})"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
