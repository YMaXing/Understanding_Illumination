#!/usr/bin/env python3
"""Reflection / gloss sizing, follow-ups 1-4 (METRICS.md "Reflection / gloss sizing", addendum; ANALYSIS ONLY). Grader env:

    training/grade.sh tools/reflection_followups.py analyze   # 1 within the 42; 2 mechanism cutoffs; 3 long-range by DMS / SAM
    training/grade.sh tools/reflection_followups.py kit       # 4 targeted blind labelling kit (labels nothing)

Reads reflection_sizing's graded rows (configuration 3) and its inputs; writes only training/outputs/reflection_sizing/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reflection_sizing as RS  # noqa: E402

CM, PE = RS.CM, RS.PE
OUTF = RS.OUT / "followups"
SAM = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "masks"
TS, T0, TAUS = RS.TS, RS.T0, RS.TAUS
KINDS = RS.KINDS
RHOS = (0.3, 0.5, 0.7)
VERD = RS.VERDICTS
# draw54 ranks flagged reflective_advisory (metrics/DESIGN.md) that are in the 38 (train / val)
REFLECTIVE9 = ("adke_neel_026", "baskar_akilan_056", "visaria_keval_074", "acharya_mrudula_073", "visaria_keval_018",
               "amir_adnan_069", "amir_adnan_080", "adke_neel_097", "amir_adnan_045")


def verdict(p, rho):
    if p["relaxation"] is None or p["kind"] not in ("i", "m"):
        return None
    relaxed = p["relaxation"] >= rho
    return VERD[p["kind"]][0] if relaxed == (p["kind"] == "i") else VERD[p["kind"]][1]


class Boot:
    """Per-image column sums over a scope, the point value and the bootstrap (counts matrix @ A)."""

    def __init__(self, P, images, cols):
        self.images, self.names = images, list(cols)
        pos = {s: n for n, s in enumerate(images)}
        A = np.zeros((len(images), len(cols)))
        for p in P:
            n = pos.get(p["image"])
            if n is None:
                continue
            for j, f in enumerate(cols.values()):
                A[n, j] += f(p)
        self.A = A
        self.S = A.sum(0)
        self.Sb = RS.counts_matrix(len(images)) @ A
        self.ix = {c: j for j, c in enumerate(cols)}

    def g(self, S, c):
        return S[..., self.ix[c]]

    def stat(self, fn):
        v, b = fn(lambda c: self.g(self.S, c)), fn(lambda c: self.g(self.Sb, c))
        c_, dr = RS.ci(b)
        return dict(value=None if not np.isfinite(v) else float(v), ci=c_, dropped=dr)

    def nimg(self, c):
        return int((self.A[:, self.ix[c]] > 0).sum())


def err_cols(name, pred):
    cols = {}
    for t in TAUS:
        for k in KINDS:
            cols[f"{name}|{t}|{k}|el"] = lambda p, t=t, k=k: float(pred(p) and p["kind"] == k and p[f"el{t:.2f}"])
            cols[f"{name}|{t}|{k}|fail"] = lambda p, t=t, k=k: float(pred(p) and p["kind"] == k and p[f"fail{t:.2f}"])
        cols[f"{name}|{t}|any|el"] = lambda p, t=t: float(pred(p) and p["kind"] in KINDS and p[f"el{t:.2f}"])
    return cols


def mech_cols(name, pred, rho, t=TS):
    return {f"{name}|mech|{rho}|{k}|{v}": (lambda p, k=k, v=v: float(pred(p) and p["kind"] == k and p[f"fail{t:.2f}"] and verdict(p, rho) == v))
            for k in ("i", "m") for v in VERD[k]}


def errs(name, t):
    er = lambda k: (lambda G: RS.div(G(f"{name}|{t}|{k}|fail"), G(f"{name}|{t}|{k}|el")))
    return {"split": lambda G: 50 * (er("i")(G) + er("m")(G)), "leak": lambda G: 100 * er("s_random")(G),
            "long_range": lambda G: 100 * er("d_R")(G), "ER_i": lambda G: 100 * er("i")(G), "ER_m": lambda G: 100 * er("m")(G)}


def mech(name, rho, t=TS):
    w = {(k, v): (lambda G, k=k, v=v: 50 * RS.div(G(f"{name}|mech|{rho}|{k}|{v}"), G(f"all|{t}|{k}|el"))) for k in ("i", "m") for v in VERD[k]}
    tot = lambda G: sum(f(G) for f in w.values())
    hand = lambda G: sum(f(G) for (k, v), f in w.items() if v == "handled correctly")
    out = {f"{k} {v}": f for (k, v), f in w.items()}
    out["total"] = tot
    out["share handled correctly"] = lambda G: 100 * RS.div(hand(G), tot(G))
    return out


def n_of(Bt, name, t):
    return dict(images=Bt.nimg(f"{name}|{t}|any|el"), **{k: int(Bt.S[Bt.ix[f"{name}|{t}|{k}|el"]]) for k in KINDS},
                **{f"mech_n_{k}_{v}": None for k in () for v in ()})


def fmt(d, nd=1, sign=False):
    if d["value"] is None:
        return "n/a"
    f = (lambda x: f"{x:+.{nd}f}") if sign else (lambda x: f"{x:.{nd}f}")
    return f(d["value"]) + (f" [{f(d['ci'][0])}, {f(d['ci'][1])}]" if d["ci"][0] is not None else "")


def scope_images(P):
    st = CM.split_table()
    ims = sorted({p["image"] for p in P})
    g42 = lambda s: st[s]["set"] != "draw54"
    val = [s for s in ims if st[s]["split"] == "val"]
    tr = [s for s in ims if st[s]["split"] == "train"]
    return dict(**{"the 42, val": [s for s in val if g42(s)], "the 42, val without 084": [s for s in val if g42(s) and s != RS.X084],
                   "the 42, train + val (descriptive)": [s for s in ims if g42(s)],
                   "all 80, val": val, "all 80, val without 084": [s for s in val if s != RS.X084], "all 80, train + val (descriptive)": ims,
                   "all 80, train": tr, "the 42, train": [s for s in tr if g42(s)]})


# ---------------------------------------------------------------- 1 within the 42 (+ all-80 information)
def part1(P, SC):
    rows, L = [], ["## 1. Within the 42: glossy (17) vs non-glossy (25) images", "",
                   "Points [95% CI]; † fewer than 5 images. Failing weight in points of the scope's split error.", ""]
    groups = {"glossy": lambda p: p["glossy"], "non-glossy": lambda p: not p["glossy"]}
    allp = lambda p: True

    def block(scope, groups, headline):
        cols = {**err_cols("all", allp)}
        for gname, pr in groups.items():
            cols.update(err_cols(gname, pr))
            cols.update(mech_cols(gname, pr, 0.5))
        Bt = Boot(P, SC[scope], cols)
        out = {}
        for t in TAUS:
            for gname in groups:
                out[(gname, t)] = {m: Bt.stat(f) for m, f in errs(gname, t).items()}
                out[(gname, t)]["n"] = n_of(Bt, gname, t)
            gl, ot = list(groups)[0], list(groups)[1]
            out[("diff", t)] = {m: Bt.stat(lambda G, a=errs(gl, t)[m], b=errs(ot, t)[m]: a(G) - b(G)) for m in errs(gl, t)}
        mech_res = {g: {m: Bt.stat(f) for m, f in mech(g, 0.5).items()} for g in groups}
        mech_n = {g: {f"{k} {v}": int(Bt.S[Bt.ix[f"{g}|mech|0.5|{k}|{v}"]]) for k in ("i", "m") for v in VERD[k]} for g in groups}
        return out, mech_res, mech_n

    res = {}
    for scope in ("the 42, val", "the 42, val without 084", "the 42, train + val (descriptive)"):
        res[scope] = block(scope, groups, True)
    info = {}
    g9 = {"glossy": lambda p: p["glossy"], "non-glossy without the 9 reflective-advisory": lambda p: not p["glossy"] and p["image"] not in REFLECTIVE9}
    for scope in ("all 80, val", "all 80, val without 084", "all 80, train + val (descriptive)"):
        info[scope] = block(scope, g9, False)
    for t in TAUS:
        L += [f"### Errors, τ {t:.2f}", "", "| scope | images of | images | pairs i / m / s / d | split error | leak error | long-range error | i failure rate | m failure rate |",
              "|---|---|---|---|---|---|---|---|---|"]
        for scope, (out, _, _) in res.items():
            for gname in groups:
                d, n = out[(gname, t)], out[(gname, t)]["n"]
                L.append(f"| {scope} | {gname} | {n['images']}{' †' if n['images'] < 5 else ''} | {n['i']} / {n['m']} / {n['s_random']} / {n['d_R']} | "
                         + " | ".join(fmt(d[m]) for m in ("split", "leak", "long_range", "ER_i", "ER_m")) + " |")
                rows.append(dict(part=1, scope=scope, group=gname, tau=t, **{m: d[m]["value"] for m in ("split", "leak", "long_range", "ER_i", "ER_m")}, **n))
            d = out[("diff", t)]
            L.append(f"| {scope} | glossy − non-glossy | | | " + " | ".join(fmt(d[m], 1, True) for m in ("split", "leak", "long_range", "ER_i", "ER_m")) + " |")
        L.append("")
    L += ["### Mechanism (τ*, cutoff 0.5; failing weight in points of the 42's split error [95% CI], failing pairs)", "",
          "| scope | images of | i handled correctly | i missed illumination boundary | m handled correctly | m wrongly relaxed | total | share handled correctly (%) |",
          "|---|---|---|---|---|---|---|---|"]
    for scope, (_, mr, mn) in res.items():
        for gname in groups:
            c = lambda key: f"{fmt(mr[gname][key], 2)} ({mn[gname][key]})"
            L.append(f"| {scope} | {gname} | {c('i handled correctly')} | {c('i missed illumination boundary')} | {c('m handled correctly')} | "
                     f"{c('m wrongly relaxed')} | {fmt(mr[gname]['total'], 2)} | {fmt(mr[gname]['share handled correctly'])} |")
    L += ["", "### Information: all 80, glossy vs non-glossy without the 9 reflective-advisory images of the 38 (τ*)", "",
          "| scope | images of | images | split error | leak error | long-range error | i failure rate | m failure rate |", "|---|---|---|---|---|---|---|---|"]
    for scope, (out, _, _) in info.items():
        for gname in g9:
            d, n = out[(gname, TS)], out[(gname, TS)]["n"]
            L.append(f"| {scope} | {gname} | {n['images']}{' †' if n['images'] < 5 else ''} | " + " | ".join(fmt(d[m]) for m in ("split", "leak", "long_range", "ER_i", "ER_m")) + " |")
        d = out[("diff", TS)]
        L.append(f"| {scope} | difference | | " + " | ".join(fmt(d[m], 1, True) for m in ("split", "leak", "long_range", "ER_i", "ER_m")) + " |")
    L.append("")
    ser = lambda r: {f"{k[0]}@{k[1]}": v for k, v in r[0].items()} | {"mechanism": r[1], "mechanism_n": r[2]}
    return L, rows, {"within42": {s: ser(r) for s, r in res.items()}, "all80_without_reflective9": {s: ser(r) for s, r in info.items()}}


# ---------------------------------------------------------------- 2 mechanism cutoffs
def part2(P, SC):
    L = ["## 2. Mechanism robustness: cutoff 0.3 / 0.5 / 0.7 (τ*; failing weight in points of the scope's split error [95% CI], failing pairs)", "",
         "| glossy images | denominators | cutoff | i handled correctly | i missed illumination boundary | m handled correctly | m wrongly relaxed | total | share handled correctly (%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    rows, J = [], {}
    gl = lambda p: p["glossy"]
    for lab, scope in (("train's 13", "all 80, train"), ("train's 13", "the 42, train"),
                       ("pooled 17", "all 80, train + val (descriptive)"), ("pooled 17", "the 42, train + val (descriptive)")):
        cols = {**err_cols("all", lambda p: True)}
        for rho in RHOS:
            cols.update(mech_cols("glossy", gl, rho))
        Bt = Boot(P, SC[scope], cols)
        for rho in RHOS:
            r = {m: Bt.stat(f) for m, f in mech("glossy", rho).items()}
            n = {f"{k} {v}": int(Bt.S[Bt.ix[f"glossy|mech|{rho}|{k}|{v}"]]) for k in ("i", "m") for v in VERD[k]}
            c = lambda key: f"{fmt(r[key], 2)} ({n[key]})"
            L.append(f"| {lab} | {scope.split(',')[0]} | {rho} | {c('i handled correctly')} | {c('i missed illumination boundary')} | "
                     f"{c('m handled correctly')} | {c('m wrongly relaxed')} | {fmt(r['total'], 2)} | {fmt(r['share handled correctly'])} |")
            J[f"{scope}|{rho}"] = dict(values=r, n=n)
            rows.append(dict(part=2, glossy_images=lab, scope=scope, cutoff=rho, **{k: v["value"] for k, v in r.items()}, **{f"n {k}": v for k, v in n.items()}))
    return L + [""], rows, J


# ---------------------------------------------------------------- 3 long-range by DMS46 flag and SAM segment
def part3(P, SC):
    st = CM.split_table()
    dms, sam, grp = {}, {}, {}
    D = [p for p in P if p["kind"] == "d_R" and (p["el0.30"] or p["el0.10"]) and st[p["image"]]["set"] != "draw54"]
    for p in D:
        s = p["image"]
        if s not in dms:
            with np.load(RS.DMS / f"{s}.npz") as z:
                dms[s] = z["label"]
            with np.load(SAM / f"{s}.npz") as z:
                sam[s] = z["label"]
        ca, cb = RS.patch_class(dms[s], p["A"]), RS.patch_class(dms[s], p["B"])
        sa, sb = RS.patch_class(sam[s], p["A"]), RS.patch_class(sam[s], p["B"])
        p["dms_flag"] = (ca in RS.DMS_SET) or (cb in RS.DMS_SET)
        p["same_sam"] = bool(sa == sb and sa != 0)
        if s not in grp:
            b = CM.bundle_reader().read_bundle(PE.SHARED / "bundles" / RS.REF_S1, s)
            r = b["region"]
            elig = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
            grp[s] = (b["group_ids"].astype(np.int64), elig)
        ga, gb = patch_group(*grp[s], p["A"]), patch_group(*grp[s], p["B"])
        p["grp_A"], p["grp_B"] = ga, gb
        p["region_group"] = "no group" if (ga is None or gb is None) else ("same group" if ga == gb else "different groups")
        p["dms_lab"] = "flagged" if p["dms_flag"] else "not flagged"
        p["sam_lab"] = "same segment" if p["same_sam"] else "different or none"
        p["sam_A"], p["sam_B"], p["dms_A"], p["dms_B"] = sa, sb, ca, cb
    ids = {(p["image"], p["id"]) for p in D}
    Pd = [p for p in P if (p["image"], p["id"]) in ids]
    L = ["## 3. Long-range (d pairs, same material) by DMS46 flag and SAM 2.1 segment (train + val pooled, descriptive)", "",
         "Failure rate in % [95% CI over the group's images]; † fewer than 5 images.", "",
         "| images | τ | split by | group | images | d pairs | failing | failure rate |", "|---|---|---|---|---|---|---|---|"]
    rows, J = [], {}
    st_ = CM.split_table()
    groups = {"glossy (17)": [s for s in SC["the 42, train + val (descriptive)"] if st_[s].get("glossy_pool")],
              "non-glossy of the 42 (25)": [s for s in SC["the 42, train + val (descriptive)"] if not st_[s].get("glossy_pool")]}
    for gname, ims in groups.items():
        for t in TAUS:
            for split_by, key, labs in (("DMS46 Glass / Metal / Mirror in either patch", "dms_lab", ("flagged", "not flagged")),
                                        ("both patches on one SAM segment", "sam_lab", ("same segment", "different or none")),
                                        ("region group in configuration 3's material term", "region_group", ("same group", "different groups", "no group"))):
                cols = {}
                for lab in labs:
                    cols[f"{lab}|el"] = lambda p, key=key, lab=lab, t=t: float(p[f"el{t:.2f}"] and p[key] == lab)
                    cols[f"{lab}|fail"] = lambda p, key=key, lab=lab, t=t: float(p[f"fail{t:.2f}"] and p[key] == lab)
                Bt = Boot(Pd, ims, cols)
                rate = lambda lab: (lambda G: 100 * RS.div(G(f"{lab}|fail"), G(f"{lab}|el")))
                for lab in labs:
                    d = Bt.stat(rate(lab))
                    ni = Bt.nimg(f"{lab}|el")
                    ne, nf = int(Bt.S[Bt.ix[f"{lab}|el"]]), int(Bt.S[Bt.ix[f"{lab}|fail"]])
                    L.append(f"| {gname} | {t:.2f} | {split_by} | {lab} | {ni}{' †' if ni < 5 else ''} | {ne} | {nf} | {fmt(d)} |")
                    rows.append(dict(part=3, images_of=gname, tau=t, split_by=split_by, group=lab, n_images=ni, n_pairs=ne, n_fail=nf, rate=d["value"], ci_low=d["ci"][0], ci_high=d["ci"][1]))
                    J[f"{gname}|{t}|{key}|{lab}"] = dict(rate=d, n_images=ni, n_pairs=ne, n_fail=nf)
                dd = Bt.stat(lambda G: rate(labs[0])(G) - rate(labs[1])(G))
                L.append(f"| {gname} | {t:.2f} | {split_by} | {labs[0]} − {labs[1]} | | | | {fmt(dd, 1, True)} |")
                J[f"{gname}|{t}|{key}|difference"] = dd
    with open(OUTF / "longrange_d_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "pair_id", "glossy", "eligible_0.30", "fail_0.30", "eligible_0.10", "fail_0.10", "dms_class_A", "dms_class_B", "dms_flag", "sam_A", "sam_B", "same_sam_segment", "group_A", "group_B", "region_group"])
        for p in D:
            w.writerow([p["image"], p["id"], int(p["glossy"]), int(p["el0.30"]), int(p["fail0.30"]), int(p["el0.10"]), int(p["fail0.10"]),
                        p["dms_A"], p["dms_B"], int(p["dms_flag"]), p["sam_A"], p["sam_B"], int(p["same_sam"]), p["grp_A"], p["grp_B"], p["region_group"]])
    return L + [""], rows, J


def patch_group(gid, elig, e):
    """Majority group id over the patch's grader pixels that the material term uses (ties to the lower id); None if none."""
    H, W = gid.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = gid[ys, xs][elig[ys, xs]]
    if not v.size:
        return None
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])


def cmd_analyze(a):
    OUTF.mkdir(parents=True, exist_ok=True)
    P = RS.load_pairs()
    SC = scope_images(P)
    L = ["# Reflection / gloss sizing, follow-ups 1–3 (configuration 3; analysis only)", "",
         "95% percentile image bootstrap, 10,000 resamples, seed 0. Points = 100 × rate.", ""]
    J, rows = {}, []
    for k, fn in (("part1", part1), ("part2", part2), ("part3", part3)):
        l_, r_, j_ = fn(P, SC)
        L += l_
        rows += r_
        J[k] = j_
    (OUTF / "followups.md").write_text("\n".join(L) + "\n")
    (OUTF / "followups.json").write_text(json.dumps(J, indent=1, default=float))
    for part in (1, 2, 3):
        rr = [r for r in rows if r["part"] == part]
        keys = list(dict.fromkeys(k for r in rr for k in r))
        with open(OUTF / f"followup{part}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rr)
    print("\n".join(L))


# ---------------------------------------------------------------- 4 targeted kit
def cmd_kit(a):
    import cv2
    P = [p for p in RS.load_pairs() if p["glossy"]]
    rng = np.random.default_rng(20261212)
    fail, take, short = [], [], {}
    for k in ("i", "m", "d_R"):
        f_ = sorted((p for p in P if p["kind"] == k and p["fail0.30"]), key=lambda p: (p["image"], p["id"]))
        ps = sorted((p for p in P if p["kind"] == k and p["el0.30"] and not p["fail0.30"]), key=lambda p: (p["image"], p["id"]))
        n = min(len(f_), len(ps))
        short[k] = dict(failing=len(f_), passing_available=len(ps), passing_drawn=n, shortfall=len(f_) - n)
        sel = rng.choice(len(ps), n, replace=False)
        fail += [(p, "failing") for p in f_]
        take += [(ps[j], "passing") for j in sorted(sel)]
    items = fail + take
    order = rng.permutation(len(items))
    old = {(r["image"], r["pair_id"]): r["file"] for r in csv.DictReader(open(RS.OUT / "label_kit" / "labels.csv"))}
    kd = RS.OUT / "label_kit_targeted"
    (kd / "items").mkdir(parents=True, exist_ok=True)
    rec, out_rows = [], []
    for n, j in enumerate(order, 1):
        p, status = items[j]
        im = cv2.imread(str(RS.OUT / "label_kit" / old[(p["image"], p["id"])]), cv2.IMREAD_COLOR)
        body = im[26:]
        head = np.full((26, im.shape[1], 3), 40, np.uint8)
        cv2.putText(head, f"item {n:04d}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        fn = f"item_{n:04d}.png"
        cv2.imwrite(str(kd / "items" / fn), np.concatenate([head, body], 0), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        out_rows.append([f"items/{fn}", p["image"], p["id"], ""])
        rec.append(dict(file=f"items/{fn}", image=p["image"], pair_id=p["id"], kind=p["kind"], status=status, source=old[(p["image"], p["id"])]))
    with open(kd / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "image", "pair_id", "reflection_visible"])
        w.writerows(out_rows)
    (kd / "README.md").write_text(
        "# Targeted labelling kit: reflection visible in either patch\n\n"
        "Protocol: METRICS.md \"Reflection / gloss sizing\" §9 and addendum follow-up 4. For each item, fill\n"
        "reflection_visible in labels.csv with yes / no / unsure. **Yes** = any part of either patch (A or B, the outlined\n"
        "squares) shows a reflected image, or a specular highlight a matte surface would not show.\n\n"
        "Items are in shuffled order; nothing else about the pair is shown.\n")
    # the sample record (with pass / fail) lives outside the kit folder
    (RS.OUT / "targeted_sample.json").write_text(json.dumps(dict(seed=20261212, per_type=short, n_items=len(items), items=rec), indent=1))
    print(json.dumps(dict(items=len(items), per_type=short, folder=str(kd)), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("analyze")
    sp.add_parser("kit")
    a = ap.parse_args()
    dict(analyze=cmd_analyze, kit=cmd_kit)[a.cmd](a)


if __name__ == "__main__":
    main()
