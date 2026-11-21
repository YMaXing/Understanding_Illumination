#!/usr/bin/env python3
"""d-perp study, Phase 2: detector-level arms (flag-gated; default off) and their evaluation against the working default.

    illumination_edge/run.sh dperp/p2.py arm --name a006 --alpha 0.06 [--workers 8]   # parity arm (must equal the default)
    illumination_edge/run.sh dperp/p2.py arm --name a0   --alpha 0                     # PRIMARY (pre-specified)
    illumination_edge/run.sh dperp/p2.py arm --name a003 --alpha 0.03                  # SECONDARY (pre-specified)
    illumination_edge/run.sh dperp/p2.py eval --arms a0 a003                           # -> outputs/dperp/p2_<arm>.json

Arm (alpha): base material = study1/material_u1.material_h29(img, isd, alpha), the frozen H29 material with the shadow
allowance alpha in D_mu = max(0, d_perp - alpha |d_par|) / sqrt(0.03^2 + texture) replaced in BOTH the fine and the coarse
pass (everything else unchanged: texture scaling, D_tex, half-disk means, fine D > 2, coarse gate, H29 skip at fine D >= 8;
bit-exact with the frozen functions at alpha 0.06). Then frozen H35-SB (glossy_h35sb.sb_material, its own alpha 0.06),
illum = raw & ~(dist to material <= 2), w_illum soft map 2 / 1 (w_min 0.05): the working default's pipeline.
Outputs: outputs/dperp/arms/<name>/<stem>.npz; per-pair cells (armb2.cells_of + m_confusion.seg_hits) -> pairs.csv
columns <name>_wrel, <name>_wrel_long, <name>_relax, <name>_relax_long, <name>_hit.

Metrics (vs the working default, def_* columns; |s(4)| weights; image bootstrap 2000 draws seed 0):
  pass/fail (primary)  recall = weighted share of i/b pairs with wrel; confusion = weighted share of m pairs with wrel_long
  continuous (required secondary)  recall = weighted mean relax over i/b; confusion = weighted mean relax_long over m
  D(lambda) = Delta recall - lambda Delta confusion, lambda 0.25 (primary) and 0.5 (robustness).
  Outcome (FRESH_PROTOCOL terms): adopted (robust) = D(0.25) and D(0.5) lower bounds > 0; adopted (recall-first only) =
  only D(0.25) lower > 0; not adopted otherwise. Pass/fail decides; continuous is reported alongside.
"""

import argparse
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dpcommon as P
import sys

sys.path.insert(0, str(P.IE / "study1"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import p0  # noqa: E402

ARMS = P.OUT / "arms"
REMOVE_PX = 2.0                                           # frozen h29_h35sb remove_px
NB, SEED = 2000, 0
LAMS = (0.25, 0.5)
FORMS = {"pass/fail": ("wrel", "wrel_long"), "continuous": ("relax", "relax_long")}


# ---------------------------------------------------------------- arms
def finish(img, isd, raw, gw, material_base):
    """The working default's pipeline after the base material: H35-SB, subtraction, soft map."""
    import candidates_v2 as CV
    import glossy_h35sb as GH
    import make_benchmark as MB
    m1 = GH.sb_material(img, isd, raw, material_base, MB.geom_regions(gw))
    il = raw & ~(C.dist_to(m1) <= REMOVE_PX)
    return il, m1, CV.w_illum(il, P.SOFT["r0"], P.SOFT["sigma"], P.SOFT["w_min"])


def cells(setname, stem, il, gw):
    import armb2 as AB
    import m_confusion as MC
    cfg = P.set_config(setname)
    D = {str(r["t"]): r for r in P.desc(setname) if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in D}
    c = AB.cells_of(il, D, pairs, gw)[0]
    for t in c:
        c[t]["hit"] = bool(len(MC.seg_hits(pairs[t], il)))
    return c


def load_inputs(setname, stem):
    cfg = P.set_config(setname)
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    return img, isd, raw, gw


def _arm_one(job):
    cv2.setNumThreads(1)
    import material_u1 as MU
    setname, stem, name, alpha = job
    img, isd, raw, gw = load_inputs(setname, stem)
    m29, _ = MU.material_h29(img, isd, alpha=alpha)
    il, m1, wi = finish(img, isd, raw, gw, m29)
    (ARMS / name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARMS / name / f"{stem}.npz", illum=il, material=m1, w_illum=wi, material_base=m29)
    d = np.load(P.OUT / "default" / f"{stem}.npz")
    eq = [bool(np.array_equal(il, d["illum"])), bool(np.array_equal(m1, d["material"])), bool(np.array_equal(m29, d["material_h29"]))]
    c = cells(setname, stem, il, gw)
    rows = [dict(set=setname, image=stem, t=t, **{f"{name}_{k}": (int(v) if isinstance(v, bool) else v) for k, v in x.items()
                                                   if k in ("wrel", "wrel_long", "relax", "relax_long", "hit")}) for t, x in c.items()]
    return stem, eq, int(m29.sum()), int(d["material_h29"].sum()), int(il.sum()), int(d["illum"].sum()), rows


def cmd_arm(a):
    P.check_frozen()
    jobs = [(s, st, a.name, a.alpha) for s, st in P.all_jobs()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_arm_one, jobs))
    p0.merge_pairs_csv([r for x in res for r in x[6]])
    summ = dict(name=a.name, alpha=a.alpha, images=len(res), equal_to_default=dict(illum=sum(x[1][0] for x in res),
                material=sum(x[1][1] for x in res), material_base=sum(x[1][2] for x in res)),
                base_material_px=[sum(x[2] for x in res), sum(x[3] for x in res)], illum_px=[sum(x[4] for x in res), sum(x[5] for x in res)])
    (ARMS / a.name / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# ---------------------------------------------------------------- evaluation (aggregate only)
def load_rows(arm):
    R = []
    for r in p0.read_pairs_csv().values():
        if r.get(f"{arm}_wrel", "") == "":
            continue
        d = dict(r)
        for k in ("w4", "dpar"):
            d[k] = float(r[k])
        for f in ("wrel", "wrel_long", "relax", "relax_long"):
            d[f"def_{f}"] = float(r[f"def_{f}"])
            d[f"arm_{f}"] = float(r[f"{arm}_{f}"])
        R.append(d)
    return R


def boot_mult(R):
    imgs = sorted({r["image"] for r in R})
    ix = {s: i for i, s in enumerate(imgs)}
    idx = np.array([ix[r["image"]] for r in R])
    rng = np.random.default_rng(SEED)
    M = rng.multinomial(len(imgs), np.full(len(imgs), 1.0 / len(imgs)), size=NB).astype(np.float64)
    return np.vstack([np.ones(len(imgs)), M])[:, idx], len(imgs)


def ci(x):
    return [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]


def deltas(R, form, Wm=None):
    """Point + bootstrap arrays of recall/confusion for default and arm, and their deltas."""
    fr, fc = FORMS[form]
    if Wm is None:
        Wm, _ = boot_mult(R)
    w = np.array([r["w4"] for r in R])
    ib = np.array([r["type"] in ("i", "b") for r in R], float)
    m = np.array([r["type"] == "m" for r in R], float)
    W = Wm * w[None]
    rate = lambda mask, key: (W * mask * np.array([r[key] for r in R])).sum(1) / np.maximum((W * mask).sum(1), 1e-300)
    rec0, rec1 = rate(ib, f"def_{fr}"), rate(ib, f"arm_{fr}")
    con0, con1 = rate(m, f"def_{fc}"), rate(m, f"arm_{fc}")
    return dict(rec0=rec0, rec1=rec1, con0=con0, con1=con1, drec=rec1 - rec0, dcon=con1 - con0)


def summarise(R):
    Wm, nimg = boot_mult(R)
    out = dict(n_images=nimg, n_ib=sum(r["type"] in ("i", "b") for r in R), n_m=sum(r["type"] == "m" for r in R))
    for form in FORMS:
        d = deltas(R, form, Wm)
        e = dict(recall_default=float(d["rec0"][0]), recall_arm=float(d["rec1"][0]), conf_default=float(d["con0"][0]),
                 conf_arm=float(d["con1"][0]), d_recall=ci(d["drec"]), d_conf=ci(d["dcon"]))
        for lam in LAMS:
            e[f"D({lam})"] = ci(d["drec"] - lam * d["dcon"])
        e["break_even_lambda"] = float(d["drec"][0] / d["dcon"][0]) if abs(d["dcon"][0]) > 1e-12 else None
        lo25, lo5 = e["D(0.25)"][1], e["D(0.5)"][1]
        e["outcome"] = "adopted (robust)" if lo25 > 0 and lo5 > 0 else "adopted (recall-first only)" if lo25 > 0 else "not adopted"
        out[form] = e
    return out


def evaluate(arm):
    R = load_rows(arm)
    no037 = [r for r in R if r["image"] != "adke_neel_037"]
    res = dict(arm=arm, pooled=summarise(R), pooled_no037=summarise(no037))
    res["glossy"] = summarise([r for r in R if r["glossy"] == "1"])
    res["non_glossy"] = summarise([r for r in R if r["glossy"] == "0"])
    # confusion by m stratum (default vs arm, deltas), both forms, with and without 037
    strat = {}
    for nm, RR in (("all", R), ("no037", no037)):
        Wm, _ = boot_mult(RR)
        w = np.array([r["w4"] for r in RR])
        for st in ("lightness", "chromatic"):
            mk = np.array([r["type"] == "m" and r["m_stratum"] == st for r in RR], float)
            for form, (_, fc) in FORMS.items():
                W = Wm * w[None] * mk[None]
                c0 = (W * np.array([r[f"def_{fc}"] for r in RR])).sum(1) / W.sum(1)
                c1 = (W * np.array([r[f"arm_{fc}"] for r in RR])).sum(1) / W.sum(1)
                strat[f"{nm}|{st}|{form}"] = dict(n=int(mk.sum()), conf_default=float(c0[0]), conf_arm=float(c1[0]), d_conf=ci(c1 - c0))
    res["conf_by_m_stratum"] = strat
    # recall by |d_par| tertile (pooled Phase 1 cuts over i/b)
    ib = [r for r in R if r["type"] in ("i", "b")]
    cuts = np.percentile([abs(r["dpar"]) for r in ib], [100 / 3, 200 / 3])
    tert = {}
    for nm, RR in (("all", ib), ("no037", [r for r in ib if r["image"] != "adke_neel_037"])):
        for j, (lo, hi) in enumerate(zip([-np.inf, *cuts], [*cuts, np.inf])):
            S = [r for r in RR if lo <= abs(r["dpar"]) < hi]
            Wm, _ = boot_mult(S)
            w = np.array([r["w4"] for r in S])
            for form, (fr, _) in FORMS.items():
                W = Wm * w[None]
                r0 = (W * np.array([r[f"def_{fr}"] for r in S])).sum(1) / W.sum(1)
                r1 = (W * np.array([r[f"arm_{fr}"] for r in S])).sum(1) / W.sum(1)
                tert[f"{nm}|T{j + 1}|{form}"] = dict(n=len(S), recall_default=float(r0[0]), recall_arm=float(r1[0]), d_recall=ci(r1 - r0))
    res["recall_by_dpar_tertile"] = dict(cuts=cuts.tolist(), rows=tert)
    # per image (aggregate per image; point estimates)
    per = {}
    by = defaultdict(list)
    for r in R:
        by[(r["set"], r["image"])].append(r)
    for (s, im), rr in sorted(by.items()):
        e = {}
        for form, (fr, fc) in FORMS.items():
            ibr = [r for r in rr if r["type"] in ("i", "b")]
            mr = [r for r in rr if r["type"] == "m"]
            wr = lambda S, k: sum(r["w4"] * r[k] for r in S) / max(sum(r["w4"] for r in S), 1e-300)
            dr = wr(ibr, f"arm_{fr}") - wr(ibr, f"def_{fr}") if ibr else 0.0
            dc = wr(mr, f"arm_{fc}") - wr(mr, f"def_{fc}") if mr else 0.0
            e[form] = dict(d_recall=dr, d_conf=dc, D025=dr - 0.25 * dc)
        per[f"{s}|{im}"] = e
    res["per_image"] = per
    return res


def cmd_eval(a):
    for arm in a.arms:
        res = evaluate(arm)
        (P.OUT / f"p2_{arm}.json").write_text(json.dumps(res, indent=1))
        p = res["pooled"]
        print(arm, {f: dict(d_recall=p[f]["d_recall"], d_conf=p[f]["d_conf"], D025=p[f]["D(0.25)"], D05=p[f]["D(0.5)"], outcome=p[f]["outcome"])
                    for f in FORMS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("arm")
    s.add_argument("--name", required=True)
    s.add_argument("--alpha", type=float, required=True)
    s.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("eval")
    e.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args()
    dict(arm=cmd_arm, eval=cmd_eval)[a.cmd](a)


if __name__ == "__main__":
    main()
