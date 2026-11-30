#!/usr/bin/env python3
"""Phase 7m Part 0 (grader env; METRICS.md "Phase 7m, Part 0"): a full Metrics v1 report of the Phase 7l models.

    taskset -c 0-3 training/grade.sh tools/phase7m_part0.py report      # items 1-5 (review entries as data)
    taskset -c 0-3 training/grade.sh tools/phase7m_part0.py export      # U-Net step 14,000 val log R for run_metrics.py
    taskset -c 0-3 training/grade.sh tools/phase7m_part0.py look084     # addendum: taiwei_cui_084 (rates, texture, counts, 3 entries)

Train and val graders separately (never test=True), thresholds.tau_sweep {0.05, 0.10, 0.20, 0.30}, thresholds.tau 0.10.
Methods: the U-Net at steps 14,000 and 20,000, the per-image optimum of its loss (Part C), D1, and the grader's
all_R (trivial), all_L and blur_L baselines. Writes outputs/phase7m/part0/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402
import phase7d_grade as PG  # noqa: E402
import phase7l as P7  # noqa: E402
import sweep_grade as SG  # noqa: E402

TAUS = [0.05, 0.10, 0.20, 0.30]
T0, TSTAR = 0.10, 0.30
ARM = "illum_only_regions_v1"
L7 = CM.OUT / "phase7l"
UNET = L7 / "unet" / "flattening_reference"
OUT = CM.OUT / "phase7m" / "part0"
LINK = CM.EDGE / "outputs" / "phase7l" / "linking"
G3 = np.ones(3) / np.sqrt(3)
KINDS = ("i", "m", "s_random", "d_R")
QS = (0.90, 0.95)
SEED_REVIEW = 20261130
METHODS = ["unet_s14000", "unet_s20000", "optimum", "D1", "trivial", "all_L", "blur_L"]
LEARNED = ["unet_s14000", "unet_s20000", "optimum", "D1"]
BASE = {"trivial": "all_R", "all_L": "all_L", "blur_L": "blur_L"}
REPRO = {"unet_s14000": "U_flat", "optimum": "C_an_bg__illum_only__lam1", "D1": "D1", "trivial": "trivial"}


def xfile(m, s):
    return {"unet_s14000": UNET / "final_14000", "unet_s20000": UNET / "final_20000",
            "optimum": L7 / "runs" / "C_an_bg__illum_only__lam1", "D1": L7 / "runs" / "D1"}[m] / f"{s}.npz"


def log_R(m, s, g):
    lI = g.log_I[s]
    if m in BASE:
        from core import baselines as BL
        return BL.predict(BASE[m], lI, g.cfg)
    x = np.load(xfile(m, s))["x"].astype(np.float64)
    n = MI.read("Vb", s)["n"] if m == "D1" else PG.n_of(ARM, s)
    L = x[0][..., None] * n
    if x.shape[0] == 2:
        L = L + x[1][..., None] * G3
    return lI - L


def tidy(res):
    """Rows (rec, J at each τ of TAUS, prof if any) of the pairs the grader aggregates (not used_in_loss)."""
    out = []
    for p in res["pairs"]:
        if p["rec"]["used_in_loss"]:
            continue
        r = dict(rec=p["rec"], J={t: P7.J(p, t) for t in TAUS})
        if "prof" in p:
            r["prof"] = p["prof"]
        out.append(r)
    return out


def fixed(rows, t):
    return [dict(rec=r["rec"], J={t: dict(r["J"][t], exclusions=r["J"][T0]["exclusions"])}) for r in rows]


def headline_block(rows, images, cfg):
    AG, _, _ = P7._metrics()
    A = cfg["aggregate"]
    out = {}
    for pop in ("per_tau", "fixed"):
        out[pop] = {}
        for t in TAUS:
            rr = rows if pop == "per_tau" else fixed(rows, t)
            h = AG.headline(rr, t)
            ci = AG.bootstrap(rr, t, set(images), A["bootstrap_n"], A["bootstrap_seed"])["ci"]
            c = lambda k: [ci[k]["lo"], ci[k]["hi"]]
            out[pop][f"{t:.2f}"] = dict(
                split=dict(value=h["split"], ci=c("split")), leak=dict(value=h["leak"], ci=c("leak")),
                long_range=dict(value=h["long_range"], ci=c("long_range")),
                **{f"ER_{k}": dict(value=h["ER"][k]["rate"], k=h["ER"][k].get("k"), n=h["ER"][k].get("n"), ci=c(k)) for k in KINDS})
    return out


def diff_rows(rows, t):
    return [dict(image=r["rec"]["image"], kind=r["rec"]["kind"], eligible=not r["J"][t]["exclusions"],
                 fail=bool(not r["J"][t]["exclusions"] and not r["J"][t]["pass_wide"])) for r in rows]


def rate(sel, t):
    k = sum(not r["J"][t]["pass_wide"] for r in sel)
    return dict(n=len(sel), k=k, rate=(k / len(sel)) if sel else None)


def strata(rows, t):
    out = {}
    for kind in KINDS:
        of = [r for r in rows if r["rec"]["kind"] == kind]
        el = [r for r in of if not r["J"][t]["exclusions"]]
        out[kind] = dict(
            glossy={nm: rate([r for r in el if bool(r["rec"].get("glossy_pool")) == v], t) for nm, v in (("glossy", True), ("not_glossy", False))},
            textured={nm: rate([r for r in el if r["rec"]["textured"] is v], t) for nm, v in (("textured", True), ("smooth", False))},
            wandering={nm: rate([r for r in el if bool(r["J"][t]["input_excursion"]) == v], t) for nm, v in (("yes", True), ("no", False))},
            noise_dominated=rate([r for r in of if r["J"][t]["exclusions"] == ["low_snr"]], t),
            noise_flagged_any=sum("low_snr" in r["J"][t]["exclusions"] for r in of),
            unsure=rate([r for r in of if r["J"][t]["exclusions"] == ["unsure"]], t),
            unsure_any=sum("unsure" in r["J"][t]["exclusions"] for r in of))
    return out


def report_block(rows, images, cfg):
    AG, _, _ = P7._metrics()
    blk = dict(headline=headline_block(rows, images, cfg))
    for t in (T0, TSTAR):
        k = f"{t:.2f}"
        blk.setdefault("bins", {})[k] = AG.bins(rows, t)
        blk.setdefault("coinciding_b", {})[k] = AG.b_diag(rows, t)
        blk.setdefault("strata", {})[k] = strata(rows, t)
    return blk


# ---------------------------------------------------------------- A1 / A2
def region_maps(s):
    li = CM.loss_inputs(ARM, s)
    b = MI.read("Vb", s)
    s2 = b["s2"].astype(np.int64)
    rg = np.load(LINK / f"{s}.npz")["region_group"].astype(np.int64)
    grp = np.where(s2 > 0, rg[np.clip(s2, 0, len(rg) - 1)], -1)
    return dict(regions=(li["regions"], li["eligible"]), groups=(grp, b["eligible"] & (s2 > 0)))


class Anchor:
    """Per i pair eligible at τ 0.10: the lit patch's region (majority over its eligible pixels) and that region's
    eligible pixel index, per region source."""

    def __init__(self, g, rows_by_image):
        self.items = {src: {} for src in ("regions", "groups")}
        self.na = {src: 0 for src in self.items}
        self.lI = {}
        for s in g.stems:
            st = {S["pair"]["id"]: S for S in g.images[s]["statics"]}
            mp = region_maps(s)
            for src, (lab, el) in mp.items():
                cache = {}
                for r in rows_by_image.get(s, []):
                    rec = r["rec"]
                    if rec["kind"] != "i" or r["J"][T0]["exclusions"] or rec["lit_end"] not in ("A", "B"):
                        continue
                    S = st[rec["id"]]
                    rr, cc = S["idxA" if rec["lit_end"] == "A" else "idxB"][:2]
                    keep = el[rr, cc]
                    if not keep.any():
                        self.na[src] += 1
                        continue
                    v, cnt = np.unique(lab[rr[keep], cc[keep]], return_counts=True)
                    reg = int(v[np.argmax(cnt)])
                    if reg not in cache:
                        cache[reg] = np.flatnonzero((lab == reg) & el)
                    self.items[src][(s, rec["id"])] = (cache[reg], rec["lit_end"])

    @staticmethod
    def stats(v):
        v = np.asarray(v, float)
        if not len(v):
            return dict(n=0)
        return dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v)), q25=float(np.percentile(v, 25)),
                    q75=float(np.percentile(v, 75)),
                    **{f"below_-{t:.2f}": float(np.mean(v < -t)) for t in (T0, TSTAR)},
                    **{f"above_+{t:.2f}": float(np.mean(v > t)) for t in (T0, TSTAR)})

    def values(self, rows, X_of, key):
        """A per pair: b(P_lit(ℓX)) − Q_q(b(ℓX)) over the region; X_of(stem) -> ℓX, key: 'R' or 'I' (rec patch medians)."""
        out = {src: {q: [] for q in QS} for src in self.items}
        byimg = {}
        for r in rows:
            byimg.setdefault(r["rec"]["image"], []).append(r)
        for s, rr in byimg.items():
            bX = None
            for r in rr:
                rec = r["rec"]
                for src in self.items:
                    it = self.items[src].get((s, rec["id"]))
                    if it is None:
                        continue
                    if bX is None:
                        bX = X_of(s).mean(-1).ravel()
                    idx, end = it
                    P = np.asarray(rec[f"P{end}_{key}"], float).mean()
                    vals = bX[idx]
                    for q in QS:
                        out[src][q].append(P - float(np.quantile(vals, q, method="inverted_cdf")))
        return {src: {f"q{q:.2f}": self.stats(v) for q, v in d.items()} for src, d in out.items()}


# ---------------------------------------------------------------- review entries
def crop_box(rec, shape, pad=16):
    xs, ys, rs = (rec["ax"], rec["bx"]), (rec["ay"], rec["by"]), max(rec["ar"], rec["br"])
    y0, y1 = max(0, int(min(ys)) - rs - pad), min(shape[0], int(max(ys)) + rs + pad + 1)
    x0, x1 = max(0, int(min(xs)) - rs - pad), min(shape[1], int(max(xs)) + rs + pad + 1)
    return y0, y1, x0, x1


def add_entry(entries, arrays, r, o, g, P_u, P_o, pool_size):
    """One review entry (U-Net row r, the optimum's row o on the same pair) into entries / arrays."""
    rec, Jt = r["rec"], r["J"][TSTAR]
    k, s = rec["kind"], rec["image"]
    y0, y1, x0, x1 = crop_box(rec, g.log_I[s].shape)
    n = len(entries)
    arrays[f"{n}_lI"] = g.log_I[s][y0:y1, x0:x1].astype(np.float32)
    arrays[f"{n}_lR"] = P_u[s][y0:y1, x0:x1].astype(np.float32)
    arrays[f"{n}_lR_opt"] = P_o[s][y0:y1, x0:x1].astype(np.float32)
    arrays[f"{n}_valid"] = g.images[s]["valid"][y0:y1, x0:x1]
    for nm, src in (("u", r), ("o", o)):
        for c in ("t", "I", "R", "L"):
            arrays[f"{n}_{nm}_{c}"] = np.asarray(src["prof"][c], np.float32)
    a = rec["alpha"]
    entries.append(dict(
        index=n, kind=k, image=s, id=rec["id"], box=[y0, y1, x0, x1], pool_size=pool_size,
        A=[rec["ax"], rec["ay"], rec["ar"]], B=[rec["bx"], rec["by"], rec["br"]], lit_end=rec["lit_end"],
        nI=rec["nI"], E=rec["E"], tolE=Jt["tolE_wide"], H=rec["H"], tolH=Jt["tolH_wide"], H_I=rec["H_I"],
        alpha=a, split_fraction=(a if k == "i" else 1 - a) if Jt["alpha_defined"] else None, bin=Jt["bin_wide"],
        textured=rec["textured"], sigma_t=rec["sigma_t"], glossy_pool=rec.get("glossy_pool"),
        input_excursion=Jt["input_excursion"], geom_cross=rec["geom_cross"],
        PA_I=rec["PA_I"], PB_I=rec["PB_I"], PA_R=rec["PA_R"], PB_R=rec["PB_R"],
        optimum=dict(E=o["rec"]["E"], H=o["rec"]["H"], pass_tau_star=o["J"][TSTAR]["pass_wide"],
                     PA_R=o["rec"]["PA_R"], PB_R=o["rec"]["PB_R"], bin=o["J"][TSTAR]["bin_wide"])))


def failing(rows, kind, image=None):
    return sorted([r for r in rows if r["rec"]["kind"] == kind and (image is None or r["rec"]["image"] == image)
                   and not r["J"][TSTAR]["exclusions"] and not r["J"][TSTAR]["pass_wide"]],
                  key=lambda r: (r["rec"]["image"], r["rec"]["id"]))


def review(rows_u, rows_o, g, P_u, P_o):
    fails = {k: failing(rows_u, k) for k in ("i", "m")}
    rng = np.random.default_rng(SEED_REVIEW)
    opt = {(r["rec"]["image"], r["rec"]["id"]): r for r in rows_o}
    entries, arrays = [], {}
    for k in ("i", "m"):
        pool = fails[k]
        pick = rng.choice(len(pool), size=min(20, len(pool)), replace=False)
        for j in sorted(int(x) for x in pick):
            r = pool[j]
            add_entry(entries, arrays, r, opt[(r["rec"]["image"], r["rec"]["id"])], g, P_u, P_o, len(pool))
    return dict(seed=SEED_REVIEW, tau=TSTAR, failing_pool={k: len(v) for k, v in fails.items()}, entries=entries), arrays


# ---------------------------------------------------------------- addendum: taiwei_cui_084
IMG084 = "taiwei_cui_084"


def cmd_look084(a):
    d = OUT / "look084"
    d.mkdir(parents=True, exist_ok=True)
    g = P7.grader("val", TAUS)
    rows, P = {}, {}
    for m in ("unet_s14000", "optimum"):
        P[m] = {s: log_R(m, s, g) for s in g.stems}
        rows[m] = tidy(g.grade(P[m], profiles=True))
    el = lambda r, t: not r["J"][t]["exclusions"]
    out = dict(image=IMG084, failure={}, texture_share={}, counts={})
    for m, rr in rows.items():
        for t in (T0, TSTAR):
            on = [r for r in rr if r["rec"]["kind"] == "i" and el(r, t) and r["rec"]["image"] == IMG084]
            off = [r for r in rr if r["rec"]["kind"] == "i" and el(r, t) and r["rec"]["image"] != IMG084]
            out["failure"].setdefault(m, {})[f"{t:.2f}"] = dict(
                image=rate(on, t), other_val=rate(off, t),
                image_textured=rate([r for r in on if r["rec"]["textured"] is True], t),
                image_smooth=rate([r for r in on if r["rec"]["textured"] is False], t),
                other_textured=rate([r for r in off if r["rec"]["textured"] is True], t),
                other_smooth=rate([r for r in off if r["rec"]["textured"] is False], t))
    rr = rows["unet_s14000"]
    for k in ("i", "m"):
        on = [r for r in rr if r["rec"]["kind"] == k and el(r, TSTAR) and r["rec"]["image"] == IMG084]
        off = [r for r in rr if r["rec"]["kind"] == k and el(r, TSTAR) and r["rec"]["image"] != IMG084]
        sh = lambda x: dict(n=len(x), textured=sum(r["rec"]["textured"] is True for r in x),
                            share=(sum(r["rec"]["textured"] is True for r in x) / len(x)) if x else None)
        out["texture_share"][k] = dict(image=sh(on), other_val=sh(off))
    per = {s: dict(all=0, eligible_tau_star=0) for s in g.stems}
    for r in rr:
        if r["rec"]["kind"] == "i":
            per[r["rec"]["image"]]["all"] += 1
            per[r["rec"]["image"]]["eligible_tau_star"] += el(r, TSTAR)
    for key in ("all", "eligible_tau_star"):
        v = sorted((c[key] for c in per.values()), reverse=True)
        out["counts"][key] = dict(image=per[IMG084][key], rank=1 + sum(x > per[IMG084][key] for x in v), n_images=len(v),
                                  median=float(np.median(v)), total=int(sum(v)))
    out["counts"]["per_image"] = per
    prior = {e["id"] for e in json.loads((OUT / "review_entries.json").read_text())["entries"] if e["image"] == IMG084}
    pool = [r for r in failing(rr, "i", IMG084) if r["rec"]["id"] not in prior]
    opt = {(r["rec"]["image"], r["rec"]["id"]): r for r in rows["optimum"]}
    pick = np.random.default_rng(SEED_REVIEW).choice(len(pool), size=min(3, len(pool)), replace=False)
    entries, arrays = [], {}
    for j in sorted(int(x) for x in pick):
        r = pool[j]
        add_entry(entries, arrays, r, opt[(r["rec"]["image"], r["rec"]["id"])], g, P["unet_s14000"], P["optimum"], len(pool))
    np.savez_compressed(d / "review_arrays.npz", **arrays)
    (d / "review_entries.json").write_text(json.dumps(dict(seed=SEED_REVIEW, tau=TSTAR, failing_pool=dict(i=len(pool), m=0),
                                                           excluded_prior=sorted(prior), entries=entries), indent=1, default=float))
    (d / "look084.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "counts"} | dict(counts={k: v for k, v in out["counts"].items() if k != "per_image"}),
                     indent=1, default=float), flush=True)


# ---------------------------------------------------------------- main
def cmd_report(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rep = dict(taus=TAUS, tau_star=TSTAR, methods=METHODS, by_split={}, anchor={}, paired_vs_trivial={}, repro={})
    for sp in ("train", "val"):
        g = P7.grader(sp, TAUS)
        cfg = g.cfg
        rows, keepP = {}, {}
        for m in METHODS:
            P = {s: log_R(m, s, g) for s in g.stems}
            prof = sp == "val" and m in ("unet_s14000", "optimum")
            rows[m] = tidy(g.grade(P, profiles=prof))
            if prof:
                keepP[m] = P
            if m == "trivial":
                byimg = {}
                for r in rows[m]:
                    byimg.setdefault(r["rec"]["image"], []).append(r)
                anc = Anchor(g, byimg)
                rep["anchor"].setdefault(sp, {})["A2"] = anc.values(rows[m], lambda s: g.log_I[s], "I")
            print(sp, m, "graded", flush=True)
        AG, _, _ = P7._metrics()
        for m, nm in REPRO.items():                         # reproduction check before anything is written
            old = P7.load_rows(nm)[sp]["summary"]["by_tau"]
            for t in (T0, TSTAR):
                new, ref = AG.headline(rows[m], t)["split"], old[P7.tkey(t)]["split"]["value"]
                rep["repro"][f"{sp}/{m}/{t:.2f}"] = dict(new=new, phase7l=ref)
                if abs(new - ref) > 1e-9:
                    raise SystemExit(f"reproduction mismatch {sp} {m} τ {t}: {new} vs Phase 7l {ref}")
        rep["anchor"][sp]["n_a"] = anc.na
        rep["anchor"][sp]["n_items"] = {src: len(v) for src, v in anc.items.items()}
        rep["anchor"][sp]["A1"] = {}
        for m in METHODS:
            Pm = keepP.get(m)
            rep["anchor"][sp]["A1"][m] = anc.values(rows[m], (lambda s, Pm=Pm, m=m: Pm[s] if Pm else log_R(m, s, g)), "R")
            rep["by_split"].setdefault(sp, {})[m] = report_block(rows[m], g.stems, cfg)
        imgs = sorted(g.stems)
        for m in LEARNED:
            rep["paired_vs_trivial"].setdefault(sp, {})[m] = {
                f"{t:.2f}": SG.paired_split_diff(diff_rows(rows[m], t), diff_rows(rows["trivial"], t), imgs, seed=0, B=2000) for t in TAUS}
        if sp == "val":
            meta, arrays = review(rows["unet_s14000"], rows["optimum"], g, keepP["unet_s14000"], keepP["optimum"])
            np.savez_compressed(OUT / "review_arrays.npz", **arrays)
            (OUT / "review_entries.json").write_text(json.dumps(meta, indent=1, default=float))
        rep.setdefault("provenance", {})[sp] = dict(images=list(g.stems), config_sha256=g.provenance["config_sha256"],
                                                    annotation_freeze=g.provenance["annotation_freeze"])
        del g, rows, keepP
    rep["pred_sha256"] = {m: {s: CM.sha256(xfile(m, s)) for s in CM.stems("train") + CM.stems("val")} for m in LEARNED}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print("wrote", OUT / "report.json", flush=True)


def cmd_export(a):
    d = OUT / "pred_unet_s14000_val"
    d.mkdir(parents=True, exist_ok=True)
    g = P7.grader("val", [T0])
    for s in g.stems:
        np.savez_compressed(d / f"{s}.npz", log_R=log_R("unet_s14000", s, g).astype(np.float32))
    (d / "images.txt").write_text("\n".join(g.stems) + "\n")
    print("exported", len(g.stems), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    sub.add_parser("export")
    sub.add_parser("look084")
    a = ap.parse_args()
    dict(report=cmd_report, export=cmd_export, look084=cmd_look084)[a.cmd](a)


if __name__ == "__main__":
    main()
