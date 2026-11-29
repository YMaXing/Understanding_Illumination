#!/usr/bin/env python3
"""Phase 7f grading and report items (grader env; METRICS.md "Phase 7f").

    taskset -c 0-3 training/grade.sh tools/phase7f_grade.py stage1      # all stage-1 configs on the 6 images; top 3
    taskset -c 0-3 training/grade.sh tools/phase7f_grade.py stage2      # the top 3 on all 80 (train, val); gate
    taskset -c 0-3 training/grade.sh tools/phase7f_grade.py partD       # the b-edge variant (if its runs exist)

Per config: Split, ER_i, ER_m, Leak, Long-range (CIs), continuous errors, region-correct rates, the edge-label × outcome
2×2 tables, strata (glossy / non-glossy, metal/glass, no-step-response, boundary pairs), failure shapes of failing m pairs,
convergence and the 10k/20k/30k trajectory; the trivial row and the old material term alongside.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
from training import matinputs as MI  # noqa: E402
import phase7d_grade as PG  # noqa: E402
import phase7e_grade as EG  # noqa: E402  (classify_profile)

OUT = CM.OUT / "phase7f"
SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]
G3 = np.ones(3) / np.sqrt(3)
_GR, _B = {}, {}


def grader(images=None, split="train"):
    key = (split, tuple(images) if images else None)
    if key not in _GR:
        if str(CM.METRICS) not in sys.path:
            sys.path.insert(0, str(CM.METRICS))
        from core.api import Grader
        _GR[key] = Grader(split, images=list(images) if images else None, keep_log_I=True)
    return _GR[key]


class Img:
    def __init__(self, rule, stem, lI):
        if (rule, stem) in _B:
            self.__dict__ = _B[(rule, stem)].__dict__
            return
        b = MI.read(rule, stem)
        from scipy.ndimage import distance_transform_edt
        self.w, self.n, self.s2 = b["w"], b["isd"] if "isd" in b else b["n"], b["s2"]
        self.n = b["n"].astype(np.float64)
        g = b["graph"]
        step = np.zeros(self.w.shape, bool)
        step[g["rr"][g["src_step"]], g["cc"][g["src_step"]]] = True
        self.dstep = distance_transform_edt(~step)
        if str(CM.EDGE) not in sys.path:
            sys.path.insert(0, str(CM.EDGE))
        from edge_pipeline.region_eval import end_label
        self.end_label = end_label
        _B[(rule, stem)] = self

    def logL(self, x):
        L = x[0][..., None] * self.n
        if x.shape[0] == 2:
            L = L + x[1][..., None] * G3
        return L

    def seg(self, r):
        H, W = self.w.shape
        T = np.hypot(r["bx"] - r["ax"], r["by"] - r["ay"])
        m = max(int(np.ceil(2 * T)) + 1, 2)
        t = np.linspace(0, 1, m)
        px, py = r["ax"] + t * (r["bx"] - r["ax"]), r["ay"] + t * (r["by"] - r["ay"])
        return px, py, np.clip(np.rint(px).astype(int), 0, W - 1), np.clip(np.rint(py).astype(int), 0, H - 1)

    def pair_info(self, r):
        px, py, xs, ys = self.seg(r)
        return dict(relaxed=bool(self.w[ys, xs].min() < 0.5), step_response=bool(self.dstep[ys, xs].min() <= 3.0))

    def crossing(self, r):
        """The Part D edge point (x, y): the first S2 label change leaving A's region along the segment, else the first label
        change, else the segment point of minimum w."""
        px, py, xs, ys = self.seg(r)
        A = self.end_label(self.s2, r["ay"], r["ax"], r["ar"])
        lab = self.s2[ys, xs]
        k = next((i for i in range(1, len(lab)) if lab[i] != A and lab[i - 1] == A), None)
        if k is None:
            k = next((i for i in range(1, len(lab)) if lab[i] != lab[i - 1]), None)
        if k is None:
            k = max(1, int(np.argmin(self.w[ys, xs])))
        return (px[k - 1] + px[k]) / 2, (py[k - 1] + py[k]) / 2

    def profile(self, r, L):
        H, W = self.w.shape
        px, py, xs, ys = self.seg(r)
        A = self.end_label(self.s2, r["ay"], r["ax"], r["ar"])
        lab = self.s2[ys, xs]
        k = next((i for i in range(1, len(lab)) if lab[i] != A and lab[i - 1] == A), None)
        if k is None:
            k = next((i for i in range(1, len(lab)) if lab[i] != lab[i - 1]), None)
        if k is None:                                           # no label change: the segment point of minimum w
            k = max(1, int(np.argmin(self.w[ys, xs])))
        ex, ey = (px[k - 1] + px[k]) / 2, (py[k - 1] + py[k]) / 2
        e = np.array([r["bx"] - r["ax"], r["by"] - r["ay"]], float)
        e /= max(np.linalg.norm(e), 1e-12)
        at = lambda x, y: L[int(np.clip(np.rint(y), 0, H - 1)), int(np.clip(np.rint(x), 0, W - 1))]
        Ds = [at(ex + d * e[0], ey + d * e[1]) - at(ex - d * e[0], ey - d * e[1]) for d in (1, 3, 10)]
        D = [float(np.sqrt(np.mean(v ** 2))) for v in Ds]
        cls, _ = EG.classify_profile(D, Ds[0], Ds[2], r["E"])
        return cls


def rows_all(res):
    """compact rows (eligible i/m/s/d) plus b pairs with both_step."""
    rows = PG.compact(res)
    for r, p in zip(rows, res["pairs"]):
        J = p["J"][GR.TAU] if GR.TAU in p["J"] else p["J"][str(GR.TAU)]
        r["both_step"] = J.get("both_step")
        r["b_ok"] = p["rec"]["kind"] == "b" and not p["rec"]["invalid"] and not J["low_snr"]
    return rows


def phi(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(rule, X, stems, splits, st, classes, metal):
    """X: {stem: coefficients (k, H, W)}. splits: {name: (grader, stems)}. Every report item."""
    out = {}
    for sp, (G, ss) in splits.items():
        imgs = {s: Img(rule, s, G.log_I[s]) for s in ss}
        L = {s: imgs[s].logL(X[s]) for s in ss}
        res = G.grade({s: G.log_I[s] - L[s] for s in ss})
        rows = rows_all(res)
        el = [r for r in rows if r["eligible"]]
        o = dict(headline=GR.headline(res), E=PG.d1(rows), region_correct=PG.r1([dict(r) for r in rows], ss, st))
        for r in el:
            r.update(imgs[r["image"]].pair_info(r))
        o["edge_label_vs_outcome"] = {}
        for kind in ("i", "m"):
            sub = [r for r in el if r["kind"] == kind]
            tab = {f"{'relaxed' if a else 'not relaxed'} | {'fail' if b else 'pass'}": sum(1 for r in sub if r["relaxed"] == a and r["fail"] == b)
                   for a in (True, False) for b in (True, False)}
            o["edge_label_vs_outcome"][kind] = dict(table=tab, phi=phi([r["relaxed"] for r in sub], [r["fail"] for r in sub]), n=len(sub))
        gl = {s for s in ss if CM.glossy(s)}
        sec = GR.secondaries(rows, ss, classes, metal, gl)
        o["strata"] = dict(glossy=sec.get("glossy"), non_glossy=sec.get("non_glossy"), metal_glass=sec.get("metal_glass"))
        o["strata"]["no_step_response"] = {k: dict(**GR.er(rows, ss, lambda r, k=k: r["kind"] == k and r.get("step_response") is False),
                                                   ) for k in ("i", "m")}
        bp = [r for r in rows if r.get("b_ok")]
        o["strata"]["boundary_pairs"] = dict(n=len(bp), both_step_rate=(sum(bool(r["both_step"]) for r in bp) / len(bp)) if bp else None)
        shapes = {}
        for r in el:
            if r["kind"] == "m" and r["fail"]:
                c = imgs[r["image"]].profile(r, L[r["image"]])
                shapes[c] = shapes.get(c, 0) + 1
        nf = max(sum(shapes.values()), 1)
        o["failure_shapes_m"] = dict(counts=shapes, shares={k: v / nf for k, v in shapes.items()})
        out[sp] = o
    return out


def load_run(d, stems):
    X = {s: np.load(d / f"{s}.npz")["x"].astype(np.float64) for s in stems}
    recs = {s: json.loads((d / f"{s}.json").read_text()) for s in stems}
    return X, recs


def trajectory(d, rule, stems, G, recs):
    T = []
    for k in (10000, 20000, 30000):
        X = {}
        for s in stems:
            f = d / "snaps" / f"{s}_it{k}.npz"
            if not f.exists():
                stop = recs[s]["stopped_at"]
                f = d / "snaps" / (f"{s}_it{stop}.npz" if stop in (10000, 20000, 30000) else f"{s}_stop.npz")
            X[s] = np.load(f)["x"].astype(np.float64)
        imgs = {s: Img(rule, s, G.log_I[s]) for s in stems}
        res = G.grade({s: G.log_I[s] - imgs[s].logL(X[s]) for s in stems})
        h = GR.headline(res)
        T.append(dict(it=k, split=h["split"]["value"], ER_i=h["ER_i"]["value"], ER_m=h["ER_m"]["value"]))
    settle = next((t["it"] for i, t in enumerate(T[:-1]) if all(abs(u["split"] - t["split"]) < 0.005 for u in T[i + 1:])), None)
    return dict(points=T, settling_iteration=settle)


def conv(recs):
    v = list(recs.values())
    return dict(tol_met=sum(r["converged"] for r in v), n=len(v), it_mean=float(np.mean([r["it"] for r in v])),
                gap_rel_median=float(np.median([r["gap_rel"] for r in v])), seconds_mean=float(np.mean([r["seconds"] for r in v])),
                samples=dict(used_mean=float(np.mean([r["samples"]["used"] for r in v])), fallback_share=float(
                    sum(r["samples"]["fallback"] for r in v) / max(sum(r["samples"]["points"] for r in v), 1))),
                normal_angle_share_gt45_mean=float(np.mean([r["normal_angle_cached_vs_fitted"]["share_gt45"] for r in v
                                                            if r["normal_angle_cached_vs_fitted"]["share_gt45"] is not None])))


def tie_key(name, split):
    rule, lc, la, e = name.split("__")
    return (split, float(lc[2:]), float(la[2:]), float(e[1:]), ["illum_only", "fpr0.05", "fpr0.1"].index(rule))


def cmd_stage1(a):
    st = PG.region_status()
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    G = grader(SIX)
    triv = G.grade({s: G.log_I[s] for s in SIX})
    out = dict(stems=SIX, trivial=dict(headline=GR.headline(triv), E=PG.d1(PG.compact(triv)), region_correct=PG.r1(PG.compact(triv), SIX, st)),
               old_term={}, configs={})
    E7 = json.loads((CM.OUT / "phase7e" / "grade.json").read_text())["runs"]
    for lam in (3, 10):
        h = E7[f"an_bg__lam{lam}__i"]
        out["old_term"][f"lam{lam}"] = dict(headline=h["headline"], region_correct=h["R1"])
    for d in sorted((OUT / "runs").glob("*")):
        if not d.is_dir() or d.name.startswith("b_v1") or not all((d / f"{s}.json").exists() for s in SIX):
            continue
        rule = d.name.split("__")[0]
        X, recs = load_run(d, SIX)
        ev = evaluate(rule, X, SIX, {"six": (G, SIX)}, st, classes, metal)["six"]
        ev["convergence"] = conv(recs)
        ev["trajectory"] = trajectory(d, rule, SIX, G, recs)
        out["configs"][d.name] = ev
        h = ev["headline"]
        print(d.name, "Split %.3f ER_i %.3f ER_m %.3f | region-correct %.3f | tol %d/6 | settle %s" % (
            h["split"]["value"], h["ER_i"]["value"], h["ER_m"]["value"], ev["region_correct"]["split"]["value"], ev["convergence"]["tol_met"],
            ev["trajectory"]["settling_iteration"]), flush=True)
    ranked = sorted(out["configs"], key=lambda k: tie_key(k, out["configs"][k]["headline"]["split"]["value"]))
    out["ranking"] = [(k, out["configs"][k]["headline"]["split"]["value"]) for k in ranked]
    out["top3"] = ranked[:3]
    (OUT / "stage1.json").write_text(json.dumps(out, indent=1, default=float))
    print("top 3:", out["ranking"][:3], "| trivial", out["trivial"]["headline"]["split"]["value"])


def stage2_eval(cfgs, tag, stems=None):
    st = PG.region_status()
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    tr, va = CM.stems("train"), CM.stems("val")
    if stems is not None:                                      # partial (stopped) stage 2: the stems finished for every config
        tr, va = [s for s in tr if s in stems], [s for s in va if s in stems]
    splits = {sp: (grader(ss if stems is not None else None, sp), ss) for sp, ss in (("train", tr), ("val", va)) if ss}
    out = dict(trivial={}, old_term={}, configs={})
    triv_rows = {}
    for sp, (G, ss) in splits.items():
        res = G.grade({s: G.log_I[s] for s in ss})
        triv_rows[sp] = PG.compact(res)
        out["trivial"][sp] = dict(headline=GR.headline(res), E=PG.d1(triv_rows[sp]), region_correct=PG.r1(PG.compact(res), ss, st))
    for lam in (3, 10):
        g = json.loads((CM.OUT / "phase7d" / "grades" / f"illum_only_regions_v1__q0.95__lam{lam}.json").read_text())
        out["old_term"][f"lam{lam} (Phase 7d, a·n)"] = {sp: dict(headline=g[sp]["headline"], E_i=g[sp]["E_i"], E_m=g[sp]["E_m"]) for sp in ("train", "val")}
    for name in cfgs:
        d = OUT / "runs" / name
        rule = name.split("__")[0]
        X, recs = load_run(d, tr + va)
        ev = evaluate(rule, X, tr + va, splits, st, classes, metal)
        for sp, (G, ss) in splits.items():
            ev[sp]["trajectory"] = trajectory(d, rule, ss, G, {s: recs[s] for s in ss})
        ev["convergence"] = conv(recs)
        hi = ev["train"]["headline"]["split"]["ci"][1]
        dv = None
        if "val" in splits:
            rows_val = PG.compact(splits["val"][0].grade({s: splits["val"][0].log_I[s] - Img(rule, s, None).logL(X[s]) for s in va}))
            dv = PG.SG.paired_split_diff(rows_val, triv_rows["val"], va)
        ev["gate"] = dict(train_ci_upper=hi, train_ci_upper_below_050=hi < 0.50, val_minus_trivial=dv, val_ci_below_0=(dv["ci"][1] < 0) if dv else None,
                          passes=bool(hi < 0.50 and dv is not None and dv["ci"][1] < 0), partial=stems is not None, n_train=len(tr), n_val=len(va))
        out["configs"][name] = ev
        print(tag, name, "train Split %.3f %s (n=%d) val %s (n=%d) | gate %s" % (ev["train"]["headline"]["split"]["value"], np.round(ev["train"]["headline"]["split"]["ci"], 3).tolist(),
              len(tr), ("%.3f" % ev["val"]["headline"]["split"]["value"]) if "val" in ev else "-", len(va), ev["gate"]["passes"]), flush=True)
    return out


def cmd_stage2(a):
    S1 = json.loads((OUT / "stage1.json").read_text())
    out = stage2_eval(S1["top3"], "stage2")
    (OUT / "stage2.json").write_text(json.dumps(out, indent=1, default=float))


def cmd_stage2_partial(a):
    """Owner stop (2026-11-29): grade the stage-2 runs that finished, on the stems finished for all 3 configs."""
    S1 = json.loads((OUT / "stage1.json").read_text())
    done = set.intersection(*[{f.stem for f in (OUT / "runs" / c).glob("*.json")} for c in S1["top3"]])
    out = stage2_eval(S1["top3"], "stage2-partial", stems=sorted(done))
    out["stems"] = sorted(done)
    (OUT / "stage2_partial.json").write_text(json.dumps(out, indent=1, default=float))


def cmd_partD(a):
    S1 = json.loads((OUT / "stage1.json").read_text())
    best = S1["top3"][0]
    name = "b_v1__" + best.split("__", 1)[1]
    st = PG.region_status()
    classes, metal = GR.m_classes_and_metal(CM.OUT / "phase7" / "m_classes_metal.json")
    G = grader(SIX)
    d = OUT / "runs" / name
    X, recs = load_run(d, SIX)
    six = evaluate("b_v1", X, SIX, {"six": (G, SIX)}, st, classes, metal)["six"]
    six["convergence"] = conv(recs)
    out = dict(config=name, six=six)
    if all((d / f"{s}.json").exists() for s in CM.stems("train") + CM.stems("val")):
        out["all80"] = stage2_eval([name], "partD")["configs"][name]
    (OUT / "partD.json").write_text(json.dumps(out, indent=1, default=float))
    print(name, "six Split %.3f" % six["headline"]["split"]["value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stage1", "stage2", "stage2_partial", "partD"])
    a = ap.parse_args()
    {"stage1": cmd_stage1, "stage2": cmd_stage2, "stage2_partial": cmd_stage2_partial, "partD": cmd_partD}[a.cmd](a)


if __name__ == "__main__":
    main()
