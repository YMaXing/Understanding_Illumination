#!/usr/bin/env python3
"""Phase 4.5 operating curves: recall vs confusion while sweeping each method's main thresholds, on synthetic data
(benchmark v2 + the two stress sets) and on the real frozen pairs. Operating points are chosen on synthetic data
only and then marked on the real curves.

    illumination_edge/run.sh operating_curves.py [--workers 8] [--out outputs/scores/curves]

Families (everything else at its tuned / default value):
  p4v2:E     Phase 4-v2 E threshold, lo = hi = x
  p4v2:k     Phase 4-v2 signature-1 tolerance k (standard errors)
  ref:r      reference set difference with a stricter step threshold: step pixels kept only if their two-sided
             step_contrast >= ln x (x >= the detector's default r_step 1.4; looser values would need the step detector
             rerun), then the usual 2 px geom (w < 0.5) / material removal. x = 1.4 is exactly ref_w0.5.
Phase 4 output counted as illumination = illum OR ambiguous (Phase 5's candidate set; ambiguous is ~1 % anyway).

Synthetic axes:
  recall      benchmark v2, base set (delta > 0): fraction of lit-surface centreline with a detection within t
              (bench_score's definition); also FA / 1k centreline px
  confusion   illumination rate on synthetic MATERIAL edges: the lightness-only stress edges and the albedo-only
              edges of the coincident set, pooled (t = 2 px)
  coincident  recall on the coincident (shadow + albedo) edges; shadow-only control recall
Real axes (frozen snapshot, centre rule): i+b recall vs m-pair illumination rate (and lightness-like m pairs).
Operating points (synthetic only): reference = its default (x = 1.4); Phase 4-v2 = the point of either family with
the highest synthetic recall whose synthetic confusion <= the reference's ("matched confusion"), plus the tuned
default (E = 4, k = 3) for comparison.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import baseline_ref as BR
import common as C
import illum_edges as IE
import pairs_score as PS

E_GRID = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0]
K_GRID = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 1e6]
R_GRID = [1.4, 1.5, 1.6, 1.8, 2.0, 2.3, 2.7, 3.2, 4.0]
B2 = C.OUT / "benchmark_v2"
ST_L, ST_C = C.OUT / "stress_neutral_shadow", C.OUT / "stress_coincident"   # ST_L: the neutral-shadow set (was "lightness")
FROZEN = C.OUT / "annotate" / "pairs_2026-11-09T00-25-43_balanced.json"
FROZEN_CSV = PS.snapshot()[1]["csv"]         # PAIRS_SNAPSHOT=v1|v2


def families():
    P = json.loads((C.OUT / "p4_v2" / "params.json").read_text())
    out = [("p4v2:E", x, dict(P, lo=x, hi=x)) for x in E_GRID]
    out += [("p4v2:k", x, dict(P, k=x)) for x in K_GRID]
    out += [("ref:r", x, None) for x in R_GRID]
    return out


# ---------------------------------------------------------------- detections per (family point, image)
def step_contrast(path):
    z = np.load(path)
    H, W = (int(v) for v in z["shape"])
    c = np.zeros((H, W), np.float32)
    if len(z["coords"]):
        c[z["coords"][:, 0], z["coords"][:, 1]] = z["step_contrast"]
    return c


class Source:
    """Everything needed to produce one image's detections for any family point."""

    def __init__(self, cache_dir, step_path, mat_path, stem):
        self.cache_dir, self.step_path, self.mat_path, self.stem = cache_dir, step_path, mat_path, stem
        self._p4 = self._ref = None

    def p4(self, name, P):
        if self._p4 is None:
            self._p4 = IE.load_cache(name, self.cache_dir)
        sh, idx, F, D, _ = self._p4
        o = IE.classify(sh, idx, F, D, P)
        return o["illum"] | o["ambiguous"]

    def _load_ref(self):
        if self._ref is None:
            c = step_contrast(self.step_path)
            mat = np.load(self.mat_path)["edges"].astype(bool)
            self._ref = (c, self.geom_near(c.shape), C.dist_to(mat) <= 2)
        return self._ref

    def geom_near(self, shape):
        if getattr(self, "_geom", None) is None:
            w, _ = C.load_geom(self.stem, shape)
            self._geom = C.dist_to(w < 0.5) <= 2
        return self._geom

    def ref(self, x, kind="ref"):
        """kind ref: step minus (geom | material) within 2 px; refnogeom: minus material only; step: no removal."""
        c, g, mt = self._load_ref()
        keep = (c >= np.log(x) - 1e-5) & (c > 0)          # float32 contrasts; x = 1.4 keeps every step px
        if kind == "ref":
            keep &= ~(g | mt)
        elif kind == "refnogeom":
            keep &= ~mt
        return keep

    def det(self, name, fam, x, P):
        kind = fam.split(":")[0]
        if P is not None and "dir" in P:                     # precomputed detections (e.g. a Phase 5 sweep)
            z = np.load(C.OUT / "det" / P["dir"] / f"{name}.npz")
            d = z["illum"].astype(bool)
            return d | z["ambiguous"].astype(bool) if P.get("cand") else d
        if kind in ("ref", "refnogeom", "step"):
            return self.ref(x, kind)
        d = self.p4(name, P)
        return d & ~self.geom_near(d.shape) if kind.endswith("+geom") else d


def src_orig(stem):
    return Source(C.OUT / "p4" / "cache", BR.BASE / "step" / "orig" / f"{stem}.npz", BR.BASE / "material" / f"{stem}.npz",
                  stem)


# ---------------------------------------------------------------- evaluators (one worker = one image, all points)
def eval_v2(r, fams=None):
    fams = fams or families()
    gt = np.load(B2 / r["gt"])
    w = float(r["w"])
    t = max(2.0, w / 2)
    sv = gt["score_valid"].astype(bool)
    Cl = gt["centerline"].astype(bool) & sv
    far_ok = sv & (C.dist_to(Cl) > t) & (C.dist_to(gt["gate_edge"].astype(bool)) > t)
    si = Source(C.OUT / "p4_v2" / "cache", BR.BASE / "step" / "bench_v2" / f"{r['id']}.npz",
                BR.BASE / "material_v2" / f"{r['id']}.npz", r["stem"])
    so = Source(C.OUT / "p4_v2" / "cache", BR.BASE / "step" / "orig" / f"{r['stem']}.npz",
                BR.BASE / "material_v2" / f"{r['stem']}.npz", r["stem"])
    out = []
    for fam, x, P in fams:
        di, do = si.det(r["id"], fam, x, P), so.det(r["stem"], fam, x, P)
        hit = int((C.dist_to(di)[Cl] <= t).sum())
        fa = int((di & (C.dist_to(do) > 2) & far_ok).sum())
        out.append(dict(set="v2", fam=fam, x=x, stem=r["stem"], n=int(Cl.sum()), hit=hit, fa=fa))
    return out


def eval_stress(job, fams=None):
    fams = fams or families()
    root, r = job
    gt = np.load(Path(root) / "gt" / f"{r['id']}.npz")
    B = gt["boundary"]
    if "kind" in gt.files:
        kinds = {"coincident": gt["kind"][B] == 1, "albedo": gt["kind"][B] == 2, "shadow": gt["kind"][B] == 3}
        t = np.maximum(2.0, gt["w"][B] / 2)
        sub = "stress_coincident"
    else:
        kinds = {"lightness": np.ones(int(B.sum()), bool)}
        t = 2.0
        sub = "stress_neutral_shadow"
    si = Source(Path(root) / "p4_cache", BR.BASE / "step" / sub / f"{r['id']}.npz", BR.BASE / "material" / f"{r['id']}.npz",
                r["stem"])
    out = []
    for fam, x, P in fams:
        hit = C.dist_to(si.det(r["id"], fam, x, P))[B] <= t
        for k, sel in kinds.items():
            out.append(dict(set=k, fam=fam, x=x, stem=r["stem"], n=int(sel.sum()), hit=int(hit[sel].sum()), fa=0))
    return out


def eval_real(stem, fams=None):
    fams = fams or families()
    pairs = [q for q in PS.read_pairs(FROZEN_CSV) if q["image"] == stem]
    so = src_orig(stem)
    out = []
    for fam, x, P in fams:
        d = so.det(stem, fam, x, P)
        for kind, sel in (("real_ib", lambda q: q["type"] in ("i", "b")), ("real_m", lambda q: q["type"] == "m"),
                          ("real_m_light", lambda q: q["type"] == "m" and q["isd_angle_folded"] <= 15)):
            Q = [q for q in pairs if sel(q)]
            out.append(dict(set=kind, fam=fam, x=x, stem=stem, n=len(Q), hit=sum(PS.near_segment(q, d) for q in Q), fa=0))
    return out


# ---------------------------------------------------------------- aggregation, choice, plot
def pooled(rows, st, fam, x):
    R = [r for r in rows if r["set"] == st and r["fam"] == fam and r["x"] == x]
    n = sum(r["n"] for r in R)
    return sum(r["hit"] for r in R) / n if n else float("nan"), R


def img_ci(R):
    stems = sorted({r["stem"] for r in R})
    a = np.array([sum(r["hit"] for r in R if r["stem"] == s) for s in stems], float)
    b = np.array([sum(r["n"] for r in R if r["stem"] == s) for s in stems], float)
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    with np.errstate(invalid="ignore"):
        return [round(float(v), 3) for v in np.nanpercentile(a[idx].sum(1) / b[idx].sum(1), [2.5, 97.5])]


def plot(table, chosen, path):
    """Three panels drawn with OpenCV (matplotlib is not installed)."""
    panels = [("synthetic: v2 recall vs material-edge illum rate", "syn_conf", "v2_recall"),
              ("coincident set: coincident recall vs albedo-only illum rate", "albedo", "coincident"),
              ("REAL frozen pairs: i+b recall vs m-pair illum rate", "real_m", "real_ib")]
    cols = {"p4v2:E": (40, 120, 230), "p4v2:k": (40, 170, 60), "ref:r": (200, 60, 60)}
    Wp, Hp, m = 520, 430, 55
    canvas = np.full((Hp + 24, Wp * 3, 3), 255, np.uint8)
    for pi, (title, xk, yk) in enumerate(panels):
        ox = pi * Wp
        X = lambda v: int(ox + m + v * (Wp - m - 15))
        Y = lambda v: int(Hp - m - v * (Hp - m - 35))
        cv2.rectangle(canvas, (X(0), Y(1)), (X(1), Y(0)), (0, 0, 0), 1)
        for g in np.linspace(0, 1, 6):
            cv2.line(canvas, (X(g), Y(0)), (X(g), Y(0) + 4), (0, 0, 0), 1)
            cv2.putText(canvas, f"{g:.1f}", (X(g) - 10, Y(0) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.line(canvas, (X(0) - 4, Y(g)), (X(0), Y(g)), (0, 0, 0), 1)
            cv2.putText(canvas, f"{g:.1f}", (ox + 18, Y(g) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, title, (ox + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, xk.replace("_", " "), (X(0.45), Hp - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
        for fam, col in cols.items():
            pts = sorted([(r[xk], r[yk]) for r in table if r["fam"] == fam], key=lambda p: p[0])
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(canvas, (X(a[0]), Y(a[1])), (X(b[0]), Y(b[1])), col, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(canvas, (X(p[0]), Y(p[1])), 3, col, -1, cv2.LINE_AA)
        for lab, r in chosen.items():
            cv2.drawMarker(canvas, (X(r[xk]), Y(r[yk])), (0, 0, 0), cv2.MARKER_STAR if "matched" in lab else cv2.MARKER_SQUARE,
                           14, 2)
    y0 = 40
    for fam, col in cols.items():
        cv2.line(canvas, (Wp * 3 - 200, y0), (Wp * 3 - 175, y0), col, 3)
        cv2.putText(canvas, fam, (Wp * 3 - 170, y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        y0 += 18
    cv2.putText(canvas, "square: default / tuned point; star: p4v2 matched to the reference on synthetic confusion",
                (15, Hp + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=C.OUT / "scores" / "curves")
    args = ap.parse_args()
    with open(B2 / "manifest.csv") as f:
        v2 = [r for r in csv.DictReader(f) if r["set"] == "base"]
    jobs_s = [(str(ST_L), r) for r in csv.DictReader(open(ST_L / "manifest.csv"))] + \
             [(str(ST_C), r) for r in csv.DictReader(open(ST_C / "manifest.csv"))]
    stems = [p.stem for p in C.list_images()]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for res in ex.map(eval_v2, v2):
            rows += res
        for res in ex.map(eval_stress, jobs_s):
            rows += res
        for res in ex.map(eval_real, stems):
            rows += res
    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    for fam, x, _ in families():
        d = dict(fam=fam, x=x)
        for st, key in (("v2", "v2_recall"), ("lightness", "lightness"), ("albedo", "albedo"), ("coincident", "coincident"),
                        ("shadow", "shadow"), ("real_ib", "real_ib"), ("real_m", "real_m"), ("real_m_light", "real_m_light")):
            d[key], R = pooled(rows, st, fam, x)
            if st in ("v2", "real_ib", "real_m"):
                d[key + "_ci"] = img_ci(R)
        Rv = [r for r in rows if r["set"] == "v2" and r["fam"] == fam and r["x"] == x]
        d["v2_fa_per_1k"] = 1000 * sum(r["fa"] for r in Rv) / sum(r["n"] for r in Rv)
        Rc = [r for r in rows if r["set"] in ("lightness", "albedo") and r["fam"] == fam and r["x"] == x]
        d["syn_conf"] = sum(r["hit"] for r in Rc) / sum(r["n"] for r in Rc)
        table.append(d)
    ref0 = next(r for r in table if r["fam"] == "ref:r" and r["x"] == 1.4)
    tuned = next(r for r in table if r["fam"] == "p4v2:E" and r["x"] == 4.0)
    ok = [r for r in table if r["fam"].startswith("p4v2") and r["syn_conf"] <= ref0["syn_conf"]]
    matched = max(ok, key=lambda r: (r["v2_recall"], -r["v2_fa_per_1k"])) if ok else None
    chosen = {"ref default (r = 1.4)": ref0, "p4v2 tuned (E = 4, k = 3)": tuned}
    if matched:
        chosen[f"p4v2 matched ({matched['fam']} = {matched['x']:g})"] = matched
    with open(args.out / "curves.csv", "w", newline="") as f:
        keys = [k for k in table[0] if not k.endswith("_ci")]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in table])
    (args.out / "curves.json").write_text(json.dumps(dict(table=table, chosen=chosen), indent=1, default=float))
    plot(table, chosen, args.out / "curves.png")
    f3 = lambda v: f"{v:.3f}"
    L = ["| family | x | v2 recall | v2 FA/1k | synthetic material-edge illum (lightness, albedo) | coincident recall | "
         "shadow-only recall | REAL i+b recall | REAL m illum | REAL lightness-like m illum |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        L.append(f"| {r['fam']} | {r['x']:g} | {f3(r['v2_recall'])} | {r['v2_fa_per_1k']:.0f} | {f3(r['syn_conf'])} "
                 f"({f3(r['lightness'])}, {f3(r['albedo'])}) | {f3(r['coincident'])} | {f3(r['shadow'])} | "
                 f"{f3(r['real_ib'])} | {f3(r['real_m'])} | {f3(r['real_m_light'])} |")
    L += ["", "Operating points chosen on synthetic data only, then read off the real curves (image CIs):", "",
          "| point | v2 recall [CI] | synthetic confusion | REAL i+b recall [CI] | REAL m illum [CI] |", "|---|---|---|---|---|"]
    for lab, r in chosen.items():
        L.append(f"| {lab} | {f3(r['v2_recall'])} {r['v2_recall_ci']} | {f3(r['syn_conf'])} | {f3(r['real_ib'])} "
                 f"{r['real_ib_ci']} | {f3(r['real_m'])} {r['real_m_ci']} |")
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
