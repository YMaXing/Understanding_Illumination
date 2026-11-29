#!/usr/bin/env python3
"""Phase 7e Part D grading and mechanism breakdown (grader env; METRICS.md "Phase 7e").

    taskset -c 0-3 training/grade.sh tools/phase7e_grade.py

For every run in outputs/phase7e/runs: Split, ER_i, ER_m, and their region-correct versions on the 6 images, against
the trivial row. For every failing m pair across correctly separated regions: the log L difference profile at 1, 3 and
10 px from the edge and its class (texture-like / step / ramp, by the registered rule), the boundary's w, band overlap
and the two regions' internal spread. Then the mechanism shares and the registered reading. Writes
outputs/phase7e/grade.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
import phase7d_grade as PG  # noqa: E402  (compact rows, region status, r1, end_label)

ARM = "illum_only_regions_v1"
OUT = CM.OUT / "phase7e"
G3 = np.ones(3) / np.sqrt(3)
DISTS = (1, 3, 10)


def cn(v):
    return float(np.sqrt(np.mean(np.square(v))))


def classify_profile(D, d1, d10, E):
    """The registered rule (first match): texture-like, step at the boundary, smooth ramp."""
    n1, n10 = np.linalg.norm(d1), np.linalg.norm(d10)
    cos = float(d1 @ d10 / (n1 * n10)) if n1 > 0 and n10 > 0 else 0.0
    if max(D) < 0.5 * E or cos < 0.5:
        return "texture", cos
    if D[0] >= 0.6 * max(D[1], D[2]):
        return "step", cos
    return "ramp", cos


class Img:
    def __init__(self, stem, lI):
        b = CM.read_bundle(ARM, stem)
        self.s2 = b["region"]["s2"]
        self.band = b["region"]["mask/band"]
        self.w = b["w"]
        self.n = b["isd"].astype(np.float64)
        li = CM.loss_inputs(ARM, stem)
        el = li["eligible"]
        proj = (lI * self.n).sum(-1)
        self.spread = {}
        for r in np.unique(self.s2[el]):
            v = proj[el & (self.s2 == r)]
            self.spread[int(r)] = float(1.4826 * np.median(np.abs(v - np.median(v))))
        if str(CM.EDGE) not in sys.path:
            sys.path.insert(0, str(CM.EDGE))
        from edge_pipeline.region_eval import end_label
        self.end_label = end_label

    def logL(self, x):
        L = x[0][..., None] * self.n
        if x.shape[0] == 2:
            L = L + x[1][..., None] * G3
        return L

    def pair_features(self, r, L):
        H, W = self.s2.shape
        A = self.end_label(self.s2, r["ay"], r["ax"], r["ar"])
        T = np.hypot(r["bx"] - r["ax"], r["by"] - r["ay"])
        m = max(int(np.ceil(2 * T)) + 1, 2)
        t = np.linspace(0, 1, m)
        px, py = r["ax"] + t * (r["bx"] - r["ax"]), r["ay"] + t * (r["by"] - r["ay"])
        xs, ys = np.clip(np.rint(px).astype(int), 0, W - 1), np.clip(np.rint(py).astype(int), 0, H - 1)
        lab = self.s2[ys, xs]
        k = next((i for i in range(1, m) if lab[i] != A and lab[i - 1] == A), None)
        if k is None:
            k = next((i for i in range(1, m) if lab[i] != lab[i - 1]), None)
        if k is None:
            return None
        ex, ey = (px[k - 1] + px[k]) / 2, (py[k - 1] + py[k]) / 2
        e = np.array([r["bx"] - r["ax"], r["by"] - r["ay"]], float)
        e /= max(np.linalg.norm(e), 1e-12)
        at = lambda x, y: L[int(np.clip(np.rint(y), 0, H - 1)), int(np.clip(np.rint(x), 0, W - 1))]
        Ds = [at(ex + d * e[0], ey + d * e[1]) - at(ex - d * e[0], ey - d * e[1]) for d in DISTS]
        D = [cn(v) for v in Ds]
        wb = float(min(self.w[ys[k - 1], xs[k - 1]], self.w[ys[k], xs[k]]))

        def overlap(x, y, h):
            return bool(self.band[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1].any())
        B = self.end_label(self.s2, r["by"], r["bx"], r["br"])
        sp = [self.spread.get(int(A)), self.spread.get(int(B))]
        sp = [s for s in sp if s is not None]
        return dict(D=D, d1=Ds[0], d10=Ds[2], w=wb, relaxed=wb < 0.5, band=overlap(r["ax"], r["ay"], r["ar"]) or overlap(r["bx"], r["by"], r["br"]),
                    spread=max(sp) if sp else None)


def main():
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    runs = sorted(p for p in (OUT / "runs").glob("*") if p.is_dir())
    stems = sorted({f.stem for p in runs for f in p.glob("*.json")})
    G = Grader("train", images=stems, keep_log_I=True)
    st = PG.region_status()
    imgs = {s: Img(s, G.log_I[s]) for s in stems}
    triv = G.grade({s: G.log_I[s] for s in stems})
    trows = PG.compact(triv)
    out = dict(stems=stems, trivial=dict(headline=GR.headline(triv), R1=PG.r1(trows, stems, st)), runs={})
    base = None
    for p in runs:
        model, lam, var = p.name.split("__")
        lam = float(lam[3:])
        X = {s: np.load(p / f"{s}.npz")["x"].astype(np.float64) for s in stems}
        recs = {s: json.loads((p / f"{s}.json").read_text()) for s in stems}
        L = {s: imgs[s].logL(X[s]) for s in stems}
        res = G.grade({s: G.log_I[s] - L[s] for s in stems})
        rows = PG.compact(res)
        R1 = PG.r1(rows, stems, st)
        sep = [r for r in rows if r["eligible"] and r["kind"] == "m" and not st[(r["image"], r["id"])]]
        feats = {}
        for r in sep:
            f = imgs[r["image"]].pair_features(r, L[r["image"]])
            if f is None:
                continue
            f["fail"] = bool(r["fail"])
            f["E"] = r["E"]
            if r["fail"]:
                f["class"], f["cos"] = classify_profile(f["D"], f["d1"], f["d10"], r["E"])
            f.pop("d1"); f.pop("d10")
            feats[f"{r['image']}|{r['id']}"] = f
        out["runs"][p.name] = dict(model=model, lam=lam, variant=var, headline=GR.headline(res), R1=R1,
                                   sep_m=dict(n=len(sep), fail=sum(r["fail"] for r in sep), rate=sum(r["fail"] for r in sep) / max(len(sep), 1)),
                                   convergence=dict(met_tol=sum(v["converged"] for v in recs.values()), n=len(recs),
                                                    P_over_N={s: v["P_over_N"] for s, v in recs.items()}, it={s: v["it"] for s, v in recs.items()},
                                                    offsets={s: {k: v["offset_solves"][k] for k in ("n", "seconds", "J_drop", "hit_step_cap", "max_last_rel_decrease")}
                                                             for s, v in recs.items()}),
                                   features=feats)
        h = out["runs"][p.name]
        print(p.name, "Split %.3f ER_i %.3f ER_m %.3f | region-correct ER_i %.3f ER_m %.3f | sep-m fail %d/%d | tol met %d/6" % (
            h["headline"]["split"]["value"], h["headline"]["ER_i"]["value"], h["headline"]["ER_m"]["value"], R1["ER_i"]["value"], R1["ER_m"]["value"],
            h["sep_m"]["fail"], h["sep_m"]["n"], h["convergence"]["met_tol"]), flush=True)
    out["trajectories"] = trajectories(G, runs, stems, imgs, st)
    out["mechanisms"] = mechanisms(out)
    (OUT / "grade.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["mechanisms"], indent=1, default=float))



SNAPS = (10000, 20000, 40000, 80000, 120000, 160000, 200000)


def trajectories(G, runs, stems, imgs, st):
    """Addendum: Split, ER_i, ER_m (overall and region-correct) and the correctly-separated m failure rate at each
    snapshot; an image that stopped earlier contributes its stop solution; the settling iteration."""
    T = {}
    for p in runs:
        if not (p / "snaps").exists():
            continue
        recs = {s: json.loads((p / f"{s}.json").read_text()) for s in stems}
        cap = max(r["cap"] for r in recs.values())
        traj = []
        for k in [k for k in SNAPS if k <= cap]:
            X = {}
            for s in stems:
                f = p / "snaps" / f"{s}_it{k}.npz"
                if not f.exists():
                    stop = recs[s]["stopped_at"]                       # stopped before k: its final solution stands
                    if stop > k:
                        raise SystemExit(f"{p.name} {s}: no snapshot for {k}")
                    f = p / "snaps" / (f"{s}_it{stop}.npz" if stop in SNAPS else f"{s}_stop.npz")
                    if not f.exists():
                        raise SystemExit(f"{p.name} {s}: no final solution file for stop {stop}")
                X[s] = np.load(f)["x"].astype(np.float64)
            res = G.grade({s: G.log_I[s] - imgs[s].logL(X[s]) for s in stems})
            rows = PG.compact(res)
            R1 = PG.r1(rows, stems, st)
            sep = [r for r in rows if r["eligible"] and r["kind"] == "m" and not st[(r["image"], r["id"])]]
            h = GR.headline(res)
            traj.append(dict(it=k, split=h["split"]["value"], ER_i=h["ER_i"]["value"], ER_m=h["ER_m"]["value"], R1_split=R1["split"]["value"],
                             R1_ER_i=R1["ER_i"]["value"], R1_ER_m=R1["ER_m"]["value"], sep_m_rate=sum(r["fail"] for r in sep) / max(len(sep), 1),
                             images_stopped=sum(recs[s]["stopped_at"] < k for s in stems)))
        settle = None
        for i, t in enumerate(traj):
            if all(abs(u["split"] - t["split"]) < 0.005 for u in traj[i + 1:]) and i < len(traj) - 1:
                settle = t["it"]
                break
        T[p.name] = dict(trajectory=traj, settling_iteration=settle)
        print(p.name, "settles at", settle, [(t["it"] // 1000, round(t["split"], 3), round(t["sep_m_rate"], 3)) for t in traj], flush=True)
    return T

def mechanisms(out):
    M = {}
    R = out["runs"]
    for name, h in R.items():
        if h["variant"] != "i":
            continue
        model, lam = h["model"], h["lam"]
        F = {k: f for k, f in h["features"].items() if f["fail"]}
        allp = h["features"]
        nF = max(len(F), 1)
        others = [R.get(f"{model}__lam{lam:g}__{v}") for v in ("ii", "iii")]
        fixed = {k for k in F if any(o is not None and k in o["features"] and not o["features"][k]["fail"] for o in others)}
        cls = {c: sum(f["class"] == c for f in F.values()) / nF for c in ("step", "ramp", "texture")}
        spreads = np.array([f["spread"] for f in allp.values() if f["spread"] is not None])
        terc = np.percentile(spreads, [100 / 3, 200 / 3]) if len(spreads) else [np.nan, np.nan]
        by_t = {}
        for i, (lo, hi) in enumerate(((-np.inf, terc[0]), (terc[0], terc[1]), (terc[1], np.inf))):
            sel = [f for f in allp.values() if f["spread"] is not None and lo <= f["spread"] < hi]
            by_t[f"tercile{i + 1}"] = dict(n=len(sel), fail_rate=sum(f["fail"] for f in sel) / max(len(sel), 1))
        base_rel = sum(f["relaxed"] for f in allp.values()) / max(len(allp), 1)
        base_band = sum(f["band"] for f in allp.values()) / max(len(allp), 1)
        sh_rel = sum(f["relaxed"] for f in F.values()) / nF
        sh_band = sum(f["band"] for f in F.values()) / nF
        cross = {}
        for f in F.values():
            key = f"{f['class']}|w{'<' if f['relaxed'] else '>='}0.5|band {'yes' if f['band'] else 'no'}"
            cross[key] = cross.get(key, 0) + 1
        alt = R.get(f"{model}__lam{lam:g}__ii")
        M[name] = dict(model=model, lam=lam, failures=len(F), n_sep=len(allp),
                       m1_unconverged_levels=dict(share_fixed_and_step=sum(1 for k in fixed if F[k]["class"] == "step") / nF,
                                                  share_fixed_any_class=len(fixed) / nF),
                       m2_variation_into_L=dict(share_ramp_or_texture=cls["ramp"] + cls["texture"], classes=cls, fail_rate_by_spread_tercile=by_t,
                                                tercile_edges=[float(x) for x in terc]),
                       m3_relaxed_edges=dict(share_failures=sh_rel, share_all=base_rel, concentration=sh_rel / base_rel if base_rel else None),
                       m4_band_overlap=dict(share_failures=sh_band, share_all=base_band, concentration=sh_band / base_band if base_band else None),
                       cross_tab=cross,
                       alternation=dict(sep_m_rate_i=h["sep_m"]["rate"], sep_m_rate_ii=alt["sep_m"]["rate"] if alt else None,
                                        ER_i_i=h["headline"]["ER_i"]["value"], ER_i_ii=alt["headline"]["ER_i"]["value"] if alt else None))
    reading = [k for k, v in M.items() if v["lam"] in (3.0, 10.0) and v["alternation"]["sep_m_rate_ii"] is not None
               and v["alternation"]["sep_m_rate_ii"] < 0.30 and v["alternation"]["ER_i_ii"] <= v["alternation"]["ER_i_i"]]
    M["registered_reading"] = dict(mechanism_1_main_cause=bool(reading), settings_meeting_it=reading)
    return M


if __name__ == "__main__":
    main()
