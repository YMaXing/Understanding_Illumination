#!/usr/bin/env python3
"""Continuous base Phase 1b, step 7 (METRICS.md "Continuous base, Phase 1b"): registered edge-zone read-out on the
continuous illumination weight of every arm, the 80 train + val images. Edges env, after cbase_p1b_zones.py:

    env -u PYTHONPATH uv run --project edges python illumination_edge/cbase_p1b_pairs.py [--workers 12]

Arms: frozen default (exporter w_illum / w_union), s_soft and s_soft_r at five midpoint shifts, sobel_fine (reference).
Per pair: relaxed at theta (some zone pixel < theta) on w_I (i, b, m illumination-only) and on combined w (m harm with
geometry); continuous relax = mean over the zone of 1 - w. |s(4)|-weighted and unweighted ratio-of-sums; paired image
bootstrap; relaxed area; raw-step sanity share; i recall by blur width; the registered decision rule.
Parity gate (added, label-based check of the read-out): the frozen arm's combined recall_pf / recall_cont over i + b
reproduce Phase 4b's working_default baseline (edge_pipeline/outputs/phase4b/report.json) on the 42 and the 38.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from edges import continuous_base as CB       # noqa: E402
from edges import soft_step as SS              # noqa: E402
from edges.canny_edges import load_tiff, smooth_and_gradient   # noqa: E402
import cbase_p1 as P1                          # noqa: E402  (rise_width_v2)

S6 = HERE / "outputs" / "cbase_p1" / "step6"
OUT = HERE / "outputs" / "cbase_p1b"
ZON = OUT / "zones"
P4B = ROOT / "edge_pipeline" / "outputs" / "phase4b" / "report.json"
SPLIT = ROOT / "metrics" / "splits" / "split100.json"
THR = (0.75, 0.5, 0.25)
DELTAS = (-0.10, -0.05, 0.0, 0.05, 0.10)
W_MIN = 0.05
LN11 = float(np.log(1.1))
BINS = (("<=4", 0, 4), ("4-8", 4, 8), ("8-16", 8, 16), (">16", 16, np.inf))


def arm_names():
    return ["frozen", "sobel_fine"] + [f"{v}@{d:+.2f}" for v in ("s_soft", "s_soft_r") for d in DELTAS]


def one_image(stem):
    img, _ = load_tiff(S6 / "inputs" / "img" / f"{stem}.tif")
    L, valid = CB.luma_log(img)
    ev = SS.evidence(L, valid)
    ax = np.load(S6 / "aux" / f"{stem}.npz")
    G = ax["G"].astype(bool)
    gw = ax["w_geom"].astype(np.float32)
    raw = np.load(S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    z = np.load(ZON / f"{stem}.npz")
    rr, cc, off, meta = z["rr"], z["cc"], z["off"], json.loads(str(z["meta"]))
    arms = {}
    wi = ax["w_illum"].astype(np.float32)
    arms["frozen"] = (wi, np.clip(np.minimum(gw, wi), W_MIN, 1).astype(np.float32), None)
    sources = {"sobel_fine": np.where(valid, CB.logistic(ev["E"][2.0]), 0).astype(np.float32)}
    for v, ramp in (("s_soft", False), ("s_soft_r", True)):
        for d in DELTAS:
            sources[f"{v}@{d:+.2f}"] = SS.soft_maps(ev, d, ramp)["s"]
    for k, s in sources.items():
        wI = (1 - (1 - W_MIN) * (s * (1 - G)).astype(np.float32)).astype(np.float32)
        arms[k] = (wI, np.clip(np.minimum(gw, wI), W_MIN, 1).astype(np.float32), s)
    n = len(meta)
    cells = {}
    area = {}
    sanity = {}
    for k, (wI, wC, s) in arms.items():
        vI, vC = wI[rr, cc].astype(np.float64), wC[rr, cc].astype(np.float64)
        relI = np.zeros((n, len(THR)), bool)
        relC = np.zeros((n, len(THR)), bool)
        cI, cC = np.zeros(n), np.zeros(n)
        for j in range(n):
            a, b = off[j], off[j + 1]
            xi, xc = vI[a:b], vC[a:b]
            relI[j] = [bool((xi < t).any()) for t in THR]
            relC[j] = [bool((xc < t).any()) for t in THR]
            cI[j], cC[j] = float(np.mean(1 - xi)), float(np.mean(1 - xc))
        cells[k] = dict(relI=relI, relC=relC, cI=cI, cC=cC)
        area[k] = int(((wI < 0.5) & valid).sum())
        if s is not None:
            sanity[k] = int((s[raw] > 0.5).sum())
    Ls1 = smooth_and_gradient(L, valid, 1.0)[0]
    rise = np.full(n, np.nan)
    for j, p in enumerate(meta):
        if p["type"] == "i":
            q = p["q"]
            pp = dict(A=dict(y=q["a_row"], x=q["a_col"]), B=dict(y=q["b_row"], x=q["b_col"]))
            r2, dl = P1.rise_width_v2(Ls1, pp)
            rise[j] = r2 if dl >= LN11 else np.nan
    return dict(stem=stem, types=[p["type"] for p in meta], w4=np.array([p["w4"] for p in meta]), t=[p["t"] for p in meta],
                cells=cells, area=area, n_valid=int(valid.sum()), sanity=sanity, n_raw=int(raw.sum()), rise=rise)


# ---------------------------------------------------------------- aggregation
def per_img_sums(recs, stems, arm, ptype, field, col=None, sel=None):
    """(n_img, 2, 2): [weighted num, den], [unweighted num, den] per image."""
    A = np.zeros((len(stems), 2, 2))
    for i, s in enumerate(stems):
        r = recs[s]
        m = np.array([t == ptype for t in r["types"]])
        if sel is not None:
            m &= sel(r)
        x = r["cells"][arm][field]
        x = (x[:, col] if col is not None else x)[m].astype(np.float64)
        w = r["w4"][m]
        A[i, 0] = ((w * x).sum(), w.sum())
        A[i, 1] = (x.sum(), m.sum())
    return A


def ratio(A, idx=None):
    if idx is None:
        S = A.sum(0)
        return [float(S[0, 0] / S[0, 1]) if S[0, 1] else None, float(S[1, 0] / S[1, 1]) if S[1, 1] else None]
    S = A[idx].sum(1)
    return S[:, 0, 0] / np.maximum(S[:, 0, 1], 1e-12)


def scope(recs, stems, arms):
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    out = {}
    spec = {"i": ("i", "relI", "cI"), "b": ("b", "relI", "cI"), "m_geo": ("m", "relC", "cC"), "m_illum": ("m", "relI", "cI")}
    for a in arms:
        row = {}
        for nm, (pt, rel, cont) in spec.items():
            row[nm] = {f"lt{t}": ratio(per_img_sums(recs, stems, a, pt, rel, j)) for j, t in enumerate(THR)}
            row[nm]["cont"] = ratio(per_img_sums(recs, stems, a, pt, cont))
            row[nm]["n"] = int(per_img_sums(recs, stems, a, pt, cont)[:, 1, 1].sum())
        nv = sum(recs[s]["n_valid"] for s in stems)
        row["relaxed_area"] = dict(pooled=sum(recs[s]["area"][a] for s in stems) / nv,
                                   per_image_median=float(np.median([recs[s]["area"][a] / recs[s]["n_valid"] for s in stems])))
        if a != "frozen":
            row["raw_sanity"] = (sum(recs[s]["sanity"][a] for s in stems) / sum(recs[s]["n_raw"] for s in stems))
        row["i_by_blur"] = {}
        for b, lo, hi in BINS:
            sel = lambda r, lo=lo, hi=hi: np.array([(not np.isnan(x)) and lo < x <= hi if lo > 0 else (not np.isnan(x)) and x <= hi
                                                     for x in r["rise"]])
            A = per_img_sums(recs, stems, a, "i", "relI", 1, sel)
            row["i_by_blur"][b] = dict(n=int(A[:, 1, 1].sum()), rate=ratio(A))
        # CIs (weighted) on the decision quantities, paired with the frozen arm
        ci = {}
        for nm, pt, rel in (("i_lt0.5", "i", "relI"), ("m_geo_lt0.5", "m", "relC")):
            Aa = per_img_sums(recs, stems, a, pt, rel, 1)
            Af = per_img_sums(recs, stems, "frozen", pt, rel, 1)
            ra, rf = ratio(Aa, idx), ratio(Af, idx)
            ci[nm] = dict(value=np.percentile(ra, [2.5, 97.5]).tolist(), diff_vs_frozen=np.percentile(ra - rf, [2.5, 97.5]).tolist())
        row["ci_w"] = ci
        out[a] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    zj = json.loads((OUT / "zones.json").read_text())
    if not zj["ok"]:
        raise SystemExit("zones / label gate did not pass")
    stems = [j["stem"] for j in jobs]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(one_image, stems)}
    split = json.loads(SPLIT.read_text())["images"]
    split = {r["stem"]: r["split"] for r in split} if isinstance(split, list) else {k: v["split"] for k, v in split.items()}
    s42 = [j["stem"] for j in jobs if j["set"] != "draw54"]
    s38 = [j["stem"] for j in jobs if j["set"] == "draw54"]
    val = [s for s in stems if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "val": val, "val_without_084": [s for s in val if s != "taiwei_cui_084"],
              "all80": stems, "train": [s for s in stems if split[s] == "train"]}
    arms = arm_names()
    res = dict(scopes={k: scope(recs, v, arms) for k, v in scopes.items()}, scope_n={k: len(v) for k, v in scopes.items()})

    # parity gate: frozen combined recall over i + b vs Phase 4b's working_default baseline
    rep = json.loads(P4B.read_text())["summary"]["baseline"]
    par = {}
    for sc, nm in (("the42", "the 42"), ("the38", "the 38")):
        st = scopes[sc]
        A = per_img_sums(recs, st, "frozen", "i", "relC", 1) + per_img_sums(recs, st, "frozen", "b", "relC", 1)
        C_ = per_img_sums(recs, st, "frozen", "i", "cC") + per_img_sums(recs, st, "frozen", "b", "cC")
        mine = dict(pf_w=ratio(A)[0], pf_u=ratio(A)[1], cont_w=ratio(C_)[0], cont_u=ratio(C_)[1])
        ref = rep[nm]["combined"]
        refv = dict(pf_w=ref["recall_pf"]["w"]["value"], pf_u=ref["recall_pf"]["u"]["value"],
                    cont_w=ref["recall_cont"]["w"]["value"], cont_u=ref["recall_cont"]["u"]["value"])
        par[sc] = dict(mine=mine, phase4b=refv, ok=all(abs(mine[k] - refv[k]) < 1e-9 for k in mine))
    res["parity_gate"] = par
    if not all(v["ok"] for v in par.values()):
        (OUT / "pairs_results.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit(f"parity gate failed: {par}")

    # decision rule (weighted, theta 0.5)
    dec = {}
    for v in ("s_soft", "s_soft_r"):
        q = {}
        for d in DELTAS:
            k = f"{v}@{d:+.2f}"
            per = {}
            for sc in ("the42", "the38"):
                T, F = res["scopes"][sc][k], res["scopes"][sc]["frozen"]
                di = T["i"]["lt0.5"][0] - F["i"]["lt0.5"][0]
                dm = T["m_geo"]["lt0.5"][0] - F["m_geo"]["lt0.5"][0]
                per[sc] = dict(d_recall=di, d_harm=dm, ok=bool(di >= 0 and dm <= 0.02))
            q[f"{d:+.2f}"] = dict(per_scope=per, qualifies=all(x["ok"] for x in per.values()),
                                  relaxed_area_80=res["scopes"]["all80"][k]["relaxed_area"]["pooled"])
        quals = [d for d in q if q[d]["qualifies"]]
        chosen = min(quals, key=lambda d: (q[d]["relaxed_area_80"], abs(float(d)))) if quals else None
        dec[v] = dict(by_delta=q, adopted=chosen is not None, delta=chosen,
                      relaxed_area_80=q[chosen]["relaxed_area_80"] if chosen else None)
    ad = [v for v in dec if dec[v]["adopted"]]
    res["decision"] = dict(variants=dec, adopt=min(ad, key=lambda v: dec[v]["relaxed_area_80"]) if ad else None)
    res["inputs"] = dict(zones_json_sha256=hashlib.sha256((OUT / "zones.json").read_bytes()).hexdigest(),
                         labels_sha256=zj["labels_sha256"], frozen_gates_sha256=hashlib.sha256((S6 / "frozen_gates.json").read_bytes()).hexdigest())
    (OUT / "pairs_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(parity=par, decision=res["decision"]), indent=1, default=float))


if __name__ == "__main__":
    main()
