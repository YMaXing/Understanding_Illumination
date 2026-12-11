#!/usr/bin/env python3
"""Continuous base Phase 1, steps 5-6 (METRICS.md "Phase 1, steps 5-6"). Edges env, after cbase_p1_step6_frozen.py:

    env -u PYTHONPATH uv run --project edges python illumination_edge/cbase_p1_step56.py [--workers 12]

Step 5: soft-shadow height at the 7 step-4 sites (sobel_fine vs the frozen default) and the synthetic blurred-step sweep.
Step 6: min illumination weight along each pair's segment for both detectors on the 80 train + val images; recall (i),
harm (m, geometry-covered counts), b; relaxed area; image-bootstrap CIs; the registered decision rule.
Writes only under outputs/cbase_p1/.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from edges import continuous_base as CB                      # noqa: E402
from edges.canny_edges import load_tiff, smooth_and_gradient  # noqa: E402
import cbase_p1 as P1                                          # noqa: E402  (line, sample, fwhm helpers, phase1_weight)

OUT = HERE / "outputs" / "cbase_p1"
S6 = OUT / "step6"
TAG = "annotations-v1.1"
SPLIT = ROOT / "metrics" / "splits" / "split100.json"
THR = (0.75, 0.5, 0.25)
SCORED, EXCL = ("i", "b", "m"), ("s", "d")
LN11 = float(np.log(1.1))


def sha_txt(t):
    return hashlib.sha256(t.encode()).hexdigest()


def sobel_fine_s(img):
    L, valid = CB.luma_log(img)
    mag = smooth_and_gradient(L, valid, 2.0)[3]
    E = np.where(valid, mag / CB.exact_k(2.0), 0).astype(np.float32)
    return L, valid, E, CB.logistic(E)


def seg(p):
    A = np.array([p["A"]["y"], p["A"]["x"]], float)
    B = np.array([p["B"]["y"], p["B"]["x"]], float)
    n = max(int(np.ceil(np.linalg.norm(B - A) / 0.25)), 1)
    t = np.linspace(0, 1, n + 1)
    return A[None] + t[:, None] * (B - A)[None]


def smin(img, pts):
    return float(ndi.map_coordinates(img.astype(np.float64), [pts[:, 0], pts[:, 1]], order=1, mode="nearest").min())


def one_image(job):
    setname, stem = job
    ann_txt = subprocess.run(["git", "show", f"{TAG}:metrics/annotations/{stem}.json"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout
    ann = json.loads(ann_txt)
    if ann.get("image") != stem:
        raise ValueError(f"{stem}: annotation names {ann.get('image')}")
    img, _ = load_tiff(S6 / "inputs" / "img" / f"{stem}.tif")
    L, valid, E, s = sobel_fine_s(img)
    ax = np.load(S6 / "aux" / f"{stem}.npz")
    G = ax["G"].astype(bool)
    wI = {"sobel_fine": (1 - (1 - P1.W_MIN) * (s * (1 - G)).astype(np.float32)).astype(np.float32),
          "frozen": ax["w_illum"].astype(np.float32)}
    gw = ax["w_geom"].astype(np.float32)
    if wI["frozen"].shape != E.shape or gw.shape != E.shape:
        raise ValueError(f"{stem}: shape mismatch")
    Ls1 = smooth_and_gradient(L, valid, 1.0)[0]
    rows, n_excl = [], {}
    for p in ann["pairs"]:
        t = p["type"]
        if t in EXCL:
            n_excl[t] = n_excl.get(t, 0) + 1
            continue
        if t not in SCORED:
            raise ValueError(f"{stem} {p['id']}: unknown pair type {t!r}: refused")
        pts = seg(p)
        r = dict(image=stem, set=setname, id=p["id"], type=t, geom_min=smin(gw, pts))
        for d in wI:
            r[f"mI_{d}"] = smin(wI[d], pts)
            r[f"mC_{d}"] = min(r[f"mI_{d}"], r["geom_min"])
        if t == "i":
            r["rise_v2"], r["delta"] = P1.rise_width_v2(Ls1, p)
        rows.append(r)
    area = {d: int(((wI[d] < 0.5) & valid).sum()) for d in wI}
    return dict(stem=stem, set=setname, rows=rows, n_excluded_by_name=n_excl, ann_sha256=sha_txt(ann_txt),
                n_valid=int(valid.sum()), relaxed_px=area)


# ---------------------------------------------------------------- aggregation
def shares(rows, key, thr):
    v = np.array([r[key] for r in rows])
    return dict(n=len(v), mean=float(v.mean()) if len(v) else None,
                **{f"lt{t}": float((v < t).mean()) if len(v) else None for t in thr})


def boot(images, rows, ptype, key_a, key_b, t, idx):
    """Paired image bootstrap of share(key < t) for detectors a, b and their difference (b - a)."""
    imgs = {im: i for i, im in enumerate(images)}
    num_a, num_b, den = np.zeros(len(images)), np.zeros(len(images)), np.zeros(len(images))
    for r in rows:
        if r["type"] == ptype:
            i = imgs[r["image"]]
            num_a[i] += r[key_a] < t
            num_b[i] += r[key_b] < t
            den[i] += 1
    A, B, D = num_a[idx].sum(1), num_b[idx].sum(1), den[idx].sum(1)
    ok = D > 0
    ra, rb = A[ok] / D[ok], B[ok] / D[ok]
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(a=q(ra), b=q(rb), diff=q(rb - ra))


def scope_table(name, stems, recs):
    rows = [r for s in stems for r in recs[s]["rows"]]
    out = dict(n_images=len(stems))
    for d in ("frozen", "sobel_fine"):
        out[d] = dict(i=shares([r for r in rows if r["type"] == "i"], f"mI_{d}", THR),
                      b=shares([r for r in rows if r["type"] == "b"], f"mI_{d}", THR),
                      m_harm=shares([r for r in rows if r["type"] == "m"], f"mC_{d}", THR),
                      m_illum_only=shares([r for r in rows if r["type"] == "m"], f"mI_{d}", THR))
        nv = sum(recs[s]["n_valid"] for s in stems)
        per = [recs[s]["relaxed_px"][d] / recs[s]["n_valid"] for s in stems]
        out[d]["relaxed_area"] = dict(pooled=sum(recs[s]["relaxed_px"][d] for s in stems) / nv, per_image_median=float(np.median(per)))
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    out["ci"] = {f"{pt}_lt{t}": boot(stems, rows, pt, f"{k}_frozen", f"{k}_sobel_fine", t, idx)
                 for pt, k in (("i", "mI"), ("m", "mC"), ("b", "mI")) for t in THR}
    return out


def step5(n_workers):
    r4 = json.loads((OUT / "results.json").read_text())
    rows = []
    for cls in ("soft", "sharp"):
        for x in r4["transition"][cls]["rows"]:
            st = x["image"]
            img, _ = load_tiff(ROOT / "image_data" / "depth_and_surface_normal_edges" / f"{st}.tif")
            L, valid, E, s = sobel_fine_s(img)
            ax = np.load(OUT / "frozen" / "aux" / f"{st}.npz")
            ann = json.loads(subprocess.run(["git", "show", f"{TAG}:metrics/annotations/{st}.json"], cwd=ROOT, check=True,
                                            capture_output=True, text=True).stdout)
            p = next(q for q in ann["pairs"] if q["id"] == x["id"])
            u, pts, Ls = P1.line(p, P1.EXT)
            G = ax["G"].astype(bool)
            w_sf = P1.phase1_weight((s * (1 - G)).astype(np.float32), ax["w_geom"])
            w_fz = ax["w_union"]
            prof = lambda a: P1.sample(a, pts)
            rows.append(dict(cls=cls, image=st, id=x["id"], A=x["A"], B=x["B"], rise_v1=x["rise_px"], rise_v2=x["rise_v2_px"],
                             delta=x["delta_log"], geom_min_profile=round(float(prof(ax["w_geom"]).min()), 4),
                             sobel_fine=dict(peak_E=round(float(prof(E).max()), 3), peak_s=round(float(prof(s).max()), 4),
                                             min_w=round(float(prof(w_sf).min()), 4), relaxed_len=float((prof(w_sf) < 0.5).sum() * P1.STEP_U)),
                             frozen=dict(peak_s=round(float(prof(ax["R_frozen"]).max()), 4), min_w=round(float(prof(w_fz).min()), 4),
                                         relaxed_len=float((prof(w_fz) < 0.5).sum() * P1.STEP_U))))
    sweep = []
    rr, cc = np.mgrid[0:CB.STEP_N, 0:CB.STEP_N]
    for r in (2, 4, 8, 12, 16, 24, 32, 48):
        sb = r / 2.5631
        base = norm.cdf((cc - CB.STEP_COL) / sb)
        for h in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
            mag = smooth_and_gradient(h * base, np.ones(base.shape, bool), 2.0)[3]
            e = float(mag[CB.STEP_ROWS, 128:384].max() / CB.exact_k(2.0))
            sweep.append(dict(rise=r, h=h, peak_E=round(e, 4), peak_s=round(float(CB.logistic(np.array(e))), 4)))
    return dict(sites=rows, sweep=sweep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    fg = json.loads((S6 / "frozen_gates.json").read_text())
    if not fg["ok"]:
        raise SystemExit("frozen-side gates did not pass")
    jobs = [(j["set"], j["stem"]) for j in fg["jobs"]]
    res = dict(step5=step5(a.workers))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(one_image, jobs)}
    split = json.loads(SPLIT.read_text())["images"]
    split = {r["stem"]: r["split"] for r in split} if isinstance(split, list) else {k: v["split"] for k, v in split.items()}
    s42 = [s for n, s in jobs if n != "draw54"]
    s38 = [s for n, s in jobs if n == "draw54"]
    allst = s42 + s38
    if len(s42) != 42 or len(s38) != 38 or any(split[s] not in ("train", "val") for s in allst):
        raise SystemExit("image sets are not the 42 + 38 train / val")
    val = [s for s in allst if split[s] == "val"]
    scopes = {"all80": allst, "the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"]}
    res["scopes"] = {k: scope_table(k, v, recs) for k, v in scopes.items()}
    res["scope_stems"] = scopes
    # rise-bin information (i pairs, all 80)
    irows = [r for s in allst for r in recs[s]["rows"] if r["type"] == "i"]
    bins = {"<=4": lambda r: r["delta"] >= LN11 and r["rise_v2"] <= 4, "4-8": lambda r: r["delta"] >= LN11 and 4 < r["rise_v2"] <= 8,
            "8-16": lambda r: r["delta"] >= LN11 and 8 < r["rise_v2"] <= 16, ">16": lambda r: r["delta"] >= LN11 and r["rise_v2"] > 16,
            "not measured": lambda r: not r["delta"] >= LN11}
    res["i_by_rise"] = {b: dict(n=len(sel), **{d: float(np.mean([r[f"mI_{d}"] < 0.5 for r in sel])) if sel else None
                                               for d in ("frozen", "sobel_fine")})
                        for b, f in bins.items() for sel in [[r for r in irows if f(r)]]}
    # decision rule
    dec = {}
    for sc in ("the42", "the38"):
        T = res["scopes"][sc]
        di = T["sobel_fine"]["i"]["lt0.5"] - T["frozen"]["i"]["lt0.5"]
        dm = T["sobel_fine"]["m_harm"]["lt0.5"] - T["frozen"]["m_harm"]["lt0.5"]
        dec[sc] = dict(d_recall=di, d_harm=dm, recall_rises=di > 0, harm_ok=dm <= 0.02)
    res["decision"] = dict(per_scope=dec, adopt=all(v["recall_rises"] and v["harm_ok"] for v in dec.values()))
    res["labels"] = {s: recs[s]["ann_sha256"] for s in allst}
    res["n_excluded_by_name"] = {s: recs[s]["n_excluded_by_name"] for s in allst}
    (OUT / "step56").mkdir(exist_ok=True)
    with open(OUT / "step56" / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "step56" / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
