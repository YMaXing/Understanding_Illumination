"""Second follow-up to metric_geometry.py (read-only, arm-blind, val only; information only). Reads only
review/metric_geometry/pairs.csv (no image, annotation file, prediction or arm output):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

1. Cell h 8, k 2: pairs binned by estimate (b) sigma_b (0-0.5, 0.5-1, 1-1.5, 1.5-2, 2-3, 3-4, > 4 px), per type. Per
   bin: pairs, failure rate of (a) at sigma_f 1, (a) at sigma_f 2 and (b) (failure sets as metric_geometry.py), median
   |(a) - (b)| and share |(a) - (b)| <= 0.5 px at each sigma_f. Two variants: "clean" = neither estimate failed;
   "finite" = both values finite, failure flags ignored. Pairs with no (b) value are counted apart.
   Note: (b) fails by definition above h/2 = 4 px (b_wide), so the > 4 bin has no clean pairs.
2. Smallest bin lower edge from which every higher bin with clean pairs has median |(a) - (b)| <= 0.5 at both
   sigma_f (per type and pooled; also for "finite").
3. Pairs whose crossing point falls inside a patch: counts by type and image; s distribution in-patch vs others
   (quantiles, share s <= 0.30, Mann-Whitney U two-sided).
Writes review/metric_geometry/followup2/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT = PP.root("project")  # project folder (project_paths.py)
SRC = PP.root("report_assets") / "review" / "metric_geometry"
OUT = SRC / "followup2"
CN = "h8_k2"
EDGES = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, np.inf]
LABELS = ["0–0.5", "0.5–1", "1–1.5", "1.5–2", "2–3", "3–4", "> 4"]
A_FAIL = {"order", "bound", "invalid", "nostep"}
B_FAIL = {"b_invalid", "b_nofit", "b_wide", "b_shift", "b_lowsnr"}
TYPES = {"i": "shadow (i)", "m": "material (m)", "all": "both"}
QS = (10, 25, 50, 75, 90)


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def fails(r):
    fl = [x for x in r[f"flags_{CN}"].split(";") if x]
    a = {sf: any(x.startswith(f"a{sf}_") and x.split("_", 1)[1] in A_FAIL for x in fl) or r[f"flags_{CN}"] == "no_crossing"
         for sf in (1, 2)}
    b = any(x in B_FAIL for x in fl) or r[f"flags_{CN}"] == "no_crossing"
    return a, b


def med(v):
    return float(np.median(v)) if len(v) else None


def quant(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), **{f"q{q}": (float(np.percentile(v, q)) if len(v) else None) for q in QS})


def main():
    rows = list(csv.DictReader((SRC / "pairs.csv").open()))
    assert len(rows) == 1191
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(source=dict(pairs_csv_sha256=hashlib.sha256((SRC / "pairs.csv").read_bytes()).hexdigest()),
               script=str(Path(__file__).resolve()), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # ---- 1
    T1 = {}
    for t in TYPES:
        R = [r for r in rows if t == "all" or r["pair_type"] == t]
        nob = [r for r in R if not np.isfinite(f(r[f"sb_b_{CN}"]))]
        bins = []
        for lo, hi, lab in zip(EDGES[:-1], EDGES[1:], LABELS):
            B = [r for r in R if np.isfinite(f(r[f"sb_b_{CN}"])) and (lo <= f(r[f"sb_b_{CN}"]) < hi or (lab == "> 4" and f(r[f"sb_b_{CN}"]) >= lo))]
            row = dict(bin=lab, n=len(B))
            fa = [fails(r) for r in B]
            row["fail_a1"] = float(np.mean([a[1] for a, _ in fa])) if B else None
            row["fail_a2"] = float(np.mean([a[2] for a, _ in fa])) if B else None
            row["fail_b"] = float(np.mean([b for _, b in fa])) if B else None
            for sf in (1, 2):
                for var in ("clean", "finite"):
                    d = []
                    for r, (a, b) in zip(B, fa):
                        va, vb = f(r[f"sb_a_sf{sf}_{CN}"]), f(r[f"sb_b_{CN}"])
                        if not (np.isfinite(va) and np.isfinite(vb)):
                            continue
                        if var == "clean" and (a[sf] or b):
                            continue
                        d.append(abs(va - vb))
                    row[f"{var}_sf{sf}_n"] = len(d)
                    row[f"{var}_sf{sf}_median_absdiff"] = med(d)
                    row[f"{var}_sf{sf}_share_le_05"] = float(np.mean(np.array(d) <= 0.5)) if d else None
            bins.append(row)
        T1[t] = dict(n=len(R), n_no_b_value=len(nob), bins=bins)
    res["bins"] = T1
    # ---- 2
    T2 = {}
    for t in TYPES:
        for var in ("clean", "finite"):
            bins = T1[t]["bins"]
            ok = [all((b[f"{var}_sf{sf}_median_absdiff"] is None) or b[f"{var}_sf{sf}_median_absdiff"] <= 0.5 for sf in (1, 2))
                  for b in bins]
            has = [all(b[f"{var}_sf{sf}_n"] > 0 for sf in (1, 2)) for b in bins]
            thr = None
            for i in range(len(bins)):
                if all(ok[j] for j in range(i, len(bins))) and any(has[j] for j in range(i, len(bins))):
                    thr = dict(from_bin=bins[i]["bin"], sigma_b_px=EDGES[i],
                               bins_with_data=[bins[j]["bin"] for j in range(i, len(bins)) if has[j]],
                               empty_bins_above=[bins[j]["bin"] for j in range(i, len(bins)) if not has[j]])
                    break
            T2[f"{t}|{var}"] = thr
    res["threshold"] = T2
    # ---- 3
    T3 = dict(by_image={}, by_type={})
    imgs = list(dict.fromkeys(r["image"] for r in rows))
    for s in imgs:
        T3["by_image"][s] = {t: dict(in_patch=sum(r["image"] == s and r["pair_type"] == t and r["cross_in_patch"] == "True" for r in rows),
                                     n=sum(r["image"] == s and r["pair_type"] == t for r in rows)) for t in ("i", "m")}
    for t in TYPES:
        R = [r for r in rows if t == "all" or r["pair_type"] == t]
        si = np.array([f(r["s"]) for r in R if r["cross_in_patch"] == "True"])
        so = np.array([f(r["s"]) for r in R if r["cross_in_patch"] != "True"])
        mw = stats.mannwhitneyu(si, so, alternative="two-sided") if len(si) and len(so) else None
        T3["by_type"][t] = dict(in_patch=quant(si), others=quant(so),
                                share_s_le_030_in=float(np.mean(si <= 0.30)) if len(si) else None,
                                share_s_le_030_others=float(np.mean(so <= 0.30)),
                                mannwhitney_p=float(mw.pvalue) if mw else None,
                                prob_in_gt_other=float(mw.statistic / (len(si) * len(so))) if mw else None)
    res["in_patch"] = T3
    (OUT / "followup2.json").write_text(json.dumps(res, indent=1))
    # ---- markdown
    def pc(x):
        return "–" if x is None else f"{100 * x:.0f} %"

    def nm(x):
        return "–" if x is None else f"{x:.2f}"

    L = ["# Metric geometry, follow-up 2 (cell h 8, k 2; from pairs.csv only)", "",
         "Bins by estimate (b) σ_b. Failure rates per estimate over all pairs in the bin. |(a) − (b)|: 'clean' = neither "
         "estimate failed; 'finite' = both values exist, flags ignored. (b) fails by definition above h/2 = 4 px (b_wide), so "
         "the > 4 bin has no clean pairs.", ""]
    for t in TYPES:
        x = T1[t]
        L += [f"## 1. {TYPES[t]} ({x['n']} pairs; {x['n_no_b_value']} without a (b) value)", "",
              "| (b) σ_b px | pairs | fail (a) σ_f 1 | fail (a) σ_f 2 | fail (b) | clean σ_f 1: n, median abs diff, ≤ 0.5 | clean σ_f 2: n, median, ≤ 0.5 | finite σ_f 1: n, median, ≤ 0.5 | finite σ_f 2: n, median, ≤ 0.5 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b in x["bins"]:
            cells = [f"{b[f'{v}_sf{sf}_n']}, {nm(b[f'{v}_sf{sf}_median_absdiff'])}, {pc(b[f'{v}_sf{sf}_share_le_05'])}"
                     for v in ("clean", "finite") for sf in (1, 2)]
            L.append(f"| {b['bin']} | {b['n']} | {pc(b['fail_a1'])} | {pc(b['fail_a2'])} | {pc(b['fail_b'])} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## 2. Smallest σ_b from which every higher bin has median |(a) − (b)| ≤ 0.5 px at both σ_f", ""]
    for k, v in T2.items():
        t, var = k.split("|")
        L.append(f"- {TYPES[t]}, {var}: " + ("none" if v is None else
                 f"from the {v['from_bin']} px bin (σ_b ≥ {v['sigma_b_px']:g} px); bins with data {', '.join(v['bins_with_data'])}"
                 + (f"; empty above: {', '.join(v['empty_bins_above'])}" if v["empty_bins_above"] else "")))
    L += ["", "## 3. Crossing point inside a patch", "", "| image | i in patch / i | m in patch / m |", "|---|---|---|"]
    for s, v in T3["by_image"].items():
        L.append(f"| {s} | {v['i']['in_patch']} / {v['i']['n']} | {v['m']['in_patch']} / {v['m']['n']} |")
    L += ["", "| type | in patch n | s q10 / q25 / median / q75 / q90, in patch | others n | same, others | s ≤ 0.30 in / others | Mann-Whitney p | P(s_in > s_other) |",
          "|---|---|---|---|---|---|---|---|"]
    for t in TYPES:
        x = T3["by_type"][t]
        qi, qo = x["in_patch"], x["others"]
        L.append(f"| {TYPES[t]} | {qi['n']} | " + " / ".join(nm(qi[f'q{q}']) for q in QS) + f" | {qo['n']} | "
                 + " / ".join(nm(qo[f'q{q}']) for q in QS) + f" | {pc(x['share_s_le_030_in'])} / {pc(x['share_s_le_030_others'])} | "
                 + (f"{x['mannwhitney_p']:.2g}" if x["mannwhitney_p"] is not None else "–") + f" | {nm(x['prob_in_gt_other'])} |")
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
