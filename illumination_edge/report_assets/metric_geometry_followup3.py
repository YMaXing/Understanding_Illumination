"""Third follow-up to metric_geometry.py (read-only, arm-blind, val only; information only). Reads only
review/metric_geometry/pairs.csv (no image, annotation file, prediction or arm output):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

 1. Agreement by (b) sigma_b bin for the 16 px half-length cells h16_k2 and h16_k5 (and h8_k2 again with the same bins
    for reference): per bin pairs, failure rate of (a) sigma_f 1 / 2 and (b), median |(a) - (b)| and share <= 0.5 px
    per sigma_f, 'clean' (neither failed) and 'finite' (both values exist, flags ignored). Agreement limit = upper edge
    of the highest bin whose median |(a) - (b)| is <= 0.5 px at both sigma_f; lower bins that exceed are listed.
 2. The adaptive-window step was conditional on the limit moving up with the window. It did not (h 8 vs h 16), so it
    was not run.
 3. Crossing points inside a patch on acharya_mrudula_079 and visaria_keval_069: which patch, and the distance from the
    crossing point to that patch's edge (square patch, edge at |dx| or |dy| = r + 0.5 from the centre; distance =
    min(r + 0.5 - |dx|, r + 0.5 - |dy|); r + 0.5 means the crossing point is the patch centre).
Writes review/metric_geometry/followup3/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
SRC = PP.root("report_assets") / "review" / "metric_geometry"
OUT = SRC / "followup3"
EDGES = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, np.inf]
A_FAIL = {"order", "bound", "invalid", "nostep"}
B_FAIL = {"b_invalid", "b_nofit", "b_wide", "b_shift", "b_lowsnr"}
TYPES = {"i": "shadow (i)", "m": "material (m)"}
IMG3 = ("acharya_mrudula_079", "visaria_keval_069")
CELLS = ("h8_k2", "h16_k2", "h16_k5")


def lab(i):
    lo, hi = EDGES[i], EDGES[i + 1]
    return f"> {lo:g}" if not np.isfinite(hi) else f"{lo:g}–{hi:g}"


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fails_from_flags(flags):
    fl = [x for x in flags.split(";") if x]
    nc = flags == "no_crossing"
    a = {sf: nc or any(x.startswith(f"a{sf}_") and x.split("_", 1)[1] in A_FAIL for x in fl) for sf in (1, 2)}
    return a, nc or any(x in B_FAIL for x in fl)


def bin_table(recs):
    out = []
    for i in range(len(EDGES) - 1):
        lo, hi = EDGES[i], EDGES[i + 1]
        B = [r for r in recs if np.isfinite(r["sb_b"]) and lo <= r["sb_b"] < hi]
        row = dict(bin=lab(i), i=i, n=len(B))
        for k in ("fail_a1", "fail_a2", "fail_b"):
            row[k] = float(np.mean([r[k] for r in B])) if B else None
        for sf in (1, 2):
            for var in ("clean", "finite"):
                d = [abs(r[f"sb_a{sf}"] - r["sb_b"]) for r in B if np.isfinite(r[f"sb_a{sf}"])
                     and not (var == "clean" and (r[f"fail_a{sf}"] or r["fail_b"]))]
                row[f"{var}_sf{sf}_n"] = len(d)
                row[f"{var}_sf{sf}_med"] = float(np.median(d)) if d else None
                row[f"{var}_sf{sf}_le05"] = float(np.mean(np.array(d) <= 0.5)) if d else None
        out.append(row)
    return out


def limit(bins, var="clean"):
    data = [b for b in bins if all(b[f"{var}_sf{sf}_med"] is not None for sf in (1, 2))]
    ok = [all(b[f"{var}_sf{sf}_med"] <= 0.5 for sf in (1, 2)) for b in data]
    if not any(ok):
        return dict(agrees_up_to_px=None)
    j = max(i for i, o in enumerate(ok) if o)
    return dict(agrees_up_to_px=float(EDGES[data[j]["i"] + 1]), last_bin=data[j]["bin"],
                exceeding_bins_below=[data[i]["bin"] for i in range(j) if not ok[i]])


def fmt_limit(x):
    if x["agrees_up_to_px"] is None:
        return "no bin within 0.5 px at both σ_f"
    s = f"agrees up to {x['agrees_up_to_px']:g} px (last bin {x['last_bin']})"
    return s + (f"; lower bins exceeding: {', '.join(x['exceeding_bins_below'])}" if x["exceeding_bins_below"] else "")


def main():
    rows = list(csv.DictReader((SRC / "pairs.csv").open()))
    assert len(rows) == 1191
    OUT.mkdir(parents=True, exist_ok=True)
    pc = lambda x: "–" if x is None else f"{100 * x:.0f} %"   # noqa: E731
    nm = lambda x: "–" if x is None else f"{x:.2f}"           # noqa: E731
    res = dict(pairs_csv_sha256=sha(SRC / "pairs.csv"), script=str(Path(__file__).resolve()), script_sha256=sha(__file__), cells={})
    L = ["# Metric geometry, follow-up 3 (from pairs.csv only)", "",
         "## 1. Agreement by (b) σ_b bin, 16 px half-length (h 8, k 2 repeated for reference)", "",
         "Clean = neither estimate failed; finite = both values exist, flags ignored. Agreement limit = upper edge of the highest "
         "bin whose median |(a) − (b)| is ≤ 0.5 px at both σ_f (lower bins that exceed are listed). (b) fails by definition "
         "above h/2, so bins above h/2 have no clean pairs.", "", "| cell | type | clean | finite |", "|---|---|---|---|"]
    T = {}
    for cn in CELLS:
        for t in TYPES:
            R = []
            for r in rows:
                if r["pair_type"] != t:
                    continue
                a, b = fails_from_flags(r[f"flags_{cn}"])
                R.append(dict(sb_b=f(r[f"sb_b_{cn}"]), sb_a1=f(r[f"sb_a_sf1_{cn}"]), sb_a2=f(r[f"sb_a_sf2_{cn}"]),
                              fail_a1=a[1], fail_a2=a[2], fail_b=b))
            bins = bin_table(R)
            T[(cn, t)] = dict(bins=bins, limit_clean=limit(bins), limit_finite=limit(bins, "finite"))
            L.append(f"| {cn} | {TYPES[t]} | {fmt_limit(T[(cn, t)]['limit_clean'])} | {fmt_limit(T[(cn, t)]['limit_finite'])} |")
    L.append("")
    for (cn, t), x in T.items():
        res["cells"][f"{cn}|{t}"] = x
        L += [f"### {cn}, {TYPES[t]}", "",
              "| (b) σ_b px | pairs | fail (a) σ_f 1 | fail (a) σ_f 2 | fail (b) | clean σ_f 1: n, median abs diff, ≤ 0.5 | clean σ_f 2 | finite σ_f 1 | finite σ_f 2 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b in x["bins"]:
            if b["n"]:
                c = [f"{b[f'{v}_sf{sf}_n']}, {nm(b[f'{v}_sf{sf}_med'])}, {pc(b[f'{v}_sf{sf}_le05'])}" for v in ("clean", "finite") for sf in (1, 2)]
                L.append(f"| {b['bin']} | {b['n']} | {pc(b['fail_a1'])} | {pc(b['fail_a2'])} | {pc(b['fail_b'])} | " + " | ".join(c) + " |")
        L.append("")
    # 3
    P = []
    for r in rows:
        if r["image"] not in IMG3 or r["cross_in_patch"] != "True":
            continue
        cx, cy = f(r["cross_x"]), f(r["cross_y"])
        for end in ("a", "b"):
            x, y, rr = int(r[f"{end}x"]), int(r[f"{end}y"]), int(r[f"{end}r"])
            dx, dy = abs(cx - x), abs(cy - y)
            if dx <= rr + 0.5 and dy <= rr + 0.5:
                P.append(dict(image=r["image"], pair_id=r["pair_id"], pair_type=r["pair_type"], s=f(r["s"]), patch=end.upper(),
                              r=rr, length_px=f(r["length_px"]), cross_t=f(r["cross_t"]), cross_x=cx, cross_y=cy,
                              dist_to_patch_edge_px=round(min(rr + 0.5 - dx, rr + 0.5 - dy), 3),
                              dist_to_patch_centre_px=round(math.hypot(cx - x, cy - y), 3)))
    with (OUT / "in_patch_079_069.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0]))
        w.writeheader()
        w.writerows(P)
    res["in_patch_079_069"] = P
    L += ["## 3. Crossing point inside a patch, acharya_mrudula_079 and visaria_keval_069", "",
          "Distance to the patch edge = how far inside the square patch (edge at r + 0.5 px from the centre) the crossing point "
          "lies; r + 0.5 means it is the patch centre. Crossing t = position along A→B.", "",
          "| image | pair id | type | s | patch | r | length px | crossing t px | distance to patch edge px | distance to centre px |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in P:
        L.append(f"| {p['image']} | {p['pair_id']} | {p['pair_type']} | {p['s']:.3f} | {p['patch']} | {p['r']} | {p['length_px']:.1f} | "
                 f"{p['cross_t']:.2f} | {p['dist_to_patch_edge_px']:.2f} | {p['dist_to_patch_centre_px']:.2f} |")
    (OUT / "followup3.json").write_text(json.dumps(res, indent=1))
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:15]))


if __name__ == "__main__":
    main()
