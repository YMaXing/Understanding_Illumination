"""Fourth (closing) follow-up to metric_geometry.py (read-only, arm-blind, val only; information only).

    cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Inputs: review/metric_geometry/pairs.csv and the input images (the evaluator's log I and valid mask through
core.api.Grader, split "val"). No prediction, arm output, pass/fail or residual.

1. Shadow (i) pairs, cell h 8, k 2: each estimate gets one of three classes at threshold T in {1.5, 2, 3} px:
   failed (failure sets as in metric_geometry.py), sharp (sigma_b <= T), soft (sigma_b > T). Unweighted Cohen's kappa
   between (a) and (b), for (a) at sigma_f 1 and at sigma_f 2, with the 3 x 3 confusion matrices. For reference, also
   the two-class kappa over the pairs where neither estimate failed.
2. Straddle test for every pair whose crossing point lies inside a patch (square, half-size r, edge at r + 0.5; the
   same test as pairs.csv's cross_in_patch). The crossing point c and the edge normal n are recomputed with
   metric_geometry.crossing. Gate: cross_t equals pairs.csv. The patch's valid pixels split by sign((q - c) . n);
   pixels with (q - c) . n == 0 go to neither half. d = RMS over channels of the difference of the two halves'
   median log I (the rule for s). Straddle at factor f in {0.3, 0.5, 0.7} when d > f x s. Undetermined when either
   half has fewer than MIN_HALF valid pixels.
Writes review/metric_geometry/followup4/.
"""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("metric_geometry", HERE / "metric_geometry.py")
MG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MG)

SRC = MG.OUT
OUT = MG.OUT / "followup4"
CN = "h8_k2"
THR = (1.5, 2.0, 3.0)
FACTORS = (0.3, 0.5, 0.7)
MIN_HALF = 3
A_FAIL = {"order", "bound", "invalid", "nostep"}
B_FAIL = {"b_invalid", "b_nofit", "b_wide", "b_shift", "b_lowsnr"}
CLASSES = ("failed", "sharp", "soft")


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kappa(M):
    M = np.asarray(M, float)
    n = M.sum()
    if n == 0:
        return None
    po = np.trace(M) / n
    pe = float((M.sum(0) * M.sum(1)).sum()) / n ** 2
    return None if pe == 1 else float((po - pe) / (1 - pe))


def part1(rows):
    R = [r for r in rows if r["pair_type"] == "i"]
    out = {}
    for sf in (1, 2):
        for T in THR:
            M = np.zeros((3, 3), int)
            M2 = np.zeros((2, 2), int)
            for r in R:
                fl = [x for x in r[f"flags_{CN}"].split(";") if x]
                fa = any(x.startswith(f"a{sf}_") and x.split("_", 1)[1] in A_FAIL for x in fl)
                fb = any(x in B_FAIL for x in fl)
                va, vb = f(r[f"sb_a_sf{sf}_{CN}"]), f(r[f"sb_b_{CN}"])
                ca = 0 if (fa or not np.isfinite(va)) else (1 if va <= T else 2)
                cb = 0 if (fb or not np.isfinite(vb)) else (1 if vb <= T else 2)
                M[ca, cb] += 1
                if ca and cb:
                    M2[ca - 1, cb - 1] += 1
            out[f"sf{sf}|T{T:g}"] = dict(n=int(M.sum()), kappa3=kappa(M), agree3=float(np.trace(M) / M.sum()), confusion3=M.tolist(),
                                         n2=int(M2.sum()), kappa2_clean=kappa(M2), agree2=float(np.trace(M2) / M2.sum()) if M2.sum() else None,
                                         confusion2=M2.tolist())
    return out


def part2(rows):
    res6 = json.loads(MG.RES6.read_text())
    val = res6["scopes"]["val"]["images"]
    G = MG.P7.grader("val", [0.10], images=val)
    assert G.split == "val" and sorted(G.stems) == sorted(val)
    tgt = {}
    for r in rows:
        if r["cross_in_patch"] == "True":
            tgt.setdefault(r["image"], []).append(r)
    out, gate = [], []
    for stem in G.stems:
        if stem not in tgt:
            continue
        lI, valid = G.log_I[stem], G.images[stem]["valid"]
        mag, J = MG.gradient_fields(lI, MG.SIGMA_G)
        gvalid = ndi.binary_erosion(valid, iterations=int(math.ceil(3 * MG.SIGMA_G)), border_value=0)
        st = {S["pair"]["id"]: S for S in G.images[stem]["statics"] if S["kind"] in MG.TYPES}
        Hh, Ww = valid.shape
        for r in tgt[stem]:
            pr = st[r["pair_id"]]["pair"]
            cr = MG.crossing(mag, J, gvalid, pr["A"], pr["B"])
            if abs(cr["t"] - f(r["cross_t"])) > 1e-9:
                gate.append((stem, r["pair_id"]))
            c, n = cr["c"], cr["n"]
            for end, P in (("A", pr["A"]), ("B", pr["B"])):
                x0, y0, rr = P["x"], P["y"], P["r"]
                if not (abs(c[0] - x0) <= rr + 0.5 and abs(c[1] - y0) <= rr + 0.5):
                    continue
                ys, xs = np.mgrid[y0 - rr:y0 + rr + 1, x0 - rr:x0 + rr + 1]
                ys, xs = ys.ravel(), xs.ravel()
                keep = (xs >= 0) & (xs < Ww) & (ys >= 0) & (ys < Hh)
                ys, xs = ys[keep], xs[keep]
                v = valid[ys, xs]
                ys, xs = ys[v], xs[v]
                side = (xs - c[0]) * n[0] + (ys - c[1]) * n[1]
                lo, hi = side < 0, side > 0
                nlo, nhi = int(lo.sum()), int(hi.sum())
                rec = dict(image=stem, pair_id=r["pair_id"], pair_type=r["pair_type"], s=f(r["s"]), patch=end, r=rr,
                           cross_t=cr["t"], n_valid=int(len(ys)), n_half_before=nlo, n_half_after=nhi, n_on_line=int(len(ys) - nlo - nhi))
                if min(nlo, nhi) >= 1:
                    d = np.median(lI[ys[hi], xs[hi]], 0) - np.median(lI[ys[lo], xs[lo]], 0)
                    rec["d_halves"] = float(np.sqrt(np.mean(d ** 2)))
                else:
                    rec["d_halves"] = float("nan")
                rec["d_over_s"] = rec["d_halves"] / rec["s"]
                det = min(nlo, nhi) >= MIN_HALF
                for fac in FACTORS:
                    rec[f"straddle_{fac:g}"] = ("undetermined" if not det else ("yes" if rec["d_halves"] > fac * rec["s"] else "no"))
                out.append(rec)
    if gate:
        raise SystemExit(f"gate: crossing t differs from pairs.csv for {gate[:5]}")
    return out


def main():
    rows = list(csv.DictReader((SRC / "pairs.csv").open()))
    assert len(rows) == 1191
    OUT.mkdir(parents=True, exist_ok=True)
    K = part1(rows)
    S = part2(rows)
    with (OUT / "straddle.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(S[0]))
        w.writeheader()
        for x in S:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in x.items()})
    counts = {}
    for x in S:
        for key in (f"{x['image']}|{x['pair_type']}", f"all|{x['pair_type']}", "all|both"):
            c = counts.setdefault(key, dict(rows=0, **{f"{fac:g}": dict(yes=0, no=0, undetermined=0) for fac in FACTORS}))
            c["rows"] += 1
            for fac in FACTORS:
                c[f"{fac:g}"][x[f"straddle_{fac:g}"]] += 1
    res = dict(pairs_csv_sha256=sha(SRC / "pairs.csv"), script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
               kappa=K, straddle_counts=counts, min_half=MIN_HALF, n_rows=len(S),
               n_pairs=len({(x["image"], x["pair_id"]) for x in S}), d_over_s=MG.quant([x["d_over_s"] for x in S]))
    (OUT / "followup4.json").write_text(json.dumps(res, indent=1, default=str))
    nm = lambda v: "–" if v is None else f"{v:.2f}"   # noqa: E731
    L = ["# Metric geometry, follow-up 4 (closing)", "", "## 1. Sharp / soft agreement, shadow pairs, h 8, k 2", "",
         "Three classes per estimate: failed, sharp (σ_b ≤ T), soft (σ_b > T). Unweighted Cohen's κ, (a) against (b). Confusion "
         "rows = (a), columns = (b), order failed / sharp / soft. κ two-class = sharp / soft over pairs where neither failed.", "",
         "| (a) σ_f | T px | n | agreement | κ (3 classes) | confusion (a × b) | n both ok | κ (2 classes) |", "|---|---|---|---|---|---|---|---|"]
    for sf in (1, 2):
        for T in THR:
            k = K[f"sf{sf}|T{T:g}"]
            L.append(f"| {sf} | {T:g} | {k['n']} | {100 * k['agree3']:.0f} % | {nm(k['kappa3'])} | {k['confusion3']} | {k['n2']} | {nm(k['kappa2_clean'])} |")
    L += ["", "## 2. Straddle test, crossing point inside a patch", "",
          f"{res['n_rows']} patch rows ({res['n_pairs']} pairs). The patch splits along the edge through the crossing point; d = "
          f"RMS over channels of the difference of the halves' median log I. Straddle when d > f × s. Undetermined when a half "
          f"has fewer than {MIN_HALF} valid pixels. d / s quartiles: {nm(res['d_over_s']['q25'])} / {nm(res['d_over_s']['q50'])} / "
          f"{nm(res['d_over_s']['q75'])}.", "",
          "| image | type | rows | f 0.3: yes / no / undet. | f 0.5 | f 0.7 |", "|---|---|---|---|---|---|"]
    keys = sorted([k for k in counts if not k.startswith("all|")]) + ["all|i", "all|m", "all|both"]
    for key in keys:
        if key not in counts:
            continue
        c = counts[key]
        img, t = key.split("|")
        L.append(f"| {img} | {t} | {c['rows']} | " + " | ".join(f"{c[f'{fac:g}']['yes']} / {c[f'{fac:g}']['no']} / {c[f'{fac:g}']['undetermined']}"
                                                         for fac in FACTORS) + " |")
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
