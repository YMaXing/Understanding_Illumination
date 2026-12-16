"""Follow-up to metric_geometry.py (read-only, arm-blind, val only; information only):

    cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

(1) Edge grouping again with g in {10, 20, 40, 80, 160} px (same Canny, snap and chaining as metric_geometry.py).
    Gate: the g 10 / 20 / 40 edge ids equal pairs.csv's for every pair, scope and sigma. Reports whether the share of
    pairs on the top 10 % of edges levels off, with and without taiwei_cui_084.
(2) The material (m) pairs with s <= 0.30, with the crossing-point flags and a thin-line call on the h 8, k 2
    log-luminance profile (profiles.npz): plateaus pL = median p over x in [-8, -4], pR over [4, 8]; excursion =
    how far p over |x| <= 3 goes beyond [min(pL, pR), max(pL, pR)]; thin line if excursion > max(0.5 |pR - pL|, 0.05).

Inputs: the input image and annotations through the evaluator's Grader (as metric_geometry.py), and
review/metric_geometry/{pairs.csv, profiles.npz}. Writes review/metric_geometry/followup/.
"""
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("metric_geometry", HERE / "metric_geometry.py")
MG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MG)                                      # sets up sys.path for phase7l as well
P7 = MG.P7

SRC = MG.OUT
OUT = MG.OUT / "followup"
GAPS = (10, 20, 40, 80, 160)
H, K = 8, 2
X084 = "taiwei_cui_084"


def top10(counts):
    c = np.array(sorted(counts, reverse=True))
    nt = int(math.ceil(0.1 * len(c)))
    return dict(n_pairs=int(c.sum()), n_edges=int(len(c)), max=int(c.max()), top10pct_edges=nt,
                top10pct_share=float(c[:nt].sum() / c.sum()), cut_count=int(c[nt - 1]),
                share_multi=float(c[c > 1].sum() / c.sum()))


def thin_line(p):
    xs = np.arange(-H, H + 1e-9, MG.DX)
    fin = np.isfinite(p)
    pl = np.median(p[fin & (xs <= -H / 2)]) if (fin & (xs <= -H / 2)).any() else np.nan
    pr = np.median(p[fin & (xs >= H / 2)]) if (fin & (xs >= H / 2)).any() else np.nan
    core = p[fin & (np.abs(xs) <= 3)]
    if not (np.isfinite(pl) and np.isfinite(pr) and len(core)):
        return dict(thin_line=None, polarity="", excursion=float("nan"), plateau_step=float("nan"))
    lo, hi = min(pl, pr), max(pl, pr)
    up, dn = float(core.max() - hi), float(lo - core.min())
    exc = max(up, dn, 0.0)
    thin = bool(exc > max(0.5 * abs(pr - pl), 0.05))
    return dict(thin_line=thin, polarity=("dark" if dn >= up else "bright") if thin else "", excursion=exc,
                plateau_step=float(pr - pl))


def main():
    rows = list(csv.DictReader((SRC / "pairs.csv").open()))
    res6 = json.loads(MG.RES6.read_text())
    val = res6["scopes"]["val"]["images"]
    G = P7.grader("val", [0.10], images=val)
    assert G.split == "val" and sorted(G.stems) == sorted(val)
    OUT.mkdir(parents=True, exist_ok=True)
    by_img = {}
    for r in rows:
        by_img.setdefault(r["image"], []).append(r)
    ids = {}                                                       # (pair key, cs, g, scope) -> edge id
    gate_bad, n_checked = [], 0
    for stem in G.stems:
        R = by_img[stem]
        lI, valid = G.log_I[stem], G.images[stem]["valid"]
        mag, J = MG.gradient_fields(lI, MG.SIGMA_G)
        gvalid = ndi.binary_erosion(valid, iterations=int(math.ceil(3 * MG.SIGMA_G)), border_value=0)
        st = {S["pair"]["id"]: S for S in G.images[stem]["statics"] if S["kind"] in MG.TYPES}
        assert [r["pair_id"] for r in R] == [pid for pid in st], stem
        pts = []
        for r in R:
            pr = st[r["pair_id"]]["pair"]
            cr = MG.crossing(mag, J, gvalid, pr["A"], pr["B"])
            pts.append(cr["c"])
            if (abs(cr["t"] - float(r["cross_t"])) > 1e-9 or abs(cr["c"][0] - float(r["cross_x"])) > 5.6e-3
                    or abs(cr["c"][1] - float(r["cross_y"])) > 5.6e-3):  # pairs.csv: %.6g of round(x, 3), <= 0.0055 off
                gate_bad.append(f"crossing {stem} {r['pair_id']}")
        pts = np.array(pts)
        for cs in MG.CANNY_SIGMA:
            edge = MG.canny(lI.mean(-1), valid, cs)
            for scope in ("all",) + MG.TYPES:
                idx = [i for i, r in enumerate(R) if scope == "all" or r["pair_type"] == scope]
                labs, _, _ = MG.group_edges(edge, pts[idx], GAPS)
                for g in GAPS:
                    for j, i in enumerate(idx):
                        eid = f"{stem}#{labs[g][j]}"
                        ids[(stem, R[i]["pair_id"], cs, g, scope)] = eid
                        if g in MG.GAPS:
                            col = f"edge_cs{cs}_g{g}" + ("" if scope == "all" else f"_{scope}only")
                            n_checked += 1
                            if R[i][col] != eid:
                                gate_bad.append(f"edge {stem} {R[i]['pair_id']} {col} {R[i][col]} vs {eid}")
        print(stem, "grouped", flush=True)
    if gate_bad:
        raise SystemExit(f"gate: {len(gate_bad)} differences, first {gate_bad[:5]}")
    # (1) tables
    E = {}
    for cs in MG.CANNY_SIGMA:
        for scope in ("all",) + MG.TYPES:
            for excl in (False, True):
                for g in GAPS:
                    cnt = {}
                    for r in rows:
                        if (scope != "all" and r["pair_type"] != scope) or (excl and r["image"] == X084):
                            continue
                        e = ids[(r["image"], r["pair_id"], cs, g, scope)]
                        cnt[e] = cnt.get(e, 0) + 1
                    E[f"cs{cs}|{scope}|{'without_084' if excl else 'val20'}|g{g}"] = top10(cnt.values())
    with (OUT / "edges_g80_g160.csv").open("w", newline="") as f:
        cols = ["image", "pair_id", "pair_type"] + [f"edge_cs{cs}_g{g}" + ("" if sc == "all" else f"_{sc}only")
                                                     for cs in MG.CANNY_SIGMA for sc in ("all",) + MG.TYPES for g in (80, 160)]
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["image"], r["pair_id"], r["pair_type"]] + [ids.get((r["image"], r["pair_id"], cs, g, sc), "")
                                                                      for cs in MG.CANNY_SIGMA for sc in ("all",) + MG.TYPES for g in (80, 160)])
    # (2) material pairs with s <= 0.30
    z = np.load(SRC / "profiles.npz")
    kidx = {k: i for i, k in enumerate(z["keys"])}
    cn = MG.cell_name(H, K)
    small = []
    for r in rows:
        if r["pair_type"] != "m" or not float(r["s"]) <= MG.STEP_REF:
            continue
        tl = thin_line(z[f"p{kidx[r['image'] + '|' + r['pair_id'] + '|' + cn]}"])
        small.append(dict(image=r["image"], pair_id=r["pair_id"], s=r["s"], s_lum=r["s_lum"], ratio_030_over_s=r["ratio_030_over_s"],
                          length_px=r["length_px"], cross_t=r["cross_t"], cross_x=r["cross_x"], cross_y=r["cross_y"],
                          cross_in_patch=r["cross_in_patch"], pair_flags=r["flags"], flags_h8_k2=r[f"flags_{cn}"],
                          thin_line_h8_k2=tl["thin_line"], thin_polarity=tl["polarity"], excursion_h8_k2=f"{tl['excursion']:.4g}",
                          plateau_step_h8_k2=f"{tl['plateau_step']:.4g}", sb_b_h8_k2=r[f"sb_b_{cn}"],
                          sb_a_sf1_h8_k2=r[f"sb_a_sf1_{cn}"], sb_a_sf2_h8_k2=r[f"sb_a_sf2_{cn}"]))
    with (OUT / "material_s_le_030.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(small[0]))
        w.writeheader()
        w.writerows(small)
    # thin-line rate over all m pairs, for reference
    all_m = [thin_line(z[f"p{kidx[r['image'] + '|' + r['pair_id'] + '|' + cn]}"])["thin_line"] for r in rows if r["pair_type"] == "m"]
    all_i = [thin_line(z[f"p{kidx[r['image'] + '|' + r['pair_id'] + '|' + cn]}"])["thin_line"] for r in rows if r["pair_type"] == "i"]
    S2 = dict(n=len(small), thin_line=sum(bool(x["thin_line_h8_k2"]) for x in small),
              thin_dark=sum(x["thin_polarity"] == "dark" for x in small),
              cross_in_patch=sum(x["cross_in_patch"] == "True" for x in small),
              lum_weak=sum("lum_weak" in x["pair_flags"] for x in small),
              a1_order=sum("a1_order" in x["flags_h8_k2"] for x in small),
              per_image={s: sum(x["image"] == s for x in small) for s in val if any(x["image"] == s for x in small)},
              thin_line_rate_all_m=float(np.mean([bool(x) for x in all_m])), thin_line_rate_all_i=float(np.mean([bool(x) for x in all_i])),
              thin_line_rate_m_s_gt_030=float(np.mean([bool(t) for t, r in zip(all_m, [r for r in rows if r["pair_type"] == "m"])
                                                       if float(r["s"]) > MG.STEP_REF])))
    out = dict(gate=dict(edge_ids_checked=n_checked, crossing_points_checked=len(rows), differences=0), edges=E, material_small_s=S2,
               settings=dict(gaps=GAPS, thin_line="excursion over |x|<=3 beyond the plateau range > max(0.5 |pR - pL|, 0.05); plateaus: median over 4 <= |x| <= 8; h 8, k 2"),
               script=str(Path(__file__).resolve()), script_sha256=MG.sha(__file__),
               inputs={n: MG.sha(SRC / n) for n in ("pairs.csv", "profiles.npz")}, provenance=G.provenance)
    (OUT / "followup.json").write_text(json.dumps(out, indent=1, default=str))
    L = ["# Metric geometry follow-up", "", f"Gate: {n_checked} edge ids (g 10 / 20 / 40) and {len(rows)} crossing points equal pairs.csv.", "",
         "## Share of pairs on the top 10 % of edges by g", "",
         "| σ | scope | images | " + " | ".join(f"g {g}" for g in GAPS) + " |", "|---|---|---|" + "---|" * len(GAPS)]
    for cs in MG.CANNY_SIGMA:
        for scope in ("all",) + MG.TYPES:
            for sc in ("val20", "without_084"):
                L.append(f"| {cs} | {MG.TYPE_NAME[scope]} | {sc} | " + " | ".join(
                    f"{100 * E[f'cs{cs}|{scope}|{sc}|g{g}']['top10pct_share']:.1f} % ({E[f'cs{cs}|{scope}|{sc}|g{g}']['n_edges']} edges, max {E[f'cs{cs}|{scope}|{sc}|g{g}']['max']})"
                    for g in GAPS) + " |")
    L += ["", f"## Material pairs with s ≤ 0.30 ({S2['n']})", "",
          f"Thin line (h 8, k 2 profile): {S2['thin_line']} ({S2['thin_dark']} dark). Crossing inside a patch: {S2['cross_in_patch']}. "
          f"lum_weak: {S2['lum_weak']}. (a) σ_f 1 order failure: {S2['a1_order']}. Thin-line rate for reference: all m "
          f"{100 * S2['thin_line_rate_all_m']:.1f} %, m with s > 0.30 {100 * S2['thin_line_rate_m_s_gt_030']:.1f} %, all i "
          f"{100 * S2['thin_line_rate_all_i']:.1f} %.", "", "Per image: " + ", ".join(f"{k} {v}" for k, v in S2["per_image"].items()) + ".", ""]
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
