#!/usr/bin/env python3
"""Phase 8n (parallel; CPU only; val image taiwei_cui_084): per-pair diagnostic of its shadow (kind i) pairs.
Definitions: METRICS.md "Phase 8n (parallel)", section 3. Outputs under outputs/phase8n/diag084/.

    edge_pipeline/run_cpu.sh tools/phase8n_084.py grade   # grader step: main training/metrics code only (read-only)
    edge_pipeline/run_cpu.sh tools/phase8n_084.py diag    # pieces, regions, marks, rail; table, summary and crops

The two steps run in separate processes so the main checkout's training modules and this worktree's edge_pipeline
package never share an interpreter.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EDGE = HERE.parents[1]
MAIN = EDGE.parents[1] / "codebase"
OUT = EDGE / "outputs" / "phase8n" / "diag084"
STEM = "taiwei_cui_084"
TS, T0 = 0.30, 0.10
GROUPS = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
OWNER_COUNTS = {"upper rail line": 51, "lower rail band": 33, "wall cast shadow": 6, "steps": 7}
RAIL = {"upper": dict(x=[0, 70, 530, 950, 1023], top=[-10, 0, 62, 126, 137], bot=[5, 15, 85, 146, 157]),
        "lower": dict(x=[0, 70, 530, 950, 1023], top=[161, 163, 181, 192, 194], bot=[200, 200, 205, 205, 205])}
BANDS = {"upper": (0, 185), "lower": (150, 240)}


def group_of(mx, my):
    if my < 0.129 * mx + 55:
        return GROUPS[0]
    if my < 230:
        return GROUPS[1]
    if mx >= 700 and my < 360:
        return GROUPS[2]
    return GROUPS[3]


def rail_mask(shape):
    H, W = shape
    yy = np.arange(H)[:, None]
    m = np.zeros(shape, bool)
    for r in RAIL.values():
        x = np.arange(W)
        top, bot = np.interp(x, r["x"], r["top"]), np.interp(x, r["x"], r["bot"])
        m |= (yy >= top[None, :]) & (yy <= bot[None, :])
    return m


# ---------------------------------------------------------------- grade (main checkout's training + metrics code)
def cmd_grade(a):
    import os
    os.chdir(MAIN / "training")
    sys.path.insert(0, str(MAIN / "training"))
    sys.path.insert(0, str(MAIN / "training" / "tools"))
    import phase7l as P7
    import phase7m_part0 as P0
    import report_first_run as RF
    g = P7.grader("val", P0.TAUS, images=[STEM])
    from core import patches as PT  # the metrics package, on sys.path once the grader is built
    P = g.cfg["patch"]
    valid = g.images[STEM]["valid"]
    rows = {}
    for nm, m in (("network", "unet_s14000"), ("optimum", "optimum")):
        rows[nm] = {r["rec"]["id"]: r for r in P0.tidy(g.grade({STEM: P0.log_R(m, STEM, g)})) if r["rec"]["kind"] == "i"}
    num = json.loads((RF.OUT / "numbers.json").read_text())["per_image"][STEM]
    for nm in rows:
        el = [r for r in rows[nm].values() if not r["J"][TS]["exclusions"]]
        got = dict(n=len(el), fail=sum(not r["J"][TS]["pass_wide"] for r in el))
        want = {k: num[nm]["i"][k] for k in ("n", "fail")}
        if got != want:
            raise SystemExit(f"reproduction mismatch {nm}: {got} vs numbers.json {want}")
    pairs = []
    for pid in sorted(rows["network"]):
        r, o = rows["network"][pid], rows["optimum"][pid]
        q = r["rec"]
        ends = {}
        for e, (x, y, rad) in (("A", (q["ax"], q["ay"], q["ar"])), ("B", (q["bx"], q["by"], q["br"]))):
            rr, cc, _, _ = PT.patch_index(valid, x, y, rad, P)
            ends[e] = dict(x=float(x), y=float(y), r=int(rad), rows=rr.tolist(), cols=cc.tolist())
        J = lambda row, t: dict(excluded=list(row["J"][t]["exclusions"]), pass_wide=bool(row["J"][t]["pass_wide"]))
        pairs.append(dict(id=pid, lit_end=q.get("lit_end"), textured=q.get("textured"), ends=ends,
                          network=dict(E=float(q["E"]), **{f"{t:.2f}": J(r, t) for t in (T0, TS)}),
                          optimum=dict(E=float(o["rec"]["E"]), **{f"{t:.2f}": J(o, t) for t in (T0, TS)})))
    lI = g.log_I[STEM].astype(np.float64)
    X = np.exp(lI)
    Y = np.clip(X / np.percentile(X, 99), 0, 1)
    U = np.clip(np.rint(RF.srgb(Y) * 255), 0, 255).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "grader_display.npz", rgb=U)
    (OUT / "grader_pairs.json").write_text(json.dumps(dict(stem=STEM, shape=list(lI.shape[:2]), repro_checked=True, pairs=pairs),
                                                      default=float))
    print(f"{len(pairs)} shadow pairs; reproduction checked against numbers.json", flush=True)


# ---------------------------------------------------------------- diag (this worktree's edge_pipeline)
def cmd_diag(a):
    import cv2
    from scipy import ndimage as ndi
    sys.path.insert(0, str(EDGE))
    sys.path.insert(0, str(HERE.parent))
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import cues as CU
    from edge_pipeline.hashing import file_sha256
    from edge_pipeline.provenance import LOCK
    import phase8k as P8K
    D = json.loads((OUT / "grader_pairs.json").read_text())
    U = np.load(OUT / "grader_display.npz")["rgb"]
    setname = next(X["set"] for X in json.loads((P8K.OUT / "records.json").read_text()) if X["stem"] == STEM)
    b = BR.read_bundle(P8K.V1, STEM, expect_env_hash=file_sha256(LOCK))
    units, s2 = b["region"]["s1_units"], b["region"]["s2"]
    ev, _, _ = AD.load(setname, STEM)
    lab, _ = CU.contours(ev.get("step.raw").astype(bool))
    if units.shape != tuple(D["shape"]) or lab.shape != units.shape:
        raise SystemExit("resolution mismatch between grader and bundle")
    M = json.loads((P8K.MARKS / "manifest.json").read_text())
    mp = P8K.MARKS / f"{STEM}.npz"
    if file_sha256(mp) != M["npz_sha256"][STEM]:
        raise SystemExit("marks file differs from its manifest")
    with np.load(mp) as z:
        marked = {lv: np.isin(lab, z["ids"][z[f"marks_{lv}"].astype(bool)]) & (lab > 0) for lv in ("0.01", "0.05")}
    k3 = np.ones((3, 3), bool)
    near = {lv: ndi.binary_dilation(m, k3) for lv, m in marked.items()}
    rail = rail_mask(units.shape)
    near_rail = ndi.binary_dilation(rail, k3)
    dist_rail = ndi.distance_transform_edt(~rail)
    s2max = ndi.maximum_filter(s2, size=3)
    s2min = ndi.minimum_filter(s2, size=3)
    rows = []
    for n, p in enumerate(D["pairs"], 1):
        E = p["ends"]
        mx, my = (E["A"]["x"] + E["B"]["x"]) / 2, (E["A"]["y"] + E["B"]["y"]) / 2
        r = dict(row=n, pair_id=p["id"], group=group_of(mx, my), mid_x=round(mx, 1), mid_y=round(my, 1), lit_end=p["lit_end"])
        touch = dict(m01=False, m05=False, s2b=False, rail=False)
        dmin = np.inf
        for e in ("A", "B"):
            rr, cc = np.asarray(E[e]["rows"], int), np.asarray(E[e]["cols"], int)
            cy, cx = int(round(E[e]["y"])), int(round(E[e]["x"]))
            r[f"{e}_piece"] = int(units[cy, cx])
            r[f"{e}_region"] = int(s2[cy, cx])
            r[f"{e}_n_pieces"] = int(len(np.unique(units[rr, cc])))
            r[f"{e}_n_regions"] = int(len(np.unique(s2[rr, cc])))
            touch["m01"] |= bool(near["0.01"][rr, cc].any())
            touch["m05"] |= bool(near["0.05"][rr, cc].any())
            touch["s2b"] |= bool((s2max[rr, cc] != s2min[rr, cc]).any())
            touch["rail"] |= bool(near_rail[rr, cc].any())
            dmin = min(dmin, float(dist_rail[rr, cc].min()))
        r["same_region"] = r["A_region"] == r["B_region"]
        r["touch_material_1pct"], r["touch_material_5pct"] = touch["m01"], touch["m05"]
        r["touch_region_boundary"], r["touch_rail"] = touch["s2b"], touch["rail"]
        r["rail_distance_px"] = round(dmin, 1)
        for nm in ("network", "optimum"):
            r[f"E_{nm}"] = round(p[nm]["E"], 4)
            for t in ("0.30", "0.10"):
                J = p[nm][t]
                r[f"{nm}_{t}"] = ("excluded:" + "+".join(J["excluded"])) if J["excluded"] else ("pass" if J["pass_wide"] else "fail")
        rows.append(r)
    with open(OUT / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = summarise(rows)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / "summary.md").write_text(summary_md(summ, rows))
    crops(U, D["pairs"], rows)
    print((OUT / "summary.md").read_text())


def summarise(rows):
    out = {}
    for gname in GROUPS + ("all",):
        R = [r for r in rows if gname == "all" or r["group"] == gname]
        s = dict(n=len(R), owner_count=OWNER_COUNTS.get(gname, sum(OWNER_COUNTS.values())),
                 same_region=sum(r["same_region"] for r in R),
                 touch_material_1pct=sum(r["touch_material_1pct"] for r in R), touch_material_5pct=sum(r["touch_material_5pct"] for r in R),
                 touch_region_boundary=sum(r["touch_region_boundary"] for r in R), touch_rail=sum(r["touch_rail"] for r in R))
        for nm in ("network", "optimum"):
            for t in ("0.30", "0.10"):
                v = [r[f"{nm}_{t}"] for r in R]
                s[f"{nm}_{t}"] = dict(eligible=sum(x in ("pass", "fail") for x in v), fail=sum(x == "fail" for x in v),
                                      excluded=sum(x.startswith("excluded") for x in v))
            E = [r[f"E_{nm}"] for r in R]
            s[f"E_{nm}_median"] = float(np.median(E)) if E else None
        out[gname] = s
    return out


def summary_md(S, rows):
    L = [f"# {STEM}: shadow-pair diagnostic (Phase 8n)", "",
         "Definitions: METRICS.md \"Phase 8n (parallel)\", section 3. Per-pair rows: pairs.csv. Fail counts are over pairs eligible at",
         "that τ (excluded pairs are counted apart). E is the grader's error (natural-log units; median over all pairs of the group).", "",
         "| Group | Pairs (owner's count) | Same merged region | Touch material 1% / 5% | Touch region boundary | Touch rail | "
         "Network fail τ* | Optimum fail τ* | Network fail 0.10 | Optimum fail 0.10 | Median E network / optimum |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['fail']}/{d['eligible']}" + (f" (+{d['excluded']} excl.)" if d["excluded"] else "")
    for gname in GROUPS + ("all",):
        s = S[gname]
        L.append(f"| {gname} | {s['n']} ({s['owner_count']}) | {s['same_region']} | {s['touch_material_1pct']} / {s['touch_material_5pct']} | "
                 f"{s['touch_region_boundary']} | {s['touch_rail']} | {f(s['network_0.30'])} | {f(s['optimum_0.30'])} | "
                 f"{f(s['network_0.10'])} | {f(s['optimum_0.10'])} | {s['E_network_median']:.3f} / {s['E_optimum_median']:.3f} |")
    L += ["", "Crops (native resolution, pairs in neutral yellow with their row number, pass/fail not drawn): "
          "crop_upper.png, crop_lower.png; 3× enlargements crop_<band>_x3_<part>.png."]
    return "\n".join(L) + "\n"


def crops(U, pairs, rows):
    import cv2
    BGR = np.ascontiguousarray(U[..., ::-1])
    by_band = {"upper": "upper rail line", "lower": "lower rail band"}
    for band, (y0, y1) in BANDS.items():
        C = BGR[y0:y1].copy()
        X3 = cv2.resize(C, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        sel = [(p, r) for p, r in zip(pairs, rows) if r["group"] == by_band[band]]
        for p, r in sel:
            A, B = p["ends"]["A"], p["ends"]["B"]
            for img, s in ((C, 1), (X3, 3)):
                pa = (int(round(A["x"] * s)), int(round((A["y"] - y0) * s)))
                pb = (int(round(B["x"] * s)), int(round((B["y"] - y0) * s)))
                cv2.line(img, pa, pb, (0, 230, 255), 1)
                for e, pt in (("A", pa), ("B", pb)):
                    cv2.circle(img, pt, max(1, int(p["ends"][e]["r"] * s)), (0, 230, 255), 1)
            lx, ly = int(round(max(A["x"], B["x"]) * 3)) + 4, int(round((max(A["y"], B["y"]) - y0) * 3)) + 14
            cv2.putText(X3, str(r["row"]), (lx, min(ly, X3.shape[0] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"crop_{band}.png"), C)
        W = X3.shape[1]
        for i in range(3):
            cv2.imwrite(str(OUT / f"crop_{band}_x3_{i + 1}.png"), X3[:, i * W // 3:(i + 1) * W // 3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("grade", "diag"))
    a = ap.parse_args()
    dict(grade=cmd_grade, diag=cmd_diag)[a.cmd](a)


if __name__ == "__main__":
    main()
