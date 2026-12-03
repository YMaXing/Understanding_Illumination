#!/usr/bin/env python3
"""Severe material failures under the logit-gated veto (METRICS.md, same title): ANALYSIS of existing train solves
(grader pairs used to select and describe). No solve.

    taskset -c 0-3 training/grade.sh tools/severe_lg_report.py ctx      # regrade t_J: endpoint ℓI medians (gated)
    taskset -c 0-3 training/grade.sh tools/severe_lg_report.py report   # tables -> severe_lg/report.json
    taskset -c 0-3 training/grade.sh tools/severe_lg_report.py sheet    # contact sheets -> severe_lg/sheets/*.png

Reads edge_pipeline/outputs/sam_regions/severe_lg/pairs.json (tools/severe_lg.py classify).
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

HEADER = "ANALYSIS of existing train solves (grader pairs used to select and describe)."
OUT = CM.OUT / "oracle_headroom" / "severe_lg"
ROWS = CM.OUT / "oracle_headroom" / "rows"
RUNS = CM.OUT / "oracle_headroom" / "runs" / "lg_tJ"
SAMO = CM.EDGE / "outputs" / "sam_regions"
BUN = SAMO / "bundles" / "lg_tJ"
PAIRS = SAMO / "severe_lg" / "pairs.json"
TAUS = [0.10, 0.30]
G3 = np.ones(3) / np.sqrt(3)
REASONS = ("s1_internal", "no_sam_separation", "gated_through", "separated_but_leaking", "other")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def predictions(g):
    import phase7m_L as ML
    P = {}
    for s in g.stems:
        x = np.load(RUNS / f"{s}.npz")["x"].astype(np.float64)
        n = ML.read(BUN, s)["n"].astype(np.float64)
        P[s] = g.log_I[s] - (x[0][..., None] * n + x[1][..., None] * G3)
    return P


def cmd_ctx(a):
    import phase7l as P7
    R = json.loads((ROWS / "lg_tJ_60.json").read_text())
    ref = {r["id"]: r for r in R["rows"]}
    g = P7.grader("train", TAUS, images=R["stems"])
    res = g.grade(predictions(g))
    out, dmax, mism, seen = {}, 0.0, 0, 0
    for p in res["pairs"]:
        r = p["rec"]
        if r["used_in_loss"]:
            continue
        q = ref[r["id"]]
        seen += 1
        J = P7.J(p, 0.30)
        fl = (not J["exclusions"], bool(not J["exclusions"] and not J["pass_wide"]))
        dmax = max(dmax, *(abs(r[k] - q[k]) for k in ("nI", "nL", "nR")))
        mism += fl != (q["elig_0.30"], q["fail_0.30"])
        out[r["id"]] = dict(PA_I=r["PA_I"], PB_I=r["PB_I"])
    gate = dict(pairs=seen, rows=len(ref), max_abs_norm_diff=dmax, flag_mismatches=mism,
                pass_=bool(seen == len(ref) and dmax == 0.0 and mism == 0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ctx.json").write_text(json.dumps(dict(header=HEADER, gate=gate, pairs=out)))
    print("gate", gate, "sha256", sha(OUT / "ctx.json"))
    if not gate["pass_"]:
        raise SystemExit("regrade gate failed")


def load():
    X = json.loads(PAIRS.read_text())
    C = json.loads((OUT / "ctx.json").read_text())
    if not C["gate"]["pass_"]:
        raise SystemExit("ctx gate failed")
    for p in X["pairs"]:
        c = C["pairs"][p["id"]]
        p["dark_logI"] = float(min(np.mean(c["PA_I"]), np.mean(c["PB_I"])))
    return X


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def summary(P):
    n = len(P)
    tab = {}
    for c in REASONS:
        Q = [p for p in P if p["reason"] == c]
        k = len(Q)
        tab[c] = dict(n=k, share=k / n if n else None,
                      lightness_share=(sum(p["lightness"] for p in Q) / k) if k else None,
                      unclassified=sum(p["cls"] not in ("lightness", "chromatic") for p in Q),
                      median_nI=med([p["nI"] for p in Q]), median_leak=med([p["leak"] for p in Q]),
                      median_dark_logI=med([p["dark_logI"] for p in Q]), median_depth_step=med([p["depth_step"] for p in Q]),
                      share_depth_step_ge_0_1=(sum((p["depth_step"] or 0) >= 0.1 for p in Q) / k) if k else None,
                      clutter_bins=dict(Counter(p["clutter_bin"] for p in Q)),
                      glossy_share=(sum(p["glossy"] for p in Q) / k) if k else None,
                      full_leak=sum(p["bin"] == "full_leak" for p in Q), median_length_px=med([p["length_px"] for p in Q]),
                      images=len({p["image"] for p in Q}))
    nss = [p for p in P if p["reason"] == "no_sam_separation"]
    tab["no_sam_separation"]["detail"] = dict(
        a_unit_has_no_object=sum(p["obj_unit_a"] == 0 or p["obj_unit_b"] == 0 for p in nss),
        same_object=sum(p["obj_unit_a"] == p["obj_unit_b"] != 0 for p in nss),
        subfloor_mask_separates=sum(p["subfloor_masks"] > 0 for p in nss),
        endpoint_pixels_in_different_objects=sum(p["obj_px_a"] != p["obj_px_b"] for p in nss),
        an_endpoint_pixel_in_no_object=sum(p["obj_px_a"] == 0 or p["obj_px_b"] == 0 for p in nss),
        same_final_region=sum(p["same_final_region"] for p in nss))
    gt = [p for p in P if p["reason"] == "gated_through"]
    tab["gated_through"]["detail"] = dict(median_join_logit=med([p["join"]["mean_logit"] for p in gt]))
    return dict(n=n, lightness_share=(sum(p["lightness"] for p in P) / n) if n else None, reasons=tab)


def cmd_report(a):
    X = load()
    S = [p for p in X["pairs"] if p["severe"]]
    snap = json.loads((ROWS / "snapshot_60_sev.json").read_text())["rows"]
    c3 = [r for r in snap if r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"]]
    c3_sev = [r for r in c3 if min(r["nL"] / r["nI"], 1) >= 0.5]
    per = Counter(p["image"] for p in S)
    ranked = per.most_common()
    out = dict(header=HEADER, gates_classify=X["gates"], t_J=X["t_J"],
               counts=dict(t_J=dict(failing=len(X["pairs"]), severe=len(S)), configuration_3=dict(failing=len(c3), severe=len(c3_sev))),
               all_60=summary(S), the_42=summary([p for p in S if p["set"] == "the 42"]), the_38=summary([p for p in S if p["set"] == "the 38"]),
               non_severe_failing=summary([p for p in X["pairs"] if not p["severe"]]),
               concentration=dict(images_with_severe=len(per), per_image=ranked,
                                  top5_share=sum(c for _, c in ranked[:5]) / len(S), top10_share=sum(c for _, c in ranked[:10]) / len(S),
                                  top5=ranked[:5], top10=ranked[:10]),
               other_pairs=[p for p in S if p["reason"] == "other"])
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("counts", "concentration")}, default=float)[:3000])
    for nm in ("all_60", "the_42", "the_38"):
        print("==", nm, out[nm]["n"], "light", round(out[nm]["lightness_share"], 3))
        for c, v in out[nm]["reasons"].items():
            print(f"  {c:22s} n={v['n']:4d} share={v['share'] or 0:.3f} light={v['lightness_share'] or 0:.2f} nI={v['median_nI']} dark={v['median_dark_logI']} "
                  f"depth={v['median_depth_step']} clut={v['clutter_bins']} glossy={v['glossy_share']} full={v['full_leak']} imgs={v['images']} {v.get('detail', '')}")
    print("sha256", sha(OUT / "report.json"))


def bnd(lab):
    B = np.zeros(lab.shape, bool)
    dv = lab[1:, :] != lab[:-1, :]
    dh = lab[:, 1:] != lab[:, :-1]
    B[1:, :] |= dv
    B[:, 1:] |= dh
    return B


def cmd_sheet(a):
    import cv2
    import phase7l as P7
    X = load()
    S = [p for p in X["pairs"] if p["severe"]]
    pick = {}
    for c in REASONS:
        Q = sorted([p for p in S if p["reason"] == c], key=lambda p: (-p["leak"], -p["nI"], p["id"]))
        sel, per = [], Counter()
        for p in Q:
            if per[p["image"]] < 2:
                sel.append(p)
                per[p["image"]] += 1
            if len(sel) == 6:
                break
        pick[c] = sel
    stems = sorted({p["image"] for v in pick.values() for p in v})
    g = P7.grader("train", TAUS, images=stems)
    lR = predictions(g)
    Z = 256
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    files = {}
    for c, sel in pick.items():
        if not sel:
            continue
        rows = []
        for p in sel:
            s = p["image"]
            lI = g.log_I[s]
            ims = dict(original=lI, R=lR[s], L=lI - lR[s])
            with np.load(BUN / f"{s}.npz") as z:
                units, gid = z["region/s1_units"], z["group_ids"]
            obj = np.load(SAMO / "partition" / f"{s}.npz")["label"]
            H, W = units.shape
            if lI.shape[:2] != (H, W):
                raise SystemExit(f"{s}: shape mismatch")
            L = float(np.hypot(p["bx"] - p["ax"], p["by"] - p["ay"]))
            side = int(min(max(64, round(4 * L)), H, W))
            cy, cx = (p["ay"] + p["by"]) / 2, (p["ax"] + p["bx"]) / 2
            y0 = int(np.clip(round(cy - side / 2), 0, H - side))
            x0 = int(np.clip(round(cx - side / 2), 0, W - side))
            sl = (slice(y0, y0 + side), slice(x0, x0 + side))
            up = lambda m: cv2.resize(m.astype(np.int32).astype(np.float32), (Z, Z), interpolation=cv2.INTER_NEAREST).astype(np.int64)
            bu, bo, bg = bnd(up(units[sl])), bnd(up(obj[sl])), bnd(up(gid[sl]))
            k = Z / side
            A = (int((p["ax"] - x0 + 0.5) * k), int((p["ay"] - y0 + 0.5) * k))
            B = (int((p["bx"] - x0 + 0.5) * k), int((p["by"] - y0 + 0.5) * k))
            panels = []
            for nm, l in ims.items():
                v = np.exp(l)
                v = np.where(np.isfinite(v), v, 0.0)
                q = float(np.percentile(v, 99.5)) or 1.0
                d = (np.clip(v[sl] / q, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
                d = cv2.resize(d, (Z, Z), interpolation=cv2.INTER_NEAREST)[..., ::-1].copy()
                d[bu] = (d[bu] * 0.4 + 0.6 * 150).astype(np.uint8)
                d[bo] = (255, 255, 0)
                d[bg] = (0, 255, 255)
                cv2.line(d, A, B, (255, 255, 255), 1)
                cv2.circle(d, A, 3, (0, 0, 255), -1)
                cv2.circle(d, B, 3, (0, 255, 0), -1)
                panels.append(d)
            gap = np.full((Z, 4, 3), 32, np.uint8)
            body = np.concatenate([panels[0], gap, panels[1], gap, panels[2]], 1)
            head = np.full((34, body.shape[1], 3), 24, np.uint8)
            cv2.putText(head, f"{s}  {p['id']}  leak {p['leak']:.2f}  nI {p['nI']:.2f}  {p['cls']}  {p['set']}", (4, 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(head, f"crop {side}px at ({x0},{y0})  depth step {p['depth_step']:.2f}  clutter {p['clutter_bin']}  glossy {p['glossy']}"
                        + (f"  join logit {p['join']['mean_logit']:.2f}" if p.get("join") and p["join"].get("mean_logit") is not None and c == "gated_through" else "")
                        + (f"  subfloor masks {p['subfloor_masks']}" if c == "no_sam_separation" else ""),
                        (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            rows += [head, body, np.full((6, body.shape[1], 3), 0, np.uint8)]
        top = np.full((56, rows[0].shape[1], 3), 0, np.uint8)
        cv2.putText(top, f"{c}  (t_J = {X['t_J']:.3f})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(top, HEADER, (4, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(top, "original | R | L   grey: S1 units  cyan: SAM partition  yellow: final regions  A red, B green",
                    (4, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
        img = np.concatenate([top] + rows, 0)
        f = OUT / "sheets" / f"{c}.png"
        cv2.imwrite(str(f), img)
        files[c] = dict(path=str(f), sha256=sha(f), crops=[dict(id=p["id"], image=p["image"]) for p in sel])
        print(c, len(sel), f)
    (OUT / "sheets" / "sheets.json").write_text(json.dumps(dict(header=HEADER, sheets=files), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ctx", "report", "sheet"))
    a = ap.parse_args()
    {"ctx": cmd_ctx, "report": cmd_report, "sheet": cmd_sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
