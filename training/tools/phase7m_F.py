#!/usr/bin/env python3
"""Phase 7m Part F (grader env; METRICS.md "Phase 7m, consolidated"): the flattening reference's material failures,
from saved outputs (Phase 7l Part C's runs). Train + val only.

    taskset -c 0-3 training/grade.sh tools/phase7m_F.py

Failing eligible m pairs at τ*: ends in one region (a false merge) or two (patch-majority end labels on the base bundle's
region ids, which equal the S2 labels in regions v1, checked per image); the Phase 7e failure shape on the reference's
log L (texture-like / step at the boundary / smooth ramp; tools/phase7e_grade.classify_profile). The edge point is Phase
7e's (the first S2 change along the segment) for two-region pairs. For one-region pairs it is the largest
consecutive-sample change of the grader's p_I. Shares as counts and |s(4)|-weighted (w4 from
edge_pipeline/outputs/phase4b/labels.json, by pair id). Writes outputs/phase7m/F/partF.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7e_grade as EG  # noqa: E402
import phase7l as P7  # noqa: E402
import phase7m_L as ML  # noqa: E402

TS = 0.30
X084 = "taiwei_cui_084"
G3 = np.ones(3) / np.sqrt(3)
LABELS = CM.EDGE / "outputs" / "phase4b" / "labels.json"
OUT = CM.OUT / "phase7m" / "F"


def w4_table():
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    return {(r["stem"], f"t={p['t']}"): float(p["w4"]) for r in L["images"] for p in r["v11"]}, CM.sha256(LABELS)


def features(rec, prof, lab, L, end_label):
    H, W = lab.shape
    A = end_label(lab, rec["ay"], rec["ax"], rec["ar"])
    B = end_label(lab, rec["by"], rec["bx"], rec["br"])
    e = np.array([rec["bx"] - rec["ax"], rec["by"] - rec["ay"]], float)
    T = float(np.linalg.norm(e))
    e /= max(T, 1e-12)
    if A > 0 and B > 0 and A != B:
        m = max(int(np.ceil(2 * T)) + 1, 2)
        t = np.linspace(0, 1, m)
        px, py = rec["ax"] + t * (rec["bx"] - rec["ax"]), rec["ay"] + t * (rec["by"] - rec["ay"])
        xs, ys = np.clip(np.rint(px).astype(int), 0, W - 1), np.clip(np.rint(py).astype(int), 0, H - 1)
        ll = lab[ys, xs]
        k = next((i for i in range(1, m) if ll[i] != A and ll[i - 1] == A), None)
        if k is None:
            k = next((i for i in range(1, m) if ll[i] != ll[i - 1]), None)
        if k is None:
            return None
        ex, ey = (px[k - 1] + px[k]) / 2, (py[k - 1] + py[k]) / 2
        src = "s2_change"
    else:
        tt, pI = np.asarray(prof["t"], float), np.asarray(prof["I"], float)
        if len(tt) < 2:
            return None
        dif = np.sqrt(np.mean(np.diff(pI, axis=0) ** 2, axis=1))
        k = int(np.argmax(dif)) + 1
        tm = (tt[k - 1] + tt[k]) / 2
        ex, ey = rec["ax"] + tm * e[0], rec["ay"] + tm * e[1]
        src = "p_I_max_change"
    at = lambda x, y: L[int(np.clip(np.rint(y), 0, H - 1)), int(np.clip(np.rint(x), 0, W - 1))]
    Ds = [at(ex + d * e[0], ey + d * e[1]) - at(ex - d * e[0], ey - d * e[1]) for d in EG.DISTS]
    D = [EG.cn(v) for v in Ds]
    cls, cos = EG.classify_profile(D, Ds[0], Ds[2], rec["nL"])
    return dict(regions="one" if (A == B and A > 0) else ("two" if A > 0 and B > 0 else "unlabelled"), A=int(A), B=int(B),
                shape=cls, cos=cos, D=D, E=rec["nL"], edge_point=src)


def shares(items, w4):
    out = dict(n=len(items))
    ws = [w4.get((f["image"], f["id"])) for f in items]
    have = [(f, w) for f, w in zip(items, ws) if w is not None]
    out["n_without_w4"] = len(items) - len(have)
    W = sum(w for _, w in have)
    for key, vals in (("shape", ("step", "ramp", "texture")), ("regions", ("one", "two", "unlabelled"))):
        out[key] = {v: dict(count=sum(f[key] == v for f in items), share=(sum(f[key] == v for f in items) / len(items)) if items else None,
                            weighted=(sum(w for f, w in have if f[key] == v) / W) if W > 0 else None) for v in vals}
    out["cross"] = {f"{r}/{s}": dict(count=sum(f["regions"] == r and f["shape"] == s for f in items),
                                     weighted=(sum(w for f, w in have if f["regions"] == r and f["shape"] == s) / W) if W > 0 else None)
                    for r in ("one", "two") for s in ("step", "ramp", "texture")}
    return out


def main():
    if str(CM.EDGE) not in sys.path:
        sys.path.insert(0, str(CM.EDGE))
    from edge_pipeline.region_eval import end_label
    w4, w4_sha = w4_table()
    out = dict(tau=TS, run=str(ML.RUN_C), labels=str(LABELS), labels_sha256=w4_sha, by={}, s2_equals_group_ids={})
    allF = {}
    for sp in ("train", "val"):
        g = P7.grader(sp, [TS])
        P, labs, Ls = {}, {}, {}
        for s in g.stems:
            b = ML.read(ML.BASE, s)
            raw = CM.read_bundle("illum_only_regions_v1", s)
            out["s2_equals_group_ids"][s] = bool(np.array_equal(raw["region"]["s2"].astype(np.int64), b["regions"]))
            x = np.load(ML.RUN_C / f"{s}.npz")["x"].astype(np.float64)
            Ls[s] = x[0][..., None] * b["n"].astype(np.float64) + x[1][..., None] * G3
            P[s] = g.log_I[s] - Ls[s]
            labs[s] = b["regions"]
        res = g.grade(P, profiles=True)
        F = []
        for p in res["pairs"]:
            rec = p["rec"]
            if rec["used_in_loss"] or rec["kind"] != "m":
                continue
            J = P7.J(p, TS)
            if J["exclusions"] or J["pass_wide"]:
                continue
            f = features(rec, p["prof"], labs[rec["image"]], Ls[rec["image"]], end_label)
            if f is None:
                f = dict(regions="unlabelled", shape="none", edge_point=None)
            F.append(dict(image=rec["image"], id=rec["id"], **f))
        allF[sp] = F
        out["by"][sp] = shares(F, w4)
        if sp == "val":
            out["by"]["val_no084"] = shares([f for f in F if f["image"] != X084], w4)
        del g
    OUT.mkdir(parents=True, exist_ok=True)
    out["pairs"] = allF
    (OUT / "partF.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("pairs", "s2_equals_group_ids")}, indent=1, default=float))
    print("s2 == group ids on all images:", all(out["s2_equals_group_ids"].values()), flush=True)


if __name__ == "__main__":
    main()
