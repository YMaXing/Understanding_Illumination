#!/usr/bin/env python3
"""SAM object regions (METRICS.md "SAM object regions"): CONFIGURATION, NOT ORACLE. Step 0 (no solve): the re-dump
gate, the object partition at the two floors, overlays with the grader pairs, labelled-contour coverage, the shadow-split
count, and the registered gate.

    edge_pipeline/run.sh tools/sam_regions.py step0
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

HEADER = "CONFIGURATION, NOT ORACLE: a method candidate on configuration 3; grader pairs and labels only evaluate and gate it."
OUT = SRC.OUT / "sam_regions"
DUMP = OUT / "dump"
CACHED = SRC.CODEBASE.parent / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8j" / "sam_bplus" / "masks"
LABELS = SRC.ROOT / "data" / "labels" / "contours_8j_labels_yueren_2026-11-30.csv"
CLUT = SRC.CODEBASE.parent / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8o" / "labelled_scores.csv"
ROWS = SRC.CODEBASE / "training" / "outputs" / "oracle_headroom" / "rows" / "frozen.json"
SMOKE = ("baskar_akilan_047", "acharya_mrudula_076", "taiwei_cui_097")
FLOORS = (0.005, 0.001)


def load_dump(stem):
    with np.load(DUMP / f"{stem}.npz") as z:
        return {k: z[k] for k in z.files}


def partition(D, floor):
    """Each pixel -> the smallest kept mask containing it with area >= floor·H·W (masks in painting order, largest first)."""
    H, W = D["label"].shape
    lab = np.zeros((H, W), np.int32)
    keep = np.flatnonzero(D["areas"] >= floor * H * W)
    for k, j in enumerate(keep):                            # largest first; smaller masks paint over larger ones
        mk = np.unpackbits(D["masks"][j])[:H * W].reshape(H, W).astype(bool)
        lab[mk] = j + 1
    return lab, int(len(keep))


def boundary(lab):
    B = np.zeros(lab.shape, bool)
    dv = lab[1:, :] != lab[:-1, :]
    dh = lab[:, 1:] != lab[:, :-1]
    B[1:, :] |= dv
    B[:-1, :] |= dv
    B[:, 1:] |= dh
    B[:, :-1] |= dh
    return B


def contours_table():
    cl = {}
    with open(CLUT, newline="") as f:
        for r in csv.DictReader(f):
            cl[(r["stem"], int(r["cid"]))] = r["cluttered_primary"] == "True"
    out = []
    with open(LABELS, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] in ("material", "shadow"):
                k = (r["stem"], int(r["contour_id"]))
                out.append(dict(stem=k[0], cid=k[1], label=r["label"], cluttered=cl[k]))
    return out


def cmd_step0(a):
    import cv2
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    from edge_pipeline.policy import dist_to
    sn = {s: st for st, s in SRC.jobs_42() + SRC.jobs_38()}
    jobs = json.loads((DUMP / "jobs.json").read_text())
    stems = [j["stem"] for j in jobs]
    # gate: the re-dump's label map equals the cached one
    gate = {}
    for s in stems:
        D = load_dump(s)
        with np.load(CACHED / f"{s}.npz") as z:
            c = z["label"]
        gate[s] = bool(D["label"].dtype == c.dtype and D["label"].shape == c.shape and D["label"].tobytes() == c.tobytes())
    gate_ok = all(gate.values())
    stab95 = {s: int((load_dump(s)["stab"] < 0.95).sum()) for s in stems}
    n_masks = {s: int(len(load_dump(s)["areas"])) for s in stems}
    res = dict(header=HEADER, redump_gate=dict(ok=gate_ok, equal=sum(gate.values()), n=len(gate), mismatched=[s for s, v in gate.items() if not v]),
               masks=dict(n_total=sum(n_masks.values()), below_stab_095=sum(stab95.values())))
    if not gate_ok:
        (OUT / "step0.json").write_text(json.dumps(res, indent=1))
        raise SystemExit("re-dump gate failed: stop")
    # (b) coverage on labelled contours
    C = contours_table()
    cover = {}
    for floor in FLOORS:
        rows = []
        for s in sorted({c["stem"] for c in C}):
            D = load_dump(s)
            lab, nk = partition(D, floor)
            near = dist_to(boundary(lab)) <= 2.0
            ev, _, _ = AD.load(sn[s], s)
            cl, _ = CU.contours(ev.get("step.raw"))
            for c in [c for c in C if c["stem"] == s]:
                m = cl == c["cid"]
                rows.append(dict(c, set="the 38" if sn[s] == SRC.FRESH_SET else "the 42", n_px=int(m.sum()), near=int(near[m].sum())))
        T = {}
        for st in ("pooled", "the 42", "the 38"):
            for bn in ("non_clutter", "clutter", "all"):
                for lb in ("material", "shadow"):
                    sel = [r for r in rows if r["label"] == lb and (st == "pooled" or r["set"] == st)
                           and (bn == "all" or r["cluttered"] == (bn == "clutter"))]
                    px = sum(r["n_px"] for r in sel)
                    T[f"{st} | {bn} | {lb}"] = dict(n=len(sel), px=px, coverage=(sum(r["near"] for r in sel) / px) if px else None)
        m_, s_ = T["pooled | non_clutter | material"]["coverage"], T["pooled | non_clutter | shadow"]["coverage"]
        cover[f"{floor}"] = dict(table=T, material_non_clutter=m_, shadow_non_clutter=s_, margin=m_ - s_,
                                 passes=bool(m_ >= 0.50 and s_ <= 0.25))
    passing = [f for f, v in cover.items() if v["passes"]]
    chosen = max(passing, key=lambda f: cover[f]["margin"]) if passing else None
    res.update(coverage={f: {k: v for k, v in d.items() if k != "table"} | dict(table=d["table"]) for f, d in cover.items()},
               gate=dict(passing_floors=passing, chosen_floor=chosen, smoke_runs=chosen is not None))
    # (a) overlays and (c) the shadow-split risk on the 3 images, at both floors
    R = json.loads(ROWS.read_text())["rows"]
    ov = OUT / "overlays"
    ov.mkdir(parents=True, exist_ok=True)
    SRC.ie_path()
    import common as CM_
    split = {}
    for s in SMOKE:
        D = load_dump(s)
        img = CM_.load_rgb(AD.image_inputs(sn[s], s)["image"]).astype(np.float64)
        v = np.percentile(img, 99.5)
        bgr = (np.clip(img / max(v, 1e-9), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
        for floor in FLOORS:
            lab, nk = partition(D, floor)
            rng = np.random.default_rng(0)
            pal = rng.integers(40, 255, (int(lab.max()) + 1, 3)).astype(np.uint8)
            pal[0] = 0
            col = pal[lab]
            o = (0.55 * bgr + 0.45 * col).astype(np.uint8)
            o[boundary(lab)] = (255, 255, 255)
            pairs = [r for r in R if r["image"] == s and r["kind"] in ("m", "i")]
            nd = 0
            for r in pairs:
                A, B = (int(r["ax"]), int(r["ay"])), (int(r["bx"]), int(r["by"]))
                cv2.line(o, A, B, (0, 0, 255) if r["kind"] == "m" else (255, 160, 0), 1)
                if r["kind"] == "i" and lab[A[1], A[0]] != lab[B[1], B[0]]:
                    nd += 1
            cv2.imwrite(str(ov / f"{s}_floor{floor}.png"), np.concatenate([bgr, o], 1))
            split[f"{s} | {floor}"] = dict(shadow_pairs=sum(r["kind"] == "i" for r in pairs), shadow_pairs_split=nd,
                                           material_pairs=sum(r["kind"] == "m" for r in pairs), objects=nk,
                                           px_in_object=float((lab > 0).mean()))
    res["shadow_split_risk"] = split
    (OUT / "step0.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "coverage"} | dict(coverage={f: {k: v for k, v in d.items() if k != "table"} for f, d in res["coverage"].items()}), indent=1, default=float))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["step0"])
    a = ap.parse_args()
    dict(step0=cmd_step0)[a.cmd](a)


if __name__ == "__main__":
    main()
