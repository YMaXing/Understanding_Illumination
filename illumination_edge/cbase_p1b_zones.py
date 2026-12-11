#!/usr/bin/env python3
"""Continuous base Phase 1b, step 7 prep: the registered edge zones Z(q) = validation.band(q, shape, edge_pos) for every
scored pair of the 80 (edge_pipeline/outputs/phase4b/labels.json, the Phase 4b v1.1 tables with descriptors w4 /
edge_pos), and the label gate: per image the (t, type) set equals the i / b / m pairs of annotations-v1.1.

    illumination_edge/run.sh cbase_p1b_zones.py
Writes outputs/cbase_p1b/zones/<stem>.npz and zones.json.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import common as C
import validation as V

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "edge_pipeline" / "outputs" / "phase4b" / "labels.json"
S6 = C.OUT / "cbase_p1" / "step6"
OUT = C.OUT / "cbase_p1b" / "zones"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = json.loads(LAB.read_text())
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    by = {r["stem"]: r for r in lab["images"]}
    rep = dict(labels=str(LAB), labels_sha256=hashlib.sha256(LAB.read_bytes()).hexdigest(), gate={}, counts={})
    for j in jobs:
        st = j["stem"]
        rec = by[st]
        if rec["set"] != j["set"]:
            raise SystemExit(f"{st}: set {rec['set']} vs {j['set']}")
        ann = json.loads(subprocess.run(["git", "show", f"annotations-v1.1:metrics/annotations/{st}.json"], cwd=C.CODEBASE,
                                        check=True, capture_output=True, text=True).stdout)
        tag = sorted((str(p["id"])[2:], p["type"]) for p in ann["pairs"] if p["type"] in ("i", "b", "m"))
        mine = sorted((str(p["t"]), p["type"]) for p in rec["v11"])
        rep["gate"][st] = tag == mine
        shape = np.load(S6 / "aux" / f"{st}.npz")["w_geom"].shape
        rr, cc, off, meta = [], [], [0], []
        for p in rec["v11"]:
            zr, zc, _, _ = V.band(p["q"], shape, p["edge_pos"])
            rr.append(zr); cc.append(zc); off.append(off[-1] + len(zr))
            meta.append(dict(t=str(p["t"]), type=p["type"], w4=float(p["w4"]), q=p["q"], n_zone=int(len(zr))))
        np.savez_compressed(OUT / f"{st}.npz", rr=np.concatenate(rr).astype(np.int32), cc=np.concatenate(cc).astype(np.int32),
                            off=np.array(off, np.int64), meta=np.array(json.dumps(meta)))
        for p in meta:
            rep["counts"].setdefault(p["type"], 0)
            rep["counts"][p["type"]] += 1
        rep.setdefault("empty_zones", 0)
        rep["empty_zones"] += sum(p["n_zone"] == 0 for p in meta)
    rep["ok"] = all(rep["gate"].values())
    (OUT.parent / "zones.json").write_text(json.dumps(rep, indent=1))
    print("label gate:", sum(rep["gate"].values()), "/", len(jobs), "| counts", rep["counts"], "| empty zones", rep["empty_zones"])
    if not rep["ok"]:
        raise SystemExit("label gate failed")


if __name__ == "__main__":
    main()
