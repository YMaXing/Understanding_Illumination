#!/usr/bin/env python3
"""Phase 7m Part L2 (METRICS.md "Phase 7m, Part L2"): the relaxation floor f and the excluded-strip width b, recomputed
from configuration 3's stored bundle values (no rebuild), with the registered gate. CPU only.

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7m_l2_inputs.py

w at floor f: policy.evaluate on the bundle's stored graph (graph.EdgeGraph.from_arrays) with configuration 3's policy,
weight.w_min = f and a unit w_geom (geometry_term is false). Band at width b: regions.crack_pixels on the stored S2 ids,
then policy.dist_to <= b - 1. Gate (all 80): at f = 0.05 and b = 2 the recomputation equals the stored w and
region/mask/band bitwise; otherwise nothing is written. Writes training/outputs/phase7m/L2/inputs/<stem>.npz (w_f0.02
float32, band_b1 bool) and gate.json.
"""

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EDGE = HERE.parents[1]
sys.path.insert(0, str(EDGE))
from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import policy as PO  # noqa: E402
from edge_pipeline import regions as RE  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.graph import EdgeGraph  # noqa: E402

C3 = EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5"     # the gated byte copies
CONFIG_C3 = EDGE / "configs" / "phase8f" / "C" / "illum_only_regions_v3_soft_b4_g0.5.yaml"
OUT = EDGE.parent / "training" / "outputs" / "phase7m" / "L2" / "inputs"


def w_at(z, pol, f):
    g = EdgeGraph.from_arrays(z)
    p = dataclasses.replace(pol, weight=dataclasses.replace(pol.weight, w_min=f))
    return PO.evaluate(g, np.ones(g.shape, np.float32), p).w


def band_at(z, b):
    B2 = RE.crack_pixels(z["region/s2"])
    return PO.dist_to(B2) <= b - 1 if B2.any() else np.zeros(B2.shape, bool)


def main():
    import cv2
    cv2.setNumThreads(4)
    pol = CF.load(CONFIG_C3).policy
    tab = SRC.split_table()
    stems = sorted(s for s, r in tab.items() if r["split"] in ("train", "val"))
    gate, res = {}, {}
    for s in stems:
        with np.load(C3 / f"{s}.npz") as z:
            z = {k: z[k] for k in z.files}
        w5, b2 = w_at(z, pol, 0.05), band_at(z, 2)
        gate[s] = dict(w_equal=bool(w5.dtype == z["w"].dtype and w5.tobytes() == z["w"].tobytes()),
                       band_equal=bool(b2.tobytes() == z["region/mask/band"].astype(bool).tobytes()))
        res[s] = dict(w_f002=w_at(z, pol, 0.02).astype(np.float32), band_b1=band_at(z, 1))
        print(s, gate[s], flush=True)
    G = dict(n=len(stems), w_equal=sum(v["w_equal"] for v in gate.values()), band_equal=sum(v["band_equal"] for v in gate.values()))
    G["pass"] = G["w_equal"] == G["band_equal"] == len(stems)
    OUT.mkdir(parents=True, exist_ok=True)
    sh = {}
    if G["pass"]:
        for s, v in res.items():
            np.savez_compressed(OUT / f"{s}.npz", w_f0_02=v["w_f002"], band_b1=v["band_b1"])
            sh[s] = hashlib.sha256((OUT / f"{s}.npz").read_bytes()).hexdigest()
            z = np.load(C3 / f"{s}.npz")
            sh[s + ":stats"] = dict(w_changed_px=int((v["w_f002"] != z["w"]).sum()),
                                    band_px_b2=int(z["region/mask/band"].sum()), band_px_b1=int(v["band_b1"].sum()))
    (OUT / "gate.json").write_text(json.dumps(dict(summary=G, per_image=gate, files=sh), indent=1))
    print(json.dumps(G, indent=1))
    if not G["pass"]:
        raise SystemExit("gate failed: nothing written; Part L2's floor / strip configurations stop here")


if __name__ == "__main__":
    main()
