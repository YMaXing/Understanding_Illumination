"""Pair segment bands (amendment 1 / Retinex detector, registered 5507635) and the Sobel-continuous bundle minima.

For each of the 5,991 i / m / b pairs, in continuous_screen pair_meta order: the pixels within 1 px of the A-B segment
(m_confusion.seg_hits, copied verbatim below; annotations-v1.1 via material_trace.qd). Writes
<Project>/report_assets/sources/pair_segments.npz (pair index, row, col) and, from the read-only bundle
pipeline_study/bundles/e_sobel_cont.g_none.r_frozen/<stem>.npz (key w), the per-pair minimum w_min.
Gate: 1 - w_min == 0.95 r within 1e-6 wherever the stored pair-run relaxation r < 0.95.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import subprocess

import numpy as np

import pairs_data as PD
from ra_common import OUT, PROJECT, Part

P = Part("I_seg", "Pair segments and Sobel bundle minima")
X, img, typ, thin, meta = PD.load(P)
BUN = PP.root("pipeline_study") / "bundles" / "e_sobel_cont.g_none.r_frozen"
MAN = PP.root("pipeline_study") / "manifests" / "e_sobel_cont.g_none.r_frozen__all80.json"
man = json.loads(P.src(MAN, "pipeline-study 64170c9 (Stage 0 outputs)").read_text())


def seg_hits(q, mask, tol=1.0):  # verbatim from illumination_edge/m_confusion.py
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    H, W = mask.shape
    r0, r1 = int(max(np.floor(min(ar, br) - tol), 0)), int(min(np.ceil(max(ar, br) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(ac, bc) - tol), 0)), int(min(np.ceil(max(ac, bc) + tol), W - 1))
    rr, cc = np.nonzero(mask[r0:r1 + 1, c0:c1 + 1])
    rr, cc = rr + r0, cc + c0
    dr, dc = br - ar, bc - ac
    L2 = dr * dr + dc * dc
    uu = np.clip(((rr - ar) * dr + (cc - ac) * dc) / L2, 0, 1) if L2 else np.zeros(len(rr))
    ok = np.hypot(rr - ar - uu * dr, cc - ac - uu * dc) <= tol + 1e-9
    return np.stack([rr[ok], cc[ok]], 1)


def qd(p):  # verbatim from illumination_edge/material_trace.py
    return dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])


stems = list(dict.fromkeys(img))
seg_i, seg_r, seg_c = [], [], []
wmin = np.full(len(meta), np.nan)
k = 0
for s in stems:
    txt = subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"annotations-v1.1:metrics/annotations/{s}.json"],
                         check=True, capture_output=True, text=True).stdout
    ann = json.loads(txt)
    pairs = [p for p in ann["pairs"] if p["type"] in ("i", "m", "b")]
    f = BUN / f"{s}.npz"
    P.src(f, "pipeline-study 64170c9", None)
    w = np.load(f)["w"].astype(np.float64)
    ones = np.ones(w.shape, bool)
    for p in pairs:
        assert meta[k]["image"] == s and meta[k]["id"] == p["id"] and meta[k]["type"] == p["type"], (k, s, p["id"])
        px = seg_hits(qd(p), ones)
        seg_i.append(np.full(len(px), k)), seg_r.append(px[:, 0]), seg_c.append(px[:, 1])
        wmin[k] = w[px[:, 0], px[:, 1]].min()
        k += 1
assert k == len(meta)
# bundle files against the manifest (whatever key layout it uses: find each stem's npz SHA-256)
mtxt = json.dumps(man)
bad = [s for s in stems if P.sources[str(BUN / f"{s}.npz")]["sha256"] not in mtxt]
if bad:
    P.mismatches.append(f"bundle npz SHA-256 not found in the manifest for {len(bad)} images: {bad[:3]}")
r = X["cont"]
g = r < 0.95 - 1e-7
dev = np.abs((1 - wmin[g]) - 0.95 * r[g])
gate = dict(n_pairs=int(g.sum()), max_abs_dev=float(dev.max()), passes=bool(dev.max() <= 1e-6))
if not gate["passes"]:
    P.mismatches.append(f"bundle gate fails: max |(1 - w_min) - 0.95 r| = {dev.max():.3g} over {g.sum()} pairs")
np.savez(OUT / "sources" / "pair_segments.npz", i=np.concatenate(seg_i), r=np.concatenate(seg_r), c=np.concatenate(seg_c),
         sobel_bundle_wmin=wmin)
(OUT / "sources" / "pair_segments_gate.json").write_text(json.dumps(dict(gate=gate, bundle_files_in_manifest=not bad), indent=1))
P.notes.append(f"Sobel bundle gate: {gate}")
P.write()
print(gate)
