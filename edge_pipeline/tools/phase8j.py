#!/usr/bin/env python3
"""Phase 8j (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8j (parallel)". Outputs under
outputs/phase8j/.

    edge_pipeline/run_cpu.sh tools/phase8j.py band   [--workers 24]   # Part 3: per-node adaptive radius cache (label-free)
    edge_pipeline/run_cpu.sh tools/phase8j.py check7g                 # Part 3: w vs 7g's adaptive-band bundles (when they exist)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8j"
BAND = OUT / "band"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8j"
SIGMAS = (2, 4, 8, 16)
CREATED = "2026-11-29T00:00:00"


# ---------------------------------------------------------------- Part 3: the adaptive band (label-free)
def radius_of(sig):
    return float(min(16.0, max(2.0, 1.5 * sig)))


def _band_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    setname, stem = job
    ev, g, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    st = g.src["step"]
    rr, cc = g.rr[st].astype(int), g.cc[st].astype(int)
    L = IM.lum(img)
    s = {k: ev.get(f"step.abs_s{k}")[rr, cc].astype(np.float64) for k in (2, 4, 8)}
    s8 = IM.pixel_s(IM.smooth(L, 8.0), rr, cc, 8.0)
    s[16] = IM.pixel_s(IM.smooth(L, 16.0), rr, cc, 16.0).astype(np.float64)
    check = bool(np.array_equal(s8, ev.get("step.abs_s8")[rr, cc]))
    cid = g.contour_id["step"][st]
    K = len(g.contour_len["step"])
    med = np.zeros((K, 4))
    order = np.argsort(cid, kind="stable")
    bnd = np.searchsorted(cid[order], np.arange(K + 1))
    for k in range(K):
        idx = order[bnd[k]:bnd[k + 1]]
        med[k] = [np.median(s[sg][idx]) for sg in SIGMAS]
    sig_star = np.array(SIGMAS)[np.argmax(med, 1)]                # ties: the smaller σ (first maximum)
    r_c = np.array([radius_of(x) for x in sig_star], np.float32)
    node_r = np.zeros(g.n, np.float32)
    node_r[st] = r_c[cid]
    BAND.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BAND / f"{stem}.npz", node_radius=node_r, sigma_star=sig_star.astype(np.int16), median_s=med.astype(np.float32))
    return dict(stem=stem, s8_check=check, n_contours=int(K), sigma_star_counts={int(v): int((sig_star == v).sum()) for v in SIGMAS},
                node_radius_counts={f"{v:g}": int((node_r[st] == v).sum()) for v in np.unique(node_r[st])}, sha=file_sha256(BAND / f"{stem}.npz"))


def cmd_band(a):
    res = pool(_band_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    man = dict(definition="r_node = min(16, max(2, 1.5 σ*)), σ* = argmax over σ ∈ {2,4,8,16} of the median |s(σ)| over the node's step contour; cut-off r_node + 2",
               npz_sha256={r["stem"]: r["sha"] for r in sorted(res, key=lambda r: r["stem"])})
    (BAND / "manifest.json").write_text(json.dumps(man, indent=1))
    S = dict(n=len(res), s8_check=int(sum(r["s8_check"] for r in res)), manifest_sha256=file_sha256(BAND / "manifest.json"),
             sigma_star_contours={str(v): int(sum(r["sigma_star_counts"][v] for r in res)) for v in SIGMAS},
             node_radius_pixels={k: int(sum(r["node_radius_counts"].get(k, 0) for r in res)) for k in sorted({k for r in res for k in r["node_radius_counts"]}, key=float)})
    (OUT / "band.json").write_text(json.dumps(dict(summary=S, per_image=res), indent=1))
    print(json.dumps(S, indent=1))
    if S["s8_check"] != len(res):
        raise SystemExit("the recomputed s(8) differs from the exported one")


# ---------------------------------------------------------------- configs
def make_config(name, header, band=True, resolvers=(), policy_lines=(), replace=None):
    """illum_only_regions_v1 + the adaptive band (+ resolvers before the reserved slots, + policy lines after r_sub)."""
    from edge_pipeline import config as CF
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    out = [f"# {name}: {header} Not adopted."]
    for ln in src[k:]:
        st = ln.strip()
        if st.startswith("name:") and not ln.startswith(" "):
            ln = f"name: {name}"
        for old, new in (replace or {}).items():
            if st.startswith(old) and ln.startswith("  " + old):
                ln = "  " + new
        if ln.startswith("# reserved slots"):
            out += list(resolvers)
        out.append(ln)
        if st.startswith("r_sub:") and ln.startswith("  r_sub"):
            if band:
                out += ["  band: adaptive                          # Phase 8j: adaptive relaxation band",
                        f"  band_cache_sha256: \"{file_sha256(BAND / 'manifest.json')}\""]
            out += ["  " + x for x in policy_lines]
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    (CFG_DIR / f"{name}.yaml").write_text("\n".join(out) + "\n")
    cfg = CF.load(CFG_DIR / f"{name}.yaml")
    return CF.config_hash(cfg)


ADAPT = "illum_only_regions_v1_adaptive"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("band")
    p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(band=cmd_band)[a.cmd](a)


if __name__ == "__main__":
    main()
