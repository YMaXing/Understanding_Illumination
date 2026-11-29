#!/usr/bin/env python3
"""Phase 7g Part A: the scale-adaptive band bundles under the PINNED definition (METRICS.md "PINNED DEFINITION: SCALE-ADAPTIVE
RELAXATION BAND" and its item-5 amendment; this supersedes the first build with ρ = 1.5σ*).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7g_bundles.py [--workers 4]

V-a: base outputs/bundles/illum_only_regions_v1 → outputs/phase7g/bundles/illum_only_regions_v1_adaptive
V-b: base ../codebase-prep-8a/.../phase8f/bundles/B/illum_only_regions_v1_scorerelax_fpr0.1 (read-only)
     → outputs/phase7g/bundles/illum_only_regions_v1_scorerelax_fpr0.1_adaptive
Only w and w_illum_term change (adaptive_band.weights: s(2/4/8) from export_fields, s(16) recomputed by
illumination_edge.importance from the image loaded with illumination_edge.common.load_rgb). Gate per image: read back
through bundle_reader with the env.lock hash; every other array byte-identical to the base; policy.evaluate on the base
graph reproduces the base w_illum_term; a second computation is byte-identical; and (V-a) forced σ* = 2 equals the Phase
8i illum_only_regions_v1_band2-4 bundle's w and w_illum_term bit for bit. Writes outputs/phase7g/bundles.json.
"""

import argparse
import dataclasses
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent.parent / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8f" / "bundles" / "B"
VARIANTS = {
    "illum_only_regions_v1_adaptive": ROOT / "outputs" / "bundles" / "illum_only_regions_v1",
    "illum_only_regions_v1_scorerelax_fpr0.1_adaptive": PREP / "illum_only_regions_v1_scorerelax_fpr0.1",
}
PREP8I = ROOT.parent.parent / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4"
OUT = ROOT / "outputs" / "phase7g"
CFG = ROOT / "configs" / "illum_only_regions_v1.yaml"


def stems():
    """(stem, edge_pipeline set name) for the 80 train+val images: sources.jobs_42() + jobs_38() (the set names
    adapters.image_inputs and sources.export_dir expect)."""
    tab = json.loads((ROOT.parent / "metrics" / "splits" / "split100.json").read_text())["images"]
    rows = tab.values() if isinstance(tab, dict) else tab
    keep = {r["stem"] for r in rows if r["split"] in ("train", "val")}
    out = [(stem, setname) for setname, stem in list(SRC.jobs_42()) + list(SRC.jobs_38()) if stem in keep]
    if len({s for s, _ in out}) != 80:
        raise SystemExit(f"expected 80 train+val stems, got {len({s for s, _ in out})}")
    return out


def _one(job):
    name, stem, setname = job
    sys.path.insert(0, str(ROOT.parent / "illumination_edge"))
    import common as IC
    from edge_pipeline import adapters as AD
    from edge_pipeline import adaptive_band as AB
    from edge_pipeline import bundle as BU
    from edge_pipeline import config as CF
    from edge_pipeline import policy as PO
    base_dir = VARIANTS[name]
    b = BU.read(base_dir, stem)
    cfg = CF.load(CFG).policy
    ef = SRC.export_dir(setname) / f"{stem}.npz"
    z = np.load(ef)
    s_maps = {2.0: z["step.abs_s2"].astype(np.float32), 4.0: z["step.abs_s4"].astype(np.float32), 8.0: z["step.abs_s8"].astype(np.float32)}
    if s_maps[2.0].shape != b.w.shape:
        raise ValueError(f"{stem}: export fields {s_maps[2.0].shape} != bundle {b.w.shape}")
    img_p = AD.image_inputs(setname, stem)["image"]
    img = IC.load_rgb(img_p)
    s16 = AB.node_s16(img, b.graph.rr.astype(np.int64), b.graph.cc.astype(np.int64))
    r1 = AB.weights(b.graph, b.w_geom_term, cfg, s_maps, s16)
    r2 = AB.weights(b.graph, b.w_geom_term, cfg, s_maps, AB.node_s16(img, b.graph.rr.astype(np.int64), b.graph.cc.astype(np.int64)))
    ev = PO.evaluate(b.graph, b.w_geom_term, cfg)
    band = dict(definition="METRICS.md PINNED DEFINITION: SCALE-ADAPTIVE RELAXATION BAND (+ item-5 amendment, sigma 2/3)",
                base_dir=str(base_dir), base_json_sha256=file_sha256(base_dir / f"{stem}.json"), base_npz_sha256=file_sha256(base_dir / f"{stem}.npz"),
                export_fields=str(ef), export_fields_sha256=file_sha256(ef), image=str(img_p), image_sha256=file_sha256(img_p))
    prov = dict(b.provenance)
    prov["config_name"] = name
    prov["config"] = dict(prov.get("config", {}), adaptive_band=band)
    prov["config_hash"] = hashlib.sha256(json.dumps(dict(base=b.provenance.get("config_hash"), band=band["definition"]), sort_keys=True).encode()).hexdigest()
    nb = dataclasses.replace(b, w=r1["w"], w_illum_term=r1["w_illum_term"], provenance=prov)
    nb.validate()
    out_dir = OUT / "bundles" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    nb.write(out_dir)
    sd = OUT / "sigma" / name                                    # per-contour σ* sidecar (the strips' band cut-off r + 2)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{stem}.json").write_text(json.dumps(dict(stem=stem, bundle_json_sha256=file_sha256(out_dir / f"{stem}.json"),
                                                     sigma_contour={str(k): v for k, v in r1["sigma_contour"].items()})))
    import importlib.util
    spec = importlib.util.spec_from_file_location("ep_bundle_reader", ROOT / "edge_pipeline" / "bundle_reader.py")
    BR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BR)
    reader_ok = True
    try:
        BR.read_bundle(out_dir, stem, expect_env_hash=file_sha256(ROOT / "env.lock"))
    except Exception:
        reader_ok = False
    A0, A1 = b.arrays(), nb.arrays()
    others_equal = set(A0) == set(A1) and all(np.array_equal(A0[k], A1[k]) for k in A0 if k not in ("w", "w_illum_term"))
    rec = dict(variant=name, stem=stem, reader_ok=reader_ok, others_identical=others_equal,
               base_recompute_equal=bool(np.array_equal(ev.w_illum_term, b.w_illum_term)),
               deterministic=bool(np.array_equal(r1["w"], r2["w"]) and np.array_equal(r1["w_illum_term"], r2["w_illum_term"])),
               frac_w_lt1_base=float((b.w < 1).mean()), frac_w_lt1_new=float((r1["w"] < 1).mean()),
               sigma_star_hist={str(s): int(sum(1 for v in r1["sigma_contour"].values() if v == s)) for s in (2.0, 4.0, 8.0, 16.0)},
               n_contours=len(r1["sigma_contour"]), base_npz_sha256=band["base_npz_sha256"])
    gates = ["reader_ok", "others_identical", "base_recompute_equal", "deterministic"]
    if name == "illum_only_regions_v1_adaptive":                 # item 6: forced σ* = 2 equals Phase 8i band2-4 bit for bit
        f2 = AB.weights(b.graph, b.w_geom_term, cfg, s_maps, s16, force=2.0)
        b8 = BU.read(PREP8I, stem)
        rec["gate8i_w_equal"] = bool(np.array_equal(f2["w"], b8.w))
        rec["gate8i_w_illum_equal"] = bool(np.array_equal(f2["w_illum_term"], b8.w_illum_term))
        rec["gate8i_max_abs_diff"] = float(np.abs(f2["w"].astype(np.float64) - b8.w).max())
        rec["p8i_npz_sha256"] = file_sha256(PREP8I / f"{stem}.npz")
        gates += ["gate8i_w_equal", "gate8i_w_illum_equal"]
    rec["pass"] = all(rec[k] for k in gates)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(nm, s, st) for nm in VARIANTS for s, st in stems()]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_one, jobs))
    S = {}
    for nm in VARIANTS:
        rs = [r for r in recs if r["variant"] == nm]
        keys = ["pass", "reader_ok", "others_identical", "base_recompute_equal", "deterministic"] + (["gate8i_w_equal", "gate8i_w_illum_equal"] if "gate8i_w_equal" in rs[0] else [])
        man = lambda key: hashlib.sha256("".join(f"{r['stem']}:{r[key]}\n" for r in sorted(rs, key=lambda r: r["stem"])).encode()).hexdigest()
        S[nm] = dict(n=len(rs), **{k: sum(r[k] for r in rs) for k in keys}, base_dir=str(VARIANTS[nm]), base_manifest_sha256=man("base_npz_sha256"),
                     **({"p8i_dir": str(PREP8I), "p8i_manifest_sha256": man("p8i_npz_sha256"),
                         "gate8i_max_abs_diff_max": max(r["gate8i_max_abs_diff"] for r in rs)} if "gate8i_w_equal" in rs[0] else {}),
                     frac_w_lt1_base=float(np.mean([r["frac_w_lt1_base"] for r in rs])), frac_w_lt1_new=float(np.mean([r["frac_w_lt1_new"] for r in rs])),
                     sigma_star_hist={s: sum(r["sigma_star_hist"][s] for r in rs) for s in ("2.0", "4.0", "8.0", "16.0")})
    S["pass"] = all(S[nm]["pass"] == S[nm]["n"] == 80 for nm in VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, per_image=recs), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
