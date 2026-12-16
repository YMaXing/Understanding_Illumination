#!/usr/bin/env python3
"""Phase 7g Part A: the scale-adaptive band bundles under the PINNED definition (METRICS.md "PINNED DEFINITION: SCALE-ADAPTIVE
RELAXATION BAND" and its item-5 amendment; this supersedes the first build with ρ = 1.5σ*).

    taskset -c 0-3 edge_pipeline/run.sh tools/phase7g_bundles.py [--workers 4]

V-a: base outputs/bundles/illum_only_regions_v1 → outputs/phase7g/bundles/illum_only_regions_v1_adaptive
V-b: base <artifacts>/codebase-prep-8a/.../phase8f/bundles/B/illum_only_regions_v1_scorerelax_fpr0.1 (read-only)
     → outputs/phase7g/bundles/illum_only_regions_v1_scorerelax_fpr0.1_adaptive
Only w and w_illum_term change (adaptive_band.weights: s(2/4/8) from export_fields, s(16) recomputed by
illumination_edge.importance from the image loaded with illumination_edge.common.load_rgb). Gate per image: read back
through bundle_reader with the env.lock hash; every other array byte-identical to the base; policy.evaluate on the base
graph reproduces the base w_illum_term; a second computation is byte-identical; and (V-a) forced σ* = 2 equals the Phase
8i illum_only_regions_v1_band2-4 bundle's w and w_illum_term bit for bit. Writes outputs/phase7g/bundles.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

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
PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8f" / "bundles" / "B"
VARIANTS = {
    "illum_only_regions_v1_adaptive": ROOT / "outputs" / "bundles" / "illum_only_regions_v1",
    "illum_only_regions_v1_scorerelax_fpr0.1_adaptive": PREP / "illum_only_regions_v1_scorerelax_fpr0.1",
    "illum_only_regions_v1_adaptive_cap16": ROOT / "outputs" / "bundles" / "illum_only_regions_v1",          # addendum 4
    "illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16": PREP / "illum_only_regions_v1_scorerelax_fpr0.1",
}
CAP = {k: (16.0 if k.endswith("_cap16") else 30.0) for k in VARIANTS}
PREP8I = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4"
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
    theta = z["mat.fine_theta"]
    if theta.shape != b.w.shape:
        raise ValueError(f"{stem}: export fields {theta.shape} != bundle {b.w.shape}")
    img_p = AD.image_inputs(setname, stem)["image"]
    import importance as IM
    import contours as CT
    from edge_pipeline import penumbra as PN
    L = IM.lum(IC.load_rgb(img_p))
    g = b.graph
    a_nodes = AB.relaxed_nodes(g, cfg)
    cid = g.contour_id["step"]
    rel_contours = {int(c) for c in np.unique(cid[(a_nodes > 0) & (cid >= 0)])}
    step = g.raster(g.src["step"], False, bool)
    cmap = np.full(b.w.shape, -1, np.int64)
    cmap[g.rr[g.src["step"]], g.cc[g.src["step"]]] = cid[g.src["step"]]
    branches, _ = CT.branches(step)
    sig_b = PN.contour_sigma_b(L, branches, cmap, rel_contours, theta)
    r_c = {c: min(PN.radius(v), CAP[name]) for c, v in sig_b.items()}
    r1 = AB.weights_penumbra(g, b.w_geom_term, cfg, r_c)
    r2 = AB.weights_penumbra(g, b.w_geom_term, cfg, {c: min(PN.radius(v), CAP[name]) for c, v in PN.contour_sigma_b(L, branches, cmap, rel_contours, theta).items()})
    r1["sigma_contour"] = r_c
    ev = PO.evaluate(g, b.w_geom_term, cfg)
    band = dict(definition="METRICS.md Addendum 2 to Phase 7g: penumbra-fitted band r = min(max(2, 3 sigma_b - 2), 30), cut-off r + 2, fall-off sigma 2/3",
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
                                                     sigma_b={str(k): v for k, v in sig_b.items()}, r={str(k): v for k, v in r_c.items()},
                                                     sigma_contour={str(k): v - 0.0 for k, v in r_c.items()})))   # "sigma_contour" kept = r (the runner adds 2 for the cut-off)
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
               r_hist={str(int(r)): int(sum(1 for v in r_c.values() if v == r)) for r in sorted(set(r_c.values()))},
               n_contours=len(r1["sigma_contour"]), base_npz_sha256=band["base_npz_sha256"])
    gates = ["reader_ok", "others_identical", "base_recompute_equal", "deterministic"]
    if name.startswith("illum_only_regions_v1_adaptive"):        # item 6 (V-a and V-a16): forced σ* = 2 equals Phase 8i band2-4 bit for bit
        f2 = AB.weights_penumbra(g, b.w_geom_term, cfg, r_c, force=2.0)
        if stem in ("acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073"):   # EDT path vs dilation, classes r ≤ 8
            small = {c: r for c, r in r_c.items() if r <= 8}
            ra = AB.relaxation_r(g, a_nodes, small, path="edt")
            rb = AB.relaxation_r(g, a_nodes, small, path="dilation")
            rec_edt = dict(edt_equals_dilation_r_le8=bool(np.array_equal(ra, rb)), edt_vs_dilation_max_abs=float(np.abs(ra - rb).max()))
        else:
            rec_edt = {}
        b8 = BU.read(PREP8I, stem)
        rec["gate8i_w_equal"] = bool(np.array_equal(f2["w"], b8.w))
        rec["gate8i_w_illum_equal"] = bool(np.array_equal(f2["w_illum_term"], b8.w_illum_term))
        rec["gate8i_max_abs_diff"] = float(np.abs(f2["w"].astype(np.float64) - b8.w).max())
        rec["p8i_npz_sha256"] = file_sha256(PREP8I / f"{stem}.npz")
        rec.update(rec_edt)
        gates += ["gate8i_w_equal", "gate8i_w_illum_equal"]
    rec["pass"] = all(rec[k] for k in gates)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", nargs="+", default=None)
    a = ap.parse_args()
    names = a.variants or list(VARIANTS)
    jobs = [(nm, s, st) for nm in names for s, st in stems()]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_one, jobs))
    S = {}
    for nm in names:
        rs = [r for r in recs if r["variant"] == nm]
        keys = ["pass", "reader_ok", "others_identical", "base_recompute_equal", "deterministic"] + (["gate8i_w_equal", "gate8i_w_illum_equal"] if "gate8i_w_equal" in rs[0] else [])
        man = lambda key: hashlib.sha256("".join(f"{r['stem']}:{r[key]}\n" for r in sorted(rs, key=lambda r: r["stem"])).encode()).hexdigest()
        S[nm] = dict(n=len(rs), **{k: sum(r[k] for r in rs) for k in keys}, base_dir=str(VARIANTS[nm]), base_manifest_sha256=man("base_npz_sha256"),
                     **({"p8i_dir": str(PREP8I), "p8i_manifest_sha256": man("p8i_npz_sha256"),
                         "gate8i_max_abs_diff_max": max(r["gate8i_max_abs_diff"] for r in rs)} if "gate8i_w_equal" in rs[0] else {}),
                     frac_w_lt1_base=float(np.mean([r["frac_w_lt1_base"] for r in rs])), frac_w_lt1_new=float(np.mean([r["frac_w_lt1_new"] for r in rs])),
                     r_hist={k: sum(r["r_hist"].get(k, 0) for r in rs) for k in sorted({k for r in rs for k in r["r_hist"]}, key=int)},
                     edt_vs_dilation=[{k: r[k] for k in ("stem", "edt_equals_dilation_r_le8", "edt_vs_dilation_max_abs")} for r in rs if "edt_equals_dilation_r_le8" in r])
    S["pass"] = all(S[nm]["pass"] == S[nm]["n"] == 80 for nm in names)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if a.variants is None else "_" + "_".join(sorted({n.rsplit("_", 1)[-1] for n in names}))
    (OUT / f"bundles{tag}.json").write_text(json.dumps(dict(summary=S, per_image=recs), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
