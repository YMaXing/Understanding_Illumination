#!/usr/bin/env python3
"""Phase 4c step 4: training bundles for all 80 train + val images in two configs, only after a passing confirmation.

    edge_pipeline/run.sh tools/phase4c_bundles.py [--workers 8]

Configs: configs/working_default_regions_v1.yaml and configs/illum_only_regions_v1.yaml (the same regions;
geometry_term false, so w = clip(T(R_i), 0.05, 1)). Refuses unless outputs/phase4c/confirm.json passed and both configs
carry the selected h, L_min, phi; the two config hashes must be distinct (and differ from working_default's).
Per image and config: pipeline.run -> writer.bundle_from_run -> outputs/bundles/<config name>/, read back by the
standalone bundle_reader (expect_env_hash = env.lock). A second, independent process pool writes everything again to
outputs/phase4c/bundles_run2/<config>/: bundle content hashes and region content hashes must be identical.
Checks: regions identical between the two configs; working_default_regions_v1 w = the working_default bundle w;
illum_only w = clip(T(R_i), 0.05, 1) = its w_illum_term. Test-split guard: every split100 test stem is refused by
sources.assert_allowed, adapters.image_inputs and regions.load_s1 (no test file is opened).
Writes outputs/phase4c/bundles.json.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import array_sha256, file_sha256  # noqa: E402

CONFIGS = ("working_default_regions_v1", "illum_only_regions_v1")
OUT = SRC.OUT / "phase4c"
WD_BUNDLES = SRC.OUT / "bundles" / "working_default"
CREATED = "2026-11-27T00:00:00"


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    name, setname, stem, out_dir = job
    cfg = CF.load(SRC.ROOT / "configs" / f"{name}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    full = BU.read(out_dir, stem)
    wd = BR.read_bundle(WD_BUNDLES, stem)
    res = dict(config=name, set=setname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               full_reader_ok=full.content_hash() == b.content_hash(), env_hash_is_lock=b.provenance["env"]["env_hash"] == lock,
               region_hash=b.region["meta"]["content_hash"], config_hash=b.provenance["config_hash"],
               region_in_reader=r["region"] is not None and np.array_equal(r["region"]["s2"], r["group_ids"]),
               w_sha256=array_sha256(b.w), n_regions=int(b.region["meta"]["stats"]["n_regions"]))
    if name == "working_default_regions_v1":
        res["w_eq_working_default"] = bool(np.array_equal(b.w, wd["w"]))
    else:
        res["w_eq_clip_illum"] = bool(np.array_equal(b.w, np.clip(b.w_illum_term, 0.05, 1)) and np.array_equal(b.w_illum_term, wd["w_illum_term"]))
    return res


def guard_check():
    from edge_pipeline import adapters as AD
    from edge_pipeline import policy as PO
    from edge_pipeline import regions as RE
    test = [s for s, r in SRC.split_table().items() if r["split"] == "test"]
    out = dict(n_test=len(test), assert_allowed=0, image_inputs=0, load_s1=0)
    for s in test:
        for k, fn in (("assert_allowed", lambda: SRC.assert_allowed(s)), ("image_inputs", lambda: AD.image_inputs("dev", s)),
                      ("load_s1", lambda: RE.load_s1(s, PO.RegionBuilderParams(), {}))):
            try:
                fn()
            except SRC.SplitExcludedError:
                out[k] += 1
    out["all_refused"] = out["assert_allowed"] == out["image_inputs"] == out["load_s1"] == len(test)
    return out


def main():
    from edge_pipeline import config as CF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    conf = json.loads((OUT / "confirm.json").read_text())
    if not conf["confirmation_pass"]:
        raise SystemExit("confirmation failed: no training bundles are written")
    sel = conf["selected"]
    cfgs = {n: CF.load(SRC.ROOT / "configs" / f"{n}.yaml") for n in CONFIGS}
    for n, c in cfgs.items():
        b = c.policy.regions.builder
        if (b.h, b.L_min, b.phi) != (sel["h"], sel["L_min"], sel["phi"]) or c.policy.regions.source != "region_builder_v1":
            raise SystemExit(f"{n}: builder params differ from the selected config")
    if cfgs["working_default_regions_v1"].policy.geometry_term is not True or cfgs["illum_only_regions_v1"].policy.geometry_term is not False:
        raise SystemExit("geometry_term must be on in working_default_regions_v1 and off in illum_only_regions_v1")
    hashes = {n: CF.config_hash(c) for n, c in cfgs.items()}
    hashes["working_default"] = CF.config_hash(CF.load(SRC.ROOT / "configs" / "working_default.yaml"))
    if len(set(hashes.values())) != 3:
        raise SystemExit(f"config hashes not distinct: {hashes}")
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r1 = list(ex.map(_one, [(n, s, t, str(SRC.OUT / "bundles" / n)) for n in CONFIGS for s, t in jobs80]))
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        r2 = list(ex.map(_one, [(n, s, t, str(OUT / "bundles_run2" / n)) for n in CONFIGS for s, t in jobs80]))
    S = {}
    for n in CONFIGS:
        x = [r for r in r1 if r["config"] == n]
        y = {r["stem"]: r for r in r2 if r["config"] == n}
        S[n] = dict(n=len(x), config_hash=hashes[n], reader_ok=sum(r["reader_ok"] for r in x), full_reader_ok=sum(r["full_reader_ok"] for r in x),
                    env_hash_is_lock=sum(r["env_hash_is_lock"] for r in x), region_in_reader=sum(r["region_in_reader"] for r in x),
                    det_bundle=sum(r["content_hash"] == y[r["stem"]]["content_hash"] for r in x),
                    det_region=sum(r["region_hash"] == y[r["stem"]]["region_hash"] for r in x),
                    w_check=sum(r.get("w_eq_working_default", r.get("w_eq_clip_illum")) for r in x))
    reg_a = {r["stem"]: r["region_hash"] for r in r1 if r["config"] == CONFIGS[0]}
    reg_b = {r["stem"]: r["region_hash"] for r in r1 if r["config"] == CONFIGS[1]}
    S["regions_equal_across_configs"] = sum(reg_a[s] == reg_b[s] for s in reg_a)
    S["working_default_config_hash"] = hashes["working_default"]
    S["guard"] = guard_check()
    S["train"] = sum(SRC.split_of(t) == "train" for _, t in jobs80)
    S["val"] = sum(SRC.split_of(t) == "val" for _, t in jobs80)
    S["pass"] = (all(S[n][k] == 80 for n in CONFIGS for k in ("reader_ok", "full_reader_ok", "env_hash_is_lock", "region_in_reader",
                                                              "det_bundle", "det_region", "w_check"))
                 and S["regions_equal_across_configs"] == 80 and S["guard"]["all_refused"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, per_image=r1, run2=r2), indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
