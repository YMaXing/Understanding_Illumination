#!/usr/bin/env python3
"""Pipeline study: e's test path for e_step_r05_k08 (owner's go 2026-12-15; DECISIONS 405402b, under 027b12f).
Image-only on test: runs under the test override token, every output under the test root of test20_frontend.py
(edge_pipeline/outputs/test20/), nothing of the 80 read or written for a test image.

    illumination_edge/run.sh test20_estep.py veto                     # tol4_cap from run_pair, then thin_veto masks (stage A)
    illumination_edge/run.sh test20_estep.py export                   # e_step_r05_k08's R, record, test manifest, test config
    illumination_edge/run.sh test20_estep.py verify                   # fresh recompute equals the files (registered_gate)
    edge_pipeline/run.sh ../illumination_edge/test20_estep.py bundles # bundles + ready flag (test20)
    ... validate                                                      # validation mode only: every stage against the 80's files

  1. tol4_cap from the images: thin_veto.run_pair on the step6 inputs; m1 = the capped pass's m1, illum = raw minus the
     4 px band around m1 (the identity thin_veto.masks_one checks as "base"); <root>/material_variants/masks/tol4_cap.
  2. thin_veto.masks_one((stem, "A")) unchanged, with its globals MV / OUT on the test root; its gates (base,
     stage_cap_m1, stage_frozen_m1) must pass. Inputs through test20_frontend.setup_ie (step6, Sobel caches).
  3. pipeline_weights.R_e with e_sobel_cont's registered params, material dir = the root's veto_w8_stageA; self-check.
  4. pipeline_weight_cstep.step at the e_step_r05_k08 configuration's r0 / k (e_step's step, bit-checked in c85e707).
Validation mode (TEST20_VALIDATE_STEM, TEST20_ROOT; a train / val image, no token; run with TEST20_NO_CAP_REFERENCE=1)
compares the derived tol4_cap, the veto_w8_stageA mask and the R with the stored files of the 80, bit for bit.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test20_frontend as TF  # noqa: E402  (roots, token, validation mode)

P, CB, EDGE = TF.P, TF.CB, TF.EDGE
ARM = "e_step_r05_k08"
CID = "veto_w8_stageA"
TMV = TF.TEST / "material_variants" / "masks"
TTV = TF.TEST / "thin_veto"


def _veto_setup():
    TF.setup_ie()
    import thin_veto as TV
    TV.MV = TMV                      # the derived tol4_cap only; the 80's material_variants are never read here
    TV.OUT = TTV
    return TV


def _veto_one(s):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    TV = _veto_setup()
    import common as C
    import cone_sweep as CS
    img, isd, raw, gw = CS.inputs(s)
    Pf, Pc, caps = TV.run_pair(img, isd, raw, gw)
    m1 = Pc["m1"].astype(bool)
    il = raw & ~(C.dist_to(m1) <= 4.0)
    (TMV / "tol4_cap").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TMV / "tol4_cap" / f"{s}.npz", m1=m1, illum=il)
    stem, checks, stats = TV.masks_one((s, "A"))
    if not all(checks.values()):
        raise SystemExit(f"{s}: thin_veto gate failed {checks}")
    return s, dict(checks=checks, n_veto_w8_stageA=stats.get(CID), n_material=stats["n_material"],
                   n_capadded=stats["n_capadded"], caps=list(caps),
                   tol4_cap=TF.sha(TMV / "tol4_cap" / f"{s}.npz"), veto=TF.sha(TTV / "masks" / CID / f"{s}.npz"))


def cmd_veto(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_veto_one, st))
    TF.report("veto_estep", dict(images=res))


def _R(s):
    import numpy as np
    TF.setup_ie()
    import pipeline_weights as PW
    import pipeline_weight_cstep as CSTEP
    WE = PW.WE
    cfg = json.loads((EDGE / "configs" / "pipeline_study" / "weights" / f"{ARM}.json").read_text())
    p = cfg["params"]
    if p["base_arm"] != "e_sobel_cont" or p["relax_rule"] != "e_soft_step":
        raise SystemExit(f"{ARM}: not the registered e_step arm")
    e_cfg = WE.load_weight_config(EDGE / "configs" / "pipeline_study" / "weights" / "e_sobel_cont.json")
    pe = json.loads(json.dumps(e_cfg["params"]))
    if pe["material"]["dir"] != f"illumination_edge/outputs/thin_veto/masks/{CID}":
        raise SystemExit("e: the registered material directory changed")
    pe["material"]["dir"] = str(TTV / "masks" / CID)          # absolute: C.CODEBASE / abs = abs
    Re, info = PW.R_e(s, pe)
    if not info["relax_selfcheck"]:
        raise SystemExit(f"{s}: e's relax self-check failed")
    R = CSTEP.step(Re, float(p["step"]["r0"]), float(p["step"]["k"])).astype(np.float32)
    return R, dict(e=info, step=p["step"], e_sum=float(Re.astype(np.float64).sum())), cfg


def _export_one(s):
    import numpy as np
    import pipeline_weights as PW
    R, info, cfg = _R(s)
    WE = PW.WE
    d = TF.TW / ARM
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{s}.npz", R=R)
    rec = WE.record(WE.load_weight_config(EDGE / "configs" / "pipeline_study" / "weights" / f"{ARM}.json", require_pinned=False))
    (d / f"{s}.json").write_text(json.dumps(dict(stem=s, weight_config=rec, entry=WE.entry(R), info=info,
                                                 code=dict(test20_estep=WE.sha(Path(__file__)))), indent=1, default=str))
    return s, dict(entry=WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"), info=info)


def cmd_export(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_export_one, st))
    TF.setup_ie()
    import pipeline_weights as PW
    WE = PW.WE
    src = EDGE / "configs" / "pipeline_study" / "weights" / f"{ARM}.json"
    man = TF.TW / ARM / "manifest.json"
    h = WE.write_manifest(WE.load_weight_config(src, require_pinned=False),
                          {s: dict(v["entry"], file_sha256=v["file_sha256"]) for s, v in res.items()}, man)
    cfg = json.loads(src.read_text())
    cfg["reference"] = dict(manifest=str(man.relative_to(CB)) if man.is_relative_to(CB) else str(man), manifest_sha256=h,
                            note="test20 manifest (DECISIONS 405402b); params identical to the registered configuration")
    (TF.TCFG / "weights").mkdir(parents=True, exist_ok=True)
    (TF.TCFG / "weights" / f"{ARM}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    TF.report(f"export_{ARM}", dict(manifest=h, images=res))


def _verify_one(s):
    R, _, _ = _R(s)
    import pipeline_weights as PW
    WE = PW.WE
    cfg = WE.load_weight_config(TF.TCFG / "weights" / f"{ARM}.json")
    return s, WE.registered_gate(cfg, s, R)


def cmd_verify(a):
    st = TF.stems()
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(_verify_one, st))
    ok = all(v["passed"] for v in res.values())
    TF.report(f"verify_{ARM}", dict(passed=ok, images=res))
    if not ok:
        raise SystemExit(f"{ARM}: weight reproduction failed")


def _pb_one(job):
    return TF._pb().build_one(job)


def cmd_bundles(a):
    st = TF.stems()
    PB = TF._pb()
    sf = TF.TEST / "test20_stems.txt"
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text("\n".join(st) + "\n")
    PB.STEMS_FILE = str(sf)
    J = PB.jobs_for(st, [ARM], ["none"], ["frozen"])
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_pb_one, J))
    hs = PB.ready("test20", [ARM], ["none"], ["frozen"], flag_set="test20")
    TF.report(f"bundles_{ARM}", dict(built={f"{b}/{s}": (k, h) for s, b, k, h in res}, manifests=hs))


def cmd_validate(a):
    """Validation mode: every stage for the train / val image against the stored files of the 80."""
    import numpy as np
    if not TF.VALIDATE:
        raise SystemExit("validate needs TEST20_VALIDATE_STEM and TEST20_ROOT")
    s = TF.VALIDATE
    ie = CB / "illumination_edge" / "outputs"
    same = lambda x, y: x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)
    out = {}
    z1, z0 = np.load(TMV / "tol4_cap" / f"{s}.npz"), np.load(ie / "material_variants" / "masks" / "tol4_cap" / f"{s}.npz")
    out["tol4_cap"] = {k: bool(same(z1[k].astype(bool), z0[k].astype(bool))) for k in ("m1", "illum")}
    z1, z0 = np.load(TTV / "masks" / CID / f"{s}.npz"), np.load(ie / "thin_veto" / "masks" / CID / f"{s}.npz")
    out[CID] = {k: bool(same(z1[k], z0[k])) for k in z0.files}
    R1 = np.load(TF.TW / ARM / f"{s}.npz")["R"]
    R0 = np.load(EDGE / "outputs" / "pipeline_study" / "weights" / ARM / f"{s}.npz")["R"]
    out[f"R_{ARM}"] = dict(equal=bool(same(R1, R0)), max_abs=float(np.max(np.abs(R1.astype(np.float64) - R0))))
    out["all_equal"] = all(out["tol4_cap"].values()) and all(out[CID].values()) and out[f"R_{ARM}"]["equal"]
    TF.report(f"validate_{ARM}", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("veto", "export", "verify", "bundles", "validate"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    dict(veto=cmd_veto, export=cmd_export, verify=cmd_verify, bundles=cmd_bundles, validate=cmd_validate)[a.cmd](a)


if __name__ == "__main__":
    main()
