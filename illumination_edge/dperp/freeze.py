#!/usr/bin/env python3
"""d-perp study: freeze the not-adopted records to frozen_drafts/dperp/ and verify that they reproduce.

    illumination_edge/run.sh dperp/freeze.py freeze                       # once: params, code copies, MANIFEST, README
    illumination_edge/run.sh dperp/freeze.py verify [--records ...] [--workers 8]   # re-run and compare with the stored masks

Records (owner, 2026-11-20 closing decision; all NOT ADOPTED; the working default stays H29 + H35-SB):
  sa_replace  S_A REPLACE, t = 0.17543 (LOIO choice; selected on dev)          Phase 2 arm sa_rep_5
  sa_or       S_A OR, t = 0.29592 (selected on dev)                             Phase 2 arm sa_or_3
  theta_or    theta OR at the 2 % grid point, t = 0.27579 (post hoc, not supported out of sample)   Phase 2 arm th_or_1
Channel definition: dperp/p2x.py docstring. The channel is flag-gated and default off: no production entry point
(export_weights.py, glossy_h35sb.py, candidates*.py) imports dperp/; it runs only through dperp/p2x.py or this script.
verify refuses if any file in the MANIFEST changed, then recomputes each record's base material and illumination mask
with the same code path as the Phase 2 run (p2x.Channel -> p2.finish) and compares them bit for bit with
outputs/dperp/arms_x/<stem>.npz (the masks the Phase 2 results were computed from).
"""

import argparse
import datetime as dt
import hashlib
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

import cv2
import numpy as np

DST = P.IE / "frozen_drafts" / "dperp"
RECORDS = {
    "sa_replace": dict(arm="sa_rep_5", statistic="S_A", mode="REPLACE", t=None, grid_rate=0.20, role="primary test of Maxwell's cue",
                       label="not adopted", out_of_sample_D025=[-0.0218, -0.0440, -0.0020], break_even_lambda=[0.16, 0.07, 0.25],
                       note="D(lambda) > 0 only below the break-even; fine + coarse S_A gate, no skip analogue; material volume capped at 211k px vs H29's 882k"),
    "sa_or": dict(arm="sa_or_3", statistic="S_A", mode="OR", t=None, grid_rate=0.10, role="secondary: S_A added as a channel",
                  label="not adopted", out_of_sample_D025=[-0.0026, -0.0069, 0.0018], break_even_lambda=[0.39, -0.08, 2.11],
                  note="break-even unstable (same-sign share 0.84)"),
    "theta_or": dict(arm="th_or_1", statistic="theta", mode="OR", t=None, grid_rate=0.02, role="exploratory, post hoc from Phase 1",
                     label="not adopted; post hoc, not supported out of sample",
                     family_out_of_sample_D025=[-0.0016, -0.0032, 0.0029], in_sample_D025=[0.0009, 0.0003, 0.0017]),
}
CODE = ["illumination_edge/dperp/dpcommon.py", "illumination_edge/dperp/p0.py", "illumination_edge/dperp/p2.py",
        "illumination_edge/dperp/p2x.py", "illumination_edge/dperp/freeze.py", "illumination_edge/study1/material_u1.py",
        "illumination_edge/study1/s1common.py", "illumination_edge/glossy_h35sb.py", "illumination_edge/walkthrough_h35.py",
        "illumination_edge/candidates_v2.py", "illumination_edge/major_edges.py", "illumination_edge/make_benchmark.py",
        "illumination_edge/common.py", "illumination_edge/importance.py", "illumination_edge/walkthrough.py",
        "illumination_edge/failure_review.py", "log_chromaticity/material_edges.py"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stored(stem, arm):
    z = np.load(P.OUT / "arms_x" / f"{stem}.npz")
    H, W = (int(x) for x in z["shape"])
    un = lambda k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool)
    return un(f"{arm}__base"), un(f"{arm}__illum")


def masks_sha(arm):
    h = hashlib.sha256()
    for _, st in sorted(P.all_jobs(), key=lambda x: x[1]):
        b, i = stored(st, arm)
        h.update(np.packbits(b).tobytes())
        h.update(np.packbits(i).tobytes())
    return h.hexdigest()


def cmd_freeze(a):
    import p2x
    G = p2x.grids()
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "code").mkdir(exist_ok=True)
    params = {}
    for name, r in RECORDS.items():
        fam, j = r["arm"].rsplit("_", 1)
        t = G[r["statistic"]][int(j)]
        params[name] = dict(r, t=t, channel=dict(fine_sigma=p2x.SIG_F, coarse_sigma=p2x.SIG_C, coarse_resolution="half (INTER_AREA)",
                                                 n_orient=p2x.N_ORIENT, snap=p2x.SNAP, min_len=p2x.MIN_LEN,
                                                 ridge="S_A itself" if r["statistic"] == "S_A" else "|Delta| at o* (theta has no ridge)"),
                            pipeline_after="frozen H35-SB (glossy_h35sb.sb_material, its own alpha 0.06), subtraction 2 px, soft map 2 / 1 (w_min 0.05)",
                            or_base="working default H29 material (candidates_v2.material_h29)" if r["mode"] == "OR" else None,
                            masks_sha256=masks_sha(r["arm"]))
    (DST / "params.json").write_text(json.dumps(params, indent=1))
    for c in CODE:
        shutil.copyfile(P.IE.parent / c, DST / "code" / c.split("/")[-1])
    man = dict(status="FROZEN RECORDS — NOT ADOPTED (owner decision 2026-11-20); the working default stays h29_h35sb",
               frozen_at=dt.datetime.now().isoformat(timespec="seconds"), name="dperp",
               records=list(RECORDS), params="params.json", params_sha256=sha(DST / "params.json"),
               code={c: sha(P.IE.parent / c) for c in CODE}, code_copies={c.split("/")[-1]: sha(DST / "code" / c.split("/")[-1]) for c in CODE},
               grids="outputs/dperp/p2_grids.json", grids_sha256=sha(P.OUT / "p2_grids.json"),
               results="outputs/dperp/p2x_results.json", results_sha256=sha(P.OUT / "p2x_results.json"),
               report="walkthrough/dperp_report_2026-11-20.md", power_estimate="none (owner: no power estimate)",
               fresh_images="the ~54 fresh images were not used")
    (DST / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    (DST / "README.md").write_text(README.format(**{k: params[k]["t"] for k in params}))
    print(json.dumps({k: dict(t=v["t"], masks_sha256=v["masks_sha256"]) for k, v in params.items()}, indent=1))


README = """# dperp — frozen records, NOT ADOPTED (2026-11-20)

Maxwell's absolute ISD-perpendicular distance cue (S_A = d⊥ of the scale-4 log-RGB step) as a material channel, and
the post hoc θ channel. **None is adopted; the material detector stays the working default (H29 + H35-SB,
`frozen/h29_h35sb/`).** These records exist so the reported results reproduce.

| record | what | t | status |
|---|---|---|---|
| `sa_replace` | S_A REPLACE: S_A is the only material statistic (fine S_A > t confirmed by coarse S_A > t) | {sa_replace:.5g} | **not adopted**; out-of-sample D(0.25) −0.022 [−0.044, −0.002] |
| `sa_or` | S_A OR: H29 material ∪ the gated S_A pixels | {sa_or:.5g} | **not adopted**; out-of-sample D(0.25) −0.003 [−0.007, +0.002] |
| `theta_or` | θ OR at the 2 % grid point | {theta_or:.5g} | **not adopted; post hoc, not supported out of sample** |

- Definitions: `params.json`, `dperp/p2x.py` docstring; code copies in `code/` (SHA-256 in `MANIFEST.json`).
- The channel code is flag-gated and default off: nothing in the production path imports `dperp/`.
- Reproduce: `illumination_edge/run.sh dperp/freeze.py verify` (refuses if any MANIFEST file changed; compares every
  record's base material and illumination mask bit for bit with the masks the results were computed from).
- No power estimate; the ~54 fresh images were not used. Evidence: `walkthrough/dperp_report_2026-11-20.md`,
  DECISIONS.md 2026-11-20 (closing entry).
"""


def _verify_one(job):
    cv2.setNumThreads(1)
    import p2
    import p2x
    setname, stem, recs = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    h29 = np.load(P.OUT / "default" / f"{stem}.npz")["material_h29"].astype(bool)
    f, c = p2x.channel_maps(img, isd, p2x.SIG_F), p2x.coarse_maps(img, isd)
    out = {}
    for name, r in recs.items():
        chm = p2x.Channel(f, c, r["statistic"]).material(r["t"])
        base = chm if r["mode"] == "REPLACE" else (h29 | chm)
        il, _, _ = p2.finish(img, isd, raw, gw, base)
        b0, i0 = stored(stem, r["arm"])
        out[name] = [bool(np.array_equal(base, b0)), bool(np.array_equal(il, i0))]
    return stem, out


def cmd_verify(a):
    P.check_frozen()
    man = json.loads((DST / "MANIFEST.json").read_text())
    bad = [c for c, h in man["code"].items() if sha(P.IE.parent / c) != h]
    if sha(DST / "params.json") != man["params_sha256"]:
        bad.append("frozen_drafts/dperp/params.json")
    if bad:
        raise SystemExit(f"refused: files changed since the freeze: {bad}")
    params = json.loads((DST / "params.json").read_text())
    recs = {k: params[k] for k in (a.records or params)}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_verify_one, [(s, st, recs) for s, st in P.all_jobs()]))
    summ = {k: dict(images=len(res), base_equal=sum(o[k][0] for _, o in res), illum_equal=sum(o[k][1] for _, o in res),
                    masks_sha256_matches=masks_sha(recs[k]["arm"]) == recs[k]["masks_sha256"]) for k in recs}
    (P.OUT / "freeze_verify.json").write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), records=summ), indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    v = sub.add_parser("verify")
    v.add_argument("--records", nargs="*")
    v.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dict(freeze=cmd_freeze, verify=cmd_verify)[a.cmd](a)


if __name__ == "__main__":
    main()
