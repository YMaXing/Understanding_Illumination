#!/usr/bin/env python3
"""Phase 7, ruling 1: the Laplacian-free geometry weight through the export-only route. Runs in the geometry/dedicated uv
project and calls the geometry code's own functions; nothing in geometry/ is modified and nothing there is written.

    cd geometry/dedicated && uv run --offline --frozen python ../../edge_pipeline/tools/geom_nolap_worker.py JOBS.json RESULT.json

Per image (exactly as illum_baseline.stage_b.process_one / _process_one_geometry, with the run's own resolved config
<stage_b run dir>/config_resolved.yaml and the cached stage-A outputs):
  run_geometry(cfg, D_up, sky_up, meta_a) -> channel results and the combined float64 w_net
  gate   deliverable_w(w_net, upright WxH, orientation, min channel w_min).astype(float16) == the stored w, bit for bit;
         also each channel's float16 w_net == the stored <channel>_w_net
  nolap  combine([depth, fold] results, cfg.geometry.combine) -> deliverable_w(..., min of their w_min) -> float16, written
         with mode 'write' only, to <out>/<stem>.npz (w, w_net) + <stem>.json (key: input SHA-256s, code, env lock)
JOBS.json: {"mode": "gate" | "write", "out": dir, "workers": n, "jobs": [{stem, geom, run_dir, stage_a}]}.
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

GEO = Path(__file__).resolve().parents[2] / "geometry" / "dedicated"
sys.path.insert(0, str(GEO))                     # illum_baseline is not installed
from illum_baseline.config import load_config  # noqa: E402
from illum_baseline.geom.channels import combine  # noqa: E402
from illum_baseline.outputs import deliverable_w, net_to_stored  # noqa: E402
from illum_baseline.stage_b import run_geometry  # noqa: E402

NOLAP = ("depth", "fold")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def one(args):
    job, mode, out = args
    import cv2
    cv2.setNumThreads(1)
    rd, sa, stem = Path(job["run_dir"]), Path(job["stage_a"]), job["stem"]
    cfg = load_config(rd / "config_resolved.yaml")
    meta_a = json.loads((sa / f"{stem}.json").read_text())
    cache = np.load(sa / f"{stem}.npz")
    D_up = cache["D"]
    sky_up = cache["sky_prob"].astype(np.float64) if "sky_prob" in cache else None
    ctx, results, w_net = run_geometry(cfg, D_up, sky_up, meta_a)
    fr = meta_a["frames"]
    o = fr["orientation_applied"]
    size = tuple(fr["upright_WxH"])
    stored = np.load(job["geom"])
    full = deliverable_w(w_net, size, o, min(r.w_min for r in results)).astype(np.float16)
    by = {r.name: r for r in results}
    ch_eq = {n: bool(np.array_equal(net_to_stored(by[n].w_net, o).astype(np.float16), stored[f"{n}_w_net"])) for n in by}
    res = dict(stem=stem, w_equal=bool(np.array_equal(full, stored["w"])), w_mismatch_px=int((full != stored["w"]).sum()),
               channels_equal=ch_eq, w_net_equal=bool(np.array_equal(net_to_stored(w_net, o).astype(np.float16), stored["w_net"])),
               channels=list(by))
    if mode == "write":
        sub = [by[n] for n in NOLAP]
        wn = combine(sub, cfg.geometry.combine)
        wl = deliverable_w(wn, size, o, min(r.w_min for r in sub)).astype(np.float16)
        Path(out).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / f"{stem}.npz", w=wl, w_net=net_to_stored(wn, o).astype(np.float16))
        key = dict(stem=stem, channels=list(NOLAP), combine=cfg.geometry.combine, w_clip=float(min(r.w_min for r in sub)),
                   inputs=dict(geom_npz=sha(job["geom"]), stage_a_npz=sha(sa / f"{stem}.npz"), stage_a_json=sha(sa / f"{stem}.json"),
                               config_resolved=sha(rd / "config_resolved.yaml")),
                   gate_full_w_equal=res["w_equal"], code_sha256=sha(__file__), env_lock_sha256=sha(GEO / "uv.lock"),
                   npz_sha256=sha(Path(out) / f"{stem}.npz"))
        (Path(out) / f"{stem}.json").write_text(json.dumps(key, indent=1))
        res["npz_sha256"] = key["npz_sha256"]
        res["frac_lt_05"] = float((wl < 0.5).mean())
        res["frac_lt_05_full"] = float((full < 0.5).mean())
    return res


def main():
    J = json.loads(Path(sys.argv[1]).read_text())
    with ProcessPoolExecutor(J["workers"]) as ex:
        res = list(ex.map(one, [(j, J["mode"], J["out"]) for j in J["jobs"]]))
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(mode=J["mode"], n=len(res), w_equal=sum(r["w_equal"] for r in res), w_net_equal=sum(r["w_net_equal"] for r in res),
                          channels_equal=sum(all(r["channels_equal"].values()) for r in res)), indent=1))


if __name__ == "__main__":
    main()
