#!/usr/bin/env python3
"""Phase 1 read-only check: CUDA, the torch / DA3 environment, model weights, and a geom_v1_1 runtime estimate.

Runs in the geometry env (it needs torch); it loads no model and installs or downloads nothing:
    cd geometry/dedicated && env -u PYTHONPATH uv run --offline python ../../edge_pipeline/tools/gpu_check.py

Runtime estimate: stage B (CPU) from the per-channel runtime_s / context_s fields of existing geom_v1_1 records; stage A
(DA3 + GeoCalib on the GPU) from consecutive stage-A output timestamps of one batch run (model load excluded). Records
from the network test split are skipped.
Writes edge_pipeline/outputs/phase1/gpu_check.json.
"""

import glob
import importlib
import json
import os
import statistics as st
import sys
from pathlib import Path

CB = Path(__file__).resolve().parents[2]
OUT = CB / "edge_pipeline" / "outputs" / "phase1"
GEOM_RUNS = ["illumination_edge/outputs/heldout/geom", "illumination_edge/outputs/glossy_dev/geom",
             "illumination_edge/outputs/glossy_confirm_run/geom"]
HF = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def test_stems():
    t = json.loads((CB / "metrics" / "splits" / "split100.json").read_text())["images"]
    t = {r["stem"]: r for r in t} if isinstance(t, list) else t
    return {s for s, r in t.items() if r["split"] == "test"}


def main():
    out = {}
    sys.path.insert(0, str(CB / "geometry" / "dedicated"))      # illum_baseline is a project-local package
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda_build"] = torch.version.cuda
    out["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out["device"] = dict(name=p.name, capability=list(torch.cuda.get_device_capability(0)), memory_gib=round(p.total_memory / 2 ** 30, 1))
    mods = {}
    for m in ("depth_anything_3", "depth_anything_3.api", "geocalib", "illum_baseline"):
        try:
            importlib.import_module(m)
            mods[m] = "ok"
        except Exception as e:  # noqa: BLE001
            mods[m] = f"FAIL {type(e).__name__}: {str(e)[:120]}"
    out["imports"] = mods
    w = {}
    for mid in ("depth-anything--DA3METRIC-LARGE",):
        snaps = sorted((HF / f"models--{mid}" / "snapshots").glob("*/model.safetensors"))
        w[mid] = dict(present=bool(snaps), files=[str(s.relative_to(HF)) for s in snaps],
                      bytes=[s.stat().st_size for s in snaps])
    gc = Path.home() / ".cache" / "torch" / "hub" / "geocalib" / "pinhole.tar"
    w["geocalib/pinhole"] = dict(present=gc.exists(), bytes=gc.stat().st_size if gc.exists() else 0)
    out["weights"] = w
    excl = test_stems()
    rec = dict(depth=[], fold=[], context=[])
    stage_a_gaps = []
    for run in GEOM_RUNS:
        for f in sorted(glob.glob(str(CB / run / "stage_b" / "geom_v1_1" / "*.json"))):
            d = json.loads(Path(f).read_text())
            if d.get("stem") in excl or "channels" not in d:
                continue
            ch = d["channels"]
            rec["depth"].append(ch["depth"]["runtime_s"])
            rec["fold"].append(ch["fold"]["runtime_s"])
            rec["context"].append(ch["fold"]["context_s"])
        ts = sorted(os.path.getmtime(p) for p in glob.glob(str(CB / run / "stage_a" / "*.npz"))
                    if Path(p).stem not in excl)
        stage_a_gaps += [b - a for a, b in zip(ts, ts[1:]) if b - a < 30]
    med = {k: st.median(v) for k, v in rec.items() if v}
    out["runtime_estimate"] = dict(
        stage_b_cpu_median_s=dict(med, total=sum(med.values())), stage_b_records=len(rec["depth"]),
        stage_a_gpu_median_gap_s=st.median(stage_a_gaps) if stage_a_gaps else None, stage_a_gaps=len(stage_a_gaps),
        note="stage B per image = context (trilateral + dense fit) + fold + depth, single process; stage A = DA3 + GeoCalib "
             "per image after model load, from output timestamps")
    missing = [k for k, v in w.items() if not v["present"]] + [k for k, v in mods.items() if v != "ok"]
    if not out["cuda_available"]:
        missing.append("CUDA")
    out["missing"] = missing
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gpu_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
