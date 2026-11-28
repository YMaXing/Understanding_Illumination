#!/usr/bin/env python3
"""Phase 4b: fresh caches for the 38 draw54 train / val images (DECISIONS.md 2026-11-27, Phase 4 review rulings).

    edge_pipeline/run.sh tools/phase4b_caches.py [--workers 6] [--stages images isd det probe geom runner export] [--check-only]

Every stage is the existing command, run unmodified as a subprocess (nothing installed or downloaded; uv offline and
frozen), into edge_pipeline/outputs/fresh38/:
  images  symlinks to image_data/val_set/<stem>.tif for the 38 only (split guard first); SHA-256 checked against the
          v1.1 annotation file's image_sha256
  isd     log_chromaticity/make_isd_and_logchroma.py images isd --no-preview --device cuda (resize-512 ViT; as heldout.py)
  det     illumination_edge/run.sh candidates.py run images --isd-dir isd --out det --candidates step_minus_material
          --baselines  (det/step_raw = raw step, det/step_minus_material; as outputs/glossy_dev/det)
  probe   illumination_edge/step_probe.py --out step_probe (edges uv project)
  geom    geometry/dedicated: python -m illum_baseline infer -i images -o geom --no-viz (default config = geom_v1_1,
          device cuda)
  runner  illumination_edge/run.sh glossy_h35sb.py run (frozen/h29_h35sb runner; checks its manifests)
  export  illumination_edge/run.sh export_fields.py paths (gate: illum / material = run_image)
Checks (always, after the stages): export_fields gate 38 / 38 and export illum / material = the frozen runner's
h29_h35sb files; geom_v1_1 keys / dtypes / ndim / shape pattern = the 42's; the step probe's kept mask = step_raw.
Writes outputs/phase4b/caches.json (timings, inventory with SHA-256s, checks) and caches.md.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import labels as LB  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

F = SRC.FRESH
OUT = SRC.OUT / "phase4b"
LOGCHROMA = SRC.CODEBASE / "log_chromaticity"
GEOMREPO = SRC.CODEBASE / "geometry" / "dedicated"
D = dict(images=F / "images", isd=F / "isd", det=F / "det", probe=F / "step_probe", geom=F / "geom",
         runner=F / "frozen_runner", export=F / "export_fields")
GEOM_B = D["geom"] / "stage_b" / "geom_v1_1"
STAGES = ("images", "isd", "det", "probe", "geom", "runner", "export")


def env():
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e["HF_HUB_OFFLINE"] = "1"
    e["TRANSFORMERS_OFFLINE"] = "1"
    return e


def sh(cmd, cwd, log):
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        r = subprocess.run(list(map(str, cmd)), cwd=cwd, env=env(), stdout=f, stderr=subprocess.STDOUT)
    dt_ = time.time() - t0
    if r.returncode:
        raise SystemExit(f"stage failed ({r.returncode}); see {log}")
    return round(dt_, 1)


def stage_images(stems):
    D["images"].mkdir(parents=True, exist_ok=True)
    rows = {}
    for s in stems:
        SRC.assert_allowed(s)
        src = SRC.VAL_SET / f"{s}.tif"
        link = D["images"] / f"{s}.tif"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)
        ann, _ = LB.v11_file(s)
        h = file_sha256(src)
        if h != ann["image_sha256"]:
            raise SystemExit(f"{s}: image SHA-256 differs from its v1.1 annotation file")
        rows[s] = h
    extra = sorted(p.name for p in D["images"].iterdir() if p.stem not in set(stems))
    if extra:
        raise SystemExit(f"unexpected files in {D['images']}: {extra}")
    return rows


def run_stage(name, stems, w, logs):
    IE = SRC.IE
    if name == "isd":
        return sh(["uv", "run", "--offline", "--frozen", "--project", LOGCHROMA, "python", LOGCHROMA / "make_isd_and_logchroma.py",
                   D["images"], D["isd"], "--no-preview", "--device", "cuda"], LOGCHROMA, logs / "isd.log")
    if name == "det":
        return sh([IE / "run.sh", "candidates.py", "run", D["images"], "--isd-dir", D["isd"], "--out", D["det"],
                   "--candidates", "step_minus_material", "--baselines", "--workers", w], SRC.CODEBASE, logs / "det.log")
    if name == "probe":
        D["probe"].mkdir(parents=True, exist_ok=True)
        return sh(["uv", "run", "--offline", "--frozen", "--project", SRC.CODEBASE / "edges", "python", IE / "step_probe.py",
                   "--out", D["probe"], "--workers", w, *[D["images"] / f"{s}.tif" for s in stems]], SRC.CODEBASE, logs / "probe.log")
    if name == "geom":
        return sh(["uv", "run", "--offline", "--frozen", "python", "-m", "illum_baseline", "infer", "-i", D["images"], "-o", D["geom"],
                   "--no-viz"], GEOMREPO, logs / "geom.log")
    if name == "runner":
        return sh([IE / "run.sh", "glossy_h35sb.py", "run", "--stems", *stems, "--img-dir", D["images"], "--isd-dir", D["isd"],
                   "--raw-dir", D["det"] / "step_raw", "--geom-dir", GEOM_B, "--out", D["runner"], "--workers", w], SRC.CODEBASE,
                  logs / "runner.log")
    if name == "export":
        return sh([IE / "run.sh", "export_fields.py", "paths", "--set", SRC.FRESH_SET, "--stems", *stems, "--img-dir", D["images"],
                   "--isd-dir", D["isd"], "--raw-dir", D["det"] / "step_raw", "--geom-dir", GEOM_B, "--step-dir", D["probe"],
                   "--out", D["export"], "--workers", w], SRC.CODEBASE, logs / "export.log")
    raise ValueError(name)


# ---------------------------------------------------------------- checks
def geom_signature(p, img_shape):
    z = np.load(p)
    sig, net = {}, None
    for k in z.files:
        a = z[k]
        if k == "w":
            cls = "image" if a.shape == tuple(img_shape) else f"other{a.shape}"
        else:
            net = net or a.shape[:2]
            cls = "net" + ("" if a.shape[2:] == () else str(a.shape[2:])) if a.shape[:2] == net else f"other{a.shape}"
        sig[k] = (str(a.dtype), a.ndim, cls)
    return sig


def image_shape(p):
    SRC.ie_path()
    import cv2
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return im.shape[:2]


def checks(stems):
    C = {}
    # export_fields gate, and export = the frozen runner's own files
    ok, eq_runner, fails = 0, 0, []
    for s in stems:
        info = json.loads((D["export"] / f"{s}.json").read_text())
        ok += bool(info["gate_pass"])
        if not info["gate_pass"]:
            fails.append(s)
        with np.load(D["export"] / f"{s}.npz") as z, np.load(D["runner"] / "h29_h35sb" / f"{s}.npz") as r:
            eq_runner += bool(np.array_equal(z["h35.illum_final"], r["illum"].astype(bool)) and
                              np.array_equal(z["h35.material_final"], r["material"].astype(bool)))
    C["export_gate_pass"] = ok
    C["export_gate_fail"] = fails
    C["export_eq_frozen_runner"] = eq_runner
    # geom_v1_1 signature vs the 42
    ref = {}
    for setname, s in SRC.jobs_42():
        cfg = SRC.set_config(setname)
        ref[s] = geom_signature(Path(cfg["geom"]) / f"{s}.npz", image_shape(cfg["img"][s]))
    sigs42 = {json.dumps(v, sort_keys=True) for v in ref.values()}
    if len(sigs42) != 1:
        raise SystemExit(f"the 42's geom_v1_1 files disagree among themselves ({len(sigs42)} signatures)")
    ref_sig = json.loads(sigs42.pop())
    got = {s: geom_signature(GEOM_B / f"{s}.npz", image_shape(SRC.VAL_SET / f"{s}.tif")) for s in stems}
    same = [s for s in stems if json.loads(json.dumps(got[s], sort_keys=True)) == ref_sig]
    C["geom_signature_42"] = ref_sig
    C["geom_same_as_42"] = len(same)
    C["geom_differ"] = sorted(set(stems) - set(same))
    # step probe kept = step_raw
    keq = 0
    for s in stems:
        with np.load(D["probe"] / f"{s}_step.npz") as z, np.load(D["det"] / "step_raw" / f"{s}.npz") as r:
            H, W = (int(v) for v in z["shape"])
            kept = np.unpackbits(z["kept"])[:H * W].reshape(H, W).astype(bool)
            keq += bool(np.array_equal(kept, r["illum"].astype(bool)))
    C["probe_kept_eq_step_raw"] = keq
    C["pass"] = ok == eq_runner == C["geom_same_as_42"] == keq == len(stems)
    return C


def inventory(stems):
    pats = dict(isd=["{s}_isd.tiff", "{s}_chroma16.tiff", "{s}_chroma8.png"],
                det=["step_raw/{s}.npz", "step_minus_material/{s}.npz", "_step/{s}.npz"], probe=["{s}_step.npz"],
                geom=["stage_a/{s}.npz", "stage_b/geom_v1_1/{s}.npz", "stage_b/geom_v1_1/{s}.json"],
                runner=[f"{a}/{{s}}.npz" for a in ("sm", "sm_h35sb", "h29", "h29_h35sb")], export=["{s}.npz", "{s}.json"])
    inv = {}
    for s in stems:
        row = {"image": dict(path=str(SRC.VAL_SET / f"{s}.tif"), sha256=file_sha256(SRC.VAL_SET / f"{s}.tif"))}
        for st, ps in pats.items():
            for p_ in ps:
                f = D[st] / p_.format(s=s)
                row[f"{st}/{p_.format(s='<stem>')}"] = dict(sha256=file_sha256(f), bytes=f.stat().st_size) if f.exists() else None
        inv[s] = row
    return inv


def render(R):
    L = ["# Phase 4b: fresh caches for the 38 (draw54 train / val)", "",
         f"Written {R['at']}. Folder `edge_pipeline/outputs/fresh38/`.", "", "## Wall-clock per stage", "",
         "| stage | wall s | per image s |", "|---|---|---|"]
    for k, v in R["timing_s"].items():
        L.append(f"| {k} | {v} | {v / R['n']:.1f} |")
    C = R["checks"]
    L += ["", "## Checks", "", f"- export_fields gate: {C['export_gate_pass']} / {R['n']} pass; export illum and material = frozen runner "
          f"h29_h35sb files: {C['export_eq_frozen_runner']} / {R['n']}.",
          f"- geom_v1_1 keys, dtypes, ndim and shape pattern = the 42's: {C['geom_same_as_42']} / {R['n']}"
          + (f" (differ: {', '.join(C['geom_differ'])})" if C["geom_differ"] else "") + ".",
          f"- step probe kept mask = step_raw: {C['probe_kept_eq_step_raw']} / {R['n']}.", "",
          "## Inventory (files present per image)", "", "| image | split | files present | missing |", "|---|---|---|---|"]
    for s, row in R["inventory"].items():
        miss = [k for k, v in row.items() if v is None]
        L.append(f"| {s} | {SRC.split_of(s)} | {sum(v is not None for v in row.values())} / {len(row)} | {', '.join(miss) or '-'} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    stems = SRC.fresh_stems()
    if len(stems) != 38:
        raise SystemExit(f"expected 38 fresh stems, got {len(stems)}")
    OUT.mkdir(parents=True, exist_ok=True)
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    prev = json.loads((OUT / "caches.json").read_text()) if (OUT / "caches.json").exists() else {}
    timing = dict(prev.get("timing_s", {}))
    if not a.check_only:
        for st in STAGES:
            if st not in a.stages:
                continue
            print(f"[{dt.datetime.now():%H:%M:%S}] {st} ...", flush=True)
            if st == "images":
                t0 = time.time()
                stage_images(stems)
                timing[st] = round(time.time() - t0, 1)
            else:
                timing[st] = run_stage(st, stems, a.workers, logs)
            print(f"  {st}: {timing[st]} s", flush=True)
    R = dict(at=dt.datetime.now().isoformat(timespec="seconds"), n=len(stems), stems=stems,
             timing_s={k: timing[k] for k in STAGES if k in timing}, checks=checks(stems), inventory=inventory(stems),
             logs={p.name: file_sha256(p) for p in sorted(logs.glob("*.log"))})
    (OUT / "caches.json").write_text(json.dumps(R, indent=1))
    (OUT / "caches.md").write_text(render(R))
    print(json.dumps(dict(timing_s=R["timing_s"], checks={k: v for k, v in R["checks"].items() if k != "geom_signature_42"}), indent=1))


if __name__ == "__main__":
    main()
