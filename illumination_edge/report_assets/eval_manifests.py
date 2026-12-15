"""Sidecar manifests for the pipeline-study evaluations that record run paths through scratchpad link folders
(owner 2026-12-14; information only; read-only on pipeline_study/; no registered results.json is edited):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

For every <Project>/pipeline_study/eval/<eval>/results.json whose checks record at least one run file under /tmp (a session
scratchpad), one CSV per evaluation maps every recorded path (checks[run][stem]["file"], all of them, scratchpad or not)
to the file it resolves to now (os.path.realpath), with the file's size and SHA-256 (each unique file hashed once).
Columns: eval, run, stem, split, recorded_path, via_scratchpad, real_path, real_under, exists, bytes, sha256.
Every stem is checked against the split table first; a network-test stem would be listed without being read.
Writes OUT/eval_manifests/<eval>.csv and summary.json (per evaluation: results.json SHA-256, counts, unique real files,
the folders the real files lie in). Paths are written with <Project> for the project root.
"""
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

EVAL = MT.PS / "eval"
OD = MT.OUT.parent / "eval_manifests"          # <Project>/report_assets/review/eval_manifests
ROOT = str(MT.PROJECT)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return p.replace(ROOT, "<Project>")


def main():
    OD.mkdir(parents=True, exist_ok=True)
    evals = {}
    for f in sorted(EVAL.glob("*/results.json")):
        r = json.loads(f.read_text())
        rows = []
        for run, v in r.get("checks", {}).items():
            for stem, x in v.items():
                if stem.startswith("_") or not isinstance(x, dict) or "file" not in x:
                    continue
                rows.append((run, stem, x["file"]))
        if any(p.startswith("/tmp") for _, _, p in rows):
            evals[f.parent.name] = (f, rows)
    real, split = {}, {}
    for name, (f, rows) in evals.items():
        for run, stem, p in rows:
            split[stem] = MT.split_of(stem)
            if split[stem] != "test":
                real[p] = os.path.realpath(p)
    todo = sorted({rp for rp in real.values() if os.path.exists(rp)})
    print(len(evals), "evaluations;", len(real), "recorded paths;", len(todo), "unique real files to hash", flush=True)
    with ThreadPoolExecutor(4) as ex:
        hashes = dict(zip(todo, ex.map(sha, todo)))
    summary = {}
    for name, (f, rows) in evals.items():
        out = []
        for run, stem, p in rows:
            if split[stem] == "test":
                out.append(dict(eval=name, run=run, stem=stem, split="test", recorded_path=rel(p), via_scratchpad=p.startswith("/tmp"),
                                real_path="", real_under="", exists="", bytes="", sha256="not read (network test split)"))
                continue
            rp = real[p]
            ex_ = os.path.exists(rp)
            under = rel(rp).split("/")[1:3] if rp.startswith(ROOT) else rp.split("/")[1:3]
            out.append(dict(eval=name, run=run, stem=stem, split=split[stem], recorded_path=rel(p), via_scratchpad=p.startswith("/tmp"),
                            real_path=rel(rp), real_under="/".join(under), exists=ex_, bytes=os.path.getsize(rp) if ex_ else "",
                            sha256=hashes.get(rp, "")))
        with open(OD / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        summary[name] = dict(results_json=rel(str(f)), results_json_sha256=MT.sha(f), recorded=len(out),
                             via_scratchpad=sum(o["via_scratchpad"] for o in out),
                             real_in_tmp=sum(str(o["real_path"]).startswith("/tmp") for o in out),
                             missing=sum(o["exists"] is False for o in out), test_rows=sum(o["split"] == "test" for o in out),
                             unique_real=len({o["real_path"] for o in out if o["real_path"]}),
                             real_folders=sorted({o["real_path"].rsplit("/", 2)[0] for o in out if o["real_path"]}),
                             manifest_sha256=MT.sha(OD / f"{name}.csv"))
        print(name, {k: v for k, v in summary[name].items() if k not in ("real_folders",)}, flush=True)
    (OD / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
