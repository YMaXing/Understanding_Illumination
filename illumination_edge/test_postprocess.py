#!/usr/bin/env python3
"""Tests for the annotation post-processing tools.

    illumination_edge/run.sh test_postprocess.py idempotence TOOL INPUT.json   # TOOL: optimize_patches | balance_pairs
    illumination_edge/run.sh test_postprocess.py roundtrip OUTPUT.json         # load in annotate_pairs.html, export

idempotence: run TOOL on INPUT -> out1, then on out1 -> out2; the pairs, deleted pairs and their edits must be
  identical (only saved_at / loaded_from / postprocessing provenance may differ). Outputs go to outputs/annotate/_test.
roundtrip: inject OUTPUT.json into a copy of annotate_pairs.html (#roundtrip mode; never touches localStorage), load
  it through the tool's own loader in headless Chrome and read back the state it would save; pairs, deleted pairs
  and verdicts must be identical. Then `annotate_pairs.py export` both JSONs; the CSVs must be identical.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import common as C

TEST = C.OUT / "annotate" / "_test"
CHROME = PP.tool_or_none("chrome") or ""  # paths.local.json: chrome


def run_tool(tool, src, out_dir):
    before = set(out_dir.glob("pairs_*.json")) if out_dir.exists() else set()
    cmd = [str(C.ROOT / "run.sh"), f"{tool}.py", str(src), "--out-dir", str(out_dir)]
    if tool == "optimize_patches":
        cmd.append("--no-isd-diagnostic")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    new = sorted(set(out_dir.glob("pairs_*.json")) - before)
    assert len(new) == 1, new
    return new[0]


def core(obj):
    """The label content, compared by value (JSON numbers: 1.0 from Python and 1 from JavaScript are equal)."""
    return {k: obj.get(k) for k in ("pairs", "deleted", "verdict_codes")}


def idempotence(args):
    d1, d2 = TEST / "run1", TEST / "run2"
    out1 = run_tool(args.tool, args.input, d1)
    out2 = run_tool(args.tool, out1, d2)
    a, b = json.loads(out1.read_text()), json.loads(out2.read_text())
    same = core(a) == core(b)
    n_ed = sum(len(q.get("edits", [])) for q in a["pairs"]), sum(len(q.get("edits", [])) for q in b["pairs"])
    print(f"idempotence {args.tool}: {'OK' if same else 'FAIL'} (edit entries run1 {n_ed[0]}, run2 {n_ed[1]}); "
          f"{out1.name} -> {out2.name}")
    assert same


def roundtrip(args):
    src = json.loads(Path(args.json).read_text())
    page = (C.OUT / "annotate" / "annotate_pairs.html").read_text(encoding="utf-8")
    inj = f"<script>window.RT_JSON = {json.dumps(src)}; window.RT_NAME = {json.dumps(Path(args.json).name)};</script>"
    page = page.replace("<script>const DATA = ", inj + "\n<script>const DATA = ", 1)
    TEST.mkdir(parents=True, exist_ok=True)
    rt_html = TEST / "roundtrip.html"
    rt_html.write_text(page, encoding="utf-8")
    win = subprocess.run(["wslpath", "-w", str(rt_html)], capture_output=True, text=True).stdout.strip()
    url = "file:///" + win.replace("\\", "/").replace(" ", "%20") + "#roundtrip"
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                          f"--user-data-dir={PP.tool('win_temp')}\\annot_chrome_test", "--virtual-time-budget=20000", "--dump-dom", url],
                         capture_output=True, text=True, timeout=300).stdout
    m = re.search(r'<pre id="selftest"[^>]*>RT (.*?)</pre>', dom, re.S)
    assert m, "no round-trip output in the page"
    back = json.loads(html.unescape(m.group(1)))
    same = core(src) == core(back)
    if not same:
        for k in ("pairs", "deleted"):
            for x, y in zip(src[k], back[k]):
                if x != y:
                    print("first difference:", {f: (x.get(f), y.get(f)) for f in set(x) | set(y) if x.get(f) != y.get(f)})
                    break
    print(f"roundtrip load/save through annotate_pairs.html: {'OK' if same else 'FAIL'} "
          f"({len(back['pairs'])} pairs, {len(back['deleted'])} deleted)")
    assert same
    back_path = TEST / (Path(args.json).stem + "_roundtrip.json")
    back_path.write_text(json.dumps(back))
    csvs = []
    for j, name in ((Path(args.json), "orig"), (back_path, "rt")):
        out = TEST / f"export_{name}.csv"
        r = subprocess.run([str(C.ROOT / "run.sh"), "annotate_pairs.py", "export", str(j), "--out", str(out)],
                           capture_output=True, text=True)
        assert not r.returncode, r.stderr
        csvs.append(out.read_text())
    print(f"export of the original vs the round-tripped JSON: {'identical' if csvs[0] == csvs[1] else 'DIFFERENT'} "
          f"({csvs[0].count(chr(10)) - 1} rows)")
    assert csvs[0] == csvs[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("idempotence")
    i.add_argument("tool", choices=["optimize_patches", "balance_pairs"])
    i.add_argument("input", type=Path)
    r = sub.add_parser("roundtrip")
    r.add_argument("json", type=Path)
    args = ap.parse_args()
    idempotence(args) if args.cmd == "idempotence" else roundtrip(args)


if __name__ == "__main__":
    main()
