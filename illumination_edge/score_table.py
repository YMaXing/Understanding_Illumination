#!/usr/bin/env python3
"""Markdown table of bench_score summaries for several methods (CIs resample source images).

    illumination_edge/run.sh score_table.py step_raw ref_w0.5 ref_w0.3 ref_w0.7 [--scores outputs/scores]
        [--sets base,d0,sv] [--out outputs/scores/table.md]
"""

import argparse
import json
from pathlib import Path

import common as C


def fmt(v, ci=None):
    s = f"{v:.3f}"
    return s + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--scores", type=Path, default=C.OUT / "scores")
    ap.add_argument("--sets", default="base,d0,sv")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    lines = ["| method | set | scope | recall [95% CI] | coverage recall [95% CI] | recall, new detections only | "
             "chance recall | recall at t+1 | material confusion [95% CI] | FA / 1k centreline px | "
             "FA > 20 px from change / 1k | non-lit new [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in args.methods:
        d = json.loads((args.scores / m / "summary.json").read_text())["sets"]
        for st in args.sets.split(","):
            for scope in ("all", "excl"):
                a = d[st][scope]
                lines.append(f"| {m} | {st} | {scope} | {fmt(a['recall'], a['recall_ci'])} | "
                             f"{fmt(a['coverage'], a['coverage_ci'])} | {a['recall_new']:.3f} | "
                             f"{a['recall_chance']:.3f} | {a['recall_t1']:.3f} | "
                             f"{fmt(a['confusion'], a['confusion_ci'])} | {a['fa_per_1k_center']:.0f} | "
                             f"{a['fa_far_per_1k_center']:.1f} | {fmt(a['nonlit_new'], a['nonlit_new_ci'])} |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        args.out.write_text(txt + "\n")


if __name__ == "__main__":
    main()
