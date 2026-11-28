#!/usr/bin/env python3
"""Phase 8a Part A (parallel): write the 18 region-builder-v2 configs (registered grid; DECISIONS.md "Phase 8a (parallel)").

    edge_pipeline/run_cpu.sh tools/phase8a_configs.py [--check]

Grid: theta_tol_deg {20, 30, 45} × L_min {8, 16}, with phi 0.5 and h 0.5 (S1 unchanged), for each of the three arms
(working_default, working_default_nolap, illum_only). Each config is its arm's regions_v1 YAML with only these changes:
the name and header comment; regions.source region_builder_v2; builder version "2.0", L_min, and the three v2 fields
(coverage junction_v2, theta_tol_deg, tangent_half_px 3). Written to configs/phase8a/<arm>_regions_v2_t<tol>_L<L>.yaml.
--check: load every config, validate it, and print the 18 config hashes (all distinct, none equal to a v1 hash).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

ARMS = ("working_default", "working_default_nolap", "illum_only")
TOLS = (20, 30, 45)
LMINS = (8, 16)
DIR = SRC.ROOT / "configs" / "phase8a"


def name(arm, tol, L):
    return f"{arm}_regions_v2_t{tol}_L{L}"


def names():
    return [name(a, t, L) for a in ARMS for t in TOLS for L in LMINS]


def text(arm, tol, L):
    src = (SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):                 # the header comment only
        k += 1
    body = src[k:]
    out = [f"# {name(arm, tol, L)}: {arm}_regions_v1 with region builder v2 (Phase 8a Part A, parallel; junction-aware",
           f"# coverage, theta_tol {tol} deg, L_min {L}). Only the coverage rule and L_min differ from regions v1. Not adopted."]
    seen = dict(source=0, version=0, L_min=0, sat=0, name=0)
    for ln in body:
        s = ln.strip()
        if s.startswith("name:"):
            ln, seen["name"] = f"name: {name(arm, tol, L)}", 1
        elif s.startswith("source: region_builder_v1"):
            ind = ln[:len(ln) - len(ln.lstrip())]
            ln, seen["source"] = f"{ind}source: region_builder_v2             # region builder v2 (Phase 8a Part A); a loss input only", 1
        elif s.startswith('version: "1.0"'):
            ln, seen["version"] = ln.replace('"1.0"', '"2.0"', 1), 1
        elif s.startswith("L_min:"):
            ln, seen["L_min"] = ln[:len(ln) - len(ln.lstrip())] + f"L_min: {L}", 1
        out.append(ln)
        if s.startswith("sat_threshold:"):
            ind = ln[:len(ln) - len(ln.lstrip())]
            out += [f"{ind}coverage: junction_v2", f"{ind}theta_tol_deg: {float(tol)}", f"{ind}tangent_half_px: 3"]
            seen["sat"] = 1
    if not all(seen.values()):
        raise SystemExit(f"{arm}: template lines not found: {seen}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        DIR.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            for tol in TOLS:
                for L in LMINS:
                    (DIR / f"{name(arm, tol, L)}.yaml").write_text(text(arm, tol, L))
    v1 = {CF.config_hash(CF.load(SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml")) for arm in ARMS}
    hs = {}
    for n in names():
        cfg = CF.load(DIR / f"{n}.yaml")
        cfg.validate()
        b = cfg.policy.regions.builder
        assert (b.coverage, b.h, b.phi, b.version) == ("junction_v2", 0.5, 0.5, "2.0"), n
        hs[n] = CF.config_hash(cfg)
        print(n, hs[n])
    assert len(set(hs.values())) == len(hs) and not set(hs.values()) & v1
    print("18 distinct config hashes, none equal to a v1 hash")


if __name__ == "__main__":
    main()
