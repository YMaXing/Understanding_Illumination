"""Semantic class boundaries as material edges, step 4 job list (owner 2026-12-15; information only; val only; any numpy
+ scipy env; no solve):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> [cell ...]

Cells = variant x score threshold (semantic_common); by default every cell that met the go rule in step 3
(OUT/semantic/check/check.json GO), or the cells named on the command line. Per cell and image, configuration 3 (stored
bundle and solver settings, mt_solve.py):
  a. split       every stored region (group_ids) is split by the cell's label map (semantic_common.split_regions:
                 within a region the largest label piece keeps the id, other pieces >= 50 px become new regions, pieces
                 under 50 px stay with their parent); every other input as stored (eligible mask unchanged, as in B2
                 and the object-mask splits);
  b. split_edge  a, and the smoothness weight recomputed in a +-2 px band along the cell's class boundaries
                 (semantic_common.band: pixels within 2 px of a boundary pixel) with the illumination-edge term switched
                 off and the geometric term as stored: w = w_geom_term in the band, the stored w elsewhere. The stored
                 bundle's w equals w_illum_term x w_geom_term (asserted, 1e-6), and configuration 3's w_geom_term is
                 1 everywhere (geometry_term false), so the band gets full smoothness.
Reuse: a whose split equals the stored map reuses the stored solve; b whose w equals the stored w reuses a's solve (or
the stored solve when a does). Writes OUT/semantic/work/<cell>/<stem>.npz (regions, w), OUT/semantic/work/jobs.json and
plan.json (per cell, sub-variant and image: reuse, new regions, pixels moved, band pixels, pixels whose w changes).
Solve-time estimate: the object-mask solves' mean wall time per solve (21.1 s over 72; GPU shared then too).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import semantic_common as SC  # noqa: E402

SEC_PER_SOLVE = 21.1


def main():
    chk = json.loads((SC.SEM / "check" / "check.json").read_text())
    cells = sys.argv[1:] or [c for c, e in chk["cells"].items() if e["GO"]]
    wd = SC.SEM / "work"
    jobs, plan = [], {}
    for stem in SC.stems():
        cache = SC.load(stem)
        lin = MT.load_linear(stem)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        groups, w = b["group_ids"].astype(np.int64), b["w"]
        assert np.abs(w - b["w_illum_term"] * b["w_geom_term"]).max() <= 1e-6, stem
        for cell in cells:
            v, t = cell.rsplit("_t", 1)
            lab, _ = SC.label_map(stem, float(t), v, lin=lin, cache=cache)
            new, info = SC.split_regions(groups, lab)
            bd = SC.band(lab)
            wb = np.where(bd, b["w_geom_term"], w).astype(w.dtype)
            same_a = bool(np.array_equal(new, groups))
            same_w = bool(np.array_equal(wb, w))
            rec = dict(a=dict(reuse="stored" if same_a else None, **info, n_regions_stored=int(len(np.unique(groups))),
                              n_regions_new=int(len(np.unique(new))), map_sha256=MT.sha_arr(new.astype(np.int32))),
                       b=dict(reuse=("stored" if same_a else "a") if same_w else None, band_px=int(bd.sum()),
                              w_changed_px=int((wb != w).sum()), w_sha256=MT.sha_arr(wb)))
            plan.setdefault(cell, {})[stem] = rec
            if same_a and same_w:
                continue
            (wd / cell).mkdir(parents=True, exist_ok=True)
            f = wd / cell / f"{stem}.npz"
            np.savez_compressed(f, regions=new.astype(np.int32), w=wb)
            base = dict(stem=stem, arm="cfg3", q=0.95, lam=1.0, eligible=None)
            if not same_a:
                jobs.append(dict(base, name=f"{cell}_split/{stem}", regions=[str(f), "regions"], w=None,
                                 out=str(SC.SEM / "solves" / f"{cell}_split" / stem)))
            if not same_w:
                jobs.append(dict(base, name=f"{cell}_split_edge/{stem}", regions=None if same_a else [str(f), "regions"], w=[str(f), "w"],
                                 out=str(SC.SEM / "solves" / f"{cell}_split_edge" / stem)))
        print(stem, "planned", flush=True)
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (wd / "plan.json").write_text(json.dumps(dict(cells=cells, sec_per_solve=SEC_PER_SOLVE, plan=plan), indent=1))
    print("cells", cells)
    for cell in cells:
        n = [j for j in jobs if j["name"].startswith(cell + "_")]
        print(cell, "solves", len(n), "reuse a", [s for s, r in plan[cell].items() if r["a"]["reuse"]],
              "reuse b", [s for s, r in plan[cell].items() if r["b"]["reuse"]])
    print(f"total solves {len(jobs)}, estimated GPU {len(jobs) * SEC_PER_SOLVE / 60:.0f} min (+ ~2 min compile)")


if __name__ == "__main__":
    main()
