"""Disagreement-set cell tables (texture share; val; information only; no solves; no labels). da3 env, read-only.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_cells.py

One CSV per overlay image, one row per 64 px grid cell (names as on the overlay PNGs), sorted by magenta count. Columns
and definitions: DECISIONS.md, "disagreement-set cell tables" (M = coarse sc4 t90, k 10; sigma 2; w 0.8).
"""
import csv
import json
import string

import numpy as np

import texture_share as T
import texture_share_edges as E
import texture_share_overlays as O
import texture_share_thin as X
from ra_common import Part

SIGMA = 2
OUTD = O.OUTD


def main():
    P = Part("texture_share_cells", "Texture share: disagreement-set cell tables")
    res = T.load_res(P)
    j = json.loads(P.src(T.D / "beta.json", "69dac10", "b0071a7bfa621ece9223026005b6311f1ebbdb209009bf54bbcd5a26517d44a1").read_text())
    summary = {}
    for stem in O.STEMS:
        img, I = T.load_image(stem)
        P.src(img, "canonical image")
        H, W = I.shape[:2]
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = T.masks_for(I, lI, stem)
        M = Ms[X.MAIN]
        Wt = E.weights(stem)
        for a in Wt:
            P.src(Wt[a][0], "weight bundle (read-only)")
        D = (1 - Wt["cfg3"][1] >= O.W_THR) & (1 - Wt["d"][1] < O.W_THR) & M
        L = {}
        for k_, run, bundle in T.ARMS[:2]:  # cfg3, d
            f, _ = T.solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            L[k_] = np.load(f)["log_L"].astype(np.float64)
        hI = T.hp(lI, SIGMA)
        numc = (T.hp(L["cfg3"], SIGMA) * hI).sum(-1)
        numd = (T.hp(L["d"], SIGMA) * hI).sum(-1)
        den = (hI ** 2).sum(-1)
        tot = {"c": numc[M].sum(), "d": numd[M].sum(), "den": den[M].sum()}
        stored = j["images"][stem]["beta"][f"{X.MAIN[0]}|s{SIGMA}|k{X.MAIN[1]}"]
        assert abs(tot["c"] / tot["den"] - stored["cfg3"]) < 1e-12 and abs(tot["d"] / tot["den"] - stored["d"]) < 1e-12, stem
        nD = int(D.sum())
        rows = []
        for ci, x0 in enumerate(range(0, W, O.G)):
            for ri, y0 in enumerate(range(0, H, O.G)):
                x1, y1 = min(x0 + O.G, W) - 1, min(y0 + O.G, H) - 1
                sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
                m, d = M[sl], D[sl]
                nc, nd, de = numc[sl][m].sum(), numd[sl][m].sum(), den[sl][m].sum()
                ncD, ndD, deD = numc[sl][d].sum(), numd[sl][d].sum(), den[sl][d].sum()
                rows.append(dict(cell=f"{string.ascii_uppercase[ci]}{ri + 1}", x0=x0, x1=x1, y0=y0, y1=y1,
                                 magenta_px=int(d.sum()), share_of_D=d.sum() / nD, M_px=int(m.sum()),
                                 num_cfg3=nc, num_d=nd, den=de,
                                 share_num_cfg3=nc / tot["c"], share_num_d=nd / tot["d"], share_den=de / tot["den"],
                                 beta_cell_cfg3=(nc / de if de > 0 else ""), beta_cell_d=(nd / de if de > 0 else ""),
                                 contrib_d_minus_cfg3=(nd - nc) / tot["den"],
                                 num_cfg3_D=ncD, num_d_D=ndD, den_D=deD, contrib_d_minus_cfg3_D=(ndD - ncD) / tot["den"],
                                 _ci=ci, _ri=ri))
        assert abs(sum(r["contrib_d_minus_cfg3"] for r in rows) - (stored["d"] - stored["cfg3"])) < 1e-12
        assert sum(r["magenta_px"] for r in rows) == nD
        rows.sort(key=lambda r: (-r["magenta_px"], r["_ri"], r["_ci"]))
        cols = [k for k in rows[0] if not k.startswith("_")]
        out = OUTD / f"{stem}_cells_w0.8.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for r in rows:
                w.writerow([(f"{r[c]:.6g}" if isinstance(r[c], float) else r[c]) for c in cols])
        top10 = rows[:10]
        summary[stem] = dict(n_D=nD, n_cells=len(rows), cells_with_D=sum(r["magenta_px"] > 0 for r in rows),
                             top10_share_of_D=float(sum(r["share_of_D"] for r in top10)),
                             top10_contrib_d_minus_cfg3=float(sum(r["contrib_d_minus_cfg3"] for r in top10)),
                             all_D_contrib_d_minus_cfg3=float(sum(r["contrib_d_minus_cfg3_D"] for r in rows)),
                             stored_d_minus_cfg3=stored["d"] - stored["cfg3"])
        print(stem, json.dumps(summary[stem]), flush=True)
    (OUTD / "cells_summary.json").write_text(json.dumps(summary, indent=1))
    P.write()


if __name__ == "__main__":
    main()
