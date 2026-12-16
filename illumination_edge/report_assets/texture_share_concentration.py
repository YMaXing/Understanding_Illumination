"""Concentration of the d - cfg3 gap by cell (texture share; val; no labels; no solves). Reads only the cell CSVs
(texture_share_cells.py, 10071cf). Any python 3.

    python3 texture_share_concentration.py

Per image: cells sorted by contrib_d_minus_cfg3_D, most negative first; contribution share = contrib / the image's
sum of contrib_d_minus_cfg3_D (so shares of cells that add to the gap are positive); the number of cells at which the
cumulative share first reaches 50 % and 80 %; the top 15 cells with contribution share and magenta share (share_of_D).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from pathlib import Path

D = PP.root("report_assets") / "texture_share" / "disagreement_overlays"
STEMS = ("acharya_mrudula_039", "gade_surabhi_008", "visaria_keval_069", "gade_surabhi_013", "visaria_keval_017")
SHA = {"acharya_mrudula_039": "a8db0e91f4a7acbb627c12eac6746037efe97379b7d270312096c38093c264e8",
       "gade_surabhi_008": "c14dd4142b82e7823acadb27499fd9ab81768670fe9318ba63f6f3f2aa9346a8",
       "visaria_keval_069": "3987d7a9d070dbd417cc803d0eb94c42ec45b3d9d115aed75eb5e7a3536f7154",
       "gade_surabhi_013": "466792f27b8c708219c1aacffdad40c6abb27f8a9c4d057cc5b4e3e3a914e5aa",
       "visaria_keval_017": "9f5dc771e3a90cc1837b622619a06a3e7d9d891f55cc529b24c791cf1048e37c"}


def main():
    out, L = {}, ["# Concentration of the d − cfg3 gap by cell (disagreement set, w 0.8; σ 2; no labels)", "",
                  "Cells sorted by contrib_d_minus_cfg3_D, most negative first. Contribution share = the cell's contrib_d_minus_cfg3_D "
                  "over the image's sum (positive = adds to the gap). Magenta share = share_of_D.", ""]
    for stem in STEMS:
        f = D / f"{stem}_cells_w0.8.csv"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA[stem], stem
        rows = list(csv.DictReader(open(f)))
        for r in rows:
            r["c"] = float(r["contrib_d_minus_cfg3_D"])
            r["m"] = float(r["share_of_D"])
        tot = sum(r["c"] for r in rows)
        rows.sort(key=lambda r: r["c"])
        cum, n50, n80 = 0.0, None, None
        for i, r in enumerate(rows, 1):
            r["s"] = r["c"] / tot
            cum += r["s"]
            r["cum"] = cum
            if n50 is None and cum >= 0.5:
                n50 = i
            if n80 is None and cum >= 0.8:
                n80 = i
        n_add = sum(r["c"] < 0 for r in rows)
        n_with = sum(int(r["magenta_px"]) > 0 for r in rows)
        out[stem] = dict(total=tot, n50=n50, n80=n80, cells=len(rows), cells_with_D=n_with, cells_adding=n_add,
                         peak_cum=max(r["cum"] for r in rows),
                         top15=[dict(cell=r["cell"], contrib=r["c"], contrib_share=r["s"], cum_share=r["cum"], magenta_share=r["m"],
                                     magenta_px=int(r["magenta_px"])) for r in rows[:15]])
        L += [f"## {stem}", "",
              f"Disagreement-set contribution {tot:+.4f}. Cells to 50 %: {n50}; to 80 %: {n80} (of {n_with} cells with magenta, "
              f"{len(rows)} in all; {n_add} cells add to the gap; the cumulative share peaks at {100 * out[stem]['peak_cum']:.1f} %).", "",
              "| rank | cell | contribution share | cumulative | magenta share |", "|---|---|---|---|---|"]
        for i, t in enumerate(out[stem]["top15"], 1):
            L.append(f"| {i} | {t['cell']} | {100 * t['contrib_share']:.1f} % | {100 * t['cum_share']:.1f} % | {100 * t['magenta_share']:.1f} % |")
        L.append("")
    (D / "concentration.json").write_text(json.dumps(out, indent=1))
    (D / "concentration.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
