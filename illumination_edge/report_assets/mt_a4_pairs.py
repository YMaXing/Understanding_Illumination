"""Material term, A4 part 2: pair calls that change against the stored configuration-3 solve (any numpy env; reads
OUT/work/grades_A4.json from mt_grade.py A4 and OUT/work/A4/<stem>_cf.npz):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Per image and variant: every eligible pair whose call changes (stored cfg3 -> variant), with E before / after. For the band
variants (band3 / band6 / band12 / band6_nomat), shadow pairs (types i, s_random) are marked "IN BAND" when either
endpoint's patch (the (2r + 1) square around the patch centre) overlaps that variant's outline band, since the band also
covers each object's cast shadow at its base. Also pass / eligible per variant. Writes OUT/A4/part2_pairs.md and .json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

STEMS = ("amir_adnan_037", "acharya_mrudula_079", "gade_surabhi_008")
VARIANTS = ("band3", "band6", "band12", "nomat", "band6_nomat")


def patch_hits(mask, x, y, r):
    H, W = mask.shape
    return bool(mask[max(y - r, 0):min(y + r + 1, H), max(x - r, 0):min(x + r + 1, W)].any())


def main():
    G = json.loads((MT.OUT / "work" / "grades_A4.json").read_text())["grades"]
    md = ["# A4 part 2: pair calls that change against the stored configuration-3 solve (tau 0.30)", ""]
    out = {}
    for stem in STEMS:
        cf = np.load(MT.OUT / "work" / "A4" / f"{stem}_cf.npz")
        geo = {p["pair_id"]: p for p in MT.pairs(stem)}
        g0 = G[stem]["stored_cfg3"]["pairs"]
        n0 = sum(p["passed"] for p in g0.values() if p["eligible"]), sum(p["eligible"] for p in g0.values())
        md += [f"## {stem} (stored cfg3: {n0[0]} / {n0[1]} eligible pass; stored d: "
               f"{sum(p['passed'] for p in G[stem]['stored_d']['pairs'].values() if p['eligible'])} / {n0[1]})", ""]
        for v in VARIANTS:
            g = G[stem][v]["pairs"]
            band = cf[f"band{v.split('_')[0].replace('band', '')}"] if v.startswith("band") else None
            ch = []
            for t, p in g.items():
                if not p["eligible"] or p["passed"] == g0[t]["passed"]:
                    continue
                q = geo[t]
                inb = None
                if band is not None and (p["kind"] == "i" or p["kind"].startswith("s")):
                    inb = patch_hits(band, int(round(float(q["A_x"]))), int(round(float(q["A_y"]))), int(q["A_r"])) or \
                        patch_hits(band, int(round(float(q["B_x"]))), int(round(float(q["B_y"]))), int(q["B_r"]))
                ch.append(dict(t=t, kind=p["kind"], now="pass" if p["passed"] else "fail", E0=g0[t]["E"], E=p["E"], in_band=inb))
            n = sum(p["passed"] for p in g.values() if p["eligible"]), sum(p["eligible"] for p in g.values())
            out.setdefault(stem, {})[v] = dict(pass_eligible=n, changed=ch)
            txt = "; ".join(f"{c['kind']} {c['t']} now {c['now']} (E {c['E0']:.3f} -> {c['E']:.3f})" + (" **IN BAND**" if c["in_band"] else "")
                            for c in ch) or "no change"
            md.append(f"- {v}: {n[0]} / {n[1]}. {txt}")
        md.append("")
    (MT.OUT / "A4" / "part2_pairs.json").write_text(json.dumps(out, indent=1, default=float))
    (MT.OUT / "A4" / "part2_pairs.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
