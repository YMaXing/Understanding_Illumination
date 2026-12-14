"""Material term, B2 report (any numpy env; reads OUT/work/grades_B.json from mt_grade.py B, the group maps of
mt_b_jobs.py and the solves):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Per arm (cfg3, d) and variant (stored first):
- amir_adnan_023: ||Δ log R|| and call for the 8 handrail-shadow pairs d newly fails (S11, S12, S15-S20 of the stairs
  diagnostic) and the long-range pairs D1, D2.
- adke_neel_083: per oracle tile set (slab / light / dark; members = the listed regions, region 5 split into its slab part
  and its paver piece), the standard deviation over tiles of the per-tile median log R, per channel.
- All eligible pairs: pass / eligible by type and in all.
- False links: annotated m (and b) pairs whose two endpoint patches lie in different stored groups but in one group of the
  variant (patch group = majority group id over the (2r + 1) square). Image-wide.
- Handrail (023): rail-class regions (mt_b_regions) whose pixels share a group with a tread / riser region's pixels.
Writes OUT/B2/b2.md and OUT/B2/b2.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import mt_b_jobs as BJ  # noqa: E402

HANDRAIL = ["t=1794283800994", "t=1794283809638", "t=1794283841251", "t=1794283845261", "t=1794283854311",
            "t=1794283858565", "t=1794283866218", "t=1794283879398"]
MARK = dict(zip(HANDRAIL, ["S11", "S12", "S15", "S16", "S17", "S18", "S19", "S20"]))
LONG = {"t=1795060233174": "D1", "t=1795060243309": "D2"}
TYPES = ["i", "m", "s_random", "d_R", "b"]


def patch_group(g, x, y, r):
    H, W = g.shape
    v = g[max(y - r, 0):min(y + r + 1, H), max(x - r, 0):min(x + r + 1, W)].ravel()
    u, c = np.unique(v, return_counts=True)
    return int(u[c.argmax()])


def main():
    G = json.loads((MT.OUT / "work" / "grades_B.json").read_text())["grades"]
    maps_rec = json.loads((MT.OUT / "work" / "B" / "group_maps.json").read_text())["maps"]
    out, md = {}, ["# B2: linking across thin boundaries (configuration 3 and d; val; information only)", ""]
    for stem in MT.B_STEMS:
        s2 = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")["group_ids"].astype(np.int64)
        names = ["stored"] + [n for n in maps_rec[stem] if n != "stored"]
        gmap = {"stored": s2}
        for n in names[1:]:
            m = maps_rec[stem][n]
            gmap[n] = np.load(m["file"])[m["key"]].astype(np.int64)
            assert MT.sha_arr(gmap[n]) == m["sha256"], f"{stem} {n}: group map differs from the pinned hash"
        pairs = MT.pairs(stem)
        ends = [(p["pair_id"], p["type_code"], (int(round(float(p["A_x"]))), int(round(float(p["A_y"]))), int(p["A_r"])),
                 (int(round(float(p["B_x"]))), int(round(float(p["B_y"]))), int(p["B_r"]))) for p in pairs]
        cls = np.load(MT.OUT / "work" / "B" / f"{stem}_regions.npz")["cls"]
        ent = {}
        for n in names:
            g = gmap[n]
            fl = {"m": [], "b": []}
            for t, ty, A, B in ends:
                if ty not in fl:
                    continue
                a0, b0 = patch_group(s2, *A), patch_group(s2, *B)
                a1, b1 = patch_group(g, *A), patch_group(g, *B)
                if a0 != b0 and a1 == b1:
                    fl[ty].append(t)
            e = dict(n_groups=int(len(np.unique(g))), false_links_m=fl["m"], false_links_b=fl["b"])
            if stem == "amir_adnan_023":
                rail_r = [r for r in range(1, len(cls)) if cls[r] == "rail"]
                tread_groups = set(np.unique(g[np.isin(s2, [r for r in range(1, len(cls)) if cls[r] == "tread"])]).tolist())
                e["rail_regions_with_tread"] = [r for r in rail_r if set(np.unique(g[s2 == r]).tolist()) & tread_groups]
            if stem == "adke_neel_083":
                e["tile_spread"] = {}
            ent[n] = e
        # per arm: grades and tile spreads
        for arm in ("cfg3", "d"):
            for n in names:
                key = f"stored_{arm}" if n == "stored" else f"{arm}/{n}"
                if key not in G[stem]:
                    continue
                gp = G[stem][key]["pairs"]
                cnt = {}
                for t, p in gp.items():
                    if p["eligible"]:
                        c = cnt.setdefault(p["kind"], [0, 0])
                        c[0] += p["passed"]
                        c[1] += 1
                r = dict(by_type=cnt, all=[sum(c[0] for c in cnt.values()), sum(c[1] for c in cnt.values())])
                if stem == "amir_adnan_023":
                    r["handrail"] = {MARK[t]: dict(nR=gp[t]["nR"], call=("pass" if gp[t]["passed"] else "fail") if gp[t]["eligible"] else "not scored")
                                     for t in HANDRAIL}
                    r["long"] = {LONG[t]: dict(nR=gp[t]["nR"], call=("pass" if gp[t]["passed"] else "fail") if gp[t]["eligible"] else "not scored")
                                 for t in LONG}
                if stem == "adke_neel_083":
                    d = MT.stored_run(arm, stem) if n == "stored" else (MT.OUT / "solves" / "B" / arm / n / stem)
                    lR = np.load(d / f"{stem}_optimum.npz")["log_R"].astype(np.float64)
                    H, W = s2.shape
                    slab = BJ.slab_polygon((H, W))
                    yy, xx = np.mgrid[0:H, 0:W]
                    x0, x1, y0, y1 = BJ.PAVER_BOX
                    p5 = (s2 == 5) & ~slab & (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
                    tiles = {"slab": [s2 == 1, (s2 == 5) & ~p5], "light": [s2 == q for q in BJ.SETS_083["light"]],
                             "dark": [s2 == q for q in BJ.SETS_083["dark"]] + [p5]}
                    r["tile_spread"] = {c: np.std([np.median(lR[m], axis=0) for m in ms], axis=0).tolist() for c, ms in tiles.items()}
                out.setdefault(stem, {}).setdefault(arm, {})[n] = r
        out[stem]["groupings"] = ent
        # markdown
        md += [f"## {stem}", "", "| variant | groups | false links m (b) | " + ("rail regions joined to treads |" if stem == "amir_adnan_023" else ""),
               "|---|---|---|" + ("---|" if stem == "amir_adnan_023" else "")]
        for n in names:
            e = ent[n]
            md.append(f"| {n} | {e['n_groups']} | {len(e['false_links_m'])} ({len(e['false_links_b'])}) | "
                      + (f"{e['rail_regions_with_tread'] or '-'} |" if stem == "amir_adnan_023" else ""))
        md += ["", "| arm | variant | " + " | ".join(TYPES) + " | all |", "|" + "---|" * (3 + len(TYPES))]
        for arm in ("cfg3", "d"):
            for n in names:
                r = out[stem][arm].get(n)
                if r:
                    md.append(f"| {arm} | {n} | " + " | ".join(f"{r['by_type'][k][0]} / {r['by_type'][k][1]}" if k in r["by_type"] else "-" for k in TYPES)
                              + f" | {r['all'][0]} / {r['all'][1]} |")
        if stem == "amir_adnan_023":
            md += ["", "Handrail-shadow pairs and long-range pairs: ||Δ log R|| (call)", "",
                   "| arm | variant | " + " | ".join(list(MARK.values()) + list(LONG.values())) + " |", "|" + "---|" * (2 + len(MARK) + len(LONG))]
            for arm in ("cfg3", "d"):
                for n in names:
                    r = out[stem][arm].get(n)
                    if r:
                        cells = [f"{v['nR']:.2f} {'P' if v['call'] == 'pass' else 'F' if v['call'] == 'fail' else '-'}" for v in list(r["handrail"].values()) + list(r["long"].values())]
                        md.append(f"| {arm} | {n} | " + " | ".join(cells) + " |")
        if stem == "adke_neel_083":
            md += ["", "Std over tiles of the per-tile median log R (r g b), per oracle tile set", "", "| arm | variant | slab (2) | light (2) | dark (12) |", "|---|---|---|---|---|"]
            for arm in ("cfg3", "d"):
                for n in names:
                    r = out[stem][arm].get(n)
                    if r:
                        md.append(f"| {arm} | {n} | " + " | ".join(" ".join(f"{x:.2f}" for x in r["tile_spread"][c]) for c in ("slab", "light", "dark")) + " |")
        md.append("")
    (MT.OUT / "B2" / "b2.json").write_text(json.dumps(out, indent=1, default=float))
    (MT.OUT / "B2" / "b2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
