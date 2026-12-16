"""Region-linking sizing, step 2 (metrics env, the evaluator read-only; no solves; information only):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Inputs: the stored configuration 3 (batch_cfg3 workdir), d and c (pipeline-study runs) solves of the 19 val images
(taiwei_cui_084 excluded), the review CSVs, step 1's link groups and angle classes (mt_sizing_link.py), and the B2
grades (OUT/work/grades_B.json) for the calibration.

Per image and arm, every pair is scored by the evaluator itself (core.pair_metrics.measure_pred + judge at tau 0.30;
eligible = no exclusions, pass = pass_wide). Gate: the calls equal the review CSV on every pair.
Endpoint region = the majority configuration-3 region (= group; d and c share it) over the endpoint's (2r + 1) patch,
centred on the evaluator's own pair geometry.
1. Recall proxy (shadow pairs i and distant same-material pairs d_R): for each eligible failing pair whose endpoints lie
   in different regions, per grid cell (statistic median or 95th percentile; region erosion 0 / 3 / 6 px, i.e. the
   region's pixels whose Euclidean distance to its outside is > k): offset = level(region A) - level(region B) per
   channel of the arm's log R; region B's log R is shifted by it (the whole region), and the pair is re-scored with the
   same evaluator call. An eroded region with no pixels gives no level: the pair counts as not passing in that cell.
2. Calibration: amir_adnan_023 and adke_neel_083, predicted gain (pairs passing after offset removal) beside the B2
   oracle gains (023: the 93-region oracle; 083: the pixel oracle at k 0 / 3 / 6), per arm (configuration 3, d), both
   for the i + d_R pairs and for all eligible pairs.
3. Precision proxy (material pairs m): for each m pair whose endpoints lie in different regions, does the B2 automatic
   linking test (regions_v5.ratio_link at x 1 / 1.5 / 2 / 3) put the two regions in one group? Regions and groups are
   arm-independent (r_frozen), so the answer is the same for every arm; reported once per pair, with its Study 1 class.
4. Per-pair CSV.
Writes OUT/sizing/pairs.csv, summary.md, summary.json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

CP = PP.REPO
sys.path.insert(0, str(CP / "metrics"))
from core import api as API  # noqa: E402
from core import pair_metrics as PM  # noqa: E402

TAU = 0.30
ARMS = {"cfg3": None, "d": "d_soft_conf.g_none.r_frozen", "c": "c_disc_conf.g_none.r_frozen"}
STATS = ("median", "p95")
EROS = (0, 3, 6)
CELLS = [f"{s}_e{k}" for s in STATS for k in EROS]
KS = ("k1", "k1.5", "k2", "k3")
SAME_R = ("i", "d_R")


def arm_logR(arm, stem):
    d = MT.stored_run("cfg3", stem) if arm == "cfg3" else MT.PS / "runs" / ARMS[arm] / stem
    return np.load(d / f"{stem}_optimum.npz")["log_R"].astype(np.float64)


def patch_region(s2, x, y, r):
    H, W = s2.shape
    v = s2[max(y - r, 0):min(y + r + 1, H), max(x - r, 0):min(x + r + 1, W)].ravel()
    u, c = np.unique(v, return_counts=True)
    return int(u[c.argmax()])


class Levels:
    """Per arm: region log R levels per grid cell, computed on demand."""

    def __init__(self, s2, lR):
        from scipy import ndimage as ndi
        self.s2, self.lR, self.ndi = s2, lR, ndi
        self.sl = ndi.find_objects(s2)
        self.cache = {}

    def get(self, r, stat, k):
        key = (r, stat, k)
        if key not in self.cache:
            sl = self.sl[r - 1]
            m = self.s2[sl] == r
            if k:
                m = self.ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] > k
            v = self.lR[sl][m]
            self.cache[key] = None if not len(v) else (np.median(v, axis=0) if stat == "median" else np.percentile(v, 95, axis=0))
        return self.cache[key]


def judge(S, lR, cfg):
    rec, _ = PM.measure_pred(S, lR)
    j = PM.judge(rec, TAU, cfg)
    return rec, (not j["exclusions"]), bool(j["pass_wide"])


def main():
    link = json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text())
    stems = sorted(link)
    assert "taiwei_cui_084" not in stems and len(stems) == 19, stems
    rows, gate_bad = [], []
    for stem in stems:
        MT.split_guard(stem)
        G = API.Grader("val", images=[stem])
        cfg = G.cfg
        statics = {str(S["pair"]["id"]): S for S in G.images[stem]["statics"]}
        z = np.load(MT.OUT / "sizing" / "work" / f"{stem}_link.npz")
        s2 = z["s2"].astype(np.int64)
        groups = {k: z[f"groups_{k}"] for k in KS}
        ang = link[stem]["angle"]
        csvp = {p["pair_id"]: p for p in MT.pairs(stem)}
        assert set(csvp) <= set(statics), f"{stem}: review CSV pairs missing from the evaluator"
        ends = {}
        for t in csvp:                                     # endpoint patches: the evaluator's own pair geometry
            A, B = statics[t]["pair"]["A"], statics[t]["pair"]["B"]
            ends[t] = (patch_region(s2, int(A["x"]), int(A["y"]), int(A["r"])), patch_region(s2, int(B["x"]), int(B["y"]), int(B["r"])))
        for arm in ARMS:
            lR = arm_logR(arm, stem)
            L = Levels(s2, lR)
            for t, p in csvp.items():
                ty = p["type_code"]
                if ty not in SAME_R + ("m",):
                    continue
                S = statics[t]
                rec, elig, ok = judge(S, lR, cfg)
                call = "not scored" if not elig else ("pass" if ok else "fail")
                if call != p[f"{arm}_call_tau0.30"]:
                    gate_bad.append(f"{stem} {arm} {t} {call} vs {p[f'{arm}_call_tau0.30']}")
                ra, rb = ends[t]
                cross = ra != rb
                row = dict(image=stem, pair_id=t, type=ty, arm=arm, eligible=elig, failed=bool(elig and not ok),
                           cross_region=cross, region_a=ra, region_b=rb, E=rec.get("E"))
                for c in CELLS:
                    row[f"pass_after_offset_{c}"] = ""
                if ty in SAME_R and elig and not ok and cross:
                    for s in STATS:
                        for k in EROS:
                            la, lb = L.get(ra, s, k), L.get(rb, s, k)
                            if la is None or lb is None:
                                row[f"pass_after_offset_{s}_e{k}"] = False
                                continue
                            l2 = lR.copy()
                            l2[s2 == rb] += la - lb
                            _, e2, ok2 = judge(S, l2, cfg)
                            row[f"pass_after_offset_{s}_e{k}"] = bool(e2 and ok2)
                for k in KS:
                    row[f"would_link_{k}"] = bool(groups[k][ra] == groups[k][rb]) if cross else ""
                row["angle_class"] = ang.get(t, {}).get("cls", "") if ty == "m" else ""
                rows.append(row)
        print(stem, "done", flush=True)
    print("gate differences:", len(gate_bad))
    if gate_bad:
        for b in gate_bad[:20]:
            print("  ", b)
        raise SystemExit("gate failed: nothing written")
    od = MT.OUT / "sizing"
    keys = list(rows[0])
    with open(od / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    # ---- summaries
    S = dict(recall={}, precision={}, calibration={})
    md = ["# Region-linking sizing (val, 19 images without taiwei_cui_084; information only; no solves)", ""]
    md += ["## 1. Recall proxy: failing same-R pairs (i + d_R), cross-region, passing after offset removal", "",
           "| image | arm | failing | cross-region | " + " | ".join(CELLS) + " |", "|" + "---|" * (4 + len(CELLS))]
    tot = {a: dict(failing=0, cross=0, **{c: 0 for c in CELLS}) for a in ARMS}
    for stem in stems:
        for arm in ARMS:
            rr = [r for r in rows if r["image"] == stem and r["arm"] == arm and r["type"] in SAME_R and r["failed"]]
            e = dict(failing=len(rr), cross=sum(r["cross_region"] for r in rr),
                     **{c: sum(r[f"pass_after_offset_{c}"] is True for r in rr) for c in CELLS})
            S["recall"].setdefault(stem, {})[arm] = e
            for k, v in e.items():
                tot[arm][k] += v
            md.append(f"| {stem} | {arm} | {e['failing']} | {e['cross']} | " + " | ".join(str(e[c]) for c in CELLS) + " |")
    for arm in ARMS:
        md.append(f"| **total** | {arm} | {tot[arm]['failing']} | {tot[arm]['cross']} | " + " | ".join(str(tot[arm][c]) for c in CELLS) + " |")
    S["recall"]["total"] = tot
    # calibration
    GB = json.loads((MT.OUT / "work" / "grades_B.json").read_text())["grades"]
    orc = {"amir_adnan_023": ["oracle"], "adke_neel_083": ["oracle_k0", "oracle_k3", "oracle_k6"]}
    md += ["", "## 2. Calibration against the B2 oracle", "",
           "Oracle gain = eligible passes (oracle solve) − eligible passes (stored solve), on the i + d_R pairs and on all eligible pairs. "
           "Predicted gain = pairs passing after offset removal. Difference = predicted − oracle (i + d_R).", "",
           "| image | arm | oracle | oracle gain i+d_R | oracle gain all | " + " | ".join(f"pred {c} (diff)" for c in CELLS) + " |",
           "|" + "---|" * (5 + len(CELLS))]
    for stem, onames in orc.items():
        for arm in ("cfg3", "d"):
            g0 = GB[stem][f"stored_{arm}"]["pairs"]
            for on in onames:
                g1 = GB[stem][f"{arm}/{on}"]["pairs"]
                cnt = lambda g, kinds=None: sum(1 for p in g.values() if p["eligible"] and p["passed"] and (kinds is None or p["kind"] in kinds))
                gs, ga = cnt(g1, SAME_R) - cnt(g0, SAME_R), cnt(g1) - cnt(g0)
                pred = S["recall"][stem][arm]
                S["calibration"].setdefault(stem, {}).setdefault(arm, {})[on] = dict(oracle_gain_iDR=gs, oracle_gain_all=ga,
                                                                                    pred={c: pred[c] for c in CELLS},
                                                                                    diff={c: pred[c] - gs for c in CELLS})
                md.append(f"| {stem} | {arm} | {on} | {gs:+d} | {ga:+d} | " + " | ".join(f"{pred[c]} ({pred[c] - gs:+d})" for c in CELLS) + " |")
    # precision
    md += ["", "## 3. Precision proxy: cross-region m pairs the B2 linking test would join (arm-independent)", "",
           "| image | cross-region m pairs (lightness-like) | " + " | ".join(f"joined {k} (lightness-like)" for k in KS) + " |",
           "|" + "---|" * (2 + len(KS))]
    pt = dict(cross=0, cross_light=0, **{k: 0 for k in KS}, **{f"{k}_light": 0 for k in KS})
    for stem in stems:
        rr = [r for r in rows if r["image"] == stem and r["arm"] == "cfg3" and r["type"] == "m" and r["cross_region"]]
        e = dict(cross=len(rr), cross_light=sum(r["angle_class"] == "lightness" for r in rr),
                 **{k: sum(r[f"would_link_{k}"] is True for r in rr) for k in KS},
                 **{f"{k}_light": sum(r[f"would_link_{k}"] is True and r["angle_class"] == "lightness" for r in rr) for k in KS})
        S["precision"][stem] = e
        for k, v in e.items():
            pt[k] += v
        md.append(f"| {stem} | {e['cross']} ({e['cross_light']}) | " + " | ".join(f"{e[k]} ({e[k + '_light']})" for k in KS) + " |")
    md.append(f"| **total** | {pt['cross']} ({pt['cross_light']}) | " + " | ".join(f"{pt[k]} ({pt[k + '_light']})" for k in KS) + " |")
    S["precision"]["total"] = pt
    S["gate_differences"] = 0
    (od / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (od / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
