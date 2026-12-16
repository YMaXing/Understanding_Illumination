#!/usr/bin/env python3
"""Region building and linking: failure-mode analysis (METRICS.md "Region building and linking: failure-mode analysis";
ANALYSIS ONLY; TRAIN ONLY). Grader env:

    training/grade.sh tools/region_failure.py build     # per-pair group / region / unit ids under frozen, cand, candlink
    training/grade.sh tools/region_failure.py proxy     # item 1: proxy validation against solved outcomes

Never reads a val grade: every rows.json is filtered to train stems at load. Builds no bundle, solves nothing; writes
only training/outputs/region_failure/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

PROJ = PP.root("project")  # project folder (project_paths.py)
SHARED = PP.root("pipeline_study")
OUT = CM.OUT / "region_failure"
MAPS = {"frozen": "a_cfg3.g_none.r_frozen", "cand": "a_cfg3.g_none.r_cand", "candlink": "a_cfg3.g_none.r_candlink"}
KINDS = ("i", "m", "d_R")
TS, T0 = 0.30, 0.10
B, SEED = 10000, 0
VALID = {"rerank60": (SHARED / "eval" / "stage1_rerank60" / "rows.json", ("d_soft_conf.g_none.r_frozen", "a_cfg3.snapshot20k")),
         "stage4": (SHARED / "eval" / "stage4" / "rows.json",
                    tuple(f"d_soft_conf.g_{g}.r_{v}" for g in ("none", "depth") for v in ("frozen", "cand", "candlink")))}


def train_stems():
    st = CM.split_table()
    return sorted(s for s, r in st.items() if r["split"] == "train")


def load_rows(path, runs):
    """{run: {stem: rows}} for train stems only (val rows are dropped before anything is looked at)."""
    tr = set(train_stems())
    R = json.loads(Path(path).read_text())
    out = {r: {s: v for s, v in R[r].items() if s in tr} for r in runs}
    del R
    return out


def majority(lab, elig, e):
    H, W = lab.shape
    r, x, y = int(e["r"]), int(e["x"]), int(e["y"])
    ys, xs = slice(max(y - r, 0), min(y + r + 1, H)), slice(max(x - r, 0), min(x + r + 1, W))
    v = lab[ys, xs]
    if elig is not None:
        v = v[elig[ys, xs]]
    v = v.ravel()
    if not v.size:
        return None
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])


def relation(ga, gb):
    return "none" if (ga is None or gb is None) else ("same" if ga == gb else "different")


def right(kind, rel):
    return rel == "same" if kind in ("i", "d_R") else rel != "same"


# ---------------------------------------------------------------- build
def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    stems = train_stems()
    base = load_rows(*VALID["rerank60"])["d_soft_conf.g_none.r_frozen"]
    if sorted(base) != stems:
        raise SystemExit("rerank60 rows do not cover the 60 train stems")
    br = CM.bundle_reader()
    P = []
    for s in stems:
        ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
        maps = {}
        for v, bid in MAPS.items():
            b = br.read_bundle(SHARED / "bundles" / bid, s)
            r = b["region"]
            el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
            maps[v] = dict(g=b["group_ids"].astype(np.int64), el=el, s2=r["s2"].astype(np.int64), s1=r["s1_units"].astype(np.int64))
        for row in base[s]:
            if row["kind"] not in KINDS:
                continue
            p = ann[row["id"]]
            rec = dict(image=s, id=row["id"], kind=row["kind"], A=p["A"], B=p["B"],
                       el030=row["el0.30"], el010=row["el0.10"], set=CM.split_table()[s]["set"], glossy=bool(CM.split_table()[s].get("glossy_pool")))
            for v, m in maps.items():
                ga, gb = majority(m["g"], m["el"], p["A"]), majority(m["g"], m["el"], p["B"])
                rec[f"g_{v}"] = [ga, gb]
                rec[f"rel_{v}"] = relation(ga, gb)
                rec[f"s2_{v}"] = [majority(m["s2"], m["el"], p["A"]), majority(m["s2"], m["el"], p["B"])]
                rec[f"s1_{v}"] = [majority(m["s1"], None, p["A"]), majority(m["s1"], None, p["B"])]
            P.append(rec)
    (OUT / "pairs.json").write_text(json.dumps(P))
    print(len(P), "pairs on", len(stems), "train images")


def load_pairs():
    return json.loads((OUT / "pairs.json").read_text())


# ---------------------------------------------------------------- bootstrap helpers
def counts_matrix(n):
    idx = np.random.default_rng(SEED).integers(0, n, (B, n))
    C = np.zeros((B, n))
    for b in range(B):
        C[b] = np.bincount(idx[b], minlength=n)
    return C


def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def ci(x):
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(f, [2.5, 97.5])] if len(f) else [None, None]


class Boot:
    def __init__(self, P, images, cols):
        pos = {s: n for n, s in enumerate(images)}
        A = np.zeros((len(images), len(cols)))
        for p in P:
            n = pos.get(p["image"])
            if n is None:
                continue
            for j, f in enumerate(cols.values()):
                A[n, j] += f(p)
        self.A, self.S, self.Sb = A, A.sum(0), counts_matrix(len(images)) @ A
        self.ix = {c: j for j, c in enumerate(cols)}

    def stat(self, fn):
        g0, gb = (lambda c: self.S[self.ix[c]]), (lambda c: self.Sb[:, self.ix[c]])
        v = fn(g0)
        return dict(value=None if not np.isfinite(v) else float(v), ci=ci(fn(gb)))

    def n(self, c):
        return int(self.S[self.ix[c]])


def fmt(d, nd=1, sign=False):
    if d["value"] is None:
        return "n/a"
    f = (lambda x: f"{x:+.{nd}f}") if sign else (lambda x: f"{x:.{nd}f}")
    return f(d["value"]) + (f" [{f(d['ci'][0])}, {f(d['ci'][1])}]" if d["ci"][0] is not None else "")


# ---------------------------------------------------------------- item 1
def validate(P, outcome, images, rel_key, t=TS):
    """Pass rate by kind x relation; Δpass right − wrong; phi; share of failing pairs with a wrong relation.
    outcome: {(image, id): fail bool} for this run."""
    Q = [p for p in P if p["image"] in set(images) and p[f"el{int(round(t * 100)):03d}"] and (p["image"], p["id"]) in outcome]
    cols = {}
    for k in KINDS:
        for rel in ("same", "different", "none"):
            cols[f"{k}|{rel}|n"] = lambda p, k=k, rel=rel: float(p["kind"] == k and p[rel_key] == rel)
            cols[f"{k}|{rel}|pass"] = lambda p, k=k, rel=rel: float(p["kind"] == k and p[rel_key] == rel and not outcome[(p["image"], p["id"])])
        for rt in (True, False):
            cols[f"{k}|{rt}|n"] = lambda p, k=k, rt=rt: float(p["kind"] == k and right(k, p[rel_key]) == rt)
            cols[f"{k}|{rt}|pass"] = lambda p, k=k, rt=rt: float(p["kind"] == k and right(k, p[rel_key]) == rt and not outcome[(p["image"], p["id"])])
    Bt = Boot(Q, images, cols)
    res = {}
    for k in KINDS:
        r = {}
        for rel in ("same", "different", "none"):
            r[rel] = dict(n=Bt.n(f"{k}|{rel}|n"), pass_rate=Bt.stat(lambda G, k=k, rel=rel: 100 * div(G(f"{k}|{rel}|pass"), G(f"{k}|{rel}|n"))))
        pr = lambda rt, k=k: (lambda G: 100 * div(G(f"{k}|{rt}|pass"), G(f"{k}|{rt}|n")))
        r["right"] = dict(n=Bt.n(f"{k}|True|n"), pass_rate=Bt.stat(pr(True)))
        r["wrong"] = dict(n=Bt.n(f"{k}|False|n"), pass_rate=Bt.stat(pr(False)))
        r["dpass"] = Bt.stat(lambda G, k=k: pr(True)(G) - pr(False)(G))
        a, b_ = Bt.n(f"{k}|True|pass"), Bt.n(f"{k}|True|n") - Bt.n(f"{k}|True|pass")
        c, d = Bt.n(f"{k}|False|pass"), Bt.n(f"{k}|False|n") - Bt.n(f"{k}|False|pass")
        den = np.sqrt(float((a + b_) * (c + d) * (a + c) * (b_ + d)))
        r["phi"] = float((a * d - b_ * c) / den) if den > 0 else None
        r["fail_wrong_share"] = 100 * d / (b_ + d) if (b_ + d) else None
        res[k] = r
    return res


def cmd_proxy(a):
    P = load_pairs()
    stems = train_stems()
    screen = sorted(json.loads((CM.EDGE / "configs" / "pipeline_study" / "imagesets.json").read_text())["sets"]["screen12"])
    V = {}
    R60 = load_rows(*VALID["rerank60"])
    R4 = load_rows(*VALID["stage4"])
    oc = lambda rows, t=TS: {(s, r["id"]): bool(r[f"fail{t:.2f}"]) for s, rr in rows.items() for r in rr}
    L = ["# Region failure-mode analysis, item 1: group-relation proxy vs solved outcomes (train only, τ* 0.30)", "",
         "Pass rate in % [95% image-bootstrap CI, 10,000, seed 0]. Right relation: i and d same group; m not same.", ""]
    jobs = [("frozen map, 60 images, d_soft_conf frozen solve", "rel_frozen", oc(R60["d_soft_conf.g_none.r_frozen"]), stems),
            ("frozen map, 60 images, configuration 3 (20k snapshot)", "rel_frozen", oc(R60["a_cfg3.snapshot20k"]), stems)]
    for g in ("none", "depth"):
        for v in ("frozen", "cand", "candlink"):
            jobs.append((f"{v} map, 12 images, d_soft_conf.g_{g}.r_{v} solve", f"rel_{v}", oc(R4[f"d_soft_conf.g_{g}.r_{v}"]), screen))
    L += ["| validation | type | same: n, pass | different: n, pass | none: n, pass | right − wrong (Δpass) | phi | failing pairs with wrong relation |",
          "|---|---|---|---|---|---|---|---|"]
    for name, rk, o, ims in jobs:
        r = validate(P, o, ims, rk)
        V[name] = r
        for k in KINDS:
            x = r[k]
            c = lambda rel: f"{x[rel]['n']}, {fmt(x[rel]['pass_rate'])}"
            L.append(f"| {name} | {k} | {c('same')} | {c('different')} | {c('none')} | {fmt(x['dpass'], 1, True)} | "
                     f"{'n/a' if x['phi'] is None else format(x['phi'], '.2f')} | {'n/a' if x['fail_wrong_share'] is None else format(x['fail_wrong_share'], '.1f')} % |")
    # paired on the 12: pairs whose rightness changes frozen -> cand / candlink, change in pass
    L += ["", "## Paired on the 12 (geometry none): pairs whose relation's rightness changes between maps", "",
          "| maps | type | wrong → right: n, pass before → after | right → wrong: n, pass before → after | unchanged: n, pass before → after |", "|---|---|---|---|---|"]
    of = oc(R4["d_soft_conf.g_none.r_frozen"])
    pairs_change = {}
    for v in ("cand", "candlink"):
        ov = oc(R4[f"d_soft_conf.g_none.r_{v}"])
        for k in KINDS:
            Q = [p for p in P if p["image"] in set(screen) and p["el030"] and p["kind"] == k]
            cell = {}
            for lab, f in (("wrong → right", lambda p: not right(k, p["rel_frozen"]) and right(k, p[f"rel_{v}"])),
                           ("right → wrong", lambda p: right(k, p["rel_frozen"]) and not right(k, p[f"rel_{v}"])),
                           ("unchanged", lambda p: right(k, p["rel_frozen"]) == right(k, p[f"rel_{v}"]))):
                q = [p for p in Q if f(p)]
                pb = 100 * np.mean([not of[(p["image"], p["id"])] for p in q]) if q else float("nan")
                pa = 100 * np.mean([not ov[(p["image"], p["id"])] for p in q]) if q else float("nan")
                cell[lab] = dict(n=len(q), pass_before=pb, pass_after=pa)
            pairs_change[f"{v}|{k}"] = cell
            L.append(f"| frozen → {v} | {k} | " + " | ".join(f"{c['n']}, {c['pass_before']:.1f} → {c['pass_after']:.1f}" for c in cell.values()) + " |")
    (OUT / "proxy.json").write_text(json.dumps(dict(validation=V, paired12=pairs_change), indent=1, default=float))
    (OUT / "proxy.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    sp.add_parser("proxy")
    a = ap.parse_args()
    dict(build=cmd_build, proxy=cmd_proxy)[a.cmd](a)


if __name__ == "__main__":
    main()
