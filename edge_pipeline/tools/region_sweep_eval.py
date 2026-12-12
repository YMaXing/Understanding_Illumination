"""Labelled readouts for region_sweep.py (METRICS.md "Material-region outcomes for narrower ISD cones, Part B", B5-B6)."""

import json
import subprocess

import numpy as np

import region_sweep as RS
from edge_pipeline import sources as SRC

OUT = RS.ROOT
SPOT = {"taiwei_cui_075": ["t=1794166422173", "t=1794166444532", "t=1794171635191", "t=1794171617879", "t=1794171590032",
                           "t=1794171588342", "t=1794166135247"], "taiwei_cui_070": ["t=1794176887209", "t=1794165897383"]}
KINDS = {"m": "separated", "b": "separated", "i": "together", "s_lit": "together", "s_shadow": "together", "d_same": "together"}


def kind(p):
    t = p["type"]
    if t in ("i", "m", "b"):
        return t
    if t == "s":
        return {"lit": "s_lit", "shadow": "s_shadow"}.get(p.get("lighting"))
    if t == "d":
        return "d_same" if p.get("material") == "same" else None
    return None


def patch_label(G, x, y, r):
    H, W = G.shape
    v = G[max(y - r, 0):min(y + r, H - 1) + 1, max(x - r, 0):min(x + r, W - 1) + 1].ravel()
    u, c = np.unique(v, return_counts=True)
    return int(u[np.argmax(c)])                       # np.unique sorts: ties go to the smaller label


def group_of(mx, my):
    G = ("upper rail line", "lower rail band", "wall cast shadow", "steps")
    if my < 0.129 * mx + 55:
        return G[0]
    if my < 230:
        return G[1]
    if mx >= 700 and my < 360:
        return G[2]
    return G[3]


def share_ci(num, den, idx):
    v = num.sum() / den.sum() if den.sum() else np.nan
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    ok = den[idx].sum(1) > 0
    return dict(v=float(v), ci=[float(np.percentile(b[ok], 2.5)), float(np.percentile(b[ok], 97.5))] if ok.any() else None, n=float(den.sum()))


def diff_ci(dnum, den, idx):
    v = dnum.sum() / den.sum() if den.sum() else np.nan
    b = dnum[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return dict(v=float(v), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def evaluate(phis):
    J = RS.jobs()
    split = {s: SRC.split_of(s) for _, s in J}
    alpha = {s: v["alpha_map"] for s, v in json.loads((RS.IE / "outputs" / "shadow_isd" / "shadow_isd.json").read_text()).items()}
    rows, per_img = [], {}
    for n, s in J:
        txt = subprocess.run(["git", "show", f"{SRC.ANNOTATIONS_TAG}:metrics/annotations/{s}.json"], cwd=RS.CODEBASE, check=True,
                             capture_output=True, text=True).stdout
        pairs = [p for p in json.loads(txt)["pairs"] if kind(p)]
        G = {}
        per_img[s] = {}
        for phi in phis:
            with np.load(RS.root(phi) / s / "bundle" / f"{s}.npz") as z:
                g = z["group_ids"]
            G[phi] = g
            lab, cnt = np.unique(g, return_counts=True)
            per_img[s][str(phi)] = dict(n_regions=int(len(lab)), median_size=float(np.median(cnt)))
        for p in pairs:
            r = dict(image=s, id=p["id"], kind=kind(p), mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2, same={})
            for phi in phis:
                r["same"][str(phi)] = patch_label(G[phi], p["A"]["x"], p["A"]["y"], p["A"]["r"]) == patch_label(G[phi], p["B"]["x"], p["B"]["y"], p["B"]["r"])
            rows.append(r)
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    terc = {"alpha < 4.70": [s for s in allst if alpha[s] < 4.70], "alpha 4.70-7.20": [s for s in allst if 4.70 <= alpha[s] < 7.20],
            "alpha >= 7.20": [s for s in allst if alpha[s] >= 7.20]}
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    base = "3.43"

    def table(stems):
        idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
        out = {}
        for k, sense in KINDS.items():
            den = np.array([sum(r["kind"] == k for r in by.get(s, [])) for s in stems], float)
            e = {}
            for phi in phis:
                num = np.array([sum(r["kind"] == k and (r["same"][str(phi)] if sense == "together" else not r["same"][str(phi)]) for r in by.get(s, []))
                                for s in stems], float)
                e[str(phi)] = share_ci(num, den, idx)
                if str(phi) != base:
                    nb = np.array([sum(r["kind"] == k and (r["same"][base] if sense == "together" else not r["same"][base]) for r in by.get(s, []))
                                   for s in stems], float)
                    e[str(phi)]["delta"] = diff_ci(num - nb, den, idx)
            out[k] = e
        # equal-weight sum of the m-separation and i-continuity changes (per resample)
        dm = {k: np.array([sum(r["kind"] == k for r in by.get(s, [])) for s in stems], float) for k in ("m", "i")}
        for phi in phis:
            if str(phi) == base:
                continue
            def dn(k, sense):
                return np.array([sum(r["kind"] == k and ((r["same"][str(phi)] - r["same"][base]) if sense == "together"
                                                          else (r["same"][base] - r["same"][str(phi)])) for r in by.get(s, [])) for s in stems], float)
            a, b = dn("m", "sep"), dn("i", "together")
            v = a.sum() / dm["m"].sum() + b.sum() / dm["i"].sum()
            bs = a[idx].sum(1) / dm["m"][idx].sum(1) + b[idx].sum(1) / dm["i"][idx].sum(1)
            out.setdefault("sum", {})[str(phi)] = dict(v=float(v), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out["overseg"] = {str(phi): dict(median_n_regions=float(np.median([per_img[s][str(phi)]["n_regions"] for s in stems])),
                                         median_region_size=float(np.median([per_img[s][str(phi)]["median_size"] for s in stems])))
                          for phi in phis}
        return out

    res = dict(phis=phis, scopes={k: table(v) for k, v in scopes.items()}, terciles={k: table(v) for k, v in terc.items()},
               tercile_n={k: len(v) for k, v in terc.items()}, per_image=per_img)
    spot = []
    for s, ids in SPOT.items():
        for i in ids:
            r = next((r for r in by[s] if r["id"] == i), None)
            if r:
                spot.append(dict(image=s, id=i, kind=r["kind"], same=r["same"]))
    res["spot"] = spot
    g84 = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for t in ("i", "m"):
            R = [r for r in by["taiwei_cui_084"] if r["kind"] == t and group_of(r["mx"], r["my"]) == grp]
            if R:
                g84[f"{grp} / {t}"] = dict(n=len(R), same={str(phi): float(np.mean([r["same"][str(phi)] for r in R])) for phi in phis})
    res["g084"] = g84
    with open(OUT / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("written", OUT / "results.json")


def pc(e, signed=False):
    if e is None:
        return "—"
    f = "+.1f" if signed else ".1f"
    c = e.get("ci")
    return f"{100 * e['v']:{f}} [{100 * c[0]:{f}}, {100 * c[1]:{f}}]" if c else f"{100 * e['v']:{f}}"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    phis = [str(p) for p in R["phis"]]
    L = ["Shares in %, changes in percentage points against the current cone (3.43°). Regions = configuration-3 group_ids "
         "(no linking in configuration 3).", ""]
    for name, block in list(R["scopes"].items()) + [(f"{k} (n {R['tercile_n'][k]})", v) for k, v in R["terciles"].items()]:
        L += [f"## {name}", "", "| cone | m separated (Δ) | i together (Δ) | Δ sum | b separated | lit-lit together | dark-dark together | same-material together | median regions / image | median region size |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p in phis:
            m, i = block["m"][p], block["i"][p]
            dm = f" ({pc(m['delta'], True)})" if "delta" in m else ""
            di = f" ({pc(i['delta'], True)})" if "delta" in i else ""
            ds = pc(block["sum"][p], True) if p in block.get("sum", {}) else "—"
            o = block["overseg"][p]
            L.append(f"| {p} | {pc(m)}{dm} | {pc(i)}{di} | {ds} | {pc(block['b'][p])} | {pc(block['s_lit'][p])} | {pc(block['s_shadow'][p])} | "
                     f"{pc(block['d_same'][p])} | {o['median_n_regions']:.0f} | {o['median_region_size']:.0f} |")
        L.append("")
    L += ["## Spot checks (same region?)", "", "| image | id | kind | " + " | ".join(f"φ {p}" for p in phis) + " |", "|---|---|---|" + "---|" * len(phis)]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['kind']} | " + " | ".join("same" if r["same"][p] else "split" for p in phis) + " |")
    L += ["", "| 084 group / type | n | " + " | ".join(f"φ {p} same" for p in phis) + " |", "|---|---|" + "---|" * len(phis)]
    for k, x in R["g084"].items():
        L.append(f"| {k} | {x['n']} | " + " | ".join(f"{x['same'][p]:.2f}" for p in phis) + " |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")
