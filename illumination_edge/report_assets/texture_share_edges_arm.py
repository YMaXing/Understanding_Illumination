"""Texture share beta, edges removed per arm (diagnostic; val without taiwei_cui_084; information only; no solves;
changes no registered number). da3 env, read-only.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_edges_arm.py

Relaxation r_a = 1 - w_a (the arm's bundle weight, as texture_share_edges.py). Edge sets, per image:
  cfg3: r_cfg3 >= w;  d: r_d >= w;  c: r_c >= w;  disagree: r_cfg3 >= w and r_d < w.
M' = M minus the set dilated by k px (Euclidean distance <= k; k 0 = the set itself); M = coarse sc4 t90, k 10. Grid w
{0.5, 0.8} x k {0, 3, 6} per set at sigma 2; sigma 1 and 4 for every (set, cell) where a pooled mean changes sign or a CI
crosses 0 against the stored primary row. Pooled over val without 084 with the results run's seed and index sets. Per
cell: median share of M kept, pooled beta per arm, d - cfg3, c - cfg3, d - c with CIs. Per image: the share of M in the
disagreement set (k 0) and the share removed with its dilations.
"""
import json

import numpy as np
from scipy import ndimage as ndi

import texture_share as T
import texture_share_edges as E
import texture_share_thin as X
from ra_common import Part

WS = (0.5, 0.8)
KS = (0, 3, 6)
SIG = (1, 2, 4)
SETS = ("cfg3", "d", "c", "disagree")
SET_NAME = {"cfg3": "(i) configuration 3 alone", "d": "(ii) d alone", "c": "(iii) c alone",
            "disagree": "(iv) configuration 3 ≥ w and d < w"}


def main():
    P = Part("texture_share_edges_arm", "Texture share: edges removed per arm (val without 084)")
    res = T.load_res(P)
    j = json.loads(P.src(T.D / "beta.json", "69dac10", "b0071a7bfa621ece9223026005b6311f1ebbdb209009bf54bbcd5a26517d44a1").read_text())
    S = j["scopes"]
    scopes = {"val": S["val"], "val_without_084": S["val_without_084"], "the42": S["the42"],
              "the42_without_084": [x for x in S["the42"] if x != T.BAD], "the38": S["the38"]}
    idx = T.boot_sets(scopes)["val_without_084"]
    sc = scopes["val_without_084"]
    per = {}
    for stem in sc:
        _, I = T.load_image(stem)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = T.masks_for(I, lI, stem)
        M0 = Ms[X.MAIN]
        W = E.weights(stem)
        for a in W:
            P.src(W[a][0], "weight bundle (read-only)")
        r = {a: 1 - W[a][1] for a in W}
        sols = {}
        for k_, run, bundle in T.ARMS:
            f, _ = T.solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            sols[k_] = np.load(f)["log_L"].astype(np.float64)
        HI = {s: T.hp(lI, s) for s in SIG}
        HL = {s: {a: T.hp(sols[a], s) for a in sols} for s in SIG}
        for s in SIG:
            st = j["images"][stem]["beta"][f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"]
            assert all(abs(T.beta(HL[s][a], HI[s], M0) - st[a]) < 1e-12 for a in sols), stem
        rec = {}
        for w in WS:
            sets = {"cfg3": r["cfg3"] >= w, "d": r["d"] >= w, "c": r["c"] >= w, "disagree": (r["cfg3"] >= w) & (r["d"] < w)}
            for nm, Eset in sets.items():
                dist = ndi.distance_transform_edt(~Eset)
                for k in KS:
                    Mp = M0 & ~(dist <= k)
                    rec[f"{nm}|w{w}|k{k}"] = dict(kept=float(Mp.sum() / M0.sum()),
                                                  beta={s: {a: T.beta(HL[s][a], HI[s], Mp) for a in sols} for s in SIG})
        per[stem] = rec
        print(stem, " ".join(f"{c}:{1 - rec[c]['kept']:.3f}" for c in rec if c.startswith("disagree")), flush=True)

    stored = json.loads((T.D / "pooled.json").read_text())["pooled"]["val_without_084"]
    cells = {}
    for c in per[sc[0]]:
        kept = np.array([per[x][c]["kept"] for x in sc])
        cells[c] = {}
        for s in SIG:
            b = {x: per[x][c]["beta"][s] for x in sc}
            d = X.pooled_diffs(b, sc, idx)
            ref = stored[f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"]
            ch = {n: dict(sign_change=bool(np.sign(d[n]["mean"]) != np.sign(ref[n]["mean"])),
                          ci_crosses_0=bool(d[n]["ci"][0] <= 0 <= d[n]["ci"][1])) for n in d}
            cells[c][s] = dict(median_kept=float(np.median(kept)), min_kept=float(kept.min()),
                               flags_under_20pct=[x for x in sc if per[x][c]["kept"] < 0.20],
                               beta_mean={a: float(np.mean([b[x][a] for x in sc])) for a in ("cfg3", "d", "c")}, diffs=d, change=ch)
    trig = [c for c in cells if any(v["sign_change"] or v["ci_crosses_0"] for v in cells[c][2]["change"].values())]
    out = dict(rule=__doc__, seed=T.SEED, n_boot=T.NBOOT, cells=cells, sigma_1_4_triggered_by=trig,
               disagree_share_of_M={x: {f"w{w}|k{k}": 1 - per[x][f"disagree|w{w}|k{k}"]["kept"] for w in WS for k in KS} for x in sc},
               per_image={x: per[x] for x in sc})
    (T.D / "edges_removed_arm.json").write_text(json.dumps(out, indent=1))

    f3 = T.f3
    L = ["# Texture share β, edges removed per arm (val without 084, 19 images)", "",
         "M = coarse sc4 t90, k 10; relaxation r = 1 − w (bundle weight); M' = M minus the edge set dilated by k px. "
         f"Bootstrap: {T.NBOOT:,} resamples, default_rng({T.SEED}), the results run's index sets.", "",
         "Stored (no removal), σ 2: cfg3 / d / c 0.166 / 0.087 / 0.119; d − cfg3 −0.079 [−0.120, −0.045], "
         "c − cfg3 −0.047 [−0.070, −0.027], d − c −0.032 [−0.062, −0.013].", ""]

    def table(s, keys):
        T_ = [f"## σ {s}", "", "| set | w | k | median M kept (min) | cfg3 | d | c | d − cfg3 | c − cfg3 | d − c | < 20 % kept |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in keys:
            q = cells[c][s]
            nm, w, k = c.split("|")
            dc = [f"{f3(q['diffs'][n]['mean'], True)} [{f3(q['diffs'][n]['ci'][0], True)}, {f3(q['diffs'][n]['ci'][1], True)}]"
                  + (" ⚑" if q["change"][n]["sign_change"] or q["change"][n]["ci_crosses_0"] else "") for n in ("d-cfg3", "c-cfg3", "d-c")]
            T_.append(f"| {SET_NAME[nm]} | {w[1:]} | {k[1:]} | {100 * q['median_kept']:.1f} % ({100 * q['min_kept']:.1f} %) | "
                      + " | ".join(f3(q["beta_mean"][a]) for a in ("cfg3", "d", "c")) + " | " + " | ".join(dc)
                      + f" | {', '.join(q['flags_under_20pct']) or 'none'} |")
        return T_ + [""]

    L += table(2, list(cells))
    L += ["⚑ = the mean changes sign or the CI crosses 0 (against the stored row). Repeated at σ 1 and 4: "
          + (", ".join(trig) if trig else "none") + ".", ""]
    if trig:
        L += table(1, trig) + table(4, trig)
    L += ["## Share of M in the disagreement set (configuration 3 ≥ w and d < w), per image", "",
          "k 0 = the set itself; k 3 / 6 = the share removed with the set dilated.", "",
          "| image | " + " | ".join(f"w {w} k {k}" for w in WS for k in KS) + " |", "|---|" + "---|" * (len(WS) * len(KS))]
    for x in sc:
        L.append(f"| {x} | " + " | ".join(f"{100 * out['disagree_share_of_M'][x][f'w{w}|k{k}']:.1f} %" for w in WS for k in KS) + " |")
    (T.D / "edges_removed_arm.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    P.write()


if __name__ == "__main__":
    main()
