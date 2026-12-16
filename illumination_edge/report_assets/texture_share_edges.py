"""Texture share beta with every arm-detected illumination edge removed from M (diagnostic; val without taiwei_cui_084;
information only; changes no registered number). da3 env, read-only.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share_edges.py

Relaxation = 1 - w, w the arm's bundle weight (configuration 3: batch_cfg3/<stem>/bundle/<stem>.npz; d, c:
pipeline_study/bundles/<bundle>/<stem>.npz; the bundles the Stage 6 solves used). E_w = pixels where any of the three
arms has relaxation >= w (union, so every arm uses the same mask). M' = M minus E_w dilated by k px (Euclidean
distance_transform_edt <= k; k 0 = E_w itself). M = coarse sc4 t90, k 10 (the primary mask). Grid w {0.2, 0.5, 0.8} x
k {0, 3, 6} at sigma 2; sigma 1 and 4 for every cell where a pooled mean changes sign or a CI crosses 0 (against the
stored primary row, where all three are negative with CIs below 0). Pooled over val without 084 with the results run's
seed and bootstrap index sets. Per cell: median fraction of M kept, pooled beta per arm, pooled d - cfg3, c - cfg3,
d - c with CIs; every image where M' keeps under 20 % of M is flagged.
"""
import json

import numpy as np
from scipy import ndimage as ndi

import texture_share as T
import texture_share_thin as X
from ra_common import Part

WS = (0.2, 0.5, 0.8)
KS = (0, 3, 6)
SIG = (1, 2, 4)


def weights(stem):
    out = {}
    for k_, run, bundle in T.ARMS:
        f = (T.CFG3_DIR / stem / "bundle" / f"{stem}.npz") if bundle is None else (T.PS / "bundles" / bundle / f"{stem}.npz")
        out[k_] = (f, np.load(f)["w"].astype(np.float64))
    return out


def main():
    P = Part("texture_share_edges", "Texture share: M minus arm-detected edges (val without 084)")
    res = T.load_res(P)
    j = json.loads(P.src(T.D / "beta.json", "69dac10", "b0071a7bfa621ece9223026005b6311f1ebbdb209009bf54bbcd5a26517d44a1").read_text())
    S = j["scopes"]
    scopes = {"val": S["val"], "val_without_084": S["val_without_084"], "the42": S["the42"],
              "the42_without_084": [x for x in S["the42"] if x != T.BAD], "the38": S["the38"]}
    idx = T.boot_sets(scopes)["val_without_084"]
    sc = scopes["val_without_084"]
    per = {}  # stem -> {(w,k): dict(kept, beta{sigma:{arm}})}
    for stem in sc:
        _, I = T.load_image(stem)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = T.masks_for(I, lI, stem)
        M0 = Ms[X.MAIN]
        W = weights(stem)
        relax = np.max(np.stack([1 - W[k][1] for k in W]), axis=0)  # union over arms <=> max relaxation >= w
        for k in W:
            P.src(W[k][0], "weight bundle (read-only)")
        sols = {}
        for k_, run, bundle in T.ARMS:
            f, _ = T.solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            sols[k_] = np.load(f)["log_L"].astype(np.float64)
        HI = {s: T.hp(lI, s) for s in SIG}
        HL = {s: {a: T.hp(sols[a], s) for a in sols} for s in SIG}
        rec = {}
        for w in WS:
            E = relax >= w
            dist = ndi.distance_transform_edt(~E)
            for k in KS:
                Mp = M0 & ~(dist <= k)
                r = dict(kept=float(Mp.sum() / M0.sum()), n=int(Mp.sum()), beta={})
                for s in SIG:
                    r["beta"][s] = {a: (T.beta(HL[s][a], HI[s], Mp) if Mp.any() else float("nan")) for a in sols}
                rec[f"w{w}|k{k}"] = r
        for s in SIG:  # parity with the stored primary beta
            st = j["images"][stem]["beta"][f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"]
            b = {a: T.beta(HL[s][a], HI[s], M0) for a in sols}
            assert all(abs(b[a] - st[a]) < 1e-12 for a in b), stem
        per[stem] = rec
        print(stem, " ".join(f"{c}:{rec[c]['kept']:.2f}" for c in rec), flush=True)

    stored = json.loads((T.D / "pooled.json").read_text())["pooled"]["val_without_084"]
    cells = {}
    for c in per[sc[0]]:
        cells[c] = {}
        kept = np.array([per[x][c]["kept"] for x in sc])
        flags = [dict(image=x, kept=per[x][c]["kept"]) for x in sc if per[x][c]["kept"] < 0.20]
        for s in SIG:
            b = {x: per[x][c]["beta"][s] for x in sc}
            ok = all(np.isfinite(b[x][a]) for x in sc for a in b[x])
            diffs = X.pooled_diffs(b, sc, idx) if ok else None
            ref = stored[f"{X.MAIN[0]}|s{s}|k{X.MAIN[1]}"]
            change = None if diffs is None else {n: dict(sign_change=bool(np.sign(diffs[n]["mean"]) != np.sign(ref[n]["mean"])),
                                                         ci_crosses_0=bool(diffs[n]["ci"][0] <= 0 <= diffs[n]["ci"][1])) for n in diffs}
            cells[c][s] = dict(median_kept=float(np.median(kept)), min_kept=float(kept.min()), flags_under_20pct=flags,
                               beta_mean={a: float(np.mean([b[x][a] for x in sc])) for a in ("cfg3", "d", "c")},
                               diffs=diffs, change=change)
    trig = sorted({c for c in cells if cells[c][2]["change"] and any(v["sign_change"] or v["ci_crosses_0"] for v in cells[c][2]["change"].values())})
    out = dict(rule=__doc__, scope="val_without_084", seed=T.SEED, n_boot=T.NBOOT, cells=cells, sigma_1_4_triggered_by=trig,
               per_image={x: {c: dict(kept=per[x][c]["kept"], beta=per[x][c]["beta"]) for c in per[x]} for x in sc})
    (T.D / "edges_removed.json").write_text(json.dumps(out, indent=1))

    f3 = T.f3
    L = ["# Texture share β with arm-detected illumination edges removed from M (val without 084, 19 images)", "",
         "M = coarse sc4 t90, k 10; E_w = union over arms of relaxation 1 − w ≥ w; M' = M minus E_w dilated by k px. "
         f"Bootstrap: {T.NBOOT:,} resamples, default_rng({T.SEED}), the results run's index sets.", "",
         "Stored (no removal), σ 2: d − cfg3 −0.079 [−0.120, −0.045], c − cfg3 −0.047 [−0.070, −0.027], d − c −0.032 [−0.062, −0.013].", ""]

    def table(s, keys):
        T_ = [f"## σ {s}", "", "| w | k | median M kept (min) | cfg3 | d | c | d − cfg3 | c − cfg3 | d − c | images < 20 % kept |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in keys:
            q = cells[c][s]
            w, k = c.split("|")
            d = q["diffs"]
            dc = ["n/a"] * 3 if d is None else [f"{f3(d[n]['mean'], True)} [{f3(d[n]['ci'][0], True)}, {f3(d[n]['ci'][1], True)}]"
                                                 + (" ⚑" if q["change"][n]["sign_change"] or q["change"][n]["ci_crosses_0"] else "")
                                                 for n in ("d-cfg3", "c-cfg3", "d-c")]
            fl = ", ".join(f"{x['image']} {100 * x['kept']:.0f} %" for x in q["flags_under_20pct"]) or "none"
            T_.append(f"| {w[1:]} | {k[1:]} | {100 * q['median_kept']:.1f} % ({100 * q['min_kept']:.1f} %) | "
                      + " | ".join(f3(q["beta_mean"][a]) for a in ("cfg3", "d", "c")) + " | " + " | ".join(dc) + f" | {fl} |")
        return T_ + [""]

    L += table(2, list(cells))
    L += ["⚑ = the mean changes sign or the CI crosses 0 (against the stored row). Cells repeated at σ 1 and 4: "
          + (", ".join(trig) if trig else "none (no flag at σ 2)") + ".", ""]
    if trig:
        L += table(1, trig) + table(4, trig)
    (T.D / "edges_removed.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    P.write()


if __name__ == "__main__":
    main()
