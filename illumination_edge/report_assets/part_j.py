"""Part J: Retinex baseline row (registered 5507635 + be28ee1) and the colour-Retinex detector variant. Reads the
pipeline_eval outputs in <Project>/report_assets/retinex/eval/ and the per-pair edge links; da3 env (numpy, matplotlib)."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json

import numpy as np

import pairs_data as PD
from ra_common import ARMS, OUT, PROJECT, Part, figure, new_fig, note, table, ordered_colors, SCOPE_STYLE, INK, MUTED, f3, ci3

P = Part("J", "Retinex baseline row and detector variant")
RX = OUT / "retinex"
A80 = P.json(RX / "eval" / "all80" / "results.json", "report-assets retinex_eval.py (pipeline_eval, read-only)")
S12 = P.json(RX / "eval" / "screen12" / "results.json", "report-assets retinex_eval.py (pipeline_eval, read-only)")
SEL = P.json(RX / "eval" / "selection.json", "report-assets retinex_eval.py")
DCT = P.json(RX / "dct_check.json", "report-assets retinex_rebuild.py")
OLD = P.json(PP.legacy("codebase") / "training" / "outputs" / "phase7" / "refs.json", "450678f (Phase 7 results)")
STAGE1 = P.json(PP.root("pipeline_study") / "eval" / "stage1" / "results.json", "training (GPU) / pipeline-study Stage 1 eval")
REF = "a_cfg3.g_none.r_frozen"
pick = SEL["pick"]
PH7 = SEL["phase7"]


def lab(r):
    if r == REF:
        return "configuration 3"
    if r == "trivial_all_R":
        return "all-R (log R = log I)"
    if r == "trivial_all_L":
        return "all-L (log R = 0)"
    tag = []
    if r == pick.get("classic") or r == pick.get("colour"):
        tag.append("selected on train")
    if r in PH7:
        tag.append("Phase 7 setting")
    if r.startswith("retinex_classic_t"):
        name = f"classic Retinex, threshold {r.split('_t')[1]}"
    else:
        ty, tr = r.split("_y")[1].split("_r")
        name = f"colour Retinex, T_Y {ty} / T_ρ {tr}"
    return name + (f" ({', '.join(tag)})" if tag else "")


ROWS = list(dict.fromkeys([REF, "trivial_all_R", "trivial_all_L", pick["classic"], pick["colour"], *PH7]))
H = {"split": "S", "leak": "ER_s_random@0.30", "long_range": "ER_d_R@0.30"}
SCL = {"split": 1.0, "leak": 100.0, "long_range": 100.0}


def cell(blk, h):
    d = blk[H[h]]
    s = SCL[h]
    return f"{d['value'] * s:.1f} [{d['ci'][0] * s:.1f}, {d['ci'][1] * s:.1f}]"


def ercell(blk):
    f = lambda k: f"{blk[k]['value'] * 100:.1f} [{blk[k]['ci'][0] * 100:.1f}, {blk[k]['ci'][1] * 100:.1f}]"
    return f"{f('ER_i@0.30')} / {f('ER_m@0.30')}"


def dcell(blk, h):
    if "headline_vs_ref" not in blk:
        return "–"
    d = blk["headline_vs_ref"][h]
    f = lambda v: f"{v:+.1f}".replace("-", "−")
    return f"{f(d['value'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"


def headline_table(res, name, title, setlab):
    files_all = []
    for sc_group, scs in (("main", ("val_without_084", "val", "train")), ("sets", ("the42", "the38", "glossy", "non_glossy"))):
        scs = tuple(sc for sc in scs if sc in res["scopes"])
        rows = []
        for r in ROWS:
            row = [lab(r)]
            for sc in scs:
                if sc not in res["scopes"]:
                    row += ["–"] * 4
                    continue
                b = res["scopes"][sc]["runs"][r]
                row.append(cell(b, "split"))
                row.append(ercell(b))
                row.append(" / ".join(cell(b, h) for h in ("leak", "long_range")))
                row.append(" / ".join(dcell(b, h) for h in H))
            rows.append(row)
        hdr = ["row"]
        for sc in scs:
            n = res["scopes"].get(sc, {}).get("n_images", 0)
            nm = {"val_without_084": "val without 084", "val": "val with 084", "non_glossy": "non-glossy"}.get(sc, sc.replace("the", "the "))
            hdr += [f"{nm} ({n}): split", f"{nm}: i / m failure rate %", f"{nm}: leak / long-range", f"{nm}: Δ split / leak / long-range vs configuration 3"]
        files_all += table(f"{name}_{sc_group}", hdr, rows, f"{title} ({setlab}; {'decision scope first' if sc_group == 'main' else 'the 42, the 38, glossy'})",
                           ["Scored by the pipeline-study evaluation tool (training/tools/pipeline_eval.py, read-only from ../codebase-pipeline), unchanged: "
                            "split = 100 × (ER_i + ER_m) / 2 at τ* 0.30; leak = 100 × ER_s_random at τ*; long-range = 100 × ER_d_R at τ*; points, lower is better.",
                            "i / m failure rate = ER_i / ER_m at τ* (%), the two halves of split: a split near 50 with ER_i ≈ 100 and ER_m ≈ 0 means shading is "
                            "put into reflectance (all-R-like); ER_i ≈ 0 and ER_m ≈ 100 means reflectance changes are put into shading (all-L-like).",
                            "[CI] image bootstrap (2000, rng 0); Δ = row − configuration 3 on the same resamples (paired).",
                            "Configuration 3 = Part M's 20,000-cap batch solve (batch_cfg3; parity with Stage 1's a_cfg3 runs max |Δ log R| ≤ 8e-4). "
                            "Retinex and the two trivial rows are baseline rows only, never arms of the study.",
                            "Configuration 3: log L = a·n + b·g (g grey); Charbonnier smoothness (ε 1e-3) on 4-neighbour differences of log L, jointly over channels; "
                            "link weight min(w_p, w_q), floor 0.05, normalised by the weight sum; primal–dual solver, gap 1e-3 or the 20,000 cap."])
    return files_all


SRC = [str(RX / "eval" / "all80" / "results.json"), str(RX / "eval" / "screen12" / "results.json"), str(RX / "eval" / "selection.json")]
f1 = headline_table(A80, "J1_baseline_rows_all80", "Baseline rows beside configuration 3: split, leak and long-range errors", "all 80 train + val images")
v = lambda r, sc="val_without_084", h="split": A80["scopes"][sc]["runs"][r][H[h]]["value"] * SCL[h]
P.add("table", "J1_baseline_rows_all80",
      "All 80 images, val without 084 split / leak / long-range (points): " + "; ".join(f"{lab(r)} {v(r):.1f} / {v(r, h='leak'):.1f} / {v(r, h='long_range'):.1f}" for r in ROWS)
      + "; i / m failure rates beside split show Retinex is all-R-like (selected classic 97.4 / 2.9 %, colour 99.8 / 1.1 %, against configuration 3's 14.2 / 54.5 %); "
      "with val with 084, train, the 42, the 38 and glossy beside it and paired Δ against configuration 3.", f1, SRC)
f2 = headline_table(S12, "J2_baseline_rows_screen12", "Baseline rows beside configuration 3 on the 12 screening images", "screen12")
v12 = lambda r, sc="train", h="split": S12["scopes"][sc]["runs"][r][H[h]]["value"] * SCL[h]
st1 = STAGE1["scopes"]["train"]["runs"][REF]["S"]["value"]
P.add("table", "J2_baseline_rows_screen12",
      "The 12 screening images, train split / leak / long-range: " + "; ".join(f"{lab(r)} {v12(r):.1f} / {v12(r, h='leak'):.1f} / {v12(r, h='long_range'):.1f}" for r in ROWS)
      + f". Parity: configuration 3's train S here {v12(REF):.2f} against Stage 1's stored {st1:.2f}.", f2, SRC + [str(PP.root("pipeline_study") / "eval" / "stage1" / "results.json")])
P.notes.append(f"screen12 parity: configuration 3 (batch_cfg3) train S {v12(REF):.3f} vs Stage 1 a_cfg3 {st1:.3f}.")

# ---- grid table (selection)
from retinex_rebuild import ROWS as GRID  # noqa: E402
rows = []
for rid, fam, par in GRID:
    sc = A80["scopes"]
    rows.append([fam, (f"{par:g}" if fam == "classic" else f"{par[0]:g} / {par[1]:g}"),
                 f"{sc['train']['runs'][rid]['S']['value']:.2f}",
                 f"{sc['train']['runs'][rid]['ER_i@0.30']['value'] * 100:.1f} / {sc['train']['runs'][rid]['ER_m@0.30']['value'] * 100:.1f}", f"{sc['val_without_084']['runs'][rid]['S']['value']:.2f}",
                 f"{sc['val']['runs'][rid]['S']['value']:.2f}", ("selected" if rid in pick.values() else "") + (" Phase 7" if rid in PH7 else "")])
rows.append(["configuration 3", "–", f"{A80['scopes']['train']['runs'][REF]['S']['value']:.2f}",
             f"{A80['scopes']['train']['runs'][REF]['ER_i@0.30']['value'] * 100:.1f} / {A80['scopes']['train']['runs'][REF]['ER_m@0.30']['value'] * 100:.1f}", f"{A80['scopes']['val_without_084']['runs'][REF]['S']['value']:.2f}",
             f"{A80['scopes']['val']['runs'][REF]['S']['value']:.2f}", "reference"])
f3_ = table("J3_retinex_grid_selection", ["family", "threshold (classic) / T_Y / T_ρ (colour)", "train split S", "train i / m failure rate %", "val without 084 S", "val S", "note"], rows,
            "Retinex grids on all 80 images: split S per setting (selection on train only; ties to the larger thresholds)",
            ["Grids: classic × 0.5–32 of 0.005; colour T_Y × 0.5–4 of 0.05 × T_ρ × 0.5–4 of 0.005 (registered 5507635).",
             f"numpy DCT backend check against scipy (synthetic arrays): max |Δ| {max(max(x.values()) for x in DCT['check'].values()):.1e}."])
P.add("table", "J3_retinex_grid_selection", f"Retinex grid selection on train S: classic picks {pick['classic']}, colour picks {pick['colour']}.", f3_, SRC)

# ---- connection to the old Phase 7 grades
old = OLD
def oldsplit(key, sp):
    src = {"classic": old["classic_retinex"], "trivial": old["trivial"], "colour": old["colour_retinex"]["rows"]}[key]
    try:
        return src[sp]["headline"]["split"]["value"]
    except (KeyError, TypeError):
        return None


rows = []
for key, rid in (("trivial", "trivial_all_R"), ("classic", PH7[0]), ("colour", PH7[1])):
    r = [lab(rid)]
    for sp in ("train", "val"):
        o = oldsplit(key, sp)
        new = A80['scopes'][sp]['runs'][rid]['Split@0.10']['value']
        if o is not None:
            P.check(f"J Phase 7 Split reproduced at τ 0.10: {rid} {sp}", round(o, 4), new, 0.00005)
        r += [("–" if o is None else f"{o:.4f}"), f"{new:.4f}", f"{A80['scopes'][sp]['runs'][rid]['S']['value'] / 100:.4f}"]
    rows.append(r)
f4 = table("J4_phase7_connection", ["row", "train: Phase 7 Split (refs.json)", "train: Split τ 0.10 (tool)", "train: Split τ* 0.30 (tool)",
                                    "val: Phase 7 Split", "val: Split τ 0.10 (tool)", "val: Split τ* 0.30 (tool)"], rows,
           "Connection to the old Phase 7 grades at the Phase 7 thresholds (same 80 images; different pair population and rule)",
           ["Phase 7: training/outputs/phase7/refs.json (450678f). At τ 0.10 the tool reproduces every Phase 7 Split to 4 decimals (checked), "
            "so the rebuild (numpy DCT backend) matches the old code; τ* 0.30 is the study's ranking threshold (S / 100)."])
P.add("table", "J4_phase7_connection", "At the Phase 7 thresholds the rebuilt rows reproduce the old Phase 7 Split exactly at τ 0.10 (all-R / classic 0.4996 / 0.5000, colour 0.5068 / 0.5190, train / val); at τ* 0.30 colour Retinex reads 0.4956 / 0.5028.", f4,
      SRC + [str(PP.legacy("codebase") / "training" / "outputs" / "phase7" / "refs.json")])


# ---- figure: headline errors
def draw_j1(mode, base):
    fig, axs = new_fig(mode, 1, 3)
    y = np.arange(len(ROWS))[::-1]
    ms = 11 if mode == "slides" else 4.5
    offs = {"train": 0.22, "val_without_084": 0.0, "val": -0.22}
    for ax, h, ttl in zip(axs, ("split", "leak", "long_range"), ("split error (S)", "leak error", "long-range error")):
        for yy, r in zip(y, ROWS):
            for sc in ("train", "val_without_084", "val"):
                d = A80["scopes"][sc]["runs"][r][H[h]]
                st = SCOPE_STYLE[sc]
                x, c = d["value"] * SCL[h], np.array(d["ci"]) * SCL[h]
                col = ARMS["cfg3"]["color"] if r == REF else st["color"]
                ax.errorbar(x, yy + offs[sc], xerr=[[x - c[0]], [c[1] - x]], fmt="s" if r == REF else "o", mfc=st["mfc"] if r != REF else {"train": "#DDDDDD", "val_without_084": col, "val": "white"}[sc],
                            mec=col, color=col, ms=ms, capsize=3 if mode == "slides" else 1.2, lw=1.3 if mode == "slides" else 0.5,
                            label=st["label"] if (yy == y[0] and ax is axs[0]) else None)
        ax.set_title(ttl)
        ax.set_xlabel("points (lower is better)")
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, [lab(r).replace(" (", "\n(") for r in ROWS] if ax is axs[0] else [""] * len(y))
    axs[0].legend(loc="lower right", fontsize=base * 0.65)
    fig.suptitle("Baseline rows on all 80 images: Retinex and the trivial decompositions against configuration 3")
    note(fig, "Scored by the pipeline-study evaluation tool (read-only, unchanged); 95 % image-bootstrap CIs. Retinex rows registered in report-assets 5507635 / be28ee1; baseline only.", base)
    return fig


files = figure("J1_baseline_rows_all80", draw_j1)
P.add("figure", "J1_baseline_rows_all80", "Split, leak and long-range errors with CIs for configuration 3, all-R, all-L and the Retinex rows on all 80 images (train, val without 084, val with 084).", files, SRC)

# ---- detector variant (pair level)
X, img, typ, thin, meta = PD.load(P)
SC = PD.scopes(P)
E = np.load(P.src(RX / "pair_edge_links.npz", "report-assets retinex_rebuild.py pairs"))
ty, tr = [float(x) for x in pick["colour"].split("_y")[1].split("_r")]
s_score = -np.maximum(E["dY"] / ty, E["drho"] / tr)
binary = (s_score >= -1).astype(float)       # link to L <=> relaxed
ok = np.isfinite(s_score)
P.check("J detector: pairs without an edge link", 0, int((~ok & ((typ == "i") | (typ == "m"))).sum()), 0)


def matched_threshold(x, r0):
    o = np.argsort(-x, kind="stable")
    v = x[o]
    s = np.arange(1, len(v) + 1) / len(v)
    k = int(np.searchsorted(s, r0 - 1e-12))
    if k == 0:
        return v[0]
    f = (r0 - s[k - 1]) / max(s[k] - s[k - 1], 1e-12)
    return v[k - 1] + f * (v[k] - v[k - 1])


tr_sel = np.isin(img, SC["train"])
r0 = float(np.mean(X["cand"][tr_sel & (typ == "i")] >= 0.5))
t_star = matched_threshold(s_score[tr_sel & (typ == "i") & ok], r0)
det = {}
for sc in ("train", "val_without_084", "val", "the42", "the38"):
    sel, pi, cnt = PD.scope_setup(img, SC[sc])
    t = typ[sel]
    im = ((t == "i") | (t == "m")) & ok[sel]
    x, xc = s_score[sel][im], X["cand"][sel][im]
    pos = t[im] == "i"
    W1 = cnt[:, pi][:, im]
    a = PD.weighted_auc(x, pos, np.ones((1, len(x))))[0]
    ab, abc = PD.weighted_auc(x, pos, W1), PD.weighted_auc(xc, pos, W1)
    out = dict(auc=dict(v=float(a), ci=PD.ci(ab)), auc_minus_cand=dict(v=float(a - PD.weighted_auc(xc, pos, np.ones((1, len(x))))[0]), ci=PD.ci(ab - abc)))
    nI = len(SC[sc])
    pim = pi[im]
    for key, arr, thr in (("binary", binary[sel][im], 0.5), ("matched", x, t_star)):
        hi = np.bincount(pim[pos], weights=(arr[pos] >= thr).astype(float), minlength=nI)
        hm = np.bincount(pim[~pos], weights=(arr[~pos] >= thr).astype(float), minlength=nI)
        cm = np.bincount(pim[~pos], weights=(xc[~pos] >= 0.5).astype(float), minlength=nI)
        di, dm = np.bincount(pim[pos], minlength=nI).astype(float), np.bincount(pim[~pos], minlength=nI).astype(float)
        out[key] = dict(i_recall=dict(v=float(hi.sum() / di.sum()), ci=PD.ci((cnt @ hi) / (cnt @ di))),
                        m_fr=dict(v=float(hm.sum() / dm.sum()), ci=PD.ci((cnt @ hm) / (cnt @ dm))),
                        m_fr_minus_cand=dict(v=float((hm.sum() - cm.sum()) / dm.sum()), ci=PD.ci((cnt @ hm - cnt @ cm) / (cnt @ dm))))
    det[sc] = out
vw = det["val_without_084"]
beats = bool(vw["auc_minus_cand"]["ci"][0] > 0 and vw["matched"]["m_fr_minus_cand"]["ci"][1] < 0)
(OUT / "sources" / "J_detector.json").write_text(json.dumps(dict(setting=pick["colour"], t_star=float(t_star), r0=r0, readouts=det, beats_candidate=beats), indent=1))
pc = lambda d: f"{d['v'] * 100:.1f} [{d['ci'][0] * 100:.1f}, {d['ci'][1] * 100:.1f}]"
pd_ = lambda d: f"{d['v'] * 100:+.1f} [{d['ci'][0] * 100:+.1f}, {d['ci'][1] * 100:+.1f}]".replace("-", "−")
rows = []
for sc in ("val_without_084", "val", "train", "the42", "the38"):
    d = det[sc]
    rows.append([{"val_without_084": "val without 084", "val": "val with 084"}.get(sc, sc.replace("the", "the ")),
                 f"{f3(d['auc']['v'])} {ci3(d['auc']['ci'])}", f"{f3(d['auc_minus_cand']['v'], True)} {ci3(d['auc_minus_cand']['ci'], True)}",
                 f"{pc(d['binary']['i_recall'])} / {pc(d['binary']['m_fr'])}", pc(d["matched"]["i_recall"]), pc(d["matched"]["m_fr"]), pd_(d["matched"]["m_fr_minus_cand"])])
f5 = table("J5_colour_retinex_detector",
           ["scope", "i-vs-m AUC [CI]", "Δ AUC vs discrete candidate [CI]", "binary decision: i recall / m FR %", "matched: i recall %",
            "matched: m FR %", "matched: Δ m FR vs candidate (pp) [CI]"], rows,
           f"Colour-Retinex link map as a pair-level detector (setting {pick['colour']}; nothing goes to the GPU study)",
           ["Edge link = the largest-|ΔℓY| 4-neighbour link inside the pair's segment band; score s = −max(|ΔℓY|/T_Y, ‖Δρ‖/T_ρ); the link goes to L "
            "(relaxed) iff s ≥ −1 (binary decision).",
            f"Matched: threshold on s set on train so that train i recall = the discrete candidate's train i recall ({r0 * 100:.2f} %), applied unchanged elsewhere "
            f"(t* = {t_star:.3f}).",
            f"Beats the discrete candidate (registered: Δ AUC > 0 and matched Δ m FR < 0 on val without 084, both CIs excluding 0): {'yes' if beats else 'no'}."])
P.add("table", "J5_colour_retinex_detector",
      f"Colour-Retinex detector variant ({pick['colour']}): AUC val without 084 {vw['auc']['v']:.3f} (Δ vs candidate {vw['auc_minus_cand']['v']:+.3f}), "
      f"matched m false relaxation {vw['matched']['m_fr']['v'] * 100:.1f} % (Δ {vw['matched']['m_fr_minus_cand']['v'] * 100:+.1f} pp); beats the candidate: {'yes' if beats else 'no'}.",
      f5, SRC + [str(RX / "pair_edge_links.npz")])
P.write()
print("beats", beats, json.dumps({k: (round(v['auc']['v'], 3), round(v['matched']['m_fr']['v'], 3)) for k, v in det.items()}))
